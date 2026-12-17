"""A declared interpolation of quantile-only forecasts, not an exact native model density.

The CDF is linear between sorted quantile knots and has exponential tails. Native
scoring widens coincident/near-coincident knots using a declared absolute width
floor; if that width is below float64 resolution, the next representable value is
used and flagged. Folded scoring convolves the original interpolated distribution
with Gaussian measurement error. Quantile NLLs use an explicitly reported density
floor (a capped log score, not a claim that the floored density integrates to one).
"""
from __future__ import annotations
import math
import numpy as np
from scipy.special import log_ndtr, logsumexp, erfcx

WIDTH_FLOOR = 1e-3
DENSITY_FLOOR = 1e-300
ERROR_FLOOR = 1e-6


def _knots(q, levels):
    q = np.asarray(q, dtype=np.float64)
    tau = np.asarray(levels, dtype=np.float64)
    if q.ndim != 2 or not q.shape[0] or q.shape[1] < 2 or tau.shape != (q.shape[1],):
        raise ValueError("quantiles must be nonempty [N,L>=2] with levels [L]")
    if not np.isfinite(q).all() or not np.isfinite(tau).all():
        raise ValueError("quantile knots and levels must be finite")
    if not ((tau > 0).all() and (tau < 1).all() and (np.diff(tau) > 0).all()):
        raise ValueError("quantile levels must strictly increase inside (0,1)")
    with np.errstate(over="ignore"):
        gaps = np.diff(q, axis=1)
    if not np.isfinite(gaps).all() or (gaps < 0).any():
        raise ValueError("quantile knots must be sorted with finite representable gaps")
    return q, tau


def _positive(value, name):
    if not np.isscalar(value) or not math.isfinite(float(value)) or value <= 0:
        raise ValueError(f"{name} must be positive finite")


def tail_rates(w, tau, width_floor=WIDTH_FLOOR):
    _positive(width_floor, "width_floor")
    lam = math.log(float(tau[1] / tau[0])) / np.maximum(w[:, :1], width_floor)
    mu = math.log(float((1-tau[-2]) / (1-tau[-1]))) / np.maximum(w[:, -1:], width_floor)
    if not (np.isfinite(lam).all() and np.isfinite(mu).all() and (lam > 0).all() and (mu > 0).all()):
        raise ValueError("quantile tail rates are not representable positive finite values")
    return lam, mu


def regularise_knots(q, width_floor=WIDTH_FLOOR, *, return_diagnostics=False):
    """Forward minimum-gap widening, followed by endpoint-centre restoration.

    This retains the v2 rule at normal scales; a floating-point resolution fallback
    uses nextafter rather than silently leaving a zero gap. The rule need not
    preserve the median and can reduce a subsequent originally-wide gap.
    """
    _positive(width_floor, "width_floor")
    q = np.asarray(q, dtype=np.float64)
    if q.ndim != 2 or not q.shape[0] or q.shape[1] < 2 or not np.isfinite(q).all() or (np.diff(q, axis=1) < 0).any():
        raise ValueError("regularise_knots needs sorted finite [N,L>=2] knots")
    out = q.copy()
    precision = np.zeros(q.shape[0], dtype=bool)
    with np.errstate(over="ignore", invalid="ignore"):
        for j in range(1, q.shape[1]):
            candidate = np.maximum(q[:, j], out[:, j-1] + width_floor)
            stuck = candidate <= out[:, j-1]
            precision |= stuck
            out[:, j] = np.where(stuck, np.nextafter(out[:, j-1], np.inf), candidate)
        out -= 0.5 * (out[:, -1:] - q[:, -1:])
        # Recentring by half an ULP can round two adjacent values to the same
        # float. Preserve a positive gap even when exact centring is impossible.
        for j in range(1, q.shape[1]):
            stuck = out[:, j] <= out[:, j-1]
            precision |= stuck
            out[:, j] = np.where(stuck, np.nextafter(out[:, j-1], np.inf), out[:, j])
        gaps = np.diff(out, axis=1)
    if not np.isfinite(out).all() or not np.isfinite(gaps).all() or (gaps <= 0).any():
        raise ValueError("width-floor regularisation cannot be represented at this numeric scale")
    diag = {"quantile_regularized": (out != q).any(1), "quantile_precision_adjusted": precision}
    return (out, diag) if return_diagnostics else out


def _targets(y, n):
    y = np.asarray(y, dtype=np.float64)
    if y.shape != (n,) or not np.isfinite(y).all():
        raise ValueError("targets must be a finite [N] array")
    return y


def _cap(log_density, density_floor, diagnostics, return_diagnostics):
    _positive(density_floor, "density_floor")
    if density_floor >= 1:
        raise ValueError("density_floor must be below one")
    if np.isnan(log_density).any() or np.isposinf(log_density).any():
        raise ValueError("quantile density evaluation is numerically undefined")
    log_floor = math.log(density_floor)
    diagnostics = {**diagnostics, "nll_capped": log_density < log_floor}
    score = -np.maximum(log_density, log_floor)
    return (score, diagnostics) if return_diagnostics else score


def quantile_nll_native(q, levels, y, width_floor=WIDTH_FLOOR, tails="exp", density_floor=DENSITY_FLOOR,
                        *, return_diagnostics=False):
    """Capped negative log-density without measurement-error convolution.

    The underlying interpolated density is normalized. Returned log scores are
    capped at -log(density_floor); return_diagnostics exposes every capped row.
    """
    q, tau = _knots(q, levels)
    q, diag = regularise_knots(q, width_floor, return_diagnostics=True)
    y = _targets(y, q.shape[0])
    w = np.diff(q, axis=1)
    mass = np.diff(tau)[None, :]
    inside = (y[:, None] >= q[:, :-1]) & (y[:, None] < q[:, 1:])
    interior = logsumexp(np.where(inside, np.log(mass)-np.log(w), -np.inf), axis=1)
    if tails == "exp":
        lam, mu = tail_rates(w, tau, width_floor)
        with np.errstate(over="ignore", invalid="ignore"):
            left = math.log(tau[0]) + np.log(lam[:, 0]) + lam[:, 0] * (y-q[:, 0])
            right = math.log1p(-tau[-1]) + np.log(mu[:, 0]) - mu[:, 0] * (y-q[:, -1])
    elif tails == "box":
        dl, dr = mass[0, 0]/w[:, 0], mass[0, -1]/w[:, -1]
        left = np.where(y >= q[:, 0]-tau[0]/dl, np.log(dl), -np.inf)
        right = np.where(y <= q[:, -1]+(1-tau[-1])/dr, np.log(dr), -np.inf)
    else:
        raise ValueError("tails must be exp or box")
    log_density = np.where(y < q[:, 0], left, np.where(y >= q[:, -1], right, interior))
    return _cap(log_density, density_floor, diag, return_diagnostics)


def _log_cdf_difference(hi, lo):
    # Phi(hi)-Phi(lo), hi>=lo; use survival probabilities in the positive tail.
    positive = lo > 0
    a = np.where(positive, log_ndtr(-lo), log_ndtr(hi))
    b = np.where(positive, log_ndtr(-hi), log_ndtr(lo))
    with np.errstate(divide="ignore", invalid="ignore"):
        return a + np.log(-np.expm1(np.minimum(b-a, 0.0)))


def _exp_gaussian_log_tail(mass, rate, z, error):
    # log[mass*rate*exp(-a*z+a^2/2)*Phi(z-a)], a=rate*error.
    # erfcx cancels the large a^2 terms analytically when z-a<=0.
    a = rate*error
    t = z-a
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        negative = -0.5*z*z + math.log(0.5) + np.log(erfcx(np.maximum(-t, 0.0)/math.sqrt(2)))
        positive = -a*z+0.5*a*a+log_ndtr(t)
    return math.log(mass)+np.log(rate)+np.where(t <= 0, negative, positive)


def quantile_nll(q, levels, y, err, *, density_floor=DENSITY_FLOOR, return_diagnostics=False):
    """Gaussian-convolved original quantile distribution, with explicit score cap."""
    q, tau = _knots(q, levels)
    y = _targets(y, q.shape[0])[:, None]
    err = np.asarray(err, dtype=np.float64)
    if err.shape != (q.shape[0],) or not np.isfinite(err).all() or (err < 0).any():
        raise ValueError("measurement errors must be finite nonnegative [N]")
    e = np.maximum(err, ERROR_FLOOR)[:, None]
    w = np.diff(q, axis=1)
    mass = np.diff(tau)[None, :]
    za, zb = (y-q[:, :-1])/e, (y-q[:, 1:])/e
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        wide = np.log(mass)+_log_cdf_difference(za, zb)-np.log(np.maximum(w, np.finfo(float).tiny))
        narrow = np.log(mass)-0.5*za*za-np.log(e)-0.5*math.log(2*math.pi)
    segments = np.where(w > 1e-6*e, wide, narrow)
    lam, mu = tail_rates(w, tau)
    left = _exp_gaussian_log_tail(float(tau[0]), lam, (q[:, :1]-y)/e, e)
    right = _exp_gaussian_log_tail(float(1-tau[-1]), mu, (y-q[:, -1:])/e, e)
    log_density = logsumexp(np.concatenate((segments, left, right), axis=1), axis=1)
    diag = {"quantile_regularized": np.zeros(q.shape[0], bool), "quantile_precision_adjusted": np.zeros(q.shape[0], bool)}
    return _cap(log_density, density_floor, diag, return_diagnostics)


def quantile_inverse(q, levels, u, width_floor=None):
    """Inverse CDF [N,M]; optional native-knot regularisation, no convolution."""
    q, tau = _knots(q, levels)
    u = np.asarray(u, dtype=np.float64)
    if u.ndim != 1 or not np.isfinite(u).all() or not ((u > 0).all() and (u < 1).all()):
        raise ValueError("inverse CDF probabilities must lie strictly inside (0,1)")
    if width_floor is not None:
        q = regularise_knots(q, width_floor)
    lam, mu = tail_rates(np.diff(q, axis=1), tau, WIDTH_FLOOR if width_floor is None else width_floor)
    j = np.clip(np.searchsorted(tau, u, side="right"), 1, len(tau)-1)-1
    frac = np.clip((u-tau[j])/(tau[j+1]-tau[j]), 0, 1)
    mid = q[:, j]+frac[None, :]*(q[:, j+1]-q[:, j])
    left = q[:, :1]+np.log(u/tau[0])[None, :]/lam
    right = q[:, -1:]-np.log((1-u)/(1-tau[-1]))[None, :]/mu
    return np.where(u[None, :] < tau[0], left, np.where(u[None, :] > tau[-1], right, mid))


def quantile_cdf_native(q, levels, y, width_floor=WIDTH_FLOOR):
    """Exact CDF of the native regularised interpolation (not its atom approximation)."""
    q, tau = _knots(q, levels)
    q = regularise_knots(q, width_floor)
    y = _targets(y, q.shape[0])
    w = np.diff(q, axis=1)
    lam, mu = tail_rates(w, tau, width_floor)
    j = np.clip((q <= y[:, None]).sum(1)-1, 0, q.shape[1]-2)
    rows = np.arange(q.shape[0])
    middle = tau[j]+(tau[j+1]-tau[j])*(y-q[rows, j])/w[rows, j]
    left = tau[0]*np.exp(np.minimum(lam[:, 0]*(y-q[:, 0]), 0))
    right = 1-(1-tau[-1])*np.exp(np.minimum(-mu[:, 0]*(y-q[:, -1]), 0))
    return np.where(y < q[:, 0], left, np.where(y > q[:, -1], right, middle))


def quantile_mean(q, levels, width_floor=None):
    """Exact mean of the declared interpolation; Gaussian convolution leaves it unchanged."""
    q, tau = _knots(q, levels)
    if width_floor is not None:
        q = regularise_knots(q, width_floor)
    lam, mu = tail_rates(np.diff(q, axis=1), tau, WIDTH_FLOOR if width_floor is None else width_floor)
    # Centre first to avoid summing very large nearly identical location terms.
    center = q[:, q.shape[1]//2:q.shape[1]//2+1]
    x = q-center
    interior = (np.diff(tau)[None, :]*(0.5*x[:, :-1]+0.5*x[:, 1:])).sum(1)
    return center[:, 0]+interior+tau[0]*(x[:, 0]-1/lam[:, 0])+(1-tau[-1])*(x[:, -1]+1/mu[:, 0])
