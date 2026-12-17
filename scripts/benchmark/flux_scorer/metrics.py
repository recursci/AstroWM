"""Shared per-target evaluation of probabilistic flux forecasts (one code path for every model).

Every export declares whether its distribution is noise-free, measured per exposure, or measured nightly-mean.
The declared convention is applied once to the entire metric calculation below.  Units: whatever the inputs use (AstroWM: difference flux in nMgy).

Representations (dicts with key "form")
  mixture    {"log_w", "loc", "scale", "df"}  [n, K] arrays; df None => Gaussian components, else Student-t
  gaussian   {"mean", "std"}                   [n]
  quantiles  {"q" [n, L], "levels" [L]}        interpolated-quantile distribution (quantile_dist.py), represented
                                               by N_ATOMS equal-mass atoms at levels (j - 0.5) / N_ATOMS
  samples    {"samples" [n, M], "native_logpdf" [n] optional} equal-weight draws; NLL unavailable without native density
  point      {"point" [n]}                     point forecast only

NLL of every parametric form is computed with scipy.stats log-densities (norm / t logpdf, mixtures via
scipy.special.logsumexp); forms without a parametric family use their documented density (samples: the model's native
flow density; quantiles: the interpolated-quantile density).

Measurement-error convention (declared per row by its EXPORT CONTENT, harmonisation protocol 2026-10-26;
``evaluate(..., noise=...)``):
  noise="fold"         the export holds parameters of the noise-free flux predictive (``base_params``): the scored
                       predictive is that of the MEASURED value y = truth + noise, noise ~ N(0, e^2) with e the
                       target's reported uncertainty -- exact convolution for Gaussian components / Gaussian rows /
                       atoms; scale inflation to hypot(s, e) for Student-t components (the declared approximation
                       those models are trained and selected with).
  noise="included"     the export already is a predictive of the measured per-exposure value
                       (``measured_per_exposure``: flow samples, a Gaussian trained on measured values): scored as is,
                       no convolution (samples' NLL = the model's native density).
  noise="nightly_mean" the export is a predictive of the measured NIGHTLY-MEAN value (``measured_nightly_mean``,
                       quantile forecasters): scored as is, no per-exposure convolution; flagged approximate and as a
                       nightly-mean object scored on per-exposure targets.  Degenerate (zero-width) quantile sets:
                       ``quantile_dist.quantile_nll_native`` (width floor, density floor; shares reported).
Point rows have no NLL and CRPS = |y - point|.  Pinball loss over the common levels 0.1..0.9 of the SCORED
predictive is reported for every distribution row.

References (paper; code permalinks are given at each function)
  CRPS definition: Gneiting & Raftery (2007), JASA 102(477):359-378, doi:10.1198/016214506000001437, eq. 20-21.
  Fair/PWM ensemble CRPS: Ferro (2014), QJRMS 140:1917-1923, doi:10.1002/qj.2270; Zamo & Naveau (2018),
      Math. Geosci. 50:209-234, doi:10.1007/s11004-017-9709-7.
  scoringrules (software): Zanetta & Allen, https://github.com/frazane/scoringrules (v0.11.0).
  SciPy: Virtanen et al. (2020), Nat. Methods 17:261-272.  scikit-learn: Pedregosa et al. (2011), JMLR 12:2825-2830.
  NumPy: Harris et al. (2020), Nature 585:357-362.
  PIT/coverage: Gneiting, Balabdaoui & Raftery (2007), JRSS-B 69:243-268.
"""

from __future__ import annotations

import json
from importlib.metadata import version
from pathlib import Path

import numpy as np
import scipy.special
import scipy.stats
import scoringrules
import sklearn.metrics

from .quantile_dist import (WIDTH_FLOOR, DENSITY_FLOOR, ERROR_FLOOR, quantile_inverse, quantile_nll,
                            quantile_nll_native, quantile_cdf_native, quantile_mean)

QN, QW = np.polynomial.legendre.leggauss(128)   # numpy.polynomial.legendre.leggauss (128 nodes)
N_ATOMS = 999
CROSSCHECK_DRAWS, SEED = 2000, 20261006
FORMS = ("mixture", "gaussian", "quantiles", "samples", "point")
NOISE = ("fold", "included", "nightly_mean")
# registry ``export_content`` -> scorer noise treatment (harmonisation protocol 2026-10-26 §1)
NOISE_BY_EXPORT_CONTENT = {"base_params": "fold", "measured_per_exposure": "included",
                           "measured_nightly_mean": "nightly_mean", "point": "fold"}
PINBALL_LEVELS = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9])
COVERAGE_LEVELS = np.array([0.16, 0.84, 0.025, 0.975])
SCORED_LEVELS = np.concatenate((PINBALL_LEVELS, COVERAGE_LEVELS))
LIBRARIES = ("numpy", "scipy", "scikit-learn", "scoringrules")


def library_versions() -> dict:
    return {p: version(p) for p in LIBRARIES}


# --------------------------------------------------------------------------------------------- CDF of measured y
def measured_cdf(rep: dict, x: np.ndarray, e: np.ndarray) -> np.ndarray:
    """F(x) of the measured-value predictive; x [n, m], e [n].
    Components: scipy.special.ndtr / scipy.special.stdtr (Student-t CDF), SciPy 1.18.0
    https://github.com/scipy/scipy/blob/v1.18.0/scipy/special/_ufuncs_defs.h (ndtr, stdtr ufuncs; cephes)."""
    form = rep["form"]
    if form == "mixture":
        s = np.hypot(rep["scale"], e[:, None])[:, None, :]
        z = (x[..., None] - rep["loc"][:, None, :]) / s
        comp = scipy.special.ndtr(z) if rep["df"] is None else scipy.special.stdtr(rep["df"][:, None, :], z)
        return (np.exp(rep["log_w"])[:, None, :] * comp).sum(-1)
    if form == "gaussian":
        return scipy.special.ndtr((x - rep["mean"][:, None]) / np.hypot(rep["std"], e)[:, None])
    if form == "atoms":
        a = rep["atoms"]
        out = np.empty_like(x)
        for c in range(0, x.shape[1], 16):
            delta = x[:, c:c+16, None]-a[:, None, :]
            z = np.divide(delta, e[:, None, None], out=np.zeros_like(delta), where=e[:, None, None] > 0)
            continuous = scipy.special.ndtr(z).mean(-1)
            out[:, c:c+16] = np.where(e[:, None] > 0, continuous, (delta >= 0).mean(-1))
        return out
    raise ValueError(form)


def _spread(rep: dict, e: np.ndarray) -> np.ndarray:
    if rep["form"] == "mixture":
        return np.median(np.hypot(rep["scale"], e[:, None]), axis=1)
    if rep["form"] == "gaussian":
        return np.hypot(rep["std"], e)
    return np.maximum(np.sqrt(rep["atoms"].var(1) + e ** 2), 1e-6)


def _anchors(rep: dict, e: np.ndarray, center: np.ndarray | None) -> tuple[np.ndarray, np.ndarray]:
    """Locations and local scales [n, K] of the measured predictive's modes, used as integration breakpoints."""
    if rep["form"] == "mixture":
        return rep["loc"], np.hypot(rep["scale"], e[:, None])
    if rep["form"] == "gaussian":
        return rep["mean"][:, None], np.hypot(rep["std"], e)[:, None]
    c = np.median(rep["atoms"], 1) if center is None else center
    return c[:, None], _spread(rep, e)[:, None]


def crps_gauss_legendre(rep: dict, y: np.ndarray, e: np.ndarray, center: np.ndarray | None = None) -> np.ndarray:
    """CRPS(F, y) = int (F(x) - 1{x >= y})^2 dx (Gneiting & Raftery 2007, eq. 20) by composite Gauss-Legendre
    quadrature (128 nodes per piece) with breakpoints at y and at every mode of the measured predictive:
      * each finite piece between consecutive breakpoints is split at its midpoint and each half is integrated with a
        logarithmic map clustered at its breakpoint, x = p +/- s (exp(u ln(1 + L/s)) - 1), u in [0, 1], s = the local
        scale at p (so a narrow mode far from y is resolved);
      * the two outer tails use x = p -/+ s v / (1 - v), v in (0, 1), beyond the outermost breakpoints.
    The tail substitution is that of the reviewed AstroWM ``d1_learned_baselines._crps_quadrature``; the breakpoints
    fix its loss of accuracy far from the predictive mass (review R2 note 1: up to +26 % at 300-1000 spreads).
    Verified against scoringrules closed forms (crps_normal, crps_t, crps_mixnorm) in tests/test_metrics.py.
    properscoring.crps_quadrature (v0.1,
    https://github.com/properscoring/properscoring/blob/v0.1/properscoring/_crps.py#L99-L184) is NOT used: with
    infinite bounds and tol=1e-6 it raises on ~14 % of heavy-tailed Student-t mixtures, and tol=None fails on an
    operator-precedence bug at L114."""
    u = 0.5 * (QN + 1.0)
    w = 0.5 * QW
    locs, scales = _anchors(rep, e, center)
    spread = _spread(rep, e)
    pts = np.concatenate([y[:, None], locs], 1)                      # [n, K+1] breakpoints
    sc = np.concatenate([spread[:, None], scales], 1)
    order = np.argsort(pts, 1)
    pts = np.take_along_axis(pts, order, 1)
    sc = np.maximum(np.take_along_axis(sc, order, 1), 1e-9)

    def integrand(x):                                                 # x [n, m]
        F = measured_cdf(rep, x, e)
        return np.where(x < y[:, None], F ** 2, (1 - F) ** 2)

    total = np.zeros_like(y)
    t = u / (1 - u)
    jac_t = 1 / (1 - u) ** 2
    total += (integrand(pts[:, :1] - sc[:, :1] * t) * sc[:, :1] * jac_t * w).sum(1)       # left tail
    total += (integrand(pts[:, -1:] + sc[:, -1:] * t) * sc[:, -1:] * jac_t * w).sum(1)    # right tail
    for i in range(pts.shape[1] - 1):
        lo, hi = pts[:, i:i + 1], pts[:, i + 1:i + 2]
        half = 0.5 * (hi - lo)
        for p, s_, sign in ((lo, sc[:, i:i + 1], 1.0), (hi, sc[:, i + 1:i + 2], -1.0)):
            ln = np.log1p(half / s_)
            g = np.exp(u * ln)
            x = p + sign * s_ * (g - 1)
            total += (integrand(x) * s_ * ln * g * w).sum(1)
    return total


def _row_uniforms(row_offset: int, n: int, m: int) -> np.ndarray:
    """[n, 2, m] uniforms whose value for global row i = row_offset + k depends only on (SEED, i): each row has its
    own generator ``default_rng([SEED, i])``, so the cross-check is independent of the evaluation chunk size."""
    u = np.empty((n, 2, m))
    for k in range(n):
        u[k] = np.random.default_rng([SEED, row_offset + k]).random((2, m))
    return u


def crps_library(rep: dict, y: np.ndarray, e: np.ndarray, rng=None, *, row_offset: int = 0) -> np.ndarray:
    """Independent library value of the same CRPS (scoringrules 0.11.0):
      crps_normal   https://github.com/frazane/scoringrules/blob/0.11.0/scoringrules/_crps.py#L2133-L2178
                    (closed form https://github.com/frazane/scoringrules/blob/0.11.0/scoringrules/core/crps/_closed.py#L687-L703)
      crps_mixnorm  scoringrules/_crps.py (Gaussian mixture closed form; Grimit et al. 2006 QJRMS 132:2925)
      crps_t        scoringrules/_crps.py (Student-t closed form; Jordan, Krueger & Lerch 2019 JSS 90(12))
      crps_ensemble(estimator="pwm")  https://github.com/frazane/scoringrules/blob/0.11.0/scoringrules/core/crps/_approx.py#L62-L73
                    (= "fair", Ferro 2014; NOT the default "qd", which is the biased empirical-CDF estimator)
    Student-t mixtures with K > 1 have no closed form: 2,000 draws per row + the pwm estimator; the draws of global
    row i are a deterministic function of (SEED, i) (``_row_uniforms``), so the value does not depend on how the
    rows are chunked (2026-10-26 fix).  ``rng`` is accepted for backward compatibility and ignored."""
    form = rep["form"]
    if form == "gaussian":
        return np.asarray(scoringrules.crps_normal(y, rep["mean"], np.hypot(rep["std"], e)))
    if form == "atoms":
        a = rep["atoms"]
        return np.asarray(scoringrules.crps_mixnorm(y, a, np.broadcast_to(e[:, None], a.shape)))
    s = np.hypot(rep["scale"], e[:, None])
    if rep["df"] is None:
        return np.asarray(scoringrules.crps_mixnorm(y, rep["loc"], s, np.exp(rep["log_w"])))
    if rep["loc"].shape[1] == 1:
        return np.asarray(scoringrules.crps_t(y, rep["df"][:, 0], rep["loc"][:, 0], s[:, 0]))
    n = len(y)
    u = _row_uniforms(row_offset, n, CROSSCHECK_DRAWS)
    comp = (u[:, 0, :, None] > np.cumsum(np.exp(rep["log_w"]), 1)[:, None, :-1]).sum(-1)
    z = scipy.stats.t.ppf(u[:, 1, :], df=np.take_along_axis(rep["df"], comp, 1))
    draws = np.take_along_axis(rep["loc"], comp, 1) + np.take_along_axis(s, comp, 1) * z
    return np.asarray(scoringrules.crps_ensemble(y, draws, estimator="pwm"))


def mixture_nll(rep: dict, y: np.ndarray, e: np.ndarray) -> np.ndarray:
    """-log sum_k w_k f_k(y), f_k = scipy.stats.t / norm pdf with scale hypot(s_k, e).
    scipy.stats.t._logpdf https://github.com/scipy/scipy/blob/v1.18.0/scipy/stats/_continuous_distns.py#L8065-L8074
    scipy.stats.norm._logpdf https://github.com/scipy/scipy/blob/v1.18.0/scipy/stats/_continuous_distns.py#L427-L428
    (location/scale Jacobian: rv_continuous.logpdf
    https://github.com/scipy/scipy/blob/v1.18.0/scipy/stats/_distn_infrastructure.py#L2093-L2134)
    scipy.special.logsumexp https://github.com/scipy/scipy/blob/v1.18.0/scipy/special/_logsumexp.py#L16-L160"""
    s = np.hypot(rep["scale"], e[:, None])
    comp = (scipy.stats.norm.logpdf(y[:, None], rep["loc"], s) if rep["df"] is None
            else scipy.stats.t.logpdf(y[:, None], rep["df"], rep["loc"], s))
    return -scipy.special.logsumexp(rep["log_w"] + comp, axis=1)


def crps_empirical(atoms: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Exact CRPS of the empirical CDF of equal-weight atoms (no convolution): E|X - y| - 1/2 E|X - X'| with
    E|X - X'| = 2/M^2 sum_i (2 i - M - 1) x_(i) over the sorted atoms (Gneiting & Raftery 2007 eq. 21; the "nrg"
    estimator of scoringrules.crps_ensemble, O(M log M) here; the library crosscheck uses its equivalent "qd" formulation).  Tested equal to scoringrules in tests/test_metrics.py."""
    a = np.sort(np.asarray(atoms, dtype=np.float64)-y[:, None], 1)
    m = a.shape[1]
    term1 = np.abs(a).mean(1)
    coef = (2 * np.arange(1, m + 1) - m - 1).astype(np.float64)
    term2 = (a * coef).sum(1) * (2.0 / m ** 2)
    return np.maximum(term1 - 0.5 * term2, 0.0)


def scored_quantiles(rep: dict, e: np.ndarray, levels: np.ndarray = PINBALL_LEVELS, exact_atoms: bool = False) -> np.ndarray:
    """Quantiles [n, L] of the SCORED predictive (measured-value CDF with the error treatment already in ``e``):
    Gaussian closed form; equal-weight atoms with no convolution -> the left inverse of the empirical CDF
    (inverted_cdf, no linear interpolation across atoms); otherwise bisection on ``measured_cdf`` (80 halvings)."""
    levels = np.asarray(levels, dtype=np.float64)
    if rep["form"] == "gaussian":
        return rep["mean"][:, None] + np.hypot(rep["std"], e)[:, None] * scipy.stats.norm.ppf(levels)[None, :]
    if rep["form"] == "atoms" and (exact_atoms or np.all(e == 0)):
        return np.quantile(np.asarray(rep["atoms"], dtype=np.float64), levels, axis=1, method="inverted_cdf").T
    locs, scales = _anchors(rep, e, None)
    lo = (locs - 50 * scales).min(1)
    hi = (locs + 50 * scales).max(1)
    lo = np.repeat(lo[:, None], len(levels), 1); hi = np.repeat(hi[:, None], len(levels), 1)
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        f = measured_cdf(rep, mid, e)
        lo, hi = np.where(f < levels[None, :], mid, lo), np.where(f < levels[None, :], hi, mid)
    return 0.5 * (lo + hi)


def pinball(qs: np.ndarray, y: np.ndarray, levels: np.ndarray = PINBALL_LEVELS) -> np.ndarray:
    """Mean over levels of rho_tau(y - q_tau), rho_tau(u) = u (tau - 1[u < 0]); [n]."""
    u = y[:, None] - qs
    return (u * (levels[None, :] - (u < 0))).mean(1)


# --------------------------------------------------------------------------------------------- validation

def _array(value, name, shape=None):
    value = np.asarray(value, dtype=np.float64)
    if shape is not None and value.shape != shape:
        raise ValueError(f"{name} must have shape {shape}, got {value.shape}")
    if not np.isfinite(value).all():
        raise ValueError(f"{name} must contain only finite values")
    return value


def validate_inputs(rep, y, e, noise):
    y = _array(y, "y")
    if y.ndim != 1 or y.size == 0:
        raise ValueError("evaluation needs a nonempty one-dimensional target array")
    e = _array(e, "measurement error", y.shape)
    if (e < 0).any():
        raise ValueError("measurement errors must be nonnegative")
    if noise not in NOISE:
        raise ValueError(f"noise must be one of {NOISE}")
    if not isinstance(rep, dict) or rep.get("form") not in FORMS:
        raise ValueError(f"form must be one of {FORMS}")
    form, n = rep["form"], y.size
    result = {"form": form}
    if form == "mixture":
        loc = _array(rep["loc"], "mixture loc")
        if loc.ndim != 2 or loc.shape[0] != n or loc.shape[1] < 1:
            raise ValueError("mixture loc must have nonempty shape [N,K]")
        scale = _array(rep["scale"], "mixture scale", loc.shape)
        if (scale < 0).any() or (noise != "fold" and (scale == 0).any()):
            raise ValueError("mixture scales must be nonnegative, and positive without folded error")
        log_w = np.asarray(rep["log_w"], dtype=np.float64)
        if log_w.shape != loc.shape or np.isnan(log_w).any() or np.isposinf(log_w).any():
            raise ValueError("mixture log weights must match [N,K] and be finite or -inf")
        normalizer = scipy.special.logsumexp(log_w, axis=1, keepdims=True)
        if not np.isfinite(normalizer).all() or (np.abs(normalizer) > 1e-5).any():
            raise ValueError("mixture log weights must describe normalized probabilities")
        df = rep.get("df")
        if df is not None:
            df = _array(df, "Student-t df", loc.shape)
            if (df <= 1).any():
                raise ValueError("Student-t df must exceed one for the reported predictive mean")
        result.update(loc=loc, scale=scale, log_w=log_w-normalizer, df=df)
        floored = rep.get("df_floored")
        if floored is not None:
            floored = np.asarray(floored)
            if floored.shape != loc.shape or floored.dtype.kind != "b":
                raise ValueError("df_floored must be a boolean [N,K] array")
            result["df_floored"] = floored
    elif form == "gaussian":
        mean, std = _array(rep["mean"], "Gaussian mean", (n,)), _array(rep["std"], "Gaussian std", (n,))
        if (std < 0).any() or (noise != "fold" and (std == 0).any()):
            raise ValueError("Gaussian std must be nonnegative, and positive without folded error")
        result.update(mean=mean, std=std)
    elif form == "quantiles":
        q = _array(rep["q"], "quantile knots")
        if q.ndim != 2 or q.shape[0] != n or q.shape[1] < 2:
            raise ValueError("quantile knots must have shape [N,L>=2]")
        levels = _array(rep["levels"], "quantile levels", (q.shape[1],))
        if not ((levels > 0).all() and (levels < 1).all() and (np.diff(levels) > 0).all()):
            raise ValueError("quantile levels must strictly increase inside (0,1)")
        result.update(q=q, levels=levels)
    elif form == "samples":
        if noise != "included":
            raise ValueError("sample exports require noise='included'; folding samples with a native un-convolved NLL is unsupported")
        atoms = _array(rep["samples"], "samples")
        if atoms.ndim != 2 or atoms.shape[0] != n or atoms.shape[1] < 1:
            raise ValueError("samples must have shape [N,M>=1]")
        result["samples"] = atoms
        if rep.get("native_logpdf") is not None:
            result["native_logpdf"] = _array(rep["native_logpdf"], "native_logpdf", (n,))
    else:
        result["point"] = _array(rep["point"], "point", (n,))
    return result, y, e


# --------------------------------------------------------------------------------------------- per-target rows

def evaluate(rep: dict, y, e, *, chunk: int = 2048, noise: str = "fold") -> dict:
    """Evaluate a nonempty measured-target batch under an explicit export/noise convention.

    ``samples`` supports measured draws only (noise='included'); native_logpdf is
    optional, and its absence leaves NLL unavailable. No density is invented from
    a finite ensemble. Native quantile CDF/mean/quantiles are analytic for the
    declared interpolation; its CRPS is approximated by 999 deterministic atoms.
    ``median`` always equals the scored q_0.5. Coverage uses inclusive quantile
    intervals, which remain well-defined for atoms/ties; empirical PIT is mid-PIT.
    """
    rep, y, error = validate_inputs(rep, y, e, noise)
    if type(chunk) is not int or chunk < 1:
        raise ValueError("chunk must be a positive integer")
    fold, form, n = noise == "fold", rep["form"], y.size
    e = np.maximum(error, ERROR_FLOOR) if fold else np.zeros_like(error)
    out = {k: np.full(n, np.nan) for k in ("nll", "crps", "crps_library", "mean", "median", "pit", "pinball", "in68", "in95")}
    out["q"] = np.full((n, len(PINBALL_LEVELS)), np.nan)
    out["interval68"], out["interval95"] = np.full((n, 2), np.nan), np.full((n, 2), np.nan)
    for key in ("nll_capped", "quantile_regularized", "quantile_precision_adjusted", "quantile_rearranged"):
        out[key] = np.zeros(n, dtype=bool)
    out["error_floored"] = (error < ERROR_FLOOR) if fold and form != "point" else np.zeros(n, dtype=bool)
    # df underflow guard diagnostics (decode.py): per target, the number of floored components and their largest weight
    out["df_floored"] = np.zeros(n, dtype=bool)
    out["df_floored_components"] = np.zeros(n, dtype=np.int64)
    out["df_floored_weight"] = np.zeros(n, dtype=np.float64)
    if form == "mixture" and rep.get("df_floored") is not None:
        fl = rep["df_floored"]
        out["df_floored"] = fl.any(1)
        out["df_floored_components"] = fl.sum(1)
        out["df_floored_weight"] = np.where(fl, np.exp(rep["log_w"]), 0.0).max(1)
    step = chunk if form in ("mixture", "gaussian", "point") else min(chunk, 128)
    for a in range(0, n, step):
        b = min(a+step, n)
        yy, ee = y[a:b], e[a:b]
        sub = {k: (v[a:b] if isinstance(v, np.ndarray) and k != "levels" else v) for k,v in rep.items()}
        if form == "point":
            out["crps"][a:b] = out["crps_library"][a:b] = np.abs(yy-sub["point"])
            out["mean"][a:b] = out["median"][a:b] = sub["point"]
            continue
        native_q = None
        if form == "mixture":
            out["nll"][a:b] = mixture_nll(sub, yy, ee)
            out["mean"][a:b] = (np.exp(sub["log_w"])*sub["loc"]).sum(1)
            cdf_rep = sub
        elif form == "gaussian":
            out["nll"][a:b] = -scipy.stats.norm.logpdf(yy, loc=sub["mean"], scale=np.hypot(sub["std"], ee))
            out["mean"][a:b] = sub["mean"]
            cdf_rep = sub
        elif form == "quantiles":
            q = np.sort(sub["q"], axis=1)
            out["quantile_rearranged"][a:b] = (q != sub["q"]).any(1)
            if fold:
                nll, diagnostics = quantile_nll(q, rep["levels"], yy, ee, return_diagnostics=True)
                wf = None
            else:
                nll, diagnostics = quantile_nll_native(q, rep["levels"], yy, return_diagnostics=True)
                wf = WIDTH_FLOOR
                native_q = quantile_inverse(q, rep["levels"], SCORED_LEVELS, width_floor=wf)
                out["pit"][a:b] = quantile_cdf_native(q, rep["levels"], yy, width_floor=wf)
            out["nll"][a:b] = nll
            for name, values in diagnostics.items():
                out[name][a:b] = values
            atoms = quantile_inverse(q, rep["levels"], (np.arange(N_ATOMS)+0.5)/N_ATOMS, width_floor=wf)
            out["mean"][a:b] = quantile_mean(q, rep["levels"], width_floor=wf)
            cdf_rep = {"form":"atoms", "atoms":atoms}
        else:
            if "native_logpdf" in sub:
                out["nll"][a:b] = -sub["native_logpdf"]
            out["mean"][a:b] = sub["samples"].mean(1)
            cdf_rep = {"form":"atoms", "atoms":sub["samples"]}
        if cdf_rep["form"] == "atoms" and not fold:
            at = cdf_rep["atoms"]
            out["crps"][a:b] = crps_empirical(at, yy)
            # Same empirical-CDF estimator (quantile decomposition), including one atom.
            # qd avoids the O(M^2) pairwise matrix of the equivalent nrg estimator.
            out["crps_library"][a:b] = np.asarray(scoringrules.crps_ensemble(np.zeros_like(yy), at-yy[:,None], estimator="qd"))
            if form == "samples":
                out["pit"][a:b] = (at < yy[:,None]).mean(1)+0.5*(at == yy[:,None]).mean(1)
            qs = native_q if native_q is not None else scored_quantiles(cdf_rep, ee, SCORED_LEVELS, exact_atoms=True)
        else:
            qs = scored_quantiles(cdf_rep, ee, SCORED_LEVELS)
            out["crps"][a:b] = crps_gauss_legendre(cdf_rep, yy, ee, center=qs[:,4])
            out["crps_library"][a:b] = crps_library(cdf_rep, yy, ee, row_offset=a)
            out["pit"][a:b] = measured_cdf(cdf_rep, yy[:,None], ee)[:,0]
        out["q"][a:b] = qs[:,:len(PINBALL_LEVELS)]
        out["median"][a:b] = qs[:,4]
        out["interval68"][a:b], out["interval95"][a:b] = qs[:,9:11], qs[:,11:13]
        out["in68"][a:b] = (yy >= qs[:,9]) & (yy <= qs[:,10])
        out["in95"][a:b] = (yy >= qs[:,11]) & (yy <= qs[:,12])
        out["pinball"][a:b] = pinball(out["q"][a:b], yy)
    required = ("crps", "crps_library", "mean", "median")
    if form != "point":
        required += ("pit", "q", "pinball", "interval68", "interval95")
    if form not in ("point", "samples") or (form == "samples" and "native_logpdf" in rep):
        required += ("nll",)
    for name in required:
        if not np.isfinite(out[name]).all():
            raise ValueError(f"{name} became non-finite; numeric range is unsupported, no partial score is returned")
    out["noise"] = noise
    out["semantics"] = {
        "protocol":"measured_flux_v3", "form":form, "noise":noise,
        "scored_target":"per_exposure", "export_target":"nightly_mean" if noise == "nightly_mean" else "per_exposure",
        "nightly_mean_on_exposure_approximation":noise == "nightly_mean",
        "measurement_error":"Student-t scale-inflation approximation" if form == "mixture" and rep["df"] is not None and fold else
                            ("Gaussian convolution once" if fold and form != "point" else "not added"),
        "quantile_interpolation_approximation":form == "quantiles",
        "quantile_crps_atom_count":N_ATOMS if form == "quantiles" else None,
        "quantile_cdf":"999-atom Gaussian mixture approximation" if form == "quantiles" and fold else
                       ("regularised interpolated CDF" if form == "quantiles" else None),
        "density_floor":DENSITY_FLOOR if form == "quantiles" else None,
        "width_floor":WIDTH_FLOOR if form == "quantiles" else None,
        "native_density_available":form != "point" and (form != "samples" or "native_logpdf" in rep),
        "sample_crps":"empirical CDF approximation, same quantile-decomposition crosscheck" if form == "samples" else None,
        "pit":"mid-PIT" if form == "samples" else ("unavailable" if form == "point" else "CDF at target"),
        "coverage":"inclusive central quantile intervals", "point_metrics":"RMSE at mean; MAE at scored median",
        "error_floor":ERROR_FLOOR if fold and form != "point" else None,
        "df_underflow_guard":"components with 1+softplus(raw_df) == 1.0 in float64 get df = 1 + 1e-12 (weights and "
                             "locations unchanged; counts and max weight reported)" if form == "mixture" else None,
    }
    return out


def summarize(rows: dict, y) -> dict:
    """RMSE uses the predictive mean; headline MAE uses the scored median.

    Legacy aliases are explicit: rmse=rmse_mean, mae=mae_median. mae_mean and
    rmse_median remain available. Undefined metrics become None, never JSON NaN.
    """
    y = _array(y, "summary targets")
    if y.ndim != 1 or not y.size:
        raise ValueError("cannot summarize an empty target set")
    n = y.size
    def average(name):
        value = np.asarray(rows[name], dtype=np.float64)
        if value.shape != (n,):
            raise ValueError(f"summary row {name} must have shape [N]")
        if np.isnan(value).all():
            return None
        if not np.isfinite(value).all():
            raise ValueError(f"summary row {name} mixes unavailable/nonfinite and valid values")
        return float(value.mean())
    def optional_points(name):
        value = np.asarray(rows[name], dtype=np.float64)
        if value.shape != (n,):
            raise ValueError(f"summary row {name} must have shape [N]")
        if np.isnan(value).all():
            if not rows.get("semantics", {}).get("native_nll_only", False):
                raise ValueError("unavailable predictive mean/median require explicit native_nll_only semantics")
            return None
        if not np.isfinite(value).all():
            raise ValueError(f"summary row {name} mixes unavailable/nonfinite and valid values")
        return value
    mean, median = optional_points("mean"), optional_points("median")
    q = np.asarray(rows.get("q", np.full((n,9), np.nan)), dtype=np.float64)
    if q.shape != (n,9):
        raise ValueError("summary quantiles must have shape [N,9]")
    if np.isnan(q).all():
        by_level = None
    else:
        if not np.isfinite(q).all():
            raise ValueError("summary quantiles contain nonfinite values")
        residual = y[:,None]-q
        by_level = [float(v) for v in (residual*(PINBALL_LEVELS[None,:]-(residual < 0))).mean(0)]
    rmse_mean = None if mean is None else float(sklearn.metrics.root_mean_squared_error(y, mean))
    mae_median = None if median is None else float(sklearn.metrics.mean_absolute_error(y, median))
    result = {"n":n, "nll":average("nll"), "crps":average("crps"), "crps_library_crosscheck":average("crps_library"),
              "pinball":average("pinball") if "pinball" in rows else None, "pinball_by_level":by_level,
              "noise":rows.get("noise","fold"), "rmse":rmse_mean, "rmse_mean":rmse_mean,
              "mae":mae_median, "mae_median":mae_median,
              "mae_mean":None if mean is None else float(sklearn.metrics.mean_absolute_error(y,mean)),
              "rmse_median":None if median is None else float(sklearn.metrics.root_mean_squared_error(y,median)),
              "picp68":average("in68") if "in68" in rows else None,
              "picp95":average("in95") if "in95" in rows else None,
              "semantics":rows.get("semantics",{})}
    for name in ("nll_capped", "quantile_regularized", "quantile_precision_adjusted", "quantile_rearranged", "error_floored",
                 "df_floored"):
        flags = np.asarray(rows.get(name, np.zeros(n,bool)))
        if flags.shape != (n,) or flags.dtype != np.bool_:
            raise ValueError(f"{name} must be a boolean [N] array")
        result[name+"_count"] = int(flags.sum())
        result[name+"_fraction"] = float(flags.mean())
    comps = np.asarray(rows.get("df_floored_components", np.zeros(n, np.int64)))
    wmax = np.asarray(rows.get("df_floored_weight", np.zeros(n)), dtype=np.float64)
    if comps.shape != (n,) or wmax.shape != (n,) or not np.isfinite(wmax).all():
        raise ValueError("df_floored_components/df_floored_weight must be finite [N] arrays")
    result["df_floored_component_count"] = int(comps.sum())
    result["df_floored_max_weight"] = float(wmax.max()) if n else 0.0
    return result


def write_rows(out: Path, keys, y, e, rows: dict, info: dict) -> dict:
    """Write per-target arrays and strict JSON metadata using atomic file replacement."""
    from .provenance import atomic_savez, atomic_write_json, scorer_digest
    y = _array(y,"write targets")
    e = _array(e,"write errors",y.shape)
    if y.ndim != 1 or not y.size or (e < 0).any():
        raise ValueError("write_rows needs nonempty targets and nonnegative errors")
    keys = [tuple(k) for k in keys]
    if len(keys) != len(y) or any(len(k) != 3 for k in keys):
        raise ValueError("prediction keys must be unique triples, one per target")
    for obj, step, target in keys:
        if not isinstance(obj, (str, np.str_)) or not obj.strip():
            raise ValueError("prediction object_id must be a nonempty string")
        for value in (step, target):
            if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < 0:
                raise ValueError("prediction step and j must be nonnegative integers")
    if len(set(keys)) != len(keys):
        raise ValueError("prediction keys must be unique triples, one per target")
    summary = summarize(rows,y)
    arrays = {k:v for k,v in rows.items() if isinstance(v,np.ndarray)}
    if any(v.shape[:1] != (len(y),) for v in arrays.values()):
        raise ValueError("every saved array must align with target rows")
    metadata = {**info,"noise":rows.get("noise","fold"),"semantics":rows.get("semantics",{}),
                "libraries":library_versions(),"scorer_digest":scorer_digest()}
    out = Path(out)
    out.mkdir(parents=True,exist_ok=True)
    atomic_savez(out/"eval_rows.npz",object_id=np.array([str(k[0]) for k in keys]),
                 step=np.array([int(k[1]) for k in keys]),j=np.array([int(k[2]) for k in keys]),y=y,e=e,**arrays,
                 info=np.array(json.dumps(metadata,sort_keys=True,allow_nan=False)))
    atomic_write_json(out/"eval_summary.json",{"info":metadata,"overall":summary,"libraries":library_versions()})
    return summary
