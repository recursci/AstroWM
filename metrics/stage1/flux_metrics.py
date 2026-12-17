"""Shared per-target evaluation of probabilistic flux forecasts (one code path for every model).

Every model is reduced to one predictive representation of the TRUE (noise-free) target value; every metric is then
computed by the same functions below.  Units: whatever the inputs use (AstroWM: difference flux in nMgy).

Representations (dicts with key "form")
  mixture    {"log_w", "loc", "scale", "df"}  [n, K] arrays; df None => Gaussian components, else Student-t
  gaussian   {"mean", "std"}                   [n]
  quantiles  {"q" [n, L], "levels" [L]}        interpolated-quantile distribution (quantile_dist.py), represented
                                               by N_ATOMS equal-mass atoms at levels (j - 0.5) / N_ATOMS
  samples    {"samples" [n, M], optional "native_logpdf" [n]}  equal-weight true-value draws
  point      {"point" [n]}                     point forecast only

NLL of every parametric form is computed with scipy.stats log-densities (norm / t logpdf, mixtures via
scipy.special.logsumexp); samples use the empirical predictive convolved with the reported Gaussian error;
quantiles use their interpolated distribution. Native flow density is a separate, unscored diagnostic.

Measurement-error convention (every form): the scored predictive is that of the MEASURED value y = truth + noise,
noise ~ N(0, e^2) with e the target's reported uncertainty.  Exact convolution for Gaussian components, Gaussian
rows, sample atoms and quantile atoms; scale inflation to hypot(s, e) for Student-t components (the likelihood those
models are trained with). Sample NLL is a finite-sample approximation to the convolved model density and should be
checked for convergence in sample count, particularly when e is small. Point rows have no NLL and CRPS = |y - point|.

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

from .quantile_dist import quantile_inverse, quantile_nll

QN, QW = np.polynomial.legendre.leggauss(128)   # numpy.polynomial.legendre.leggauss (128 nodes)
N_ATOMS = 999
CROSSCHECK_DRAWS, SEED = 2000, 20261006
FORMS = ("mixture", "gaussian", "quantiles", "samples", "point")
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
            out[:, c:c + 16] = scipy.special.ndtr((x[:, c:c + 16, None] - a[:, None, :]) / e[:, None, None]).mean(-1)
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
    The tail substitution is the standard one for CRPS quadrature; the breakpoints
    fix its loss of accuracy far from the predictive mass.
    Verified against scoringrules closed forms (crps_normal, crps_t, crps_mixnorm).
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


def crps_library(rep: dict, y: np.ndarray, e: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Independent library value of the same CRPS (scoringrules 0.11.0):
      crps_normal   https://github.com/frazane/scoringrules/blob/0.11.0/scoringrules/_crps.py#L2133-L2178
                    (closed form https://github.com/frazane/scoringrules/blob/0.11.0/scoringrules/core/crps/_closed.py#L687-L703)
      crps_mixnorm  scoringrules/_crps.py (Gaussian mixture closed form; Grimit et al. 2006 QJRMS 132:2925)
      crps_t        scoringrules/_crps.py (Student-t closed form; Jordan, Krueger & Lerch 2019 JSS 90(12))
      crps_ensemble(estimator="pwm")  https://github.com/frazane/scoringrules/blob/0.11.0/scoringrules/core/crps/_approx.py#L62-L73
                    (= "fair", Ferro 2014; NOT the default "qd", which is the biased empirical-CDF estimator)
    Student-t mixtures with K > 1 have no closed form: 2,000 seeded draws + the pwm estimator."""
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
    comp = (rng.random((n, CROSSCHECK_DRAWS))[..., None] > np.cumsum(np.exp(rep["log_w"]), 1)[:, None, :-1]).sum(-1)
    z = scipy.stats.t.rvs(df=np.take_along_axis(rep["df"], comp, 1), size=(n, CROSSCHECK_DRAWS), random_state=rng)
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


def _mixture_median(rep: dict) -> np.ndarray:
    """Median of the true-value mixture: bisection on its CDF (80 halvings)."""
    zero = np.zeros(rep["loc"].shape[0])
    lo = (rep["loc"] - 50 * rep["scale"]).min(1)
    hi = (rep["loc"] + 50 * rep["scale"]).max(1)
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        f = measured_cdf(rep, mid[:, None], zero)[:, 0]
        lo, hi = np.where(f < 0.5, mid, lo), np.where(f < 0.5, hi, mid)
    return 0.5 * (lo + hi)


# --------------------------------------------------------------------------------------------- per-target rows
def evaluate(rep: dict, y, e, *, chunk: int = 2048) -> dict:
    """Per-target rows {nll, crps, crps_library, mean, median, pit} for one model."""
    y = np.asarray(y, dtype=np.float64)
    e = np.asarray(e, dtype=np.float64)
    if y.ndim != 1 or e.shape != y.shape or not len(y) or not np.isfinite(y).all() or not np.isfinite(e).all() or (e <= 0).any():
        raise ValueError("scoring requires nonempty finite targets and strictly positive measurement errors")
    form = rep["form"]
    if form not in FORMS:
        raise ValueError(form)
    rng = np.random.default_rng(SEED)
    n = len(y)
    out = {k: np.full(n, np.nan) for k in ("nll", "crps", "crps_library", "mean", "median", "pit")}
    if form == "samples" and "native_logpdf" in rep:
        native = np.asarray(rep["native_logpdf"], dtype=np.float64)
        if native.shape != (n,):
            raise ValueError("native_logpdf must align with targets")
        out["native_nll_unconvolved"] = -native  # never substituted for the measured-value NLL
    step = chunk if form in ("mixture", "gaussian", "point") else 128
    for a in range(0, n, step):
        b = min(a + step, n)
        yy, ee = y[a:b], e[a:b]
        sub = {k: (v[a:b] if isinstance(v, np.ndarray) and v.shape[:1] == (n,) else v) for k, v in rep.items()}
        if form == "point":
            p = np.asarray(sub["point"], dtype=np.float64)
            out["crps"][a:b] = out["crps_library"][a:b] = np.abs(yy - p)   # CRPS of a point forecast
            out["mean"][a:b] = out["median"][a:b] = p
            continue
        if form == "mixture":
            out["nll"][a:b] = mixture_nll(sub, yy, ee)
            out["mean"][a:b] = (np.exp(sub["log_w"]) * sub["loc"]).sum(1)
            out["median"][a:b] = _mixture_median(sub)
            cdf_rep = sub
        elif form == "gaussian":
            # scipy.stats.norm.logpdf (computed in log space; stable for any standardised residual).  Replaces
            # scoringrules.logs_normal, which forms the density first and underflows to +inf beyond ~38 sigma
            # computed in log space (stable for any standardised residual); applied identically to every model.
            # https://github.com/scipy/scipy/blob/v1.18.0/scipy/stats/_continuous_distns.py#L427-L428
            out["nll"][a:b] = -scipy.stats.norm.logpdf(yy, loc=sub["mean"], scale=np.hypot(sub["std"], ee))
            out["mean"][a:b] = out["median"][a:b] = sub["mean"]
            cdf_rep = sub
        elif form == "quantiles":
            q = np.sort(np.asarray(sub["q"], dtype=np.float64), 1)
            out["nll"][a:b] = quantile_nll(q, rep["levels"], yy, ee)                     # approximate, flagged
            atoms = quantile_inverse(q, rep["levels"], (np.arange(N_ATOMS) + 0.5) / N_ATOMS)
            out["mean"][a:b] = atoms.mean(1)
            out["median"][a:b] = quantile_inverse(q, rep["levels"], np.array([0.5]))[:, 0]
            cdf_rep = {"form": "atoms", "atoms": atoms}
        else:  # samples
            atoms = np.asarray(sub["samples"], dtype=np.float64)
            if atoms.ndim != 2 or atoms.shape[0] != b - a or not atoms.shape[1] or not np.isfinite(atoms).all():
                raise ValueError("samples must be finite [targets, draws] with at least one draw")
            out["nll"][a:b] = -(scipy.special.logsumexp(
                scipy.stats.norm.logpdf(yy[:, None], loc=atoms, scale=ee[:, None]), axis=1) - np.log(atoms.shape[1]))
            out["mean"][a:b] = atoms.mean(1)
            out["median"][a:b] = np.median(atoms, 1)
            cdf_rep = {"form": "atoms", "atoms": atoms}
        out["crps"][a:b] = crps_gauss_legendre(cdf_rep, yy, ee, center=out["median"][a:b])
        out["crps_library"][a:b] = crps_library(cdf_rep, yy, ee, rng)
        out["pit"][a:b] = measured_cdf(cdf_rep, yy[:, None], ee)[:, 0]
    return out


def summarize(rows: dict, y) -> dict:
    """Means over targets.  RMSE/MAE: sklearn.metrics (1.9.0)
    root_mean_squared_error https://github.com/scikit-learn/scikit-learn/blob/1.9.0/sklearn/metrics/_regression.py#L616-L691
    mean_absolute_error     https://github.com/scikit-learn/scikit-learn/blob/1.9.0/sklearn/metrics/_regression.py#L225-L309
    PICP: fraction of PIT values in [0.16, 0.84] / [0.025, 0.975] (central 68 % / 95 % intervals)."""
    y = np.asarray(y, dtype=np.float64)
    pit = rows["pit"]

    def mean_or_none(x):
        return None if np.isnan(x).all() else float(np.mean(x))
    return {"n": int(len(y)), "nll": mean_or_none(rows["nll"]), "crps": float(np.mean(rows["crps"])),
            "crps_library_crosscheck": float(np.mean(rows["crps_library"])),
            "rmse": float(sklearn.metrics.root_mean_squared_error(y, rows["mean"])),
            "mae": float(sklearn.metrics.mean_absolute_error(y, rows["mean"])),
            "rmse_median": float(sklearn.metrics.root_mean_squared_error(y, rows["median"])),
            "mae_median": float(sklearn.metrics.mean_absolute_error(y, rows["median"])),
            "picp68": None if np.isnan(pit).all() else float(np.mean((pit >= 0.16) & (pit <= 0.84))),
            "picp95": None if np.isnan(pit).all() else float(np.mean((pit >= 0.025) & (pit <= 0.975)))}


def write_rows(out: Path, keys, y, e, rows: dict, info: dict) -> dict:
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    summary = summarize(rows, y)
    np.savez_compressed(out / "eval_rows.npz", object_id=np.array([str(k[0]) for k in keys]),
                        step=np.array([int(k[1]) for k in keys]), j=np.array([int(k[2]) for k in keys]),
                        y=np.asarray(y, float), e=np.asarray(e, float), **rows,
                        info=np.array(json.dumps({**info, "libraries": library_versions()}, default=str)))
    (out / "eval_summary.json").write_text(json.dumps({"info": info, "overall": summary,
                                                       "libraries": library_versions()}, indent=4, default=str) + "\n")
    return summary
