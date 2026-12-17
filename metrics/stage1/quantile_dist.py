"""Interpolated-quantile predictive distribution (piecewise-linear CDF through the native quantile knots, exponential
tails through the two outermost quantiles on each side), used by the ``quantiles`` form of ``metrics.stage1``.

No library implements this density; it is the documented density method for forecasts given only as quantiles.
NLL from it is an approximation and is flagged as such.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.special import log_ndtr, logsumexp, ndtr

WIDTH_FLOOR = 1e-3  # nMgy; guard for the tail rate when two outer quantiles coincide


def tail_rates(w: np.ndarray, tau: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    lam = math.log(float(tau[1] / tau[0])) / np.maximum(w[:, :1], WIDTH_FLOOR)
    mu = math.log(float((1 - tau[-2]) / (1 - tau[-1]))) / np.maximum(w[:, -1:], WIDTH_FLOOR)
    return lam, mu


def quantile_nll(q: np.ndarray, levels: np.ndarray, y: np.ndarray, err: np.ndarray) -> np.ndarray:
    """-log density at y of (interpolated quantile distribution (x) N(0, err^2)); q [N, L] sorted along L."""
    q = np.asarray(q, np.float64); tau = np.asarray(levels, np.float64)
    y = np.asarray(y, np.float64)[:, None]; e = np.maximum(np.asarray(err, np.float64), 1e-6)[:, None]
    w = q[:, 1:] - q[:, :-1]
    mass = (tau[1:] - tau[:-1])[None, :]
    a, b = q[:, :-1], q[:, 1:]
    za, zb = (y - a) / e, (y - b) / e
    with np.errstate(divide="ignore", invalid="ignore"):
        seg_wide = mass * (ndtr(za) - ndtr(zb)) / np.maximum(w, 1e-12)
    seg_narrow = mass * np.exp(-0.5 * za ** 2) / (e * math.sqrt(2 * math.pi))
    seg = np.clip(np.where(w > 1e-6 * e, seg_wide, seg_narrow), 0, None).sum(1, keepdims=True)
    lam, mu = tail_rates(w, tau)
    q1, qk = q[:, :1], q[:, -1:]
    ll_left = math.log(tau[0]) + np.log(lam) + lam * (y - q1) + 0.5 * (lam * e) ** 2 + log_ndtr((q1 - y) / e - lam * e)
    ll_right = (math.log(1 - tau[-1]) + np.log(mu) - mu * (y - qk) + 0.5 * (mu * e) ** 2
                + log_ndtr((y - qk) / e - mu * e))
    return -logsumexp(np.concatenate([np.log(np.maximum(seg, 1e-300)), ll_left, ll_right], 1), axis=1)


def quantile_inverse(q: np.ndarray, levels: np.ndarray, u: np.ndarray) -> np.ndarray:
    """Inverse CDF of the interpolated distribution at levels u [M] -> [N, M]."""
    q = np.asarray(q, np.float64); tau = np.asarray(levels, np.float64); u = np.asarray(u, np.float64)
    w = q[:, 1:] - q[:, :-1]
    lam, mu = tail_rates(w, tau)
    j = np.clip(np.searchsorted(tau, u, side="right"), 1, len(tau) - 1) - 1
    frac = np.clip((u - tau[j]) / (tau[j + 1] - tau[j]), 0, 1)
    mid = q[:, j] + frac[None, :] * (q[:, j + 1] - q[:, j])
    left = q[:, :1] + np.log(u / tau[0])[None, :] / lam
    right = q[:, -1:] - np.log((1 - u) / (1 - tau[-1]))[None, :] / mu
    return np.where(u[None, :] < tau[0], left, np.where(u[None, :] > tau[-1], right, mid))
