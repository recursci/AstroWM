"""Paired object-level bootstrap of a per-target metric difference (the estimator preregistered for the AstroWM
BTS Test primary endpoint): objects are resampled with replacement; the pooled Δ is the target-weighted mean of
per-target differences; the object-averaged Δ is reported alongside.  Seed 20260929, 2,000 replicates.
Resampling: numpy.random.Generator.integers (NumPy 2.5.2); interval: numpy.quantile (method "linear")
https://github.com/numpy/numpy/blob/v2.5.2/numpy/lib/_function_base_impl.py#L4268-L4511."""

from __future__ import annotations

import numpy as np


def paired_object_bootstrap(object_ids, a, b, *, seed: int = 20260929, replicates: int = 2000) -> dict | None:
    """Δ = a - b per target (negative: model a better); returns None if either side has an undefined value."""
    a = np.asarray(a, dtype=np.float64); b = np.asarray(b, dtype=np.float64)
    if a.ndim != 1 or b.shape != a.shape or len(object_ids) != len(a):
        raise ValueError("object ids and paired metric rows must align")
    if not a.size or not np.isfinite(a).all() or not np.isfinite(b).all():
        return None
    if type(replicates) is not int or replicates < 1:
        raise ValueError("replicates must be a positive integer")
    oids = np.asarray(object_ids)
    uniq, inv = np.unique(oids, return_inverse=True)
    diffs = np.bincount(inv, weights=a - b)
    counts = np.bincount(inv).astype(np.float64)
    rng = np.random.default_rng(seed)
    pooled, averaged = [], []
    for _ in range(replicates):
        s = rng.integers(0, len(uniq), size=len(uniq))
        pooled.append(float(diffs[s].sum() / counts[s].sum()))
        averaged.append(float((diffs[s] / counts[s]).mean()))
    return {"pooled_per_target_delta": float(diffs.sum() / counts.sum()),
            "pooled_95_percentile_ci": [float(x) for x in np.quantile(pooled, [.025, .975])],
            "object_averaged_delta": float((diffs / counts).mean()),
            "object_averaged_95_percentile_ci": [float(x) for x in np.quantile(averaged, [.025, .975])],
            "objects": int(len(uniq)), "targets": int(counts.sum())}
