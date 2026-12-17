"""Paired object-cluster bootstrap; pooled targets and equal-weight objects are both reported."""
from __future__ import annotations

import numpy as np


def paired_object_bootstrap(object_ids, a, b, *, seed: int = 20260929,
                            replicates: int = 2000) -> dict | None:
    """Delta = a-b. Undefined metrics return None; malformed input is never silently filtered."""
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    ids = np.asarray(object_ids)
    if a.ndim != 1 or a.size == 0 or b.shape != a.shape or ids.shape != a.shape:
        raise ValueError("object_ids, a and b must be matching nonempty 1-D arrays")
    if isinstance(replicates, (bool, np.bool_)) or not isinstance(replicates, (int, np.integer)) or replicates < 2:
        raise ValueError("replicates must be an integer >= 2")
    if np.isinf(a).any() or np.isinf(b).any():
        raise ValueError("infinite scores cannot be bootstrapped")
    if ids.dtype.kind in "fc" and not np.isfinite(ids).all():
        raise ValueError("object identifiers must be finite")
    if any(x is None or not str(x).strip() for x in ids.tolist()):
        raise ValueError("object identifiers must not be missing")
    if np.isnan(a).any() or np.isnan(b).any():
        return None
    uniq, inv = np.unique(ids.astype(str), return_inverse=True)
    with np.errstate(over="ignore", invalid="ignore"):
        difference = a - b
        diffs = np.bincount(inv, weights=difference)
    counts = np.bincount(inv).astype(np.float64)
    if not np.isfinite(difference).all() or not np.isfinite(diffs).all():
        raise ValueError("bootstrap differences exceed float64 range")
    rng = np.random.default_rng(seed)
    pooled, averaged = np.empty(replicates), np.empty(replicates)
    with np.errstate(over="ignore", invalid="ignore"):
        for i in range(replicates):
            selected = rng.integers(0, len(uniq), size=len(uniq))
            pooled[i] = diffs[selected].sum() / counts[selected].sum()
            averaged[i] = (diffs[selected] / counts[selected]).mean()
        pooled_delta = float(diffs.sum() / counts.sum())
        averaged_delta = float((diffs / counts).mean())
    if not (np.isfinite(pooled).all() and np.isfinite(averaged).all()
            and np.isfinite(pooled_delta) and np.isfinite(averaged_delta)):
        raise ValueError("bootstrap aggregation exceeds float64 range")
    return {"pooled_per_target_delta": pooled_delta,
            "pooled_95_percentile_ci": np.quantile(pooled, [0.025, 0.975]).tolist(),
            "object_averaged_delta": averaged_delta,
            "object_averaged_95_percentile_ci": np.quantile(averaged, [0.025, 0.975]).tolist(),
            "objects": int(len(uniq)), "targets": int(counts.sum()),
            "seed": int(seed), "replicates": int(replicates)}
