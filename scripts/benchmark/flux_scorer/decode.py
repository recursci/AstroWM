"""Decode AstroWM/shared-head archives without importing a model, checkpoint, or PyTorch."""
from __future__ import annotations

import numpy as np
from scipy.special import logsumexp

DF_FLOOR_EPS = 1e-12   # df floor for components whose 1 + softplus(raw_df) underflows to exactly 1.0


def mixture_from_params(params, family: str = "student_t", df: float | None = None,
                        scale: float = 100.0) -> dict:
    """Raw [N,3K or 4K] readout parameters to physical-flux mixture components.

    Matches the existing decoder: scale = softplus(raw_scale)+1e-4;
    learned Student-t degrees of freedom = 1+softplus(raw_df). The archive's
    ``flux_scale`` multiplies both locations and scales, never the mixture weights.
    Reported measurement error is not included here; the scoring policy adds it once.
    """
    p = np.asarray(params, dtype=np.float64)
    if p.ndim != 2 or p.shape[0] == 0 or p.shape[1] == 0 or not np.isfinite(p).all():
        raise ValueError("params must be a nonempty finite [N,P] array")
    if family not in ("gaussian", "student_t"):
        raise ValueError("family must be gaussian or student_t")
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("flux_scale must be finite and positive")
    if family == "gaussian" and df is not None:
        raise ValueError("a Gaussian mixture has no degrees of freedom")
    if df is not None and (not np.isscalar(df) or not np.isfinite(df) or df <= 1):
        raise ValueError("fixed Student-t df must be finite and greater than one")
    chunks = 4 if family == "student_t" and df is None else 3
    if p.shape[1] % chunks:
        raise ValueError(f"parameter width must be divisible by {chunks}")
    parts = np.split(p, chunks, axis=1)
    logits, means, raw_scale = parts[:3]
    locations = means * scale
    scales = (np.logaddexp(0.0, raw_scale) + 1e-4) * scale
    nu = None
    log_w = logits - logsumexp(logits, axis=1, keepdims=True)
    df_floored = np.zeros(means.shape, dtype=bool)
    if family == "student_t":
        if df is None:
            softplus = np.logaddexp(0.0, parts[3])
            nu = 1.0 + softplus
            # Numerical guard (2026-10-26, user/leader decision): a learned raw_df so negative that
            # 1 + softplus(raw_df) rounds to exactly 1.0 in float64 is a floating-point underflow, not a
            # modelled df = 1.  Such components keep their weight and location and get df = 1 + DF_FLOOR_EPS;
            # the rows report how many targets/components were affected and the largest affected weight.
            df_floored = nu <= 1.0
            nu = np.where(df_floored, 1.0 + DF_FLOOR_EPS, nu)
        else:
            nu = np.full_like(means, float(df))
        if np.any(nu <= 1):
            raise ValueError("Student-t df must exceed one")
    if not np.isfinite(locations).all() or not np.isfinite(scales).all():
        raise ValueError("physical-flux parameters overflow")
    return {"form": "mixture", "log_w": log_w, "loc": locations, "scale": scales, "df": nu,
            "df_floored": df_floored}
