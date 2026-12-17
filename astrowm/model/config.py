"""Configuration and shared contracts of the world model."""
from __future__ import annotations

import math
from dataclasses import dataclass

QUERY_NAMES = ("band", "depth_5sigma", "seeing_psf", "exposure", "instrument_id")
# Options recorded in the released checkpoints and configuration files. This package implements the value listed
# here for each of them; ``ModelConfig.from_dict`` accepts these entries and refuses any other value.
RECORDED_OPTIONS = {"long_term": "surprise", "prior_loss": "one_step", "training_targets": "manifest",
                    "max_targets_per_step": 0, "recurrence": "carry", "state_norm": "layernorm"}


class ModelContractError(ValueError):
    """A tensor or schema violates a locked AstroWM semantic invariant."""


@dataclass(frozen=True)
class ModelConfig:
    d: int = 256                 # model width (record / short-term / long-term / state)
    image_dim: int = 256
    photo_dim: int = 32
    cond_dim: int = 32
    time_dim: int = 32
    context_dim: int = 64
    window: int = 16             # L: records in the short-term window (current record included); L ≥ N = full history
    layers: int = 4
    heads: int = 4
    ffn: int = 1024
    dropout: float = 0.0         # dropout inside the window Transformer (attention / FFN)
    theta_rate_init: float = 0.31      # write gate θ = 1 − (1 + r)^(−softplus(k_θ)); θ(0) = 0, θ(3) ≈ 0.35 at init
    alpha_timescale_init_days: float = 10.0  # softplus(τ_α) at init: forget time constant
    mixtures: int = 3
    flux_scale: float = 100.0
    horizon_days: float = 30.0
    fourier_frequencies: int = 8
    cons_rho_min: float = 0.2
    cons_rho_max: float = 0.8
    max_grad_norm: float = 5.0
    # fixed data-contract fields (shared with the loader)
    host_channels: int = 3
    catalog_dim: int = 4
    max_k_local: int = 32        # unused (loader contract field)
    max_arrival_events: int = 1  # unused (loader contract field)

    def __post_init__(self):
        for key in ("d", "image_dim", "photo_dim", "cond_dim", "time_dim", "context_dim", "window", "layers",
                    "heads", "ffn", "mixtures", "fourier_frequencies", "host_channels", "catalog_dim"):
            v = getattr(self, key)
            if type(v) is not int or v < 1:
                raise ValueError(f"{key} must be a positive integer")
        if self.d % self.heads:
            raise ValueError("d must be divisible by heads")
        for key in ("flux_scale", "horizon_days", "max_grad_norm", "theta_rate_init", "alpha_timescale_init_days"):
            v = getattr(self, key)
            if type(v) not in (int, float) or not math.isfinite(v) or v <= 0:
                raise ValueError(f"{key} must be positive finite")
        if type(self.dropout) not in (int, float) or not 0 <= self.dropout < 1:
            raise ValueError("dropout must be in [0, 1)")
        if not 0 < self.cons_rho_min <= self.cons_rho_max < 1:
            raise ValueError("cons_rho range must satisfy 0 < min <= max < 1")
        if not 1 <= self.mixtures <= 5:
            raise ValueError("mixtures must be between 1 and 5")

    @classmethod
    def from_dict(cls, values: dict) -> "ModelConfig":
        """Configuration from a checkpoint record or a configuration file (see ``RECORDED_OPTIONS``)."""
        values = dict(values)
        for key, implemented in RECORDED_OPTIONS.items():
            if values.pop(key, implemented) != implemented:
                raise ValueError(f"{key} is recorded with a value that this package does not implement")
        return cls(**values)

    @property
    def horizon_max(self) -> float:
        # the manifest horizons are measured from the alert availability time (observation + 20 min on the final data);
        # the model measures from the observation time, so the same target set reaches 30 d + 20 min.
        return self.horizon_days + 20.0 / 1440.0
