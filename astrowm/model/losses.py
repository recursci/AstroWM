"""All losses.

Stage-I objective of the world model: L = L_flux + λ_step L_step + λ_prior L_prior + λ_cons L_cons.
L_step: NLL of the one-step forecast of every record i ≥ 2 before it is seen, so the
one-step prediction that drives the surprise gate is supervised directly, including same-night gaps the 0.5–30 d
manifest targets never cover.

Stage II: the per-row losses of the three task heads (``t1_loss``, ``t3_loss``, ``t5_loss``).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import Tensor
from torch.nn import functional as F

from astrowm.model.output_heads import T3HazardHead, mixture_log_likelihood
from astrowm.model.world_model import WorldModelOutput


# ----- Stage I -----
@dataclass(frozen=True)
class LossWeights:
    flux: float = 1.0
    step: float = 0.1
    prior: float = 0.1
    cons: float = 0.1

    def __post_init__(self):
        if any(not math.isfinite(v) or v < 0 for v in vars(self).values()):
            raise ValueError("loss weights must be finite and nonnegative")


def target_nll(params: Tensor, flux: Tensor, error: Tensor, scale: float) -> Tensor:
    """Per-target negative log-likelihood in physical flux units (Student-t mixture, learned df)."""
    return -mixture_log_likelihood(params, flux / scale, error / scale) + math.log(scale)


def stage1_loss(out: WorldModelOutput, x, weights: LossWeights):
    """Per-object loss [B] and detached terms.
    L_flux: per-step mean over measured targets, then mean over steps with measured targets.
    L_cons: per-step mean over targets, then mean over steps with targets.
    L_prior: mean over steps i ≥ 2 of mean_d (T(sg(s_{i−1}), Δ) − sg(s_i))².
    L_step: mean over steps i ≥ 2 of the NLL of record i under its prior forecast f_y(ŝ_i, c_i, a⁻_i)."""
    b, N = x.step_mask.shape
    m = x.target_mask
    nll = torch.zeros_like(out.cons_error)
    if bool(m.any()):
        nll = torch.where(m, target_nll(out.flux_params, x.target_flux, x.target_error, out.flux_scale) * m.to(nll.dtype), nll)
    key = x.target_batch * N + x.target_step
    n_keys = b * N

    def per_step(values, present):  # per-step mean of `values` over the targets flagged `present`
        cnt = torch.zeros(n_keys, device=key.device, dtype=values.dtype).index_add_(0, key, present.to(values.dtype))
        tot = torch.zeros(n_keys, device=key.device, dtype=values.dtype).index_add_(0, key, values)
        return (tot / cnt.clamp_min(1)).view(b, -1), (cnt > 0).view(b, -1)

    def over_steps(step_values, has):
        return (step_values * has).sum(1) / has.sum(1).clamp_min(1)

    all_targets = torch.ones_like(m)
    step_flux, has_flux = per_step(nll, m)
    step_cons, has_any = per_step(out.cons_error, all_targets)
    flux = over_steps(step_flux, has_flux)
    cons = over_steps(step_cons, has_any)
    prior = over_steps(out.prior_error, out.prior_mask)
    step_nll = target_nll(out.prior_params, x.flux, x.uncertainty, out.flux_scale) * out.prior_mask.to(nll.dtype)
    step = over_steps(step_nll, out.prior_mask)
    loss = weights.flux * flux + weights.cons * cons + weights.prior * prior + weights.step * step
    # Log the same object-weighted components that are optimised. Multiplying these
    # batch means by B in the trainer makes the epoch diagnostics partition invariant.
    terms = {name: float(value.detach().mean()) for name, value in
             (("flux", flux), ("step", step), ("prior", prior), ("cons", cons))}
    return loss, terms


# ----- Stage II -----
def t1_loss(logits: Tensor, target_class: Tensor) -> Tensor:
    """Per-row cross-entropy [M]."""
    return F.cross_entropy(logits, target_class, reduction="none")


def t3_loss(logits: Tensor, entry: Tensor, end: Tensor, censored: Tensor, lo: Tensor, hi: Tensor) -> Tensor:
    """Per-row conditional NLL [M] (the same formula as metrics/stage2/t3_window.window_nll):
    interval event  −log Σ_{j=lo..hi} S_before(j) σ(h_j) / S_before(e);  censored  −log S_after(end) / S_before(e)."""
    log_after, log_before = T3HazardHead.log_survival(logits)
    rows = torch.arange(logits.shape[0], device=logits.device)
    log_entry = log_before[rows, entry]
    cens = log_after[rows, end]
    j = torch.arange(logits.shape[1], device=logits.device)[None]
    inside = (~censored)[:, None] & (j >= lo.clamp_min(0)[:, None]) & (j <= hi[:, None])
    log_mass = log_before + F.logsigmoid(logits)
    event = torch.logsumexp(log_mass.masked_fill(~inside, float("-inf")), dim=-1)
    return -(torch.where(censored, cens, event) - log_entry)


def t5_loss(params: Tensor, target: Tensor) -> Tensor:
    """Per-row Gaussian NLL [M]."""
    mu, log_sigma = params[:, 0], params[:, 1]
    return 0.5 * ((target - mu) * torch.exp(-log_sigma)).square() + log_sigma + 0.5 * math.log(2 * math.pi)
