"""Output heads of the model.

Stage I: the flux readout f_y, an anchored Student-t mixture over the next differential flux, its likelihood with
measurement error, and the anchors (last same-band flux) it conditions on.

Stage II: the task heads, one head architecture
    ψ_{i+Δ} = h(s_{i+Δ}, q^task),   h = Linear(d + |q| → 128) → GELU → Linear(128 → out),
read on the world state rolled forward with the shared transition T, for three tasks:
  T1 time to peak (young SN Ia):  60 horizons Δ_k = 0.5..30 d, ψ_k = h(T(s_i, Δ_k), q) scalar, plus h_0(s_i, q) for
     "peak at or before now" → 61-class softmax, cross-entropy; q = [band = g, band = r, age/20].
  T3 window closure (nominal g):  the same 60 horizons, ψ_k = hazard logit, survival Π(1 − σ(ψ)), interval-censored
     + delayed-entry likelihood; q = f_c(C_nom) (the shared condition encoder on the protocol's nominal conditions).
  T5 colour evolution:            one δ ∈ [3, 30] d, ψ = (μ, log σ) of m_g − m_r on a future night, Gaussian NLL;
     q = [c_last, log1p(age_last), log1p(age)/4, log1p(n_det)].

The losses of all heads are in losses.py.
"""
from __future__ import annotations

import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F


# =====================================================================================================================
# Stage I: flux readout
# =====================================================================================================================
# ----- Student-t mixture numerics -----
def mixture_components(params: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Readout output [..., 4K] → (logits, means, scales, ν) of K Student-t components; scale = softplus + 1e-4,
    ν = 1 + softplus so every component has a finite mean."""
    logits, means, raw_scale, raw_df = params.chunk(4, dim=-1)
    return logits, means, F.softplus(raw_scale) + 1e-4, 1.0 + F.softplus(raw_df)


def mixture_log_likelihood(params: Tensor, value: Tensor, error: Tensor) -> Tensor:
    """log p(value) under the Student-t mixture with the measurement error folded into each component's scale,
    s_k = sqrt(σ_k² + e²) (an approximation of a t ⊗ Gaussian convolution)."""
    logits, means, scale, nu = mixture_components(params)
    sigma = torch.sqrt(scale.square() + error[..., None].square())
    z = (value[..., None] - means) / sigma
    terms = (torch.lgamma((nu + 1) / 2) - torch.lgamma(nu / 2) - 0.5 * torch.log(nu * math.pi) - sigma.log()
             - (nu + 1) / 2 * torch.log1p(z.square() / nu))
    return torch.logsumexp(torch.log_softmax(logits, dim=-1) + terms, dim=-1)


def mixture_log_density(params: Tensor, values: Tensor, error: Tensor) -> Tensor:
    """log p(v) of the error-folded mixture at several candidate values per row: values [..., M], error [...] → [..., M]."""
    logits, means, scale, nu = mixture_components(params)
    sigma = torch.sqrt(scale.square() + error[..., None].square())[..., None, :]          # [...,1,K]
    nu = nu[..., None, :]
    z = (values[..., :, None] - means[..., None, :]) / sigma                               # [...,M,K]
    terms = (torch.lgamma((nu + 1) / 2) - torch.lgamma(nu / 2) - 0.5 * torch.log(nu * math.pi) - sigma.log()
             - (nu + 1) / 2 * torch.log1p(z.square() / nu))
    return torch.logsumexp(torch.log_softmax(logits, dim=-1)[..., None, :] + terms, dim=-1)


def mixture_mode_log_density(params: Tensor, error: Tensor, iterations: int = 5, local_grid: int = 24) -> Tensor:
    """log p at the mode of the error-folded Student-t mixture (per row). The mode of a mixture of symmetric unimodal
    components lies in [min μ, max μ]; a shared, flat mode between overlapping components lies within a few scales of
    their locations. Start points: the K locations, the midpoints of every pair of locations, and a local grid of
    ``local_grid`` points over μ_k ± 3 s_k around each location; every start runs ``iterations`` mean-shift steps
    (ω_k = π_k p_k(y)(ν_k+1)/(ν_k s_k² + (y−μ_k)²), full Student-t normalisation in p_k) and the highest log density
    visited is returned (the t-mixture mean shift is not monotone, so the best iterate is kept, not the last). The grids
    resolve flat modes, the mean shift sharpens peaked ones; a distant low-weight component cannot stretch the search
    away from the overlapping ones. Float64; call under no_grad."""
    logits, means, scale, nu = (t.double() for t in mixture_components(params))
    error = error.double()
    log_w = torch.log_softmax(logits, dim=-1)
    s2 = scale.square() + error[..., None].square()                                   # [...,K]
    s2_ = s2[..., None, :]; nu_ = nu[..., None, :]; mu_ = means[..., None, :]; lw_ = log_w[..., None, :]
    sigma = torch.sqrt(s2_)
    const = torch.lgamma((nu_ + 1) / 2) - torch.lgamma(nu_ / 2) - 0.5 * torch.log(nu_ * math.pi) - sigma.log()

    def log_density(points):                                                            # [...,M] → [...,M]
        z = (points[..., :, None] - mu_) / sigma
        return torch.logsumexp(lw_ + const - (nu_ + 1) / 2 * torch.log1p(z.square() / nu_), dim=-1)

    offsets = torch.linspace(-3.0, 3.0, local_grid, dtype=means.dtype, device=means.device)
    local = (means[..., :, None] + torch.sqrt(s2)[..., :, None] * offsets).flatten(-2)   # [...,K*local_grid]
    mids = (0.5 * (means[..., :, None] + means[..., None, :])).flatten(-2)             # [...,K*K] (pairs + locations)
    y = torch.cat((mids, local), dim=-1)
    best = log_density(y).amax(dim=-1)
    for _ in range(iterations):
        d2 = (y[..., :, None] - mu_).square()                                            # [...,M,K]
        log_pk = lw_ + const - (nu_ + 1) / 2 * torch.log1p(d2 / (nu_ * s2_))
        omega = torch.softmax(log_pk, dim=-1) * (nu_ + 1) / (nu_ * s2_ + d2)
        y = (omega * mu_).sum(-1) / omega.sum(-1).clamp_min(1e-300)
        best = torch.maximum(best, log_density(y).amax(dim=-1))
    return best


def target_mean(params: Tensor, scale: float) -> Tensor:
    logits, means, _, _ = mixture_components(params)
    return (logits.softmax(-1) * means).sum(-1) * scale


# ----- anchors -----
def last_flux_anchors(flux: Tensor, band: Tensor, step_mask: Tensor):
    """Last flux per band up to and including each step → (flux [B,N,3], has [B,N,3]); also the strictly-earlier
    version (anchor of the prior forecast of the current record)."""
    b, N = flux.shape
    incl_f, incl_h, excl_f, excl_h = [], [], [], []
    last_f = flux.new_zeros(b, 3); last_h = torch.zeros(b, 3, dtype=torch.bool, device=flux.device)
    for i in range(N):
        excl_f.append(last_f); excl_h.append(last_h)
        hit = step_mask[:, i][:, None] & (band[:, i][:, None] == torch.arange(3, device=flux.device)[None])
        last_f = torch.where(hit, flux[:, i][:, None], last_f)
        last_h = last_h | hit
        incl_f.append(last_f); incl_h.append(last_h)
    return (torch.stack(incl_f, 1), torch.stack(incl_h, 1)), (torch.stack(excl_f, 1), torch.stack(excl_h, 1))


# ----- f_y -----
class FluxReadout(nn.Module):
    """{w, μ, σ, ν}_k = f_y([s ‖ f_c(C) ‖ asinh(a/100) ‖ 1[a]]), μ_k += a/100, with a = last same-band flux (the
    anchor). ``network`` is the module name the Muon partition uses to keep the output layer under AdamW."""

    def __init__(self, d: int, cond_dim: int, mixtures: int, flux_scale: float):
        super().__init__()
        self.mixtures = mixtures
        self.flux_scale = flux_scale
        self.network = nn.Sequential(nn.Linear(d + cond_dim + 2, d), nn.GELU(), nn.Linear(d, 4 * mixtures))
        with torch.no_grad():  # component 0 sharp (~3 nMgy), the others broad (~130 nMgy), in flux_scale units
            k = mixtures
            bias = self.network[-1].bias
            bias[2 * k] = math.log(math.expm1(3.0 / flux_scale))
            bias[2 * k + 1: 3 * k] = math.log(math.expm1(130.0 / flux_scale))

    def forward(self, state: Tensor, cond_embedding: Tensor, anchor: Tensor, has_anchor: Tensor) -> Tensor:
        """Mixture parameters (flux_scale units) for an observation with encoded conditions; locations anchored."""
        a = anchor / self.flux_scale
        feats = torch.cat((state, cond_embedding, torch.asinh(a)[..., None], has_anchor.to(state.dtype)[..., None]), dim=-1)
        params = self.network(feats)
        k = self.mixtures
        return torch.cat((params[..., :k], params[..., k:2 * k] + a[..., None], params[..., 2 * k:]), dim=-1)


# =====================================================================================================================
# Stage II: task heads
# =====================================================================================================================
TASKS = ("t1", "t3", "t5")
GRID_START, GRID_STOP, GRID_STEP = 0.5, 30.0, 0.5
QLEVELS = torch.round(torch.arange(0.025, 1.0, 0.025) * 1000) / 1000     # 39 quantile levels (T1 scoring)


def horizon_grid(device=None, dtype=torch.float32) -> Tensor:
    n = int(round((GRID_STOP - GRID_START) / GRID_STEP)) + 1          # 60
    return GRID_START + GRID_STEP * torch.arange(n, device=device, dtype=dtype)


class TaskHead(nn.Module):
    """h(s, q) = Linear(d + q → hidden) → GELU → Linear(hidden → out)."""

    def __init__(self, d: int, q_dim: int, out: int, hidden: int = 128):
        super().__init__()
        self.network = nn.Sequential(nn.Linear(d + q_dim, hidden), nn.GELU(), nn.Linear(hidden, out))

    def forward(self, state: Tensor, q: Tensor) -> Tensor:
        return self.network(torch.cat((state, q), dim=-1))


# ----- T1 -----
def ttp_class(ttp: float, n_grid: int = 60) -> int:
    """Class 0: peak at or before now (ttp ≤ 0.25 d); class k ≥ 1: ttp ∈ (grid[k−1] − 0.25, grid[k−1] + 0.25]; the
    last class also absorbs ttp > 30 d."""
    if ttp <= 0.25:
        return 0
    return max(1, min(int(math.ceil((ttp - 0.25) / GRID_STEP)), n_grid))


class T1PeakHead(nn.Module):
    """logits [M, 61] = [h_0(s, q), h(T(s, Δ_k), q)_k]; q = [band==g, band==r, age/20]."""

    q_dim = 3

    def __init__(self, d: int, hidden: int = 128):
        super().__init__()
        self.h = TaskHead(d, self.q_dim, 1, hidden)
        self.h0 = TaskHead(d, self.q_dim, 1, hidden)
        self.register_buffer("grid", horizon_grid(), persistent=False)

    def forward(self, transition: nn.Module, state: Tensor, q: Tensor, lag: Tensor | None = None) -> Tensor:
        """lag [M] days: offset between the label's time origin (alert availability) and the state time (observation);
        the grid horizons are rolled from the state time, so Δ_k + lag lands on the label's bins."""
        m, g = state.shape[0], self.grid.numel()
        horizons = self.grid.to(state.dtype)[None].expand(m, g)
        if lag is not None:
            horizons = horizons + lag.to(state.dtype)[:, None]
        future = transition(state[:, None].expand(-1, g, -1), horizons)
        later = self.h(future, q[:, None].expand(-1, g, -1)).squeeze(-1)
        return torch.cat((self.h0(state, q), later), dim=-1)

    @staticmethod
    def quantiles(probs: Tensor) -> Tensor:
        """Time-to-peak quantiles [M, 39] at QLEVELS from the class probabilities over bins [0, 0.5, …, 30] (searchsorted
        on the cumulative probabilities, no interpolation; matches the scorer)."""
        bins = torch.cat((torch.zeros(1, dtype=probs.dtype, device=probs.device), horizon_grid(probs.device, probs.dtype)))
        cdf = probs.cumsum(-1)
        levels = QLEVELS.to(probs.device, probs.dtype)[None].expand(probs.shape[0], -1).contiguous()
        idx = torch.searchsorted(cdf.contiguous(), levels)
        return bins[idx.clamp_max(bins.numel() - 1)]


# ----- T3 -----
class T3HazardHead(nn.Module):
    """hazard logits [M, 60] = h(T(s, Δ_k), q), q = f_c(C_nom) [M, cond_dim]."""

    def __init__(self, d: int, cond_dim: int, hidden: int = 128):
        super().__init__()
        self.h = TaskHead(d, cond_dim, 1, hidden)
        self.register_buffer("grid", horizon_grid(), persistent=False)

    def forward(self, transition: nn.Module, state: Tensor, q: Tensor) -> Tensor:
        m, g = state.shape[0], self.grid.numel()
        future = transition(state[:, None].expand(-1, g, -1), self.grid.to(state.dtype)[None].expand(m, g))
        return self.h(future, q[:, None].expand(-1, g, -1)).squeeze(-1)

    @staticmethod
    def log_survival(logits: Tensor) -> tuple[Tensor, Tensor]:
        """(log S_after [M,K], log S_before [M,K]); S_after(k) = Π_{i≤k}(1 − σ(h_i)), S_before(k) = S_after(k−1)."""
        log_after = F.logsigmoid(-logits).cumsum(-1)
        return log_after, torch.cat((torch.zeros_like(log_after[:, :1]), log_after[:, :-1]), dim=-1)


# ----- T5 -----
class T5ColourHead(nn.Module):
    """(μ, log σ) [M, 2] = h(T(s, δ), q), q = [c_last, log1p(age_last), log1p(age)/4, log1p(n_det)]."""

    q_dim = 4

    def __init__(self, d: int, hidden: int = 128):
        super().__init__()
        self.h = TaskHead(d, self.q_dim, 2, hidden)

    def forward(self, transition: nn.Module, state: Tensor, delta: Tensor, q: Tensor) -> Tensor:
        out = self.h(transition(state, delta.to(state.dtype)), q)
        return torch.stack((out[:, 0], out[:, 1].clamp(-7.0, 7.0)), dim=-1)


def build_task_head(task: str, d: int, cond_dim: int, hidden: int = 128) -> nn.Module:
    if task == "t1":
        return T1PeakHead(d, hidden)
    if task == "t3":
        return T3HazardHead(d, cond_dim, hidden)
    if task == "t5":
        return T5ColourHead(d, hidden)
    raise ValueError(f"task must be one of {TASKS}")
