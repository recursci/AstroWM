"""AstroWM Stage-I world model: predict, then correct.

One forward pass consumes a whole object sequence (B objects padded to N records).  Per step i:
  (1) prior      ŝ_i = T(s_{i−1}, Δ_{i−1,i})   (ŝ_1 = s_0 = 0);  prior flux distribution f_y(ŝ_i, c_i, a⁻_i), a⁻_i = last same-band flux strictly before i
  (2) record     m^R_i = LN(W [x_i ‖ p_i ‖ c_i ‖ f_τ(0)])         (past records re-encoded with τ(t_i − t_j))
  (3) surprise   r_i = sqrt(2 [log p(mode) − log p(y_i)]) under the prior predictive, detached (|z| for a Gaussian)
  (4) memory     u_i = LN(W_w m^R_i); θ_i = 1 − (1 + r_i)^(−softplus(k_θ)) (θ(0) = 0); α_i = 1 − exp(−Δ_{i−1,i}/softplus(τ_α))
               M_i = (1 − θ_i)(1 − α_i) M_{i−1} + θ_i u_i       (one 256-d vector, convex update, no LN on M)
  (5) short-term m^S_i = LN(Transformer([m^R_{i−L+1|i} … m^R_{i|i}])[last])
  (6) correction s_i = LN(ŝ_i + C([ŝ_i ‖ m^S_i ‖ M_i ‖ e_i]))      
Rollout     s_{i+Δ} = T(s_i, Δ) = s_i + (1 − e^{−Δ/τ_T}) MLP([s_i ‖ Fourier(Δ)])   (T(s, 0) = s)
Readout     {w, μ, σ, ν}_k = f_y([s ‖ f_c(C_k) ‖ asinh(a/100) ‖ 1[a]]), μ_k += a/100  (a = last same-band flux)
Losses      see losses.py: L_flux + λ_step NLL(prior_i, y_i) + λ_prior ‖T(sg s_{i−1},Δ) − sg(s_i)‖² + λ_cons ‖T(s_i,Δ) − T(T(s_i,ρΔ),(1−ρ)Δ)‖²

Files: config.py (ModelConfig), encoders.py (f_v, f_e, f_c, f_p, f_τ, record token (2)), memory.py (short-term (5),
long-term (4)), output_heads.py (f_y and the Student-t mixture numerics; the task heads), losses.py; this file holds the
dynamics T, the state update (the recurrence (1) (3) (4) (6) → s_i) and the assembled model.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from astrowm.model.config import ModelContractError, ModelConfig
from astrowm.model.encoders import ConditionEncoder, ContextEncoder, ImageEncoder, LogFourier, PhotometryEncoder, RecordEncoder
from astrowm.model.memory import LongTermMemory, ShortTermMemory
from astrowm.model.output_heads import FluxReadout, last_flux_anchors, mixture_log_likelihood, mixture_mode_log_density


# ----- dynamics: T(s, Δ) = s + g(Δ) · MLP([s ‖ Fourier(Δ)]), g(Δ) = 1 − exp(−Δ / softplus(τ_T)), so that T(s, 0) = s -----
class Transition(nn.Module):
    def __init__(self, d: int, frequencies: int, onset_days: float = 1.0):
        super().__init__()
        self.fourier = LogFourier(frequencies)
        self.mlp = nn.Sequential(nn.Linear(d + self.fourier.output_dim, d), nn.GELU(), nn.Linear(d, d))
        self.onset = nn.Parameter(torch.tensor(math.log(math.expm1(onset_days))))

    def forward(self, state: Tensor, delta: Tensor) -> Tensor:
        """T(s, Δ); state [..., d], delta [...] days (≥ 0); T(s, 0) = s."""
        delta = delta.to(state.dtype).clamp_min(0.0)
        gate = 1.0 - torch.exp(-delta / F.softplus(self.onset))
        return state + gate[..., None] * self.mlp(torch.cat((state, self.fourier(delta)), dim=-1))

    def rollout(self, state: Tensor, horizon: Tensor, rho_range: tuple[float, float], training: bool):
        """Target rollout from the posterior state: (T(s, Δ), consistency error ‖T(s,Δ) − T(T(s,ρΔ),(1−ρ)Δ)‖²),
        ρ ~ U(rho_range) while training, 0.5 otherwise."""
        future = self(state, horizon)
        if training:
            rho = torch.empty_like(horizon).uniform_(*rho_range)
        else:
            rho = torch.full_like(horizon, 0.5)
        composed = self(self(state, rho * horizon), (1.0 - rho) * horizon)
        return future, (future - composed).square().mean(dim=-1)


# ----- state update: predict (1) → surprise (3) → write memory (4) → correct (6) -----
@dataclass
class StateTrajectory:
    state: Tensor          # [B,N,d]  s_i (posterior)
    prior_state: Tensor    # [B,N,d]  ŝ_i
    prior_params: Tensor   # [B,N,4K] f_y(ŝ_i, c_i, a⁻_i): the forecast of record i before seeing it
    surprise: Tensor       # [B,N]    r_i (0 on padded steps)
    theta: Tensor          # [B,N]    write gate
    alpha: Tensor          # [B,N]    forget gate


def surprise(prior_params: Tensor, flux: Tensor, error: Tensor, active: Tensor) -> Tensor:
    """(3) surprise of the measurement y under the full prior predictive p (error-folded Student-t mixture):
        r = sqrt(2 · [log p(mode) − log p(y)])  ≥ 0,
    the log-likelihood distance from the predictive mode (found by mean-shift from every component location,
    ``mixture_mode_log_density``). For a single Gaussian component this is exactly |y − μ| / sqrt(σ² + e²); for a
    single Student-t it is sqrt((ν+1) log1p(z²/ν)) (|z| for small z, growing slower in the tails); for a bimodal
    prediction a value between the peaks is correctly surprising (a mixture-mean/variance form
    is not). Computed in float64 (no z² overflow), detached; 0 on inactive (padded) steps.
    flux/error in flux_scale units."""
    with torch.no_grad():
        log_p_y = mixture_log_likelihood(prior_params.double(), flux.double(), error.double())
        log_p_mode = mixture_mode_log_density(prior_params, error)
        r = torch.sqrt(2.0 * (log_p_mode - log_p_y).clamp_min(0.0)).to(prior_params.dtype)
        return torch.where(active, r, torch.zeros_like(r))


class StateCorrection(nn.Module):
    """s_i = LN(ŝ_i + C([ŝ_i ‖ m^S_i ‖ M_i ‖ e_i])), C = LN → Linear(3d + ctx → d) → GELU → Linear(d → d)."""

    def __init__(self, d: int, context_dim: int):
        super().__init__()
        self.correction = nn.Sequential(nn.LayerNorm(3 * d + context_dim), nn.Linear(3 * d + context_dim, d),
                                        nn.GELU(), nn.Linear(d, d))
        self.norm = nn.LayerNorm(d)

    def forward(self, prior: Tensor, short: Tensor, memory: Tensor, context: Tensor) -> Tensor:
        return self.norm(prior + self.correction(torch.cat((prior, short, memory, context), dim=-1)))


class StateGenerator(nn.Module):
    """Runs the recurrence over the N records of a padded batch. Owns the correction C; the transition T, the readout
    f_y and the long-term memory are shared with the rest of the model and passed in."""

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        self.correction = StateCorrection(config.d, config.context_dim)

    def forward(self, *, transition: Transition, readout: FluxReadout, long_term: nn.Module, current: Tensor,
                short: Tensor, context: Tensor, conditions: Tensor, prior_anchor: Tensor, prior_has: Tensor,
                flux: Tensor, error: Tensor, delta_prev: Tensor, step_mask: Tensor) -> StateTrajectory:
        """current m^R_i [B,N,d], short m^S_i [B,N,d], context e_i [B,N,ctx], conditions c_i [B,N,cond],
        prior_anchor / prior_has [B,N] (last same-band flux strictly before i), flux / error [B,N] in flux_scale
        units, delta_prev [B,N] = t_i − t_{i−1} days, step_mask [B,N]."""
        cfg = self.config
        b, N = step_mask.shape
        s_prev = current.new_zeros(b, cfg.d)
        memory = current.new_zeros(b, cfg.d)
        states, priors, prior_params, surprises, thetas, alphas = [], [], [], [], [], []
        for i in range(N):
            active = step_mask[:, i]
            s_hat = s_prev if i == 0 else transition(s_prev, delta_prev[:, i])                          # (1) (ŝ_1 = s_0 = 0)
            prior = readout(s_hat, conditions[:, i], prior_anchor[:, i], prior_has[:, i])
            r = surprise(prior, flux[:, i], error[:, i], active)                                       # (3)
            new_memory, theta, alpha = long_term.step(memory, current[:, i], r, delta_prev[:, i])     # (4)
            s_new = self.correction(s_hat, short[:, i], new_memory, context[:, i])                     # (6)
            keep = active[:, None]
            s = torch.where(keep, s_new, s_prev)
            memory = torch.where(keep, new_memory, memory)
            states.append(s); priors.append(s_hat); prior_params.append(prior); surprises.append(r)
            thetas.append(theta); alphas.append(alpha)
            s_prev = s
        return StateTrajectory(torch.stack(states, 1), torch.stack(priors, 1), torch.stack(prior_params, 1),
                               torch.stack(surprises, 1), torch.stack(thetas, 1), torch.stack(alphas, 1))


# ----- the assembled model -----
@dataclass
class WorldModelOutput:
    state: Tensor            # [B,N,d]  s_i (posterior)
    prior_state: Tensor      # [B,N,d]  ŝ_i
    prior_params: Tensor     # [B,N,4*mixtures]  f_y(ŝ_i, c_i, a_i): the model's forecast of record i before seeing it
    surprise: Tensor         # [B,N]    r_i (0 on padded steps)
    prior_error: Tensor      # [B,N]    mean_d (ŝ_i − sg(s_i))², defined for i ≥ 2 (0-indexed i ≥ 1)
    prior_mask: Tensor       # [B,N]    bool
    future_state: Tensor     # [T,d]
    flux_params: Tensor      # [T, 4*mixtures]
    cons_error: Tensor       # [T]
    memory_diag: dict        # theta [B,N], alpha [B,N]
    flux_scale: float
    mixtures: int


class AstroWorldModel(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        d = config.d
        self.image_encoder = ImageEncoder(config.image_dim)
        self.photometry_encoder = PhotometryEncoder(config.photo_dim, config.flux_scale)
        self.condition_encoder = ConditionEncoder(config.cond_dim)
        self.context_encoder = ContextEncoder(config.host_channels, config.catalog_dim, config.context_dim)
        self.record_encoder = RecordEncoder(config.image_dim, config.photo_dim, config.cond_dim, config.time_dim,
                                            config.fourier_frequencies, d)
        self.short_term = ShortTermMemory(d, config.heads, config.ffn, config.layers, config.window, config.dropout)
        self.long_term = LongTermMemory(d, config.theta_rate_init, config.alpha_timescale_init_days)
        self.state_generator = StateGenerator(config)
        self.transition = Transition(d, config.fourier_frequencies)
        self.readout = FluxReadout(d, config.cond_dim, config.mixtures, config.flux_scale)

    def evolve(self, state: Tensor, delta: Tensor) -> Tensor:
        """T(s, Δ); state [..., d], delta [...] days."""
        return self.transition(state, delta)

    def anchors(self, flux: Tensor, band: Tensor, step_mask: Tensor):
        """Causal full-history anchors."""
        return last_flux_anchors(flux, band, step_mask)

    def forward(self, x) -> WorldModelOutput:
        cfg = self.config
        b, N = x.step_mask.shape
        dtype = next(self.parameters()).dtype
        if x.images.shape != (b, N, 3, 63, 63):
            raise ModelContractError("images must have shape [B,N,3,63,63]")
        if x.target_horizon.numel() and (not torch.isfinite(x.target_horizon).all()
                                         or bool((x.target_horizon <= 0).any()) or bool((x.target_horizon > cfg.horizon_max).any())):
            raise ModelContractError("target horizon outside the configured task range")
        # 1. per-record encoders (step independent) and the static part of the record token
        flat = x.step_mask.reshape(-1)
        img = self.image_encoder(x.images.reshape(-1, 3, 63, 63), x.image_masks.reshape(-1, 3, 63, 63),
                                 (x.image_available.reshape(-1) & flat)).reshape(b, N, -1)
        pho = self.photometry_encoder(x.flux, x.uncertainty)
        con = self.condition_encoder(x.conditions)                                   # c_i [B,N,cond]
        static = self.record_encoder.static(img, pho, con)                           # [B,N,d]
        # 2. short-term window (5) and the current record token m^R_{i|i} (2)
        short, current = self.short_term(self.record_encoder, static, x.time, x.step_mask)
        # 3. static context, anchors, measurements in flux_scale units
        e = self.context_encoder(x.host, x.host_mask, x.host_available & x.step_mask, x.catalog, x.catalog_mask)
        band = x.conditions[..., 0].long()
        (anc_f, anc_h), (anc_fx, anc_hx) = self.anchors(x.flux, band, x.step_mask)
        prior_anchor = torch.gather(anc_fx, 2, band[..., None])[..., 0]            # last same-band flux strictly before i
        prior_has = torch.gather(anc_hx, 2, band[..., None])[..., 0]
        delta_prev = torch.cat((x.time[:, :1] * 0, x.time[:, 1:] - x.time[:, :-1]), dim=1).to(dtype).clamp_min(0.0)
        # 4. the recurrence: predict (1) → surprise (3) → memory (4) → correct (6)
        traj = self.state_generator(transition=self.transition, readout=self.readout, long_term=self.long_term,
                                    current=current, short=short, context=e, conditions=con,
                                    prior_anchor=prior_anchor, prior_has=prior_has,
                                    flux=x.flux / cfg.flux_scale, error=x.uncertainty / cfg.flux_scale,
                                    delta_prev=delta_prev, step_mask=x.step_mask)
        state = traj.state
        prior_mask = x.step_mask.clone(); prior_mask[:, 0] = False                  # ŝ_1 = 0 is not a prediction
        prior_err = torch.zeros(b, N, dtype=dtype, device=state.device)
        if N > 1:
            # L_prior: gradient only into T (both ends stop-gradiented), same value as
            # mean_d (ŝ_i − sg(s_i))² because ŝ_i = T(s_{i−1}, Δ_{i−1,i}).
            one_step = self.transition(state[:, :-1].detach(), delta_prev[:, 1:])
            prior_err[:, 1:] = (one_step - state[:, 1:].detach()).square().mean(dim=-1)
        prior_err = prior_err * prior_mask.to(dtype)
        # 5. targets: rollout from the posterior state of the query step, then the anchored readout
        tb, ts = x.target_batch, x.target_step
        s_i = state[tb, ts]                                                         # [T,d]
        future, cons = self.transition.rollout(s_i, x.target_horizon.to(dtype), (cfg.cons_rho_min, cfg.cons_rho_max),
                                               self.training)
        qb = x.target_conditions[:, 0].long()
        params = self.readout(future, self.condition_encoder(x.target_conditions), anc_f[tb, ts, qb], anc_h[tb, ts, qb])
        return WorldModelOutput(state, traj.prior_state, traj.prior_params, traj.surprise, prior_err, prior_mask, future, params,
                        cons, {"theta": traj.theta, "alpha": traj.alpha}, cfg.flux_scale, cfg.mixtures)
