"""Memories of the world model: the short-term window and the long-term surprise-gated vector."""
from __future__ import annotations

import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from astrowm.model.encoders import RecordEncoder


# ----- (5) short-term memory -----
class ShortTermMemory(nn.Module):
    """m^S_i = LN(Transformer([m^R_{i−L+1|i} … m^R_{i|i}])[last]): pre-LN encoder over the last L records as seen from
    step i (each record re-encoded with τ = t_i − t_j), no positional embedding; causal by construction because the
    window of step i holds only records j ≤ i."""

    def __init__(self, d: int, heads: int, ffn: int, layers: int, window: int, dropout: float = 0.0):
        super().__init__()
        self.window = window
        layer = nn.TransformerEncoderLayer(d, heads, ffn, dropout=dropout, activation="gelu", batch_first=True, norm_first=True)
        self.transformer = nn.TransformerEncoder(layer, layers, norm=None, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)   # single LN on m^S (pre-LN blocks, no extra final norm inside the encoder)

    def forward(self, record_encoder: RecordEncoder, static: Tensor, time: Tensor, step_mask: Tensor):
        """static [B,N,d] (W_s [x‖p‖c] per record), time [B,N] float64 observation times, step_mask [B,N]
        → (m^S [B,N,d], m^R_{i|i} [B,N,d])."""
        b, N, _ = static.shape
        L = self.window
        pos = torch.arange(N, device=static.device)
        idx = pos[:, None] - (L - 1) + torch.arange(L, device=static.device)[None, :]   # [N,L] record j of each slot
        wmask = (idx >= 0)[None].expand(b, -1, -1) & step_mask[:, :, None]
        idx = idx.clamp_min(0)
        gathered = static[:, idx]                                                  # [B,N,L,d]
        delta = (time[:, :, None] - time[:, idx]).to(static.dtype).clamp_min(0.0)  # [B,N,L] t_i − t_j
        records = record_encoder.tokens(gathered, delta)                           # m^R_{j|i}
        pad = ~wmask.reshape(b * N, L)
        pad[:, -1] = False   # padded steps: keep their own (dummy) record so no row is fully masked
        short = self.transformer(records.reshape(b * N, L, -1), src_key_padding_mask=pad)[:, -1]
        return self.norm(short).reshape(b, N, -1), records[:, :, -1]


# ----- (4) long-term memory -----
def _inverse_softplus(value: float) -> float:
    return math.log(math.expm1(value))


class LongTermMemory(nn.Module):
    """One 256-d vector written in proportion to the surprise r ≥ 0 of the record, forgotten with physical
    time.  u = LN(W_w m);
        θ = 1 − (1 + r)^(−softplus(k_θ))      (θ(0) = 0: a perfectly predicted record writes nothing; monotone in r; → 1)
        α = 1 − exp(−Δ_prev / softplus(τ_α))  (forgetting by elapsed time only)
        M = (1 − θ)(1 − α) M_prev + θ u.
    Convex update: new content overwrites the old in proportion θ instead of being added, so ‖M‖ ≤ max(‖M_prev‖, ‖u‖)
    at any sampling density, and a run of predicted (r = 0) records leaves M untouched apart from the time decay
    No LN on M (it would cancel α)."""

    def __init__(self, d: int, theta_rate: float, alpha_days: float):
        super().__init__()
        self.write = nn.Linear(d, d, bias=False)
        self.write_norm = nn.LayerNorm(d)
        self.theta_rate = nn.Parameter(torch.tensor(_inverse_softplus(theta_rate)))
        self.alpha_scale = nn.Parameter(torch.tensor(_inverse_softplus(alpha_days)))

    def gates(self, surprise: Tensor, delta_prev: Tensor) -> tuple[Tensor, Tensor]:
        theta = 1.0 - torch.exp(-F.softplus(self.theta_rate) * torch.log1p(surprise.abs()))
        alpha = 1.0 - torch.exp(-delta_prev.clamp_min(0.0) / F.softplus(self.alpha_scale))
        return theta, alpha

    def step(self, memory: Tensor, record: Tensor, surprise: Tensor, delta_prev: Tensor):
        """memory [B,d], record m^R_i [B,d], surprise r_i [B] (detached), delta_prev [B] days → (M_i, θ_i, α_i)."""
        theta, alpha = self.gates(surprise, delta_prev)
        u = self.write_norm(self.write(record))
        return ((1.0 - theta) * (1.0 - alpha))[:, None] * memory + theta[:, None] * u, theta, alpha
