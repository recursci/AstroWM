"""Encoders of the world model: f_v triplet, f_e host + catalog, f_c conditions, f_p photometry,
f_τ time gaps, and the record token m^R."""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import Tensor, nn

from astrowm.model.config import ModelContractError


# ----- robust image normalisation -----
@dataclass
class NormalizedImages:
    values: Tensor       # [B,C,H,W] normalised pixels, 0 where invalid
    valid_mask: Tensor   # [B,C,H,W] bool: supplied mask ∧ finite
    valid_count: Tensor  # [B,C] long


def _masked_lower_median(values: Tensor, mask: Tensor) -> Tensor:
    """Lower median over the last axis of the mask-valid entries (exact 0 for an empty row; no CUDA nanmedian)."""
    valid_count = mask.sum(dim=-1)
    ordered = torch.sort(torch.where(mask, values, torch.full_like(values, torch.inf)), dim=-1).values
    index = ((valid_count - 1).clamp_min(0) // 2).unsqueeze(-1)
    selected = ordered.gather(-1, index).squeeze(-1)
    return torch.where(valid_count > 0, selected, torch.zeros_like(selected))


def robust_normalize_images(images: Tensor, valid_mask: Tensor) -> NormalizedImages:
    """Per image and channel: subtract the masked median and divide by 1.4826·MAD. When the MAD is degenerate
    (≤ sqrt(eps)·max(1, |median|, fallback)), divide by the masked RMS deviation instead, or by 1 when that is zero
    too (constant channel). Invalid pixels are set to 0."""
    if images.ndim != 4 or not images.is_floating_point():
        raise ModelContractError("images must be a floating [B,C,H,W] tensor")
    if valid_mask.shape != images.shape or valid_mask.dtype != torch.bool:
        raise ModelContractError("pixel valid mask must be a bool tensor shaped like the images")
    mask = valid_mask & torch.isfinite(images)
    flat_mask = mask.flatten(2)
    safe = torch.where(mask, images, torch.zeros_like(images))
    median = _masked_lower_median(safe.flatten(2), flat_mask)
    centered = safe - median[..., None, None]
    mad = _masked_lower_median(centered.abs().flatten(2), flat_mask)
    raw_scale = mad * 1.4826
    valid_count = flat_mask.sum(dim=-1)
    abs_centered = torch.where(mask, centered.abs(), torch.zeros_like(centered))
    max_dev = abs_centered.flatten(2).amax(dim=-1)
    denom = torch.where(max_dev > 0, max_dev, torch.ones_like(max_dev))
    scaled = torch.where(mask, centered / denom[..., None, None], torch.zeros_like(centered))
    mean_square = scaled.square().flatten(2).sum(dim=-1) / valid_count.clamp_min(1).to(images.dtype)
    fallback_scale = max_dev * torch.sqrt(mean_square.clamp_min(torch.finfo(images.dtype).tiny))
    reference = torch.maximum(torch.ones_like(median), torch.maximum(median.abs(), fallback_scale))
    floor = math.sqrt(torch.finfo(images.dtype).eps) * reference
    degenerate = raw_scale <= floor
    fallback_ok = torch.isfinite(fallback_scale) & (fallback_scale > 0)
    scale = torch.where(degenerate, torch.where(fallback_ok, fallback_scale, torch.ones_like(fallback_scale)), raw_scale)
    normalized = torch.where(mask, centered / scale[..., None, None], torch.zeros_like(images))
    if not torch.isfinite(normalized).all():
        raise ModelContractError("robust image normalization produced non-finite values")
    return NormalizedImages(normalized, mask, valid_count)


# ----- f_τ -----
class LogFourier(nn.Module):
    """φ = log1p(Δ / 1 d); [φ / log1p(1000), sin(2^k φ), cos(2^k φ)], k = 0..F-1 (2F + 1 features). The non-periodic
    first feature removes the 2π aliasing of the pure Fourier set (Δ = 0.5 d and ≈ 802 d
    would otherwise share one code)."""

    def __init__(self, frequencies: int):
        super().__init__()
        self.register_buffer("freq", torch.pow(2.0, torch.arange(frequencies, dtype=torch.float32)), persistent=False)
        self.scale = math.log1p(1000.0)

    @property
    def output_dim(self) -> int:
        return 2 * self.freq.numel() + 1

    def forward(self, delta: Tensor) -> Tensor:
        phi = torch.log1p(delta.clamp_min(0.0)).unsqueeze(-1)
        phase = phi * self.freq
        return torch.cat((phi / self.scale, phase.sin(), phase.cos()), dim=-1)


# ----- f_v -----
class ImageEncoder(nn.Module):
    """3×63×63 triplet (+ valid mask) → 256, keeping the 4×4 spatial layout until the final linear layer."""

    def __init__(self, out_dim: int):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(6, 16, 5, stride=2, padding=2), nn.GELU(),    # 32×32
            nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.GELU(),   # 16×16
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.GELU(),   # 8×8
            nn.Conv2d(64, 64, 3, stride=2, padding=1), nn.GELU(),   # 4×4
            nn.Flatten(), nn.Linear(64 * 16, out_dim), nn.LayerNorm(out_dim),
        )
        self.absent = nn.Parameter(torch.zeros(out_dim))
        nn.init.normal_(self.absent, std=0.02)

    def forward(self, images: Tensor, masks: Tensor, available: Tensor) -> Tensor:
        """images [M,3,63,63], masks [M,3,63,63] bool, available [M] bool → [M, out]."""
        if images.ndim != 4 or tuple(images.shape[1:]) != (3, 63, 63):
            raise ModelContractError("triplets must have shape [M,3,63,63]")
        if not bool(available.any()):
            return self.absent.expand(images.shape[0], -1)
        valid = masks & available[:, None, None, None]
        norm = robust_normalize_images(images, valid)
        if bool((available & torch.any(norm.valid_count == 0, dim=-1)).any()):
            raise ModelContractError("an available triplet must contain a valid pixel in every channel")
        x = self.conv(torch.cat((norm.values, norm.valid_mask.to(images.dtype)), dim=1))
        return torch.where(available[:, None], x, self.absent)


# ----- f_e -----
class ContextEncoder(nn.Module):
    """PS1 host 3×128×128 (+mask) → 4 stride-2 convs (128→64→32→16→8) → global average pooling → 48,
    joined with the catalog → e ∈ R^64 (per step, respecting each piece's availability)."""

    def __init__(self, channels: int, catalog_dim: int, out_dim: int):
        super().__init__()
        self.channels = channels
        self.conv = nn.Sequential(
            nn.Conv2d(2 * channels, 16, 5, stride=2, padding=2), nn.GELU(),
            nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.GELU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.GELU(),
            nn.Conv2d(64, 64, 3, stride=2, padding=1), nn.GELU(),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(64, 48),
        )
        self.fusion = nn.Sequential(nn.Linear(48 + 1 + 2 * catalog_dim, out_dim), nn.GELU(), nn.Linear(out_dim, out_dim))

    def forward(self, host, host_mask, host_available, catalog, catalog_mask) -> Tensor:
        """host [B,C,H,W], host_available [B,N] bool, catalog [B,4], catalog_mask [B,N,4] bool → e [B,N,out]."""
        b, N = host_available.shape
        any_host = host_available.any(dim=1)
        valid = host_mask & any_host[:, None, None, None]
        norm = robust_normalize_images(host, valid)
        if bool((any_host & torch.any(norm.valid_count == 0, dim=-1)).any()):
            raise ModelContractError("an available host image must contain a valid pixel in every channel")
        h = self.conv(torch.cat((norm.values, norm.valid_mask.to(host.dtype)), dim=1))   # [B,48]
        h = h[:, None, :] * host_available[..., None].to(h.dtype)                        # zero where not yet available
        cat = torch.where(catalog_mask, catalog[:, None, :].expand(-1, N, -1), torch.zeros_like(catalog_mask, dtype=h.dtype))
        feats = torch.cat((h, host_available[..., None].to(h.dtype), torch.asinh(cat), catalog_mask.to(h.dtype)), dim=-1)
        return self.fusion(feats)


# ----- f_c -----
class ConditionEncoder(nn.Module):
    """Observing conditions (band, depth, seeing, exposure, instrument) → 32; shared by records and queries."""

    def __init__(self, out_dim: int, instruments: int = 2):
        super().__init__()
        self.band = nn.Embedding(3, 8)
        self.instrument = nn.Embedding(instruments, 4)
        self.mlp = nn.Sequential(nn.Linear(8 + 4 + 3, out_dim), nn.GELU(), nn.Linear(out_dim, out_dim))

    def forward(self, conditions: Tensor) -> Tensor:
        band = conditions[..., 0].long()
        inst = conditions[..., 4].long()
        if bool((band < 0).any()) or bool((band > 2).any()) or bool((inst < 0).any()) or bool((inst >= self.instrument.num_embeddings).any()):
            raise ModelContractError("band must be 0/1/2 and instrument inside the vocabulary")
        numeric = torch.stack(((conditions[..., 1] - 20.0) / 5.0, conditions[..., 2] / 3.0, conditions[..., 3] / 60.0), dim=-1)
        return self.mlp(torch.cat((self.band(band), self.instrument(inst), numeric), dim=-1))


# ----- f_p -----
class PhotometryEncoder(nn.Module):
    """(flux, err) → 32. Every record of a dataset carries a measured flux (records without one are removed when
    the dataset is built), so there is no "no measurement" branch."""

    def __init__(self, out_dim: int, flux_scale: float):
        super().__init__()
        self.scale = flux_scale
        self.mlp = nn.Sequential(nn.Linear(2, out_dim), nn.GELU(), nn.Linear(out_dim, out_dim))

    def forward(self, flux: Tensor, uncertainty: Tensor) -> Tensor:
        feats = torch.stack((torch.asinh(flux / self.scale), torch.log1p(uncertainty.clamp_min(0.0) / self.scale)), dim=-1)
        return self.mlp(feats)


# ----- (2) record token -----
class RecordEncoder(nn.Module):
    """m^R_{j|i} = LN(W_s [x_j ‖ p_j ‖ c_j] + W_τ f_τ(t_i − t_j)): one Linear over the concatenation, split into a
    step-independent part (``static``) and the time part applied per (step i, record j) pair (``tokens``).
    m^R_i = m^R_{i|i} (τ = f_τ(0)) is the record written into the long-term memory."""

    def __init__(self, image_dim: int, photo_dim: int, cond_dim: int, time_dim: int, frequencies: int, d: int):
        super().__init__()
        self.time_fourier = LogFourier(frequencies)
        self.time_encoder = nn.Linear(self.time_fourier.output_dim, time_dim)
        self.static_proj = nn.Linear(image_dim + photo_dim + cond_dim, d)
        self.time_proj = nn.Linear(time_dim, d, bias=False)
        self.norm = nn.LayerNorm(d)

    def static(self, image: Tensor, photometry: Tensor, conditions: Tensor) -> Tensor:
        """[B,N,·] encodings → W_s [x ‖ p ‖ c]  [B,N,d]."""
        return self.static_proj(torch.cat((image, photometry, conditions), dim=-1))

    def tokens(self, static: Tensor, delta: Tensor) -> Tensor:
        """static [..., d] gathered per pair, delta [...] = t_i − t_j (days) → m^R_{j|i} [..., d]."""
        tau = self.time_encoder(self.time_fourier(delta))
        return self.norm(static + self.time_proj(tau))
