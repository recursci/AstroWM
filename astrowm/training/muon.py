"""Hybrid Muon optimiser (Stage-I recipe).

Muon (MomentUm Orthogonalized by Newton-Schulz; K. Jordan et al., 2024) updates a
2-D hidden weight matrix with the (approximately) orthogonalised momentum.  As in
the reference implementation, every parameter that is not a hidden 2-D matrix is
optimised with AdamW inside the same optimiser object:

* Muon: 2-D weights of hidden layers (linear / attention projections, memory,
  fusion, transition, the first layer of each readout).
* AdamW: embeddings (``nn.Embedding`` and embedding-like 2-D tables listed in
  ``ADAMW_2D_NAMES``), the final output layer of every readout head, any extra
  names the caller excludes, convolution kernels (4-D), learned tokens (3-D),
  biases and norm parameters (1-D).

``partition_parameters`` assigns every trainable parameter to exactly one group.
Updates are a pure function of the (DDP-synchronised) gradients, so data-parallel
ranks stay identical.  Learning-rate schedules (LambdaLR) scale each group's own
base learning rate.
"""

from __future__ import annotations

import math
from typing import Iterable

import torch
from torch import Tensor, nn

ADAMW_2D_NAMES = frozenset({"modality"})
_NS_COEFFICIENTS = (3.4445, -4.7750, 2.0315)


def zeropower_via_newtonschulz5(gradient: Tensor, steps: int = 5) -> Tensor:
    """Approximate the orthogonal factor U V^T of a 2-D matrix (quintic Newton-Schulz)."""
    if gradient.ndim != 2:
        raise ValueError("Newton-Schulz orthogonalisation needs a 2-D matrix")
    a, b, c = _NS_COEFFICIENTS
    work_dtype = torch.bfloat16 if gradient.is_cuda else torch.float32
    x = gradient.to(work_dtype)
    transposed = x.size(0) > x.size(1)
    if transposed:
        x = x.mT
    x = x / (x.norm() + 1e-7)
    for _ in range(steps):
        gram = x @ x.mT
        poly = b * gram + c * gram @ gram
        x = a * x + poly @ x
    if transposed:
        x = x.mT
    return x.to(gradient.dtype)


def _unwrap(model: nn.Module) -> nn.Module:
    return model.module if hasattr(model, "module") else model


def readout_output_names(model: nn.Module) -> set[str]:
    """Final Linear weight of every readout head (modules exposing ``.network`` ending in Linear)."""
    names: set[str] = set()
    for prefix, module in _unwrap(model).named_modules():
        network = getattr(module, "network", None)
        if isinstance(network, nn.Sequential) and len(network) and isinstance(network[-1], nn.Linear):
            last = len(network) - 1
            if prefix.split(".")[0] in {"flux", "detect", "hazard"} or prefix.endswith("readout"):
                names.add(f"{prefix}.network.{last}.weight" if prefix else f"network.{last}.weight")
    return names


def partition_parameters(model: nn.Module, extra_adamw: Iterable[str] = ()):
    """Return (muon, adamw) lists of (name, parameter); every trainable parameter exactly once."""
    base = _unwrap(model)
    embedding_weights = {
        f"{prefix}.weight" if prefix else "weight"
        for prefix, module in base.named_modules()
        if isinstance(module, nn.Embedding)
    }
    excluded = set(ADAMW_2D_NAMES) | embedding_weights | readout_output_names(base) | set(extra_adamw)
    muon, adamw = [], []
    for name, parameter in base.named_parameters():
        if not parameter.requires_grad:
            continue
        if parameter.ndim == 2 and name not in excluded:
            muon.append((name, parameter))
        else:
            adamw.append((name, parameter))
    return muon, adamw


class HybridMuon(torch.optim.Optimizer):
    """One optimiser holding Muon groups (``use_muon=True``) and AdamW groups."""

    def __init__(self, param_groups):
        for group in param_groups:
            if "use_muon" not in group:
                raise ValueError("every group must declare use_muon")
            if group["use_muon"]:
                group.setdefault("momentum", 0.95)
                group.setdefault("nesterov", True)
                group.setdefault("ns_steps", 5)
            else:
                group.setdefault("betas", (0.9, 0.999))
                group.setdefault("eps", 1e-8)
            group.setdefault("weight_decay", 0.0)
        super().__init__(param_groups, {})

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            lr, decay = group["lr"], group["weight_decay"]
            if group["use_muon"]:
                momentum = group["momentum"]
                for p in group["params"]:
                    if p.grad is None:
                        continue
                    state = self.state[p]
                    if "momentum_buffer" not in state:
                        state["momentum_buffer"] = torch.zeros_like(p)
                    buffer = state["momentum_buffer"]
                    buffer.lerp_(p.grad, 1 - momentum)
                    update = p.grad.lerp(buffer, momentum) if group["nesterov"] else buffer
                    update = zeropower_via_newtonschulz5(update, group["ns_steps"])
                    scale = max(1.0, p.size(0) / p.size(1)) ** 0.5
                    if decay:
                        p.mul_(1 - lr * decay)
                    p.add_(update, alpha=-lr * scale)
            else:
                beta1, beta2 = group["betas"]
                for p in group["params"]:
                    if p.grad is None:
                        continue
                    state = self.state[p]
                    if not state:
                        state["step"] = 0
                        state["exp_avg"] = torch.zeros_like(p)
                        state["exp_avg_sq"] = torch.zeros_like(p)
                    state["step"] += 1
                    step = state["step"]
                    state["exp_avg"].lerp_(p.grad, 1 - beta1)
                    state["exp_avg_sq"].mul_(beta2).addcmul_(p.grad, p.grad, value=1 - beta2)
                    bias1 = 1 - beta1 ** step
                    bias2 = 1 - beta2 ** step
                    if decay:
                        p.mul_(1 - lr * decay)
                    denominator = (state["exp_avg_sq"] / bias2).sqrt_().add_(group["eps"])
                    p.addcdiv_(state["exp_avg"], denominator, value=-lr / bias1)
        return loss


def build_hybrid_muon(model: nn.Module, *, muon_lr: float, adamw_lr: float, momentum: float = 0.95,
                      weight_decay: float = 0.01, betas=(0.9, 0.999), ns_steps: int = 5,
                      extra_adamw: Iterable[str] = (), extra_groups=()) -> HybridMuon:
    """Build the hybrid optimiser; ``extra_groups`` lets Stage 2 add separately-tuned head groups."""
    for value, label in ((muon_lr, "muon_lr"), (adamw_lr, "adamw_lr")):
        if not (math.isfinite(value) and value > 0):
            raise ValueError(f"{label} must be positive and finite")
    muon, adamw = partition_parameters(model, extra_adamw)
    groups = []
    if muon:
        groups.append(dict(params=[p for _, p in muon], use_muon=True, lr=muon_lr, momentum=momentum,
                           weight_decay=weight_decay, ns_steps=ns_steps, names=[n for n, _ in muon]))
    if adamw:
        groups.append(dict(params=[p for _, p in adamw], use_muon=False, lr=adamw_lr, betas=tuple(betas),
                           weight_decay=weight_decay, names=[n for n, _ in adamw]))
    groups.extend(extra_groups)
    return HybridMuon(groups)
