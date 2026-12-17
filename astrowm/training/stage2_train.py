"""AstroWM Stage-II trainer: one task head on the pretrained world model.

With ``--freeze-backbone`` (the setting of the paper) the backbone is frozen and only the head is trained on the
task loss, initialised from a Stage-I checkpoint; the epoch is selected on the task's Validation metric
(best + last epochs are kept). Without the option the backbone is adapted as well, with
L = L_I + w_task · L_task at the backbone learning rate of the configuration.

The backbone forward pass is the Stage-I one (whole padded sequences); the head reads the posterior state s_i of
each query step, rolled forward with the shared transition T. Task rows: T1 queries and T5 colour rows from the
label files bound through ``source_step`` (astrowm/data/task_label_loader.py); T3 windows from the manifest itself.
Per-object task loss = mean over query steps of the per-step mean over rows (the Stage-I normalisation); objects
without rows contribute 0 to L_task.

Checkpoints: the Stage-I layout (``model.safetensors`` holds the backbone, loadable by every Stage-I tool) plus
``task_head.safetensors`` / ``task_head.json``; ``train_state.pt`` holds both optimizers and schedulers.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import time as _time
from dataclasses import asdict
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist
from safetensors.torch import load_file, save_file
from torch import Tensor, nn
from torch.nn.parallel import DistributedDataParallel as DDP

from astrowm.data.task_label_loader import Stage2Dataset, TaskBatch, collate_rows, load_task_rows
from astrowm.data.sequence_loader import WorldSequence, collate, read_json
from astrowm.model import AstroWorldModel, LossWeights, ModelConfig, stage1_loss, t1_loss, t3_loss, t5_loss
from astrowm.model.output_heads import QLEVELS, TASKS, T1PeakHead, T3HazardHead, T5ColourHead, build_task_head
from astrowm.training.recipe import (
    TrainSettings, capture_train_state, collective_check, load_train_state, open_retention, rank_world,
    restore_train_state, retain_best_last, verify_ready,
)
from astrowm.training.stage1_train import CHECKPOINT_SCHEMA, epoch_plan, feed, load_model, save_checkpoint
from astrowm.training.stage1_train import evaluate as evaluate_stage1

HEAD_SCHEMA = "astrowm.stage2-head.v3"
SELECTION = {"t1": "t1_mae_pre", "t3": "t3_nll", "t5": "t5_nll"}


# ----------------------------------------------------------------------------------------------------------------
# model
# ----------------------------------------------------------------------------------------------------------------
class Stage2Model(nn.Module):
    """Backbone + task head. ``forward(batch, rows)`` → (Stage-I output, head output [R, ·], per-row task NLL [R])."""

    def __init__(self, backbone: AstroWorldModel, task: str, hidden: int, nominal: Tensor | None = None,
                 freeze_backbone: bool = False):
        super().__init__()
        if task not in TASKS:
            raise ValueError(f"task must be one of {TASKS}")
        self.task = task
        self.backbone = backbone
        self.head = build_task_head(task, backbone.config.d, backbone.config.cond_dim, hidden)
        self.register_buffer("nominal", torch.zeros(5) if nominal is None else nominal.clone().float(), persistent=False)
        if freeze_backbone:
            self.backbone.requires_grad_(False)

    def forward(self, batch, rows: TaskBatch):
        out = self.backbone(batch)
        s = out.state[rows.batch_index, rows.step]                                   # [R,d]
        T = self.backbone.transition
        if self.task == "t1":
            pred = self.head(T, s, rows.q, rows.lag)
            nll = t1_loss(pred, rows.target)
        elif self.task == "t3":
            q = self.backbone.condition_encoder(self.nominal[None].to(s.dtype)).expand(s.shape[0], -1)
            pred = self.head(T, s, q)
            nll = t3_loss(pred, rows.entry, rows.end, rows.censored, rows.lo, rows.hi)
        else:
            pred = self.head(T, s, rows.aux + rows.lag, rows.q)      # δ counted from the alert time → from the observation time
            nll = t5_loss(pred, rows.target)
        return out, pred, nll


def task_loss_per_object(row_nll: Tensor, rows: TaskBatch, b: int, n_steps: int) -> Tensor:
    """[B]: per-step mean over rows, then mean over the object's query steps (0 for objects without rows)."""
    key = rows.batch_index * n_steps + rows.step
    cnt = torch.zeros(b * n_steps, device=row_nll.device, dtype=row_nll.dtype).index_add_(0, key, torch.ones_like(row_nll))
    tot = torch.zeros(b * n_steps, device=row_nll.device, dtype=row_nll.dtype).index_add_(0, key, row_nll)
    per_step = (tot / cnt.clamp_min(1)).view(b, n_steps)
    has = (cnt > 0).view(b, n_steps)
    return (per_step * has).sum(1) / has.sum(1).clamp_min(1)


# ----------------------------------------------------------------------------------------------------------------
# optimizers: backbone (Stage-I recipe at the backbone lr) + head (AdamW)
# ----------------------------------------------------------------------------------------------------------------
class TwoOptimizers:
    def __init__(self, backbone_opt, head_opt):
        self.parts = (backbone_opt, head_opt)

    def zero_grad(self, set_to_none=True):
        for o in self.parts:
            o.zero_grad(set_to_none=set_to_none)

    def step(self):
        for o in self.parts:
            o.step()

    def state_dict(self):
        return {"backbone": self.parts[0].state_dict(), "head": self.parts[1].state_dict()}

    def load_state_dict(self, state):
        self.parts[0].load_state_dict(state["backbone"]); self.parts[1].load_state_dict(state["head"])


class TwoSchedulers:
    def __init__(self, schedulers):
        self.parts = tuple(schedulers)

    def step(self):
        for s in self.parts:
            s.step()

    @property
    def last_epoch(self):
        return self.parts[0].last_epoch

    def state_dict(self):
        return {"backbone": self.parts[0].state_dict(), "head": self.parts[1].state_dict()}

    def load_state_dict(self, state):
        self.parts[0].load_state_dict(state["backbone"]); self.parts[1].load_state_dict(state["head"])


def build_optimizers(model: Stage2Model, settings: TrainSettings, backbone_lr: float, head_lr: float, total_updates: int,
                     freeze_backbone: bool = False):
    if freeze_backbone:   # a zero-rate optimizer over the frozen parameters keeps the two-part optimizer state layout
        backbone_opt = torch.optim.AdamW(model.backbone.parameters(), lr=0.0, weight_decay=0.0)
    else:
        backbone_opt = settings.build(model.backbone, backbone_lr)
    head_opt = torch.optim.AdamW(model.head.parameters(), lr=head_lr, betas=(settings.beta1, settings.beta2),
                                 weight_decay=settings.weight_decay)
    opt = TwoOptimizers(backbone_opt, head_opt)
    sched = TwoSchedulers(torch.optim.lr_scheduler.LambdaLR(o, lambda u: settings.lr_factor(u, total_updates)) for o in opt.parts)
    return opt, sched


# ----------------------------------------------------------------------------------------------------------------
# train / evaluate
# ----------------------------------------------------------------------------------------------------------------
def _batch(objs_rows, device):
    objs = [o for o, _ in objs_rows]
    return collate(objs).to(device), collate_rows([r for _, r in objs_rows]).to(device)


def train_epoch(model, dataset: Stage2Dataset, optimizer, weights, task_weight, *, global_batch, epoch, seed, scheduler,
                workers, log_every=50):
    rank, world = rank_world()
    device = next(model.parameters()).device
    raw = model.module if isinstance(model, DDP) else model
    model.train()
    plan = epoch_plan(len(dataset), global_batch, epoch, seed, rank, world)
    sums = {"loss": 0.0, "stage1": 0.0, "task": 0.0, "task_rows": 0.0, "task_nll": 0.0, "objects": 0.0}
    updates, t0 = 0, _time.time()
    for objs_rows, active, group_size in feed(dataset, plan, workers):
        error, scaled = None, None
        try:
            batch, rows = _batch(objs_rows, device)
            out, _, row_nll = model(batch, rows)
            stage1, _ = stage1_loss(out, batch, weights)
            task = task_loss_per_object(row_nll, rows, *batch.step_mask.shape)
            loss_vec = stage1 + task_weight * task
            scale = world / group_size if active else 0.0
            anchor = sum(p.sum() * 0 for p in model.parameters())
            scaled = loss_vec.sum() * scale + anchor
            if not bool(torch.isfinite(scaled)):
                raise ValueError("nonfinite loss")
        except Exception as exc:  # noqa: BLE001 - every rank must reach the collective
            error = exc
        collective_check(error, device)
        optimizer.zero_grad(set_to_none=True)
        scaled.backward()
        finite = all(p.grad is None or bool(torch.isfinite(p.grad).all()) for p in model.parameters())
        collective_check(None if finite else ValueError("nonfinite gradients"), device)
        torch.nn.utils.clip_grad_norm_(model.parameters(), raw.backbone.config.max_grad_norm)
        optimizer.step()
        scheduler.step()
        updates += 1
        if active:
            sums["loss"] += float(loss_vec.detach().sum()); sums["stage1"] += float(stage1.detach().sum())
            sums["task"] += float(task.detach().sum()); sums["objects"] += len(objs_rows)
            sums["task_rows"] += float(row_nll.numel()); sums["task_nll"] += float(row_nll.detach().sum())
        if rank == 0 and log_every and updates % log_every == 0:
            print(json.dumps({"epoch": epoch, "update": updates, "loss": sums["loss"] / max(1, sums["objects"]),
                              "elapsed_s": round(_time.time() - t0, 1)}), flush=True)
    values = torch.tensor(list(sums.values()), device=device, dtype=torch.float64)
    if dist.is_initialized():
        dist.all_reduce(values)
    s = dict(zip(sums, values.tolist(), strict=True))
    n = max(1.0, s["objects"])
    return {"loss": s["loss"] / n, "stage1": s["stage1"] / n, "task": s["task"] / n,
            "task_row_nll": s["task_nll"] / max(1.0, s["task_rows"]), "task_rows": int(s["task_rows"]),
            "objects": int(s["objects"]), "updates": updates, "epoch_seconds": round(_time.time() - t0, 1)}


def _gaussian_crps(mu: Tensor, sigma: Tensor, y: Tensor) -> Tensor:
    z = (y - mu) / sigma
    phi = torch.exp(-0.5 * z.square()) / math.sqrt(2 * math.pi)
    cdf = 0.5 * (1 + torch.erf(z / math.sqrt(2)))
    return sigma * (z * (2 * cdf - 1) + 2 * phi - 1 / math.sqrt(math.pi))


@torch.no_grad()
def evaluate_task(model, dataset: Stage2Dataset, *, batch_objects=4, workers=0) -> dict:
    """Validation task metrics (selection): T1 pre-peak MAE / CRPS on max(ttp, 0) from the 39 quantiles, T3 pooled
    window NLL, T5 Gaussian NLL / MAE / CRPS; all per row, pooled over the rank's objects then all-reduced."""
    raw = model.module if isinstance(model, DDP) else model
    raw.eval()
    device = next(raw.parameters()).device
    rank, world = rank_world()
    mine = list(range(rank, len(dataset), world))
    plan = [(mine[i:i + batch_objects], True, 0) for i in range(0, len(mine), batch_objects)]
    s = {k: 0.0 for k in ("n", "a", "b", "c", "n_pre", "a_pre", "b_pre", "n_cens", "a_cens")}
    error = None
    try:
        for objs_rows, _, _ in feed(dataset, plan, workers):
            batch, rows = _batch(objs_rows, device)
            if rows.step.numel() == 0:
                continue
            _, pred, nll = raw(batch, rows)
            if raw.task == "t1":
                qs = T1PeakHead.quantiles(pred.softmax(-1).double())                   # [R,39]
                y = rows.aux.double().clamp_min(0.0)
                d = y[:, None] - qs
                lv = QLEVELS.to(device, torch.float64)[None]
                crps = 2 * torch.maximum(lv * d, (lv - 1) * d).mean(-1)
                ae = (qs[:, QLEVELS.numel() // 2] - y).abs()
                pre = rows.aux > 0
                s["n"] += ae.numel(); s["a"] += float(ae.sum()); s["b"] += float(crps.sum()); s["c"] += float(nll.sum())
                s["n_pre"] += float(pre.sum()); s["a_pre"] += float(ae[pre].sum()); s["b_pre"] += float(crps[pre].sum())
            elif raw.task == "t3":
                s["n"] += nll.numel(); s["a"] += float(nll.sum())
                s["n_cens"] += float(rows.censored.sum()); s["a_cens"] += float(nll[rows.censored].sum())
            else:
                mu, sigma = pred[:, 0].double(), pred[:, 1].double().exp(); y = rows.target.double()
                s["n"] += nll.numel(); s["a"] += float(nll.sum()); s["b"] += float((mu - y).abs().sum())
                s["c"] += float(_gaussian_crps(mu, sigma, y).sum())
    except Exception as exc:  # noqa: BLE001
        error = exc
    collective_check(error, device)
    values = torch.tensor(list(s.values()), dtype=torch.float64, device=device)
    if dist.is_initialized():
        dist.all_reduce(values)
    s = dict(zip(s, values.tolist(), strict=True))

    def ratio(a, n):  # NaN, never 0, when there is no row: a selection metric without rows must not look valid
        return a / n if n > 0 else float("nan")

    if raw.task == "t1":
        return {"t1_n": int(s["n"]), "t1_mae": ratio(s["a"], s["n"]), "t1_crps": ratio(s["b"], s["n"]), "t1_ce": ratio(s["c"], s["n"]),
                "t1_n_pre": int(s["n_pre"]), "t1_mae_pre": ratio(s["a_pre"], s["n_pre"]), "t1_crps_pre": ratio(s["b_pre"], s["n_pre"])}
    if raw.task == "t3":
        return {"t3_windows": int(s["n"]), "t3_nll": ratio(s["a"], s["n"]), "t3_nll_censored": ratio(s["a_cens"], s["n_cens"]),
                "t3_nll_event": ratio(s["a"] - s["a_cens"], s["n"] - s["n_cens"]), "t3_censored": int(s["n_cens"])}
    return {"t5_rows": int(s["n"]), "t5_nll": ratio(s["a"], s["n"]), "t5_mae": ratio(s["b"], s["n"]), "t5_crps": ratio(s["c"], s["n"])}


# ----------------------------------------------------------------------------------------------------------------
# checkpoints
# ----------------------------------------------------------------------------------------------------------------
def _finite_or_null(value):
    """JSON for checkpoint metadata: a missing group metric (NaN, e.g. no interval-event window in Validation) becomes
    null, never a bare NaN token that ``read_json`` refuses on reload."""
    if isinstance(value, dict):
        return {k: _finite_or_null(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_finite_or_null(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def save_head(directory: Path, model: Stage2Model, meta: dict):
    tensors = {k: v.detach().cpu().contiguous() for k, v in model.head.state_dict().items()}
    save_file(tensors, directory / "task_head.safetensors")
    doc = {"schema": HEAD_SCHEMA, "task": model.task, **_finite_or_null(meta),
           "head_sha256": hashlib.sha256((directory / "task_head.safetensors").read_bytes()).hexdigest()}
    (directory / "task_head.json").write_text(json.dumps(doc, sort_keys=True, indent=4, allow_nan=False) + "\n")


def save_stage2_checkpoint(directory, model, *, epoch, identity, train_state, head_meta,
                           retention_record=None):
    """Collective: publish backbone, task head and optimizer/RNG state together."""
    raw = model.module if isinstance(model, DDP) else model
    save_checkpoint(directory, raw.backbone, epoch=epoch, identity=identity, train_state=train_state,
                    extra_writer=lambda staging: save_head(staging, raw, {**head_meta, "completed_epoch": epoch}),
                    retention_record=retention_record)


def load_stage2(directory: str | Path, device="cpu") -> Stage2Model:
    """Backbone + head from a Stage-II epoch directory (strict, digests verified)."""
    root = Path(directory)
    meta = read_json(root / "checkpoint.json")
    head_meta = read_json(root / "task_head.json")
    if meta.get("schema") != CHECKPOINT_SCHEMA or head_meta.get("schema") != HEAD_SCHEMA:
        raise ValueError("not a Stage-II checkpoint")
    backbone = AstroWorldModel(ModelConfig.from_dict(meta["config"])).to(device)
    load_model(root, backbone)
    model = Stage2Model(backbone, head_meta["task"], head_meta["hidden"], torch.tensor(head_meta["nominal_query"])).to(device)
    if hashlib.sha256((root / "task_head.safetensors").read_bytes()).hexdigest() != head_meta["head_sha256"]:
        raise ValueError("task head digest mismatch")
    model.head.load_state_dict(load_file(root / "task_head.safetensors", device=str(device)), strict=True)
    return model.eval()


# ----------------------------------------------------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True, help="configs/stage2_{peak,window,color}.json")
    parser.add_argument("--init-from", type=Path, required=True, help="Stage-I epoch directory (weights only)")
    parser.add_argument("--train-manifest", type=Path, required=True)
    parser.add_argument("--validation-manifest", type=Path, required=True)
    parser.add_argument("--train-role", default=None, choices=("fit_train", "validation", "retrospective_test"),
                        help="calendar role the Train file must declare; default: the one it declares")
    parser.add_argument("--validation-role", default=None, choices=("fit_train", "validation", "retrospective_test"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--freeze-backbone", action="store_true",
                        help="train the task head only, on the frozen pretrained backbone (the setting of the paper)")
    parser.add_argument("--epochs", type=int, default=None, help="default: the config's epochs (20)")
    parser.add_argument("--global-batch-size", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--limit-objects", type=int, default=None, help="smoke tests: use only the first K objects")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", "0"))) if args.device == "cuda" else torch.device("cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)
    if "RANK" in os.environ:
        dist.init_process_group("nccl" if device.type == "cuda" else "gloo", timeout=timedelta(seconds=600))
    try:
        error = None
        try:
            settings = read_json(args.config)
            task = settings["task"]
            if task not in TASKS:
                raise ValueError(f"task must be one of {TASKS}")
            train_settings = TrainSettings(**settings.get("train", {}))
            epochs = args.epochs or int(settings["epochs"])
            init_meta = read_json(args.init_from / "checkpoint.json")
            cfg = ModelConfig.from_dict(init_meta["config"])
            weights = LossWeights(**init_meta["loss_weights"])
            for manifest_path in (args.train_manifest, args.validation_manifest):
                if "preparation" in read_json(manifest_path):
                    verify_ready(manifest_path)
            base_train = WorldSequence(args.train_manifest, cfg, role=args.train_role)
            base_val = WorldSequence(args.validation_manifest, cfg, role=args.validation_role)
            if set(base_train.object_ids) & set(base_val.object_ids):
                raise ValueError("train/validation object overlap")
            if task == "t3":
                if base_train.nominal.tolist() != base_val.nominal.tolist():
                    raise ValueError("T3 manifests must share the nominal query")
                rows_train = rows_val = None; label_info = {}
            else:
                rows_train, info_t = load_task_rows(task, base_train)
                rows_val, info_v = load_task_rows(task, base_val)
                label_info = {"train": info_t, "validation": info_v}
            data = Stage2Dataset(task, base_train, rows_train)
            validation = Stage2Dataset(task, base_val, rows_val)
            if args.limit_objects:
                data.objects = data.objects[:args.limit_objects]
                validation.objects = validation.objects[:max(1, args.limit_objects // 4)]
            backbone = AstroWorldModel(cfg).to(device)
            load_model(args.init_from, backbone)
            torch.manual_seed(args.seed)
            model = Stage2Model(backbone, task, int(settings["head"]["hidden"]), base_train.nominal, args.freeze_backbone).to(device)
            task_weight = float(settings["head"]["weight"])
            n_params = {"backbone": sum(p.numel() for p in backbone.parameters()), "head": sum(p.numel() for p in model.head.parameters())}
            identity = {"config": asdict(cfg), "dataset_sha256": base_train.sha256, "validation_sha256": base_val.sha256,
                        "loss_weights": asdict(weights), "learning_rate": float(settings["backbone_lr"]), "seed": args.seed,
                        "global_batch_size": args.global_batch_size, "optimizer": train_settings.describe(), "epochs": epochs,
                        "limit_objects": args.limit_objects, "stage2": {"task": task, "head_lr": float(settings["head_lr"]),
                        "task_weight": task_weight, "hidden": int(settings["head"]["hidden"]), "freeze_backbone": args.freeze_backbone,
                        "init_model_sha256": init_meta["model_sha256"]}}
            start = 0
            if args.resume:
                start = load_model(args.resume, backbone, identity=identity)["completed_epoch"]
                head_doc = read_json(args.resume / "task_head.json")
                if head_doc.get("schema") != HEAD_SCHEMA or head_doc.get("task") != task or head_doc.get("hidden") != int(settings["head"]["hidden"]):
                    raise ValueError("resume checkpoint head does not match this task/config")
                if hashlib.sha256((args.resume / "task_head.safetensors").read_bytes()).hexdigest() != head_doc.get("head_sha256"):
                    raise ValueError("resume checkpoint head digest mismatch")
                model.head.load_state_dict(load_file(args.resume / "task_head.safetensors", device=str(device)), strict=True)
        except Exception as exc:  # noqa: BLE001
            error = exc
        collective_check(error, device)
        if dist.is_initialized():
            digest = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).digest()
            d = torch.tensor(list(digest), dtype=torch.uint8, device=device)
            lo, hi = d.clone(), d.clone()
            dist.all_reduce(lo, op=dist.ReduceOp.MIN); dist.all_reduce(hi, op=dist.ReduceOp.MAX)
            if not torch.equal(lo, hi):
                raise ValueError("rank configuration or data identity mismatch")
            model = DDP(model, device_ids=[device.index] if device.type == "cuda" else None, broadcast_buffers=False)
        raw = model.module if isinstance(model, DDP) else model
        per_epoch = math.ceil(len(data) / args.global_batch_size)
        horizon = {"epochs": epochs, "per_epoch": per_epoch, "total_updates": per_epoch * epochs,
                   "global_batch_size": args.global_batch_size, "world_size": rank_world()[1]}
        optimizer, scheduler = build_optimizers(raw, train_settings, float(settings["backbone_lr"]), float(settings["head_lr"]),
                                                horizon["total_updates"], args.freeze_backbone)
        if args.resume:
            restore_train_state(load_train_state(args.resume), optimizer, scheduler, start, horizon, device)
        selection = settings.get("selection", SELECTION[task])
        head_meta = {"hidden": int(settings["head"]["hidden"]), "nominal_query": base_train.nominal.tolist(), "selection": selection,
                     "config_sha256": hashlib.sha256(args.config.read_bytes()).hexdigest(), "labels": label_info,
                     "identity_stage2": identity["stage2"]}
        retention, error = None, None
        if rank_world()[0] == 0:
            try:
                ident = {"seed": args.seed, "config_sha256": head_meta["config_sha256"], "train_sha256": base_train.sha256,
                         "validation_sha256": base_val.sha256, "init_model_sha256": init_meta["model_sha256"], **horizon}
                retention = open_retention(args.output, args.resume, ident, criterion=f"validation {selection}")
                print(json.dumps({"task": task, "parameters": n_params, "train_objects": len(data), "validation_objects": len(validation),
                                  "labels": label_info, "horizon": horizon}), flush=True)
            except Exception as exc:  # noqa: BLE001
                error = exc
        collective_check(error, device)
        for epoch in range(start + 1, epochs + 1):
            metrics = train_epoch(model, data, optimizer, weights, task_weight, global_batch=args.global_batch_size, epoch=epoch,
                                  seed=args.seed, scheduler=scheduler, workers=args.workers)
            metrics["validation"] = evaluate_stage1(raw.backbone, validation.base, weights, workers=min(2, args.workers))
            metrics["validation_task"] = evaluate_task(model, validation, workers=min(2, args.workers))
            value = metrics["validation_task"][selection]
            error = None if math.isfinite(value) else ValueError(
                f"selection metric {selection} has no Validation rows (or is non-finite); refusing to select or save")
            collective_check(error, device)        # before anything is written for this epoch
            directory = args.output / f"epoch_{epoch:04d}"
            save_stage2_checkpoint(directory, raw, epoch=epoch, identity=identity,
                                   train_state=capture_train_state(optimizer, scheduler, epoch, horizon, device),
                                   head_meta={**head_meta, "validation_task": metrics["validation_task"]},
                                   retention_record={"identity": ident, "criterion": f"validation {selection}", "value": value}
                                   if rank_world()[0] == 0 else None)
            error = None
            if rank_world()[0] == 0:
                try:
                    print(json.dumps(_finite_or_null({"epoch": epoch, **metrics}), sort_keys=True, allow_nan=False), flush=True)
                    retain_best_last(args.output, retention, epoch, value)
                except Exception as exc:  # noqa: BLE001
                    error = exc
            collective_check(error, device)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
