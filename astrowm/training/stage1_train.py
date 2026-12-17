"""AstroWM Stage-I training/evaluation CLI (full-sequence BPTT, torchrun).

Each optimizer update consumes a global batch of objects; every rank runs one forward/backward over its share of
whole object sequences (padded and batched), so DDP synchronises exactly once per update whatever the sequence
lengths.  Per-object loss = mean over steps-with-targets of the per-step mean over targets
(``per_object_step`` normalisation); the update is the mean over the objects of the global batch.

Checkpoints: ``epoch_NNNN/{model.safetensors, checkpoint.json, train_state.pt}``; retention ``best_last`` keeps the
best Validation flux-NLL epoch and the last epoch.  Recipe fields (optimizer, schedule) come from the config's
``train`` section (``astrowm.training.recipe.TrainSettings``: hybrid Muon/AdamW, warm-up + cosine).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import tempfile
import time as _time
from dataclasses import asdict
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist
from safetensors.torch import load_file, save_file
from torch.nn.parallel import DistributedDataParallel as DDP

from astrowm.data.sequence_loader import WorldSequence, collate, read_json
from astrowm.model import AstroWorldModel, LossWeights, ModelConfig, target_mean, target_nll, stage1_loss
from astrowm.training.recipe import (
    TrainSettings, capture_train_state, collective_check, load_train_state, open_retention, rank_world,
    restore_train_state, retain_best_last, verify_ready, validate_checkpoint, require_finite_metric,
)

CHECKPOINT_SCHEMA = "astrowm.world-checkpoint.v3.1"   # format identifier stored in the released checkpoints


# ----------------------------------------------------------------------------------------------------------------
# data feeding
# ----------------------------------------------------------------------------------------------------------------
class _GroupLoader(torch.utils.data.Dataset):
    """Loads one rank's objects of one global batch; ``active`` False = dummy lane (zero-weighted)."""

    def __init__(self, dataset, plan):
        self.dataset, self.plan = dataset, plan

    def __len__(self):
        return len(self.plan)

    def __getitem__(self, i):
        indices, active, group_size = self.plan[i]
        return [self.dataset.load_object(j) for j in indices], active, group_size


def epoch_plan(n_objects, global_batch, epoch, seed, rank, world):
    order = torch.randperm(n_objects, generator=torch.Generator().manual_seed(seed + epoch)).tolist()
    plan = []
    for start in range(0, n_objects, global_batch):
        group = order[start:start + global_batch]
        mine = group[rank::world]
        plan.append((mine, True, len(group)) if mine else ([group[0]], False, len(group)))
    return plan


def _identity_collate(item):
    """Module-level function so DataLoader can pickle it with the spawn start method."""
    return item


def feed(dataset, plan, workers):
    loader = torch.utils.data.DataLoader(_GroupLoader(dataset, plan), batch_size=None, shuffle=False,
                                         num_workers=workers, prefetch_factor=2 if workers else None,
                                         persistent_workers=False, collate_fn=_identity_collate)
    return iter(loader)


# ----------------------------------------------------------------------------------------------------------------
# train / evaluate
# ----------------------------------------------------------------------------------------------------------------
def train_epoch(model, dataset, optimizer, weights, *, global_batch, epoch, seed, scheduler, workers, log_every=50):
    rank, world = rank_world()
    device = next(model.parameters()).device
    raw = model.module if isinstance(model, DDP) else model
    model.train()
    plan = epoch_plan(len(dataset), global_batch, epoch, seed, rank, world)
    loss_sum, objects, updates, t0 = 0.0, 0, 0, _time.time()
    diag_sum = {"alpha": 0.0, "theta": 0.0, "surprise": 0.0, "steps": 0.0}
    terms_sum = {}
    for objs, active, group_size in feed(dataset, plan, workers):
        error, scaled = None, None
        try:
            batch = collate(objs).to(device)
            out = model(batch)
            loss_vec, terms = stage1_loss(out, batch, weights)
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
        torch.nn.utils.clip_grad_norm_(model.parameters(), raw.config.max_grad_norm)
        optimizer.step()
        if scheduler is not None:
            scheduler.step()
        updates += 1
        if active:
            loss_sum += float(loss_vec.detach().sum()); objects += len(objs)
            for k, v in terms.items():
                terms_sum[k] = terms_sum.get(k, 0.0) + v * len(objs)
            sm = batch.step_mask
            for k in ("alpha", "theta"):
                diag_sum[k] += float((out.memory_diag[k].detach() * sm).sum())
            diag_sum["surprise"] += float((out.surprise.detach().abs() * sm).sum())
            diag_sum["steps"] += float(sm.sum())
        if rank == 0 and log_every and updates % log_every == 0:
            print(json.dumps({"epoch": epoch, "update": updates, "loss": loss_sum / max(1, objects),
                              "elapsed_s": round(_time.time() - t0, 1)}), flush=True)
    values = torch.tensor([loss_sum, objects] + [diag_sum[k] for k in ("alpha", "theta", "surprise", "steps")]
                          + [terms_sum.get(k, 0.0) for k in ("flux", "step", "prior", "cons")], device=device, dtype=torch.float64)
    if dist.is_initialized():
        dist.all_reduce(values)
    v = values.tolist()
    n, steps = max(1.0, v[1]), max(1.0, v[5])
    return {"loss": v[0] / n, "objects": int(v[1]), "updates": updates, "epoch_seconds": round(_time.time() - t0, 1),
            "memory": {"alpha": v[2] / steps, "theta": v[3] / steps, "abs_surprise": v[4] / steps},
            "terms": {"flux": v[6] / n, "step": v[7] / n, "prior": v[8] / n, "cons": v[9] / n}}


@torch.no_grad()
def evaluate(model, dataset, weights, *, batch_objects=4, workers=0):
    """Validation: per-target flux NLL (selection criterion), RMSE of the mixture mean, loss terms, and the NLL of the
    prior forecast of each measured record (the model's one-step-ahead prediction before seeing it)."""
    raw = model.module if isinstance(model, DDP) else model
    raw.eval()
    device = next(raw.parameters()).device
    rank, world = rank_world()
    mine = list(range(rank, len(dataset), world))
    plan = [(mine[i:i + batch_objects], True, 0) for i in range(0, len(mine), batch_objects)]
    stats = {"nll_sum": 0.0, "count": 0.0, "sq_err": 0.0, "loss_sum": 0.0, "objects": 0.0, "prior_sum": 0.0, "prior_count": 0.0,
             "cons_sum": 0.0, "prior_nll_sum": 0.0, "prior_nll_count": 0.0}
    error = None
    try:
        for objs, _, _ in feed(dataset, plan, workers):
            batch = collate(objs).to(device)
            out = raw(batch)
            m = batch.target_mask
            nll = target_nll(out.flux_params[m], batch.target_flux[m], batch.target_error[m], out.flux_scale)
            pred = target_mean(out.flux_params[m], out.flux_scale)
            stats["nll_sum"] += float(nll.sum()); stats["count"] += float(m.sum())
            stats["sq_err"] += float((pred - batch.target_flux[m]).square().sum())
            loss_vec, _ = stage1_loss(out, batch, weights)
            stats["loss_sum"] += float(loss_vec.sum()); stats["objects"] += len(objs)
            stats["prior_sum"] += float(out.prior_error[out.prior_mask].sum()); stats["prior_count"] += float(out.prior_mask.sum())
            stats["cons_sum"] += float(out.cons_error.sum())
            mm = batch.step_mask.clone(); mm[:, 0] = False   # records the model forecast before seeing them
            stats["prior_nll_sum"] += float(target_nll(out.prior_params[mm], batch.flux[mm], batch.uncertainty[mm], out.flux_scale).sum())
            stats["prior_nll_count"] += float(mm.sum())
    except Exception as exc:  # noqa: BLE001
        error = exc
    collective_check(error, device)
    values = torch.tensor(list(stats.values()), dtype=torch.float64, device=device)
    if dist.is_initialized():
        dist.all_reduce(values)
    s = dict(zip(stats, values.tolist(), strict=True))
    def ratio(total, count):
        return total / count if count > 0 else float("nan")

    return {"flux_nll": ratio(s["nll_sum"], s["count"]), "rmse": math.sqrt(ratio(s["sq_err"], s["count"])), "targets": int(s["count"]),
            "loss": ratio(s["loss_sum"], s["objects"]), "objects": int(s["objects"]),
            "prior": ratio(s["prior_sum"], s["prior_count"]), "cons": ratio(s["cons_sum"], s["count"]),
            "prior_nll": ratio(s["prior_nll_sum"], s["prior_nll_count"]), "prior_targets": int(s["prior_nll_count"])}


# ----------------------------------------------------------------------------------------------------------------
# checkpoints
# ----------------------------------------------------------------------------------------------------------------
def save_checkpoint(directory, model, *, epoch, identity, train_state, extra_writer=None, retention_record=None):
    """Publish one complete directory atomically; optional task files are written in staging.

    ``extra_writer`` runs only on rank 0 and receives the unpublished staging path.
    A killed process may leave a hidden staging directory, never an epoch_ directory
    containing only part of the checkpoint. ``retention_record`` allows recovery
    after publication but before retention.json has been updated.
    """
    raw = model.module if isinstance(model, DDP) else model
    rank, _ = rank_world()
    device = next(raw.parameters()).device
    error = None
    if rank == 0:
        staging = None
        try:
            path = Path(directory)
            path.parent.mkdir(parents=True, exist_ok=True)
            if path.exists():
                raise FileExistsError(f"checkpoint already exists: {path}")
            staging = Path(tempfile.mkdtemp(prefix=f".{path.name}-", dir=path.parent))
            tensors = {k: v.detach().cpu().contiguous() for k, v in raw.state_dict().items()}
            save_file(tensors, staging / "model.safetensors")
            metadata = {"schema": CHECKPOINT_SCHEMA, "completed_epoch": epoch, **identity,
                        "model_sha256": hashlib.sha256((staging / "model.safetensors").read_bytes()).hexdigest()}
            if train_state is not None:
                torch.save(train_state, staging / "train_state.pt")
                metadata["train_state_sha256"] = hashlib.sha256((staging / "train_state.pt").read_bytes()).hexdigest()
            if extra_writer is not None:
                extra_writer(staging)
            if retention_record is not None:
                require_finite_metric(retention_record["value"], retention_record["criterion"])
                metadata["retention_record"] = retention_record
            metadata["committed_files"] = {
                item.name: hashlib.sha256(item.read_bytes()).hexdigest()
                for item in staging.iterdir() if item.is_file()
            }
            (staging / "checkpoint.json").write_text(json.dumps(metadata, sort_keys=True, indent=4, allow_nan=False) + "\n")
            validate_checkpoint(staging)
            os.rename(staging, path)
        except Exception as exc:  # noqa: BLE001
            error = exc
        finally:
            if staging is not None and staging.exists():
                shutil.rmtree(staging, ignore_errors=True)
    collective_check(error, device)


def require_implemented_model(meta: dict) -> None:
    """A checkpoint may record, under the keys ``ablation`` and ``ablation_stage2``, which model and head variant the
    run used (``surprise`` and ``original`` denote the model and head of this package). Any other recorded value is
    refused; a checkpoint without these keys is one of this package."""
    model, head = meta.get("ablation"), meta.get("ablation_stage2")
    if model is not None and model.get("variant") != "surprise":
        raise ValueError(f"checkpoint of the model variant {model.get('variant')!r}, which this package does not implement")
    if head is not None and head.get("head_mode") != "original":
        raise ValueError(f"checkpoint of the head variant {head.get('head_mode')!r}, which this package does not implement")


def load_model(directory, model, *, identity=None):
    raw = model.module if isinstance(model, DDP) else model
    root = Path(directory)
    meta = validate_checkpoint(root)
    if meta.get("schema") != CHECKPOINT_SCHEMA:
        raise ValueError("checkpoint schema mismatch")
    require_implemented_model(meta)
    recorded = {**meta, "config": asdict(ModelConfig.from_dict(meta["config"]))}
    if recorded["config"] != asdict(raw.config):
        raise ValueError("checkpoint model configuration mismatch")
    if identity is not None and any(recorded.get(k) != v for k, v in identity.items()):
        raise ValueError("checkpoint data/optimizer identity mismatch")
    if hashlib.sha256((root / "model.safetensors").read_bytes()).hexdigest() != meta["model_sha256"]:
        raise ValueError("checkpoint model digest mismatch")
    state = load_file(root / "model.safetensors", device=str(next(raw.parameters()).device))
    if any(v.is_floating_point() and not torch.isfinite(v).all() for v in state.values()):
        raise ValueError("checkpoint contains nonfinite tensors")
    raw.load_state_dict(state, strict=True)
    return meta


# ----------------------------------------------------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-manifest", type=Path, required=True)
    parser.add_argument("--validation-manifest", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--global-batch-size", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=0.02)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=4, help="data-loading worker processes per rank")
    parser.add_argument("--limit-objects", type=int, default=None, help="smoke tests: use only the first K objects")
    parser.add_argument("--patience", type=int, default=0, help="stop when the Validation flux NLL has not improved for this "
                        "many epochs (0 = run every epoch); the schedule is unchanged, only the loop ends early")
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
            cfg = ModelConfig.from_dict(settings["model"])
            weights = LossWeights(**settings.get("loss", {}))
            train_settings = TrainSettings(**settings.get("train", {}))
            for manifest_path in (args.train_manifest, args.validation_manifest):
                if "preparation" in read_json(manifest_path):
                    verify_ready(manifest_path)
            data = WorldSequence(args.train_manifest, cfg, role="fit_train")
            validation = WorldSequence(args.validation_manifest, cfg, role="validation")
            if set(data.object_ids) & set(validation.object_ids):
                raise ValueError("train/validation object overlap")
            if args.limit_objects:
                data.objects = data.objects[:args.limit_objects]
                validation.objects = validation.objects[:max(1, args.limit_objects // 4)]
            torch.manual_seed(args.seed)
            model = AstroWorldModel(cfg).to(device)
            n_params = sum(p.numel() for p in model.parameters())
            identity = {"config": asdict(cfg), "dataset_sha256": data.sha256, "validation_sha256": validation.sha256,
                        "loss_weights": asdict(weights), "learning_rate": args.learning_rate, "seed": args.seed,
                        "global_batch_size": args.global_batch_size, "optimizer": train_settings.describe(),
                        "epochs": args.epochs, "limit_objects": args.limit_objects}
            start = 0
            if args.resume:
                start = load_model(args.resume, model, identity=identity)["completed_epoch"]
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
        optimizer = train_settings.build(model, args.learning_rate)
        per_epoch = math.ceil(len(data) / args.global_batch_size)
        horizon = {"epochs": args.epochs, "per_epoch": per_epoch, "total_updates": per_epoch * args.epochs,
                   "global_batch_size": args.global_batch_size, "world_size": rank_world()[1]}
        total = horizon["total_updates"]
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda u: train_settings.lr_factor(u, total))
        if args.resume:
            restore_train_state(load_train_state(args.resume), optimizer, scheduler, start, horizon, device)
        retention, error = None, None
        if rank_world()[0] == 0:
            try:
                ident = {"seed": args.seed, "config_sha256": hashlib.sha256(args.config.read_bytes()).hexdigest(),
                         "train_sha256": data.sha256, "validation_sha256": validation.sha256, **horizon}
                retention = open_retention(args.output, args.resume, ident)
                print(json.dumps({"parameters": n_params, "train_objects": len(data), "validation_objects": len(validation),
                                  "window": cfg.window, "horizon": horizon}), flush=True)
            except Exception as exc:  # noqa: BLE001
                error = exc
        collective_check(error, device)
        for epoch in range(start + 1, args.epochs + 1):
            metrics = train_epoch(model, data, optimizer, weights, global_batch=args.global_batch_size, epoch=epoch,
                                  seed=args.seed, scheduler=scheduler, workers=args.workers)
            metrics["validation"] = evaluate(model, validation, weights, workers=min(2, args.workers))
            error = None
            try:
                require_finite_metric(metrics["validation"]["flux_nll"], "validation flux_nll")
            except ValueError as exc:
                error = exc
            collective_check(error, device)
            save_checkpoint(args.output / f"epoch_{epoch:04d}", model, epoch=epoch, identity=identity,
                            train_state=capture_train_state(optimizer, scheduler, epoch, horizon, device),
                            retention_record={"identity": ident, "criterion": "validation flux_nll",
                                              "value": metrics["validation"]["flux_nll"]} if rank_world()[0] == 0 else None)
            error = None
            stop = torch.zeros(1, dtype=torch.int32, device=device)
            if rank_world()[0] == 0:
                print(json.dumps({"epoch": epoch, **metrics}, sort_keys=True), flush=True)
                try:
                    retain_best_last(args.output, retention, epoch, metrics["validation"]["flux_nll"])
                    if args.patience and retention["best_epoch"] is not None and epoch - retention["best_epoch"] >= args.patience:
                        print(json.dumps({"early_stop": epoch, "best_epoch": retention["best_epoch"], "patience": args.patience}), flush=True)
                        stop += 1
                except Exception as exc:  # noqa: BLE001
                    error = exc
            collective_check(error, device)
            if dist.is_initialized():
                dist.broadcast(stop, src=0)
            if int(stop):
                break
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
