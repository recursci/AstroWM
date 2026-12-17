"""Training recipe and run bookkeeping shared by the trainers.

* ``TrainSettings``: the config's ``"train"`` section — hybrid Muon/AdamW or plain AdamW, warm-up + cosine schedule.
* distributed helpers: ``rank_world``, ``collective_check`` (every rank fails together, never a hanging collective).
* resumable train state (optimizer, scheduler, per-rank RNG) and the ``best_last`` checkpoint retention lineage
  (keeps the best Validation epoch and the last epoch, write-ahead ``retention.json``).
* ``verify_ready``: a prepared dataset directory's READY.json digests must match the files being read.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
import torch.distributed as dist

from astrowm.data.sequence_loader import read_json

TRAIN_STATE_SCHEMA = "astrowm.world-train-state.v2"
RETENTION_SCHEMA = "astrowm.world-retention.v1"


@dataclass(frozen=True)
class TrainSettings:
    """Config section ``"train"``. ``--learning-rate`` is the Muon LR of the hidden 2-D matrices; ``adamw_lr`` the
    AdamW LR of every other parameter (embeddings, output layers, convolutions, biases, norms)."""

    optimizer: str = "muon"
    weight_decay: float = 0.01
    beta1: float = 0.9
    beta2: float = 0.999
    warmup_fraction: float = 0.03
    schedule: str = "cosine"
    min_lr_fraction: float = 0.05
    muon_momentum: float = 0.95   # Muon only
    adamw_lr: float = 0.0         # Muon only: must be > 0 (the configs set 0.001)

    def __post_init__(self):
        if self.optimizer not in ("adamw", "muon"):
            raise ValueError("optimizer must be adamw or muon")
        if self.schedule not in ("constant", "cosine"):
            raise ValueError("schedule must be constant or cosine")
        for name in ("weight_decay", "beta1", "beta2", "warmup_fraction", "min_lr_fraction", "muon_momentum", "adamw_lr"):
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
        if self.beta1 >= 1 or self.beta2 >= 1 or self.warmup_fraction >= 1 or self.min_lr_fraction > 1 or self.muon_momentum >= 1:
            raise ValueError("betas/warmup/momentum must be < 1 and min_lr_fraction <= 1")
        if self.optimizer == "muon" and self.adamw_lr <= 0:
            raise ValueError("muon needs a positive adamw_lr for non-matrix parameters")
        if self.optimizer == "adamw" and (self.muon_momentum, self.adamw_lr) != (0.95, 0.0):
            raise ValueError("muon_momentum/adamw_lr are only valid with optimizer muon")

    def describe(self) -> str:
        return json.dumps(asdict(self), sort_keys=True)

    def build(self, model: torch.nn.Module, learning_rate: float):
        if self.optimizer == "muon":
            from astrowm.training.muon import build_hybrid_muon
            return build_hybrid_muon(model, muon_lr=learning_rate, adamw_lr=self.adamw_lr, momentum=self.muon_momentum,
                                     weight_decay=self.weight_decay, betas=(self.beta1, self.beta2))
        return torch.optim.AdamW(model.parameters(), lr=learning_rate, betas=(self.beta1, self.beta2),
                                 weight_decay=self.weight_decay)

    def lr_factor(self, update: int, total_updates: int) -> float:
        """Multiplier for update index ``update`` (0-based) out of ``total_updates``."""
        total = max(1, total_updates)
        warmup = int(round(self.warmup_fraction * total))
        if warmup and update < warmup:
            return (update + 1) / warmup
        if self.schedule == "constant":
            return 1.0
        progress = min(1.0, (update - warmup) / max(1, total - warmup))
        return self.min_lr_fraction + (1 - self.min_lr_fraction) * 0.5 * (1 + math.cos(math.pi * progress))


# ----- distributed -----
def rank_world():
    return (dist.get_rank(), dist.get_world_size()) if dist.is_initialized() else (0, 1)


def collective_check(error, device):
    """Coordinate failures before entering the next collective-dependent phase."""
    ok = torch.tensor(0 if error else 1, device=device)
    if dist.is_initialized():
        dist.all_reduce(ok, op=dist.ReduceOp.MIN)
    if not int(ok):
        raise RuntimeError(f"training phase failed: {error or 'peer rank failure'}") from error


# ----- prepared dataset marker -----
def digest(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify_ready(manifest_path):
    """The folder of the file holds a READY.json whose digest of this file (keyed by the file name without .json)
    matches, and whose digests of the inventory files, when it declares any, match as well."""
    path = Path(manifest_path).resolve()
    root = path.parent
    ready = read_json(root / "READY.json")
    if ready.get("schema") != "astrowm.prepared-ready.v1" or ready.get("manifest_sha256", {}).get(path.stem) != digest(path):
        raise ValueError("prepared dataset READY manifest identity mismatch")
    for filename, field in (("quality_report.json", "quality_report_sha256"), ("asset_inventory.json", "asset_inventory_sha256"),
                            ("transfer_files.txt", "transfer_files_sha256")):
        if field in ready and ready[field] != digest(root / filename):
            raise ValueError(f"prepared dataset READY {filename} mismatch")
    return ready


# ----- resumable train state -----
def load_train_state(directory):
    root = Path(directory)
    metadata = validate_checkpoint(root)
    expected = metadata.get("train_state_sha256")
    path = root / "train_state.pt"
    if expected is None or not path.exists():
        raise ValueError("checkpoint has no resumable train_state (optimizer/scheduler/RNG)")
    if digest(path) != expected:
        raise ValueError("train_state digest mismatch")
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state.get("schema") != TRAIN_STATE_SCHEMA:
        raise ValueError(f"unsupported train_state schema {state.get('schema')!r}")
    return state


def _rank_rng_state(device):
    cuda = torch.cuda.get_rng_state(device) if device.type == "cuda" else None
    return {"torch_rng": torch.get_rng_state(), "cuda_rng": cuda}


def capture_train_state(optimizer, scheduler, epoch, horizon, device):
    """Collective: every rank must call it. Saves each rank's RNG, indexed by rank."""
    rank, world = rank_world()
    mine = _rank_rng_state(device)
    if dist.is_initialized():
        ranks = [None] * world
        dist.all_gather_object(ranks, mine)
    else:
        ranks = [mine]
    return {"schema": TRAIN_STATE_SCHEMA, "completed_epoch": epoch, "horizon": horizon,
            "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict() if scheduler is not None else None,
            "rank_rng": ranks}


def restore_train_state(state, optimizer, scheduler, start, horizon, device):
    if state.get("completed_epoch") != start:
        raise ValueError("train_state epoch does not match checkpoint epoch")
    if state.get("horizon") != horizon:
        raise ValueError(f"resume horizon mismatch: saved {state.get('horizon')} vs now {horizon} "
                         "(epochs, updates per epoch, global batch and world size must not change)")
    optimizer.load_state_dict(state["optimizer"])
    if scheduler is not None:
        if state.get("scheduler") is None:
            raise ValueError("train_state lacks scheduler state for a scheduled recipe")
        scheduler.load_state_dict(state["scheduler"])
        if scheduler.last_epoch != start * horizon["per_epoch"]:
            raise ValueError("restored scheduler step does not match the resumed epoch")
    rank, _ = rank_world()
    mine = state["rank_rng"][rank]
    torch.set_rng_state(mine["torch_rng"])
    if mine["cuda_rng"] is not None and device.type == "cuda":
        torch.cuda.set_rng_state(mine["cuda_rng"], device)


# ----- best_last retention -----
def write_json_atomic(path, document):
    path = Path(path)
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(json.dumps(document, sort_keys=True, indent=4, allow_nan=False) + "\n")
    os.replace(tmp, path)


def epoch_dirs(output):
    return sorted(int(c.name[6:]) for c in Path(output).iterdir()
                  if c.is_dir() and c.name.startswith("epoch_") and c.name[6:].isdigit())


def load_epoch_number(directory):
    epoch = read_json(Path(directory) / "checkpoint.json").get("completed_epoch")
    if type(epoch) is not int or epoch < 1:
        raise ValueError("invalid checkpoint epoch")
    return epoch


def require_finite_metric(value, name):
    if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(value):
        raise ValueError(f"selection metric {name} has no valid Validation targets or is non-finite; refusing to select or save")


def validate_checkpoint(directory):
    """Check complete published contents, including legacy checkpoints without a file inventory."""
    root = Path(directory)
    try:
        meta = read_json(root / "checkpoint.json")
        if type(meta.get("completed_epoch")) is not int or meta["completed_epoch"] < 1:
            raise ValueError("invalid checkpoint epoch")
        expected = {"model.safetensors": meta["model_sha256"]}
        if "train_state_sha256" in meta:
            expected["train_state.pt"] = meta["train_state_sha256"]
        if "stage2" in meta or (root / "task_head.json").exists():
            head = read_json(root / "task_head.json")
            if head.get("completed_epoch") != meta["completed_epoch"]:
                raise ValueError("task head and backbone epochs differ")
            expected["task_head.safetensors"] = head["head_sha256"]
        committed = meta.get("committed_files", {})
        if any(committed[name] != checksum for name, checksum in expected.items() if name in committed):
            raise ValueError("committed file inventory disagrees with checkpoint metadata")
        if committed and not set(expected).issubset(committed):
            # Older callers may attach a head after saving a Stage-I checkpoint.
            if "stage2" in meta or not (set(expected) - set(committed) <= {"task_head.safetensors"}):
                raise ValueError("committed file inventory omits required checkpoint files")
        for name, checksum in {**expected, **committed}.items():
            if Path(name).name != name or digest(root / name) != checksum:
                raise ValueError(f"checkpoint file digest mismatch: {name}")
        return meta
    except (OSError, KeyError, ValueError) as exc:
        raise ValueError(f"incomplete or invalid checkpoint {root}: {exc}") from exc


def _finish_pending_deletions(output, retention):
    """Only remove epochs already recorded in the write-ahead deletion list."""
    failed = []
    for epoch in retention.get("pending_delete", []):
        target, doomed = output / f"epoch_{epoch:04d}", output / f".deleting-epoch_{epoch:04d}"
        if target.exists():
            os.rename(target, doomed)
        shutil.rmtree(doomed, ignore_errors=True)
        if doomed.exists():
            failed.append(epoch)
    retention["pending_delete"] = failed
    write_json_atomic(output / "retention.json", retention)


def _recover_published_epochs(output, lineage):
    """Reconcile the publication→retention crash window using saved metrics and run identity."""
    _finish_pending_deletions(output, lineage)
    managed = set(lineage["managed_epochs"])
    for epoch in epoch_dirs(output):
        meta = validate_checkpoint(output / f"epoch_{epoch:04d}")
        if meta["completed_epoch"] != epoch:
            raise ValueError(f"checkpoint directory/metadata epoch mismatch: {epoch}")
        if epoch in managed:
            continue
        record = meta.get("retention_record")
        if (epoch != (lineage["last_epoch"] or 0) + 1 or not record
                or record.get("identity") != lineage["identity"]
                or record.get("criterion") != lineage["criterion"]):
            raise ValueError(f"unregistered epoch_{epoch:04d} cannot be safely recovered (missing/mismatched run identity or metric)")
        require_finite_metric(record.get("value"), record.get("criterion"))
        retain_best_last(output, lineage, epoch, record["value"])
        managed = set(lineage["managed_epochs"])


def open_retention(output, resume, identity, *, criterion="validation flux_nll"):
    """Load/start lineage and recover complete epochs published before a retention update.

    Hidden staging directories are not published checkpoints. An incomplete visible
    epoch is rejected explicitly and preserved for inspection; it is never selected.
    """
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    here = output / "retention.json"
    if resume is None:
        if epoch_dirs(output) or here.exists():
            raise ValueError(f"best_last retention refuses an output dir that already holds checkpoints: {output}")
        lineage = {"schema": RETENTION_SCHEMA, "policy": "best_last", "identity": identity,
                "criterion": criterion, "best_epoch": None, "best_value": None, "best_dir": None,
                "last_epoch": None, "managed_epochs": [], "pending_delete": [], "predecessor": None}
        write_json_atomic(here, lineage)
        return lineage
    source = here if here.exists() else Path(resume).parent / "retention.json"
    if not source.exists():
        raise ValueError("resume needs the run's retention.json lineage")
    lineage = read_json(source)
    if (lineage.get("schema") != RETENTION_SCHEMA or lineage.get("identity") != identity
            or lineage.get("criterion") != criterion):
        raise ValueError(f"retention lineage {source} is not this run's (schema/identity mismatch)")
    start = load_epoch_number(resume)
    _recover_published_epochs(source.parent, lineage)
    if source == here and Path(resume).resolve().parent != output.resolve():
        raise ValueError(f"--resume {resume} is not in the lineage of {output}")
    best_dir, best_epoch = lineage.get("best_dir"), lineage.get("best_epoch")
    if best_epoch is not None:
        validate_checkpoint(Path(best_dir) / f"epoch_{best_epoch:04d}")
    if lineage.get("last_epoch") != start:
        raise ValueError(f"latest complete epoch is {lineage.get('last_epoch')}, but --resume requests {start}; resume the latest epoch")
    if source != here:  # new per-job output dir: carry the lineage, manage only epochs created here
        if lineage.get("pending_delete"):
            raise ValueError(f"predecessor {source.parent} has unfinished deletions {lineage['pending_delete']}")
        if epoch_dirs(output):
            raise ValueError(f"best_last retention refuses an output dir that already holds checkpoints: {output}")
        lineage = {**lineage, "predecessor": str(source.parent.resolve()), "managed_epochs": [], "pending_delete": []}
    write_json_atomic(here, lineage)
    return lineage


def retain_best_last(output, retention, epoch, value):
    """Write-ahead update of retention.json, then delete managed epochs that are neither best nor last."""
    output = Path(output)
    require_finite_metric(value, retention["criterion"])
    validate_checkpoint(output / f"epoch_{epoch:04d}")
    if retention["best_value"] is None or value < retention["best_value"]:
        retention["best_epoch"], retention["best_value"] = epoch, value
        retention["best_dir"] = str(output.resolve())
    retention["last_epoch"] = epoch
    managed = sorted(set(retention["managed_epochs"]) | {epoch})
    keep = {epoch}
    if retention["best_dir"] == str(output.resolve()):
        keep.add(retention["best_epoch"])
    drop = sorted((set(retention.get("pending_delete", [])) | (set(managed) - keep)) - keep)
    retention["managed_epochs"] = sorted(keep & set(managed))
    retention["pending_delete"] = drop
    write_json_atomic(output / "retention.json", retention)
    _finish_pending_deletions(output, retention)
