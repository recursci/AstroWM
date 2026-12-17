"""Stage-II inference and evaluation of a task-head checkpoint on one role.

  predict   checkpoint + manifest (+ T1/T5 label file) → per-row head outputs (.npz) with keys
            (object_id, source_step, row), row = ordinal of the row within that (object, step) in label-file order
            (0 for T1/T3), so keys are stable across batch sizes and runs; one causal pass per object, no metric.
  evaluate  .npz → task scores with ``metrics/stage2`` (time-to-peak: CRPS, MAE; detectability window: NLL, IBS;
            color: CRPS, MAE), written to ``<out>/summary.json``.
Select the checkpoint on Validation (retention.json best_epoch) before evaluating a held-out role.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def sha(path: Path) -> str:
    with Path(path).open("rb") as s:
        return hashlib.file_digest(s, "sha256").hexdigest()


def predict(checkpoint: Path, manifest: Path, role: str | None, out: Path, device: str, batch_objects: int = 4) -> dict:
    import torch
    from astrowm.data.task_label_loader import Stage2Dataset, collate_rows, load_task_rows
    from astrowm.data.sequence_loader import WorldSequence, collate
    from astrowm.model.output_heads import T1PeakHead
    from astrowm.training.stage2_train import load_stage2
    if out.exists():
        raise SystemExit(f"{out} exists")
    if batch_objects < 1:
        raise ValueError("batch_objects must be positive")
    model = load_stage2(checkpoint, device)
    task = model.task
    base = WorldSequence(manifest, model.backbone.config, role=role)
    if task == "t3":
        if base.nominal.tolist() != model.nominal.tolist():
            raise SystemExit("manifest nominal query differs from the checkpoint's")
        rows, info = None, {}
    else:
        rows, info = load_task_rows(task, base)
    data = Stage2Dataset(task, base, rows)
    keys, preds, targets, aux, extra = [], [], [], [], {k: [] for k in ("entry", "end", "censored", "lo", "hi")}
    with torch.inference_mode():
        for start in range(0, len(data), batch_objects):
            pairs = [data.load_object(o) for o in range(start, min(start + batch_objects, len(data)))]
            batch = collate([o for o, _ in pairs]).to(device); tb = collate_rows([r for _, r in pairs]).to(device)
            if tb.step.numel() == 0:
                continue
            _, pred, _ = model(batch, tb)
            if task == "t1":
                pred = pred.softmax(-1)
                qs = T1PeakHead.quantiles(pred.double()); preds.append(torch.cat((pred.double(), qs), dim=-1).cpu())
            else:
                preds.append(pred.double().cpu())
            objs = [o.object_id for o, _ in pairs]; src = batch.source_step.cpu()
            bi, st, rw = tb.batch_index.cpu().tolist(), tb.step.cpu().tolist(), tb.row.cpu().tolist()
            keys += [(objs[b], int(src[b, s]), r) for b, s, r in zip(bi, st, rw)]
            targets.append(tb.target.double().cpu()); aux.append(tb.aux.double().cpu())
            for k in extra:
                extra[k].append(getattr(tb, k).cpu())
    if not keys:
        raise ValueError("no task rows to predict; refusing to publish an empty archive")
    if len(set(keys)) != len(keys):
        raise ValueError("duplicate prediction keys")
    label_counts = {k: info[k] for k in ("rows", "kept", "objects", "dropped_removed_record", "dropped_unknown_object") if k in info}
    info_doc = {"kind": "astrowm_v3_stage2", "task": task, "role": base.role,
                "checkpoint_model_sha256": sha(checkpoint / "model.safetensors"),
                "head_sha256": sha(checkpoint / "task_head.safetensors"), "labels": label_counts}
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, pred=torch.cat(preds).numpy(), target=torch.cat(targets).numpy(), aux=torch.cat(aux).numpy(),
                        object_id=np.array([k[0] for k in keys]), step=np.array([k[1] for k in keys]), row=np.array([k[2] for k in keys]),
                        **{k: torch.cat(v).numpy() for k, v in extra.items()}, info=np.array(json.dumps(info_doc, default=str)))
    return {"rows": len(keys), "out": str(out), "sha256": sha(out)}


def evaluate(pred: Path, out: Path) -> dict:
    """Task scores of a prediction archive with ``metrics.stage2`` (the scorer of the three task tables)."""
    from metrics.stage2.score import evaluate as score
    task = json.loads(str(np.load(pred)["info"]))["task"]
    return score(pred, out, task=task)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("predict")
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--role", default=None, choices=("validation", "fit_train", "retrospective_test"),
                   help="calendar role the file must declare; default: the one it declares")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", default="cpu")
    p.add_argument("--batch-objects", type=int, default=4)
    e = sub.add_parser("evaluate")
    e.add_argument("--pred", type=Path, required=True)
    e.add_argument("--out", type=Path, required=True, help="output directory")
    a = ap.parse_args(argv)
    if a.cmd == "predict":
        print(json.dumps(predict(a.checkpoint, a.manifest, a.role, a.out, a.device, a.batch_objects)))
    else:
        print(json.dumps(evaluate(a.pred, a.out)["metrics"], default=float)[:2000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
