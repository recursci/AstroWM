"""Stage-I flux-forecast prediction/evaluation of a frozen AstroWM checkpoint on one role.

  predict   checkpoint + role manifest -> per-target readout parameters (.npz:
            params [T, 4*mixtures], flux, error, keys (object_id, step, j)); one causal pass per object.
            "step" is the record's index in the source (uncleaned) sequence (manifest field source_step), so the keys
            stay those of the source data although records without a measured flux were removed from the datasets.
  evaluate  per-target NLL / CRPS / RMSE with the shared package metrics/stage1, horizon/history strata, optional
            paired object bootstrap against a reference archive on the same targets (``--restrict-reference`` first
            cuts a reference archive down to the same targets).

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

DEFAULT_SCALE = 100.0  # nMgy per readout unit when an archive predates the ``flux_scale`` info field


def sha(path: Path) -> str:
    with Path(path).open("rb") as s:
        return hashlib.file_digest(s, "sha256").hexdigest()


def save_pred(out: Path, keys, params, flux, error, info: dict, metadata: dict | None = None) -> None:
    """Shared export format: float32 readout parameters and targets,
    keys (object_id, step, j)."""
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        raise SystemExit(f"{out} exists")
    if not len(keys) or len(set(keys)) != len(keys):
        raise ValueError("prediction keys must be nonempty and unique")
    aligned = {"metadata__" + k: np.asarray(v) for k, v in (metadata or {}).items()}
    if any(v.shape != (len(keys),) for v in aligned.values()):
        raise ValueError("prediction metadata must have one scalar per target")
    if any(len(v) != len(keys) for v in (params, flux, error)):
        raise ValueError("prediction arrays must align with keys")
    np.savez_compressed(out, params=np.asarray(params, np.float32), flux=np.asarray(flux, np.float32),
                        error=np.asarray(error, np.float32), object_id=np.array([str(k[0]) for k in keys]),
                        step=np.array([int(k[1]) for k in keys]), j=np.array([int(k[2]) for k in keys]),
                        info=np.array(json.dumps(info, default=str)), **aligned)


def load_metadata(pred: Path) -> dict:
    with np.load(pred, allow_pickle=False) as z:
        return {k.removeprefix("metadata__"): z[k].copy() for k in z.files if k.startswith("metadata__")}


def target_metadata(objects, batch, target_indices, raw_objects=None, *, anchor_window=None) -> dict:
    """Export causal query diagnostics; truth SNR/error are evaluation-only strata, never model inputs.

    Both clocks are stored: observation_horizon_days is the model Δ; horizon_days is the benchmark interval measured
    from alert availability. Missing anchors have NaN age/flux and has_anchor=False. History refers to kept records.
    """
    names = ("horizon_days", "observation_horizon_days", "anchor_age_days", "has_anchor", "anchor_flux", "history_span_days",
             "history_records", "last_gap_days", "records_last_day", "target_snr", "target_error", "query_observation_jd",
             "target_observation_jd", "target_band", "global_anchor_age_days", "global_has_anchor", "global_anchor_flux")
    result = {name: [] for name in names}
    indices = target_indices.detach().cpu().tolist()
    tb = batch.target_batch.detach().cpu().numpy()
    ts = batch.target_step.detach().cpu().numpy()
    tc = batch.target_conditions.detach().cpu().numpy()
    horizons = batch.target_horizon.detach().cpu().numpy()
    targets = batch.target_flux.detach().cpu().numpy()
    errors = batch.target_error.detach().cpu().numpy()
    tables = []
    for obj in objects:
        times = obj.time.detach().cpu().numpy()
        bands = obj.conditions[:, 0].detach().cpu().numpy().astype(int)
        flux = obj.flux.detach().cpu().numpy()
        last = np.full(3, -1, dtype=int)
        by_step = np.full((obj.n, 3), -1, dtype=int)
        for s in range(obj.n):
            last[bands[s]] = s
            by_step[s] = last
        tables.append((times, flux, by_step))
    target_j = batch.target_j.detach().cpu().numpy()
    for k in indices:
        b, s, band = int(tb[k]), int(ts[k]), int(tc[k, 0])
        times, flux, anchors = tables[b]
        global_a = anchors[s, band]
        a = global_a
        if anchor_window is not None and a < s - anchor_window + 1:
            a = -1
        now = float(times[s])
        h = float(horizons[k])
        observed = now + h
        horizon = h
        if raw_objects is not None:
            record = raw_objects[b]["events"][s]
            truth = record["targets"][int(target_j[k])]
            observed = float(truth["observation_jd"])
            h = observed - now
            horizon = observed - float(record["available_jd"])
        values = (horizon, h, now - float(times[a]) if a >= 0 else np.nan, a >= 0,
                  float(flux[a]) if a >= 0 else np.nan, now - float(times[0]), s + 1,
                  now - float(times[s - 1]) if s else np.nan,
                  int(s + 1 - np.searchsorted(times[:s + 1], now - 1, side="left")),
                  abs(float(targets[k])) / float(errors[k]), float(errors[k]), now, observed, band,
                  now - float(times[global_a]) if global_a >= 0 else np.nan, global_a >= 0,
                  float(flux[global_a]) if global_a >= 0 else np.nan)
        for name, value in zip(names, values, strict=True):
            result[name].append(value)
    return result


def mixture_from_params(params: np.ndarray, scale: float = DEFAULT_SCALE) -> dict:
    """Readout parameters [T, 4K] (flux_scale units) → the scoring package's ``mixture`` representation in nMgy."""
    import torch
    from astrowm.model.output_heads import mixture_components
    logits, means, scales, nu = mixture_components(torch.as_tensor(np.asarray(params, dtype=np.float64)))
    return {"form": "mixture", "log_w": torch.log_softmax(logits, -1).numpy(), "loc": means.numpy() * scale,
            "scale": scales.numpy() * scale, "df": nu.numpy()}


def _load(pred: Path):
    z = np.load(pred)
    info = json.loads(str(z["info"]))
    if info.get("family", "student_t") != "student_t" or info.get("df") is not None:
        raise SystemExit("archive is not a Student-t mixture with learned degrees of freedom")
    keys = list(zip(z["object_id"].tolist(), z["step"].tolist(), z["j"].tolist()))
    if not keys or len(set(keys)) != len(keys):
        raise SystemExit("prediction keys must be nonempty and unique")
    rep = mixture_from_params(z["params"], float(info.get("flux_scale", DEFAULT_SCALE)))
    return keys, z["flux"].astype(np.float64), z["error"].astype(np.float64), rep, info


def evaluate(pred: Path, out: Path, reference: Path | None = None) -> dict:
    """Per-target NLL / CRPS / RMSE / MAE / PICP with ``metrics.stage1`` (rows in ``eval_rows.npz`` + ``summary.json``);
    with ``reference`` (an archive on exactly the same targets) the paired object-level bootstrap of the NLL
    difference is added. New archives also produce strata with both target and object weighting."""
    import metrics.stage1.flux_metrics as ev
    from metrics.stage1 import paired_object_bootstrap
    if out.exists():
        raise SystemExit(f"{out} exists")
    keys, y, e, rep, info = _load(pred)
    rows = ev.evaluate(rep, y, e)
    summary = ev.write_rows(out, keys, y, e, rows, {"model": "astrowm_v3", "form": "mixture", "prediction_sha256": sha(pred),
                                                    "checkpoint_model_sha256": info.get("checkpoint_model_sha256")})
    result = {"prediction_sha256": sha(pred), "metrics": summary,
              "libraries": ev.library_versions(), "scoring_protocol": "measured_flux_v3.1",
              "student_t_error_model": "scale_inflation_approximation"}
    rrows = None
    if reference is not None:
        rkeys, ry, re_, rrep, _ = _load(reference)
        if rkeys != keys or not (np.allclose(ry, y) and np.allclose(re_, e)):
            raise SystemExit("reference predictions are not on the same targets")
        rrows = ev.evaluate(rrep, ry, re_)
        result["paired_nll_vs_reference"] = paired_object_bootstrap([k[0] for k in keys], rows["nll"], rrows["nll"],
                                                                    seed=20260929, replicates=2000)
        result["reference_sha256"] = sha(reference)
    from metrics.stage1.stratified import stratified_report
    metadata = load_metadata(pred)
    result["diagnostics"] = stratified_report([k[0] for k in keys], rows, y, metadata, reference_rows=rrows)
    result["strata_metadata_available"] = bool(metadata)
    if metadata:
        np.savez_compressed(out / "target_metadata.npz", **metadata)
    (out / "summary.json").write_text(json.dumps(result, indent=4, default=float) + "\n")
    return result


def restrict_reference(pred: Path, reference: Path, out: Path) -> Path:
    """The datasets drop the query records without a measured flux (and their targets), so an archive made on the
    source data holds a superset of the keys. Write the reference restricted to the prediction's (object_id, step, j) keys, in the
    prediction's order, so the paired bootstrap (which demands identical key sets) can run. Refuses a prediction key
    missing from the reference."""
    z, r = np.load(pred), np.load(reference)
    pk = list(zip(z["object_id"].tolist(), z["step"].tolist(), z["j"].tolist()))
    rk = {k: i for i, k in enumerate(zip(r["object_id"].tolist(), r["step"].tolist(), r["j"].tolist()))}
    if len(rk) != len(r["object_id"]):
        raise SystemExit("reference has duplicate prediction keys")
    missing = [k for k in pk if k not in rk]
    if missing:
        raise SystemExit(f"{len(missing)} prediction targets are not in the reference (first: {missing[0]})")
    idx = np.array([rk[k] for k in pk])
    info = json.loads(str(r["info"])); info["subset_of"] = {"reference_sha256": sha(reference),
                                                             "reference_targets": len(rk), "kept_targets": len(pk)}
    metadata = {k: v[idx] for k, v in load_metadata(reference).items()}
    save_pred(out, pk, r["params"][idx], r["flux"][idx], r["error"][idx], info, metadata)
    return out


def predict(checkpoint: Path, manifest: Path, role: str | None, out: Path, device: str, batch_objects: int = 4) -> dict:
    import torch
    from astrowm.data.sequence_loader import WorldSequence, collate
    from astrowm.model import AstroWorldModel, ModelConfig
    from astrowm.training.stage1_train import CHECKPOINT_SCHEMA, load_model
    checkpoint = Path(checkpoint)
    meta = json.loads((checkpoint / "checkpoint.json").read_text())
    if meta.get("schema") != CHECKPOINT_SCHEMA:
        raise SystemExit("not a Stage-I checkpoint")
    model_sha = sha(checkpoint / "model.safetensors")
    if meta.get("model_sha256") != model_sha:
        raise SystemExit("model.safetensors does not match checkpoint.json")
    cfg = ModelConfig.from_dict(meta["config"])
    dev = torch.device(device)
    model = AstroWorldModel(cfg).to(dev)
    load_model(checkpoint, model)
    model.eval()
    data = WorldSequence(manifest, cfg, role=role)
    if batch_objects < 1:
        raise ValueError("batch_objects must be positive")
    keys, ps, fs, es, metadata = [], [], [], [], {}
    usage = {"objects": 0, "records": 0, "records_with_triplet": 0}
    with torch.inference_mode():
        for start in range(0, len(data), batch_objects):
            objs = [data.load_object(o) for o in range(start, min(start + batch_objects, len(data)))]
            batch = collate(objs).to(dev)
            result = model(batch)
            usage["objects"] += len(objs)
            usage["records"] += int(batch.step_mask.sum()); usage["records_with_triplet"] += int((batch.image_available & batch.step_mask).sum())
            m = batch.target_mask
            idx = m.nonzero().flatten()
            diagnostics = target_metadata(objs, batch, idx, data.objects[start:start + len(objs)],
                                          anchor_window=getattr(model, "anchor_window", None))
            for name, values in diagnostics.items():
                metadata.setdefault(name, []).extend(values)
            tb, ts, tj = batch.target_batch[idx].tolist(), batch.target_step[idx].tolist(), batch.target_j[idx].tolist()
            keys += [(objs[b].object_id, int(objs[b].source_step[s]), j) for b, s, j in zip(tb, ts, tj)]
            ps.append(result.flux_params[idx].float().cpu()); fs.append(batch.target_flux[idx].float().cpu())
            es.append(batch.target_error[idx].float().cpu())
    if not keys:
        raise ValueError("no measured targets to predict; refusing to publish an empty prediction archive")
    params, flux, error = torch.cat(ps).numpy(), torch.cat(fs).numpy(), torch.cat(es).numpy()
    info = {"kind": "astrowm_v3", "family": "student_t", "df": None, "mixtures": cfg.mixtures, "flux_scale": cfg.flux_scale,
            "checkpoint_model_sha256": model_sha, "completed_epoch": meta.get("completed_epoch"), "role": data.role,
            "vision_usage": usage, "metadata_schema": "astrowm.forecast-diagnostics.v1"}
    save_pred(out, keys, params, flux, error, info, metadata)
    return {"targets": len(keys), "out": str(out), "sha256": sha(out)}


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
    e.add_argument("--out", type=Path, required=True)
    e.add_argument("--reference", type=Path, default=None)
    e.add_argument("--restrict-reference", action="store_true",
                   help="restrict the reference archive to the prediction's targets first (written next to --out)")
    a = ap.parse_args(argv)
    if a.cmd == "predict":
        print(json.dumps(predict(a.checkpoint, a.manifest, a.role, a.out, a.device, a.batch_objects)))
    else:
        ref = a.reference
        if a.restrict_reference and ref is None:
            raise SystemExit("--restrict-reference needs --reference")
        if ref is not None and a.restrict_reference:
            ref = restrict_reference(a.pred, ref, a.out.parent / (a.out.stem + "_reference_subset.npz"))
        print(json.dumps(evaluate(a.pred, a.out, ref)["metrics"], default=float))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
