"""Measured consistency residual of the learned transition (Proposition 2 of the paper), inference only.

For a Stage-I checkpoint and a manifest role, run the world model once over every object, keep every posterior state
s_i (and, for closedness, rollouts of those states), and measure on them
  * the evaluation-mode residual  r(s, Δ) = ‖T(s, Δ) − T(T(s, Δ/2), Δ/2)‖₂  on a horizon grid (ε(Δ) = max over states, with
    mean / median / 95th percentile alongside), together with the one-jump displacement ‖T(s, Δ) − s‖₂ (a state that never
    moves also has zero residual, so the residual is only meaningful next to the displacement);
  * the same residual for other split ratios ρ at fixed horizons (the training range is ρ ~ U(0.2, 0.8));
  * the Lipschitz constant of the half jump, L(h) = max_s ‖∂T(s, h)/∂s‖₂ (exact spectral norm of the Jacobian on a
    sample of states), for the chain h = 15, 7.5, 3.75, 1.875 d;
  * a proxy for the short-jump error e(h): ‖T(s_i, Δ_ik) − s_k‖₂ between the rollout to an observed later step k and the
    posterior state of that step, binned by Δ_ik (the ideal transition is unknown, so this is a proxy, not e itself);
  * the numeric right-hand side of the bound for Δ = 30 d, K = 3.
Outputs <out>/consistency.json (all statistics) and <out>/residuals.npz (per-state arrays). Run from the AstroWM folder.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

HORIZONS = sorted(set([round(float(v), 4) for v in np.geomspace(0.5, 30.0, 25)] + [3.75, 7.5, 15.0, 30.0])) + [45.0, 60.0]
CHAIN = [30.0, 15.0, 7.5, 3.75]
HALF_JUMPS = [15.0, 7.5, 3.75, 1.875]
RHOS = [0.05, 0.1, 0.2, 1 / 3, 0.5, 2 / 3, 0.8, 0.9, 0.95]
RHO_HORIZONS = [30.0, 15.0, 7.5]
ROLLOUT_HORIZONS = [3.75, 7.5, 15.0]
E_BINS = [0.5, 1.0, 2.0, 3.75, 7.5, 15.0, 30.0]


def sha(path: Path) -> str:
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def stats(v: np.ndarray) -> dict:
    v = np.asarray(v, dtype=np.float64)
    return {"n": int(v.size), "mean": float(v.mean()), "median": float(np.median(v)), "p95": float(np.percentile(v, 95)),
            "max": float(v.max())}


def chunked(fn, S: torch.Tensor, chunk: int = 8192):
    return torch.cat([fn(S[i:i + chunk]) for i in range(0, S.shape[0], chunk)])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(allow_abbrev=False)
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--role", default=None, choices=("validation", "fit_train", "retrospective_test"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--batch-objects", type=int, default=4)
    ap.add_argument("--lipschitz-states", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit-objects", type=int, default=0, help="debug: only the first n objects")
    a = ap.parse_args(argv)

    from astrowm.data.sequence_loader import WorldSequence, collate
    from astrowm.model import AstroWorldModel, ModelConfig
    from astrowm.training.stage1_train import CHECKPOINT_SCHEMA, load_model

    t0 = time.time()
    meta = json.loads((a.checkpoint / "checkpoint.json").read_text())
    if meta.get("schema") != CHECKPOINT_SCHEMA:
        raise SystemExit("not a Stage-I checkpoint")
    model_sha = sha(a.checkpoint / "model.safetensors")
    if meta.get("model_sha256") != model_sha:
        raise SystemExit("model.safetensors does not match checkpoint.json")
    cfg = ModelConfig.from_dict(meta["config"])
    dev = torch.device(a.device)
    model = AstroWorldModel(cfg).to(dev)
    load_model(a.checkpoint, model)
    model.eval()
    T = model.transition

    def jump(S: torch.Tensor, delta: float) -> torch.Tensor:
        return T(S, torch.full(S.shape[:-1], float(delta), device=S.device, dtype=S.dtype))

    data = WorldSequence(a.manifest, cfg, role=a.role)
    n_obj = len(data) if a.limit_objects <= 0 else min(a.limit_objects, len(data))
    states, obj_ids, steps, lat_h, lat_d = [], [], [], [], []
    with torch.inference_mode():
        for start in range(0, n_obj, a.batch_objects):
            objs = [data.load_object(o) for o in range(start, min(start + a.batch_objects, n_obj))]
            batch = collate(objs).to(dev)
            res = model(batch)
            m = batch.step_mask
            st = res.state.float()
            states.append(st[m].cpu())
            for b in range(len(objs)):
                nb = int(m[b].sum())
                obj_ids += [objs[b].object_id] * nb
                steps += [int(v) for v in objs[b].source_step[:nb]]
            has_k = batch.target_event >= 0
            if bool(has_k.any()):
                tb, ts = batch.target_batch[has_k], batch.target_step[has_k]
                k = batch.target_event[has_k].clamp_min(0)
                h = batch.target_horizon[has_k].to(st.dtype)
                d = (T(st[tb, ts], h) - st[tb, k]).norm(dim=-1)
                lat_h.append(h.float().cpu()); lat_d.append(d.float().cpu())
    S0 = torch.cat(states).to(dev)
    n_states, d_model = S0.shape
    lat_h = torch.cat(lat_h).numpy() if lat_h else np.zeros(0); lat_d = torch.cat(lat_d).numpy() if lat_d else np.zeros(0)
    print(f"[{time.time() - t0:.0f}s] {n_obj} objects, {n_states} posterior states (d={d_model}), {lat_d.size} latent pairs", flush=True)

    out = {"checkpoint_model_sha256": model_sha, "completed_epoch": meta.get("completed_epoch"),
           "loss_weights": meta.get("loss_weights"),
           "role": data.role, "objects": n_obj, "posterior_states": n_states, "d": d_model,
           "state_norm": stats(S0.norm(dim=-1).cpu().numpy()), "horizons": HORIZONS, "residual": {}, "displacement": {},
           "residual_rollout_states": {}, "rho_sweep": {}, "lipschitz": {}, "e_proxy": {}, "bound": {}}
    arrays = {"object_id": np.array(obj_ids), "step": np.array(steps), "horizons": np.array(HORIZONS)}

    with torch.inference_mode():
        # 1. residual and displacement on the posterior states
        R = np.zeros((len(HORIZONS), n_states), np.float32); D = np.zeros_like(R)
        for j, h in enumerate(HORIZONS):
            one = chunked(lambda s: jump(s, h), S0)
            two = chunked(lambda s: jump(jump(s, h / 2), h / 2), S0)
            R[j] = (one - two).norm(dim=-1).cpu().numpy(); D[j] = (one - S0).norm(dim=-1).cpu().numpy()
            out["residual"][str(h)] = stats(R[j]); out["displacement"][str(h)] = stats(D[j])
            out["residual"][str(h)]["ratio_of_means"] = float(R[j].mean() / max(D[j].mean(), 1e-12))
        arrays["residual"] = R; arrays["displacement"] = D
        # 2. the same residual on rolled-out states (closedness of S): rollouts of every posterior state by 3.75 / 7.5 / 15 d
        S1 = torch.cat([chunked(lambda s: jump(s, h), S0) for h in ROLLOUT_HORIZONS])
        for h in CHAIN + [45.0, 60.0]:
            one = chunked(lambda s: jump(s, h), S1); two = chunked(lambda s: jump(jump(s, h / 2), h / 2), S1)
            out["residual_rollout_states"][str(h)] = stats((one - two).norm(dim=-1).cpu().numpy())
        out["residual_rollout_states"]["_rollout_horizons"] = ROLLOUT_HORIZONS
        # 3. split-ratio sweep
        for h in RHO_HORIZONS:
            one = chunked(lambda s: jump(s, h), S0); out["rho_sweep"][str(h)] = {}
            for rho in RHOS:
                two = chunked(lambda s: jump(jump(s, rho * h), (1 - rho) * h), S0)
                out["rho_sweep"][str(h)][f"{rho:.4f}"] = stats((one - two).norm(dim=-1).cpu().numpy())
        print(f"[{time.time() - t0:.0f}s] residual grid done", flush=True)
    # 4. Lipschitz constants of the half jumps (exact spectral norm of the Jacobian at sampled posterior states)
    g = torch.Generator().manual_seed(a.seed)
    idx = torch.randperm(n_states, generator=g)[: min(a.lipschitz_states, n_states)]
    Sl = S0[idx.to(dev)]
    lip = {}
    for h in HALF_JUMPS:
        f = lambda s: T(s, torch.full((), float(h), device=s.device, dtype=s.dtype))  # noqa: E731
        norms = []
        for i in range(0, Sl.shape[0], 64):
            J = torch.func.vmap(torch.func.jacrev(f))(Sl[i:i + 64])                     # [n, d, d]
            norms.append(torch.linalg.matrix_norm(J.detach(), ord=2).cpu())
        lip[h] = torch.cat(norms).numpy(); out["lipschitz"][str(h)] = stats(lip[h])
        arrays[f"lipschitz_{h}"] = lip[h]
    out["lipschitz"]["_states"] = int(Sl.shape[0]); arrays["lipschitz_state_index"] = idx.numpy()
    print(f"[{time.time() - t0:.0f}s] Lipschitz done", flush=True)
    # 5. proxy for the short-jump error, binned by horizon
    arrays["latent_horizon"] = lat_h; arrays["latent_distance"] = lat_d
    for lo, hi in zip(E_BINS[:-1], E_BINS[1:]):
        sel = (lat_h >= lo) & (lat_h < hi + (1e-6 if hi == 30.0 else 0))
        if sel.any():
            out["e_proxy"][f"[{lo},{hi})"] = stats(lat_d[sel])
    # 6. the bound at Δ = 30 d, K = 3: e(30) ≤ ε(30) + (1+L15) ε(15) + (1+L15)(1+L7.5) ε(7.5) + (1+L15)(1+L7.5)(1+L3.75) e(3.75)
    #    (per-level Lipschitz constants; the paper's single L is their maximum). ε from posterior ∪ rollout states (max).
    def eps(h):
        return max(out["residual"][str(h)]["max"], out["residual_rollout_states"][str(h)]["max"])
    for which, pick in (("max", "max"), ("median", "median")):
        L = [out["lipschitz"][str(h)][pick] for h in (15.0, 7.5, 3.75)]
        e375 = out["e_proxy"].get("[2.0,3.75)", {}).get(pick, float("nan"))
        terms = [eps(30.0), (1 + L[0]) * eps(15.0), (1 + L[0]) * (1 + L[1]) * eps(7.5), (1 + L[0]) * (1 + L[1]) * (1 + L[2]) * e375]
        out["bound"][f"L_{which}"] = {"L": L, "eps": [eps(30.0), eps(15.0), eps(7.5)], "e_proxy_3.75": e375, "terms": terms,
                                      "rhs": float(sum(terms)), "rhs_without_e": float(sum(terms[:3]))}
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "consistency.json").write_text(json.dumps(out, indent=4) + "\n")
    np.savez_compressed(a.out / "residuals.npz", **arrays)
    for h in CHAIN + [45.0, 60.0]:
        r, dd = out["residual"][str(h)], out["displacement"][str(h)]
        print(f"Δ={h:5.2f} d  residual mean {r['mean']:.4f} p95 {r['p95']:.4f} max {r['max']:.4f} | displacement mean {dd['mean']:.3f} | ratio {r['ratio_of_means']:.4f}")
    for h in HALF_JUMPS:
        print(f"L({h}) median {out['lipschitz'][str(h)]['median']:.3f} max {out['lipschitz'][str(h)]['max']:.3f}")
    print("bound(30 d, K=3) L_max:", json.dumps(out["bound"]["L_max"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
