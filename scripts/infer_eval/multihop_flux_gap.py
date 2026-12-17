"""Appendix evaluations of the learned transition on record pairs of a manifest role (inference only).

For every object, every query record i and every later record k with gap D = t_k - t_i in [0.5, 60] d, starting from the
posterior state s_i:
  direct   = T(s_i, D)                         (one hop)
  two      = T(T(s_i, D/2), D/2)               (two half hops; for D > 30 d every hop stays inside the training range)
  chain    = T(...T(T(s_i, Δ_i), Δ_{i+1})...)  (hops along the actual alert gaps, no observation update; n = k - i hops)
and reports, per pair: latent distances ‖direct − two‖, ‖direct − chain‖, ‖direct − s_i‖, ‖direct − s_k‖, and in flux
space the predictive mean and the NLL of the measured flux of record k decoded from each of the three states (same
readout, same conditions, same anchor = last same-band flux up to record i).
Outputs <out>/pairs.npz and <out>/meta.json. Run from the AstroWM folder.
"""
from __future__ import annotations
import argparse, hashlib, json, sys, time
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def sha(p):
    with open(p, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def main(argv=None):
    ap = argparse.ArgumentParser(allow_abbrev=False)
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--role", default=None)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--hmin", type=float, default=0.5)
    ap.add_argument("--hmax", type=float, default=60.0)
    ap.add_argument("--limit-objects", type=int, default=0)
    a = ap.parse_args(argv)
    from astrowm.data.sequence_loader import WorldSequence, collate
    from astrowm.model import AstroWorldModel, ModelConfig, target_mean, target_nll
    from astrowm.training.stage1_train import CHECKPOINT_SCHEMA, load_model
    t0 = time.time()
    meta = json.loads((a.checkpoint / "checkpoint.json").read_text())
    assert meta.get("schema") == CHECKPOINT_SCHEMA
    msha = sha(a.checkpoint / "model.safetensors"); assert meta.get("model_sha256") == msha
    cfg = ModelConfig.from_dict(meta["config"]); dev = torch.device(a.device)
    model = AstroWorldModel(cfg).to(dev)
    load_model(a.checkpoint, model); model.eval(); T = model.transition
    data = WorldSequence(a.manifest, cfg, role=a.role)
    n_obj = len(data) if a.limit_objects <= 0 else min(a.limit_objects, len(data))
    cols = {k: [] for k in ("obj", "i", "k", "h", "hops", "gap_two", "gap_chain", "disp", "to_post", "flux", "err",
                            "mean_direct", "mean_two", "mean_chain", "nll_direct", "nll_two", "nll_chain")}
    check = []
    with torch.inference_mode():
        for o in range(n_obj):
            x = collate([data.load_object(o)]).to(dev)
            res = model(x)
            n = int(x.step_mask[0].sum())
            if n < 2:
                continue
            st = res.state[0, :n].float(); tt = x.time[0, :n].double()
            band = x.conditions[0, :n, 0].long()
            (anc_f, anc_h), _ = model.anchors(x.flux, band[None] if band.dim() == 1 else band, x.step_mask) if False else model.anchors(x.flux, x.conditions[..., 0].long(), x.step_mask)
            cond_emb = model.condition_encoder(x.conditions)[0, :n]
            flux = x.flux[0, :n]; unc = x.uncertainty[0, :n]
            if o < 3 and x.target_horizon.numel():   # the manual direct route must reproduce the model's own target forecast
                tb, ts = x.target_batch, x.target_step
                fut = T(res.state[tb, ts], x.target_horizon.to(res.state.dtype))
                check.append(float((fut - res.future_state).abs().max()))
            ii, kk = torch.triu_indices(n, n, offset=1, device=dev)
            D = (tt[kk] - tt[ii]).float()
            # chain states: R[m][i] = state after m actual hops from record i
            chain = torch.zeros(len(ii), st.shape[1], device=dev)
            R = st.clone()
            for m in range(1, n):
                idx = torch.arange(0, n - m, device=dev)
                gaps = (tt[idx + m] - tt[idx + m - 1]).float()
                R = T(R[: n - m], gaps)
                sel = (kk - ii) == m
                chain[sel] = R[ii[sel]]
            keep = (D >= a.hmin) & (D <= a.hmax)
            ii, kk, D, chain = ii[keep], kk[keep], D[keep], chain[keep]
            if ii.numel() == 0:
                continue
            s_i = st[ii]
            direct = T(s_i, D); two = T(T(s_i, D / 2), D / 2)
            af = anc_f[0, ii, band[kk]]; ah = anc_h[0, ii, band[kk]]
            out = {}
            for name, s in (("direct", direct), ("two", two), ("chain", chain)):
                p = model.readout(s.to(res.state.dtype), cond_emb[kk], af, ah)
                out["mean_" + name] = target_mean(p, cfg.flux_scale).float()
                out["nll_" + name] = target_nll(p, flux[kk], unc[kk], cfg.flux_scale).float()
            vals = dict(obj=torch.full_like(ii, o), i=ii, k=kk, h=D, hops=kk - ii, gap_two=(direct - two).norm(dim=-1),
                        gap_chain=(direct - chain).norm(dim=-1), disp=(direct - s_i).norm(dim=-1), to_post=(direct - st[kk]).norm(dim=-1),
                        flux=flux[kk], err=unc[kk], **out)
            for k_, v in vals.items():
                cols[k_].append(v.detach().cpu().numpy())
            if o % 200 == 0:
                print(f"[{time.time() - t0:.0f}s] object {o}/{n_obj}", flush=True)
    arr = {k: np.concatenate(v) for k, v in cols.items()}
    a.out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.out / "pairs.npz", **arr)
    h = arr["h"]; summ = {}
    for lo, hi in ((0.5, 7.5), (7.5, 15), (15, 30), (30, 45), (45, 60)):
        m = (h >= lo) & (h < hi + (1e-6 if hi == 60 else 0))
        if m.any():
            summ[f"[{lo},{hi})"] = {"n": int(m.sum()), **{k: float(np.mean(arr[k][m])) for k in ("gap_two", "gap_chain", "disp", "to_post", "nll_direct", "nll_two", "nll_chain")},
                                    "abs_mean_diff_two": float(np.mean(np.abs(arr["mean_direct"][m] - arr["mean_two"][m]))),
                                    "abs_mean_diff_chain": float(np.mean(np.abs(arr["mean_direct"][m] - arr["mean_chain"][m]))), "hops_mean": float(arr["hops"][m].mean())}
    rec = {"checkpoint_model_sha256": msha, "completed_epoch": meta.get("completed_epoch"), "loss_weights": meta.get("loss_weights"),
           "role": data.role, "objects": n_obj, "pairs": int(h.size), "hmin": a.hmin, "hmax": a.hmax,
           "direct_route_check_max_abs": check, "summary": summ}
    (a.out / "meta.json").write_text(json.dumps(rec, indent=4) + "\n")
    print(json.dumps(rec["summary"], indent=1)); print("check", check)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
