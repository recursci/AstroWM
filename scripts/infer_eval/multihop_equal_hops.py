"""n equal hops versus one direct hop (inference only).

For a Stage-I checkpoint, run the world model once over every object of a manifest role, keep every posterior state s_i,
and measure for a fixed elapsed time D and n = 1..: gap_n(s) = || T(s, D) - T^n(s, D/n) ||_2 (n = 2 is the midpoint
consistency gap of the paper's figure). Writes <out>/nhop_equal.json. Run from the AstroWM folder.
"""
import argparse, hashlib, json, sys
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
NS = [2, 3, 4, 5, 6, 8, 10, 12, 16, 20, 24, 32]
DS = [30.0, 15.0, 7.5]


def sha(p):
    with open(p, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def main(argv=None):
    ap = argparse.ArgumentParser(allow_abbrev=False)
    ap.add_argument("--checkpoint", type=Path, required=True); ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--role", default=None); ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", default="cuda"); ap.add_argument("--batch-objects", type=int, default=4)
    a = ap.parse_args(argv)
    from astrowm.data.sequence_loader import WorldSequence, collate
    from astrowm.model import AstroWorldModel, ModelConfig
    from astrowm.training.stage1_train import CHECKPOINT_SCHEMA, load_model
    meta = json.loads((a.checkpoint / "checkpoint.json").read_text()); assert meta.get("schema") == CHECKPOINT_SCHEMA
    msha = sha(a.checkpoint / "model.safetensors"); assert meta.get("model_sha256") == msha
    cfg = ModelConfig.from_dict(meta["config"]); dev = torch.device(a.device); model = AstroWorldModel(cfg).to(dev)
    load_model(a.checkpoint, model); model.eval(); T = model.transition
    data = WorldSequence(a.manifest, cfg, role=a.role); states = []
    with torch.inference_mode():
        for start in range(0, len(data), a.batch_objects):
            batch = collate([data.load_object(o) for o in range(start, min(start + a.batch_objects, len(data)))]).to(dev)
            res = model(batch); states.append(res.state.float()[batch.step_mask].cpu())
        S = torch.cat(states).to(dev); out = {"model_sha256": msha, "role": data.role, "objects": len(data), "states": int(S.shape[0]), "gap": {}}
        jump = lambda s, d: T(s, torch.full(s.shape[:-1], float(d), device=s.device, dtype=s.dtype))
        for D in DS:
            out["gap"][str(D)] = {}
            for n in NS:
                g = []
                for i in range(0, S.shape[0], 8192):
                    s = S[i:i + 8192]; c = s
                    for _ in range(n): c = jump(c, D / n)
                    g.append((jump(s, D) - c).norm(dim=-1).cpu())
                g = torch.cat(g).numpy().astype(np.float64)
                out["gap"][str(D)][str(n)] = {"mean": float(g.mean()), "median": float(np.median(g)), "p95": float(np.percentile(g, 95))}
    a.out.mkdir(parents=True, exist_ok=True); (a.out / "nhop_equal.json").write_text(json.dumps(out, indent=4) + "\n")
    print(json.dumps({D: {n: round(v["mean"], 2) for n, v in d.items()} for D, d in out["gap"].items()}))


if __name__ == "__main__":
    raise SystemExit(main())
