"""Scores of the comparison models from their Test predictions (``<task folder>/<Model>/test_pred.npz``).

    python AstroWM/scripts/benchmark/score.py stage1 | peak | window | color --dir <benchmark folder> [--models A,B,...] [--jobs N]

One table per task, with the metrics of the paper.  The metric code is ``flux_scorer/`` (pretraining) and the ``metrics`` package of AstroWM
(downstream tasks, ``PYTHONPATH=AstroWM``); nothing is trained and no GPU is needed.

Prediction files come in four layouts, recognised from their contents:

  flux forecast             the predictive distribution of every Test target of the pretraining table (mixture
                            parameters, Gaussian, quantiles or samples, as each model produces it) with the measured
                            flux, its error and the peak magnitude of the transient.  Scored with ``flux_scorer/``,
                            on all targets and on the three brightness subsets.
  task head                 output of a task head trained on a frozen backbone; same layout as the AstroWM task heads.
  time-to-peak quantiles    39 quantiles of the time to peak and the true time to peak (SALT3, Rainbow, Superphot+);
                            a query without a fit carries the Train prior quantiles of its age bin (flag ``fallback``).
  window hazards            discrete hazards of the detectability window with the window labels
                            (NFM-PF, CoxSig, ConSurv, ICALD, cenreg).
  color Gaussian            mean and standard deviation of the g - r color with the measured color
                            (Rainbow, ProFITi, LLapDiff).

Every file holds its own ground truth, so a file can be scored on its own.
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
FOLDER = {"stage1": "StageI", "peak": "StageII-Peak", "window": "StageII-Window", "color": "StageII-Color"}
CODE = {"peak": "t1", "window": "t3", "color": "t5"}
QLEVELS = np.round(np.arange(0.025, 1.0, 0.025), 3)          # quantile levels of the time-to-peak methods
SUBSETS = (("all", -np.inf, np.inf), ("saturated", -np.inf, 13.0), ("bright-end", 13.0, 14.5), ("nominal", 14.5, np.inf))


def models_of(folder: Path, wanted: str | None) -> list[str]:
    """Model folders of a task (every folder with a ``test_pred.npz``), or the ones named with ``--models``."""
    if not folder.is_dir():
        raise SystemExit(f"{folder} not found: download the benchmark predictions and unpack them so that this folder exists")
    names = sorted(p.parent.name for p in folder.glob("*/test_pred.npz"))
    if not names:
        raise SystemExit(f"no <Model>/test_pred.npz in {folder}")
    if wanted:
        missing = [m for m in wanted.split(",") if m not in names]
        if missing:
            raise SystemExit(f"no prediction file for {missing} in {folder}")
        return wanted.split(",")
    return names


# ------------------------------------------------------------------------------------------------ pretraining
def flux_representation(d, info: dict) -> dict:
    """The predictive distribution of a file in the form the flux scorer reads."""
    if str(HERE) not in sys.path:
        sys.path.insert(0, str(HERE))
    from flux_scorer.decode import mixture_from_params
    form = info["form"]
    if form == "mixture":
        return mixture_from_params(d["params"], info.get("family", "student_t"), info.get("df"), scale=float(info.get("flux_scale", 100.0)))
    if form == "gaussian":
        return {"form": form, "mean": d["mean"], "std": d["std"]}
    if form == "quantiles":
        return {"form": form, "q": d["q"], "levels": d["levels"]}
    if form == "samples":
        return {"form": form, "samples": d["samples"], "native_logpdf": -d["native_nll"]}
    raise SystemExit(f"unknown prediction form {form!r}")


def stage1_row(args) -> str:
    folder, m = args
    if str(HERE) not in sys.path:
        sys.path.insert(0, str(HERE))
    from flux_scorer.metrics import NOISE_BY_EXPORT_CONTENT, evaluate, summarize
    d = np.load(Path(folder) / m / "test_pred.npz")
    info = json.loads(str(d["info"]))
    y, e, mag = d["flux"], d["error"], d["peak_mag"]
    rows = evaluate(flux_representation(d, info), y, e, noise=NOISE_BY_EXPORT_CONTENT[info["export_content"]])
    cells = []
    for _, lo, hi in SUBSETS:
        sel = (mag >= lo) & (mag < hi)
        r = summarize({k: v[sel] if isinstance(v, np.ndarray) and len(v) == len(y) else v for k, v in rows.items()}, y[sel])
        cells.append(f"{r['nll']:8.2f} {r['rmse']:9.2f} {r['crps']:10.2f}")
    return f"{m:18s}" + "".join(f"{c:>31s}" for c in cells)


def stage1(folder: Path, names: list[str], jobs: int) -> None:
    """One process per model (each model takes several minutes on one core); rows are printed in model order."""
    from concurrent.futures import ProcessPoolExecutor
    print("World model pretraining: NLL / RMSE / CRPS, lower is better (RMSE and CRPS in nMgy).")
    print("Subsets by peak magnitude m of the transient: saturated m < 13, bright-end 13 <= m < 14.5, nominal m >= 14.5.\n")
    print(f"{'Model':18s}" + "".join(f"{name:>31s}" for name, _, _ in SUBSETS), flush=True)
    with ProcessPoolExecutor(max_workers=max(1, min(jobs, len(names)))) as pool:
        for line in pool.map(stage1_row, [(str(folder), m) for m in names]):
            print(line, flush=True)


# ------------------------------------------------------------------------------------------------ downstream tasks
def scorer(path: Path, task: str) -> dict:
    """Scores of a file with the task scorer of AstroWM (``metrics.stage2``)."""
    from metrics.stage2.score import evaluate
    with tempfile.TemporaryDirectory() as tmp:
        return evaluate(path, Path(tmp) / "eval", task=CODE[task], bootstrap=False)["metrics"]


def peak_quantiles(d) -> dict:
    """Quantile forecast of the time to peak: CRPS = 2 x mean pinball loss, MAE of the median, on the queries before
    peak; forecasts and truth are clipped at zero (the same range for every method)."""
    y, q = d["ttp"], np.maximum(d["q"], 0.0)
    keep = y > 0
    q, y = q[keep], np.maximum(y[keep], 0.0)
    diff = y[:, None] - q
    crps = 2 * np.mean(np.maximum(QLEVELS * diff, (QLEVELS - 1) * diff), axis=1)
    return {"crps": float(crps.mean()), "mae": float(np.abs(q[:, len(QLEVELS) // 2] - y).mean())}


def color_gaussian(d) -> dict:
    from scipy.stats import norm
    y, mu, sd = d["colour"], d["colour_mean"], d["colour_std"]
    z = (y - mu) / sd
    crps = sd * (z * (2 * norm.cdf(z) - 1) + 2 * norm.pdf(z) - 1 / np.sqrt(np.pi))
    return {"crps": float(crps.mean()), "mae": float(np.abs(y - mu).mean())}


def task(folder: Path, names: list[str], task: str) -> None:
    title = {"peak": "Time-to-peak prediction (days): CRPS / MAE", "window": "Detectability window estimation: NLL / IBS",
             "color": "Color evolution forecasting (mag): CRPS / MAE"}[task]
    a, b = {"peak": ("crps", "mae"), "window": ("nll", "integrated_brier"), "color": ("crps", "mae")}[task]
    label = lambda k: "IBS" if k == "integrated_brier" else k.upper()
    print(f"{title}, lower is better.\n")
    print(f"{'Model':18s}{label(a):>10s}{label(b):>10s}   prediction layout")
    for m in names:
        path = folder / m / "test_pred.npz"
        d = np.load(path)
        if "pred" in d.files:
            s, layout = scorer(path, task), "task head on a frozen backbone"
        elif task == "peak":
            s, layout = peak_quantiles(d), "quantiles"
        elif task == "color":
            s, layout = color_gaussian(d), "Gaussian"
        else:
            s, layout = scorer(path, task), "hazards"
        print(f"{m:18s}{s[a]:10.3f}{s[b]:10.3f}   {layout}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("task", choices=tuple(FOLDER))
    ap.add_argument("--models", help="comma-separated model folders (default: all)")
    ap.add_argument("--dir", type=Path, required=True, help="folder with <task folder>/<Model>/test_pred.npz")
    ap.add_argument("--jobs", type=int, default=6, help="pretraining only: models scored in parallel")
    a = ap.parse_args()
    folder = a.dir / FOLDER[a.task]
    names = models_of(folder, a.models)
    stage1(folder, names, a.jobs) if a.task == "stage1" else task(folder, names, a.task)


if __name__ == "__main__":
    main()
