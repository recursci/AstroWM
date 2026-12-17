"""Prespecified descriptive strata and paired object bootstrap for flux forecasts.

Object weighting means: first average each metric within an object in the selected stratum, then average objects.
For RMSE apply the square root after averaging squared errors. Empty strata are reported, never scored as zero.
These are diagnostics, not independent hypothesis tests or evidence of a causal memory contribution.
"""
from __future__ import annotations

import numpy as np

from .bootstrap import paired_object_bootstrap

STRATA = {
    "horizon_days": (0.5, 3, 7, 14, 30.000001),
    "anchor_age_days": (0, 1, 3, 7, 14, 30, np.inf),
    "global_anchor_age_days": (0, 1, 3, 7, 14, 30, np.inf),
    "history_span_days": (0, 7, 30, 90, np.inf),
    "history_records": (1, 16, 32, 64, np.inf),
    "last_gap_days": (0, 1, 3, 7, 14, np.inf),
    "target_snr": (0, 3, 5, 10, 20, np.inf),
    "target_error": (0, 1, 3, 10, 30, np.inf),
}


def weighted_summary(object_ids, rows, y):
    ids = np.asarray(object_ids)
    y = np.asarray(y, dtype=float)
    if ids.shape != y.shape:
        raise ValueError("object ids and targets must align")
    uniq, inverse = np.unique(ids, return_inverse=True)
    result = {"targets": int(y.size), "objects": int(uniq.size), "target_weighted": {}, "object_weighted": {}}
    if not y.size:
        return result
    count = np.bincount(inverse)
    values = {"nll": rows["nll"], "crps": rows["crps"], "mae": np.abs(rows["mean"] - y),
              "rmse": (rows["mean"] - y) ** 2, "mae_median": np.abs(rows["median"] - y),
              "rmse_median": (rows["median"] - y) ** 2}
    pit = np.asarray(rows["pit"])
    for name, low, high in (("picp68", .16, .84), ("picp95", .025, .975)):
        values[name] = np.where(np.isfinite(pit), ((pit >= low) & (pit <= high)).astype(float), np.nan)
    for name, v in values.items():
        v = np.asarray(v, dtype=float)
        if v.shape != y.shape:
            raise ValueError(f"{name} does not align with targets")
        a = b = None
        if np.isfinite(v).all():
            a = float(v.mean())
            b = float((np.bincount(inverse, weights=v) / count).mean())
            if name.startswith("rmse"):
                a, b = float(np.sqrt(a)), float(np.sqrt(b))
        result["target_weighted"][name] = a
        result["object_weighted"][name] = b
    return result


def stratified_report(object_ids, rows, y, metadata, *, reference_rows=None, replicates=2000, seed=20260929):
    ids, y = np.asarray(object_ids), np.asarray(y)
    masks = {}
    for name, edges in STRATA.items():
        if name not in metadata:
            continue
        v = np.asarray(metadata[name], dtype=float)
        if v.shape != y.shape:
            raise ValueError(f"metadata {name} does not align with targets")
        groups = []
        for a, b in zip(edges[:-1], edges[1:]):
            label = f"[{a:g},{b:g})"
            if name == "horizon_days" and b == edges[-1]:
                label = "[14,30]"
            groups.append((label, np.isfinite(v) & (v >= a) & (v < b)))
        covered = np.zeros(len(v), dtype=bool)
        for _, mask in groups:
            covered |= mask
        groups.append(("missing_or_outside_range", ~covered))
        masks[name] = groups

    def summary(mask):
        r = {k: np.asarray(v)[mask] for k, v in rows.items()}
        result = weighted_summary(ids[mask], r, y[mask])
        if reference_rows is not None:
            result["paired_nll_vs_reference"] = paired_object_bootstrap(
                ids[mask], np.asarray(rows["nll"])[mask], np.asarray(reference_rows["nll"])[mask],
                seed=seed, replicates=replicates)
        return result

    output = {"overall": summary(np.ones(len(y), dtype=bool)), "strata": {}, "cross_strata": {},
              "definitions": {"horizon_days": "target observation minus query availability; original benchmark clock",
                              "anchor_age_days": "age of the same-band anchor actually supplied to the decoder; missing if outside a restricted window",
                              "global_anchor_age_days": "same-band age over full available history, even if the model restricts its anchor; use for common strata across variants",
                              "object_weighted": "equal weight per object within the selected stratum",
                              "intervals": "left closed, right open; 30-day horizon upper endpoint included",
                              "scope": "conditional alert-target evaluation; no non-detection or planning claim"}}
    for name, groups in masks.items():
        output["strata"][name] = {label: summary(mask) for label, mask in groups}
    for second in ("anchor_age_days", "global_anchor_age_days", "history_span_days"):
        if "horizon_days" in masks and second in masks:
            output["cross_strata"][f"horizon_days_x_{second}"] = {
                f"{a} / {b}": summary(ma & mb)
                for a, ma in masks["horizon_days"] for b, mb in masks[second]}
    return output
