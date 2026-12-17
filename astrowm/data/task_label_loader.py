"""Stage II task rows of a task file.

A T1 or T5 task file is a sequence file with the label table of the task under the key ``labels``: T1 queries
(``astrowm.t1-stage2-queries.v1``) or T5 color rows (``astrowm.t5x-labels.v1``, task B). The tables were written for the
unfiltered sequences and key their rows by ``(object_id, step)`` of those; the sequence files are the same sequences
with the records without a measured flux removed, and every kept record carries ``source_step`` (its index before the
removal), so a row maps to the kept record with that ``source_step``; rows whose query record was removed are dropped
and counted. The ``manifest_sha256`` of a table must equal the digest of the unfiltered sequences recorded in the
READY.json of the folder (``source_manifest_sha256``). T3 rows are the window labels parsed by the sequence loader
(``ObjectSequence.window_*``).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, fields

import torch
from torch import Tensor

from astrowm.data.sequence_loader import ObjectSequence, WorldSequence, number, verify_ready
from astrowm.model.output_heads import ttp_class

T1_SCHEMA = "astrowm.t1-stage2-queries.v1"
T5_SCHEMA = "astrowm.t5x-labels.v1"


@dataclass
class TaskRows:
    """Rows of one object. ``step`` indexes the record (in the loaded sequence) whose state the row is read from."""
    step: Tensor      # [R] long
    q: Tensor         # [R, q_dim] float32 (T3: empty [R, 0], q comes from the nominal conditions)
    target: Tensor    # [R] long (T1 class) | float32 (T5 colour) | long dummy (T3: window fields below)
    aux: Tensor       # [R] float32: T1 time to peak (d) | T5 δ (d) | T3 zeros
    # T3 window truth per row
    entry: Tensor     # [R] long
    end: Tensor       # [R] long
    censored: Tensor  # [R] bool
    lo: Tensor        # [R] long
    hi: Tensor        # [R] long
    row: Tensor       # [R] long: ordinal of the row among the rows of the same (object, step), in side-car order
                      #           (0 for T1 / T3); with object_id and source_step it is the stable prediction key
    lag: Tensor       # [R] float32 days: available_jd − observation_jd of the query record. The side-car horizons (T1 ttp,
                      #           T5 δ) count from the alert availability time, the state sits at the observation time, so
                      #           the head rolls T forward by horizon + lag (T3 windows count from the observation time: 0)

    @staticmethod
    def empty(q_dim: int, target_dtype=torch.long) -> "TaskRows":
        z = torch.zeros(0, dtype=torch.long)
        return TaskRows(z, torch.zeros(0, q_dim), torch.zeros(0, dtype=target_dtype), torch.zeros(0), z, z,
                        torch.zeros(0, dtype=torch.bool), z, z, z, torch.zeros(0))


@dataclass
class TaskBatch:
    batch_index: Tensor  # [R] long
    step: Tensor
    q: Tensor
    target: Tensor
    aux: Tensor
    entry: Tensor
    end: Tensor
    censored: Tensor
    lo: Tensor
    hi: Tensor
    row: Tensor
    lag: Tensor

    def to(self, device):
        return TaskBatch(**{f.name: getattr(self, f.name).to(device) for f in fields(self)})


def collate_rows(rows: list[TaskRows]) -> TaskBatch:
    bi = torch.cat([torch.full((r.step.numel(),), i, dtype=torch.long) for i, r in enumerate(rows)])
    return TaskBatch(bi, *[torch.cat([getattr(r, f.name) for r in rows]) for f in fields(TaskRows)])


def t3_rows(obj: ObjectSequence) -> TaskRows:
    idx = obj.window_mask.nonzero().flatten()
    return TaskRows(idx, torch.zeros(idx.numel(), 0), torch.zeros(idx.numel(), dtype=torch.long), torch.zeros(idx.numel()),
                    obj.window_entry[idx], obj.window_end[idx], obj.window_censored[idx], obj.window_lo[idx], obj.window_hi[idx],
                    torch.zeros(idx.numel(), dtype=torch.long), torch.zeros(idx.numel()))


def _source_sha(dataset: WorldSequence) -> str:
    ready = dataset.path.parent / "READY.json"
    if ready.exists():
        doc = verify_ready(dataset.path.parent)
        src = doc.get("source_manifest_sha256", {})
        expected = src.get(dataset.path.stem, src.get(dataset.path.name))
        if expected is not None:
            return expected
    return dataset.sha256


def load_task_rows(task: str, dataset: WorldSequence) -> tuple[dict, dict]:
    """Label table of the task file → ({object_id: TaskRows}, info). Objects without rows are absent from the dict."""
    doc = dataset.labels
    if not isinstance(doc, dict):
        raise ValueError(f"{dataset.path} carries no label table; the time-to-peak and color tasks need a task file (StageII/Peak, StageII/Color)")
    expected = _source_sha(dataset)
    step_of = {o["object_id"]: {int(e.get("source_step", k)): k for k, e in enumerate(o["events"])} for o in dataset.objects}
    events_of = {o["object_id"]: o["events"] for o in dataset.objects}
    lag_of = {o["object_id"]: [number(e["available_jd"], "available_jd") - number(e["observation_jd"], "observation_jd") for e in o["events"]]
              for o in dataset.objects}
    info = {"sha256": dataset.sha256, "source_manifest_sha256": expected,
            "rows": 0, "kept": 0, "dropped_removed_record": 0, "dropped_unknown_object": 0,
            "causal_provenance": "manifest_bound; external feature construction not certified by this loader"}
    per: dict[str, dict] = {}
    if task == "t1":
        if doc.get("schema") != T1_SCHEMA or doc.get("manifest_sha256") != expected:
            raise ValueError("T1 query side-car schema or manifest binding mismatch")
        for r in doc["queries"]:
            info["rows"] += 1
            m = step_of.get(r["object_id"])
            if m is None:
                info["dropped_unknown_object"] += 1; continue
            k = m.get(int(r["step"]))
            if k is None:
                info["dropped_removed_record"] += 1; continue
            band = int(r["band"])
            if band not in (0, 1):
                raise ValueError("T1 query band must be g or r")
            ttp = number(r["ttp"], "ttp"); age = number(r["age"], "age")
            validate_query_metadata(r, events_of[r["object_id"]][k])
            if age < 0:
                raise ValueError("T1 age must be nonnegative")
            per.setdefault(r["object_id"], {"step": [], "q": [], "target": [], "aux": [], "lag": []})
            d = per[r["object_id"]]
            d["step"].append(k); d["q"].append([float(band == 0), float(band == 1), age / 20.0])
            d["target"].append(ttp_class(ttp)); d["aux"].append(ttp); d["lag"].append(lag_of[r["object_id"]][k])
            info["kept"] += 1
        target_dtype = torch.long
    elif task == "t5":
        prov = doc.get("provenance", {})
        if doc.get("schema") != T5_SCHEMA or doc.get("task") != "B" or prov.get("manifest_sha256") != expected:
            raise ValueError("T5 label file schema/task or manifest binding mismatch")
        for r in doc["rows"]:
            info["rows"] += 1
            m = step_of.get(r["object_id"])
            if m is None:
                info["dropped_unknown_object"] += 1; continue
            k = m.get(int(r["step"]))
            if k is None:
                info["dropped_removed_record"] += 1; continue
            delta = number(r["delta"], "delta")
            if not 3.0 <= delta <= 30.0:
                raise ValueError("T5 row horizon outside [3, 30] d")
            validate_query_metadata(r, events_of[r["object_id"]][k])
            age_last = number(r["age_last"], "age_last"); age = number(r["age"], "age")
            if age_last < 0 or age < 0 or type(r["n_det"]) is not int or r["n_det"] < 0:
                raise ValueError("T5 ages and integer detection count must be nonnegative")
            per.setdefault(r["object_id"], {"step": [], "q": [], "target": [], "aux": [], "lag": []})
            d = per[r["object_id"]]
            d["step"].append(k)
            d["q"].append([number(r["c_last"], "c_last"), math.log1p(age_last), math.log1p(age) / 4.0,
                           math.log1p(r["n_det"])])
            d["target"].append(number(r["colour"], "colour")); d["aux"].append(delta); d["lag"].append(lag_of[r["object_id"]][k])
            info["kept"] += 1
        target_dtype = torch.float32
    else:
        raise ValueError("load_task_rows handles t1 and t5; T3 rows come from the manifest windows")
    dataset.labels = None                          # parsed; the table itself is not needed any more
    out = {}
    for oid, d in per.items():
        R = len(d["step"]); z = torch.zeros(R, dtype=torch.long)
        seen: dict[int, int] = {}
        ordinal = []
        for st in d["step"]:                       # side-car order within each (object, step)
            ordinal.append(seen.get(st, 0)); seen[st] = ordinal[-1] + 1
        out[oid] = TaskRows(torch.tensor(d["step"], dtype=torch.long), torch.tensor(d["q"], dtype=torch.float32),
                            torch.tensor(d["target"], dtype=target_dtype), torch.tensor(d["aux"], dtype=torch.float32),
                            z, z, torch.zeros(R, dtype=torch.bool), z, z, torch.tensor(ordinal, dtype=torch.long),
                            torch.tensor(d["lag"], dtype=torch.float32))
    info["objects"] = len(out)
    return out, info


def validate_query_metadata(row, event):
    """Check available side-car timestamps without claiming to reconstruct external photometry."""
    now = number(event["available_jd"], "available_jd")
    if "now" in row and not math.isclose(number(row["now"], "sidecar now"), now, rel_tol=0, abs_tol=1e-8):
        raise ValueError("side-car query timestamp differs from its source record")
    if "t_max_jd" in row and "ttp" in row:
        if not math.isclose(number(row["t_max_jd"], "t_max_jd") - now, row["ttp"], rel_tol=1e-6, abs_tol=1e-6):
            raise ValueError("T1 time-to-peak and query timestamp mismatch")
    if "t_night" in row and "delta" in row:
        if not math.isclose(number(row["t_night"], "t_night") - now, row["delta"], rel_tol=1e-6, abs_tol=1e-6):
            raise ValueError("T5 target horizon and query timestamp mismatch")
    # Optional receipts can expose future features; absence remains an explicit audit limitation.
    if "feature_available_jd" in row and number(row["feature_available_jd"], "feature_available_jd") > now + 1e-8:
        raise ValueError("side-car feature was not available at the query time")


class Stage2Dataset:
    """A manifest plus the task rows of its objects; ``load_object`` → (ObjectSequence, TaskRows)."""

    def __init__(self, task: str, dataset: WorldSequence, rows: dict | None):
        self.task, self.base, self.rows = task, dataset, rows
        self.q_dim = {"t1": 3, "t3": 0, "t5": 4}[task]

    def __len__(self):
        return len(self.base)

    @property
    def objects(self):
        return self.base.objects

    @objects.setter
    def objects(self, value):
        self.base.objects = value

    def load_object(self, i: int):
        obj = self.base.load_object(i)
        if self.task == "t3":
            return obj, t3_rows(obj)
        rows = self.rows.get(obj.object_id) if self.rows else None
        return obj, (rows if rows is not None else TaskRows.empty(self.q_dim, torch.long if self.task == "t1" else torch.float32))


__all__ = ["TaskRows", "TaskBatch", "collate_rows", "load_task_rows", "t3_rows", "Stage2Dataset"]
