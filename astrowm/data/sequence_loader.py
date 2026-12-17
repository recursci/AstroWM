"""Whole-object sequences for AstroWM (full-sequence BPTT).

The model consumes one object at a time as a complete record sequence:
every record j carries its image triplet, photometry, observing conditions and observation time;
every step i carries its future targets (the alerts that followed within 0.5-30 d) with their
observing conditions, measured flux and the index k of the target record inside the same sequence
(for the latent-prediction loss).  All model-facing times are observation times (``observation_jd``);
``available_jd`` is used only for causal bookkeeping (manifest validation, host/catalog availability).
"""

from __future__ import annotations

import gzip
import hashlib
import io
import json
import math
from dataclasses import dataclass, fields
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from astrowm.model.config import QUERY_NAMES

SCHEMA = "astrowm.world-sequence.v1"
ROLES = ("fit_train", "validation", "retrospective_test")
ROLE_END = {"fit_train": 2459945.5, "validation": 2460310.5}   # exclusive calendar bound of the role (JD)
# Detectability-window labels are built by data_process for one nominal observing condition
# (data_process/configs/t3_nominal_g_v1.json); every label records the digest of that definition. The loader accepts
# only labels built under it and a model configured with the same horizon.
WINDOW_PROTOCOL = "astrowm.t3-nominal-window-protocol.v1"
WINDOW_PROTOCOL_SHA256 = "ed8c2573a6cf12b5d02722398c5f979d88705b338ef84776ee77fa29e4ac0a62"
WINDOW_NOMINAL_QUERY = [0, 20.8, 2.287415, 30.0, 0]   # band g, 5-sigma depth (AB mag), seeing FWHM (arcsec), exposure (s), flag
WINDOW_HORIZON_DAYS = 30.0
WINDOW_GRID_DAYS = 0.5


# ----- dataset files: the digests declared in READY.json must match the files that are read -----
def sha256_file(path: Path) -> str:
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify_ready(directory: Path, *, required: bool = True) -> dict | None:
    directory = Path(directory).resolve()
    path = directory / "READY.json"
    if not path.exists() and not required:
        return None
    doc = json.loads(path.read_text())
    declared = doc.get("manifest_sha256")
    if not isinstance(declared, dict) or not declared:
        raise ValueError("READY.json must declare nonempty manifest_sha256 bindings")
    for name, expected in declared.items():
        if not isinstance(name, str) or Path(name).name != name:
            raise ValueError("READY manifest name must be a file name or stem")
        manifest = directory / (name if name.endswith(".json") else f"{name}.json")
        if not isinstance(expected, str) or len(expected) != 64 or sha256_file(manifest) != expected:
            raise ValueError(f"READY manifest hash mismatch: {manifest.name}")
    for filename, key in (("asset_inventory.json", "asset_inventory_sha256"),
                          ("quality_report.json", "quality_report_sha256"),
                          ("transfer_files.txt", "transfer_files_sha256")):
        if key in doc and sha256_file(directory / filename) != doc[key]:
            raise ValueError(f"READY auxiliary file hash mismatch: {filename}")
    return doc


# ----- manifest primitives (data contract) -----
def number(value, name):
    if type(value) not in (float, int) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    return float(value)


def read_json(path):
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError(f"duplicate JSON key: {key}")
            result[key] = value
        return result

    def invalid(value):
        raise ValueError(f"non-finite JSON value {value}")

    return json.loads(Path(path).read_text(), object_pairs_hook=pairs, parse_constant=invalid)


def query_tensor(values):
    if len(values) != 5 or not all(math.isfinite(number(x, "query")) for x in values):
        raise ValueError("query must contain five finite observing conditions")
    if values[0] not in (0, 1, 2) or values[1] <= 0 or values[2] <= 0 or values[3] < 0:
        raise ValueError("invalid band/depth/seeing/exposure query")
    return torch.tensor(values, dtype=torch.float32)


def validate_measurement_identity(target, record):
    """Two appearances of one measurement must agree before latent-state alignment.

    Julian dates use absolute tolerance 1e-8 d (< 1 ms), never relative tolerance on a large JD.
    Other numerics allow float32 round-trip rounding (rtol=1e-6, atol=1e-6). A masked target may
    omit flux/error; any values it *does* provide are still checked against the measured record.
    """
    def same(a, b, name, *, time=False):
        if not math.isclose(number(a, name), number(b, name), rel_tol=0.0 if time else 1e-6,
                            abs_tol=1e-8 if time else 1e-6):
            raise ValueError(f"measurement_id {record['measurement_id']}: target/record {name} mismatch")

    same(target["observation_jd"], record["observation_jd"], "observation_jd", time=True)
    query_tensor(target["query"])
    query_tensor(record["current_query"])
    for i, (a, b) in enumerate(zip(target["query"], record["current_query"])):
        same(a, b, QUERY_NAMES[i])
    if target["query"][0] != record["band"] or target.get("band", record["band"]) != record["band"]:
        raise ValueError("target/record band mismatch")
    for key in ("flux", "uncertainty"):
        if target.get(key) is not None:
            same(target[key], record[key], key)


def _decode_alert_triplet(payload: bytes, candid: int, max_dimension: int = 63) -> np.ndarray:
    """One ZTF alert packet (AVRO bytes) → float32 [3,H,W] (science, reference, difference stamps). The nested
    candidate.candid must equal the manifest's candid; the mutable objectId alias is deliberately not checked."""
    from astropy.io import fits
    from fastavro import reader as avro_reader
    records = list(avro_reader(io.BytesIO(payload)))
    if len(records) != 1:
        raise ValueError(f"expected one AVRO record, got {len(records)}")
    record = records[0]
    if int(record["candidate"]["candid"]) != candid or ("candid" in record and int(record["candid"]) != candid):
        raise ValueError(f"AVRO candid mismatch for {candid}")
    planes = []
    for key in ("cutoutScience", "cutoutTemplate", "cutoutDifference"):
        cutout = record.get(key)
        if not isinstance(cutout, dict) or not isinstance(cutout.get("stampData"), bytes):
            raise ValueError(f"missing {key}.stampData")
        with fits.open(io.BytesIO(gzip.decompress(cutout["stampData"])), memmap=False, ignore_missing_simple=True) as hdus:
            data = np.asarray(hdus[0].data, dtype=np.float32)
        if data.ndim != 2 or 0 in data.shape or any(size > max_dimension for size in data.shape):
            raise ValueError(f"invalid {key} shape {data.shape}")
        if not np.isfinite(data).any():
            raise ValueError(f"{key} has no finite pixels")
        planes.append(data)
    if len({plane.shape for plane in planes}) != 1:
        raise ValueError("cross-plane stamp shapes differ")
    return np.stack(planes).astype(np.float32, copy=False)


@dataclass
class ObjectSequence:
    """One object: ``n`` records (= steps; the data have no simultaneous arrivals) and ``T`` targets."""

    object_id: str
    n: int
    time: Tensor            # [n] float64 observation_jd
    images: Tensor          # [n, 3, 63, 63] float32 (zero where invalid/absent)
    image_masks: Tensor     # [n, 3, 63, 63] bool
    image_available: Tensor # [n] bool
    flux: Tensor            # [n] float32 (physical units; every record of a dataset is measured)
    uncertainty: Tensor     # [n] float32 (> 0)
    source_step: Tensor     # [n] long: index of the record in the source (uncleaned) sequence = archive "step" key
    conditions: Tensor      # [n, 5] float32: band, depth_5sigma, seeing_psf, exposure, instrument_id
    host: Tensor            # [3, 128, 128] float32
    host_mask: Tensor       # [3, 128, 128] bool
    host_available: Tensor  # [n] bool (per step, causal)
    catalog: Tensor         # [4] float32
    catalog_mask: Tensor    # [n, 4] bool (per step, causal)
    target_step: Tensor     # [T] long: step i the target is queried from
    target_event: Tensor    # [T] long: record index k of the target alert in this sequence (-1 if absent)
    target_j: Tensor        # [T] long: position inside the step's target list (prediction archive key)
    target_horizon: Tensor  # [T] float32: t_k - t_i (days, observation times)
    target_conditions: Tensor  # [T, 5] float32
    target_flux: Tensor     # [T] float32
    target_error: Tensor    # [T] float32
    target_mask: Tensor     # [T] bool: measured flux target (loss / scoring)
    # T3 (Stage II) nominal-g observing-window truth attached to a record (all False/0 when the manifest has none)
    window_mask: Tensor     # [n] bool: record carries a window row
    window_entry: Tensor    # [n] long: first bin at risk (delayed entry)
    window_end: Tensor      # [n] long: inclusive last observed bin
    window_censored: Tensor # [n] bool: right-censored (window still open through ``end``)
    window_lo: Tensor       # [n] long: interval event bins lo..hi (inclusive); −1 when censored / no window
    window_hi: Tensor       # [n] long

    def to(self, device):
        return ObjectSequence(**{
            f.name: (getattr(self, f.name).to(device) if isinstance(getattr(self, f.name), Tensor)
                     else getattr(self, f.name)) for f in fields(self)
        })


class WorldSequence:
    """Validated manifest + hashed assets → whole-object sequences (data contract: explicit times, availability,
    missing modalities and truth provenance; no network, no pickle; every asset is hash-checked when read)."""

    def __init__(self, manifest, config, *, role: str | None = None):
        """``role``: the calendar role the file must declare (``fit_train``: before 2023, ``validation``: 2023,
        ``retrospective_test``: from 2024); by default the role declared by the file itself."""
        self.path = Path(manifest).resolve()
        self.config = config
        self.document = doc = read_json(self.path)
        role = doc.get("role") if role is None else role
        if role not in ROLES:
            raise ValueError("unsupported data role")
        if doc.get("schema") != SCHEMA or doc.get("role") != role:
            raise ValueError("manifest schema or requested data role mismatch")
        self.role = role
        self.labels = doc.pop("labels", None)        # label table of a Stage II task file (T1, T5); see task_label_loader
        self.sha256 = hashlib.sha256(self.path.read_bytes()).hexdigest()
        ready = verify_ready(self.path.parent, required=False)
        if ready is not None:
            expected = ready["manifest_sha256"].get(self.path.stem, ready["manifest_sha256"].get(self.path.name))
            if expected != self.sha256:
                raise ValueError("loaded manifest is not bound by READY.json")
        self.nominal = query_tensor(doc["nominal_query"])
        if doc.get("query_names") != list(QUERY_NAMES):
            raise ValueError("query names must match locked condition roles")
        self.objects = doc["objects"]
        if not isinstance(self.objects, list) or not self.objects:
            raise ValueError("manifest must contain objects")
        ids = [x["object_id"] for x in self.objects]
        if any(not isinstance(x, str) or not x for x in ids) or len(set(ids)) != len(ids):
            raise ValueError("object identities must be unique nonempty strings")
        for obj in self.objects:
            events = obj["events"]
            if not events:
                raise ValueError("empty object sequence")
            seen, last = set(), -math.inf
            for event in events:
                now = number(event["available_jd"], "available_jd")
                observed = number(event["observation_jd"], "observation_jd")
                if now < observed or now < last or event["event_id"] in seen:
                    raise ValueError("noncausal, unordered or repeated observation")
                if now == last:
                    raise ValueError("one record per step is required (no simultaneous arrivals)")
                if role == "fit_train" and now >= 2459945.5:
                    raise ValueError("post-2022 observation in fit_train")
                if role == "validation" and not 2459945.5 <= now < 2460310.5:
                    raise ValueError("validation observation outside 2023")
                if role == "retrospective_test" and now < 2460310.5:
                    raise ValueError("pre-2024 test observation")
                if event["band"] not in (0, 1, 2):
                    raise ValueError("band must be 0/1/2")
                ref = event.get("reference_available_jd")
                if ref is not None and number(ref, "reference_available_jd") > now:
                    raise ValueError("reference image contains future information")
                seen.add(event["event_id"]); last = now

    def __len__(self):
        return len(self.objects)

    @property
    def object_ids(self):
        return tuple(x["object_id"] for x in self.objects)

    # ----- hashed assets -----
    def _array(self, descriptor) -> Tensor:
        path = (self.path.parent / descriptor["path"]).resolve()
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != descriptor["sha256"]:
            raise ValueError(f"asset hash mismatch: {path}")
        fmt = descriptor["format"]
        if fmt == "avro":
            array = _decode_alert_triplet(raw, int(descriptor["candid"]), 63)
        elif fmt == "fits":
            from astropy.io import fits
            with fits.open(path, memmap=False) as hdus:
                array = np.array(hdus[descriptor.get("hdu", 0)].data, dtype=np.float32)
        elif fmt == "bin":
            dtype = {"float32": "<f4", "bool": "|b1"}[descriptor["dtype"]]
            shape = tuple(descriptor["shape"])
            if not shape or any(type(n) is not int or n <= 0 for n in shape):
                raise ValueError("invalid raw array shape")
            if len(raw) != math.prod(shape) * np.dtype(dtype).itemsize:
                raise ValueError("raw array size mismatch")
            array = np.frombuffer(raw, dtype=dtype).reshape(shape)
        else:
            raise ValueError("only hashed AVRO, FITS and raw .bin assets are accepted")
        return torch.from_numpy(array.copy())

    def _image(self, record, channels, size):
        """Image record → (pixels [C,size,size] with invalid pixels zeroed, valid mask, available). Triplets smaller
        than 63×63 are centred on the canonical canvas; a ``triplet_sha256`` is verified."""
        if record is None:
            x = torch.zeros(channels, size, size)
            return x, torch.zeros_like(x, dtype=torch.bool), False
        if "planes" in record:
            x = torch.stack([self._array(p) for p in record["planes"]])
        else:
            x = self._array(record["pixels"])
            if x.ndim == 2 and channels == 1:
                x = x[None]
        if x.ndim != 3 or x.shape[0] != channels or min(x.shape[1:]) < 1:
            raise ValueError("image channel/shape mismatch")
        mask = torch.isfinite(x) & (x.abs() < 1e30)
        if "mask" in record:
            supplied = self._array(record["mask"])
            if supplied.shape != x.shape or supplied.dtype != torch.bool:
                raise ValueError("image mask schema mismatch")
            mask &= supplied
        x = torch.where(mask, x, torch.zeros_like(x)).float()
        if size == 63:
            if max(x.shape[1:]) > 63:
                raise ValueError("triplet exceeds canonical canvas")
            padded = torch.zeros(channels, 63, 63); padded_mask = torch.zeros(channels, 63, 63, dtype=torch.bool)
            h, w = x.shape[1:]
            y, z = (63 - h) // 2, (63 - w) // 2
            padded[:, y:y + h, z:z + w] = x; padded_mask[:, y:y + h, z:z + w] = mask
            x, mask = padded, padded_mask
        if not mask.flatten(1).any(1).all():
            raise ValueError("available image has an empty channel")
        expected = record.get("triplet_sha256")
        if expected is not None and hashlib.sha256(x.numpy().astype("<f4").tobytes()).hexdigest() != expected:
            raise ValueError("decoded triplet differs from reviewed event tensor")
        return x, mask, True

    def load_object(self, object_index: int) -> ObjectSequence:
        obj, cfg = self.objects[object_index], self.config
        events = obj["events"]
        n = len(events)
        ids = {e["measurement_id"]: k for k, e in enumerate(events)}
        if len(ids) != n:
            raise ValueError("duplicate measurement_id inside one object")
        time = torch.tensor([number(e["observation_jd"], "observation_jd") for e in events], dtype=torch.float64)
        if n > 1 and bool((time[1:] < time[:-1]).any()):
            raise ValueError("records must be ordered by observation time")
        imgs, masks, avail = [], [], []
        for e in events:
            x, m, a = self._image(e.get("image"), 3, 63)
            imgs.append(x); masks.append(m); avail.append(a)
        flux = torch.zeros(n); unc = torch.zeros(n); source_step = torch.zeros(n, dtype=torch.long)
        cond = torch.zeros(n, 5)
        for j, e in enumerate(events):
            if e.get("flux") is None or e.get("uncertainty") is None:
                # Data contract: records without a measured flux are removed from the dataset
                # itself (data_process/scripts/build_measured_dataset.py), not handled inside the model.
                raise ValueError("record without a measured flux; build the dataset with data_process/scripts/build_measured_dataset.py")
            u = number(e["uncertainty"], "uncertainty")
            if u <= 0:
                raise ValueError("measurement uncertainty must be positive")
            flux[j] = number(e["flux"], "flux"); unc[j] = u
            source_step[j] = int(e.get("source_step", j))
            q = e.get("current_query")
            if q is None:
                raise ValueError("every record needs its observing conditions (current_query)")
            cond[j] = query_tensor(q)
            if int(cond[j, 0]) != e["band"]:
                raise ValueError("record band and current_query band differ")
        if n > 1 and bool((source_step[1:] <= source_step[:-1]).any()):
            raise ValueError("source_step must increase along the sequence")
        windows = self._windows(events, time, self.document["role"])
        # Static context with the causal availability rule (availability time of the record).
        host_record = obj.get("host")
        host, host_mask, host_ok = self._image(host_record, cfg.host_channels, 128)
        if host_ok and tuple(host.shape) != (cfg.host_channels, 128, 128):
            raise ValueError("host image must be [C,128,128]")
        if not host_ok:  # absent host: a same-shaped all-invalid placeholder so objects can be batched
            host = torch.zeros(cfg.host_channels, 128, 128); host_mask = torch.zeros_like(host, dtype=torch.bool)
        host_available = torch.zeros(n, dtype=torch.bool)
        catalog = torch.zeros(cfg.catalog_dim); catalog_mask = torch.zeros(n, cfg.catalog_dim, dtype=torch.bool)
        entries = obj.get("catalog", [])
        if len(entries) not in (0, cfg.catalog_dim):
            raise ValueError("catalog must match configured feature count")
        for i, c in enumerate(entries):
            if c is not None:
                catalog[i] = number(c["value"], "catalog value")
        for j, e in enumerate(events):
            now = number(e["available_jd"], "available_jd")
            if host_ok and host_record is not None:
                host_available[j] = max(number(host_record[k], k) for k in ("available_jd", "observation_end_jd")) <= now
            for i, c in enumerate(entries):
                if c is not None and number(c["available_jd"], "catalog availability") <= now:
                    catalog_mask[j, i] = True
        # Targets (flattened over steps).
        ts, te, tj, th, tc, tf, terr, tm = [], [], [], [], [], [], [], []
        hmax = cfg.horizon_days + 20.0 / 1440.0  # the manifest horizons use available_jd (= observation + 20 min)
        role = self.document["role"]
        # Manifest targets, in manifest order so (object, step, j) keys match the source archives.
        for i, e in enumerate(events):
            for j, target in enumerate(e.get("targets") or []):
                if target.get("source") != "D1_positive":
                    raise ValueError("Stage I trains on alert-measured (D1_positive) targets only")
                observed = number(target["observation_jd"], "target observation")
                # data contract: 0.5-30 d after the query's alert availability time
                if not 0.5 <= observed - number(e["available_jd"], "available_jd") <= cfg.horizon_days:
                    raise ValueError("manifest target horizon outside the task range")
                h = observed - float(time[i])          # model horizon: observation-time gap (≤ 30 d + 20 min)
                if not 0.0 < h <= hmax:
                    raise ValueError("manifest target precedes its query record")
                if role == "fit_train" and observed >= 2459945.5:
                    raise ValueError("post-2022 target in fit_train")
                if role == "validation" and observed >= 2460310.5:
                    raise ValueError("post-2023 target in validation")
                k = ids.get(target["measurement_id"], -1)
                if k >= 0 and k <= i:
                    raise ValueError("target must be a later record than its query step")
                if k >= 0:
                    validate_measurement_identity(target, events[k])
                if target.get("measurement_available") is True and (target.get("flux") is None or target.get("uncertainty") is None):
                    raise ValueError("available target must supply both flux and uncertainty")
                ok = target.get("measurement_available") is True and target.get("flux") is not None
                ts.append(i); te.append(k); tj.append(j); th.append(h); tc.append(query_tensor(target["query"]))
                if ok:
                    err = number(target["uncertainty"], "truth uncertainty")
                    if err <= 0:
                        raise ValueError("truth uncertainty must be positive")
                    tf.append(number(target["flux"], "truth flux")); terr.append(err)
                else:
                    tf.append(0.0); terr.append(0.0)
                tm.append(ok)
        T = len(ts)
        return ObjectSequence(
            object_id=obj["object_id"], n=n, time=time,
            images=torch.stack(imgs), image_masks=torch.stack(masks), image_available=torch.tensor(avail),
            flux=flux, uncertainty=unc, source_step=source_step, conditions=cond,
            host=host, host_mask=host_mask, host_available=host_available, catalog=catalog, catalog_mask=catalog_mask,
            target_step=torch.tensor(ts, dtype=torch.long), target_event=torch.tensor(te, dtype=torch.long),
            target_j=torch.tensor(tj, dtype=torch.long), target_horizon=torch.tensor(th, dtype=torch.float32),
            target_conditions=torch.stack(tc) if T else torch.zeros(0, 5),
            target_flux=torch.tensor(tf, dtype=torch.float32), target_error=torch.tensor(terr, dtype=torch.float32),
            target_mask=torch.tensor(tm, dtype=torch.bool), **windows,
        )

    def _windows(self, events, time, role) -> dict:
        """T3 observing-window truth (nominal protocol only): bins of 0.5 d after the prediction
        observation time, K = 2 · horizon_days; the row must not reach past the role's calendar bound."""
        n = len(events)
        bins = int(round(2 * self.config.horizon_days))
        mask = torch.zeros(n, dtype=torch.bool); entry = torch.zeros(n, dtype=torch.long); end = torch.zeros(n, dtype=torch.long)
        censored = torch.zeros(n, dtype=torch.bool); lo = torch.full((n,), -1, dtype=torch.long); hi = torch.full((n,), -1, dtype=torch.long)
        protocol_sha = None
        for j, e in enumerate(events):
            w = e.get("window")
            if w is None:
                continue
            evidence_sha = w.get("evidence_sha256")
            if (w.get("source") != "D3+D4" or not isinstance(evidence_sha, str) or len(evidence_sha) != 64
                    or any(c not in "0123456789abcdef" for c in evidence_sha)):
                raise ValueError("window truth needs D3+D4 provenance")
            if not isinstance(w.get("nominal_query"), list) or query_tensor(w["nominal_query"]).tolist() != self.nominal.tolist():
                raise ValueError("window truth must use the frozen nominal query")
            if w.get("protocol") != WINDOW_PROTOCOL:
                raise ValueError("unknown or missing window protocol")
            if protocol_sha is None:
                protocol_sha = WINDOW_PROTOCOL_SHA256
                if self.nominal.tolist() != query_tensor(WINDOW_NOMINAL_QUERY).tolist():
                    raise ValueError("manifest nominal query differs from the frozen T3 protocol")
                if self.config.horizon_days != WINDOW_HORIZON_DAYS:
                    raise ValueError("T3 horizon differs from the frozen protocol")
            if w.get("protocol_config_sha256") != protocol_sha or "entry_bin" not in w:
                raise ValueError("nominal window protocol or entry binding mismatch")
            origin = float(time[j])
            through = number(w.get("evidence_through_jd"), "window evidence through")
            if through < origin:
                raise ValueError("window evidence ends before prediction")
            wend, wentry = w["observation_end_bin"], w["entry_bin"]
            if type(wend) is not int or not 0 <= wend < bins:
                raise ValueError("invalid window observation end")
            if type(wentry) is not int or not 0 <= wentry <= wend:
                raise ValueError("invalid delayed window entry")
            # Same requirement as the frozen T3 join: the declared evidence must cover the
            # scored grid endpoint. This validates coverage, not the scientific correctness of evidence.
            if through + 1e-8 < origin + (wend + 1) * WINDOW_GRID_DAYS:
                raise ValueError("window observation end lies beyond evidence_through_jd")
            limit = ROLE_END.get(role)
            if limit is not None and (origin + (wend + 1) * 0.5 >= limit or through >= limit):
                raise ValueError("window truth crosses the data split boundary")
            if type(w.get("right_censored")) is not bool:
                raise ValueError("right_censored must be boolean")
            interval = w.get("event_interval_bins")
            if w["right_censored"]:
                if interval is not None:
                    raise ValueError("censored window cannot also contain an event")
            else:
                if not isinstance(interval, list) or len(interval) != 2:
                    raise ValueError("window must specify its inclusive event interval")
                a, b = interval
                if type(a) is not int or type(b) is not int or not 0 <= a <= b <= wend or a < wentry:
                    raise ValueError("invalid first-passage interval")
                lo[j], hi[j] = a, b
            mask[j] = True; entry[j] = wentry; end[j] = wend; censored[j] = w["right_censored"]
        return dict(window_mask=mask, window_entry=entry, window_end=end, window_censored=censored, window_lo=lo, window_hi=hi)


@dataclass
class SequenceBatch:
    """Several objects padded to a common length ``N``; targets flattened with their batch index."""

    object_ids: tuple
    lengths: Tensor         # [B] long
    step_mask: Tensor       # [B, N] bool
    time: Tensor            # [B, N] float64 (padded with the last time)
    images: Tensor          # [B, N, 3, 63, 63]
    image_masks: Tensor     # [B, N, 3, 63, 63] bool
    image_available: Tensor # [B, N] bool
    flux: Tensor            # [B, N]
    uncertainty: Tensor     # [B, N]
    source_step: Tensor     # [B, N] long (-1 on padding)
    conditions: Tensor      # [B, N, 5]
    host: Tensor            # [B, 3, 128, 128]
    host_mask: Tensor       # [B, 3, 128, 128] bool
    host_available: Tensor  # [B, N] bool
    catalog: Tensor         # [B, 4]
    catalog_mask: Tensor    # [B, N, 4] bool
    target_batch: Tensor    # [T] long
    target_step: Tensor     # [T] long
    target_event: Tensor    # [T] long (-1 if absent)
    target_j: Tensor        # [T] long
    target_horizon: Tensor  # [T]
    target_conditions: Tensor  # [T, 5]
    target_flux: Tensor     # [T]
    target_error: Tensor    # [T]
    target_mask: Tensor     # [T] bool
    window_mask: Tensor     # [B, N] bool   (T3 truth, see ObjectSequence)
    window_entry: Tensor    # [B, N] long
    window_end: Tensor      # [B, N] long
    window_censored: Tensor # [B, N] bool
    window_lo: Tensor       # [B, N] long
    window_hi: Tensor       # [B, N] long

    def to(self, device):
        return SequenceBatch(**{
            f.name: (getattr(self, f.name).to(device) if isinstance(getattr(self, f.name), Tensor)
                     else getattr(self, f.name)) for f in fields(self)
        })


def collate(objects: list[ObjectSequence]) -> SequenceBatch:
    if not objects:
        raise ValueError("collate needs at least one object")
    N = max(o.n for o in objects)

    def pad(values, fill=0):
        out = []
        for o, v in zip(objects, values, strict=True):
            extra = N - o.n
            if extra:
                shape = (extra,) + tuple(v.shape[1:])
                v = torch.cat((v, torch.full(shape, fill, dtype=v.dtype) if fill != "last" else v[-1:].expand(*shape)))
            out.append(v)
        return torch.stack(out)

    lengths = torch.tensor([o.n for o in objects])
    step_mask = torch.arange(N)[None, :] < lengths[:, None]
    tb = torch.cat([torch.full((o.target_step.numel(),), i, dtype=torch.long) for i, o in enumerate(objects)])
    return SequenceBatch(
        object_ids=tuple(o.object_id for o in objects), lengths=lengths, step_mask=step_mask,
        time=pad([o.time for o in objects], "last"),
        images=pad([o.images for o in objects]), image_masks=pad([o.image_masks for o in objects], False),
        image_available=pad([o.image_available for o in objects], False),
        flux=pad([o.flux for o in objects]), uncertainty=pad([o.uncertainty for o in objects]),
        source_step=pad([o.source_step for o in objects], -1), conditions=pad([o.conditions for o in objects]),
        host=torch.stack([o.host for o in objects]), host_mask=torch.stack([o.host_mask for o in objects]),
        host_available=pad([o.host_available for o in objects], False),
        catalog=torch.stack([o.catalog for o in objects]), catalog_mask=pad([o.catalog_mask for o in objects], False),
        target_batch=tb,
        target_step=torch.cat([o.target_step for o in objects]), target_event=torch.cat([o.target_event for o in objects]),
        target_j=torch.cat([o.target_j for o in objects]), target_horizon=torch.cat([o.target_horizon for o in objects]),
        target_conditions=torch.cat([o.target_conditions for o in objects]),
        target_flux=torch.cat([o.target_flux for o in objects]), target_error=torch.cat([o.target_error for o in objects]),
        target_mask=torch.cat([o.target_mask for o in objects]),
        window_mask=pad([o.window_mask for o in objects], False), window_entry=pad([o.window_entry for o in objects]),
        window_end=pad([o.window_end for o in objects]), window_censored=pad([o.window_censored for o in objects], False),
        window_lo=pad([o.window_lo for o in objects], -1), window_hi=pad([o.window_hi for o in objects], -1),
    )


__all__ = ["ObjectSequence", "SequenceBatch", "WorldSequence", "collate", "QUERY_NAMES", "read_json", "number", "query_tensor"]
