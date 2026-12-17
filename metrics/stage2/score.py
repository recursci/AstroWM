"""Score existing Stage-II exports without importing training code.

Usage: python -m metrics.stage2 --task t1|t3|t5 --pred FILE --out DIR
       [--labels LABELS.json] [--no-bootstrap | --bootstrap-replicates 2000]

Accepts AstroWM Stage-II NPZ archives, legacy T3 hazard NPZ, legacy T5
colour NPZ plus label sidecar, and JSONL rows. T1 legacy JSONL contains
object_id, step, q (39 quantiles), with ttp in a separate queries sidecar.
Self-contained JSONL: T1 q/ttp (optional probs requires target_class);
T3 hazard_logits/entry/end/censored/lo/hi;
T5 mean/std (or point), colour, delta. All rows require object_id and step.
Labels are joined by explicit keys, never row position; extra/missing/duplicate
keys and conflicting supplied labels are errors. Outputs are published as a
complete new directory only after validation and scoring succeed.
"""
from __future__ import annotations

import argparse
import gzip
import json
import numbers
import os
from pathlib import Path
import shutil
import sys
import tempfile

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from metrics.stage2 import t1_peak, t3_window, t5_color
    from metrics.stage2.provenance import sha256, scorer_digest, canonical_hash, atomic_write_json, atomic_savez
else:
    from . import t1_peak, t3_window, t5_color
    from .provenance import sha256, scorer_digest, canonical_hash, atomic_write_json, atomic_savez

import numpy as np


def _json(text):
    def invalid(value):
        raise ValueError(f'nonfinite JSON value {value}')
    def unique(items):
        out = {}
        for key, value in items:
            if key in out:
                raise ValueError(f'duplicate JSON field: {key}')
            out[key] = value
        return out
    def finite_float(value):
        number = float(value)
        if not np.isfinite(number):
            raise ValueError(f'nonfinite JSON number {value}')
        return number
    return json.loads(text, parse_constant=invalid, parse_float=finite_float, object_pairs_hook=unique)


def _number(value, name, *, integer=False):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Real) or not np.isfinite(value):
        raise ValueError(f'{name} must be a finite numeric value')
    if integer:
        if value != np.floor(value) or value < 0 or value >= 2.**63:
            raise ValueError(f'{name} must be a nonnegative exact integer')
        return int(value)
    return float(value)


def _validate_keys(rows, name):
    if not rows:
        raise ValueError(f'{name} contains no rows')
    for index, row in enumerate(rows):
        if not isinstance(row, dict):
            raise ValueError(f'{name} row {index} must be an object')
        if not isinstance(row.get('object_id'), str) or not row['object_id'].strip():
            raise ValueError(f'{name} row {index}: object_id must be a nonempty string')
        if 'step' not in row:
            raise ValueError(f'{name} row {index}: missing step')
        row['step'] = _number(row['step'], 'step', integer=True)
        for field in ('row', 'night'):
            if field in row:
                row[field] = _number(row[field], field, integer=True)
    for field in ('row', 'night'):
        if any(field in r for r in rows) and not all(field in r for r in rows):
            raise ValueError(f'{name}: {field} must be present on every row or none')
    return rows


def _read_json_rows(path, task, labels=False):
    opener = gzip.open if path.suffix == '.gz' else open
    with opener(path, 'rt', encoding='utf-8') as stream:
        if path.name.endswith(('.jsonl', '.jsonl.gz')):
            rows = [_json(line) for line in stream if line.strip()]
            info = {}
        else:
            document = _json(stream.read())
            if isinstance(document, list):
                rows, info = document, {}
            elif isinstance(document, dict):
                names = [key for key in ('queries', 'rows') if key in document]
                if len(names) != 1:
                    raise ValueError('JSON sidecar must contain exactly one rows or queries list')
                rows = document[names[0]]
                info = {k: v for k, v in document.items() if k != names[0]}
            else:
                raise ValueError('expected JSON row list or sidecar object')
    if not isinstance(rows, list):
        raise ValueError('rows must be a list')
    declared = info.get('task')
    if declared is not None and str(declared).lower() not in (task, 'b' if task == 't5' else task):
        raise ValueError('sidecar task differs from requested task')
    for row in rows:
        if isinstance(row, dict) and 'task' in row and str(row['task']).lower() != task:
            raise ValueError('JSONL row task differs from requested task')
    return _validate_keys(rows, 'labels' if labels else 'predictions'), info


def _read_npz(path, task):
    with np.load(path, allow_pickle=False) as archive:
        arrays = {key: archive[key] for key in archive.files}
    if 'object_id' not in arrays or arrays['object_id'].ndim != 1:
        raise ValueError('NPZ needs a 1-D object_id array')
    n = len(arrays['object_id']); info = {}
    if 'info' in arrays:
        if arrays['info'].shape != () or arrays['info'].dtype.kind not in 'US':
            raise ValueError('NPZ info must be a scalar JSON string')
        info = _json(str(arrays.pop('info')))
        if not isinstance(info, dict) or info.get('task') != task:
            raise ValueError('NPZ info task differs from requested task')
    # Legacy T5 writes provenance beside the NPZ. Honor its binding when present.
    sibling = path.with_suffix('.json')
    if not info and sibling.is_file():
        metadata = _json(sibling.read_text(encoding='utf-8'))
        if isinstance(metadata, dict) and any(k in metadata for k in ('labels_sha256', 'model_sha256', 'sha256')):
            for digest_field in ('sha256', 'export_npz_sha256'):
                if metadata.get(digest_field) is not None and metadata[digest_field] != sha256(path):
                    raise ValueError('prediction NPZ differs from its metadata sidecar hash')
            declared = str(metadata.get('task', task)).lower()
            if declared not in (task, 'b' if task == 't5' else task):
                raise ValueError('prediction metadata task differs from requested task')
            info = dict(metadata, metadata_sidecar=sibling.name, metadata_sidecar_sha256=sha256(sibling))
    if 'pred' in arrays:
        if info.get('kind') != 'astrowm_v3_stage2':
            raise ValueError('generic pred NPZ requires astrowm_v3_stage2 info')
        width = {'t1': 100, 't3': 60, 't5': 2}[task]
        if arrays['pred'].shape != (n, width):
            raise ValueError(f'{task} pred must have shape [n,{width}]')
        for field in ('target', 'aux', 'row'):
            if field not in arrays or arrays[field].shape != (n,):
                raise ValueError(f'Stage-II NPZ needs aligned {field}')
        prediction = arrays.pop('pred')
        if task == 't1':
            arrays.update(probs=prediction[:, :61], q=prediction[:, 61:], target_class=arrays['target'], ttp=arrays['aux'])
        elif task == 't3':
            arrays['hazard_logits'] = prediction
        else:
            with np.errstate(over='ignore', under='ignore'):
                arrays.update(mean=prediction[:, 0], std=np.exp(prediction[:, 1]), colour=arrays['target'], delta=arrays['aux'])
            if not np.isfinite(arrays['std']).all() or np.any(arrays['std'] <= 0):
                raise ValueError('T5 log_sigma exponent is outside the finite positive range')
    rows = [{} for _ in range(n)]
    # Known metadata are scalar, never rows; all other archive fields must align.
    for field, value in arrays.items():
        if value.shape == () and field in ('form', 'task'):
            scalar = value.item()
            if field == 'task' and str(scalar).lower() not in (task, 'b' if task == 't5' else task):
                raise ValueError('NPZ scalar task differs from requested task')
            for row in rows:
                row[field] = scalar
        else:
            if value.ndim not in (1, 2) or value.shape[0] != n:
                raise ValueError(f'NPZ field {field} must have n aligned rows')
            for row, item in zip(rows, value.tolist()):
                row[field] = item
    return _validate_keys(rows, 'predictions'), info


def _key_fields(rows, other=None):
    fields = ['object_id', 'step']
    for candidate in ('row', 'night'):
        if all(candidate in row for row in rows) and (other is None or all(candidate in row for row in other)):
            fields.append(candidate)
    return fields


def _index(rows, fields, source):
    indexed = {}
    for row in rows:
        key = tuple(row[field] for field in fields)
        if key in indexed:
            raise ValueError(f'duplicate {source} key {key}; use explicit row/night keys for multiple queries')
        indexed[key] = row
    return indexed


def _equal(a, b):
    if isinstance(a, numbers.Real) and isinstance(b, numbers.Real):
        # A float32 export can be joined to its original float64 label sidecar.
        return np.isfinite(a) and np.isfinite(b) and np.isclose(a, b, rtol=2e-7, atol=2e-7)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(_equal(x, y) for x, y in zip(a, b))
    return a == b


def _merge_labels(rows, labels):
    fields = _key_fields(rows, labels)
    predictions = _index(rows, fields, 'prediction')
    truth = _index(labels, fields, 'label')
    if predictions.keys() != truth.keys():
        missing = len(predictions.keys() - truth.keys()); extra = len(truth.keys() - predictions.keys())
        raise ValueError(f'prediction/label key sets differ: {missing} missing labels, {extra} extra labels')
    merged = []
    for key, prediction in predictions.items():
        label = truth[key]
        for name in prediction.keys() & label.keys():
            if not _equal(prediction[name], label[name]):
                raise ValueError(f'conflicting prediction/label field {name} at {key}')
        merged.append({**label, **prediction})
    return merged, fields


def _field(rows, names, *, required=True):
    result = []
    for index, row in enumerate(rows):
        present = [name for name in names if name in row]
        if not present:
            if required:
                raise ValueError(f'row {index}: missing {names[0]}')
            result.append(None); continue
        value = row[present[0]]
        if any(not _equal(value, row[name]) for name in present[1:]):
            raise ValueError(f'row {index}: contradictory aliases {present}')
        result.append(value)
    if not required and all(value is None for value in result):
        return None
    if any(value is None for value in result):
        raise ValueError(f'{names[0]} must be supplied on every row')
    return result


def _numbers(rows, names, *, required=True):
    result = _field(rows, names, required=required)
    return None if result is None else np.array([_number(v, names[0]) for v in result])


def _vectors(rows, names, width):
    values = _field(rows, names)
    for row in values:
        if not isinstance(row, (list, tuple)) or len(row) != width:
            raise ValueError(f'{names[0]} requires {width} values per row')
        for value in row:
            _number(value, names[0])
    return np.array(values, dtype=float)


def evaluate(pred, out, *, task, labels=None, bootstrap=True, bootstrap_replicates=2000, seed=None):
    pred, out = Path(pred), Path(out)
    labels = Path(labels) if labels is not None else None
    if task not in ('t1', 't3', 't5'):
        raise ValueError('task must be t1, t3, or t5')
    if out.exists():
        raise FileExistsError(f'output already exists: {out}')
    if isinstance(bootstrap_replicates, bool) or not isinstance(bootstrap_replicates, int) or bootstrap_replicates < 2:
        raise ValueError('bootstrap_replicates must be an integer >= 2')
    if seed is None:
        seed = {'t1': 20260930, 't3': 20261007, 't5': 20260929}[task]
    seed = _number(seed, 'bootstrap seed', integer=True)
    rows, info = _read_npz(pred, task) if pred.suffix == '.npz' else _read_json_rows(pred, task)
    label_info = {}
    if labels is not None:
        if info.get('labels_sha256') is not None and info['labels_sha256'] != sha256(labels):
            raise ValueError('label sidecar hash differs from prediction provenance')
        truth, label_info = _read_json_rows(labels, task, labels=True)
        label_manifest = label_info.get('manifest_sha256', label_info.get('provenance', {}).get('manifest_sha256'))
        if info.get('manifest_sha256') is not None and label_manifest is not None and info['manifest_sha256'] != label_manifest:
            raise ValueError('prediction and label manifest hashes differ')
        rows, fields = _merge_labels(rows, truth)
    else:
        fields = _key_fields(rows)
        _index(rows, fields, 'prediction')
    keys = {name: np.asarray([row[name] for row in rows]) for name in fields}
    objects = keys['object_id']; n = len(rows)
    result = dict(schema='bts_eval_v3.stage2.v1', task=task, rows=n, objects=len(np.unique(objects)),
                  prediction_sha256=sha256(pred), prediction_info=info,
                  labels_sha256=sha256(labels) if labels else None,
                  labels_info=label_info, key_fields=fields, scorer_digest=scorer_digest())
    extras = {}
    if task == 't1':
        q = _vectors(rows, ('q', 'quantiles'), 39)
        ttp = _numbers(rows, ('ttp',))
        probs_raw = _field(rows, ('probs', 'probabilities'), required=False)
        probs = _vectors(rows, ('probs', 'probabilities'), 61) if probs_raw is not None else None
        cls = _numbers(rows, ('target_class',), required=False)
        scores = t1_peak.evaluate(q, ttp, probs=probs, target_class=cls)
        result.update(t1_peak.summarize(scores, ttp, objects, age=_numbers(rows, ('age',), required=False),
                                       bootstrap=bootstrap, seed=seed, replicates=bootstrap_replicates))
        extras.update(ttp=ttp, quantiles=q)
        if probs is not None:
            extras.update(probabilities=probs, target_class=cls)
        protocol = {'task': task, 'levels': t1_peak.QLEVELS.tolist(), 'target_transform': 'max(ttp,0)',
                    'headline_crps': '2*mean(39 pinball losses)', 'class_support_days': [0, 30],
                    'class_overflow': 'final class includes >30 days', 'ce_probability_floor': 1e-12, 'bootstrap': bootstrap,
                    'bootstrap_replicates': bootstrap_replicates, 'bootstrap_seed': seed}
    elif task == 't3':
        h = _vectors(rows, ('hazard_logits',), 60)
        fields_t3 = {'entry': ('entry', 'entry_bin'), 'end': ('end', 'observation_end_bin'),
                     'censored': ('censored', 'right_censored'), 'lo': ('lo',), 'hi': ('hi',)}
        values = {name: _field(rows, aliases) for name, aliases in fields_t3.items()}
        # Preserve boolean typing for censoring; exact integer checks occur in t3_window.
        for name in ('entry', 'end', 'lo', 'hi'):
            if any(isinstance(v, (bool, np.bool_)) for v in values[name]):
                raise ValueError(f'{name} cannot contain booleans')
        result['metrics'] = t3_window.evaluate_windows(h, **values, object_ids=objects, bootstrap=bootstrap,
                                  bootstrap_seed=seed, bootstrap_replicates=bootstrap_replicates)
        scores = {'nll': t3_window.window_nll(h, **values)}
        extras.update(hazard_logits=h, **{name: np.asarray(value) for name, value in values.items()})
        protocol = {'task': task, 'grid_days': .5, 'bins': 60, 'horizons_days': t3_window.DEFAULT_HORIZONS_DAYS,
                    'likelihood': 'conditional on survival at delayed entry', 'brier_auc': 'resolved complete cases',
                    'bootstrap': bootstrap, 'bootstrap_replicates': bootstrap_replicates, 'bootstrap_seed': seed}
    else:
        y = _numbers(rows, ('colour', 'target'))
        delta = _numbers(rows, ('delta',))
        if np.any((delta < 3 - 2e-6) | (delta > 30 + 2e-6)):
            raise ValueError('T5 colour horizons must be within [3,30] days')
        # Only compensate for export float32 rounding at the outer protocol bounds.
        delta = np.clip(delta, 3., 30.)
        forms = _field(rows, ('form',), required=False)
        point = _numbers(rows, ('point', 'colour_point'), required=False)
        mean = _numbers(rows, ('mean', 'colour_mean'), required=False)
        std = _numbers(rows, ('std', 'colour_std'), required=False)
        if point is not None and (mean is not None or std is not None):
            raise ValueError('T5 rows cannot contain both point and Gaussian predictions')
        form = 'point' if point is not None else 'gaussian'
        if forms is not None and any(value != form for value in forms):
            raise ValueError('T5 declared form contradicts the prediction fields')
        if form == 'gaussian' and (mean is None or std is None):
            raise ValueError('T5 Gaussian rows need mean and std')
        rep = {'form': form, 'point': point} if form == 'point' else {'form': form, 'mean': mean, 'std': std}
        scores = t5_color.evaluate(rep, y)
        result['metrics'] = t5_color.summarize(scores, y)
        result['by_delta'] = {}
        for name, a, b, closed in (('[3,7)', 3, 7, False), ('[7,14)', 7, 14, False), ('[14,30]', 14, 30, True)):
            mask = (delta >= a) & ((delta <= b) if closed else (delta < b))
            result['by_delta'][name] = t5_color.summarize({k: v[mask] for k, v in scores.items()}, y[mask])
        result['libraries'] = t5_color.library_versions()
        if bootstrap:
            result['bootstrap'] = {key: (t3_window.object_cluster_bootstrap(objects, scores[key], seed, bootstrap_replicates)
                                         if np.isfinite(scores[key]).all() else None) for key in ('nll', 'crps', 'ae')}
        extras.update(target=y, delta=delta)
        if std is not None:
            extras['std'] = std
        protocol = {'task': task, 'target': 'g-r colour', 'form': form, 'horizon_days': [3, 30],
                    'delta_bins': ['[3,7)', '[7,14)', '[14,30]'], 'measurement_error_convolution': False,
                    'bootstrap': bootstrap, 'bootstrap_replicates': bootstrap_replicates, 'bootstrap_seed': seed}
    result['protocol'] = protocol
    result['protocol_sha256'] = canonical_hash(protocol)
    # Validate strict JSON before creating anything. Undefined point scores are
    # intentional NaNs in NPZ; the corresponding JSON summaries explicitly use null.
    json.dumps(result, allow_nan=False)
    out.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f'.{out.name}.', dir=out.parent))
    try:
        row_info = {name: result[name] for name in ('schema', 'task', 'prediction_sha256', 'labels_sha256',
                                                      'key_fields', 'scorer_digest', 'protocol_sha256')}
        row_info['protocol'] = protocol
        atomic_savez(staging / 'eval_rows.npz', **keys, **extras, **scores,
                     info=np.array(json.dumps(row_info, sort_keys=True, allow_nan=False)))
        result['eval_rows_sha256'] = sha256(staging / 'eval_rows.npz')
        atomic_write_json(staging / 'summary.json', result)
        if out.exists():
            raise FileExistsError(f'output appeared during scoring: {out}')
        os.rename(staging, out)
    finally:
        if staging.exists():
            shutil.rmtree(staging)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--task', required=True, choices=('t1', 't3', 't5'))
    parser.add_argument('--pred', type=Path, required=True)
    parser.add_argument('--labels', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--no-bootstrap', action='store_true')
    parser.add_argument('--bootstrap-replicates', type=int, default=2000)
    parser.add_argument('--seed', type=int)
    args = parser.parse_args(argv)
    try:
        result = evaluate(args.pred, args.out, task=args.task, labels=args.labels, bootstrap=not args.no_bootstrap,
                          bootstrap_replicates=args.bootstrap_replicates, seed=args.seed)
    except (ValueError, OSError, KeyError, TypeError) as error:
        parser.error(str(error))
    print(json.dumps({'task': result['task'], 'rows': result['rows'], 'out': str(args.out), 'metrics': result['metrics']}, allow_nan=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
