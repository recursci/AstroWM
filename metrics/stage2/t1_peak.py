"""T1 time-to-peak evaluation retaining the existing 39-quantile protocol.

The headline CRPS is twice the mean pinball loss at 0.025:0.025:0.975;
it is a quadrature approximation, not an exact distributional CRPS. With 61
class probabilities an additional exact discrete CRPS is reported separately.
Class cross-entropy retains the existing probability floor of 1e-12.
The final 30-day class is saturated, including true peaks beyond 30 days.
"""
from __future__ import annotations
import numpy as np
from .t3_window import integer_vector, object_cluster_bootstrap

QLEVELS = np.round(np.arange(.025, 1., .025), 3)
BINS = np.arange(61, dtype=float) * .5


def _vector(value, name, n=None):
    a = np.asarray(value)
    if a.ndim != 1 or a.dtype.kind not in 'iuf' or not np.isfinite(a).all() or (n is not None and len(a) != n):
        raise ValueError(f'{name} must be a finite aligned numeric vector')
    return a.astype(float)


def probabilities(value, n):
    a = np.asarray(value)
    if a.shape != (n, 61) or a.dtype.kind not in 'iuf':
        raise ValueError('T1 probabilities must have shape [n,61]')
    a = a.astype(float)
    if not np.isfinite(a).all() or np.any(a < 0) or np.any(a > 1) or not np.allclose(a.sum(1), 1., rtol=0, atol=2e-6):
        raise ValueError('T1 probabilities must be nonnegative and sum to one')
    # Softmax exports are float32; this correction is bounded by the tolerance above.
    return a / a.sum(1, keepdims=True)


def quantiles_from_probabilities(probs):
    a = probabilities(probs, len(probs))
    cdf = a.cumsum(1)
    return np.stack([BINS[np.minimum(np.searchsorted(c, QLEVELS), 60)] for c in cdf]) if len(a) else np.empty((0, 39))


def evaluate(q, ttp, *, probs=None, target_class=None):
    ttp = _vector(ttp, 'ttp'); n = len(ttp)
    raw = np.asarray(q)
    if raw.shape != (n, 39) or raw.dtype.kind not in 'iuf' or not np.isfinite(raw).all():
        raise ValueError('T1 quantiles must be finite with shape [n,39]')
    raw = raw.astype(float)
    if np.any(np.diff(raw, axis=1) < -1e-10):
        raise ValueError('T1 quantiles must be nondecreasing')
    # Preserve the pre-existing nonnegative time-to-peak scoring transform.
    q = np.maximum(raw, 0.); y = np.maximum(ttp, 0.)
    with np.errstate(over='ignore', invalid='ignore'):
        delta = y[:, None] - q
        crps = 2 * np.maximum(QLEVELS * delta, (QLEVELS-1) * delta).mean(1)
        ae = np.abs(q[:, 19] - y)
    lo68, hi68, lo90, hi90 = [np.array([np.interp(p, QLEVELS, row) for row in q]) for p in (.16, .84, .05, .95)]
    p_gt10 = np.array([1 - np.interp(10., row, QLEVELS, left=0., right=1.) for row in q])
    rows = dict(ae=ae, crps=crps, cov68=((lo68 <= y) & (y <= hi68)).astype(float),
                cov90=((lo90 <= y) & (y <= hi90)).astype(float),
                brier_gt10_quantile_approx=(p_gt10 - (y > 10))**2)
    if probs is not None:
        p = probabilities(probs, n)
        if np.any(raw < 0) or np.any(raw > 30 + 1e-7) or np.any(np.abs(raw / .5 - np.rint(raw / .5)) > 1e-7):
            raise ValueError('61-class T1 quantiles must be on the 0:0.5:30 day support')
        idx = np.rint(q / .5).astype(int)
        cdf = p.cumsum(1)
        at = np.take_along_axis(cdf, idx, axis=1)
        before = np.take_along_axis(np.column_stack([np.zeros(n), cdf]), idx, axis=1)
        # Exporter quantile levels and probabilities can carry float32 rounding.
        if np.any(at < QLEVELS - 2e-6) or np.any(before > QLEVELS + 2e-6):
            raise ValueError('T1 quantiles disagree with the class probabilities')
        if target_class is None:
            raise ValueError('T1 class probabilities require target_class for class CE')
        cls = integer_vector(target_class, 'target_class')
        if cls.shape != (n,) or np.any((cls < 0) | (cls > 60)):
            raise ValueError('T1 target_class must be an aligned integer in [0,60]')
        # Validate class semantics away from float32 rounding at a quarter-day boundary.
        tolerance = 2 * np.spacing(np.clip(np.abs(ttp), 1., 32.).astype(np.float32)).astype(float)
        def target_bin(t):
            return np.where(t <= .25, 0, np.clip(np.ceil((t - .25) / .5), 1, 60)).astype(int)
        lower, upper = target_bin(ttp - tolerance), target_bin(ttp + tolerance)
        if np.any((cls < lower) | (cls > upper)):
            raise ValueError('T1 target_class contradicts signed ttp')
        rows['ce'] = -np.log(np.clip(p[np.arange(n), cls], 1e-12, None))
        # E|X-y| - 0.5 E|X-X'| for the discrete distribution on the stated support.
        distances = np.abs(BINS[:, None] - BINS[None, :])
        rows['crps_discrete_exact'] = (p * np.abs(BINS[None] - y[:, None])).sum(1) - .5 * np.einsum('ni,ij,nj->n', p, distances, p)
    elif target_class is not None:
        raise ValueError('target_class requires class probabilities')
    if not all(np.isfinite(v).all() for v in rows.values()):
        raise ValueError('T1 metrics exceed float64 range')
    return rows


def summarize(rows, ttp, object_ids, *, age=None, bootstrap=True, seed=20260930, replicates=2000):
    ttp = _vector(ttp, 'ttp'); n = len(ttp)
    objects = np.asarray(object_ids)
    if objects.shape != (n,) or objects.dtype.kind not in 'US' or any(not str(x).strip() for x in objects):
        raise ValueError('object_ids must be nonempty strings aligned with ttp')
    for key, value in rows.items():
        _vector(value, key, n)
    masks = {'all_pathway': np.ones(n, bool), 'pre_peak(ttp>0)': ttp > 0,
             'pre_peak_within_30_days': (ttp > 0) & (ttp <= 30), 'beyond_30_days': ttp > 30,
             'premax(ttp>5)': ttp > 5, 'early(10<=ttp<=18)': (ttp >= 10) & (ttp <= 18),
             'phase[-5,0)': (ttp > 0) & (ttp <= 5)}
    if age is not None:
        age = _vector(age, 'age', n)
        if np.any(age < 0):
            raise ValueError('age must be nonnegative')
        masks.update({'age<=5d': age <= 5, 'age(5,10]d': (age > 5) & (age <= 10),
                      'age(10,20]d': (age > 10) & (age <= 20)})
    subsets = {}
    for name, mask in masks.items():
        record = dict(n=int(mask.sum()), objects=int(len(np.unique(objects[mask]))))
        record.update({key: float(np.asarray(value)[mask].mean()) if mask.any() else None for key, value in rows.items()})
        if bootstrap and mask.any():
            for key in ('ae', 'crps'):
                record[('mae' if key == 'ae' else key) + '_bootstrap'] = object_cluster_bootstrap(
                    objects[mask], np.asarray(rows[key])[mask], seed, replicates)
        record['mae'] = record.pop('ae')
        subsets[name] = record
    return dict(metrics=subsets['pre_peak(ttp>0)'], subsets=subsets,
                range_audit=dict(ttp_over_30_days=int((ttp > 30).sum()),
                                 fraction_over_30_days=float((ttp > 30).mean()) if n else None,
                                 last_class='Saturated 30-day class includes peaks beyond 30 days; target ttp is not clipped at 30.',
                                 quantile_support_days=[0, 30] if 'ce' in rows else None),
                interpretation='Headline CRPS is the legacy 39-quantile pinball approximation. Exact discrete CRPS, when available, is a separate diagnostic. Quantile-derived >10-day Brier uses the legacy interpolation convention.')
