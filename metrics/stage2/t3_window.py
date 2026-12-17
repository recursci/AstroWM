"""T3 nominal-condition window scores on a 0.5-day discrete hazard grid.

Likelihoods condition on survival until delayed entry. Event rows specify an
inclusive closure interval; censored rows survive through their inclusive end.
Brier/AUC use resolved complete cases, not IPCW or an unbiased censored-cohort
estimate. IBS integrates only available requested horizons (reported explicitly).
"""
from __future__ import annotations

from importlib.metadata import version
import numpy as np
from scipy.special import log_expit, logsumexp
from sklearn.metrics import roc_auc_score
from .bootstrap import paired_object_bootstrap

GRID_DAYS = 0.5
DEFAULT_HORIZONS_DAYS = (1., 2., 3., 5., 7., 10., 15., 20., 25., 30.)
BOOTSTRAP_SEED = 20261007
BOOTSTRAP_REPLICATES = 2000


def integer_vector(value, name):
    """Reject coercions such as fractional indices, strings, and booleans."""
    a = np.asarray(value)
    if a.ndim != 1 or a.dtype.kind not in 'iuf' or not np.isfinite(a).all():
        raise ValueError(f'{name} must be a finite integer vector')
    if np.any(a != np.floor(a)) or np.any(a < -(2.**63)) or np.any(a >= 2.**63):
        raise ValueError(f'{name} must contain representable exact integers')
    return a.astype(np.int64)


def _rows(entry, end, censored, lo, hi, n_bins):
    entry, end, lo, hi = (integer_vector(v, name) for v, name in
                          ((entry, 'entry'), (end, 'end'), (lo, 'lo'), (hi, 'hi')))
    c = np.asarray(censored)
    if c.ndim != 1 or c.dtype.kind not in 'biuf' or not np.isin(c, [0, 1]).all():
        raise ValueError('censored must contain boolean or numeric 0/1 values')
    censored = c.astype(bool)
    if not (entry.shape == end.shape == censored.shape == lo.shape == hi.shape):
        raise ValueError('row arrays must be 1-D and of equal length')
    if not isinstance(n_bins, (int, np.integer)) or n_bins < 1:
        raise ValueError('hazard grid must contain at least one bin')
    if np.any((entry < 0) | (entry > end) | (end >= n_bins)):
        raise ValueError('need 0 <= entry <= end < K')
    if np.any((~censored) & ((lo < entry) | (lo > hi) | (hi > end))):
        raise ValueError('interval events need entry <= lo <= hi <= end')
    # The legacy exporter uses 0/0; the current one uses -1/-1. Neither denotes an event.
    if np.any(censored & ~(((lo == 0) & (hi == 0)) | ((lo == -1) & (hi == -1)))):
        raise ValueError('censored rows require lo=hi=-1 or the legacy lo=hi=0 sentinel')
    return entry, end, censored, lo, hi


def _hazards(value):
    raw = np.asarray(value)
    if raw.dtype.kind not in 'iuf' or raw.ndim != 2 or raw.shape[1] < 1:
        raise ValueError('hazard logits must be a finite [n, K] numeric array with K > 0')
    h = raw.astype(np.float64)
    if not np.isfinite(h).all():
        raise ValueError('hazard logits must be finite')
    return h


def _survival(h, entry=None):
    increments = log_expit(-h)
    if entry is not None:
        increments = np.where(np.arange(h.shape[1])[None, :] >= entry[:, None], increments, 0.)
    with np.errstate(over='ignore'):
        after = np.cumsum(increments, axis=1)
    if not np.isfinite(after).all():
        raise ValueError('hazard cumulative log-survival exceeds float64 range')
    before = np.concatenate([np.zeros((len(h), 1)), after[:, :-1]], axis=1)
    return after, before


def log_survival(hazard_logits):
    """Unconditional (log S_after, log S_before), each [n,K]."""
    return _survival(_hazards(hazard_logits))


def _validated(hazard_logits, entry, end, censored, lo, hi):
    h = _hazards(hazard_logits)
    arrays = _rows(entry, end, censored, lo, hi, h.shape[1])
    if len(arrays[0]) != len(h):
        raise ValueError('hazard and outcome row counts differ')
    return h, arrays


def window_nll(hazard_logits, entry, end, censored, lo, hi):
    """Conditional NLL, summed from entry to avoid subtracting huge prefixes."""
    h, (entry, end, censored, lo, hi) = _validated(hazard_logits, entry, end, censored, lo, hi)
    after, before = _survival(h, entry)
    j = np.arange(h.shape[1])[None, :]
    mask = (j >= lo[:, None]) & (j <= hi[:, None])
    with np.errstate(over='ignore'):
        masses = before + log_expit(h)
    event = logsumexp(np.where(mask, masses, -np.inf), axis=1)
    nll = -np.where(censored, after[np.arange(len(h)), end], event)
    if not np.isfinite(nll).all():
        raise ValueError('conditional NLL exceeds float64 range')
    # Tiny negative values can arise when an interval contains essentially all mass.
    return np.maximum(nll, 0.)


def horizon_status(entry, end, censored, lo, hi, k):
    """Return resolved/at-risk mask and closed-by-bin-k label."""
    if isinstance(k, (bool, np.bool_)) or not isinstance(k, (int, np.integer)) or k < 0:
        raise ValueError('horizon bin must be a nonnegative integer')
    validated_end = integer_vector(end, 'end')
    e, z, c, l, u = _rows(entry, validated_end, censored, lo, hi, max(k + 1, int(np.max(validated_end, initial=-1)) + 1))
    closed = (~c) & (u <= k)
    opened = (c & (z >= k)) | ((~c) & (l > k))
    return (e <= k) & (closed | opened), closed


def _objects(object_ids, n):
    a = np.asarray(object_ids)
    if a.shape != (n,) or a.dtype.kind not in 'US' or any(not str(v).strip() for v in a):
        raise ValueError('object_ids must be nonempty strings aligned with the rows')
    return a.astype(str)


def evaluate_windows(hazard_logits, entry, end, censored, lo, hi, object_ids,
                     horizons_days=DEFAULT_HORIZONS_DAYS, bootstrap=True,
                     bootstrap_seed=BOOTSTRAP_SEED, bootstrap_replicates=BOOTSTRAP_REPLICATES):
    h, (entry, end, censored, lo, hi) = _validated(hazard_logits, entry, end, censored, lo, hi)
    objects = _objects(object_ids, len(h))
    times = np.asarray(horizons_days, dtype=float)
    if times.ndim != 1 or not len(times) or not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
        raise ValueError('horizons must be a finite strictly increasing nonempty vector')
    grid = times / GRID_DAYS
    if np.any(np.abs(grid - np.rint(grid)) > 1e-10) or np.any(grid < 1) or np.any(grid > h.shape[1]):
        raise ValueError('horizons must lie exactly on the 0.5-day hazard grid')
    nll = window_nll(h, entry, end, censored, lo, hi)
    after, _ = _survival(h, entry)
    mean = lambda a: float(a.mean()) if len(a) else None
    out = dict(library_versions={p: version(p) for p in ('numpy', 'scipy', 'scikit-learn')},
               windows=len(h), objects=len(np.unique(objects)), interval_event_windows=int((~censored).sum()),
               censored_windows=int(censored.sum()), objects_with_event=len(np.unique(objects[~censored])),
               nll=mean(nll), nll_interval_event=mean(nll[~censored]), nll_censored=mean(nll[censored]), horizons={})
    available, briers, dropped = [], [], []
    for t, k in zip(times, np.rint(grid).astype(int) - 1):
        scored, closed = horizon_status(entry, end, censored, lo, hi, int(k))
        p = np.clip(-np.expm1(after[:, k]), 0., 1.)
        row = dict(scored=int(scored.sum()), excluded_unresolved=int(((entry <= k) & ~scored).sum()),
                   not_at_risk=int((entry > k).sum()), brier=None, auc=None)
        if scored.any():
            y, p = closed[scored].astype(int), p[scored]
            row.update(brier=float(np.mean((y - p)**2)), observed_closed_fraction=float(y.mean()),
                       mean_predicted_closed=float(p.mean()), calibration_in_the_large=float(p.mean() - y.mean()),
                       auc=float(roc_auc_score(y, p)) if 0 < y.sum() < len(y) else None)
            edges = np.linspace(0., 1., 11)
            which = np.digitize(p, edges[1:-1])
            row['reliability'] = [dict(bin=[float(edges[b]), float(edges[b+1])], n=int((which == b).sum()),
                                       mean_predicted=float(p[which == b].mean()), observed=float(y[which == b].mean()))
                                  for b in range(10) if (which == b).any()]
            available.append(float(t)); briers.append(row['brier'])
        else:
            dropped.append(float(t))
        out['horizons'][f'{t:g}d'] = row
    out['integrated_brier'] = (float(np.trapezoid(briers, available) / (available[-1] - available[0]))
                               if len(available) >= 2 else None)
    out['integrated_brier_horizons_days'] = available
    out['dropped_horizons_days'] = dropped
    strata = {'entry_bin_0': (0, 0), 'entry_bin_1_2': (1, 2), 'entry_bin_3_6': (3, 6),
              'entry_bin_7_20': (7, 20), 'entry_bin_gt20': (21, h.shape[1])}
    out['by_entry_delay'] = {name: dict(windows=int(m.sum()), nll=mean(nll[m]))
                             for name, (a, b) in strata.items() for m in [(entry >= a) & (entry <= b)]}
    if bootstrap and len(nll):
        out['bootstrap'] = object_cluster_bootstrap(objects, nll, bootstrap_seed, bootstrap_replicates)
    out['interpretation'] = ('Nominal-condition task. Brier/AUC use resolved complete cases at each horizon; '
                             'they are not IPCW estimates for the entire censored cohort. IBS drops empty horizons.')
    return out


def object_cluster_bootstrap(object_ids, values, seed=BOOTSTRAP_SEED, replicates=BOOTSTRAP_REPLICATES):
    a = np.asarray(values, dtype=np.float64)
    if not np.isfinite(a).all():
        raise ValueError('bootstrap scores must be finite')
    result = paired_object_bootstrap(object_ids, a, np.zeros_like(a), seed=seed, replicates=replicates)
    return dict(pooled=result['pooled_per_target_delta'], ci95=result['pooled_95_percentile_ci'],
                object_averaged=result['object_averaged_delta'], object_averaged_ci95=result['object_averaged_95_percentile_ci'],
                objects=result['objects'], rows=result['targets'], seed=int(seed), replicates=int(replicates))
