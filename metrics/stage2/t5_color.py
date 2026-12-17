"""Scalar Gaussian/point forecast scores, with no measurement-error convolution.

Gaussian CRPS uses the Gneiting & Raftery (2007), equation 21 closed form.
Point CRPS is absolute error; point NLL/PIT/coverage are undefined, not zero.
"""
from __future__ import annotations
import numbers
import numpy as np
from scipy.stats import norm
from sklearn.metrics import roc_auc_score


def _vector(value, name):
    a = np.asarray(value)
    if a.ndim != 1 or a.dtype.kind not in 'iuf' or not np.isfinite(a).all():
        raise ValueError(f'{name} must be a finite numeric 1-D vector')
    return a.astype(np.float64)


def _check(rep, n):
    if rep.get('form') not in ('gaussian', 'point'):
        raise ValueError('form must be gaussian or point')
    for k in (('mean', 'std') if rep['form'] == 'gaussian' else ('point',)):
        if k not in rep or _vector(rep[k], k).shape != (n,):
            raise ValueError(f'{k} must be finite with shape ({n},)')
    if rep['form'] == 'gaussian' and np.any(np.asarray(rep['std']) <= 0):
        raise ValueError('std must be positive')


def crps_normal_closed_form(y, mu, sigma):
    """Stable algebraic form of sigma[z(2Phi(z)-1)+2phi(z)-1/sqrt(pi)]."""
    y, mu, sigma = np.broadcast_arrays(*[np.asarray(v, dtype=np.float64) for v in (y, mu, sigma)])
    if not all(np.isfinite(a).all() for a in (y, mu, sigma)) or np.any(sigma <= 0):
        raise ValueError('Gaussian arguments must be finite with positive sigma')
    with np.errstate(over='ignore', invalid='ignore'):
        residual = y - mu
        z = residual / sigma
        out = residual * (2 * norm.cdf(z) - 1) + sigma * (2 * norm.pdf(z) - 1 / np.sqrt(np.pi))
    if not np.isfinite(out).all():
        raise ValueError('Gaussian CRPS exceeds float64 range')
    return np.maximum(out, 0.)


def evaluate(rep, y):
    y = _vector(y, 'target')
    _check(rep, len(y))
    mu = np.asarray(rep['mean'] if rep['form'] == 'gaussian' else rep['point'], dtype=float)
    with np.errstate(over='ignore'):
        ae, se = np.abs(y - mu), (y - mu)**2
    if not np.isfinite(ae).all() or not np.isfinite(se).all():
        raise ValueError('prediction errors exceed float64 range')
    if rep['form'] == 'gaussian':
        sd = np.asarray(rep['std'], dtype=float)
        crps = crps_normal_closed_form(y, mu, sd)
        with np.errstate(over='ignore', invalid='ignore'):
            nll, pit = -norm.logpdf(y, loc=mu, scale=sd), norm.cdf(y, loc=mu, scale=sd)
        if not np.isfinite(nll).all() or not np.isfinite(pit).all():
            raise ValueError('Gaussian likelihood exceeds float64 range')
    else:
        crps, nll, pit = ae.copy(), np.full_like(y, np.nan), np.full_like(y, np.nan)
    return dict(nll=nll, crps=crps, ae=ae, se=se, pit=pit, mean=mu)


def summarize(rows, y):
    y = _vector(y, 'target'); n = len(y)
    for key in ('nll', 'crps', 'ae', 'se', 'pit', 'mean'):
        if key not in rows or np.asarray(rows[key]).shape != y.shape:
            raise ValueError(f'{key} must align with target')
    for key in ('crps', 'ae', 'se', 'mean'):
        _vector(rows[key], key)
    nll, pit = np.asarray(rows['nll'], dtype=float), np.asarray(rows['pit'], dtype=float)
    density = np.isfinite(nll).all() and np.isfinite(pit).all()
    point = np.isnan(nll).all() and np.isnan(pit).all()
    if not (density or point) or (density and np.any((pit < 0) | (pit > 1))):
        raise ValueError('NLL/PIT must be finite Gaussian scores or entirely undefined point scores')
    if not n:
        return dict(n=0, mae=None, rmse=None, crps=None, nll=None, picp68=None, picp95=None)
    out = dict(n=n, mae=float(np.mean(rows['ae'])), rmse=float(np.sqrt(np.mean(rows['se']))),
               crps=float(np.mean(rows['crps'])), nll=None, picp68=None, picp95=None)
    if density:
        out.update(nll=float(nll.mean()), picp68=float(np.mean((pit >= .16) & (pit <= .84))),
                   picp95=float(np.mean((pit >= .025) & (pit <= .975))))
    return out


def threshold_probability(rep, threshold):
    if isinstance(threshold, (bool, np.bool_)) or not isinstance(threshold, numbers.Real) or not np.isfinite(threshold):
        raise ValueError('threshold must be finite')
    key = 'mean' if rep.get('form') == 'gaussian' else 'point'
    if key not in rep:
        raise ValueError('missing prediction')
    values = _vector(rep[key], key); _check(rep, len(values))
    if rep['form'] == 'gaussian':
        return norm.cdf(threshold, loc=values, scale=np.asarray(rep['std'], dtype=float))
    return (values <= threshold).astype(float)


def binary_summary(p, y_bin):
    p = _vector(p, 'probability'); labels = np.asarray(y_bin)
    if labels.shape != p.shape or labels.dtype.kind not in 'biuf' or not np.isin(labels, [0, 1]).all():
        raise ValueError('binary targets must be 0/1 and aligned with probabilities')
    if np.any((p < 0) | (p > 1)):
        raise ValueError('probabilities must lie in [0,1]')
    y = labels.astype(int)
    return dict(n=len(y), positives=int(y.sum()), brier=float(np.mean((y-p)**2)) if len(y) else None,
                auc=float(roc_auc_score(y, p)) if 0 < y.sum() < len(y) else None)


def library_versions():
    import scipy, sklearn
    return {'numpy': np.__version__, 'scipy': scipy.__version__, 'scikit-learn': sklearn.__version__,
            'crps': 'Gneiting-Raftery-2007-eq21 (closed form)'}
