"""Offline, grouped temperature/class-bias diagnostics for a reply distribution.

This module never changes a serving model. Hindsight fits are optimistic;
cross-fitting and model-sampled labels expose their finite-sample optimism.
Callers supply provenance, action classes and held-out groups explicitly.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp

IDENTITY = np.array([1.0, 0.0, 0.0])
BOUNDS = ((0.05, 20.0), (-12.0, 12.0), (-12.0, 12.0))


def validate(logits, legal, classes, labels):
    logits = np.asarray(logits, dtype=np.float64)
    legal = np.asarray(legal, dtype=bool)
    classes = np.asarray(classes, dtype=np.int64)
    labels = np.asarray(labels, dtype=np.int64)
    if logits.ndim != 2 or legal.shape != logits.shape or classes.shape != logits.shape:
        raise ValueError('action arrays must have matching matrix shapes')
    if labels.shape != (len(logits),):
        raise ValueError('one label per decision required')
    if not legal.any(axis=1).all() or not np.isfinite(logits[legal]).all():
        raise ValueError('each row needs finite legal logits')
    if ((classes[legal] < 0) | (classes[legal] > 2)).any():
        raise ValueError('legal action class must be attack=0, status=1 or switch=2')
    if ((labels < 0) | (labels >= logits.shape[1])).any():
        raise ValueError('label outside action space')
    if not legal[np.arange(len(labels)), labels].all():
        raise ValueError('illegal label')
    return logits, legal, classes, labels


def features(logits, legal, classes):
    # Centering does not change probabilities and improves numerical stability.
    centered = np.where(legal, logits, -np.inf)
    centered = np.where(legal, centered - logsumexp(centered, axis=1)[:, None], 0.)
    return np.stack((centered, classes == 1, classes == 2), axis=-1).astype(np.float64)


def distribution(x, legal, theta):
    z = np.einsum('nak,k->na', x, theta)
    z = np.where(legal, z, -np.inf)
    logp = z - logsumexp(z, axis=1)[:, None]
    return logp, np.exp(logp)


def objective(theta, x, legal, labels):
    logp, p = distribution(x, legal, theta)
    rows = np.arange(len(labels))
    value = -logp[rows, labels].sum()
    gradient = np.einsum('na,nak->k', p, x) - x[rows, labels].sum(axis=0)
    return value, gradient


def fit(x, legal, labels):
    """Convex inverse-temperature fit; return identity on a numerical failure."""
    if not len(labels):
        return IDENTITY.copy(), {'fallback': True, 'empty': True, 'bound': False}
    start = objective(IDENTITY, x, legal, labels)[0]
    result = None
    for tolerance in (1e-10, 1e-12):
        result = minimize(objective, IDENTITY, args=(x, legal, labels), jac=True,
                          bounds=BOUNDS, method='L-BFGS-B',
                          options={'ftol': tolerance, 'gtol': tolerance, 'maxiter': 1000})
        if result.success and np.isfinite(result.fun) and result.fun <= start + 1e-9:
            theta = result.x
            bound = any(abs(v - lo) < 1e-5 or abs(v - hi) < 1e-5
                        for v, (lo, hi) in zip(theta, BOUNDS))
            return theta, {'fallback': False, 'empty': False, 'bound': bound}
    return IDENTITY.copy(), {'fallback': True, 'empty': False, 'bound': False}


def folds(turn, seed):
    """Balanced two-fold assignment of distinct turns; duplicate turns stay together."""
    unique, inverse = np.unique(turn, return_inverse=True)
    order = np.random.default_rng(seed).permutation(len(unique))
    assignment = np.empty(len(unique), np.int8)
    assignment[order] = np.arange(len(unique)) % 2
    return assignment[inverse]


def probe_group(logits, legal, classes, labels, turn,
                cross_seeds=(1101, 1102, 1103, 1104, 1105),
                null_seeds=(2101, 2102, 2103)):
    logits, legal, classes, labels = validate(logits, legal, classes, labels)
    x = features(logits, legal, classes)
    rows = np.arange(len(labels))
    base_logp, base_p = distribution(x, legal, IDENTITY)
    theta, status = fit(x, legal, labels)
    raw_logp, raw_p = distribution(x, legal, theta)
    cross_nll = np.zeros(len(labels))
    cross_switch = np.zeros(len(labels))
    statuses = [status]
    for seed in cross_seeds:
        fold = folds(turn, seed)
        for side in (0, 1):
            train, test = fold != side, fold == side
            if not test.any():
                continue
            fitted, state = fit(x[train], legal[train], labels[train])
            statuses.append(state)
            lp, p = distribution(x[test], legal[test], fitted)
            cross_nll[test] += -lp[np.arange(test.sum()), labels[test]] / len(cross_seeds)
            cross_switch[test] += (p * (classes[test] == 2)).sum(axis=1) / len(cross_seeds)
    null_gain = np.zeros(len(labels))
    for seed in null_seeds:
        rng = np.random.default_rng(seed)
        sample = (rng.random(len(labels))[:, None] > np.cumsum(base_p, axis=1)).sum(axis=1)
        sample = np.minimum(sample, logits.shape[1] - 1)
        if not legal[rows, sample].all():
            raise ValueError('null sample selected an illegal action')
        fitted, state = fit(x, legal, sample)
        statuses.append(state)
        lp, _ = distribution(x, legal, fitted)
        null_gain += (lp[rows, sample] - base_logp[rows, sample]) / len(null_seeds)
    return {
        'base_nll': -base_logp[rows, labels],
        'hindsight_nll': -raw_logp[rows, labels],
        'cross_nll': cross_nll,
        'null_gain': null_gain,
        'base_switch': (base_p * (classes == 2)).sum(axis=1),
        'hindsight_switch': (raw_p * (classes == 2)).sum(axis=1),
        'cross_switch': cross_switch,
        'actual_switch': (classes[rows, labels] == 2).astype(float),
    }, {'theta': theta.tolist(), 'fits': len(statuses),
        'fallbacks': sum(s['fallback'] for s in statuses),
        'empty_fits': sum(s['empty'] for s in statuses),
        'bound_hits': sum(s['bound'] for s in statuses)}


def bootstrap_means(values, clusters, mask=None, draws=2000, seed=3101):
    """Row-weighted means with whole-cluster resampling, including both seats.

    Returning draws lets callers form paired contrasts with identical resamples.
    Empty subgroup draws are NaN rather than an invented zero.
    """
    values = np.asarray(values, np.float64)
    if values.ndim == 1:
        values = values[:, None]
    _, inverse = np.unique(clusters, return_inverse=True)
    n = int(inverse.max()) + 1
    mask = np.ones(len(values), bool) if mask is None else np.asarray(mask, bool)
    counts = np.bincount(inverse[mask], minlength=n)
    sums = np.stack([np.bincount(inverse[mask], weights=v[mask], minlength=n)
                     for v in values.T], axis=1)
    result = np.full((draws, values.shape[1]), np.nan)
    rng = np.random.default_rng(seed)
    for i in range(draws):
        chosen = rng.integers(n, size=n)
        denominator = counts[chosen].sum()
        if denominator:
            result[i] = sums[chosen].sum(axis=0) / denominator
    point = values[mask].mean(axis=0) if mask.any() else np.full(values.shape[1], np.nan)
    return point, result
