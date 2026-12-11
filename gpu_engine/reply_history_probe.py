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
    logits = np.asarray(logits, np.float64)
    legal = np.asarray(legal, bool)
    classes = np.asarray(classes)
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
        return IDENTITY.copy(), {'fallback': True, 'empty': True, 'bound': False, 'attempts': []}
    start = objective(IDENTITY, x, legal, labels)[0]
    attempts = []
    for tolerance in (1e-10, 1e-12):
        result = minimize(objective, IDENTITY, args=(x, legal, labels), jac=True,
                          bounds=BOUNDS, method='L-BFGS-B',
                          options={'ftol': tolerance, 'gtol': tolerance, 'maxiter': 1000})
        end, gradient = objective(result.x, x, legal, labels)
        projected = result.x - np.clip(result.x - gradient, np.array(BOUNDS)[:, 0], np.array(BOUNDS)[:, 1])
        accepted = bool(result.success and np.isfinite(end) and end <= start + 1e-9)
        attempts.append(dict(success=bool(result.success), accepted=accepted, status=int(result.status),
                             message=str(result.message), iterations=int(result.nit),
                             objective_change=float(end - start) if np.isfinite(end) else None,
                             projected_gradient=float(np.max(np.abs(projected))) if np.isfinite(projected).all() else None))
        if accepted:
            theta = result.x
            bound = any(abs(v - lo) < 1e-5 or abs(v - hi) < 1e-5
                        for v, (lo, hi) in zip(theta, BOUNDS))
            return theta, {'fallback': False, 'empty': False, 'bound': bound, 'attempts': attempts}
    return IDENTITY.copy(), {'fallback': True, 'empty': False, 'bound': False, 'attempts': attempts}


def folds(turn, seed):
    """Balance decision counts greedily, never splitting a turn or its duplicates.

    Largest groups go first; seeded random tie-breaking makes each split stable.
    The row imbalance is at most the largest indivisible turn group.
    """
    unique, inverse, counts = np.unique(turn, return_inverse=True, return_counts=True)
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(unique))
    order = order[np.argsort(-counts[order], kind='stable')]
    assignment = np.empty(len(unique), np.int8)
    loads = [0, 0]
    for group in order:
        side = int(rng.integers(2)) if loads[0] == loads[1] else int(loads[1] < loads[0])
        assignment[group] = side
        loads[side] += int(counts[group])
    return assignment[inverse]


def crossfit_once(x, legal, labels, turn, seed):
    """Return held-out log probabilities and the exact memberships of both fits."""
    fold = folds(turn, seed)
    logp = np.empty(legal.shape, np.float64)
    records = []
    for side in (0, 1):
        train, test = np.flatnonzero(fold != side), np.flatnonzero(fold == side)
        if not len(test):
            continue
        fitted, state = fit(x[train], legal[train], labels[train])
        logp[test], _ = distribution(x[test], legal[test], fitted)
        records.append(dict(train=train, test=test, state=state))
    return logp, records


def sample_labels(probs, legal, uniforms):
    """Inverse CDF on positive legal support, including representable boundaries."""
    result = []
    for p, mask, u in zip(probs, legal, uniforms):
        support = np.flatnonzero(mask & (p > 0))
        if not len(support) or not 0 <= u < 1:
            raise ValueError('invalid sampling support or uniform')
        cdf = np.cumsum(p[support], dtype=np.float64)
        cdf /= cdf[-1]
        cdf[-1] = 1.
        result.append(support[np.searchsorted(cdf, u, side='right')])
    return np.asarray(result, np.int64)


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
        lp, records = crossfit_once(x, legal, labels, turn, seed)
        statuses.extend(record['state'] for record in records)
        cross_nll += -lp[rows, labels] / len(cross_seeds)
        cross_switch += (np.exp(lp) * (classes == 2)).sum(axis=1) / len(cross_seeds)
    null_gain = np.zeros(len(labels))
    for seed in null_seeds:
        rng = np.random.default_rng(seed)
        sample = sample_labels(base_p, legal, rng.random(len(labels)))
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
        'bound_hits': sum(s['bound'] for s in statuses),
        'attempts': sum(len(s['attempts']) for s in statuses),
        'retries': sum(max(0, len(s['attempts']) - 1) for s in statuses),
        'failed_attempts': sum(not a['accepted'] for s in statuses for a in s['attempts']),
        'optimizer_records': statuses}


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


def group_rows(replay, seat):
    keys, inverse = np.unique(np.stack([replay, seat], axis=1), axis=0, return_inverse=True)
    return [(key, np.flatnonzero(inverse == i)) for i, key in enumerate(keys)]


def candidate_classes(categories, legal, status_id, attack_ids, *, singleton_unknown=False):
    """Classify candidate features, with no chosen-label argument.

    An absent category is accepted only for a single legal move when explicitly
    requested. Its class cannot affect any probability: that row has no choice.
    """
    moves = categories.shape[1]
    unknown = legal[:, :moves] & ~np.isin(categories, [status_id, *attack_ids])
    allowed = singleton_unknown & (legal.sum(axis=1) == 1)[:, None] & (categories == 0)
    if (unknown & ~allowed).any():
        raise ValueError('unknown category on a legal candidate with a choice')
    classes = np.full(legal.shape, 2, np.int8)
    classes[:, :moves] = (categories == status_id).astype(np.int8)
    classes[~legal] = -1
    return classes, unknown


def merge_cells(cells, clusters, min_rows=200, min_clusters=20):
    """Merge sparse ordered cells downward, except the bottom edge upward.

    Call separately for rated bands so an unrated band is never absorbed.
    Descriptive, unmerged cells are the caller's responsibility.
    """
    cells = [(list(names), np.asarray(mask, bool).copy()) for names, mask in cells]
    def supported(mask):
        return mask.sum() >= min_rows and len(np.unique(np.asarray(clusters)[mask])) >= min_clusters
    while len(cells) > 1:
        small = next((i for i, (_, mask) in enumerate(cells) if not supported(mask)), None)
        if small is None:
            break
        neighbor = small - 1 if small else 1
        low, high = sorted((small, neighbor))
        cells[low] = (cells[low][0] + cells[high][0], cells[low][1] | cells[high][1])
        del cells[high]
    return [(names, mask, bool(supported(mask))) for names, mask in cells]


def file_digest(path):
    import hashlib
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def arrays_digest(arrays):
    import hashlib
    digest = hashlib.sha256()
    for key in sorted(arrays):
        value = np.ascontiguousarray(arrays[key])
        digest.update(str((key, value.dtype.str, value.shape)).encode())
        digest.update(value.tobytes())
    return digest.hexdigest()


def publish_receipt(path, files, binding, counts, expected):
    """Publish only after checks pass; never overwrite an earlier success receipt."""
    import json
    from pathlib import Path
    path = Path(path)
    if path.exists():
        raise ValueError('receipt already exists')
    if counts != expected:
        raise ValueError('cohort counts differ from registered counts')
    record = dict(schema=1, binding=binding, counts=counts,
                  files={str(Path(p).resolve()): file_digest(p) for p in files})
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(record, sort_keys=True, allow_nan=False))
    temporary.replace(path)
    return record


def verify_receipt(path, binding):
    import json
    from pathlib import Path
    record = json.loads(Path(path).read_text())
    if record.get('schema') != 1 or record.get('binding') != binding:
        raise ValueError('receipt binding mismatch')
    for path, digest in record['files'].items():
        if file_digest(path) != digest:
            raise ValueError('receipt content mismatch')
    return record
