"""Decision metrics with explicit masks, reliability bins and grouped reports."""
from __future__ import annotations

import numpy as np


def probabilities(logits, legal, temperature=1.):
    logits, legal = np.asarray(logits, np.float64), np.asarray(legal, bool)
    if logits.shape != legal.shape or logits.ndim != 2 or logits.shape[1] != 9:
        raise ValueError('aligned nine-action logits and masks required')
    if not np.isfinite(logits).all() or not legal.any(-1).all() or not np.isfinite(temperature) or temperature <= 0:
        raise ValueError('finite logits, positive temperature, and at least one legal action required')
    scores = np.where(legal, logits / temperature, -np.inf)
    scores -= scores.max(-1, keepdims=True)
    weights = np.exp(scores)
    return weights / weights.sum(-1, keepdims=True)


def decision_mask(data):
    label = np.asarray(data['label'])
    legal = np.asarray(data['legal_action_mask'], bool)
    valid = (label >= 0) & (label < 9) & ~np.asarray(data['forced'], bool) & ~np.asarray(data['locked'], bool)
    valid &= np.asarray(data['censor']) == 0
    valid &= legal[np.arange(len(label)), np.clip(label, 0, 8)]
    return valid


def metrics(probs, labels):
    probs, labels = np.asarray(probs, np.float64), np.asarray(labels, np.int64)
    if not len(labels):
        return dict(n=0)
    if probs.shape != (len(labels), 9) or not np.isfinite(probs).all() or (probs < 0).any() or not np.allclose(probs.sum(-1), 1):
        raise ValueError('normalized nine-action probabilities required')
    if ((labels < 0) | (labels >= 9)).any():
        raise ValueError('legal labels required')
    predicted = probs.argmax(-1)
    confidence = probs.max(-1)
    correct = predicted == labels
    bins = np.minimum((confidence * 15).astype(int), 14)
    calibration = []
    ece = 0.
    for bucket in range(15):
        take = bins == bucket
        if take.any():
            accuracy, mean = correct[take].mean(), confidence[take].mean()
            ece += take.mean() * abs(accuracy - mean)
            calibration.append(dict(bin=bucket, n=int(take.sum()), confidence=float(mean), accuracy=float(accuracy)))
    switch = float(probs[:, 4:].sum(-1).mean())
    actual = float((labels >= 4).mean())
    return dict(n=len(labels), nll=float(-np.log(np.maximum(probs[np.arange(len(labels)), labels], 1e-300)).mean()),
                top1=float(correct.mean()), ece=float(ece), predicted_switch_share=switch,
                actual_switch_share=actual, switch_error=switch-actual, reliability=calibration)


def report(logits, data, *, temperature=1.):
    take = decision_mask(data)
    probs = probabilities(logits[take], data['legal_action_mask'][take], temperature)
    label = data['label'][take]
    rating, turn = data['rating'][take], data['turn'][take]
    bands = {'unrated': rating <= 0, 'below_1200': (rating > 0) & (rating < 1200),
             '1200_1499': (rating >= 1200) & (rating < 1500), '1500_plus': rating >= 1500}
    turns = {'1_3': turn <= 3, '4_9': (turn >= 4) & (turn <= 9),
             '10_19': (turn >= 10) & (turn <= 19), '20_plus': turn >= 20}
    full = (np.asarray(data['label']) >= 0) & (np.asarray(data['label']) < 9) & (np.asarray(data['censor']) == 0)
    full &= data['legal_action_mask'][np.arange(len(full)), np.clip(data['label'], 0, 8)]
    full_probs = probabilities(logits[full], data['legal_action_mask'][full], temperature)
    full_labels = data['label'][full]
    forced = np.asarray(data['forced'], bool)[full]
    contested = np.asarray(data['legal_action_mask'])[full].sum(-1) > 1
    return dict(all=metrics(probs, label), primary_population='ordinary full-label, nonlocked',
                all_decisions=metrics(full_probs, full_labels),
                contested_decisions=metrics(full_probs[contested], full_labels[contested]),
                forced_switch=metrics(full_probs[forced], full_labels[forced]), rating={k: metrics(probs[v], label[v]) for k, v in bands.items()},
                turn={k: metrics(probs[v], label[v]) for k, v in turns.items()},
                rating_by_turn={r: {t: metrics(probs[rv & tv], label[rv & tv]) for t, tv in turns.items()} for r, rv in bands.items()},
                temperature=temperature)


def paired_cluster_difference(left, right, labels, groups, *, replicates=2000, seed=0):
    """Decision-weighted paired NLL with whole-game/seed bootstrap resampling."""
    labels = np.asarray(labels, int)
    left, right = np.asarray(left), np.asarray(right)
    if left.shape != right.shape or left.shape != (len(labels), 9) or len(groups) != len(labels):
        raise ValueError('paired row identity and action layout required')
    delta = -np.log(np.maximum(left[np.arange(len(labels)), labels], 1e-300)) + np.log(np.maximum(right[np.arange(len(labels)), labels], 1e-300))
    unique, inverse = np.unique(groups, return_inverse=True)
    if len(unique) < 2:
        raise ValueError('at least two independent clusters required')
    totals = np.bincount(inverse, weights=delta)
    counts = np.bincount(inverse)
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(replicates):
        sample = rng.integers(len(unique), size=len(unique))
        draws.append(totals[sample].sum() / counts[sample].sum())
    draws = np.asarray(draws)
    centered = draws - delta.mean()
    # Null-centered one-sided bootstrap tail, with the finite-simulation correction.
    p = (1 + np.count_nonzero(centered <= delta.mean())) / (replicates + 1)
    return dict(mean=float(delta.mean()), ci90=list(map(float, np.quantile(draws, [.05, .95]))),
                clusters=len(unique), decisions=len(labels), p_improvement=float(p))


def holm(pvalues, *, alpha=.10):
    values = np.asarray(pvalues, float)
    if values.ndim != 1 or not np.isfinite(values).all() or ((values < 0) | (values > 1)).any():
        raise ValueError('finite p-values in [0, 1] required')
    order = np.argsort(values, kind='stable')
    adjusted = np.empty_like(values)
    adjusted[order] = np.minimum(1., np.maximum.accumulate(values[order] * np.arange(len(values), 0, -1)))
    return dict(adjusted=adjusted.tolist(), rejected=(adjusted <= alpha).tolist(), alpha=alpha)


def supported_adjacent_cells(labels, groups, order, *, minimum_rows=200, minimum_clusters=20):
    """Merge the latest/highest cells backwards; retain original support counts."""
    labels, groups = np.asarray(labels), np.asarray(groups)
    original = {key: dict(rows=int((labels == key).sum()), clusters=len(np.unique(groups[labels == key]))) for key in order}
    merged, pending = [], []
    for key in reversed(order):
        pending.insert(0, key)
        take = np.isin(labels, pending)
        if take.sum() >= minimum_rows and len(np.unique(groups[take])) >= minimum_clusters:
            merged.append(list(pending)); pending = []
    if pending:
        if merged:
            merged[-1] = pending + merged[-1]
        else:
            merged.append(pending)
    cells = []
    for keys in reversed(merged):
        take = np.isin(labels, keys)
        n, c = int(take.sum()), len(np.unique(groups[take]))
        cells.append(dict(labels=keys, rows=n, clusters=c, sufficient=n >= minimum_rows and c >= minimum_clusters))
    return dict(original=original, cells=cells)


def fit_temperature(logits, data):
    """Fixed validation-only grid; callers must never supply held-out decisions."""
    valid = decision_mask(data)
    labels = data['label'][valid]
    if not len(labels):
        raise ValueError('nonempty validation decisions required')
    grid = np.exp(np.linspace(np.log(.5), np.log(2.), 41))
    scored = [(metrics(probabilities(logits[valid], data['legal_action_mask'][valid], t), labels)['nll'], float(t)) for t in grid]
    return min(scored)[1]
