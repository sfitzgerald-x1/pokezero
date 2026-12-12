"""Decision metrics with explicit masks, registered strata and stable row pairing.

Every table keeps all-full-label and contested-only metrics side by side. Rows are
identified by the store's stable 32-byte row identities; paired comparisons refuse
duplicates, order mismatches and nonfinite inputs rather than aligning silently.
"""
from __future__ import annotations

import numpy as np

RATING_BANDS = ('unrated', 'below_1200', '1200_1499', '1500_plus')
TURN_BUCKETS = ('1_3', '4_9', '10_19', '20_plus')
FOULPLAY_TYPE = 5
MIN_ROWS = 200
MIN_CLUSTERS = 20
MAX_REPLICATES = 100000


class MetricError(ValueError):
    """Malformed or misaligned metric inputs."""


def require(ok, message):
    if not ok:
        raise MetricError(message)


def probabilities(logits, legal, temperature=1.):
    logits, legal = np.asarray(logits, np.float64), np.asarray(legal, bool)
    require(logits.shape == legal.shape and logits.ndim == 2 and logits.shape[1] == 9,
            'aligned nine-action logits and masks required')
    require(np.isfinite(logits).all() and legal.any(-1).all() and np.isfinite(temperature) and temperature > 0,
            'finite logits, positive temperature, and at least one legal action required')
    scores = np.where(legal, logits / temperature, -np.inf)
    scores -= scores.max(-1, keepdims=True)
    weights = np.exp(scores)
    return weights / weights.sum(-1, keepdims=True)


def log_probabilities(logits, legal, temperature=1.):
    """Stable masked log-softmax: exact log-probabilities over the legal mask for every finite logit
    (``-inf`` off the mask). Scoring computes NLL, temperature fits and paired differences from these."""
    logits, legal = np.asarray(logits, np.float64), np.asarray(legal, bool)
    require(logits.shape == legal.shape and logits.ndim == 2 and logits.shape[1] == 9,
            'aligned nine-action logits and masks required')
    require(np.isfinite(logits).all() and legal.any(-1).all() and np.isfinite(temperature) and temperature > 0,
            'finite logits, positive temperature, and at least one legal action required')
    # the maximum is removed from the RAW logits first and the shifted scores are kept through normalization, so
    # large finite logits (ties at 1e20 included) keep their exact log-probabilities
    scores = np.where(legal, logits, -np.inf)
    shifted = (scores - scores.max(-1, keepdims=True)) / temperature
    return shifted - np.log(np.exp(shifted).sum(-1, keepdims=True))


CLIP_FLOOR = 1e-300      # the former probability clip; kept only to count the rows it would have bound


def clip_bound_rows(log_probs, labels):
    """Rows whose exact target log-probability lies below log(1e-300) (about -690.78 nats): the rows the former
    probability clip would have changed."""
    log_probs, labels = np.asarray(log_probs, np.float64), np.asarray(labels, np.int64)
    if not len(labels):
        return 0
    return int((log_probs[np.arange(len(labels)), labels] < np.log(CLIP_FLOOR)).sum())


def decision_mask(data):
    """All valid full labels, including forced switches and locked actions."""
    label = np.asarray(data['label'])
    legal = np.asarray(data['legal_action_mask'], bool)
    valid = (label >= 0) & (label < 9) & (np.asarray(data['censor']) == 0)
    valid &= legal[np.arange(len(label)), np.clip(label, 0, 8)]
    return valid


def metrics(probs, labels, *, log_probs=None):
    """Descriptive metrics. With ``log_probs`` (the scoring path) NLL is exact from the masked log-softmax.
    Without it (the v5 trainer's validation selection, unchanged) the target probability is clipped at 1e-300."""
    probs, labels = np.asarray(probs, np.float64), np.asarray(labels, np.int64)
    if not len(labels):
        return dict(n=0)
    require(probs.shape == (len(labels), 9) and np.isfinite(probs).all() and (probs >= 0).all()
            and np.allclose(probs.sum(-1), 1), 'normalized nine-action probabilities required')
    require(((labels >= 0) & (labels < 9)).all(), 'legal labels required')
    predicted = probs.argmax(-1)
    confidence = probs.max(-1)
    correct = predicted == labels
    bins = np.minimum((confidence * 15).astype(int), 14)
    calibration, ece = [], 0.
    for bucket in range(15):
        take = bins == bucket
        if take.any():
            accuracy, mean = correct[take].mean(), confidence[take].mean()
            ece += take.mean() * abs(accuracy - mean)
            calibration.append(dict(bin=bucket, n=int(take.sum()), confidence=float(mean), accuracy=float(accuracy)))
    switch = float(probs[:, 4:].sum(-1).mean())
    actual = float((labels >= 4).mean())
    if log_probs is not None:
        log_probs = np.asarray(log_probs, np.float64)
        require(log_probs.shape == probs.shape, 'aligned log-probabilities required')
        target = log_probs[np.arange(len(labels)), labels]
        require(np.isfinite(target).all(), 'finite target log-probabilities required')
        nll, exact = float(-target.mean()), True
    else:
        nll, exact = float(-np.log(np.maximum(probs[np.arange(len(labels)), labels], CLIP_FLOOR)).mean()), False
    return dict(n=len(labels), nll=nll, nll_exact=exact,
                top1=float(correct.mean()), ece=float(ece), predicted_switch_share=switch,
                actual_switch_share=actual, switch_error_pp=100 * (switch - actual), reliability=calibration)


def rating_bands(rating):
    rating = np.asarray(rating)
    return {'unrated': rating <= 0, 'below_1200': (rating > 0) & (rating < 1200),
            '1200_1499': (rating >= 1200) & (rating < 1500), '1500_plus': rating >= 1500}


def turn_buckets(turn):
    turn = np.asarray(turn)
    return {'1_3': turn <= 3, '4_9': (turn >= 4) & (turn <= 9),
            '10_19': (turn >= 10) & (turn <= 19), '20_plus': turn >= 20}


def supported_adjacent_cells(labels, groups, order, *, minimum_rows=MIN_ROWS, minimum_clusters=MIN_CLUSTERS):
    """Merge the latest/highest cells backwards; retain original support counts."""
    labels, groups = np.asarray(labels), np.asarray(groups)
    original = {key: dict(rows=int((labels == key).sum()), clusters=len(np.unique(groups[labels == key])))
                for key in order}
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
        n, k = int(take.sum()), len(np.unique(groups[take]))
        cells.append(dict(labels=keys, rows=n, clusters=k, sufficient=n >= minimum_rows and k >= minimum_clusters))
    return dict(original=original, cells=cells)


def _columns(data, clusters):
    n = len(np.asarray(data['label']))
    for key in ('label', 'legal_action_mask', 'censor', 'forced', 'locked', 'rating', 'turn', 'opponent_type', 'row_id'):
        require(key in data and len(np.asarray(data[key])) == n, 'row-aligned column required: ' + key)
    clusters = np.asarray(clusters)
    require(clusters.shape == (n,), 'one independent cluster identity per row required')
    row_ids = np.asarray(data['row_id'])
    require(row_ids.shape == (n, 32) and row_ids.dtype == np.uint8, 'stable 32-byte row identities required')
    require(len({r.tobytes() for r in row_ids}) == n, 'duplicate row identity')
    return n, clusters


def report(logits, data, clusters, *, temperature=1.):
    """Descriptive strata for one model on caller-supplied rows.

    Not the registered comparison boundary: registered comparisons and outcome
    scoring go through ``v5_reply_scoring``, which derives rows, clusters,
    pairing, the Struggle exclusion and the supported cells itself.

    Primary: all legal full labels. Contested (more than one legal action) sits
    beside every cell. Forced, ordinary, domain, rating, turn and rating-by-turn
    strata are descriptive; support merging keeps original counts. Partial
    targets are reported separately as -log P(any legal move), by censor class.
    """
    from .v5_reply_contract import CENSORS, PARTIAL_CENSORS
    n, clusters = _columns(data, clusters)
    logits = np.asarray(logits)
    require(logits.shape == (n, 9) and np.isfinite(logits).all(), 'finite row-aligned logits required')
    legal_all = np.asarray(data['legal_action_mask'], bool)
    take = decision_mask(data)
    probs = probabilities(logits[take], legal_all[take], temperature)
    logp = log_probabilities(logits[take], legal_all[take], temperature)
    label = np.asarray(data['label'])[take]
    groups = clusters[take]
    forced = np.asarray(data['forced'], bool)[take]
    ordinary = ~forced & ~np.asarray(data['locked'], bool)[take]
    contested = legal_all[take].sum(-1) > 1
    foulplay = np.asarray(data['opponent_type'])[take] == FOULPLAY_TYPE
    bands = {k: v[take] & ~foulplay for k, v in rating_bands(data['rating']).items()}
    turns = {k: v[take] for k, v in turn_buckets(data['turn']).items()}

    def describe(mask):
        result = metrics(probs[mask], label[mask], log_probs=logp[mask])
        result['clusters'] = int(len(np.unique(groups[mask])))
        result['contested'] = metrics(probs[mask & contested], label[mask & contested], log_probs=logp[mask & contested])
        return result

    everything = np.ones(len(label), bool)
    human = ~foulplay
    band_labels = np.full(len(label), '', object); turn_labels = np.full(len(label), '', object)
    for k, v in bands.items(): band_labels[v] = k
    for k, v in turns.items(): turn_labels[v] = k
    rated = [k for k in RATING_BANDS if k != 'unrated']
    partial = {}
    full_logp = log_probabilities(logits, legal_all, temperature)
    for name in PARTIAL_CENSORS:
        rows = np.asarray(data['censor']) == CENSORS.index(name)
        any_move = np.logaddexp.reduce(full_logp[rows][:, :4], axis=-1) if rows.any() else np.zeros(0)
        require(np.isfinite(any_move).all(), 'a partial target needs a legal move')
        partial[name] = dict(n=int(rows.sum()), nll_any_legal_move=float(-any_move.mean()) if rows.any() else None)
    return dict(primary_population='all legal full-label decisions', temperature=temperature,
                rows=dict(total=n, full_label=int(take.sum()), partial=int(sum(v['n'] for v in partial.values()))),
                all=describe(everything),
                contested_only=metrics(probs[contested], label[contested], log_probs=logp[contested]),
                forced_switch=describe(forced), ordinary=describe(ordinary),
                domain=dict(human=describe(human), foulplay=describe(foulplay)),
                rating={k: describe(v) for k, v in bands.items()},
                turn={k: describe(v & human) for k, v in turns.items()},
                rating_by_turn={r: {t: describe(bands[r] & tv) for t, tv in turns.items()} for r in RATING_BANDS},
                support=dict(
                    turn=supported_adjacent_cells(turn_labels[human], groups[human], list(TURN_BUCKETS)),
                    rated=supported_adjacent_cells(band_labels[human & (band_labels != 'unrated')],
                                                   groups[human & (band_labels != 'unrated')], rated),
                    unrated=dict(rows=int(bands['unrated'].sum()),
                                 clusters=int(len(np.unique(groups[bands['unrated']]))),
                                 sufficient=bool(bands['unrated'].sum() >= MIN_ROWS
                                                 and len(np.unique(groups[bands['unrated']])) >= MIN_CLUSTERS))),
                partial_descriptive=partial)


def paired_cluster_difference(left, right, labels, *, left_rows, right_rows, clusters, replicates=2000, seed=0):
    """Decision-weighted paired NLL difference with whole-cluster bootstrap.

    ``left`` and ``right`` are LOG-probabilities (:func:`log_probabilities`), so every difference is exact.
    Both models must have scored exactly the same stable rows in the same order.
    """
    labels = np.asarray(labels)
    left, right = np.asarray(left, np.float64), np.asarray(right, np.float64)
    n = len(labels)
    require(type(replicates) is int and 1 <= replicates <= MAX_REPLICATES, 'bounded positive replicate count required')
    require(type(seed) is int and seed >= 0, 'explicit bootstrap seed required')
    require(labels.dtype.kind in 'iu' and ((labels >= 0) & (labels < 9)).all(), 'legal labels required')
    require(left.shape == right.shape == (n, 9), 'paired nine-action probabilities required')
    for logp in (left, right):
        require(not np.isnan(logp).any() and (logp <= 1e-9).all() and np.allclose(np.exp(logp).sum(-1), 1),
                'normalized log-probabilities required')
    left_rows, right_rows = np.asarray(left_rows), np.asarray(right_rows)
    require(left_rows.shape == right_rows.shape == (n, 32), 'stable row identities required for both models')
    require(np.array_equal(left_rows, right_rows), 'paired rows differ in identity or order')
    require(len({r.tobytes() for r in left_rows}) == n, 'duplicate paired row')
    clusters = np.asarray(clusters)
    require(clusters.shape == (n,), 'one cluster per paired row required')
    index = np.arange(n)
    delta = -left[index, labels] + right[index, labels]
    require(np.isfinite(delta).all(), 'finite target log-probabilities required for both models')
    unique, inverse = np.unique(clusters, return_inverse=True)
    require(len(unique) >= 2, 'at least two independent clusters required')
    totals = np.bincount(inverse, weights=delta)
    counts = np.bincount(inverse)
    rng = np.random.default_rng(seed)
    draws = np.empty(replicates)
    for i in range(replicates):
        sample = rng.integers(len(unique), size=len(unique))
        draws[i] = totals[sample].sum() / counts[sample].sum()
    centered = draws - delta.mean()
    p = (1 + np.count_nonzero(centered <= delta.mean())) / (replicates + 1)
    return dict(mean=float(delta.mean()), ci90=list(map(float, np.quantile(draws, [.05, .95]))),
                clusters=len(unique), decisions=n, p_improvement=float(p))


def holm(pvalues, *, alpha=.10):
    values = np.asarray(pvalues, float)
    require(values.ndim == 1 and np.isfinite(values).all() and ((values >= 0) & (values <= 1)).all(),
            'finite p-values in [0, 1] required')
    order = np.argsort(values, kind='stable')
    adjusted = np.empty_like(values)
    adjusted[order] = np.minimum(1., np.maximum.accumulate(values[order] * np.arange(len(values), 0, -1)))
    return dict(adjusted=adjusted.tolist(), rejected=(adjusted <= alpha).tolist(), alpha=alpha)


def _fit_temperature(logits, data):
    """Fixed grid primitive. Private: the only consumer is
    ``v5_reply_scoring.fit_validation_temperatures``, which accepts a verified
    validation roster and fits every compared model on the same rows."""
    valid = decision_mask(data)
    labels = np.asarray(data['label'])[valid]
    require(len(labels) > 0, 'nonempty validation decisions required')
    grid = np.exp(np.linspace(np.log(.5), np.log(2.), 41))
    logits, legal, index = np.asarray(logits)[valid], np.asarray(data['legal_action_mask'])[valid], np.arange(len(labels))
    scored = [(float(-log_probabilities(logits, legal, t)[index, labels].mean()), float(t)) for t in grid]
    return min(scored)[1]
