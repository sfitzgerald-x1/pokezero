"""Registered scoring entrance for reply-model comparisons.

The array helpers in ``v5_reply_metrics`` trust their caller. This module is the
boundary that does not. It:

- reads the rows, labels, roles and game declarations itself, through the
  dataset store's own loader and verifier;
- derives the independent resampling unit itself: the canonical replay for human
  rows, and the battle seed (the deal, both seats and every collector replay
  together) for Foul Play rows;
- binds each model's predictions to stable row identities in a pinned artifact,
  refusing foreign, duplicate or undeclared-missing rows;
- applies the same Struggle-state annotation to every model, reports those rows
  on their own line, and removes them from the primary population;
- freezes one supported-cell plan on the common primary rows, before any
  prediction is read, and computes every arm's metrics on those same masks;
- fits a temperature only from a verified validation roster.

It never changes a stored row, the fitting population or the trainer's objective.
"""
from __future__ import annotations

import functools
import hashlib
import io
import json

import numpy as np

from . import v5_reply_contract as c, v5_reply_metrics as m, v5_reply_struggle as s

PREDICTION_SCHEMA = 'pokezero.reply.predictions.v1'
SCORING_SCHEMA = 'pokezero.reply.scoring.v1'
PLAN_SCHEMA = 'pokezero.reply.cell-plan.v1'
SCORING_ROLES = ('validation', 'holdout')
MODES = ('unknown', 'own_type', 'foulplay')
MAX_ROWS = 4_000_000
CHUNK = 4096
DEGRADATION_NATS = .005
SWITCH_FLAG_PP = 2.
_TOKEN = object()


class ScoringError(ValueError):
    """Unverified, misaligned or unregistered scoring input."""


def require(ok, message):
    if not ok:
        raise ScoringError(message)


def entrance(fn):
    @functools.wraps(fn)
    def checked(*args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except ScoringError:
            raise
        except (c.DatasetError, s.AnnotationError, m.MetricError) as error:
            raise ScoringError(f'{fn.__name__}: {error}') from error
        except (ValueError, TypeError, KeyError, IndexError, AttributeError, OverflowError) as error:
            raise ScoringError(f'invalid scoring input: {fn.__name__}') from error
    return checked


def _digest_rows(row_id):
    return hashlib.sha256(np.ascontiguousarray(row_id, np.uint8).tobytes()).hexdigest()


# ---- verified roster -----------------------------------------------------------------------------------------------

class Roster:
    """Verified scalar view of one scoring role; construct only through :func:`open_roster`."""
    __slots__ = ('role', 'dataset_sha256', 'store_sha256', 'rows_sha256', 'columns', 'origin', 'cluster', 'game_ids',
                 '_token')

    def __len__(self):
        return len(self.columns['label'])


def _deal_keys(declared):
    """Battle seed of every archive game, verified against the frozen seed clusters.

    A declared seed cluster is accepted as the registered unit only if all of its
    seed pairs share one battle seed; the store already refuses a battle seed in
    two clusters. Anything else is refused rather than resampled differently.
    """
    battle_of_cluster = {}
    for cluster in declared['clusters']:
        battles = {int(pair[0]) for pair in cluster['seeds']}
        require(len(battles) == 1, 'declared seed cluster spans several battle seeds; registered deal unit differs')
        battle_of_cluster[cluster['id']] = battles.pop()
    keys = {}
    for game in declared['games']:
        if game['origin'] == 'fp':
            battle = battle_of_cluster.get(game['split_group'])
            require(battle is not None and int(game['seed'][0]) == battle, 'archive game seed differs from its deal')
            keys[game['ordinal']] = 'deal:%d' % battle
        else:
            require(game['split_group'] == game['game_id'], 'human pairing unit must be the canonical replay')
            keys[game['ordinal']] = 'replay:' + game['game_id']
    return keys


SCALARS = ('row_id', 'label', 'legal_action_mask', 'censor', 'forced', 'locked', 'rating', 'turn', 'opponent_type',
           'game', 'imputation', 'seat', 'decision')


@entrance
def open_roster(directory, *, store_sha256, dataset_sha256, expected_binding, role, expected_target=None,
                qualification=None):
    """Read one scoring role's rows through the store's verified loader (never caller arrays)."""
    from . import v5_reply_store as store
    require(role in SCORING_ROLES, 'scoring reads validation or hold-out rows only')
    source = store.load_store(directory, store_sha256=store_sha256, dataset_sha256=dataset_sha256,
                              expected_binding=expected_binding, purpose='inspect',
                              expected_target=expected_target, qualification=qualification)
    try:
        declared = source.dataset._declared
        n = source.count(role)
        require(0 < n <= MAX_ROWS, 'nonempty bounded scoring role required')
        parts = {k: [] for k in SCALARS}
        for lo in range(0, n, CHUNK):
            batch = source.batch(role, np.arange(lo, min(n, lo + CHUNK)))
            for k in SCALARS:
                parts[k].append(np.array(batch[k]))
        columns = {k: np.concatenate(v) for k, v in parts.items()}
    finally:
        source.close()
    keys = _deal_keys(declared)
    games = columns['game']
    for ordinal in np.unique(games):
        game = declared['games'][int(ordinal)]
        require(game['role'] == role, 'scored row from another role')
        require(game['imputations'] == 1, 'scoring requires one reconstruction per decision')
    require((columns['imputation'] == 0).all(), 'scoring requires one reconstruction per decision')
    roster = object.__new__(Roster)
    roster.role = role; roster.dataset_sha256 = dataset_sha256; roster.store_sha256 = store_sha256
    roster.columns = {k: v.copy() for k, v in columns.items()}
    for v in roster.columns.values():
        v.setflags(write=False)
    roster.origin = np.array([declared['games'][int(g)]['origin'] for g in games])
    roster.cluster = np.array([keys[int(g)] for g in games])
    roster.game_ids = {int(g): declared['games'][int(g)]['game_id'] for g in np.unique(games)}
    roster.rows_sha256 = _digest_rows(columns['row_id'])
    roster._token = _TOKEN
    require(len({r.tobytes() for r in columns['row_id']}) == n, 'duplicate roster row')
    return roster


def _check_roster(roster):
    require(isinstance(roster, Roster) and getattr(roster, '_token', None) is _TOKEN,
            'a roster opened through the verified store loader is required')


# ---- predictions bound to row identities ---------------------------------------------------------------------------

def prediction_artifact(*, model, model_sha256, mode, role, dataset_sha256, store_sha256, row_id, logits, absent=()):
    """Serialize one model's logits keyed by row identity.

    ``absent`` declares rows the model does not score, each with a cause; rows
    that are neither predicted nor declared absent are refused at binding.
    """
    require(type(model) is str and 0 < len(model) <= 128 and mode in MODES and role in SCORING_ROLES,
            'model name, served mode and scoring role required')
    for value in (model_sha256, dataset_sha256, store_sha256):
        c.digest(value)
    row_id = np.ascontiguousarray(row_id, np.uint8); logits = np.ascontiguousarray(logits, np.float32)
    require(row_id.ndim == 2 and row_id.shape[1] == 32 and logits.shape == (len(row_id), 9),
            'row-aligned nine-action logits required')
    absent = [[str(h), str(cause)] for h, cause in absent]
    header = dict(schema=PREDICTION_SCHEMA, model=model, model_sha256=model_sha256, mode=mode, role=role,
                  dataset_sha256=dataset_sha256, store_sha256=store_sha256, rows=len(row_id), absent=absent)
    buffer = io.BytesIO()
    np.savez(buffer, header=np.frombuffer(c.canonical(header), np.uint8), row_id=row_id, logits=logits)
    return buffer.getvalue()


class Bound:
    """Predictions aligned to a roster; construct only through :func:`bind`."""
    __slots__ = ('model', 'model_sha256', 'mode', 'sha256', 'logits', 'present', 'absent', 'roster_rows_sha256', '_token')


@entrance
def bind(roster, raw, *, expected_sha256):
    """Align a pinned prediction artifact to the verified roster by row identity."""
    _check_roster(roster)
    require(type(raw) is bytes and hashlib.sha256(raw).hexdigest() == c.digest(expected_sha256),
            'prediction artifact digest differs from its pin')
    with np.load(io.BytesIO(raw), allow_pickle=False) as z:
        require(set(z.files) == {'header', 'row_id', 'logits'}, 'complete prediction columns required')
        header = json.loads(z['header'].tobytes()); row_id = z['row_id']; logits = z['logits']
    require(type(header) is dict and header.get('schema') == PREDICTION_SCHEMA, 'prediction schema differs')
    require(header['role'] == roster.role, 'predictions were made for another role')
    require(header['dataset_sha256'] == roster.dataset_sha256 and header['store_sha256'] == roster.store_sha256,
            'predictions belong to another dataset or store')
    require(header['mode'] in MODES, 'served mode required')
    n = header['rows']
    require(type(n) is int and row_id.shape == (n, 32) and row_id.dtype == np.uint8 and logits.shape == (n, 9)
            and logits.dtype == np.float32 and np.isfinite(logits).all(), 'finite row-aligned predictions required')
    index = {r.tobytes(): i for i, r in enumerate(roster.columns['row_id'])}
    aligned = np.zeros((len(roster), 9), np.float64); present = np.zeros(len(roster), bool)
    for r, value in zip(row_id, logits):
        i = index.get(r.tobytes())
        require(i is not None, 'prediction for a row outside the verified roster')
        require(not present[i], 'duplicate prediction row')
        aligned[i] = value; present[i] = True
    absent = {}
    for h, cause in header['absent']:
        require(type(h) is str and len(h) == 64 and type(cause) is str and cause, 'declared absence needs row and cause')
        i = index.get(bytes.fromhex(h))
        require(i is not None, 'declared absence for a row outside the verified roster')
        require(not present[i] and i not in absent, 'row both predicted and declared absent')
        absent[i] = cause
    require(present.sum() + len(absent) == len(roster), 'roster rows neither predicted nor declared absent')
    out = object.__new__(Bound)
    out.model = header['model']; out.model_sha256 = header['model_sha256']; out.mode = header['mode']
    out.sha256 = expected_sha256; out.logits = aligned; out.present = present; out.absent = absent
    out.roster_rows_sha256 = roster.rows_sha256; out._token = _TOKEN
    for v in (out.logits, out.present):
        v.setflags(write=False)
    return out


def _check_bound(roster, bound):
    require(isinstance(bound, Bound) and getattr(bound, '_token', None) is _TOKEN
            and bound.roster_rows_sha256 == roster.rows_sha256, 'predictions bound to this roster are required')


# ---- validation-only temperature -----------------------------------------------------------------------------------

class Temperature:
    """A temperature fitted on a verified validation roster; construct only through the fit below."""
    __slots__ = ('model', 'model_sha256', 'mode', 'value', 'rows', 'dataset_sha256', 'prediction_sha256', '_token')


@entrance
def fit_validation_temperature(roster, bound, *, annotation):
    """Fixed-grid temperature from the validation role's primary population only."""
    _check_roster(roster); _check_bound(roster, bound)
    require(roster.role == 'validation', 'temperature may be fitted only on the validation role')
    take = _primary(roster, annotation, [bound], origin='human')['mask']
    data = dict(label=roster.columns['label'][take], legal_action_mask=roster.columns['legal_action_mask'][take],
                censor=roster.columns['censor'][take])
    value = m._fit_temperature(bound.logits[take], data)
    out = object.__new__(Temperature)
    out.model = bound.model; out.model_sha256 = bound.model_sha256; out.mode = bound.mode; out.value = float(value)
    out.rows = int(take.sum()); out.dataset_sha256 = roster.dataset_sha256; out.prediction_sha256 = bound.sha256
    out._token = _TOKEN
    return out


def _temperature_for(bound, temperature):
    if temperature is None:
        return 1.
    require(isinstance(temperature, Temperature) and getattr(temperature, '_token', None) is _TOKEN,
            'temperature must come from a verified validation fit')
    require(temperature.model_sha256 == bound.model_sha256 and temperature.mode == bound.mode,
            'temperature was fitted for another model or served mode')
    return temperature.value


# ---- populations and the frozen cell plan --------------------------------------------------------------------------

def _primary(roster, annotation, bounds, *, origin):
    """Full labels, common to every model, outside the Struggle-state union."""
    cols = roster.columns
    require(isinstance(annotation, s.Annotation), 'verified Struggle annotation required')
    require(annotation.header['dataset_sha256'] == roster.dataset_sha256 and roster.role in annotation.header['roles'],
            'Struggle annotation belongs to another dataset or role')
    require(origin in ('human', 'fp'), 'explicit scored origin required')
    scope = roster.origin == origin
    require(scope.any(), 'no rows of the scored origin')
    require(origin == 'human', 'no Foul Play Struggle annotation exists; archive comparisons are refused')
    games = sorted({int(g) for g in cols['game'][scope]})
    require(set(games) <= set(annotation.header['games']), 'Struggle annotation does not cover every scored game')
    union = np.zeros(len(roster), bool)
    _, kind, u = annotation.lookup(cols['row_id'][scope])     # refuses any unannotated scored row
    union[scope] = u
    full = m.decision_mask(dict(label=cols['label'], legal_action_mask=cols['legal_action_mask'], censor=cols['censor']))
    common = np.ones(len(roster), bool)
    for b in bounds:
        common &= b.present
    return dict(mask=scope & full & common & ~union, union=scope & full & common & union, scope=scope, full=full,
                common=common, games=games)


class Plan:
    """Supported comparison cells frozen on the primary rows before any prediction is read."""
    __slots__ = ('digest', 'cells', 'original', 'rows_sha256', 'models', '_token')


def _merge(labels, groups, order):
    return m.supported_adjacent_cells(labels, groups, list(order))


@entrance
def freeze_plan(roster, annotation, bounds, *, origin='human'):
    """Freeze the registered support cells on the common primary population.

    Uses only which roster rows each compared model scores (its declared
    absences), after pairing and the Struggle exclusion. No logits are read.
    """
    _check_roster(roster)
    require(type(bounds) is dict and bounds, 'named bound predictions required')
    for b in bounds.values():
        _check_bound(roster, b)
    pop = _primary(roster, annotation, list(bounds.values()), origin=origin)
    take = np.flatnonzero(pop['mask'])
    cols = roster.columns
    groups = roster.cluster[take]
    turn = {k: v[take] for k, v in m.turn_buckets(cols['turn']).items()}
    band = {k: v[take] for k, v in m.rating_bands(cols['rating']).items()}
    turn_label = np.full(len(take), '', object); band_label = np.full(len(take), '', object)
    for k, v in turn.items(): turn_label[v] = k
    for k, v in band.items(): band_label[v] = k
    rated = [k for k in m.RATING_BANDS if k != 'unrated']
    cells, original = [], {}

    def add(kind, labels, mask):
        rows = int(mask.sum()); clusters = int(len(np.unique(groups[mask])))
        cells.append(dict(kind=kind, labels=list(labels), index=take[mask], rows=rows, clusters=clusters,
                          sufficient=rows >= m.MIN_ROWS and clusters >= m.MIN_CLUSTERS))
    legal = cols['legal_action_mask'][take]
    forced = cols['forced'][take]
    add('all', ['all'], np.ones(len(take), bool))
    add('contested', ['contested'], legal.sum(-1) > 1)
    add('forced_switch', ['forced_switch'], forced)
    add('ordinary', ['ordinary'], ~forced & ~cols['locked'][take])
    merged_turn = _merge(turn_label, groups, m.TURN_BUCKETS)
    original['turn'] = merged_turn['original']
    for cell in merged_turn['cells']:
        add('turn', cell['labels'], np.isin(turn_label, cell['labels']))
    rated_mask = np.isin(band_label, rated)
    merged_band = _merge(band_label[rated_mask], groups[rated_mask], rated)
    original['rating'] = merged_band['original']
    rating_cells = [cell['labels'] for cell in merged_band['cells']] + [['unrated']]
    original['rating']['unrated'] = dict(rows=int((band_label == 'unrated').sum()),
                                         clusters=int(len(np.unique(groups[band_label == 'unrated']))))
    for labels in rating_cells:
        add('rating', labels, np.isin(band_label, labels))
    original['rating_by_turn'] = {}
    for labels in rating_cells:      # turn merging repeated inside each frozen rating cell
        inside = np.isin(band_label, labels)
        merged = _merge(turn_label[inside], groups[inside], m.TURN_BUCKETS)
        original['rating_by_turn']['+'.join(labels)] = merged['original']
        for cell in merged['cells']:
            add('rating_by_turn', ['+'.join(labels)] + ['turn:' + t for t in cell['labels']],
                inside & np.isin(turn_label, cell['labels']))
    for cell in cells:
        cell['index'].setflags(write=False)
    described = [dict({k: v for k, v in cell.items() if k != 'index'},
                      rows_sha256=_digest_rows(cols['row_id'][cell['index']])) for cell in cells]
    plan = object.__new__(Plan)
    plan.cells = tuple(cells); plan.original = original; plan.rows_sha256 = roster.rows_sha256
    plan.models = tuple(sorted(bounds))
    plan.digest = hashlib.sha256(c.canonical(dict(schema=PLAN_SCHEMA, roster=roster.rows_sha256,
                                                  annotation=annotation.sha256, cells=described))).hexdigest()
    plan._token = _TOKEN
    return plan


# ---- scoring -------------------------------------------------------------------------------------------------------

def _describe(probs, label, groups, legal, index):
    out = m.metrics(probs[index], label[index]) if len(index) else dict(n=0)
    out['clusters'] = int(len(np.unique(groups[index])))
    contested = index[legal[index].sum(-1) > 1]
    out['contested'] = m.metrics(probs[contested], label[contested]) if len(contested) else dict(n=0)
    return out


@entrance
def score(roster, annotation, plan, bounds, *, temperatures=None, contrasts=(), holm_family=None,
          include_uniform=True, replicates=2000, seed=0):
    """Every model on the same frozen cells; paired contrasts on the common primary rows.

    ``bounds`` maps a name to predictions bound to this roster. ``contrasts`` is
    a list of (candidate, reference) names; the paired value is candidate NLL
    minus reference NLL (negative favours the candidate).
    """
    _check_roster(roster)
    require(isinstance(plan, Plan) and getattr(plan, '_token', None) is _TOKEN and plan.rows_sha256 == roster.rows_sha256,
            'a frozen plan for this roster is required')
    require(type(bounds) is dict and bounds, 'named bound predictions required')
    for b in bounds.values():
        _check_bound(roster, b)
    require(tuple(sorted(bounds)) == plan.models, 'every compared model must be the set the plan was frozen for')
    temperatures = temperatures or {}
    require(set(temperatures) <= set(bounds), 'temperature for an unknown model')
    pop = _primary(roster, annotation, list(bounds.values()), origin='human')
    take = np.flatnonzero(pop['mask'])
    planned = np.sort(next(cell['index'] for cell in plan.cells if cell['kind'] == 'all'))
    require(np.array_equal(planned, take), 'common primary rows differ from the frozen plan')
    cols = roster.columns
    label = cols['label']; legal = cols['legal_action_mask']; groups = roster.cluster
    models = dict(bounds)
    probs = {}
    full_rows = np.flatnonzero(pop['full'] & pop['scope'])
    for name, b in models.items():
        p = np.full((len(roster), 9), np.nan)
        rows = full_rows[b.present[full_rows]]
        p[rows] = m.probabilities(b.logits[rows], legal[rows], _temperature_for(b, temperatures.get(name)))
        probs[name] = p
    if include_uniform:
        require('uniform_legal' not in models, 'reserved control name')
        u = np.full((len(roster), 9), np.nan)
        u[full_rows] = m.probabilities(np.zeros((len(full_rows), 9)), legal[full_rows])
        probs['uniform_legal'] = u
    per_model = {}
    for name, p in probs.items():
        per_model[name] = dict(
            temperature=_temperature_for(models[name], temperatures.get(name)) if name in models else 1.,
            prediction_sha256=models[name].sha256 if name in models else None,
            scored_rows_sha256=hashlib.sha256(np.ascontiguousarray(cols['row_id'][take]).tobytes()
                                              + np.ascontiguousarray(p[take]).tobytes()).hexdigest(),
            cells=[dict(kind=cell['kind'], labels=cell['labels'], sufficient=cell['sufficient'],
                        **_describe(p, label, groups, legal, cell['index'])) for cell in plan.cells])
        for cell in per_model[name]['cells']:
            if cell['kind'] == 'turn' and cell['sufficient']:
                cell['switch_error_flag'] = abs(cell['switch_error_pp']) > SWITCH_FLAG_PP
    # Struggle-state line: descriptive only, same rows for every model.
    union = np.flatnonzero(pop['union'])
    struggle = dict(rows=len(union), replays=int(len(np.unique(groups[union]))),
                    annotation_census=annotation.census(pop['games']),
                    models={name: dict(m.metrics(p[union], label[union]) if len(union) else dict(n=0),
                                       coverage=int(np.isfinite(p[union]).all(-1).sum()))
                            for name, p in probs.items()})
    # paired contrasts on the primary rows and on sufficient rating cells
    paired, pvalues = {}, []
    for cand, ref in contrasts:
        require(cand in probs and ref in probs and cand != ref, 'contrast names unknown')
        ids = cols['row_id'][take]
        primary = m.paired_cluster_difference(probs[cand][take], probs[ref][take], label[take], left_rows=ids,
                                              right_rows=ids, clusters=groups[take], replicates=replicates, seed=seed)
        bands = []
        for cell in plan.cells:
            if cell['kind'] == 'rating' and cell['sufficient'] and len(np.unique(groups[cell['index']])) >= 2:
                i = cell['index']; rid = cols['row_id'][i]
                d = m.paired_cluster_difference(probs[cand][i], probs[ref][i], label[i], left_rows=rid, right_rows=rid,
                                                clusters=groups[i], replicates=replicates, seed=seed)
                bands.append(dict(labels=cell['labels'], degradation_flag=d['mean'] > DEGRADATION_NATS, **d))
        paired[f'{cand} - {ref}'] = dict(primary=primary, sufficient_rating_cells=bands)
        pvalues.append(primary['p_improvement'])
    holm = None
    if holm_family is not None:
        require(holm_family == [f'{a} - {b}' for a, b in contrasts], 'Holm family must be the registered contrast list')
        holm = m.holm(pvalues) if pvalues else None
    partial = {}
    for name, b in models.items():
        part = np.flatnonzero(pop['scope'] & np.isin(cols['censor'], [c.CENSORS.index(k) for k in c.PARTIAL_CENSORS])
                              & b.present)
        pp = m.probabilities(b.logits[part], legal[part], _temperature_for(b, temperatures.get(name))) if len(part) else None
        partial[name] = dict(rows=len(part), nll_any_legal_move=(
            float(-np.log(np.maximum(pp[:, :4].sum(-1), 1e-300)).mean()) if len(part) else None))
    coverage = dict(role_rows=len(roster), scoped_rows=int(pop['scope'].sum()),
                    full_label=int((pop['full'] & pop['scope']).sum()),
                    common_full_label=int((pop['full'] & pop['scope'] & pop['common']).sum()),
                    struggle_state_excluded=len(union), primary=len(take),
                    primary_replays=int(len(np.unique(groups[take]))),
                    absent={name: dict(rows=len(b.absent), causes=dict(sorted(
                        {cause: list(b.absent.values()).count(cause) for cause in set(b.absent.values())}.items())))
                            for name, b in models.items()})
    return dict(schema=SCORING_SCHEMA, role=roster.role, dataset_sha256=roster.dataset_sha256,
                store_sha256=roster.store_sha256, roster_rows_sha256=roster.rows_sha256,
                annotation_sha256=annotation.sha256, plan_sha256=plan.digest, plan_original_counts=plan.original,
                primary_population='common full-label decisions outside the Struggle-state union',
                coverage=coverage, models=per_model, struggle_state=struggle, paired=paired, holm=holm,
                partial_descriptive=partial, bootstrap=dict(replicates=replicates, seed=seed))
