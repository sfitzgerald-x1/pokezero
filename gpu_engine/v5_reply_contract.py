"""Strict reply dataset declarations and row semantics shared by every consumer.

A declaration covers all roles, including roles a fit must not open. Game
identity and seed-cluster identity are distinct. Declarations and expected view
bindings are selected independently of the shards being read.
"""
from __future__ import annotations

import functools
import hashlib
import json
import re
from pathlib import Path

import numpy as np

from .v5_reply_views import CENSORS, PARTIAL_CENSORS, SCHEMA as VIEW_SCHEMA

SCHEMA = 'pokezero.reply.dataset.v2'
ROLES = ('train', 'validation', 'holdout', 'retired', 'unused', 'excluded')
MAX_DOCUMENT = 32 * 1024 * 1024
MAX_INVENTORY = 256 * 1024 * 1024
MAX_GAMES = 250000
MAX_ROWS = 65536
MAX_ARRAY_BYTES = 512 * 1024 * 1024
FITTING_POPULATION = 'legal-full-or-move-partial-v2'
OBSERVATIONS = ('categorical_ids', 'numeric_features', 'token_type_ids',
                'attention_mask', 'legal_action_mask', 'switch_targets')
SCALARS = ('label', 'forced', 'locked', 'turn', 'kind', 'seat', 'decision',
           'replay', 'vintage', 'rating', 'imputation', 'censor', 'opponent_type', 'game')


class DatasetError(ValueError):
    """Malformed or inconsistent dataset, distinct from operational I/O failures."""


def entrance(fn):
    @functools.wraps(fn)
    def checked(*args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except DatasetError:
            raise
        except (ValueError, TypeError, KeyError, IndexError, AttributeError,
                OverflowError, UnicodeError, RecursionError) as error:
            raise DatasetError('invalid reply dataset: ' + fn.__name__) from error
    return checked


def require(ok, message):
    if not ok:
        raise DatasetError(message)


def digest(value):
    require(type(value) is str and re.fullmatch('[0-9a-f]{64}', value) is not None,
            'SHA256 binding required')
    return value


def integer(value, *, low=0, high=2**63-1):
    require(type(value) is int and low <= value <= high, 'bounded integer required')
    return value


def keys(obj, expected):
    require(type(obj) is dict and set(obj) == set(expected), 'exact object fields required')


def canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def sha(obj):
    return hashlib.sha256(canonical(obj)).hexdigest()


@entrance
def document(raw, *, max_string=4096, max_bytes=MAX_DOCUMENT):
    integer(max_string, low=1, high=MAX_DOCUMENT)
    integer(max_bytes, low=1, high=MAX_INVENTORY)
    require(type(raw) is bytes and len(raw) <= max_bytes, 'bounded JSON bytes required')
    def pairs(items):
        out = {}
        for key, value in items:
            require(key not in out, 'duplicate JSON key')
            out[key] = value
        return out
    obj = json.loads(raw, object_pairs_hook=pairs,
        parse_constant=lambda _: require(False, 'nonfinite JSON'))
    def walk(value, depth=0):
        require(depth <= 16, 'JSON depth limit')
        if isinstance(value, dict):
            require(all(type(k) is str and len(k) <= 256 for k in value), 'bounded JSON keys')
            for item in value.values(): walk(item, depth+1)
        elif isinstance(value, list):
            require(len(value) <= 1000000, 'JSON item limit')
            for item in value: walk(item, depth+1)
        elif isinstance(value, str):
            require(len(value) <= max_string, 'JSON string limit')
    walk(obj)
    return obj


def read_bytes(path, *, limit, expected=None):
    """Read once; return exactly the bytes hashed, not a later path snapshot."""
    import os
    import stat
    path = Path(path)
    with path.open('rb') as stream:
        before = os.fstat(stream.fileno())
        require(stat.S_ISREG(before.st_mode) and before.st_size <= limit, 'bounded regular file required')
        raw = stream.read(limit+1)
        after = os.fstat(stream.fileno())
    identity = lambda s: (s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns)
    require(identity(before) == identity(after) and len(raw) == after.st_size <= limit,
            'file changed during snapshot')
    if expected is not None:
        require(hashlib.sha256(raw).hexdigest() == digest(expected), 'snapshot digest differs')
    return raw


@entrance
def pinned_bytes(path, *, limit, expected):
    """Mandatory external selection; null never means an unpinned read."""
    return read_bytes(path, limit=limit, expected=digest(expected))


@entrance
def human_content(log):
    from .v5_reply_prefix import normalize_lines
    require(type(log) is str, 'human log text required')
    lines = normalize_lines(log.splitlines())
    return sha([s for s in lines if s.startswith('|') and not s.startswith('|request|')])


@entrance
def eligible_representation(bundle):
    """The single evidence representation every eligible frozen archive game uses.

    The archive reader also accepts full 64-hex request digests and owner actions
    without turns. The trajectory digest hashes those fields as stored, so its
    uniqueness is representation-independent ONLY because eligible games are
    required to use this one representation: 12-hex request digests on every
    opponent entry and an explicit turn on every owner action. Other
    representations may be declared only as excluded and never emit rows.
    """
    require(all(type(x.get('request_sha256')) is str and len(x['request_sha256']) == 12
                for x in bundle['opponent_moves']) and bundle['opponent_moves'],
            'eligible archive evidence must use 12-hex request digests')
    require(all(type(x.get('turn')) is int for x in bundle['own_actions']),
            'eligible archive evidence must record owner turns')
    return bundle


def trajectory(bundle):
    """The archive admission's normalized joint-action trajectory, not its wrapper.

    Unique per capture only under eligible_representation (see there)."""
    row = bundle['manifest']
    return sha([row['battle_seed'], row['fp_seed'], row['own_seat'],
        [(x['round'], x['seat'], x['choice'], x['action'], x.get('request_sha256'), x['tag'], x['reason'])
         for x in bundle['opponent_moves']],
        [(x['decision_index'], x['action'], x['turn']) for x in bundle['own_actions']]])


@entrance
def binding(value, *, expected):
    fields = ('schema', 'view', 'source_archive_sha256', 'resources', 'checkpoint_sha256',
        'category_vocabulary_sha256', 'category_vocab_size', 'label_vocabulary_sha256',
        'self_moves', 'set_posterior_law', 'law_sha256', 'law_prior_sha256', 'law_evidence', 'gender_blind',
        'bench_order', 'calculator', 'preparation', 'fitting_population', 'censors')
    keys(value, fields)
    require(value == expected, 'independently selected view binding differs')
    require(value['schema'] == VIEW_SCHEMA and value['view'] == 'b'
        and value['law_evidence'] == 'protocol-root-peer' and value['gender_blind'] is True
        and value['bench_order'] == 'reconstructed-request'
        and value['fitting_population'] == FITTING_POPULATION
        and value['censors'] == list(CENSORS), 'reply view semantics differ')
    require(type(value['self_moves']) is bool and type(value['set_posterior_law']) is int
        and value['set_posterior_law'] in (2, 3), 'explicit own-moves and posterior law required')
    from pokezero.posterior_law_flag import run_declaration
    require(value['law_sha256'] == run_declaration(value['set_posterior_law'])[1], 'posterior law declaration differs')
    integer(value['category_vocab_size'], low=1, high=2**31-1)
    for name in fields:
        if name.endswith('_sha256'): digest(value[name])
    # The compiled encoder and observation-adapter bindings are 256-bit digests too.
    resources = value['resources']
    pins = ('source_sha256', 'dex_sha256', 'encoder_binding', 'adapter_binding', 'reconstruction_sha256')
    keys(resources, pins + (('replay_environment',) if type(resources) is dict and 'replay_environment' in resources else ()))
    for name in pins: digest(resources[name])
    if 'replay_environment' in resources: replay_environment(resources['replay_environment'])
    require((value['calculator'] is None) == (value['preparation'] is None),
            'calculator and preparation declarations must agree')
    if value['calculator'] is not None:
        from pokezero import v5_calc_model as layer
        keys(value['calculator'], ('version', 'calc', 'width', 'hidden', 'slot_maps', 'map_rank', 'blocks'))
        layer.check_declaration(value['calculator'])
        integer(value['calculator']['width'], low=1, high=65536)
        declared_calc = value['calculator']['calc']
        require(type(declared_calc['rung']) is dict, 'calculator rung required')
        calculator_layout(declared_calc['rung']['M'])
        from .v5_reply_calculator import validate_target
        validate_target(value['preparation'])
        require(declared_calc['tables_sha256'] == value['preparation']['tables_sha256'],
                'calculator and preparation tables differ')
    return value


# The archive replay simulator: the bridge entry script and every local module it imports.
BRIDGE_MODULES = ('battle_bridge.mjs', 'battle_bridge_boundary_requests.mjs', 'battle_bridge_reference_rest.mjs',
                  'battle_bridge_reference_sleep.mjs', 'battle_bridge_reference_trace.mjs', 'battle_bridge_witness_port.mjs')


def replay_environment(value):
    """Bridge file digests, the compiled Showdown tree, the simulator's bound dependency set, the env's Python-side
    Gen 3 set-source files, the materialised set universe and dex digests (measured by an isolated child), and
    the node version."""
    import re
    keys(value, ('bridge', 'showdown_compiled_tree_sha256', 'showdown_compiled_files', 'dependency_set_sha256',
                 'dependency_files', 'python_set_source_sha256', 'python_set_source_files', 'set_universe_sha256',
                 'dex_sha256', 'node_version'))
    keys(value['bridge'], BRIDGE_MODULES)
    for pin in value['bridge'].values(): digest(pin)
    digest(value['showdown_compiled_tree_sha256']); integer(value['showdown_compiled_files'], low=1, high=10**6)
    digest(value['dependency_set_sha256']); integer(value['dependency_files'], low=1, high=10**6)
    digest(value['python_set_source_sha256']); integer(value['python_set_source_files'], low=1, high=10**6)
    digest(value['set_universe_sha256']); digest(value['dex_sha256'])
    require(type(value['node_version']) is str and re.fullmatch(r'v[0-9]+\.[0-9]+\.[0-9]+', value['node_version']) is not None,
            'node version required')
    return value


def seed(value):
    require(type(value) is list and len(value) == 2, 'battle and opponent seed pair required')
    return tuple(integer(x, high=2**32-1) for x in value)


NATIVE_ID = '[A-Za-z0-9][A-Za-z0-9_.:/+-]{0,255}'


def game_identity(origin, native_id):
    """Exactly the characters observed in the frozen native inventories.

    The identity is used only inside canonical JSON (declarations, cluster
    membership) and SHA-256 row identities, and as an opaque encoder battle id;
    never as a file name (bundles are keyed by ordinal).
    """
    require(origin in ('human', 'fp') and type(native_id) is str
        and re.fullmatch(NATIVE_ID, native_id) is not None,
        'canonical native game identity required')
    return origin + ':' + native_id


@entrance
def declaration(raw, *, expected_sha256, expected_binding):
    require(hashlib.sha256(raw).hexdigest() == digest(expected_sha256), 'dataset declaration digest differs')
    obj = document(raw, max_bytes=MAX_INVENTORY)
    # Calculator-on declarations exist only as feature repacks of a committed
    # calculator-off dataset; they alone carry (and must carry) the repack binding.
    calculator_on = (type(obj) is dict and type(obj.get('binding')) is dict
                     and obj['binding'].get('preparation') is not None)
    keys(obj, ('schema', 'binding', 'purpose', 'roles', 'clusters', 'games') + (('repack',) if calculator_on else ()))
    require(obj['purpose'] in ('prepared', 'diagnostic', 'authored'), 'explicit dataset purpose required')
    require(obj['schema'] == SCHEMA and obj['roles'] == list(ROLES), 'complete role namespace required')
    binding(obj['binding'], expected=expected_binding)
    require(type(obj['clusters']) is list and type(obj['games']) is list
            and 0 < len(obj['games']) <= MAX_GAMES and len(obj['clusters']) <= MAX_GAMES,
            'bounded explicit cluster and game inventories required')
    clusters, used_seeds, used_battle, used_opponent = {}, set(), set(), set()
    for cluster in obj['clusters']:
        keys(cluster, ('id', 'seeds', 'members'))
        require(type(cluster['members']) is list and cluster['members']
            and all(type(x) is str for x in cluster['members'])
            and cluster['members'] == sorted(set(cluster['members'])), 'explicit frozen cluster membership required')
        require(type(cluster['seeds']) is list and cluster['seeds'], 'nonempty seed cluster required')
        seeds = [seed(s) for s in cluster['seeds']]
        require(seeds == sorted(set(seeds)), 'canonical unique cluster seeds required')
        name = 'seed:' + sha(cluster['seeds'])
        require(cluster['id'] == name and name not in clusters
            and not (set(seeds) & used_seeds)
            and not ({s[0] for s in seeds} & used_battle)
            and not ({s[1] for s in seeds} & used_opponent), 'duplicate or inconsistent seed cluster')
        clusters[name] = set(seeds); used_seeds.update(seeds)
        used_battle.update(s[0] for s in seeds); used_opponent.update(s[1] for s in seeds)
    games, contents, group_roles, used_clusters = set(), set(), {}, set()
    human_contents, trajectories, cluster_members = set(), set(), {k: [] for k in clusters}
    for ordinal, game in enumerate(obj['games']):
        keys(game, ('ordinal', 'origin', 'native_id', 'game_id', 'source_index',
                    'source_sha256', 'canonical_sha256', 'trajectory_sha256', 'input_sha256',
                    'imputations', 'role', 'seed', 'split_group'))
        require(type(game['ordinal']) is int and game['ordinal'] == ordinal, 'stable source ordinal required')
        name = game_identity(game['origin'], game['native_id'])
        require(game['game_id'] == name and name not in games, 'duplicate or inconsistent game identity')
        content = digest(game['source_sha256']); digest(game['input_sha256'])
        if game['role'] not in ('excluded', 'retired', 'unused') or game['origin'] == 'human':
            require(content not in contents, 'duplicate source content across dataset roles')
            contents.add(content)
        # Legacy cache indices are local to their original source, not game
        # identities. Only the canonical game/content identities deduplicate.
        integer(game['source_index'])
        integer(game['imputations'], low=1, high=64)
        require(game['origin'] == 'human' or game['imputations'] == 1, 'archive has one exact reconstruction')
        role = game['role']; require(role in ROLES, 'unknown dataset role')
        group = game['split_group']
        if game['origin'] == 'human':
            normalized = digest(game['canonical_sha256'])
            require(normalized not in human_contents and game['trajectory_sha256'] is None,
                    'duplicate canonical human content across dataset roles')
            human_contents.add(normalized)
            require(game['seed'] is None and group == name, 'human split group must be its canonical replay')
        else:
            value = seed(game['seed'])
            require(group in clusters and value in clusters[group], 'seed differs from frozen cluster map')
            used_clusters.add(group); cluster_members[group].append(name)
            require(game['canonical_sha256'] is None, 'archive must use trajectory identity')
            trace = game['trajectory_sha256']
            if role not in ('excluded', 'retired', 'unused'):
                digest(trace)
                require(trace not in trajectories, 'duplicate eligible archive trajectory')
                trajectories.add(trace)
            elif trace is not None: digest(trace)
        # Explicitly excluded copies may share an eligible cluster, but can never
        # produce rows. Every consumable member of a cluster has one role.
        if role not in ('excluded', 'retired', 'unused'):
            require(group_roles.setdefault(group, role) == role, 'replay or seed cluster crosses dataset roles')
        games.add(name)
    for cluster in obj['clusters']:
        require(sorted(cluster_members[cluster['id']]) == cluster['members'], 'frozen cluster membership differs')
    require(used_clusters == set(clusters), 'unreferenced seed cluster')
    if calculator_on:
        repack_binding(obj['repack'], purpose=obj['purpose'], games=len(obj['games']))
    return obj


REPACK_SCHEMA = 'pokezero.reply.feature-repack.v1'


def repack_binding(value, *, purpose, games):
    """The calculator-off dataset and each of its committed records a repack consumed."""
    require(purpose == 'prepared', 'calculator-on rows exist only in a prepared feature repack')
    keys(value, ('schema', 'source_dataset_sha256', 'source_manifest_sha256', 'source_content_sha256'))
    require(value['schema'] == REPACK_SCHEMA, 'feature repack binding required')
    digest(value['source_dataset_sha256']); digest(value['source_manifest_sha256'])
    contents = value['source_content_sha256']
    require(type(contents) is list and len(contents) == games, 'one committed source record per declared game')
    for item in contents: digest(item)
    return value


def calculator_layout(candidates):
    """Declared complete feature axes, independent of the arrays being checked."""
    integer(candidates, low=4, high=64)
    m = candidates
    from pokezero import v5_calc
    axes = dict(mine=(6, 4, 6), theirs=(6, m, 6), pair=(6, 6),
                mon=(12,), field=(), move_desc=(12, m))
    require(set(v5_calc.GROUPS) == set(axes), 'calculator group declaration differs')
    feature = {k: axes[k] + (len(names),) for k, names in v5_calc.GROUPS.items()}
    masks = dict(cell_mine=(6, 4, 6), cell_theirs=(6, m, 6), pair_present=(6, 6),
                 mon_present=(12,))
    indices = dict(own_active=(), opp_active=(), switch_own=(5,), action_move=(4,))
    index_masks = dict(has_own_active=(), has_opp_active=(), switch_ok=(5,), action_ok=(4,))
    return {**{'v5_calc.'+k: (v, np.dtype('float32')) for k, v in feature.items()},
            **{'v5_calc.'+k: (v, np.dtype('bool')) for k, v in masks.items()},
            **{'v5_calc.index.'+k: (v, np.dtype('int32')) for k, v in indices.items()},
            **{'v5_calc.index.'+k: (v, np.dtype('bool')) for k, v in index_masks.items()}}


def row_layout(view):
    layout = dict(categorical_ids=((29, 41), 'int32'), numeric_features=((29, 132), 'float32'),
        token_type_ids=((29,), 'int32'), attention_mask=((29,), 'bool'),
        legal_action_mask=((9,), 'bool'), switch_targets=((5,), 'int32'))
    layout.update({k: ((), 'int64') for k in SCALARS})
    layout.update({k: ((), 'bool') for k in ('forced', 'locked')})
    layout['rating'] = ((), 'float32')
    layout['row_id'] = ((32,), 'uint8')
    if view['calculator'] is not None:
        layout.update(calculator_layout(view['calculator']['calc']['rung']['M']))
    return {k: (shape, np.dtype(dtype)) for k, (shape, dtype) in layout.items()}


def row_id(game, seat, decision, imputation):
    return hashlib.sha256(canonical([game, int(seat), int(decision), int(imputation)])).digest()


@entrance
def rows(arrays, *, dataset, source_ordinals, role):
    view = dataset['binding']; layout = row_layout(view)
    require(type(arrays) is dict and set(arrays) == set(layout), 'complete row column inventory required')
    require(type(source_ordinals) is list and source_ordinals == sorted(set(source_ordinals)),
            'canonical source ordinals required')
    for ordinal in source_ordinals:
        integer(ordinal, high=len(dataset['games'])-1)
        require(dataset['games'][ordinal]['role'] == role, 'source role differs from declaration')
    label = arrays['label']; require(isinstance(label, np.ndarray) and label.ndim == 1, 'label vector required')
    n = len(label); integer(n, high=MAX_ROWS)
    for name, (tail, dtype) in layout.items():
        a = arrays[name]
        require(isinstance(a, np.ndarray) and a.shape == (n,)+tail and a.dtype == dtype,
                'row-aligned shape and dtype required: ' + name)
        if dtype.kind == 'f': require(np.isfinite(a).all(), 'nonfinite input: ' + name)
    from pokezero.v5_model import TOKEN_ROLES
    require((arrays['token_type_ids'] == np.asarray(TOKEN_ROLES)).all()
        and arrays['attention_mask'][:, 23:29].all(), 'actor token roles and belief masks required')
    cats = arrays['categorical_ids']; numeric = arrays['numeric_features']
    require(((cats >= 0) & (cats < view['category_vocab_size'])).all(), 'category index outside namespace')
    require((numeric[:, :23, 34:36] == 0).all(), 'gender-blind calculator inputs required')
    for name, hi in (('seat', 1), ('kind', 1), ('vintage', 2), ('imputation', 63),
                     ('censor', len(CENSORS)-1), ('opponent_type', 5)):
        require(((arrays[name] >= 0) & (arrays[name] <= hi)).all(), 'bounded '+name+' required')
    for name in ('turn', 'decision', 'replay'):
        require((arrays[name] >= 0).all(), 'nonnegative '+name+' required')
    require(((arrays['rating'] >= 0) & (arrays['rating'] <= 10000)).all(), 'bounded rating required')
    legal = arrays['legal_action_mask']; forced = arrays['forced']
    require(legal.any(-1).all() and np.array_equal(forced, arrays['kind'] == 1), 'request kind differs')
    require(not legal[forced, :4].any(), 'forced replacement cannot have legal moves')
    require(np.array_equal(arrays['locked'], ~forced & (legal[:, :4].sum(-1) == 1)), 'move-lane lock differs')
    full = arrays['censor'] == CENSORS.index('none')
    require(((label[full] >= 0) & (label[full] < 9)).all()
        and legal[np.flatnonzero(full), label[full]].all() and (label[~full] == -1).all(),
        'legal full label or exact partial sentinel required')
    partial = np.isin(arrays['censor'], [CENSORS.index(c) for c in PARTIAL_CENSORS])
    require((~forced[partial]).all() and legal[partial, :4].any(-1).all(), 'partial target must be a move decision')
    target = arrays['switch_targets']
    require(((target >= -1) & (target < 6)).all(), 'bounded switch slots required')
    require((target[legal[:, 4:]] >= 0).all(), 'legal switch lacks its own-team slot')
    for i in range(n):
        selected = target[i, legal[i, 4:]]
        require(len(set(selected.tolist())) == len(selected), 'duplicate legal switch slot')
    for game in np.unique(arrays['game']):
        require(int(game) in source_ordinals, 'row game absent from committed source set')
        selected = arrays['game'] == game; declared = dataset['games'][int(game)]
        require((arrays['replay'][selected] == declared['source_index']).all()
            and (arrays['imputation'][selected] < declared['imputations']).all(), 'row source index or imputation differs')
        ratings = arrays['rating'][selected]
        types = np.full(len(ratings), 5) if declared['origin'] == 'fp' else np.where(
            ratings <= 0, 1, np.where(ratings < 1200, 2, np.where(ratings < 1500, 3, 4)))
        require(np.array_equal(arrays['opponent_type'][selected], types), 'opponent type differs from source')
        for i in np.flatnonzero(selected):
            expected = row_id(declared['game_id'], arrays['seat'][i], arrays['decision'][i], arrays['imputation'][i])
            require(arrays['row_id'][i].tobytes() == expected, 'stable row identity differs')
    require(len({a.tobytes() for a in arrays['row_id']}) == n, 'duplicate row identity')
    for key, value in arrays.items():
        if key.startswith('v5_calc.'):
            if value.dtype.kind == 'f':
                require(not np.signbit(value[value == 0]).any(), 'calculator zeros must be canonical')
            if key in ('v5_calc.index.own_active', 'v5_calc.index.opp_active', 'v5_calc.index.switch_own'):
                require(((value >= 0) & (value < 6)).all(), 'calculator slot out of range')
            if key == 'v5_calc.index.action_move':
                require(((value >= 0) & (value < 4)).all(), 'calculator move slot out of range')
    return full | partial, partial
