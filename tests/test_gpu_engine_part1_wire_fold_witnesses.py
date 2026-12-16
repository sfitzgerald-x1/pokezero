"""Part 1's knocked_off_item wire-fold and engine-global witnesses.

Covers the three enrolled wire-fold / engine-global sites for knocked_off_item:
1. gpu_engine/engine_device_observation.py (engine-global disposition, upstream
   gpu_engine/engine_device_public_hooks.py): December versus derived control,
   not April execution — runs the real December
   engine_device_public_hooks.install -> engine_device_trackers.readout ->
   engine_device_observation.encode path on the recorded switch-in scenario,
   with the helper deriving the single-coordinate no-strip control on Trackers.
2. gpu_engine/public_belief_features.py (wire-route pair mode, upstream
   gpu_engine/public_items.py): runs the real v4_encoder.fold_chunk ->
   v4_encoder.encode route observing public_items.knocked_item_lost_on_switch_in
   (compiled binding) and public_belief_features.project_opponent on the
   known-item column (NUMERIC_REVEALED_ITEM).
3. gpu_engine/v4_encoder.py (wire-route pair mode, upstream
   gpu_engine/public_items.py): runs the same fold -> encode route under
   set_posterior_law=3 and observes v4_encoder's law ITEM_HELD writer
   (NUMERIC_ITEM_HELD), distinct from row 2's known-item column.
"""
from __future__ import annotations

from fractions import Fraction
import json
from types import SimpleNamespace
import unittest

import numpy as np

from pokezero import replay_rules as rr
from tests import replay_rule_witness as rw

FIELD = 'knocked_off_item'
DEV_SITE = 'gpu_engine/engine_device_observation.py'
PBF_SITE = 'gpu_engine/public_belief_features.py'
V4_SITE = 'gpu_engine/v4_encoder.py'
ITEMS_UPSTREAM = 'gpu_engine/public_items.py'

SWITCH_IN_SCENARIO = 'part1_knocked_off_item_wire_fold_switch_in.json'
SWITCH_IN_SHA256 = 'fec4577f6efd2894e6354ca923502729e6501eb426797e015a45de6a6407628d'

_VOCAB_SPECIES = ('_none', 'banette', 'kecleon', 'skarmory', 'snorlax', 'gardevoir')
_VOCAB_TYPES = ('_none', 'normal', 'ghost', 'steel', 'flying', 'psychic', 'dark', 'electric', 'ground')
_VOCAB_ABILITIES = ('_none', 'insomnia', 'colorchange', 'keeneye', 'immunity', 'synchronize')
_VOCAB_ITEMS = ('_none', 'leftovers', 'choiceband', 'lumberry')
_VOCAB_MOVES = (
    '_none', 'knockoff', 'thunderwave', 'amnesia', 'agility', 'protect', 'trick', 'return', 'shadowball',
    'whirlwind', 'spikes', 'bodyslam', 'rest', 'calmmind', 'psychic', 'recover', 'struggle',
)
_SP_ID = {n: i for i, n in enumerate(_VOCAB_SPECIES)}
_TY_ID = {n: i for i, n in enumerate(_VOCAB_TYPES)}
_AB_ID = {n: i for i, n in enumerate(_VOCAB_ABILITIES)}
_IT_ID = {n: i for i, n in enumerate(_VOCAB_ITEMS)}
_MV_ID = {n: i for i, n in enumerate(_VOCAB_MOVES)}
_CHOICE_MASK = np.array([n == 'choiceband' for n in _VOCAB_ITEMS], dtype=bool)

_DEVICE_CACHE = {}


def _build_source_dex_vocab():
    from gpu_engine import public_active, public_belief
    from pokezero.category_vocab import CategoryVocabulary
    from pokezero.dex import MoveInfo, ShowdownDex, SpeciesInfo, resolve_move_effect
    from pokezero.randbat import (
        Gen3RandbatSource,
        Gen3RandbatSpeciesUniverse,
        Gen3RandbatVariant,
        RandbatSourceMetadata,
    )

    base_stats_map = {
        'banette':   {'hp': 64,  'atk': 115, 'def': 65,  'spa': 83,  'spd': 63,  'spe': 65},
        'kecleon':   {'hp': 60,  'atk': 90,  'def': 70,  'spa': 60,  'spd': 120, 'spe': 40},
        'skarmory':  {'hp': 65,  'atk': 80,  'def': 140, 'spa': 40,  'spd': 70,  'spe': 70},
        'snorlax':   {'hp': 160, 'atk': 110, 'def': 65,  'spa': 65,  'spd': 110, 'spe': 30},
        'gardevoir': {'hp': 68,  'atk': 65,  'def': 65,  'spa': 125, 'spd': 115, 'spe': 80},
    }
    types_map = {
        'banette': ('Ghost',), 'kecleon': ('Normal',), 'skarmory': ('Steel', 'Flying'),
        'snorlax': ('Normal',), 'gardevoir': ('Psychic',),
    }
    species_dex = {k: SpeciesInfo(k, k.title(), types_map[k], base_stats_map[k]) for k in base_stats_map}
    move_defs = {
        'knockoff':    ('Knock Off', 'Dark', 'Special', 'Special', 20, 100, 0, False, False, False, None, {}, 'normal', False, 32),
        'thunderwave': ('Thunder Wave', 'Electric', 'Status', 'Status', 0, 100, 0, False, False, False, 'par', {}, 'normal', False, 32),
        'amnesia':     ('Amnesia', 'Psychic', 'Status', 'Status', 0, True, 0, False, False, False, None, {'spd': 2}, 'self', False, 32),
        'agility':     ('Agility', 'Psychic', 'Status', 'Status', 0, True, 0, False, False, False, None, {'spe': 2}, 'self', False, 48),
        'protect':     ('Protect', 'Normal', 'Status', 'Status', 0, True, 3, False, False, False, None, {}, 'self', False, 16),
        'trick':       ('Trick', 'Psychic', 'Status', 'Status', 0, 100, 0, False, False, False, None, {}, 'normal', False, 16),
        'return':      ('Return', 'Normal', 'Physical', 'Physical', 102, 100, 0, False, False, False, None, {}, 'normal', False, 32),
        'shadowball':  ('Shadow Ball', 'Ghost', 'Physical', 'Physical', 80, 100, 0, False, False, False, None, {}, 'normal', False, 24),
        'whirlwind':   ('Whirlwind', 'Normal', 'Status', 'Status', 0, 100, -6, False, False, False, None, {}, 'normal', False, 32),
        'spikes':      ('Spikes', 'Ground', 'Status', 'Status', 0, True, 0, False, False, False, None, {}, 'foeSide', False, 32),
        'bodyslam':    ('Body Slam', 'Normal', 'Physical', 'Physical', 85, 100, 0, False, False, False, None, {}, 'normal', False, 24),
        'rest':        ('Rest', 'Psychic', 'Status', 'Status', 0, True, 0, False, False, True, None, {}, 'self', False, 16),
        'calmmind':    ('Calm Mind', 'Psychic', 'Status', 'Status', 0, True, 0, False, False, False, None, {'spa': 1, 'spd': 1}, 'self', False, 32),
        'psychic':     ('Psychic', 'Psychic', 'Special', 'Special', 90, 100, 0, False, False, False, None, {}, 'normal', False, 16),
        'recover':     ('Recover', 'Normal', 'Status', 'Status', 0, True, 0, False, False, True, None, {}, 'self', False, 32),
        'struggle':    ('Struggle', 'Normal', 'Physical', 'Physical', 50, True, 0, False, True, False, None, {}, 'normal', False, 1),
    }
    moves_dex = {k: MoveInfo(k, *v[:-1], pp=v[-1]) for k, v in move_defs.items()}
    dex = ShowdownDex(moves_dex, species_dex, {})

    variants = {
        'banette': Gen3RandbatSpeciesUniverse('Banette', 80, (
            Gen3RandbatVariant('banette-0', 'src', 'Banette', 'src', 80, ('knockoff', 'thunderwave', 'calmmind', 'protect'), 'Insomnia', 'Leftovers'),
        )),
        'kecleon': Gen3RandbatSpeciesUniverse('Kecleon', 80, (
            Gen3RandbatVariant('kecleon-0', 'src', 'Kecleon', 'src', 80, ('trick', 'protect', 'return', 'shadowball'), 'Color Change', 'Choice Band'),
        )),
        'skarmory': Gen3RandbatSpeciesUniverse('Skarmory', 80, (
            Gen3RandbatVariant('skarmory-0', 'src', 'Skarmory', 'src', 80, ('whirlwind', 'agility', 'spikes', 'rest'), 'Keen Eye', 'Leftovers'),
        )),
        'snorlax': Gen3RandbatSpeciesUniverse('Snorlax', 80, (
            Gen3RandbatVariant('snorlax-0', 'src', 'Snorlax', 'src', 80, ('amnesia', 'bodyslam', 'protect', 'rest'), 'Immunity', 'Leftovers'),
            Gen3RandbatVariant('snorlax-1', 'src', 'Snorlax', 'src', 80, ('amnesia', 'bodyslam', 'protect', 'rest'), 'Immunity', 'Lum Berry'),
            Gen3RandbatVariant('snorlax-2', 'src', 'Snorlax', 'src', 80, ('amnesia', 'bodyslam', 'protect', 'rest'), 'Immunity', 'Choice Band'),
        )),
        'gardevoir': Gen3RandbatSpeciesUniverse('Gardevoir', 80, (
            Gen3RandbatVariant('gardevoir-0', 'src', 'Gardevoir', 'src', 80, ('calmmind', 'psychic', 'recover', 'protect'), 'Synchronize', 'Leftovers'),
        )),
    }
    raw_source = Gen3RandbatSource(RandbatSourceMetadata('gen3randombattle', 3, None, None, None, 'knocked-wire-fold'), variants)
    source = public_belief.compile_source(raw_source)

    labels = {'field', 'stats', 'pokemon:self', 'pokemon:opponent'}
    labels |= {'request_kind:' + x for x in ('none', 'wait', 'team_preview', 'force_switch', 'move', 'unknown')}
    labels |= {'weather:' + x for x in ('raindance', 'sunnyday', 'sandstorm', 'hail')}
    labels |= {'status:' + x for x in ('none', 'slp', 'par', 'brn', 'frz', 'psn', 'tox', 'fnt')}
    labels |= {'type:' + x for x in (
        'Normal', 'Fighting', 'Flying', 'Poison', 'Ground', 'Rock', 'Bug', 'Ghost', 'Steel',
        'Fire', 'Water', 'Grass', 'Electric', 'Psychic', 'Ice', 'Dragon', 'Dark', '???',
    )}
    labels |= {'volatile:' + x for x in public_active.NAMES if x}
    for ab in ('naturalcure', 'earlybird', 'shedskin', 'trace', 'pressure', 'truant', 'levitate', 'immunity',
               'arenatrap', 'shadowtag', 'magnetpull', 'shielddust', 'insomnia', 'colorchange', 'keeneye',
               'synchronize', 'intimidate', 'clearbody', 'hypercutter', 'whitesmoke'):
        labels |= {'ability:' + ab, 'belief:possible_ability:' + ab}
    for it in ('leftovers', 'choiceband', 'lumberry'):
        labels |= {'item:' + it, 'belief:possible_item:' + it}
    for sp in species_dex:
        labels.add('species:' + sp)
    for m, info in moves_dex.items():
        labels |= {'move:' + m, 'belief:possible_move:' + m, 'move_category:' + info.gen3_category, 'move_priority:' + str(info.priority)}
        for t in ((), ('Ghost',)):
            eff, _, _ = resolve_move_effect(info, t)
            if eff:
                labels.add('move_effect:' + eff)
    vocab = CategoryVocabulary(tuple(sorted(labels)))
    return source, dex, vocab


def _uniform_prior(compiled_source):
    from pokezero.randbat import canonical_gen3_randbat_species_id
    prior = {}
    for sid, name in enumerate(compiled_source.species_names):
        if not sid:
            continue
        n = len(compiled_source.variants[sid])
        prior[canonical_gen3_randbat_species_id(name)] = tuple(Fraction(1, n) for _ in range(n))
    return prior


_V4_CATALOG_CACHE = {}


def _compile_v4_catalog(compile_inputs, compiled_binding):
    key = (compile_inputs['checkpoint_sha256'], bool(compile_inputs.get('with_law', True)), compiled_binding.revision)
    if key not in _V4_CATALOG_CACHE:
        from gpu_engine import v4_encoder
        source, dex, vocab = _build_source_dex_vocab()
        masks = dict(
            exact_state=True, feature_pack_last_move=True, investment_belief_narrowing=False,
            item_belief_narrowing=False, stats_block=True, tier2_investment=True, tier2_residuals=True,
            transition_token_budget=0,
        )
        if key[1]:
            masks['set_posterior_law'] = 3
        _V4_CATALOG_CACHE[key] = v4_encoder.compile_encoder(
            source, dex, vocab,
            checkpoint_sha256=key[0],
            feature_masks=masks,
            simulator_revision=key[2],
        )
    return _V4_CATALOG_CACHE[key]


def _device_tables_and_vocab():
    if 'tables' not in _DEVICE_CACHE:
        from gpu_engine import (
            engine_device_belief as dev_belief,
            engine_device_observation as dev_obs,
            v4_encoder,
        )
        source, dex, vocab = _build_source_dex_vocab()
        masks = dict(
            exact_state=True, feature_pack_last_move=True, investment_belief_narrowing=False,
            item_belief_narrowing=False, stats_block=True, tier2_investment=True, tier2_residuals=True,
            transition_token_budget=0,
        )
        catalog = v4_encoder.compile_encoder(
            source, dex, vocab, checkpoint_sha256='a' * 64, feature_masks=masks,
            simulator_revision=rr.ENGINE_REVISION,
        )
        metadata = {'vocabulary': {
            'species': list(_VOCAB_SPECIES), 'types': list(_VOCAB_TYPES),
            'abilities': list(_VOCAB_ABILITIES), 'items': list(_VOCAB_ITEMS),
            'moves': list(_VOCAB_MOVES),
        }}
        tables = dev_obs.compile_tables(metadata, catalog=catalog)
        prior = _uniform_prior(catalog.source)
        tables = tables._replace(belief=dev_belief.enable_law(tables.belief, 3, source_tables=catalog.source, prior=prior))
        _DEVICE_CACHE['tables'] = tables
        _DEVICE_CACHE['vocab'] = vocab
    return _DEVICE_CACHE['tables'], _DEVICE_CACHE['vocab']


def _state_from_sides(sides_dict):
    import jax.numpy as j
    from gpu_engine.state import empty_state
    from pokezero.dex import normalize_id
    s = empty_state(1)
    species = np.zeros((1, 2, 6), np.int32)
    level = np.zeros((1, 2, 6), np.int32)
    gender = np.zeros((1, 2, 6), np.int32)
    hp = np.zeros((1, 2, 6), np.int32)
    max_hp = np.ones((1, 2, 6), np.int32)
    stats = np.zeros((1, 2, 6, 6), np.int32)
    types = np.zeros((1, 2, 6, 2), np.int32)
    ability = np.zeros((1, 2, 6), np.int32)
    item = np.zeros((1, 2, 6), np.int32)
    item_knocked = np.zeros((1, 2, 6), bool)
    moves = np.zeros((1, 2, 6, 4), np.int32)
    pp = np.zeros((1, 2, 6, 4), np.int32)
    active = np.zeros((1, 2), np.int32)
    for si, sk in enumerate(('p1', 'p2')):
        for m in sides_dict[sk]:
            k = m['party_index']
            species[0, si, k] = _SP_ID[normalize_id(m['species'])]
            level[0, si, k] = m['level']
            gender[0, si, k] = {'M': 1, 'F': 2}.get(m['gender'], 0)
            hp[0, si, k] = m['hp']
            max_hp[0, si, k] = m['max_hp']
            st = m['stats']
            stats[0, si, k] = [st['hp'], st['atk'], st['def'], st['spa'], st['spd'], st['spe']]
            for ti, tn in enumerate(m['types'][:2]):
                types[0, si, k, ti] = _TY_ID[normalize_id(tn)]
            ability[0, si, k] = _AB_ID[normalize_id(m['ability'])]
            item[0, si, k] = _IT_ID[normalize_id(m['item'])] if m['item'] else 0
            item_knocked[0, si, k] = bool(m['item_knocked'])
            for mi, mv in enumerate(m['moves'][:4]):
                moves[0, si, k, mi] = _MV_ID[normalize_id(mv['id'])]
                pp[0, si, k, mi] = mv['pp']
            if m['active']:
                active[0, si] = k
    return s._replace(
        species=j.asarray(species), level=j.asarray(level), gender=j.asarray(gender),
        hp=j.asarray(hp), max_hp=j.asarray(max_hp), stats=j.asarray(stats),
        types=j.asarray(types), base_types=j.asarray(types),
        ability=j.asarray(ability), base_ability=j.asarray(ability),
        item=j.asarray(item), item_knocked=j.asarray(item_knocked),
        moves=j.asarray(moves), pp=j.asarray(pp), active=j.asarray(active),
        done=j.zeros(1, bool),
    )


# ---- Row 1: engine-global builders & view (gpu_engine/engine_device_observation.py) ------------------------------

def build_device_install_inputs(inputs):
    import jax.numpy as j
    from gpu_engine import engine_device_public_hooks as hooks
    tables, _ = _device_tables_and_vocab()
    cps = inputs['checkpoints']
    s0_sides = json.loads(json.dumps(cps[0]['sides']))
    s0_sides['p2'][0]['item'] = 'leftovers'
    s0_sides['p2'][0]['item_knocked'] = False
    s0_sides['p2'][0]['hp'] = s0_sides['p2'][0]['max_hp']
    s0 = _state_from_sides(s0_sides)
    s1, s2, s3, s4, s5 = [_state_from_sides(cp['sides']) for cp in cps]
    yes = j.ones(1, bool)
    carry = hooks.initialize(s0, tables.belief)
    carry = hooks.knock_off(carry, s0, s1, 1, yes)
    carry = hooks.install(carry, s2, 0, yes)
    carry = hooks.trick(carry, s2, s3, 0, yes, _CHOICE_MASK)
    carry = hooks.install(carry, s4, 0, yes)
    carry = hooks.install(carry, s4, 1, yes)
    return {'args': [carry, s5, 1, yes], 'kwargs': {'initial': False}}


def build_device_readout_inputs(inputs):
    import jax.numpy as j
    return {'kwargs': {'observer_sides': j.array([int(inputs['observer_side'])], j.int32)}}


def build_device_encode_inputs(inputs):
    import jax.numpy as j
    tables, _ = _device_tables_and_vocab()
    s5 = _state_from_sides(inputs['checkpoints'][-1]['sides'])
    legal = j.asarray([[True, True, True, True, True, True, False, False, False]], bool)
    return {
        'args': [s5],
        'kwargs': {
            'tables': tables,
            'observer_sides': j.array([int(inputs['observer_side'])], j.int32),
            'legal_action_mask': legal,
        },
    }


def view_device_item_held(obs):
    from gpu_engine import engine_device_observation as dev_obs
    from pokezero import showdown as ref
    col = dev_obs._index('ITEM_HELD')
    item_cat = int(np.asarray(obs.categorical_ids)[0, 7, ref.CATEGORY_BELIEF_ITEM_OFFSET])
    revealed = ''
    if item_cat > 0:
        _, vocab = _device_tables_and_vocab()
        revealed = vocab.tokens[item_cat - 1] if item_cat <= len(vocab.tokens) else ''
    return {
        # The observed scalars exactly (float32 -> float and int32 -> int are lossless): the helper's same()
        # compares numbers exactly, so 0.25 never reads as 0 and an error bitfield is never collapsed to a flag.
        'item_held': float(np.asarray(obs.numeric_features)[0, 7, col]),
        'revealed_item': revealed,
        'error': int(np.asarray(obs.error)[0]),
    }


# ---- Rows 2 & 3: wire-route pair builders & views (public_belief_features & v4_encoder) --------------------------

def _build_fold_spec(inputs, catalog):
    import jax.numpy as j
    from gpu_engine import public_inputs, public_wire, v4_encoder
    from tests import gpu_engine_shared_public_jits as shared_jits
    projs = public_wire.project_lines(public_wire.WireState(), inputs['lines_p1'], **v4_encoder.wire_kwargs(catalog))[1]
    p = projs[0]
    bindings = {n: np.asarray(getattr(p, n), np.uint32) for n in (
        'species_binding', 'ability_binding', 'move_binding', 'item_binding', 'context_binding',
        'field_binding', 'active_binding', 'damage_binding', 'type_binding', 'sleep_binding',
        'toxic_binding', 'tendency_binding',
    )}
    chunks = list(public_inputs.pack_chunks(
        np.array([1], np.int32), [[e for x in projs for e in x.events]],
        source_binding=catalog.source.device.binding, **bindings,
    ))
    state = v4_encoder.initialize(catalog, stream_ids=j.array([1], j.int32))
    if len(chunks) > 1:
        fold = shared_jits.fold(catalog)
        for prefix_chunk in chunks[:-1]:
            state, err = fold(state, prefix_chunk)
            if int(np.asarray(err)[0]) != 0:
                raise AssertionError(f'prefix fold error {int(np.asarray(err)[0])}')
    return {'initial_state': state, 'chunks': chunks[-1:]}


def _build_encode_kwargs(inputs, catalog):
    import jax.numpy as j
    from gpu_engine import set_posterior_features as spf, v4_encoder
    from pokezero import set_posterior_law as LAW
    from pokezero.randbat import canonical_gen3_randbat_species_id
    prior = _uniform_prior(catalog.source)
    species_arr = np.zeros((1, 2, 6), np.int32)
    opp_order = ('Snorlax', 'Gardevoir')
    rows = {}
    for slot, sp_name in enumerate(opp_order):
        sid = catalog.source.species_id(sp_name)
        species_arr[0, 0, slot] = sid
        key = canonical_gen3_randbat_species_id(sp_name)
        vs = catalog.source.variants[sid]
        sup = [True] * len(vs)
        w = LAW.weights(sup, [0] * len(vs), LAW.logp_row(prior[key]))
        rows[key] = dict(
            variant_ids=[v.variant_id for v in vs], support=sup, loglik=[0] * len(vs),
            conflict=False, reason=0, mode='normal', weights=list(w),
        )
    payload = dict(
        schema='pokezero.set_posterior_law.rows.v1', law=3, law_sha256='l' * 64,
        prior_sha256='p' * 64, owner='p1', game_sha256='g' * 64, rows=rows,
    )
    stub = SimpleNamespace(beliefs=SimpleNamespace(species=j.asarray(species_arr)))
    law_in = spf.compile_law_inputs(payload, catalog, stub, owner=0, law=3, prior=prior)
    own = v4_encoder.parse_own_requests(catalog, [inputs['request_p1']], owner_sides=[int(inputs['observer_side'])])
    return {'kwargs': {
        'own': own,
        'observer_sides': j.array([int(inputs['observer_side'])], j.int32),
        'set_posterior': law_in,
    }}


def build_pbf_binding(compile_inputs, compiled_binding):
    return _compile_v4_catalog(compile_inputs, compiled_binding)


def build_pbf_fold(inputs, catalog):
    return _build_fold_spec(inputs, catalog)


def build_pbf_encode(inputs, catalog):
    return _build_encode_kwargs(inputs, catalog)


def view_pbf_known_item(encoded):
    from pokezero import showdown as ref
    col = ref.v4_numeric_index(ref.NUMERIC_REVEALED_ITEM)
    obs = encoded.observation
    return {
        'known_item': float(np.asarray(obs.numeric_features)[0, 7, col]),   # exact, never rounded
        'admitted': bool(np.asarray(obs.admitted)[0]),
    }


def build_v4_binding(compile_inputs, compiled_binding):
    return _compile_v4_catalog(compile_inputs, compiled_binding)


def build_v4_fold(inputs, catalog):
    return _build_fold_spec(inputs, catalog)


def build_v4_encode(inputs, catalog):
    return _build_encode_kwargs(inputs, catalog)


def view_v4_item_held(encoded):
    from pokezero import showdown as ref
    col = ref.v4_numeric_index(ref.NUMERIC_ITEM_HELD)
    obs = encoded.observation
    return {
        'item_held': float(np.asarray(obs.numeric_features)[0, 7, col]),   # exact, never rounded
        'written': bool(np.asarray(obs.numeric_written)[0, 7, col]),
        'admitted': bool(np.asarray(obs.admitted)[0]),
    }


# ---- registration ------------------------------------------------------------------------------------------------

rw.register_builder(DEV_SITE, 'part1.knocked.device_install', build_device_install_inputs)
rw.register_builder(DEV_SITE, 'part1.knocked.device_readout', build_device_readout_inputs)
rw.register_builder(DEV_SITE, 'part1.knocked.device_encode', build_device_encode_inputs)
rw.register_view(DEV_SITE, 'part1.knocked.device_item_held', view_device_item_held)

rw.register_builder(PBF_SITE, 'part1.knocked.pbf_binding', build_pbf_binding)
rw.register_builder(PBF_SITE, 'part1.knocked.pbf_fold', build_pbf_fold)
rw.register_builder(PBF_SITE, 'part1.knocked.pbf_encode', build_pbf_encode)
rw.register_view(PBF_SITE, 'part1.knocked.pbf_known_item', view_pbf_known_item)

rw.register_builder(V4_SITE, 'part1.knocked.v4_binding', build_v4_binding)
rw.register_builder(V4_SITE, 'part1.knocked.v4_fold', build_v4_fold)
rw.register_builder(V4_SITE, 'part1.knocked.v4_encode', build_v4_encode)
rw.register_view(V4_SITE, 'part1.knocked.v4_item_held', view_v4_item_held)


class KnockedOffWireFoldWitnessTests(unittest.TestCase):
    """Data-only witnesses for the three knocked_off_item wire-fold / engine-global sites."""

    @rw.engine_global_fold_witness(
        DEV_SITE,
        field=FIELD,
        scenario=SWITCH_IN_SCENARIO,
        sha256=SWITCH_IN_SHA256,
        build_upstream='part1.knocked.device_install',
        build_readout_inputs='part1.knocked.device_readout',
        build_site_inputs='part1.knocked.device_encode',
        member_slot=(0, 1, 0),
        view='part1.knocked.device_item_held',
        december_expected={'item_held': 0, 'revealed_item': 'belief:possible_item:choiceband', 'error': 0},
        control_expected={'item_held': 1, 'revealed_item': 'belief:possible_item:choiceband', 'error': 0},
    )
    def test_device_observation_folds_knocked_item_strip(self):
        pass

    @rw.wire_fold_witness(
        PBF_SITE,
        upstream=ITEMS_UPSTREAM,
        upstream_callable='gpu_engine.public_items.knocked_item_lost_on_switch_in',
        field=FIELD,
        view='part1.knocked.pbf_known_item',
        expected={
            rr.CHAMPION_REVISION: {'known_item': 1, 'admitted': True},
            rr.SUCCESSOR_REVISION: {'known_item': 0, 'admitted': True},
        },
        rules_kwarg='rule',
        binding_kind='compiled',
        route_mode=True,
        build_binding='part1.knocked.pbf_binding',
        build_fold='part1.knocked.pbf_fold',
        build_encode='part1.knocked.pbf_encode',
        scenario=SWITCH_IN_SCENARIO,
        sha256=SWITCH_IN_SHA256,
    )
    def test_public_belief_features_folds_knocked_item_strip(self):
        pass

    @rw.wire_fold_witness(
        V4_SITE,
        upstream=ITEMS_UPSTREAM,
        upstream_callable='gpu_engine.public_items.knocked_item_lost_on_switch_in',
        field=FIELD,
        view='part1.knocked.v4_item_held',
        expected={
            rr.CHAMPION_REVISION: {'item_held': 1, 'written': True, 'admitted': True},
            rr.SUCCESSOR_REVISION: {'item_held': 0, 'written': True, 'admitted': True},
        },
        rules_kwarg='rule',
        binding_kind='compiled',
        route_mode=True,
        build_binding='part1.knocked.v4_binding',
        build_fold='part1.knocked.v4_fold',
        build_encode='part1.knocked.v4_encode',
        scenario=SWITCH_IN_SCENARIO,
        sha256=SWITCH_IN_SHA256,
    )
    def test_v4_encoder_folds_knocked_item_strip(self):
        pass


class PossessionViewsAreExactTests(unittest.TestCase):
    """The three possession views report the observed scalar exactly: a fractional output never matches the
    binary expectation it sits next to (0.25 is not 0, 0.75 is not 1), while the exact binary outputs the
    production writers emit still do. Under the earlier int(round(...)) both fractional cases read as matches."""

    def _assert_exact(self, view, make, expected0, expected1):
        self.assertTrue(rw.same(view(make(0.0)), expected0))
        self.assertTrue(rw.same(view(make(1.0)), expected1))
        self.assertFalse(rw.same(view(make(0.25)), expected0))
        self.assertFalse(rw.same(view(make(0.75)), expected1))

    def test_device_item_held_is_not_rounded(self):
        from gpu_engine import engine_device_observation as dev_obs
        from pokezero import showdown as ref
        col = dev_obs._index('ITEM_HELD')

        def make(value):
            numeric = np.zeros((1, 8, col + 1), np.float32)
            numeric[0, 7, col] = value
            return SimpleNamespace(
                numeric_features=numeric,
                categorical_ids=np.zeros((1, 8, ref.CATEGORY_BELIEF_ITEM_OFFSET + 1), np.int32),
                error=np.zeros((1,), np.int32))

        self._assert_exact(view_device_item_held, make,
                           {'item_held': 0, 'revealed_item': '', 'error': 0},
                           {'item_held': 1, 'revealed_item': '', 'error': 0})

    def test_device_error_bitfield_is_not_collapsed(self):
        from gpu_engine import engine_device_observation as dev_obs
        from pokezero import showdown as ref
        col = dev_obs._index('ITEM_HELD')
        obs = SimpleNamespace(
            numeric_features=np.zeros((1, 8, col + 1), np.float32),
            categorical_ids=np.zeros((1, 8, ref.CATEGORY_BELIEF_ITEM_OFFSET + 1), np.int32),
            error=np.full((1,), 2, np.int32))
        self.assertFalse(rw.same(view_device_item_held(obs), {'item_held': 0, 'revealed_item': '', 'error': 1}))
        self.assertTrue(rw.same(view_device_item_held(obs), {'item_held': 0, 'revealed_item': '', 'error': 2}))

    def test_public_belief_known_item_is_not_rounded(self):
        from pokezero import showdown as ref
        col = ref.v4_numeric_index(ref.NUMERIC_REVEALED_ITEM)

        def make(value):
            numeric = np.zeros((1, 8, col + 1), np.float32)
            numeric[0, 7, col] = value
            return SimpleNamespace(observation=SimpleNamespace(
                numeric_features=numeric, admitted=np.ones((1,), bool)))

        self._assert_exact(view_pbf_known_item, make,
                           {'known_item': 0, 'admitted': True}, {'known_item': 1, 'admitted': True})

    def test_v4_item_held_is_not_rounded(self):
        from pokezero import showdown as ref
        col = ref.v4_numeric_index(ref.NUMERIC_ITEM_HELD)

        def make(value):
            numeric = np.zeros((1, 8, col + 1), np.float32)
            numeric[0, 7, col] = value
            return SimpleNamespace(observation=SimpleNamespace(
                numeric_features=numeric, numeric_written=np.ones((1, 8, col + 1), bool),
                admitted=np.ones((1,), bool)))

        self._assert_exact(view_v4_item_held, make,
                           {'item_held': 0, 'written': True, 'admitted': True},
                           {'item_held': 1, 'written': True, 'admitted': True})


if __name__ == '__main__':
    unittest.main()
