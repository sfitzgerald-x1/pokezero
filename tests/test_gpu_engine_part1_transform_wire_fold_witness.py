"""Part 1's pressure_extra_pp wire-fold witness for gpu_engine/phase_d_transform.py.

Demonstrates through @wire_fold_witness (route_mode=True, internal mode) that
gpu_engine.phase_d_transform.tracker_leaves delegates Sleep Talk's Pressure extra-PP
charge on a transformed peer's copied moves to gpu_engine.constructor_worlds.copied_charges
via catalog_simulator_revision(catalog), using real Showdown recordings of Ditto
transforming into Pressure Dusclops and calling Body Slam via Sleep Talk.
"""
from __future__ import annotations

import unittest

import numpy as np

from pokezero import replay_rules as rr
from tests import replay_rule_witness as rw

FIELD = 'pressure_extra_pp'
SITE = 'gpu_engine/phase_d_transform.py'
UPSTREAM = 'gpu_engine/constructor_worlds.py'

SCENARIO = 'part1_pressure_extra_pp_transform_wire_fold.json'
SCENARIO_SHA256 = '4f8668a9dc9da72ae9f10701e58b6c4857505eeb29059f2e8718cbee4363f115'

# Static engine vocabulary passed identically across both revisions (role='static').
_ENGINE_VOCABULARY = {
    'species': ('_none', 'dusclops', 'ditto'),
    'abilities': ('_none', 'pressure', 'limber'),
    'moves': ('_none', 'sleeptalk', 'bodyslam', 'spore', 'swordsdance', 'transform', 'struggle'),
}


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

    species_dex = {
        'dusclops': SpeciesInfo('dusclops', 'Dusclops', ('Ghost',),
                                {'hp': 40, 'atk': 70, 'def': 130, 'spa': 60, 'spd': 130, 'spe': 25}),
        'ditto': SpeciesInfo('ditto', 'Ditto', ('Normal',),
                             {'hp': 48, 'atk': 48, 'def': 48, 'spa': 48, 'spd': 48, 'spe': 48}),
    }
    move_defs = {
        'sleeptalk':   ('Sleep Talk', 'Normal', 'Status', 'Status', 0, True, 0, False, False, False, None, {}, 'self', False, 16),
        'bodyslam':    ('Body Slam', 'Normal', 'Physical', 'Physical', 85, 100, 0, False, False, False, None, {}, 'normal', False, 24),
        'spore':       ('Spore', 'Grass', 'Status', 'Status', 0, 100, 0, False, False, False, 'slp', {}, 'normal', False, 24),
        'swordsdance': ('Swords Dance', 'Normal', 'Status', 'Status', 0, True, 0, False, False, False, None, {'atk': 2}, 'self', False, 48),
        'transform':   ('Transform', 'Normal', 'Status', 'Status', 0, True, 0, False, False, False, None, {}, 'normal', False, 16),
        'struggle':    ('Struggle', 'Normal', 'Physical', 'Physical', 50, True, 0, False, True, False, None, {}, 'normal', False, 1),
    }
    moves_dex = {k: MoveInfo(k, *v[:-1], pp=v[-1]) for k, v in move_defs.items()}
    dex = ShowdownDex(moves_dex, species_dex, {})

    variants = {
        'dusclops': Gen3RandbatSpeciesUniverse('Dusclops', 100, (
            Gen3RandbatVariant('dusclops-0', 'src', 'Dusclops', 'src', 100,
                               ('sleeptalk', 'bodyslam', 'spore', 'swordsdance'), 'Pressure', 'Leftovers'),
        )),
        'ditto': Gen3RandbatSpeciesUniverse('Ditto', 100, (
            Gen3RandbatVariant('ditto-0', 'src', 'Ditto', 'src', 100,
                               ('transform',), 'Limber', 'Leftovers'),
        )),
    }
    raw_source = Gen3RandbatSource(
        RandbatSourceMetadata('gen3randombattle', 3, None, None, None, 'transform-pressure-wire-fold'),
        variants,
    )
    source = public_belief.compile_source(raw_source)

    labels = {'field', 'stats', 'pokemon:self', 'pokemon:opponent', 'item:leftovers', 'belief:possible_item:leftovers'}
    labels |= {'request_kind:' + x for x in ('none', 'wait', 'team_preview', 'force_switch', 'move', 'unknown')}
    labels |= {'weather:' + x for x in ('raindance', 'sunnyday', 'sandstorm', 'hail')}
    labels |= {'status:' + x for x in ('none', 'slp', 'par', 'brn', 'frz', 'psn', 'tox', 'fnt')}
    labels |= {'type:' + x for x in (
        'Normal', 'Fighting', 'Flying', 'Poison', 'Ground', 'Rock', 'Bug', 'Ghost', 'Steel',
        'Fire', 'Water', 'Grass', 'Electric', 'Psychic', 'Ice', 'Dragon', 'Dark', '???',
    )}
    labels |= {'volatile:' + x for x in public_active.NAMES if x}
    for ab in ('naturalcure', 'earlybird', 'shedskin', 'trace', 'pressure', 'truant', 'levitate', 'immunity',
               'arenatrap', 'shadowtag', 'magnetpull', 'shielddust', 'limber', 'intimidate',
               'clearbody', 'hypercutter', 'whitesmoke'):
        labels |= {'ability:' + ab, 'belief:possible_ability:' + ab}
    for sp in species_dex:
        labels.add('species:' + sp)
    for m, info in moves_dex.items():
        labels |= {'move:' + m, 'belief:possible_move:' + m,
                   'move_category:' + info.gen3_category, 'move_priority:' + str(info.priority)}
        for t in ((), ('Ghost',)):
            eff, _, _ = resolve_move_effect(info, t)
            if eff:
                labels.add('move_effect:' + eff)
    vocab = CategoryVocabulary(tuple(sorted(labels)))
    return source, dex, vocab


_TF_CATALOG_CACHE = {}


def build_transform_binding(compile_inputs, binding):
    revision = binding if type(binding) is str else binding.revision
    key = (compile_inputs['checkpoint_sha256'], revision)
    if key not in _TF_CATALOG_CACHE:
        from gpu_engine import v4_encoder
        source, dex, vocab = _build_source_dex_vocab()
        masks = dict(
            exact_state=True, feature_pack_last_move=True, investment_belief_narrowing=False,
            item_belief_narrowing=False, stats_block=True, tier2_investment=True, tier2_residuals=True,
            transition_token_budget=0,
        )
        _TF_CATALOG_CACHE[key] = v4_encoder.compile_encoder(
            source, dex, vocab,
            checkpoint_sha256=key[0],
            feature_masks=masks,
            simulator_revision=key[1],
        )
    return _TF_CATALOG_CACHE[key]


def build_transform_encode(inputs, catalog):
    import jax.numpy as j
    from gpu_engine import phase_d_transform, public_inputs, public_wire, v4_encoder
    from tests import gpu_engine_shared_public_jits as shared_jits

    lines = list(inputs['lines_p1'])
    projs = public_wire.project_lines(public_wire.WireState(), lines, **v4_encoder.wire_kwargs(catalog))[1]
    p = projs[0]
    bindings = {n: np.asarray(getattr(p, n), np.uint32) for n in (
        'species_binding', 'ability_binding', 'move_binding', 'item_binding', 'context_binding',
        'field_binding', 'active_binding', 'damage_binding', 'type_binding', 'sleep_binding',
        'toxic_binding', 'tendency_binding',
    )}
    state = v4_encoder.initialize(catalog, stream_ids=j.array([1], j.int32))
    fold = shared_jits.fold(catalog)
    for chunk in public_inputs.pack_chunks(
        np.array([1], np.int32), [[e for x in projs for e in x.events]],
        source_binding=catalog.source.device.binding, **bindings,
    ):
        state, err = fold(state, chunk)
        if int(np.asarray(err)[0]) != 0:
            raise AssertionError(f'B2 fold error {int(np.asarray(err)[0])} on recorded transform lines')

    facts = phase_d_transform.history(lines)
    sp_ids = np.zeros(6, np.int32)
    sp_ids[0] = _ENGINE_VOCABULARY['species'].index(inputs['donor'])
    move_ids = np.zeros((6, 4), np.int32)
    for slot, mv in enumerate(inputs['moves'][:4]):
        move_ids[0, slot] = _ENGINE_VOCABULARY['moves'].index(mv)
    own = {
        'species': sp_ids,
        'moves': move_ids,
        'active': 0,
        'transformed': False,
        'transform_moves': np.zeros(4, np.int32),
    }
    running = np.zeros((1, 2, 6), np.int32)
    pressure_id = _ENGINE_VOCABULARY['abilities'].index('pressure')
    running[0, 0, 0] = pressure_id
    running[0, 1, 0] = pressure_id
    return {
        'kwargs': {
            'state': state,
            'vocabulary': _ENGINE_VOCABULARY,
            'owner': int(inputs['owner']),
            'facts': facts,
            'own': own,
            'running': running,
        },
    }


def view_transform_copied_charges(leaves):
    used = np.asarray(leaves['copied_pp_used'])
    if not np.issubdtype(used.dtype, np.integer) or used.dtype == np.bool_:
        # int() would truncate a fractional charge into a match; the carry is an integer count, so refuse anything else.
        raise AssertionError(f'copied_pp_used must be an integer leaf, got {used.dtype}')
    peer_used = [int(x) for x in used[0, 1]]
    return {
        'copied_charges': peer_used,
        'transformed': bool(np.asarray(leaves['transformed'])[0, 1, 0]),
    }


# ---- registration ------------------------------------------------------------------------------------------------

rw.register_builder(SITE, 'part1.pressure.transform_binding', build_transform_binding)
rw.register_builder(SITE, 'part1.pressure.transform_encode', build_transform_encode)
rw.register_view(SITE, 'part1.pressure.transform_copied_charges', view_transform_copied_charges)


class TransformPressureWireFoldWitnessTests(unittest.TestCase):
    """Data-only @wire_fold_witness binding phase_d_transform.tracker_leaves to constructor_worlds.copied_charges."""

    @rw.wire_fold_witness(
        SITE,
        upstream=UPSTREAM,
        upstream_callable='gpu_engine.constructor_worlds.copied_charges',
        field=FIELD,
        view='part1.pressure.transform_copied_charges',
        expected={
            rr.CHAMPION_REVISION: {'copied_charges': [1, 0, 0, 0], 'transformed': True},
            rr.SUCCESSOR_REVISION: {'copied_charges': [2, 0, 0, 0], 'transformed': True},
        },
        rules_kwarg='simulator_revision',
        binding_kind='revision',
        route_mode=True,
        build_binding='part1.pressure.transform_binding',
        build_encode='part1.pressure.transform_encode',
        scenario=SCENARIO,
        sha256=SCENARIO_SHA256,
    )
    def test_phase_d_transform_folds_copied_charges_rule(self):
        pass


if __name__ == '__main__':
    unittest.main()
