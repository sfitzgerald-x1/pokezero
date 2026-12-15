"""Part-2 sleep_skipped_time_refund witnesses against amended foundation v12 (82b2a6ed).

Covers all four Part-2 sleep rows with zero production signature changes and zero helper loosening:
1. gpu_engine/phase_d_constructor_rules.py — @wire_fold_witness (82b2a6ed pair mode:
   fold=_sleep_origins -> encode=_restore_sleep -> consumer=sleep_support, binding_kind='revision').
2. gpu_engine/public_context.py — @wire_fold_witness (upstream public_sleep.compile_sleep,
   binding_kind='revision', live unmodified PublicSpeciesCatalog with MappingProxyType).
3. src/pokezero/showdown.py — @revision_invariant_projection_witness (parse_showdown_replay across
   departure + re-entry + post-reentry Sleep Talk, with changed-attempt control).
4. src/pokezero/mcts_eval/reference_sleep.py — @april_only_guarded_witness (PublicRootWorldFactory.__call__
   -> LocalShowdownEnv.materialize_public_world -> _require_reference_sleep_revisions, both opt-ins
   reference_rest_sleep and reference_joint_sleep on nonempty episode x all 4 revision combinations).
"""
from __future__ import annotations

import atexit
import json
import random
from types import SimpleNamespace
from typing import NamedTuple
import unittest

from _showdown_root import engine_showdown_root, showdown_root
from pokezero import replay_rules as rr
from pokezero.dex import load_showdown_dex_cached
from pokezero.env import BattleStartOverride
from pokezero.local_showdown import LocalShowdownConfig, LocalShowdownEnv
from pokezero.mcts_eval.paper_reference import Evaluation
from pokezero.mcts_eval.paper_reference_factory import PublicRootWorldFactory
from pokezero.determinization import _fixture_from_variant_payload
from pokezero.randbat import load_gen3_randbat_source_cached
from pokezero.showdown_fixture import FixturePokemon, pack_team
from tests import replay_rule_witness as witness

FIELD = 'sleep_skipped_time_refund'
APRIL = rr.CHAMPION_REVISION
DECEMBER = rr.SUCCESSOR_REVISION

SITE_PHASE_D = 'gpu_engine/phase_d_constructor_rules.py'
UP_PHASE_D = 'gpu_engine/phase_d_protocol_world.py'
SITE_CONTEXT = 'gpu_engine/public_context.py'
UP_SLEEP = 'gpu_engine/public_sleep.py'
SITE_SHOWDOWN = 'src/pokezero/showdown.py'
SITE_REF_SLEEP = 'src/pokezero/mcts_eval/reference_sleep.py'

PHASE_D_SCENARIO = 'sleep_wire_phase_d_origin.json'
PHASE_D_SHA256 = 'd4d13834f9332bafbe5729125ad0e2f7e6501d36b1844a1dd580c24bcc6f1ca6'
# The fold's sleep column for one counted sleep turn, min(1, count/5) in float32, as an exact Python float: the view
# reports the observed column unrounded, so only this exact value matches.
SLEEP_COL_ONE_TURN = 0.20000000298023224

SHOWDOWN_SCENARIO = 'sleep_projection_showdown.json'
SHOWDOWN_SHA256 = '2490b33f26494cbe09cd953943c1b7c8f4124bdbcdcc0acf86886ffd83796f5a'
SHOWDOWN_CONTROL = 'sleep_projection_showdown_control.json'
SHOWDOWN_CONTROL_SHA256 = '1d0448b1c5086df429b78b6b6e9c5876a1ff930c8bc9076a98500cfdea8f9b69'

GUARDED_SCENARIO = 'sleep_guarded_reference_sleep.json'
GUARDED_SHA256 = 'fb7808c65b62e59e1517dccadce3d21e909a9b521d0736a3f372b7c6f618c7f3'

_OPEN_ENVS: list[LocalShowdownEnv] = []
_STATIC_META: dict | None = None


def _close_open_envs() -> None:
    while _OPEN_ENVS:
        env = _OPEN_ENVS.pop()
        try:
            env.close()
        except Exception:
            pass


atexit.register(_close_open_envs)


# ---- Site 4: src/pokezero/showdown.py (@revision_invariant_projection_witness) ------------------

def build_showdown_replay_inputs(inputs: dict) -> dict:
    return {'args': (list(inputs['lines']),), 'kwargs': {}}


def view_showdown_rest_ledger(state) -> dict:
    return {
        'counts': dict(state.rest_sleep_counts),
        'skipped': dict(state.rest_sleep_skipped_turns),
        'refunded': dict(state.rest_sleep_refunded_turns),
        'pending': dict(state.rest_sleep_pending_attempt),
    }


witness.register_builder(SITE_SHOWDOWN, 'showdown_replay_lines', build_showdown_replay_inputs)
witness.register_view(SITE_SHOWDOWN, 'showdown_rest_ledger', view_showdown_rest_ledger)


# ---- Site 1: gpu_engine/phase_d_constructor_rules.py (82b2a6ed pair mode) -----------------------

def view_phase_d_origin_snorlax(origins: dict) -> dict:
    entry = origins[('p1', 'snorlax')]
    return {
        'rest': bool(entry['rest']),
        'refunded': int(entry['refunded']),
        'skipped': int(entry['skipped']),
        'pending': bool(entry['pending']),
        'attempt_refunds': list(entry['attempt_refunds']),
    }


def view_phase_d_restore_sleep(result) -> dict:
    _restored, diagnostics = result
    row = next(d for d in diagnostics if d.get('kind') == 'public-sleep-posterior')
    return {'sleep_support': tuple(int(x) for x in row['support'])}


def build_phase_d_fold_inputs(shared_inputs: dict, revision: str) -> dict:
    return {
        'chunks': [{'lines': list(shared_inputs['lines'])}],
        'kwargs': {},
    }


_SLEEP_B2_CACHE: dict[str, tuple] = {}


def _sleep_b2_context(revision: str):
    """Build (and cache per revision) a compact real v4_encoder catalog + source + metadata for from_b2."""
    if revision in _SLEEP_B2_CACHE:
        return _SLEEP_B2_CACHE[revision]
    import jax
    jax.config.update('jax_default_matmul_precision', 'highest')
    from pokezero.category_vocab import CategoryVocabulary
    from pokezero.dex import MoveInfo, ShowdownDex, SpeciesInfo
    from pokezero.live_protocol_runtime import CompiledEncoderFunctions
    from pokezero.randbat import (
        Gen3RandbatSource, Gen3RandbatSpeciesUniverse, Gen3RandbatVariant, RandbatSourceMetadata,
    )
    from pokezero.v5_contract import source_variant_census
    from gpu_engine import device_public_worlds as plans, public_belief, v4_encoder

    names = ('Snorlax', 'Gardevoir', 'Absol', 'Ditto', 'Mew', 'Articuno')
    abilities = ('thickfat', 'synchronize', 'superluck', 'limber', 'synchronize', 'pressure')
    types = (('Normal',), ('Psychic',), ('Dark',), ('Normal',), ('Psychic',), ('Ice', 'Flying'))
    moves_pp = {'rest': 16, 'sleeptalk': 16, 'tackle': 56, 'aerialace': 32, 'struggle': 1}
    universes = {}
    info = {}
    for idx, name in enumerate(names):
        nid = name.lower()
        sel = ('rest', 'sleeptalk', 'tackle') if nid == 'snorlax' else ('aerialace', 'tackle')
        variant = Gen3RandbatVariant(
            nid + '-sleep', 'authored', name, 'authored', 80, sel, abilities[idx], 'leftovers',
        )
        universes[nid] = Gen3RandbatSpeciesUniverse(name, 80, (variant,))
        info[nid] = {
            'gender': 'M' if nid in ('snorlax', 'absol') else 'F',
            'types': list(types[idx]),
            'baseStats': {k: 100 for k in ('hp', 'atk', 'def', 'spa', 'spd', 'spe')},
        }
    raw = Gen3RandbatSource(
        RandbatSourceMetadata('gen3randombattle', 3, None, None, None, 'sleep-wire-fold'),
        universes,
        move_metadata={m: {'type': 'Normal', 'category': 'Physical'} for m in moves_pp},
        species_metadata=info,
    )
    vocabulary = {
        'species': ['', *names],
        'abilities': ['', *dict.fromkeys(abilities)],
        'types': ['', 'Normal', 'Psychic', 'Dark', 'Ice', 'Flying'],
        'items': ['', 'leftovers'],
        'moves': ['', *moves_pp],
    }
    global _STATIC_META
    if _STATIC_META is None:
        _STATIC_META = {
            'vocabulary': vocabulary,
            'moves': [None, *[{'pp': pp} for pp in moves_pp.values()]],
        }
    metadata = _STATIC_META
    source = plans.compile_source(
        raw, metadata,
        expected_source_hash='sleep-wire-fold',
        expected_source_rows_sha256=source_variant_census(raw)['source_rows_sha256'],
    )
    moves_dex = {
        n: MoveInfo(n, n, 'Normal', 'Physical', 'Physical', 40, 100, 0, False, False, False, None, {}, 'normal', False, pp=pp)
        for n, pp in moves_pp.items()
    }
    dex = ShowdownDex(
        moves_dex,
        {nid: SpeciesInfo(nid, raw.universes[nid].species, tuple(v['types']), v['baseStats']) for nid, v in raw.species_metadata.items()},
        {},
    )
    labels = {'field', 'stats', 'pokemon:self', 'pokemon:opponent', 'status:none', 'status:slp', 'status:fnt'}
    labels |= {'belief:possible_ability:' + n for n in vocabulary['abilities'][1:]}
    labels |= {'belief:possible_item:leftovers'}
    labels |= {'belief:possible_move:' + n for n in vocabulary['moves'][1:]}
    for kind in ('species', 'abilities', 'items', 'moves', 'types'):
        tok = {'abilities': 'ability', 'items': 'item', 'moves': 'move', 'types': 'type'}.get(kind, kind)
        labels |= {tok + ':' + n for n in vocabulary[kind][1:]}
    masks = dict(
        exact_state=True, feature_pack_last_move=True, investment_belief_narrowing=False,
        item_belief_narrowing=False, stats_block=True, tier2_investment=True,
        tier2_residuals=True, transition_token_budget=0,
    )
    catalog = v4_encoder.compile_encoder(
        public_belief.compile_source(raw), dex, CategoryVocabulary(tuple(sorted(labels))),
        checkpoint_sha256='a' * 64, feature_masks=masks, simulator_revision=revision,
    )
    functions = CompiledEncoderFunctions(catalog)
    _SLEEP_B2_CACHE[revision] = (source, metadata, catalog, functions)
    return _SLEEP_B2_CACHE[revision]


def _make_benched_snorlax_request(source) -> dict:
    from pokezero.determinization import _fixture_from_variant_payload
    from pokezero.gen3_damage import gen3_hp_stat, gen3_stat

    order = ('gardevoir', 'snorlax', 'absol', 'ditto', 'mew', 'articuno')
    party = []
    for slot, species in enumerate(order):
        variant = source.original.universe_for(species).variants[0]
        title = source.original.universe_for(species).species
        fixture = _fixture_from_variant_payload(
            variant.to_summary(), fallback_species=title, set_source=source.original, gender='M',
        )
        base = source.original.species_metadata[species]['baseStats']
        level = variant.level
        maximum = gen3_hp_stat(base['hp'], fixture.ivs['hp'], fixture.evs['hp'], level)
        stats = {k: gen3_stat(base[k], fixture.ivs[k], fixture.evs[k], level) for k in ('atk', 'def', 'spa', 'spd', 'spe')}
        cond = f'{maximum}/{maximum} slp' if species == 'snorlax' else f'{maximum}/{maximum}'
        party.append({
            'ident': f'p1: {title}',
            'details': f'{title}, L80',
            'condition': cond,
            'stats': stats,
            'moves': list(variant.moves),
            'baseAbility': variant.ability,
            'item': variant.item,
            'active': slot == 0,
        })
    return {
        'rqid': 1,
        'side': {'id': 'p1', 'pokemon': party},
        'active': [{'moves': [
            {'id': m, 'move': m, 'pp': 16, 'maxpp': 16, 'disabled': False}
            for m in party[0]['moves']
        ]}],
    }


def _p1_public_opponent_percent(lines: tuple[str, ...]) -> tuple[str, ...]:
    """Match production's p1 channel fold (src/pokezero/mcts_eval/search_over_raw_protocol_channels.py:48-51
    and src/pokezero/phase_d_owning_capture.py:153): opponent p2a HP is carried in literal public percent
    (100/100 when undamaged) as required by gpu_engine/phase_d_live_worlds.py:443-444."""
    out = []
    for line in lines:
        parts = line.split('|')
        if len(parts) >= 5 and parts[1] in ('switch', 'drag') and parts[2].startswith('p2a:'):
            hp = parts[4].split()
            if hp and '/' in hp[0]:
                num, den = map(int, hp[0].split('/'))
                pct = 0 if num == 0 else (100 if num == den else max(1, min(99, (100 * num + den - 1) // den)))
                parts[4] = ' '.join([f'{pct}/100', *hp[1:]])
                line = '|'.join(parts)
        elif len(parts) >= 4 and parts[1] in ('-damage', '-heal') and parts[2].startswith('p2a:'):
            hp = parts[3].split()
            if hp and '/' in hp[0]:
                num, den = map(int, hp[0].split('/'))
                pct = 0 if num == 0 else (100 if num == den else max(1, min(99, (100 * num + den - 1) // den)))
                parts[3] = ' '.join([f'{pct}/100', *hp[1:]])
                line = '|'.join(parts)
        out.append(line)
    return tuple(out)


def build_phase_d_encode_inputs(shared_inputs: dict, revision: str) -> dict:
    """Build real inputs for phase_d_protocol_world._restore_sleep through real phase_d_live_worlds.from_b2."""
    import numpy as np
    from gpu_engine import phase_d_live_worlds as live
    from gpu_engine.state import empty_state
    from pokezero.recorded_encoder_runner import JaxRecordedAdapter
    from pokezero.v5_contract import DecisionAddress

    source, metadata, catalog, functions = _sleep_b2_context(revision)
    lines = _p1_public_opponent_percent(tuple(x for x in shared_inputs['lines'] if not x.startswith('|request|')))
    adapter = JaxRecordedAdapter(catalog, owner_side=0, compiled_functions=functions)
    adapter.reset(stream_id=1, battle_id='sleep-wire-fold')
    adapter.feed(lines)
    req = _make_benched_snorlax_request(source)
    produced = live.from_b2(
        adapter, req, source, metadata, address=DecisionAddress(1, 1, 0), lines=lines, defer_sleep=True,
    )
    physical = empty_state(1)
    physical = physical._replace(
        species=physical.species.at[0].set(np.array([[1, 2, 3, 4, 5, 6], [3, 1, 2, 4, 5, 6]], dtype=np.int32)),
        active=physical.active.at[0, 0].set(1),
    )
    return {
        'kwargs': {
            'physical': physical,
            'detached': produced,
            'metadata': metadata,
            'sleepers': ((0, 'snorlax'),),
            'rng': random.Random(1),
            'base_abilities': {(0, 'snorlax'): 'thickfat'},
            'diagnostics': [],
        }
    }


witness.register_view(UP_PHASE_D, 'sleep_origin_snorlax', view_phase_d_origin_snorlax)
witness.register_view(SITE_PHASE_D, 'restore_sleep_support', view_phase_d_restore_sleep)
witness.register_builder(SITE_PHASE_D, 'phase_d_fold_origins', build_phase_d_fold_inputs)
witness.register_builder(SITE_PHASE_D, 'phase_d_encode_restore', build_phase_d_encode_inputs)


# ---- Site 2: gpu_engine/public_context.py (@wire_fold_witness, binding_kind='revision') ---------

def _build_public_context_sleep_fixture() -> dict:
    from gpu_engine import public_abilities, public_belief, public_field, public_items, public_moves, public_team
    from pokezero.dex import MoveInfo, ShowdownDex, SpeciesInfo, normalize_id
    from pokezero.randbat import (
        Gen3RandbatSource, Gen3RandbatSpeciesUniverse, Gen3RandbatVariant, RandbatSourceMetadata,
    )
    from pokezero.category_vocab import CategoryVocabulary

    snorlax_variants = (
        Gen3RandbatVariant('snorlax-0', 'authored', 'Snorlax', 'authored', 80,
                           ('rest', 'sleeptalk', 'tackle'), 'Thick Fat', 'Leftovers'),
    )
    gardevoir_variants = (
        Gen3RandbatVariant('gardevoir-0', 'authored', 'Gardevoir', 'authored', 80,
                           ('tackle',), 'Synchronize', 'Leftovers'),
    )
    absol_variants = (
        Gen3RandbatVariant('absol-0', 'authored', 'Absol', 'authored', 80,
                           ('aerialace', 'tackle'), 'Super Luck', 'Leftovers'),
    )
    raw = Gen3RandbatSource(
        RandbatSourceMetadata('gen3randombattle', 3, None, None, None, 'sleep-wire-fold'),
        {
            'snorlax': Gen3RandbatSpeciesUniverse('Snorlax', 80, snorlax_variants),
            'gardevoir': Gen3RandbatSpeciesUniverse('Gardevoir', 80, gardevoir_variants),
            'absol': Gen3RandbatSpeciesUniverse('Absol', 80, absol_variants),
        },
    )
    compiled_src = public_belief.compile_source(raw)
    moves_pp = {'rest': 16, 'sleeptalk': 16, 'tackle': 56, 'aerialace': 32}
    moves_dex = {
        m: MoveInfo(m, m.title(), 'Normal', 'Physical', 'Physical', 40, 100, 0,
                    False, False, False, None, {}, 'normal', False, pp=pp)
        for m, pp in moves_pp.items()
    }
    base_stats = {'hp': 100, 'atk': 100, 'def': 100, 'spa': 100, 'spd': 100, 'spe': 100}
    dex = ShowdownDex(moves_dex, {
        'snorlax': SpeciesInfo('snorlax', 'Snorlax', ('Normal',), base_stats),
        'gardevoir': SpeciesInfo('gardevoir', 'Gardevoir', ('Psychic',), base_stats),
        'absol': SpeciesInfo('absol', 'Absol', ('Dark',), base_stats),
    }, {})
    ability_names = ('Thick Fat', 'Synchronize', 'Super Luck', 'Pressure', 'Early Bird')
    from gpu_engine.private_requests import _KINDS as _REQUEST_KINDS
    labels = {'field', 'stats', 'pokemon:self', 'pokemon:opponent', 'item:leftovers', 'belief:possible_item:leftovers'}
    labels |= {'status:' + s for s in ('none', 'slp', 'par', 'brn', 'frz', 'psn', 'tox', 'fnt')}
    labels |= {'type:' + t for t in ('Normal', 'Psychic', 'Dark', '???')}
    labels |= {'weather:' + w for w in ('raindance', 'sunnyday', 'sandstorm', 'hail')}
    labels |= {'request_kind:' + k for k in _REQUEST_KINDS}
    labels |= {'species:snorlax', 'species:gardevoir', 'species:absol'}
    for m in moves_pp:
        labels |= {'move:' + m, 'belief:possible_move:' + m}
    for a in ability_names:
        aid = normalize_id(a)
        labels |= {'ability:' + aid, 'belief:possible_ability:' + aid}
    vocab = CategoryVocabulary(tuple(sorted(labels)))
    abilities = public_abilities.compile_abilities(compiled_src, vocab, ability_names=ability_names)
    items = public_items.compile_items(compiled_src, vocab)
    field_catalog = public_field.compile_field(vocab)
    # Intentionally unmodified PublicSpeciesCatalog & ItemCatalog (both contain MappingProxyType ids)
    species_catalog = public_team.compile_species(compiled_src, dex, vocab, abilities)
    return {
        'species_catalog': species_catalog,
        'vocab': vocab,
        'source': compiled_src,
        'abilities': abilities,
        'items': items,
        'field_catalog': field_catalog,
        'dex': dex,
    }


def build_public_context_sleep_static(inputs: dict) -> dict:
    """Return unmodified production static catalogs (PublicSpeciesCatalog, CategoryVocabulary, CompiledSource,
    PublicAbilityCatalog, ItemCatalog, PublicFieldCatalog) carrying live MappingProxyType and zero simulator rules.
    Uses cached _get_ctx_fixture() so static_same_identity holds across revisions."""
    fx = _get_ctx_fixture()
    return {
        'upstream': {
            'species_catalog': fx['species_catalog'],
            'vocabulary': fx['vocab'],
        },
        'site': {
            'source': fx['source'],
            'abilities': fx['abilities'],
            'items': fx['items'],
            'field_catalog': fx['field_catalog'],
        },
    }


def build_public_context_sleep_binding(inputs: dict, compiled_binding) -> dict:
    """Return the revision-bound PublicMoveCatalog authenticated against compiled_binding."""
    from gpu_engine import public_moves
    fx = _get_ctx_fixture()
    moves = public_moves.compile_moves(
        fx['source'], fx['dex'], fx['vocab'], simulator_revision=compiled_binding.revision,
    )
    return {'moves': moves}


def build_public_context_sleep_binding_wrong_revision(inputs: dict, compiled_binding) -> dict:
    """Broken-control builder: returns a PublicMoveCatalog compiled for the opposite revision."""
    from gpu_engine import public_moves
    fx = _get_ctx_fixture()
    other = DECEMBER if compiled_binding.revision == APRIL else APRIL
    moves = public_moves.compile_moves(
        fx['source'], fx['dex'], fx['vocab'], simulator_revision=other,
    )
    return {'moves': moves}


def build_public_context_sleep_static_with_rules(inputs: dict) -> dict:
    """Broken-control builder: tries to smuggle revision-bearing PublicMoveCatalog into static params."""
    from gpu_engine import public_moves
    fx = _get_ctx_fixture()
    moves = public_moves.compile_moves(
        fx['source'], fx['dex'], fx['vocab'], simulator_revision=APRIL,
    )
    return {
        'upstream': {
            'species_catalog': fx['species_catalog'],
            'vocabulary': fx['vocab'],
        },
        'site': {
            'source': moves,
            'abilities': fx['abilities'],
        },
    }


def view_sleep_tables_refund_rule(sleep_tables) -> dict:
    """Project SleepTables' rule decision via production public_sleep.refund_at_departure (gpu_engine/public_sleep.py:45-48)
    and binding digest while _wire passes the unmodified SleepTables directly into compile_context."""
    import numpy as np
    from gpu_engine import public_sleep
    rev = str(
        sleep_tables.rules.revision
        if hasattr(sleep_tables, 'rules')
        else sleep_tables.refund_rule.simulator_revision
    )
    return {
        'refund_at_departure': bool(public_sleep.refund_at_departure(sleep_tables)),
        'simulator_revision': rev,
        'binding': np.asarray(sleep_tables.binding),
    }


def _fold_recorded_snorlax_sleep_columns(ctx_tables, rev: str) -> dict:
    """Fold the recorded Snorlax Rest + Sleep Talk + departure + return lines through real
    public_wire -> public_inputs.fold_chunk -> public_sleep.project using ctx_tables, checking:
      (1) departure prefix (Snorlax benched): April 0.2 vs December 0.0;
      (2) post-return prefix (Snorlax back in): reconverged 0.0 at both revisions;
      (3) unaffected Gardevoir and Absol sleep columns stay 0.0 at both prefixes."""
    import jax.numpy as jnp
    import numpy as np
    from gpu_engine import (
        public_belief,
        public_context,
        public_inputs,
        public_mon_state,
        public_moves,
        public_sleep,
        public_wire,
    )

    fx = _get_ctx_fixture()
    moves = public_moves.compile_moves(fx['source'], fx['dex'], fx['vocab'], simulator_revision=rev)
    rec = witness.load_scenario(SHOWDOWN_SCENARIO, SHOWDOWN_SHA256)
    raw_lines = [l for l in rec['records'][rev]['inputs']['lines'] if not l.startswith('|request|')]
    # Production passes the whole log into public_wire with toxic_tables (gpu_engine/v4_encoder.py:537-541),
    # so pre-|start header annotations (|gametype|, |player|, |gen|, |tier|, |rule|, |teamsize|, |start)
    # emit Kind.TOXIC lexical-control events (gpu_engine/public_wire.py:446-458). Because the reviewed
    # WIRE_DIRECT_SPECS entry for this site (tests/replay_rule_enrolment.py:995-1003) pins toxic=None,
    # public_wire.py:461-462 rejects header-only annotation lines; slicing after |start matches the
    # existing toxic=None sleep-context test at tests/test_gpu_engine_public_sleep_context.py:54.
    start_idx = raw_lines.index('|start') + 1
    battle_lines = raw_lines[start_idx:]
    dep_idx = next(i for i, l in enumerate(battle_lines) if l.startswith('|switch|p1a: Gardevoir|'))
    ret_idx = next(i for i in range(dep_idx + 1, len(battle_lines)) if battle_lines[i].startswith('|switch|p1a: Snorlax|'))
    dep_lines = _p1_public_opponent_percent(tuple(battle_lines[: dep_idx + 1]))
    ret_lines = _p1_public_opponent_percent(tuple(battle_lines[: ret_idx + 1]))

    def _run_prefix(prefix_lines: tuple[str, ...], snorlax_active: bool) -> dict:
        _, projs = public_wire.project_lines(
            public_wire.WireState(),
            prefix_lines,
            species_catalog=fx['species_catalog'],
            source=fx['source'],
            moves=moves,
            abilities=fx['abilities'],
            items=fx['items'],
            field_catalog=fx['field_catalog'],
            sleep_tables=ctx_tables.sleep,
            context_tables=ctx_tables,
        )
        p0 = projs[0]
        binding_kw = {
            name: np.asarray(getattr(p0, name), np.uint32)
            for name in (
                'species_binding', 'ability_binding', 'move_binding', 'item_binding',
                'context_binding', 'field_binding', 'sleep_binding',
            )
            if getattr(p0, name, None) is not None
        }
        chunks = list(public_inputs.pack_chunks(
            np.array([1], np.int32),
            [[e for row in projs for e in row.events]],
            source_binding=fx['source'].device.binding,
            **binding_kw,
        ))
        sb = fx['species_catalog'].device.binding
        beliefs = public_belief.initialize(jnp.zeros((1, 2, 6), jnp.int32), fx['source'].device)
        cur = public_inputs.initialize(jnp.array([1], jnp.int32), source_binding=fx['source'].device.binding)
        mons = public_mon_state.initialize(1, species_binding=sb)
        ctx = public_context.initialize(beliefs, ctx_tables, species_binding=sb)
        for chunk in chunks:
            res = public_inputs.fold_chunk(
                cur, beliefs, fx['source'].device, chunk,
                mon_state=mons, context=ctx, context_tables=ctx_tables,
            )
            cur, beliefs, mons, ctx = res.cursor, res.beliefs, res.mon_state, res.context
        snorlax_row = {
            'ident': 'p1: Snorlax', 'details': 'Snorlax, L80, M',
            'condition': '370/370 slp', 'active': snorlax_active,
            'moves': ['rest', 'sleeptalk', 'tackle'],
        }
        gardevoir_row = {
            'ident': 'p1: Gardevoir', 'details': 'Gardevoir, L80, F',
            'condition': '280/280', 'active': not snorlax_active,
            'moves': ['tackle'],
        }
        req = {
            'active': [{'moves': [{'id': 'tackle', 'move': 'Tackle', 'pp': 56, 'maxpp': 56, 'disabled': False}]}],
            'side': {
                'id': 'p1',
                'pokemon': [snorlax_row, gardevoir_row] if snorlax_active else [gardevoir_row, snorlax_row],
            },
        }
        own_status = public_sleep.parse_own_status(
            req, owner_side=0, species_catalog=fx['species_catalog'], vocabulary=fx['vocab'],
        )
        patch = public_sleep.project(
            ctx.sleep, ctx_tables.sleep, mons,
            observer_side=0,
            expected_vocabulary=ctx_tables.sleep.vocabulary_binding,
            own_status=own_status,
            exact_state=True,
        )
        assert bool(np.asarray(patch.admitted).all()), 'public_sleep.project must succeed cleanly'
        col0 = int(public_sleep.COLUMNS[0])
        num = np.asarray(patch.numeric)
        names = fx['species_catalog'].names
        by_species = {}
        for side in (0, 1):
            for slot in range(6):
                if int(mons.encounter[0, side, slot]) > 0:
                    sp = names[int(mons.species[0, side, slot])].lower()
                    by_species[f'p{side + 1}:{sp}'] = float(num[0, side, slot, col0])
        return by_species

    dep = _run_prefix(dep_lines, snorlax_active=False)
    ret = _run_prefix(ret_lines, snorlax_active=True)
    return {
        'snorlax_sleep_col_at_departure': dep['p1:snorlax'],
        'gardevoir_sleep_col_at_departure': dep['p1:gardevoir'],
        'absol_sleep_col_at_departure': dep['p2:absol'],
        'snorlax_sleep_col_after_return': ret['p1:snorlax'],
        'gardevoir_sleep_col_after_return': ret['p1:gardevoir'],
        'absol_sleep_col_after_return': ret['p2:absol'],
    }


def view_context_sleep_rule(ctx_tables) -> dict:
    from gpu_engine import public_sleep
    rev = str(
        ctx_tables.sleep.rules.revision
        if hasattr(ctx_tables.sleep, 'rules')
        else ctx_tables.sleep.refund_rule.simulator_revision
    )
    fold = _fold_recorded_snorlax_sleep_columns(ctx_tables, rev)
    return {
        'refund_at_departure': bool(public_sleep.refund_at_departure(ctx_tables.sleep)),
        'simulator_revision': rev,
        **fold,
    }


witness.register_view(UP_SLEEP, 'sleep_tables_refund_rule', view_sleep_tables_refund_rule)
witness.register_builder(SITE_CONTEXT, 'public_context_sleep_static', build_public_context_sleep_static)
witness.register_builder(SITE_CONTEXT, 'public_context_sleep_binding', build_public_context_sleep_binding)
witness.register_builder(SITE_CONTEXT, 'public_context_sleep_binding_wrong', build_public_context_sleep_binding_wrong_revision)
witness.register_builder(SITE_CONTEXT, 'public_context_sleep_static_with_rules', build_public_context_sleep_static_with_rules)
witness.register_view(SITE_CONTEXT, 'context_sleep_rule', view_context_sleep_rule)


# ---- Site 3: src/pokezero/mcts_eval/reference_sleep.py (@april_only_guarded_witness) ------------

def _uniform_eval(observation):
    indices = tuple(i for i, legal in enumerate(observation.legal_action_mask) if legal)
    return indices, Evaluation((1.0 / len(indices),) * len(indices), 0.0)


def _action_for_move(env: LocalShowdownEnv, player: str, move_id: str) -> int:
    req = env._latest_requests.get(player) or {}
    active = (req.get('active') or [{}])[0]
    for i, mv in enumerate(active.get('moves') or ()):
        if mv.get('id', '').lower().replace(' ', '').replace('-', '') == move_id:
            return i
    raise RuntimeError(f'move {move_id!r} not found in {player} active request: {active}')


def _action_for_switch(env: LocalShowdownEnv, player: str, target_species: str) -> int:
    req = env._latest_requests.get(player) or {}
    side_mons = (req.get('side') or {}).get('pokemon') or ()
    for i, row in enumerate(side_mons):
        sp = str(row.get('details', '')).split(',')[0].strip().lower()
        if sp == target_species.lower():
            return 3 + i
    raise RuntimeError(f'switch target {target_species!r} not found in {player} side request')


def _root_for_revision(revision: str):
    return {APRIL: showdown_root, DECEMBER: engine_showdown_root}[revision]()


# Pinned deterministic gen3randombattle seed for Site 3 (reference_sleep.py):
# - Old scanned seed 2026100424 (Gardevoir lead with Trace + Hypnosis) had 0 landed sleep episodes and
#   refused inside reference_trace.py:70 ("joint Trace materialization needs resolved stateless public
#   history") before reaching materialize_public_world; a separate regression test below verifies that
#   Trace refusal still fires on 2026100424.
# - Pinned seed 2026100401 (p1 Rest+SleepTalk lead) lands 1 real Rest sleep episode by turn 2 and drives
#   PublicRootWorldFactory.__call__ -> joint_sleep_proposal -> condition_sleep -> materialize_public_world
#   on april_april while raising LocalShowdownError on all three mismatch combinations.
SITE3_OLD_TRACE_SEED = 2026100424
SITE3_PINNED_SEED = 2026100401
SITE3_PINNED_ACTOR = 'p1'
SITE3_PINNED_MOVE_IDX = 0
SITE3_PINNED_TURNS = 2


def build_april_guarded_inputs(case: dict, opt_in: str, exp_server: str, exp_source: str) -> dict:
    src_root = _root_for_revision(exp_source)
    srv_root = _root_for_revision(exp_server)
    # Match production's PublicRootWorldFactory check (paper_reference_factory.py:79-80):
    # set_source must match sampled env's belief_set_source_hash (local_showdown.py:691).
    srv_source = load_gen3_randbat_source_cached(srv_root)

    live = LocalShowdownEnv(LocalShowdownConfig(showdown_root=src_root, set_belief_source=True))
    sampled = LocalShowdownEnv(LocalShowdownConfig(showdown_root=srv_root, set_belief_source=True))
    _OPEN_ENVS.extend((live, sampled))

    live.reset(seed=SITE3_PINNED_SEED)
    other_seat = 'p2'
    from pokezero.mcts_eval.reference_sleep_history import public_sleep_history
    for turn in range(1, SITE3_PINNED_TURNS + 1):
        if live.terminal():
            break
        o_other = live.observe(other_seat)
        other_act = next(i for i, ok in enumerate(o_other.legal_action_mask) if ok)
        o_act = live.observe(SITE3_PINNED_ACTOR)
        if turn == 1:
            # Take a hit on turn 1 so p1's Rest succeeds cleanly on turn 2.
            alt = [i for i, ok in enumerate(o_act.legal_action_mask) if ok and i != SITE3_PINNED_MOVE_IDX]
            act_idx = alt[0] if alt else SITE3_PINNED_MOVE_IDX
        else:
            act_idx = (
                SITE3_PINNED_MOVE_IDX
                if o_act.legal_action_mask[SITE3_PINNED_MOVE_IDX]
                else next(i for i, ok in enumerate(o_act.legal_action_mask) if ok)
            )
        live.step({SITE3_PINNED_ACTOR: act_idx, other_seat: other_act})

    obs = live.observe('p1')
    public_state = live.public_materialization_state('p1')
    hist = public_sleep_history(tuple(public_state.replay.public_lines), at_action_boundary=True)
    if not hist.episodes:
        raise RuntimeError(f'pinned Site-3 seed {SITE3_PINNED_SEED} failed to land a public sleep episode')
    cap = None if opt_in == 'reference_rest_sleep' else 32
    factory = PublicRootWorldFactory(
        env=sampled, state=public_state, observation=obs, evaluator=_uniform_eval,
        set_source=srv_source, joint_sleep_proposal_cap=cap, allow_earlier_compatible_template=True,
    )
    return {'args': (factory, random.Random(int(case['factory_rng_seed']))), 'kwargs': {}}


def view_april_guarded_world(world) -> dict:
    try:
        frame = world.frame()
        return {
            'subject_side': str(frame.subject.player_id) if hasattr(frame.subject, 'player_id') else 'p1',
            'has_legal_actions': bool(frame.subject.actions),
        }
    finally:
        world.close()


witness.register_builder(SITE_REF_SLEEP, 'april_guarded_factory', build_april_guarded_inputs)
witness.register_view(SITE_REF_SLEEP, 'april_guarded_world', view_april_guarded_world)


def _refusal_spec(role: str, revision: str) -> dict:
    return {
        'raises': 'pokezero.local_showdown.LocalShowdownError',
        'match': (
            'REFERENCE_SLEEP_REFUND_AT_REENTRY_ONLY: reference sleep reconstruction replays the '
            f'refund at re-entry and refuses the {role} simulator revision {revision!r}.'
        ),
    }


_CTX_FIXTURE = None


def _get_ctx_fixture() -> dict:
    global _CTX_FIXTURE
    if _CTX_FIXTURE is None:
        _CTX_FIXTURE = _build_public_context_sleep_fixture()
    return _CTX_FIXTURE


class Part2SleepWitnessTests(unittest.TestCase):
    """Part-2 sleep_skipped_time_refund witnesses against amended foundation v12 (82b2a6ed)."""

    @witness.revision_invariant_projection_witness(
        SITE_SHOWDOWN,
        field=FIELD,
        callable='pokezero.showdown.parse_showdown_replay',
        scenario=SHOWDOWN_SCENARIO,
        sha256=SHOWDOWN_SHA256,
        build='showdown_replay_lines',
        view='showdown_rest_ledger',
        expected={
            'counts': {'p1:snorlax': 2},
            'skipped': {'p1:snorlax': 1},
            'refunded': {'p1:snorlax': 1},
            'pending': {},
        },
        control=SHOWDOWN_CONTROL,
        control_sha256=SHOWDOWN_CONTROL_SHA256,
        control_expected={
            'counts': {'p1:snorlax': 3},
            'skipped': {'p1:snorlax': 1},
            'refunded': {'p1:snorlax': 2},
            'pending': {},
        },
    )
    def test_showdown_public_rest_ledger_is_revision_invariant_projection(self):
        pass

    @witness.wire_fold_witness(
        SITE_PHASE_D,
        upstream=UP_PHASE_D,
        upstream_callable='gpu_engine.phase_d_protocol_world._sleep_origins',
        field=FIELD,
        route_mode=True,
        view='restore_sleep_support',
        decision_view='sleep_origin_snorlax',
        rules_kwarg='simulator_revision',
        binding_kind='revision',
        build_fold='phase_d_fold_origins',
        build_encode='phase_d_encode_restore',
        scenario=PHASE_D_SCENARIO,
        sha256=PHASE_D_SHA256,
        expected={
            APRIL: {'sleep_support': (2,)},
            DECEMBER: {'sleep_support': (3,)},
        },
    )
    def test_phase_d_sleep_support_folds_sleep_origins(self):
        pass

    @witness.april_only_guarded_witness(
        SITE_REF_SLEEP,
        field=FIELD,
        site_callable='pokezero.mcts_eval.reference_sleep.condition_sleep',
        route_callable='pokezero.mcts_eval.paper_reference_factory.PublicRootWorldFactory.__call__',
        materialization_callable='pokezero.local_showdown.LocalShowdownEnv.materialize_public_world',
        guard_callable='pokezero.local_showdown._require_reference_sleep_revisions',
        restoration_callables=(
            'pokezero.local_showdown.LocalShowdownEnv.reset_with_start_override',
            'pokezero.local_showdown.LocalShowdownEnv._bridge_request_event',
        ),
        proposal_callable='pokezero.mcts_eval.reference_sleep_joint.joint_sleep_proposal',
        opt_ins=('reference_rest_sleep', 'reference_joint_sleep'),
        scenario=GUARDED_SCENARIO,
        sha256=GUARDED_SHA256,
        build='april_guarded_factory',
        view='april_guarded_world',
        april_expected={
            'reference_rest_sleep': {
                'subject_side': 'p1',
                'has_legal_actions': True,
            },
            'reference_joint_sleep': {
                'subject_side': 'p1',
                'has_legal_actions': True,
            },
        },
        refusals={
            opt: {
                'server_mismatch': _refusal_spec('server', DECEMBER),
                'source_mismatch': _refusal_spec('source world', DECEMBER),
                'both_mismatch': _refusal_spec('server', DECEMBER),
            }
            for opt in ('reference_rest_sleep', 'reference_joint_sleep')
        },
    )
    def test_reference_sleep_is_april_only_guarded_reconstruction(self):
        pass


    @witness.wire_fold_witness(
        SITE_CONTEXT,
        callable='gpu_engine.public_context.compile_context',
        upstream=UP_SLEEP,
        upstream_callable='gpu_engine.public_sleep.compile_sleep',
        field=FIELD,
        decision='sleep_tables',
        decision_view='sleep_tables_refund_rule',
        view='context_sleep_rule',
        rules_kwarg='simulator_revision',
        binding_kind='revision',
        build_static='public_context_sleep_static',
        build_binding='public_context_sleep_binding',
        scenario=PHASE_D_SCENARIO,
        sha256=PHASE_D_SHA256,
        expected={
            APRIL: {
                'refund_at_departure': False,
                'simulator_revision': APRIL,
                'snorlax_sleep_col_at_departure': SLEEP_COL_ONE_TURN,
                'gardevoir_sleep_col_at_departure': 0.0,
                'absol_sleep_col_at_departure': 0.0,
                'snorlax_sleep_col_after_return': 0.0,
                'gardevoir_sleep_col_after_return': 0.0,
                'absol_sleep_col_after_return': 0.0,
            },
            DECEMBER: {
                'refund_at_departure': True,
                'simulator_revision': DECEMBER,
                'snorlax_sleep_col_at_departure': 0.0,
                'gardevoir_sleep_col_at_departure': 0.0,
                'absol_sleep_col_at_departure': 0.0,
                'snorlax_sleep_col_after_return': 0.0,
                'gardevoir_sleep_col_after_return': 0.0,
                'absol_sleep_col_after_return': 0.0,
            },
        },
    )
    def test_public_context_folds_sleep_tables(self):
        pass


class Part2SleepWitnessBrokenControlNegatives(unittest.TestCase):
    """Broken-control negative checks proving each v12 kind rejects broken controls as designed."""

    def test_showdown_projection_rejects_unchanged_control(self):
        dec = witness.revision_invariant_projection_witness(
            SITE_SHOWDOWN,
            field=FIELD,
            callable='pokezero.showdown.parse_showdown_replay',
            scenario=SHOWDOWN_SCENARIO,
            sha256=SHOWDOWN_SHA256,
            build='showdown_replay_lines',
            view='showdown_rest_ledger',
            expected={
                'counts': {'p1:snorlax': 2},
                'skipped': {'p1:snorlax': 1},
                'refunded': {'p1:snorlax': 1},
                'pending': {},
            },
            control=SHOWDOWN_CONTROL,
            control_sha256=SHOWDOWN_CONTROL_SHA256,
            control_expected={
                'counts': {'p1:snorlax': 2},
                'skipped': {'p1:snorlax': 1},
                'refunded': {'p1:snorlax': 1},
                'pending': {},
            },
        )
        with self.assertRaises(witness.WitnessError):
            dec(lambda self: None)(self)

    def test_phase_d_route_rejects_swapped_expected_support(self):
        dec = witness.wire_fold_witness(
            SITE_PHASE_D,
            upstream=UP_PHASE_D,
            upstream_callable='gpu_engine.phase_d_protocol_world._sleep_origins',
            field=FIELD,
            route_mode=True,
            view='restore_sleep_support',
            decision_view='sleep_origin_snorlax',
            rules_kwarg='simulator_revision',
            binding_kind='revision',
            build_fold='phase_d_fold_origins',
            build_encode='phase_d_encode_restore',
            scenario=PHASE_D_SCENARIO,
            sha256=PHASE_D_SHA256,
            expected={
                APRIL: {'sleep_support': (3,)},
                DECEMBER: {'sleep_support': (2,)},
            },
        )
        with self.assertRaises(witness.WitnessError):
            dec(lambda self: None)(self)

    def test_public_context_wire_rejects_a_fractionally_wrong_sleep_column(self):
        """The view's sleep column is compared exactly: a value one float32 step away, or a rounded-looking 0.25, is
        refused, so no rounding of the observed column can let a wrong value pass."""
        import numpy as np
        self.assertEqual(SLEEP_COL_ONE_TURN, float(np.float32(1) / np.float32(5)))
        near = float(np.nextafter(np.float32(SLEEP_COL_ONE_TURN), np.float32(1)))
        for wrong in (near, 0.25, 0.2):
            with self.subTest(wrong=wrong):
                dec = witness.wire_fold_witness(
                    SITE_CONTEXT,
                    callable='gpu_engine.public_context.compile_context',
                    upstream=UP_SLEEP,
                    upstream_callable='gpu_engine.public_sleep.compile_sleep',
                    field=FIELD,
                    decision='sleep_tables',
                    decision_view='sleep_tables_refund_rule',
                    view='context_sleep_rule',
                    rules_kwarg='simulator_revision',
                    binding_kind='revision',
                    build_static='public_context_sleep_static',
                    build_binding='public_context_sleep_binding',
                    scenario=PHASE_D_SCENARIO,
                    sha256=PHASE_D_SHA256,
                    expected={
                        APRIL: {
                            'refund_at_departure': False,
                            'simulator_revision': APRIL,
                            'snorlax_sleep_col_at_departure': wrong,
                            'gardevoir_sleep_col_at_departure': 0.0,
                            'absol_sleep_col_at_departure': 0.0,
                            'snorlax_sleep_col_after_return': 0.0,
                            'gardevoir_sleep_col_after_return': 0.0,
                            'absol_sleep_col_after_return': 0.0,
                        },
                        DECEMBER: {
                            'refund_at_departure': True,
                            'simulator_revision': DECEMBER,
                            'snorlax_sleep_col_at_departure': 0.0,
                            'gardevoir_sleep_col_at_departure': 0.0,
                            'absol_sleep_col_at_departure': 0.0,
                            'snorlax_sleep_col_after_return': 0.0,
                            'gardevoir_sleep_col_after_return': 0.0,
                            'absol_sleep_col_after_return': 0.0,
                        },
                    },
                )
                with self.assertRaises((witness.WitnessError, AssertionError)):
                    dec(lambda self: None)(self)

    def test_public_context_wire_rejects_broken_static_and_wrong_binding(self):
        # 1) Wrong-revision binding holder must be refused
        dec_wrong = witness.wire_fold_witness(
            SITE_CONTEXT,
            callable='gpu_engine.public_context.compile_context',
            upstream=UP_SLEEP,
            upstream_callable='gpu_engine.public_sleep.compile_sleep',
            field=FIELD,
            decision='sleep_tables',
            decision_view='sleep_tables_refund_rule',
            view='context_sleep_rule',
            rules_kwarg='simulator_revision',
            binding_kind='revision',
            build_static='public_context_sleep_static',
            build_binding='public_context_sleep_binding_wrong',
            scenario=PHASE_D_SCENARIO,
            sha256=PHASE_D_SHA256,
            expected={
                APRIL: {'refund_at_departure': False, 'simulator_revision': APRIL},
                DECEMBER: {'refund_at_departure': True, 'simulator_revision': DECEMBER},
            },
        )
        with self.assertRaises(witness.WitnessError):
            dec_wrong(lambda self: None)(self)

        # 2) Revision-bearing holder smuggled as static must be refused
        dec_static_rules = witness.wire_fold_witness(
            SITE_CONTEXT,
            callable='gpu_engine.public_context.compile_context',
            upstream=UP_SLEEP,
            upstream_callable='gpu_engine.public_sleep.compile_sleep',
            field=FIELD,
            decision='sleep_tables',
            decision_view='sleep_tables_refund_rule',
            view='context_sleep_rule',
            rules_kwarg='simulator_revision',
            binding_kind='revision',
            build_static='public_context_sleep_static_with_rules',
            build_binding='public_context_sleep_binding',
            scenario=PHASE_D_SCENARIO,
            sha256=PHASE_D_SHA256,
            expected={
                APRIL: {'refund_at_departure': False, 'simulator_revision': APRIL},
                DECEMBER: {'refund_at_departure': True, 'simulator_revision': DECEMBER},
            },
        )
        with self.assertRaisesRegex(witness.WitnessError, 'revision-bearing'):
            dec_static_rules(lambda self: None)(self)

        # 3) Substituted binding in upstream_kwargs must be refused
        dec_sub = witness.wire_fold_witness(
            SITE_CONTEXT,
            callable='gpu_engine.public_context.compile_context',
            upstream=UP_SLEEP,
            upstream_callable='gpu_engine.public_sleep.compile_sleep',
            field=FIELD,
            decision='sleep_tables',
            decision_view='sleep_tables_refund_rule',
            view='context_sleep_rule',
            rules_kwarg='simulator_revision',
            binding_kind='revision',
            upstream_kwargs={'simulator_revision': APRIL},
            build_static='public_context_sleep_static',
            build_binding='public_context_sleep_binding',
            scenario=PHASE_D_SCENARIO,
            sha256=PHASE_D_SHA256,
            expected={
                APRIL: {'refund_at_departure': False, 'simulator_revision': APRIL},
                DECEMBER: {'refund_at_departure': True, 'simulator_revision': DECEMBER},
            },
        )
        with self.assertRaisesRegex(witness.WitnessError, 'collides|reserved'):
            dec_sub(lambda self: None)(self)

    def test_april_guarded_rejects_identical_server_source_refusal_reasons(self):
        same_refusal = _refusal_spec('server', DECEMBER)
        dec = witness.april_only_guarded_witness(
            SITE_REF_SLEEP,
            field=FIELD,
            site_callable='pokezero.mcts_eval.reference_sleep.condition_sleep',
            route_callable='pokezero.mcts_eval.paper_reference_factory.PublicRootWorldFactory.__call__',
            materialization_callable='pokezero.local_showdown.LocalShowdownEnv.materialize_public_world',
            guard_callable='pokezero.local_showdown._require_reference_sleep_revisions',
            restoration_callables=(
                'pokezero.local_showdown.LocalShowdownEnv.reset_with_start_override',
                'pokezero.local_showdown.LocalShowdownEnv._bridge_request_event',
            ),
            proposal_callable='pokezero.mcts_eval.reference_sleep_joint.joint_sleep_proposal',
            opt_ins=('reference_rest_sleep', 'reference_joint_sleep'),
            scenario=GUARDED_SCENARIO,
            sha256=GUARDED_SHA256,
            build='april_guarded_factory',
            view='april_guarded_world',
            april_expected={
                'reference_rest_sleep': {'subject_side': 'p1'},
                'reference_joint_sleep': {'subject_side': 'p1'},
            },
            refusals={
                opt: {
                    'server_mismatch': same_refusal,
                    'source_mismatch': same_refusal,
                    'both_mismatch': same_refusal,
                }
                for opt in ('reference_rest_sleep', 'reference_joint_sleep')
            },
        )
        with self.assertRaisesRegex(witness.WitnessError, 'role-specific'):
            dec(lambda self: None)(self)

    def test_old_trace_seed_still_raises_trace_refusal(self):
        """Regression guard: old seed 2026100424 (Gardevoir/Trace, 0 sleep episodes) must still raise
        ReferenceRefusal at src/pokezero/mcts_eval/reference_trace.py:70 rather than being dodged silently."""
        from pokezero.mcts_eval.paper_reference import ReferenceRefusal
        apr_root = showdown_root()
        apr_src = load_gen3_randbat_source_cached(apr_root)
        live = LocalShowdownEnv(LocalShowdownConfig(showdown_root=apr_root, set_belief_source=True))
        sampled = LocalShowdownEnv(LocalShowdownConfig(showdown_root=apr_root, set_belief_source=True))
        try:
            live.reset(seed=SITE3_OLD_TRACE_SEED)
            obs = live.observe('p1')
            st = live.public_materialization_state('p1')
            factory = PublicRootWorldFactory(
                env=sampled, state=st, observation=obs, evaluator=_uniform_eval,
                set_source=apr_src, joint_sleep_proposal_cap=32, allow_earlier_compatible_template=True,
            )
            with self.assertRaisesRegex(
                ReferenceRefusal, 'joint Trace materialization needs resolved stateless public history'
            ):
                factory(random.Random(19))
        finally:
            live.close()
            sampled.close()


if __name__ == '__main__':
    unittest.main()
