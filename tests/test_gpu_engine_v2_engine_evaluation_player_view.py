"""Compiled evaluator-device proofs for player-view hidden-trap switch legality."""
from __future__ import annotations

from dataclasses import replace
import functools
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace as NS
from typing import NamedTuple
import unittest
from unittest import mock

import numpy as np


class _Features(NamedTuple):
    switch_legality: object


class _ObsTables(NamedTuple):
    belief: object
    features: object = _Features('request')


def _build_trap_world(batch_size: int = 2, *, seed: int = 19):
    """Build real MoveTable + CombatTable + EntryTable + BattleState fixtures with hidden traps."""
    import jax.numpy as jnp
    from gpu_engine import combat, entry, engine_device_public_hooks as hooks, transition
    from gpu_engine.state import empty_state

    abilities = [
        '_none', 'shadowtag', 'arenatrap', 'magnetpull', 'levitate',
        'sandveil', 'sturdy', 'naturalcure', 'trace', 'pressure', 'intimidate',
    ]
    types = [
        '_none', 'normal', 'flying', 'steel', 'fire', 'ice', 'ground',
        'fighting', 'poison', 'rock', 'bug', 'ghost', 'water', 'grass',
        'electric', 'psychic', 'dragon', 'dark',
    ]
    moves = ['_none', 'tackle', 'bodyslam', 'quickattack', 'splash', 'struggle']
    meta = {
        'vocabulary': {
            'abilities': abilities,
            'types': types,
            'items': ['_none'],
            'moves': moves,
        },
    }
    # Move 1 (tackle) and Move 2 (bodyslam): identical power/type/accuracy (genuine max_damage tie).
    # Move 3 (quickattack): high power + priority +1 (one-hit KO when HP is low).
    # Move 4 (splash): 0 power (non-damaging stall move for cap-boundary tests).
    table = transition.MoveTable(
        power=jnp.array([0, 40, 40, 200, 0, 50], jnp.int32),
        type=jnp.array([0, 1, 1, 1, 1, 0], jnp.int32),
        physical=jnp.array([False, True, True, True, False, True], bool),
        accuracy=jnp.array([100, 100, 100, 100, 100, 100], jnp.int32),
        always_hit=jnp.ones(6, bool),
        priority=jnp.array([0, 0, 0, 1, 0, 0], jnp.int32),
        type_num=jnp.ones((18, 18), jnp.int32),
        type_den=jnp.ones((18, 18), jnp.int32),
        struggle=jnp.array(5, jnp.int32),
        entry=entry.from_metadata(meta),
        combat=combat.from_metadata(meta),
    )

    state = empty_state(batch_size, seed=seed)
    shape = (batch_size, 2, 6)
    stats = jnp.full_like(state.stats, 80)
    # Four distinct moves on every pokemon: [1=tackle, 2=bodyslam, 3=quickattack, 4=splash]
    move_ids = jnp.broadcast_to(jnp.array([1, 2, 3, 4], jnp.int32), (batch_size, 2, 6, 4))
    # Two healthy pokemon per side (active 0 + bench 1); bench slots 2..5 fainted so switch lane 4 -> slot 1.
    hp = jnp.zeros(shape, jnp.int32).at[:, :, :2].set(300)
    max_hp = jnp.full(shape, 300, jnp.int32)
    pp = jnp.full((batch_size, 2, 6, 4), 255, jnp.int32)
    species = jnp.broadcast_to(jnp.arange(1, 13, dtype=jnp.int32).reshape(1, 2, 6), shape)
    mon_types = jnp.zeros((batch_size, 2, 6, 2), jnp.int32).at[..., 0].set(1)  # Normal by default
    state = state._replace(
        species=species,
        stats=stats,
        level=jnp.full(shape, 100, jnp.int32),
        gender=jnp.ones(shape, jnp.int32),
        hp=hp,
        max_hp=max_hp,
        moves=move_ids,
        pp=pp,
        types=mon_types,
        done=jnp.zeros(batch_size, bool),
    )
    ids = NS(
        NONE=0, SHADOW_TAG=1, ARENA_TRAP=2, MAGNET_PULL=3, LEVITATE=4, SAND_VEIL=5, STURDY=6,
        NORMAL=1, FLYING=2, STEEL=3,
        TACKLE=1, BODYSLAM=2, QUICKATTACK=3, SPLASH=4, STRUGGLE=5,
    )
    return state, table, hooks.initialize(state).trackers, ids


@functools.lru_cache(maxsize=1)
def _build_genuine_december_admitted_world():
    """Compile genuine admitted December engine_tables + two genuinely distinct admitted observation tables
    (law-off and set_posterior_law=3) from the real registered December checkout and sets-24c80eef source,
    plus a lean MoveTable (combat+entry only, matching dec_meta) paired with the exact same unpatched
    engine_device_observation.compile_tables so CPU jax.jit(make_batch) stays well below 16 GiB."""
    import jax
    from gpu_engine import combat, entry, mechanics_guard, public_active, transition, v4_encoder
    from gpu_engine.mechanics_pin import ENGINE_MECHANICS_REVISION
    from pokezero import mechanics_revision, randbat, search_tables, set_source
    from pokezero.category_vocab import build_category_vocabulary
    from pokezero.dex import load_showdown_dex_cached, normalize_id, resolve_move_effect
    from pokezero.live_protocol_actor import ActorContract
    from test_engine_mechanics_guard import _real_december_sources

    root = os.environ.get('POKEZERO_ENGINE_SHOWDOWN_ROOT') or os.environ.get('POKEZERO_SEARCH_TABLES_ROOT_24C80EEF')
    if not root or not Path(root).is_dir():
        raise RuntimeError('POKEZERO_ENGINE_SHOWDOWN_ROOT is required for genuine December table compilation')

    raw_src, compiled_src = _real_december_sources()
    randbat.load_gen3_randbat_source_cached(root, rules=search_tables.search_table_pin('sets-24c80eef').rules)
    dex = load_showdown_dex_cached(root)

    types_title = (
        'Normal', 'Fighting', 'Flying', 'Poison', 'Ground', 'Rock', 'Bug', 'Ghost', 'Steel',
        'Fire', 'Water', 'Grass', 'Electric', 'Psychic', 'Ice', 'Dragon', 'Dark',
    )
    types_vocab = ['_none'] + [t.lower() for t in types_title]
    species_vocab = ['_none', 'snorlax', 'blissey', 'dugtrio', 'skarmory', 'magneton']
    abilities_vocab = [
        '_none', 'shadowtag', 'arenatrap', 'magnetpull', 'levitate', 'sandveil', 'sturdy',
        'immunity', 'naturalcure', 'keeneye', 'pressure', 'intimidate', 'trace',
    ]
    items_vocab = ['_none', 'leftovers', 'choiceband']
    moves_vocab = ['_none', 'earthquake', 'splash', 'bodyslam', 'quickattack', 'sleeptalk', 'struggle']

    move_rows = [None]
    for name in moves_vocab[1:]:
        info = dex.move_info(name)
        assert info is not None, f'missing dex move {name}'
        move_rows.append({
            'id': name,
            'type': types_vocab.index(normalize_id(info.type)),
            'source_type': info.type,
            'category': info.gen3_category,
            'base_power': int(info.base_power),
            'pp': int(info.pp),
            'accuracy': True if info.accuracy is None else int(info.accuracy),
            'priority': int(info.priority),
            'flags': {},
            'implemented': False,
        })
    type_chart = [
        [float(dex.effectiveness(atk, (defn,))) for defn in types_title]
        for atk in types_title
    ]

    dec_meta = {
        'source_commit_label': ENGINE_MECHANICS_REVISION,
        'vocabulary': {
            'species': species_vocab,
            'types': types_vocab,
            'abilities': abilities_vocab,
            'items': items_vocab,
            'moves': moves_vocab,
        },
        'moves': move_rows,
        'type_chart': type_chart,
    }
    set_source.write_declaration(dec_meta, 'sets-24c80eef')
    mechanics_revision.write_declaration(dec_meta, ENGINE_MECHANICS_REVISION)

    labels = {'field', 'stats', 'pokemon:self', 'pokemon:opponent', 'move:recharge'}
    labels |= {'request_kind:' + n for n in ('none', 'wait', 'team_preview', 'force_switch', 'move', 'unknown')}
    labels |= {'weather:' + n for n in ('raindance', 'sunnyday', 'sandstorm', 'hail')}
    labels |= {'volatile:' + n for n in public_active.NAMES if n}
    labels |= {'type:' + t for t in (*types_title, '???')}
    labels |= {'status:' + n for n in ('none', 'slp', 'par', 'brn', 'frz', 'psn', 'tox', 'fnt')}
    for ab in abilities_vocab[1:]:
        labels |= {'ability:' + ab, 'belief:possible_ability:' + ab}
    for it in items_vocab[1:]:
        labels |= {'item:' + it, 'belief:possible_item:' + it}
    for name, info in dex.moves.items():
        labels |= {'move:' + name, 'move_category:' + info.gen3_category, 'move_priority:' + str(info.priority)}
        for def_types in ((), ('Ghost',)):
            eff, _, _ = resolve_move_effect(info, def_types)
            if eff:
                labels.add('move_effect:' + eff)
    labels |= {'species:' + normalize_id(n) for n in compiled_src.species_names if n}
    labels |= {'species:' + normalize_id(n) for n in dex.species}
    for variants in compiled_src.variants:
        for variant in variants:
            for kind, vals in (('ability', (variant.ability,)), ('item', (variant.item,)), ('move', variant.moves)):
                labels |= {'belief:possible_' + kind + ':' + normalize_id(v) for v in vals if v}
    vocab = build_category_vocabulary(sorted(labels))

    base_contract = ActorContract.for_set_source('sets-24c80eef', ENGINE_MECHANICS_REVISION)
    law3_contract = replace(base_contract, set_posterior_law=3)
    cat_law0 = v4_encoder.compile_encoder(
        compiled_src, dex, vocab,
        simulator_revision=ENGINE_MECHANICS_REVISION,
        checkpoint_sha256='1' * 64,
        feature_masks=base_contract.encoder_masks(),
    )
    cat_law3 = v4_encoder.compile_encoder(
        compiled_src, dex, vocab,
        simulator_revision=ENGINE_MECHANICS_REVISION,
        checkpoint_sha256='2' * 64,
        feature_masks=law3_contract.encoder_masks(),
    )

    eng_tables, obs_law0 = mechanics_guard.compile_admitted_tables(
        dec_meta, cat_law0, source=raw_src, declared=ENGINE_MECHANICS_REVISION,
        context='eval_pv_genuine_law0',
    )
    obs_law3 = mechanics_guard.compile_admitted_observation_tables(
        dec_meta, cat_law3, engine_tables=eng_tables, declared=ENGINE_MECHANICS_REVISION,
        context='eval_pv_genuine_law3',
    )

    # Lean MoveTable matching dec_meta's exact moves/types/abilities (combat + entry only) so CPU
    # jax.jit(make_batch) with 100% unpatched engine_device_observation.compile_tables stays well under 16 GiB.
    lean_meta = dict(dec_meta, fixture_lean_move_table=True)
    lean_table = transition.MoveTable(
        power=eng_tables.power,
        type=eng_tables.type,
        physical=eng_tables.physical,
        accuracy=eng_tables.accuracy,
        always_hit=eng_tables.always_hit,
        priority=eng_tables.priority,
        type_num=eng_tables.type_num,
        type_den=eng_tables.type_den,
        struggle=eng_tables.struggle,
        entry=entry.from_metadata(dec_meta),
        combat=combat.from_metadata(dec_meta),
    )
    with mock.patch.object(transition, 'tables_from_metadata', return_value=lean_table):
        lean_eng, lean_law0 = mechanics_guard.compile_admitted_tables(
            lean_meta, cat_law0, source=raw_src, declared=ENGINE_MECHANICS_REVISION,
            context='eval_pv_lean_law0',
        )
    lean_law3 = mechanics_guard.compile_admitted_observation_tables(
        lean_meta, cat_law3, engine_tables=lean_eng, declared=ENGINE_MECHANICS_REVISION,
        context='eval_pv_lean_law3',
    )

    # Real device transfer of genuine admitted tables.
    eng_tables, obs_law0, obs_law3, lean_eng, lean_law0, lean_law3 = jax.device_put(
        (eng_tables, obs_law0, obs_law3, lean_eng, lean_law0, lean_law3),
    )
    idx = NS(
        species={n: i for i, n in enumerate(species_vocab)},
        types={n: i for i, n in enumerate(types_vocab)},
        abilities={n: i for i, n in enumerate(abilities_vocab)},
        items={n: i for i, n in enumerate(items_vocab)},
        moves={n: i for i, n in enumerate(moves_vocab)},
    )
    return eng_tables, obs_law0, obs_law3, lean_eng, lean_law0, lean_law3, idx


def _run_in_child_process(entry_name: str):
    """Run one genuine-table evaluator proof inside a fresh Python child process so XLA CPU compile
    memory and VMAs are reclaimed per case and never stack onto the parent process's compilations."""
    code = (
        f'import tests.test_gpu_engine_v2_engine_evaluation_player_view as m; '
        f'getattr(m, {entry_name!r})()'
    )
    proc = subprocess.run(
        [sys.executable, '-B', '-c', code],
        capture_output=True,
        text=True,
        timeout=600,
    )
    if proc.returncode != 0:
        raise AssertionError(
            f'child {entry_name} exited {proc.returncode}\n'
            f'--- stdout ---\n{proc.stdout[-4000:]}\n'
            f'--- stderr ---\n{proc.stderr[-4000:]}'
        )


def _build_genuine_battle_state(batch_size: int, idx, *, seed: int = 131):
    """Build a BattleState using genuine December vocabulary indices (Snorlax+Blissey vs Dugtrio+Skarmory)."""
    import jax.numpy as jnp
    from gpu_engine.state import empty_state

    st = empty_state(batch_size, seed=seed)
    shape = (batch_size, 2, 6)
    species = np.zeros(shape, dtype=np.int32)
    species[:, 0, 0] = idx.species['snorlax']
    species[:, 0, 1] = idx.species['blissey']
    species[:, 1, 0] = idx.species['dugtrio']
    species[:, 1, 1] = idx.species['skarmory']

    types = np.zeros((batch_size, 2, 6, 2), dtype=np.int32)
    types[:, 0, :2, 0] = idx.types['normal']
    types[:, 1, 0, 0] = idx.types['ground']
    types[:, 1, 1, 0] = idx.types['steel']
    types[:, 1, 1, 1] = idx.types['flying']

    abilities = np.zeros(shape, dtype=np.int32)
    abilities[:, 0, 0] = idx.abilities['immunity']
    abilities[:, 0, 1] = idx.abilities['naturalcure']
    abilities[:, 1, 0] = idx.abilities['arenatrap']
    abilities[:, 1, 1] = idx.abilities['keeneye']

    items = np.zeros(shape, dtype=np.int32)
    items[:, :, :2] = idx.items['leftovers']

    moves = np.zeros((batch_size, 2, 6, 4), dtype=np.int32)
    # Slot 0: earthquake (100 bp, Ground); Slot 1: splash (0 bp); Slot 2: bodyslam (85 bp); Slot 3: quickattack (40 bp)
    moves[:, :, :2, 0] = idx.moves['earthquake']
    moves[:, :, :2, 1] = idx.moves['splash']
    moves[:, :, :2, 2] = idx.moves['bodyslam']
    moves[:, :, :2, 3] = idx.moves['quickattack']

    pp = np.zeros((batch_size, 2, 6, 4), dtype=np.int32)
    pp[:, :, :2, :] = 16

    hp = np.zeros(shape, dtype=np.int32)
    hp[:, :, :2] = 300
    max_hp = np.full(shape, 300, dtype=np.int32)
    # Give Snorlax high Attack (260) and Dugtrio low Def (60) so earthquake KOs 120-HP Dugtrio in one hit.
    stats = np.full((batch_size, 2, 6, 6), 100, dtype=np.int32)
    stats[:, :, :, 0] = 300
    stats[:, 0, :, 1] = 260
    stats[:, 1, 0, 2] = 60

    return st._replace(
        species=jnp.asarray(species),
        level=jnp.full(shape, 80, jnp.int32),
        gender=jnp.ones(shape, jnp.int32),
        hp=jnp.asarray(hp),
        max_hp=jnp.asarray(max_hp),
        stats=jnp.asarray(stats),
        types=jnp.asarray(types),
        ability=jnp.asarray(abilities),
        base_ability=jnp.asarray(abilities),
        item=jnp.asarray(items),
        moves=jnp.asarray(moves),
        pp=jnp.asarray(pp),
        done=jnp.zeros(batch_size, bool),
    )


def _admit_tables(engine_table, *, distinct_opponent: bool = False, tag: int = 1):
    from gpu_engine import engine_device_observation as encoder, mechanics_guard, transition
    from gpu_engine.mechanics_pin import ENGINE_MECHANICS_REVISION
    from pokezero import mechanics_revision, set_source
    from test_engine_mechanics_guard import _real_december_sources

    dec_meta = {'source_commit_label': ENGINE_MECHANICS_REVISION, 'fixture_tag': tag}
    set_source.write_declaration(dec_meta, 'sets-24c80eef')
    mechanics_revision.write_declaration(dec_meta, ENGINE_MECHANICS_REVISION)
    _, compiled_src = _real_december_sources()
    dec_cat = NS(source=compiled_src, masks=NS(switch_legality='request'))
    cand_obs = _ObsTables(belief=None, features=_Features('request'))
    opp_obs = _ObsTables(belief=None, features=_Features('request'))
    with (mock.patch.object(transition, 'tables_from_metadata', return_value=engine_table),
          mock.patch.object(encoder, 'compile_tables', return_value=cand_obs)):
        eng, cand = mechanics_guard.compile_admitted_tables(
            dec_meta, dec_cat, declared=ENGINE_MECHANICS_REVISION, context=f'eval_pv:{tag}')
    if not distinct_opponent:
        return eng, cand, None
    with mock.patch.object(encoder, 'compile_tables', return_value=opp_obs):
        opp = mechanics_guard.compile_admitted_observation_tables(
            dec_meta, dec_cat, engine_tables=eng, declared=ENGINE_MECHANICS_REVISION, context=f'eval_pv_opp:{tag}')
    return eng, cand, opp


def _encode_with_legal(state, view, tables, *, observer_sides, legal_action_mask):
    """Lightweight deterministic observation encoder for fast synthetic wrapper-control tests."""
    import jax.numpy as jnp
    from gpu_engine import engine_device_observation as encoder

    b = len(observer_sides)
    rows = jnp.arange(b)
    foe = 1 - observer_sides
    num = jnp.zeros((b, 29, 132), jnp.float32)
    num = num.at[:, 0, 0].set(state.turn.astype(jnp.float32))
    num = num.at[:, 0, 1].set(state.hp[rows, observer_sides, state.active[rows, observer_sides]].astype(jnp.float32))
    num = num.at[:, 0, 2].set(state.hp[rows, foe, state.active[rows, foe]].astype(jnp.float32))
    num = num.at[:, 0, 3].set(observer_sides.astype(jnp.float32))
    num = num.at[:, 1, :9].set(legal_action_mask.astype(jnp.float32))
    cat = jnp.zeros((b, 29, 41), jnp.int32)
    cat = cat.at[:, 0, 0].set(state.species[rows, observer_sides, state.active[rows, observer_sides]])
    cat = cat.at[:, 0, 1].set(state.species[rows, foe, state.active[rows, foe]])
    return encoder.Observation(
        num, cat, jnp.zeros((b, 29), jnp.int32), jnp.ones((b, 29), bool),
        legal_action_mask,
        jnp.broadcast_to(jnp.array([1, 2, 3, 4, 5], jnp.int32), (b, 5)),
        jnp.zeros(b, jnp.int32),
        jnp.zeros(len(encoder.ERROR_KINDS), jnp.int32),
        jnp.broadcast_to(jnp.arange(4, dtype=jnp.int32), (b, 4)),
    )


def _actor_inputs_passthru(observation):
    return {
        'numeric_features': observation.numeric_features,
        'categorical_ids': observation.categorical_ids,
        'legal_action_mask': observation.legal_action_mask,
    }


def _map_actions_identity(observation, state, owners, actions):
    return actions


def _legal_sensitive_forward(params, inputs, config, *, compute_dtype='float32'):
    """Deterministic greedy policy whose argmax over moves CHANGES when LEGAL[switch] changes.

    - When switch lane 4 is legal in LEGAL: logits = [move0=2.0, move1=1.0, move2=-1.0, move3=0.0, switch4=5.0, ...].
      A retained-logit mask of switch4 would fall back to move 0 (tackle, logit 2.0).
    - When switch lane 4 is masked in LEGAL (retry tick): forward sees changed LEGAL and outputs
      logits = [move0=1.0, move1=1.0, move2=6.0, move3=0.0, switch4=-5.0, ...] -> selects move 2 (quickattack, KO!).
    """
    import jax.numpy as jnp

    legal = inputs['legal_action_mask']
    switch_legal = legal[:, 4]
    b = legal.shape[0]
    when_switch_legal = jnp.broadcast_to(
        jnp.array([2.0, 1.0, -1.0, 0.0, 5.0, -5.0, -5.0, -5.0, -5.0], jnp.float32), (b, 9))
    when_switch_masked = jnp.broadcast_to(
        jnp.array([1.0, 1.0, 6.0, 0.0, -5.0, -5.0, -5.0, -5.0, -5.0], jnp.float32), (b, 9))
    logits = jnp.where(switch_legal[:, None], when_switch_legal, when_switch_masked)
    return NS(policy_logits=logits, value=jnp.zeros(b, jnp.float32), valid=jnp.ones(b, bool))


def _real_actor_legal_sensitive_forward(params, inputs, config, *, compute_dtype='float32'):
    """Deterministic substitute forward reading ONLY the genuine production actor_inputs numeric LEGAL column
    (engine_device_observation.py:426-431, 444, 610-614; no fabricated legal_action_mask key).

    - Production action tokens occupy tokens 13..21 (moves 13..16, switches 17..21).
    - When switch token 17 has NUMERIC_LEGAL > 0.5: picks action 4 (switch lane 0); runner-up is move 1 (splash, +2.0).
    - When switch token 17 has NUMERIC_LEGAL <= 0.5 (retry tick): picks contrasting move 0 (earthquake, +6.0).
    """
    import jax.numpy as jnp
    from pokezero import showdown

    assert 'legal_action_mask' not in inputs
    legal_col = showdown.v4_numeric_index(showdown.NUMERIC_LEGAL)
    switch0_legal = inputs['numeric_features'][:, 0, 17, legal_col] > 0.5
    b = switch0_legal.shape[0]
    when_switch_legal = jnp.broadcast_to(
        jnp.array([-1.0, 2.0, 0.0, 0.0, 5.0, -5.0, -5.0, -5.0, -5.0], jnp.float32), (b, 9))
    when_switch_masked = jnp.broadcast_to(
        jnp.array([6.0, 1.0, 0.0, 0.0, -5.0, -5.0, -5.0, -5.0, -5.0], jnp.float32), (b, 9))
    logits = jnp.where(switch0_legal[:, None], when_switch_legal, when_switch_masked)
    return NS(policy_logits=logits, value=jnp.zeros(b, jnp.float32), valid=jnp.ones(b, bool))


def _child_admitted_distinct_law0_and_law3_folds():
    """Child-process entry: genuinely distinct admitted law-0 vs law-3 December folds across refusal."""
    import jax
    import jax.numpy as jnp
    from gpu_engine import request_view, transition, v2_engine_evaluation_device as device

    eng, obs_law0, obs_law3, lean_eng, lean_law0, lean_law3, idx = _build_genuine_december_admitted_world()
    assert obs_law0.belief is not obs_law3.belief
    assert obs_law0.belief.law is None
    assert int(obs_law3.belief.law) == 3
    assert obs_law3.belief.law_strike is not None

    raw_state = _build_genuine_battle_state(2, idx, seed=137)
    sp = np.asarray(raw_state.species).copy()
    ty = np.asarray(raw_state.types).copy()
    ab = np.asarray(raw_state.ability).copy()
    hp = np.asarray(raw_state.hp).copy()
    st_arr = np.asarray(raw_state.stats).copy()
    sp[0, 0, 0], sp[0, 0, 1] = idx.species['dugtrio'], idx.species['skarmory']
    sp[0, 1, 0], sp[0, 1, 1] = idx.species['snorlax'], idx.species['blissey']
    ty[0, 0, 0, 0] = idx.types['ground']
    ty[0, 1, :2, 0] = idx.types['normal']
    ab[0, 0, 0], ab[0, 1, 0] = idx.abilities['arenatrap'], idx.abilities['immunity']
    hp[0, 0, 0], hp[0, 0, 1] = 120, 0
    hp[0, 1, 0], hp[0, 1, 1] = 300, 300
    st_arr[0, 0, 0, 2], st_arr[0, 1, :, 1] = 60, 260
    hp[1, 1, 0], hp[1, 1, 1] = 120, 0
    hp[1, 0, 0], hp[1, 0, 1] = 300, 300
    raw_state = raw_state._replace(
        species=jnp.asarray(sp), types=jnp.asarray(ty), ability=jnp.asarray(ab),
        base_ability=jnp.asarray(ab), hp=jnp.asarray(hp), stats=jnp.asarray(st_arr),
    )

    def cand_splash_forward(params, inputs, config, *, compute_dtype='float32'):
        b = inputs['numeric_features'].shape[0]
        logits = jnp.broadcast_to(
            jnp.array([-5.0, 5.0, -5.0, -5.0, -5.0, -5.0, -5.0, -5.0, -5.0], jnp.float32), (b, 9))
        return NS(policy_logits=logits, value=jnp.zeros(b, jnp.float32), valid=jnp.ones(b, bool))

    def real_law3_anchor(params, state, public, sides, legal, seeds, requests):
        obs = device._observe(state, public, sides, legal, obs_law3)
        out = _real_actor_legal_sensitive_forward(params, device.encoder.actor_inputs(obs), None)
        act, valid = device._choose(out, obs)
        return device.encoder.map_actions(obs, state, sides, act), valid

    real_step = device.transition.step_with_public
    captured = []

    def recording_step(before, actions, engine, public, *, belief_tables, chance_inputs):
        captured.append((
            jax.tree.map(np.asarray, before),
            jax.tree.map(np.asarray, public),
            belief_tables,
            np.asarray(actions).tolist(),
        ))
        return real_step(before, actions, engine, public, belief_tables=belief_tables, chance_inputs=chance_inputs)

    # 1. 100% unpatched full 25-sub-table eager trace verifying distinguishable admitted law-0 vs law-3 carries,
    # REAL _observe(obs_law3) -> actor_inputs -> map_actions, and bit-identical restoration of state + BOTH carries!
    with (jax.disable_jit(),
          mock.patch.object(device.transition, 'step_with_public', side_effect=recording_step),
          mock.patch.object(device.v5_model, 'forward', cand_splash_forward)):
        play_eager = device.make_batch(eng, obs_law0, None, real_law3_anchor,
                                       max_requests=2, opponent_tables=obs_law3)
        st_e, win_e, req_e = play_eager(
            raw_state, jnp.array([0, 1], jnp.int32), jnp.array([11, 12], jnp.uint32),
            jnp.array([True, True], bool), None, None,
        )

    np.testing.assert_array_equal(np.asarray(st_e), [device.COMPLETE, device.COMPLETE])
    np.testing.assert_array_equal(np.asarray(win_e), [1, 0])
    np.testing.assert_array_equal(np.asarray(req_e), [2, 2])
    assert len(captured) == 4
    assert captured[0][2] is obs_law0.belief
    assert captured[1][2] is obs_law3.belief
    assert captured[2][2] is obs_law0.belief
    assert captured[3][2] is obs_law3.belief
    treedef_law0 = jax.tree.structure(captured[0][1])
    treedef_law3 = jax.tree.structure(captured[1][1])
    assert treedef_law0 != treedef_law3, 'admitted law-0 and law-3 public carries must be distinguishable'
    assert bool(captured[0][0].done.all())
    assert not bool(captured[2][0].done.any())
    for name in captured[0][0]._fields:
        if name != 'done':
            np.testing.assert_array_equal(getattr(captured[0][0], name), getattr(captured[2][0], name),
                                          err_msg=f'state.{name} mutated across refusal tick')
    for l0, l1 in zip(jax.tree.leaves(captured[0][1]), jax.tree.leaves(captured[2][1])):
        np.testing.assert_array_equal(l0, l1)
    for l0, l1 in zip(jax.tree.leaves(captured[1][1]), jax.tree.leaves(captured[3][1])):
        np.testing.assert_array_equal(l0, l1)

    # 2. Compiled jax.jit(device._observe) + jax.jit(encoder.map_actions) on 100% unpatched genuine obs_law0 & obs_law3
    st0, pub0 = transition.initialize_with_public(raw_state, eng, belief_tables=obs_law0.belief)
    _, pub3 = transition.initialize_with_public(raw_state, eng, belief_tables=obs_law3.belief)
    req_mask = request_view.request_mask(st0, eng)
    jit_obs0 = jax.jit(lambda s, p, o, m: device._observe(s, p, o, m, obs_law0))
    jit_obs3 = jax.jit(lambda s, p, o, m: device._observe(s, p, o, m, obs_law3))
    o0 = jit_obs0(st0, pub0, jnp.array([0, 1], jnp.int32), req_mask)
    o3 = jit_obs3(st0, pub3, jnp.array([1, 0], jnp.int32), req_mask)
    np.testing.assert_array_equal(np.asarray(o0.error), [0, 0])
    np.testing.assert_array_equal(np.asarray(o3.error), [0, 0])
    mapped = jax.jit(device.encoder.map_actions)(o3, st0, jnp.array([1, 0], jnp.int32), jnp.array([4, 4], jnp.int32))
    np.testing.assert_array_equal(np.asarray(mapped), [4, 4])

    # 3. Compiled jax.jit(device.make_batch) with 100% unpatched engine_device_observation.compile_tables
    # (lean_law0 & lean_law3, zero guard or encoder bypass) + lean MoveTable (combat+entry) staying well below 16 GiB!
    def legal_switch_then_ko_opp(params, state, public, sides, legal, seeds, requests):
        rows = jnp.arange(len(sides))
        sw_ok = legal[rows, sides, 4]
        return jnp.where(sw_ok, jnp.int32(4), jnp.int32(0)), jnp.ones(len(sides), bool)

    with mock.patch.object(device.v5_model, 'forward', cand_splash_forward):
        play = device.make_batch(lean_eng, lean_law0, None, legal_switch_then_ko_opp,
                                 max_requests=2, opponent_tables=lean_law3)
        status, winner, requests = play(
            raw_state, jnp.array([0, 1], jnp.int32), jnp.array([11, 12], jnp.uint32),
            jnp.array([True, True], bool), None, None,
        )

    np.testing.assert_array_equal(np.asarray(status), [device.COMPLETE, device.COMPLETE])
    np.testing.assert_array_equal(np.asarray(winner), [1, 0])
    np.testing.assert_array_equal(np.asarray(requests), [2, 2])


def _child_scenario_22_real_production_encoder():
    """Child-process entry: Scenario 22 through genuine admitted December tables + real encoder & action mapping."""
    import jax
    import jax.numpy as jnp
    from gpu_engine import request_view, transition, v2_engine_evaluation_device as device
    from pokezero import showdown

    eng, obs_law0, _, lean_eng, lean_law0, _, idx = _build_genuine_december_admitted_world()
    raw_state = _build_genuine_battle_state(2, idx, seed=149)
    raw_state = raw_state._replace(
        ability=raw_state.ability.at[0, 1, 0].set(idx.abilities['arenatrap']).at[1, 1, 0].set(idx.abilities['sandveil']),
        base_ability=raw_state.base_ability.at[0, 1, 0].set(idx.abilities['arenatrap']).at[1, 1, 0].set(idx.abilities['sandveil']),
        hp=raw_state.hp.at[:, 1, 0].set(120).at[:, 1, 1].set(0),
    )

    # 1. Compiled jax.jit(device._observe) + real encoder.actor_inputs + compiled jax.jit(encoder.map_actions)
    # on 100% unpatched genuine December tables (eng, obs_law0)!
    state0, public0 = transition.initialize_with_public(raw_state, eng, belief_tables=obs_law0.belief)
    owners = jnp.array([0, 0], jnp.int32)
    req_mask = request_view.request_mask(state0, eng)
    jit_obs = jax.jit(lambda s, p, o, m: device._observe(s, p, o, m, obs_law0))
    obs0 = jit_obs(state0, public0, owners, req_mask)
    actor_in0 = device.encoder.actor_inputs(obs0)

    np.testing.assert_array_equal(np.asarray(obs0.error), [0, 0])
    assert 'legal_action_mask' not in actor_in0
    legal_col = showdown.v4_numeric_index(showdown.NUMERIC_LEGAL)
    np.testing.assert_array_equal(np.asarray(actor_in0['numeric_features'][:, 0, 17, legal_col]), [1.0, 1.0])
    for name, val in obs0._asdict().items():
        if val is None or name == 'error_counts':
            continue
        arr = np.asarray(val)
        np.testing.assert_array_equal(arr[0], arr[1], err_msg=f'Observation.{name} leaked hidden ability')
    for key, val in actor_in0.items():
        arr = np.asarray(val)
        np.testing.assert_array_equal(arr[0], arr[1], err_msg=f'actor_inputs[{key!r}] leaked hidden ability')

    mapped0 = jax.jit(device.encoder.map_actions)(obs0, state0, owners, jnp.array([4, 4], jnp.int32))
    np.testing.assert_array_equal(np.asarray(mapped0), [4, 4])

    retry_mask = request_view.shown_mask(state0, eng, jnp.array([[True, False], [False, False]], bool))
    obs_retry = jit_obs(state0, public0, owners, retry_mask)
    actor_in_retry = device.encoder.actor_inputs(obs_retry)
    np.testing.assert_array_equal(np.asarray(obs_retry.error), [0, 0])
    np.testing.assert_array_equal(np.asarray(actor_in_retry['numeric_features'][:, 0, 17, legal_col]), [0.0, 1.0])

    def splash_opp(params, state, public, sides, legal, seeds, requests):
        return jnp.full(len(sides), 1, jnp.int32), jnp.ones(len(sides), bool)

    # 2. 100% unpatched full 25-sub-table eager make_batch end-to-end execution
    with (jax.disable_jit(),
          mock.patch.object(device.v5_model, 'forward', _real_actor_legal_sensitive_forward)):
        play_full_eager = device.make_batch(eng, obs_law0, None, splash_opp, max_requests=2)
        st_e, win_e, req_e = play_full_eager(
            raw_state, owners, jnp.array([1, 1], jnp.uint32),
            jnp.array([True, True], bool), None, None,
        )
    np.testing.assert_array_equal(np.asarray(st_e), [device.COMPLETE, device.CAPPED])
    np.testing.assert_array_equal(np.asarray(win_e), [0, -1])
    np.testing.assert_array_equal(np.asarray(req_e), [2, 2])

    # 3. Compiled jax.jit(device.make_batch) with 100% unpatched engine_device_observation.compile_tables
    # (REAL _observe, REAL encode, REAL actor_inputs, REAL map_actions, REAL require_admitted_tables) + lean MoveTable!
    with mock.patch.object(device.v5_model, 'forward', _real_actor_legal_sensitive_forward):
        play = device.make_batch(lean_eng, lean_law0, None, splash_opp, max_requests=2)
        status, winner, requests = play(
            raw_state, owners, jnp.array([1, 1], jnp.uint32),
            jnp.array([True, True], bool), None, None,
        )

    np.testing.assert_array_equal(np.asarray(status), [device.COMPLETE, device.CAPPED])
    np.testing.assert_array_equal(np.asarray(winner), [0, -1])
    np.testing.assert_array_equal(np.asarray(requests), [2, 2])


class CompiledEvaluatorPlayerViewTests(unittest.TestCase):
    """Real jax.jit compiled evaluator proofs for hidden-trap refusal, explicit hold, cap, folds, and guards."""

    def test_compiled_evaluator_arena_trap_and_magnet_pull_changed_legal_contrasting_logits_both_seats(self):
        """Scenarios 1, 2, 15: real jax.jit round trip for Arena Trap and Magnet Pull in both physical orientations.

        Proves:
        - Refusal tick does not advance battle state or public carries and increments requests by 1.
        - Retry tick runs a real second forward seeing changed LEGAL (switch masked) and chooses
          move 2 (lethal quickattack, ending the battle on tick 1 -> requests=2, winner=candidate),
          which retained-logit masking of tick 0's logits would NOT have chosen (runner-up was move 0, non-lethal).
        """
        import jax.numpy as jnp
        from gpu_engine import v2_engine_evaluation_device as device

        for scenario, setup in (
            ('arena_trap', lambda st, ids: st._replace(
                ability=st.ability.at[0, 1, 0].set(ids.ARENA_TRAP).at[1, 0, 0].set(ids.ARENA_TRAP),
                hp=st.hp.at[0, 1, 0].set(100).at[0, 1, 1].set(0).at[1, 0, 0].set(100).at[1, 0, 1].set(0),
            )),
            ('magnet_pull', lambda st, ids: st._replace(
                types=st.types.at[0, 0, 0, 0].set(ids.STEEL).at[1, 1, 0, 0].set(ids.STEEL),
                ability=st.ability.at[0, 1, 0].set(ids.MAGNET_PULL).at[1, 0, 0].set(ids.MAGNET_PULL),
                hp=st.hp.at[0, 1, 0].set(100).at[0, 1, 1].set(0).at[1, 0, 0].set(100).at[1, 0, 1].set(0),
            )),
        ):
            with self.subTest(scenario=scenario):
                raw_state, engine_table, init_public, ids = _build_trap_world(2, seed=41)
                raw_state = setup(raw_state, ids)
                eng, cand, _ = _admit_tables(engine_table, tag=100 + (0 if scenario == 'arena_trap' else 1))

                def splash_opponent(params, state, public, sides, legal, seeds, requests):
                    return jnp.full(len(sides), 3, jnp.int32), jnp.ones(len(sides), bool)

                with (mock.patch.object(device.transition, 'initialize_with_public',
                                        side_effect=lambda raw, e, *, belief_tables: (raw, init_public)),
                      mock.patch.object(device.encoder, 'encode', _encode_with_legal),
                      mock.patch.object(device.encoder, 'actor_inputs', _actor_inputs_passthru),
                      mock.patch.object(device.encoder, 'map_actions', _map_actions_identity),
                      mock.patch.object(device.v5_model, 'forward', _legal_sensitive_forward)):
                    play = device.make_batch(eng, cand, None, splash_opponent, max_requests=2)
                    seats = jnp.array([0, 1], jnp.int32)
                    seeds = jnp.array([7, 8], jnp.uint32)
                    enabled = jnp.array([True, True], bool)
                    status, winner, requests = play(raw_state, seats, seeds, enabled, None, None)

                np.testing.assert_array_equal(np.asarray(status), [device.COMPLETE, device.COMPLETE])
                np.testing.assert_array_equal(np.asarray(winner), [0, 1])
                np.testing.assert_array_equal(np.asarray(requests), [2, 2])

    def test_admitted_distinct_law0_and_law3_folds_restored_bit_identically_across_refusal(self):
        """Scenario 15 + Guard/Scoring distinct-fold proofs (isolated in fresh child process):
        1. 100% unpatched genuine December full 25-sub-table eager make_batch with law-off vs set_posterior_law=3
           admitted tables and real _observe/encode/actor_inputs/map_actions/step_with_public; verifies
           distinguishable carry treedefs & bit-identical restoration of state + BOTH carries across refusal.
        2. Compiled jax.jit(device._observe) and jax.jit(encoder.map_actions) on 100% unpatched obs_law0 & obs_law3.
        3. Compiled jax.jit(device.make_batch) with 100% unpatched engine_device_observation.compile_tables
           (lean_law0 & lean_law3, zero guard/encoder bypass) + lean MoveTable (combat+entry) staying <16 GiB.
        """
        _run_in_child_process('_child_admitted_distinct_law0_and_law3_folds')

    def test_simultaneous_dugtrio_mirror_refusal_retries_together_without_hold(self):
        """Scenario 9: Dugtrio vs Dugtrio with living benches on BOTH sides and BOTH candidate orientations.

        Explicitly proves:
        - At request 0, shown mask S[..., 4] == True AND execution mask E[..., 4] == False for BOTH physical seats.
        - Both initial physical dispatches are switch lane 4 ([[4, 4], [4, 4]]); tick 0 freezes state & public carry.
        - Neither seat is held; BOTH retry on tick 1 seeing LEGAL[4] == False and execute their new non-switch moves.
        - Clean two-request capped trace (winner=-1, requests=2) in both orientations, eagerly traced and compiled!
        """
        import jax
        import jax.numpy as jnp
        from gpu_engine import request_view, transition, v2_engine_evaluation_device as device

        raw_state, engine_table, init_public, ids = _build_trap_world(2, seed=61)
        # BOTH sides have Arena Trap AND BOTH sides keep living bench slot 1 (hp=300 on slots 0 and 1)!
        raw_state = raw_state._replace(
            ability=raw_state.ability.at[:, 0, 0].set(ids.ARENA_TRAP).at[:, 1, 0].set(ids.ARENA_TRAP),
        )
        # Explicit initial precondition: S[..., 4] == True and E[..., 4] == False for BOTH physical seats in BOTH lanes!
        init_shown = np.asarray(request_view.shown_mask(raw_state, engine_table, jnp.zeros((2, 2), bool)))
        init_exec = np.asarray(transition.action_mask(raw_state, engine_table))
        for lane in (0, 1):
            for seat in (0, 1):
                self.assertTrue(bool(init_shown[lane, seat, 4]), f'lane {lane} seat {seat} S[...,4] must be True')
                self.assertFalse(bool(init_exec[lane, seat, 4]), f'lane {lane} seat {seat} E[...,4] must be False')

        eng, cand, _ = _admit_tables(engine_table, tag=300)

        # Candidate chooses switch 4 when LEGAL[4]==True, else move 2 (quickattack);
        # Opponent chooses switch 4 when LEGAL[4]==True, else move 1 (bodyslam).
        def foe_switch_then_bodyslam(params, state, public, sides, legal, seeds, requests):
            rows = jnp.arange(len(sides))
            sw_ok = legal[rows, sides, 4]
            return jnp.where(sw_ok, jnp.int32(4), jnp.int32(1)), jnp.ones(len(sides), bool)

        real_step = device.transition.step_with_public
        calls = []

        def recording_step(before, actions, engine, public, *, belief_tables, chance_inputs):
            out = real_step(before, actions, engine, public, belief_tables=belief_tables, chance_inputs=chance_inputs)
            calls.append((
                jax.tree.map(np.asarray, before),
                np.asarray(actions).tolist(),
                jax.tree.map(np.asarray, public),
                jax.tree.map(np.asarray, out.step.state),
            ))
            return out

        seats = jnp.array([0, 1], jnp.int32)
        with (jax.disable_jit(),
              mock.patch.object(device.transition, 'initialize_with_public',
                                side_effect=lambda raw, e, *, belief_tables: (raw, init_public)),
              mock.patch.object(device.transition, 'step_with_public', side_effect=recording_step),
              mock.patch.object(device.encoder, 'encode', _encode_with_legal),
              mock.patch.object(device.encoder, 'actor_inputs', _actor_inputs_passthru),
              mock.patch.object(device.encoder, 'map_actions', _map_actions_identity),
              mock.patch.object(device.v5_model, 'forward', _legal_sensitive_forward)):
            play_eager = device.make_batch(eng, cand, None, foe_switch_then_bodyslam, max_requests=2)
            play_eager(raw_state, seats, jnp.array([1, 2], jnp.uint32), jnp.array([True, True], bool), None, None)

        self.assertEqual(len(calls), 2)
        # Tick 0: BOTH initial physical dispatches are switch lane 4 in BOTH lanes; both lanes frozen!
        self.assertTrue(bool(calls[0][0].done.all()))
        self.assertEqual(calls[0][1], [[4, 4], [4, 4]])
        # Tick 1: neither seat held; state & public carry bit-identical to tick 0; BOTH retry with new non-switch moves!
        self.assertFalse(bool(calls[1][0].done.any()))
        self.assertEqual(calls[1][1], [[2, 1], [1, 2]])
        for name in calls[0][0]._fields:
            if name != 'done':
                np.testing.assert_array_equal(getattr(calls[0][0], name), getattr(calls[1][0], name))
        for l0, l1 in zip(jax.tree.leaves(calls[0][2]), jax.tree.leaves(calls[1][2])):
            np.testing.assert_array_equal(l0, l1)
        # Retry advanced the battle turn 0 -> 1 and both actives took damage (hp < 300) without switching active slot!
        np.testing.assert_array_equal(calls[1][3].turn, [1, 1])
        np.testing.assert_array_equal(calls[1][3].active, [[0, 0], [0, 0]])
        self.assertTrue(bool((calls[1][3].hp[:, :, 0] < 300).all()))

        # Compiled jax.jit verification across both orientations
        with (mock.patch.object(device.transition, 'initialize_with_public',
                                side_effect=lambda raw, e, *, belief_tables: (raw, init_public)),
              mock.patch.object(device.encoder, 'encode', _encode_with_legal),
              mock.patch.object(device.encoder, 'actor_inputs', _actor_inputs_passthru),
              mock.patch.object(device.encoder, 'map_actions', _map_actions_identity),
              mock.patch.object(device.v5_model, 'forward', _legal_sensitive_forward)):
            play = device.make_batch(eng, cand, None, foe_switch_then_bodyslam, max_requests=2)
            status, winner, requests = play(raw_state, seats, jnp.array([1, 2], jnp.uint32),
                                            jnp.array([True, True], bool), None, None)

        np.testing.assert_array_equal(np.asarray(status), [device.CAPPED, device.CAPPED])
        np.testing.assert_array_equal(np.asarray(winner), [-1, -1])
        np.testing.assert_array_equal(np.asarray(requests), [2, 2])

    def test_scenario_17_held_dispatch_wins_over_discarded_callback_and_real_max_damage_tie(self):
        """Scenario 17 (held-dispatch semantics):
        (A) Held physical dispatch wins over a deliberately different (and invalid!) discarded callback on retry.
        (B) Real v2_engine_eval_max_damage tie where request=0 and request=1 pick different moves: the request=0
            choice is held and executed on tick 1 (request=1), NOT request=1's choice.
        (C) Mutual-trap asymmetric variant: BOTH sides have Arena Trap and living benches; candidate attempts switch 4
            on tick 0 while foe plays an accepted move; on tick 1 foe's discarded callback attempts the OTHER switch 4
            (which is legal in foe's LEGAL mask), yet held move executes with zero second refusal in both orientations.
        """
        import jax
        import jax.numpy as jnp
        from gpu_engine import v2_engine_eval_max_damage as max_damage, v2_engine_evaluation_device as device

        # --- Subtest A: deterministic held dispatch vs deliberately different + invalid discarded callback ---
        raw_state, engine_table, init_public, ids = _build_trap_world(2, seed=71)
        raw_state = raw_state._replace(
            ability=raw_state.ability.at[0, 1, 0].set(ids.ARENA_TRAP).at[1, 0, 0].set(ids.ARENA_TRAP),
            hp=raw_state.hp.at[0, 0, :2].set(100).at[1, 1, :2].set(100),
        )
        eng, cand, _ = _admit_tables(engine_table, tag=400)

        def cand_switch_then_splash(params, inputs, config, *, compute_dtype='float32'):
            legal = inputs['legal_action_mask']
            b = legal.shape[0]
            sw = jnp.broadcast_to(jnp.array([-5., -5., -5., 0., 5., -5., -5., -5., -5.], jnp.float32), (b, 9))
            sp = jnp.broadcast_to(jnp.array([-5., -5., -5., 5., -5., -5., -5., -5., -5.], jnp.float32), (b, 9))
            logits = jnp.where(legal[:, 4:5], sw, sp)
            return NS(policy_logits=logits, value=jnp.zeros(b, jnp.float32), valid=jnp.ones(b, bool))

        def changing_opponent(params, state, public, sides, legal, seeds, requests):
            is_retry = requests == 1
            act = jnp.where(is_retry, jnp.int32(3), jnp.int32(2))
            valid = jnp.where(is_retry, False, True)
            return act, valid

        with (mock.patch.object(device.transition, 'initialize_with_public',
                                side_effect=lambda raw, e, *, belief_tables: (raw, init_public)),
              mock.patch.object(device.encoder, 'encode', _encode_with_legal),
              mock.patch.object(device.encoder, 'actor_inputs', _actor_inputs_passthru),
              mock.patch.object(device.encoder, 'map_actions', _map_actions_identity),
              mock.patch.object(device.v5_model, 'forward', cand_switch_then_splash)):
            play = device.make_batch(eng, cand, None, changing_opponent, max_requests=4)
            seats = jnp.array([0, 1], jnp.int32)
            status, winner, requests = play(raw_state, seats, jnp.array([3, 4], jnp.uint32),
                                            jnp.array([True, True], bool), None, None)

        np.testing.assert_array_equal(np.asarray(status), [device.COMPLETE, device.COMPLETE])
        np.testing.assert_array_equal(np.asarray(winner), [1, 0])
        np.testing.assert_array_equal(np.asarray(requests), [4, 4])

        # --- Subtest B: genuine real v2_engine_eval_max_damage tie whose request=0 and request=1 choose differently ---
        raw_md, table_md, pub_md, ids = _build_trap_world(1, seed=73)
        md_tables = max_damage.Tables(
            power=jnp.array([0, 40, 40, 0, 0, 50], jnp.int32),
            accuracy=jnp.full(6, 100, jnp.int32),
            priority=jnp.zeros(6, jnp.int32),
            recoil=jnp.zeros(6, bool),
            selfdestruct=jnp.zeros(6, bool),
            stab_twice=jnp.full((6, 13), 2, jnp.int32),
            effectiveness_fourfold=jnp.full((6, 13), 4, jnp.int32),
        )
        chosen_seed = None
        req0_move = None
        for cand_seed in range(1, 200):
            k0 = jax.random.fold_in(jax.random.fold_in(jax.random.PRNGKey(cand_seed), 1), 0)
            k1 = jax.random.fold_in(jax.random.fold_in(jax.random.PRNGKey(cand_seed), 1), 1)
            mask2 = jnp.array([0., 0., -jnp.inf, -jnp.inf, -jnp.inf, -jnp.inf, -jnp.inf, -jnp.inf, -jnp.inf])
            a0 = int(jax.random.categorical(k0, mask2))
            a1 = int(jax.random.categorical(k1, mask2))
            if a0 != a1:
                chosen_seed, req0_move = cand_seed, a0
                break
        self.assertIsNotNone(chosen_seed)
        lethal_id = req0_move + 1
        weak_id = (1 - req0_move) + 1
        table_md = table_md._replace(power=table_md.power.at[lethal_id].set(200).at[weak_id].set(10))
        raw_md = raw_md._replace(
            ability=raw_md.ability.at[0, 1, 0].set(ids.ARENA_TRAP),
            hp=raw_md.hp.at[0, 0, :2].set(100),
            pp=raw_md.pp.at[0, 1, 0, 2:].set(0),
        )
        eng_md, cand_md, _ = _admit_tables(table_md, tag=401)
        md_opponent = max_damage.opponent(md_tables, eng_md.struggle)

        real_step = device.transition.step_with_public
        md_calls = []

        def record_md_step(before, actions, engine, public, *, belief_tables, chance_inputs):
            out = real_step(before, actions, engine, public, belief_tables=belief_tables, chance_inputs=chance_inputs)
            md_calls.append((
                bool(np.asarray(before.done)[0]),
                np.asarray(actions[0]).tolist(),
                int(np.asarray(out.step.state.hp)[0, 0, 0]),
            ))
            return out

        with (jax.disable_jit(),
              mock.patch.object(device.transition, 'initialize_with_public',
                                side_effect=lambda raw, e, *, belief_tables: (raw, pub_md)),
              mock.patch.object(device.transition, 'step_with_public', side_effect=record_md_step),
              mock.patch.object(device.encoder, 'encode', _encode_with_legal),
              mock.patch.object(device.encoder, 'actor_inputs', _actor_inputs_passthru),
              mock.patch.object(device.encoder, 'map_actions', _map_actions_identity),
              mock.patch.object(device.v5_model, 'forward', cand_switch_then_splash)):
            play_md_eager = device.make_batch(eng_md, cand_md, None, md_opponent, max_requests=2)
            play_md_eager(
                raw_md, jnp.array([0], jnp.int32), jnp.array([chosen_seed], jnp.uint32),
                jnp.array([True], bool), None, None,
            )

        self.assertEqual(len(md_calls), 2)
        self.assertTrue(md_calls[0][0])
        self.assertFalse(md_calls[1][0])
        self.assertEqual(md_calls[1][1][1], req0_move)
        self.assertEqual(md_calls[1][2], 0)

        with (mock.patch.object(device.transition, 'initialize_with_public',
                                side_effect=lambda raw, e, *, belief_tables: (raw, pub_md)),
              mock.patch.object(device.encoder, 'encode', _encode_with_legal),
              mock.patch.object(device.encoder, 'actor_inputs', _actor_inputs_passthru),
              mock.patch.object(device.encoder, 'map_actions', _map_actions_identity),
              mock.patch.object(device.v5_model, 'forward', cand_switch_then_splash)):
            play_md = device.make_batch(eng_md, cand_md, None, md_opponent, max_requests=2)
            status, winner, requests = play_md(
                raw_md, jnp.array([0], jnp.int32), jnp.array([chosen_seed], jnp.uint32),
                jnp.array([True], bool), None, None,
            )

        np.testing.assert_array_equal(np.asarray(status), [device.CAPPED])
        np.testing.assert_array_equal(np.asarray(winner), [-1])
        np.testing.assert_array_equal(np.asarray(requests), [2])

        # --- Subtest C: mutual-trap asymmetric variant (both Arena Trap, both benches alive; discarded retry tries switch 4) ---
        raw_mut, table_mut, pub_mut, ids = _build_trap_world(2, seed=79)
        raw_mut = raw_mut._replace(
            ability=raw_mut.ability.at[:, 0, 0].set(ids.ARENA_TRAP).at[:, 1, 0].set(ids.ARENA_TRAP),
            hp=raw_mut.hp.at[0, 0, :2].set(100).at[1, 1, :2].set(100),
        )
        eng_mut, cand_mut, _ = _admit_tables(table_mut, tag=402)

        # On tick 0 (requests==0): foe picks accepted quickattack (2); on retry tick (requests==1): foe's discarded
        # callback tries switch 4 (legal in foe's shown mask since foe was NOT refused, and hidden-trapped by cand)!
        def tempting_switch_opponent(params, state, public, sides, legal, seeds, requests):
            is_retry = requests == 1
            return jnp.where(is_retry, jnp.int32(4), jnp.int32(2)), jnp.ones(len(sides), bool)

        mut_calls = []

        def record_mut_step(before, actions, engine, public, *, belief_tables, chance_inputs):
            out = real_step(before, actions, engine, public, belief_tables=belief_tables, chance_inputs=chance_inputs)
            mut_calls.append((np.asarray(before.done).tolist(), np.asarray(actions).tolist()))
            return out

        seats = jnp.array([0, 1], jnp.int32)
        with (jax.disable_jit(),
              mock.patch.object(device.transition, 'initialize_with_public',
                                side_effect=lambda raw, e, *, belief_tables: (raw, pub_mut)),
              mock.patch.object(device.transition, 'step_with_public', side_effect=record_mut_step),
              mock.patch.object(device.encoder, 'encode', _encode_with_legal),
              mock.patch.object(device.encoder, 'actor_inputs', _actor_inputs_passthru),
              mock.patch.object(device.encoder, 'map_actions', _map_actions_identity),
              mock.patch.object(device.v5_model, 'forward', cand_switch_then_splash)):
            play_mut_eager = device.make_batch(eng_mut, cand_mut, None, tempting_switch_opponent, max_requests=2)
            play_mut_eager(raw_mut, seats, jnp.array([5, 6], jnp.uint32), jnp.array([True, True], bool), None, None)

        # Tick 0: cand switches (4), foe moves (2) -> frozen refusal tick;
        # Tick 1: cand retries splash (3), foe's HELD quickattack (2) wins over discarded switch (4) with NO second refusal!
        self.assertEqual(mut_calls, [([True, True], [[4, 2], [2, 4]]), ([False, False], [[3, 2], [2, 3]])])

        with (mock.patch.object(device.transition, 'initialize_with_public',
                                side_effect=lambda raw, e, *, belief_tables: (raw, pub_mut)),
              mock.patch.object(device.encoder, 'encode', _encode_with_legal),
              mock.patch.object(device.encoder, 'actor_inputs', _actor_inputs_passthru),
              mock.patch.object(device.encoder, 'map_actions', _map_actions_identity),
              mock.patch.object(device.v5_model, 'forward', cand_switch_then_splash)):
            play_mut = device.make_batch(eng_mut, cand_mut, None, tempting_switch_opponent, max_requests=4)
            status, winner, requests = play_mut(raw_mut, seats, jnp.array([5, 6], jnp.uint32),
                                                jnp.array([True, True], bool), None, None)

        np.testing.assert_array_equal(np.asarray(status), [device.COMPLETE, device.COMPLETE])
        np.testing.assert_array_equal(np.asarray(winner), [1, 0])
        np.testing.assert_array_equal(np.asarray(requests), [4, 4])

    def test_scenario_19_request_250_refusal_caps_without_winner_and_terminal_at_250_completes(self):
        """Scenario 19: refusal at max_requests=250 -> CAPPED (winner=-1, no request 251);
        terminal execution at max_requests=250 -> COMPLETE (precedence over CAPPED, winner preserved).
        """
        import jax.numpy as jnp
        from gpu_engine import v2_engine_evaluation_device as device

        raw_state, engine_table, init_public, ids = _build_trap_world(2, seed=83)
        raw_state = raw_state._replace(
            ability=raw_state.ability.at[:, 1, 0].set(ids.ARENA_TRAP),
            hp=raw_state.hp.at[:, 1, 0].set(100).at[:, 1, 1].set(0),
        )
        eng, cand, _ = _admit_tables(engine_table, tag=500)

        def cap_edge_forward(params, inputs, config, *, compute_dtype='float32'):
            turn = inputs['numeric_features'][:, 0, 0]
            legal = inputs['legal_action_mask']
            splash = jnp.array([-5., -5., -5., 5., -5., -5., -5., -5., -5.], jnp.float32)
            sw = jnp.array([-5., -5., -5., 0., 5., -5., -5., -5., -5.], jnp.float32)
            ko = jnp.array([-5., -5., 5., 0., -5., -5., -5., -5., -5.], jnp.float32)
            row0 = jnp.where(turn[0] < 249, splash, jnp.where(legal[0, 4], sw, ko))
            row1 = jnp.where(turn[1] < 248, splash, jnp.where(legal[1, 4], sw, ko))
            logits = jnp.stack([row0, row1], axis=0)
            return NS(policy_logits=logits, value=jnp.zeros(2, jnp.float32), valid=jnp.ones(2, bool))

        def splash_opp(params, state, public, sides, legal, seeds, requests):
            return jnp.full(len(sides), 3, jnp.int32), jnp.ones(len(sides), bool)

        with (mock.patch.object(device.transition, 'initialize_with_public',
                                side_effect=lambda raw, e, *, belief_tables: (raw, init_public)),
              mock.patch.object(device.encoder, 'encode', _encode_with_legal),
              mock.patch.object(device.encoder, 'actor_inputs', _actor_inputs_passthru),
              mock.patch.object(device.encoder, 'map_actions', _map_actions_identity),
              mock.patch.object(device.v5_model, 'forward', cap_edge_forward)):
            play = device.make_batch(eng, cand, None, splash_opp, max_requests=250)
            status, winner, requests = play(
                raw_state, jnp.array([0, 0], jnp.int32), jnp.array([1, 2], jnp.uint32),
                jnp.array([True, True], bool), None, None,
            )

        np.testing.assert_array_equal(np.asarray(status), [device.CAPPED, device.COMPLETE])
        np.testing.assert_array_equal(np.asarray(winner), [-1, 0])
        np.testing.assert_array_equal(np.asarray(requests), [250, 250])

    def test_mixed_live_finished_padded_lanes_and_invalid_input_fails_closed(self):
        """Scenario 15: mixed live refusal, instant terminal completion, padded disabled lane, and invalid-input negative."""
        import jax.numpy as jnp
        from gpu_engine import v2_engine_evaluation_device as device

        raw_state, engine_table, init_public, ids = _build_trap_world(4, seed=97)
        raw_state = raw_state._replace(
            ability=raw_state.ability.at[0, 1, 0].set(ids.ARENA_TRAP).at[3, 1, 0].set(ids.ARENA_TRAP),
            hp=raw_state.hp.at[:, 1, 0].set(100).at[:, 1, 1].set(0),
        )
        eng, cand, _ = _admit_tables(engine_table, tag=600)

        def mixed_forward(params, inputs, config, *, compute_dtype='float32'):
            legal = inputs['legal_action_mask']
            sw = jnp.array([-5., -5., -5., 0., 5., -5., -5., -5., -5.], jnp.float32)
            ko = jnp.array([-5., -5., 5., 0., -5., -5., -5., -5., -5.], jnp.float32)
            r0 = jnp.where(legal[0, 4], sw, ko)
            r1 = ko
            r2 = ko
            r3 = jnp.where(legal[3, 4], sw, ko)
            return NS(policy_logits=jnp.stack([r0, r1, r2, r3], axis=0),
                      value=jnp.zeros(4, jnp.float32), valid=jnp.ones(4, bool))

        def mixed_opp(params, state, public, sides, legal, seeds, requests):
            valid = jnp.array([True, True, True, False], bool)
            return jnp.full(4, 3, jnp.int32), valid

        with (mock.patch.object(device.transition, 'initialize_with_public',
                                side_effect=lambda raw, e, *, belief_tables: (raw, init_public)),
              mock.patch.object(device.encoder, 'encode', _encode_with_legal),
              mock.patch.object(device.encoder, 'actor_inputs', _actor_inputs_passthru),
              mock.patch.object(device.encoder, 'map_actions', _map_actions_identity),
              mock.patch.object(device.v5_model, 'forward', mixed_forward)):
            play = device.make_batch(eng, cand, None, mixed_opp, max_requests=4)
            status, winner, requests = play(
                raw_state, jnp.zeros(4, jnp.int32), jnp.arange(4, dtype=jnp.uint32),
                jnp.array([True, True, False, True], bool), None, None,
            )

        np.testing.assert_array_equal(
            np.asarray(status),
            [device.COMPLETE, device.COMPLETE, device.REFUSED, device.REFUSED],
        )
        np.testing.assert_array_equal(np.asarray(winner), [0, 0, -1, -1])
        np.testing.assert_array_equal(np.asarray(requests), [2, 1, 0, 1])

    def test_other_fail_candidate_paired_with_execution_illegal_valid_callback_is_refused(self):
        """Exercise other_fail independently of actor invalidity (foe_valid=True):
        A genuine hidden-Arena-Trap switch candidate on seat 0 paired with a requested, non-candidate,
        execution-illegal dispatch on seat 1 while the callback reports valid (both switch-to-fainted-slot
        and out-of-range dispatch) MUST fail closed with REFUSED at request 1 (no retry, no cap).
        """
        import jax.numpy as jnp
        from gpu_engine import v2_engine_evaluation_device as device

        for label, bad_dispatch in (('fainted_bench_slot_5', 5), ('out_of_range_9', 9)):
            with self.subTest(bad_dispatch=label):
                raw_state, engine_table, init_public, ids = _build_trap_world(1, seed=103)
                # Seat 0 is trapped by seat 1's Arena Trap and has living bench slot 1 -> genuine hidden candidate!
                # Seat 1 has fainted bench slots 2..5 so dispatch 5 (fainted slot) and 9 (out of range) are
                # execution-illegal non-candidates even though foe_valid=True.
                raw_state = raw_state._replace(
                    ability=raw_state.ability.at[0, 1, 0].set(ids.ARENA_TRAP),
                )
                eng, cand, _ = _admit_tables(engine_table, tag=650 + (0 if bad_dispatch == 5 else 1))

                def valid_bad_dispatch_opp(params, state, public, sides, legal, seeds, requests):
                    return jnp.full(len(sides), bad_dispatch, jnp.int32), jnp.ones(len(sides), bool)

                with (mock.patch.object(device.transition, 'initialize_with_public',
                                        side_effect=lambda raw, e, *, belief_tables: (raw, init_public)),
                      mock.patch.object(device.encoder, 'encode', _encode_with_legal),
                      mock.patch.object(device.encoder, 'actor_inputs', _actor_inputs_passthru),
                      mock.patch.object(device.encoder, 'map_actions', _map_actions_identity),
                      mock.patch.object(device.v5_model, 'forward', _legal_sensitive_forward)):
                    play = device.make_batch(eng, cand, None, valid_bad_dispatch_opp, max_requests=4)
                    status, winner, requests = play(
                        raw_state, jnp.array([0], jnp.int32), jnp.array([1], jnp.uint32),
                        jnp.array([True], bool), None, None,
                    )

                np.testing.assert_array_equal(np.asarray(status), [device.REFUSED])
                np.testing.assert_array_equal(np.asarray(winner), [-1])
                np.testing.assert_array_equal(np.asarray(requests), [1])

    def test_scenario_22_real_production_encoder_public_input_identity_and_retry_legality(self):
        """Scenario 22 (real production path, isolated in fresh child process):
        1. Compiled jax.jit(device._observe) + real encoder.actor_inputs + compiled jax.jit(encoder.map_actions)
           on 100% unpatched genuine December tables; verifies all Observation and actor_inputs leaves are
           bit-identical before refusal, error == [0, 0], and retry flips production NUMERIC_LEGAL[17] 1.0 -> 0.0.
        2. 100% unpatched full 25-sub-table eager make_batch end-to-end execution (Arena Trap vs Sand Veil).
        3. Compiled jax.jit(device.make_batch) with 100% unpatched engine_device_observation.compile_tables
           (real _observe/encode/actor_inputs/map_actions/require_admitted_tables) + lean MoveTable staying <16 GiB.
        """
        _run_in_child_process('_child_scenario_22_real_production_encoder')

    def test_scenario_22_paired_public_input_witness_identical_pre_refusal_observation(self):
        """Lightweight wrapper control for Scenario 22 (supplemental to real production encoder witness above)."""
        import jax.numpy as jnp
        from gpu_engine import request_view, v2_engine_evaluation_device as device

        raw_state, engine_table, init_public, ids = _build_trap_world(2, seed=109)
        raw_state = raw_state._replace(
            ability=raw_state.ability.at[0, 1, 0].set(ids.ARENA_TRAP).at[1, 1, 0].set(ids.SAND_VEIL),
            hp=raw_state.hp.at[:, 1, 0].set(100).at[:, 1, 1].set(0),
        )
        owners = jnp.array([0, 0], jnp.int32)
        req_mask = request_view.request_mask(raw_state, engine_table)
        obs = _encode_with_legal(raw_state, init_public, None, observer_sides=owners,
                                 legal_action_mask=req_mask[jnp.arange(2), owners])
        inputs = _actor_inputs_passthru(obs)
        np.testing.assert_array_equal(np.asarray(inputs['numeric_features'][0]), np.asarray(inputs['numeric_features'][1]))
        np.testing.assert_array_equal(np.asarray(inputs['categorical_ids'][0]), np.asarray(inputs['categorical_ids'][1]))
        np.testing.assert_array_equal(np.asarray(inputs['legal_action_mask'][0]), np.asarray(inputs['legal_action_mask'][1]))

        eng, cand, _ = _admit_tables(engine_table, tag=700)

        def splash_opp(params, state, public, sides, legal, seeds, requests):
            return jnp.full(len(sides), 3, jnp.int32), jnp.ones(len(sides), bool)

        with (mock.patch.object(device.transition, 'initialize_with_public',
                                side_effect=lambda raw, e, *, belief_tables: (raw, init_public)),
              mock.patch.object(device.encoder, 'encode', _encode_with_legal),
              mock.patch.object(device.encoder, 'actor_inputs', _actor_inputs_passthru),
              mock.patch.object(device.encoder, 'map_actions', _map_actions_identity),
              mock.patch.object(device.v5_model, 'forward', _legal_sensitive_forward)):
            play = device.make_batch(eng, cand, None, splash_opp, max_requests=2)
            status, winner, requests = play(raw_state, owners, jnp.array([1, 1], jnp.uint32),
                                            jnp.array([True, True], bool), None, None)

        # Lane 0 (Arena Trap): COMPLETE (winner=0, req=2); Lane 1 (Sand Veil): CAPPED (winner=-1, req=2).
        np.testing.assert_array_equal(np.asarray(status), [device.COMPLETE, device.CAPPED])
        np.testing.assert_array_equal(np.asarray(winner), [0, -1])
        np.testing.assert_array_equal(np.asarray(requests), [2, 2])

    def test_cross_convention_refusal_isolated_execution_control_and_frozen_runner_table_cache(self):
        """Admission, Scenario 23, and runner cache controls:
        1. Anchored cross-convention refusal through device.make_batch (both candidate_tables and opponent_tables):
           asserts BOTH candidate-vs-opponent context AND convention-specific cause (ordinary unregistered-pair
           refusal cannot satisfy these regexes; mixed conventions are refused by admission).
        2. Isolated execution-view numerical control (explicitly patched seam; NOT operational April admission):
           an 'execution' side sees E (action_mask), never triggers a hidden-trap refusal, and pairs per-side.
        3. Frozen v2_engine_eval_runner._TableCache separates 'request' vs 'execution' contracts via encoder_masks().
        """
        import jax.numpy as jnp
        from gpu_engine import mechanics_guard, v2_engine_eval_runner as runner, v2_engine_evaluation_device as device
        from gpu_engine.mechanics_pin import ENGINE_MECHANICS_REVISION
        from pokezero.live_protocol_actor import ActorContract

        raw_state, engine_table, init_public, ids = _build_trap_world(1, seed=113)
        raw_state = raw_state._replace(
            ability=raw_state.ability.at[0, 1, 0].set(ids.ARENA_TRAP),
            hp=raw_state.hp.at[0, 1, 0].set(100).at[0, 1, 1].set(0),
        )
        eng, cand_req, _ = _admit_tables(engine_table, tag=800)

        # 1. Anchored cross-convention refusal through device.make_batch (context + convention-specific cause)
        cases = (
            ('execution', rf"observation_tables\.features declares switch_legality='execution'; December mechanics revision {ENGINE_MECHANICS_REVISION}"),
            (None, rf"observation_tables\.features is missing switch_legality; December mechanics revision {ENGINE_MECHANICS_REVISION}"),
            ('invalid', rf"observation_tables\.features has malformed switch_legality='invalid'; December mechanics revision {ENGINE_MECHANICS_REVISION}"),
            (1, rf"observation_tables\.features has malformed switch_legality=1; December mechanics revision {ENGINE_MECHANICS_REVISION}"),
        )
        for bad_val, cause_pat in cases:
            bad_tables = _ObsTables(belief=None, features=_Features(bad_val))
            with self.subTest(role='candidate', switch_legality=bad_val):
                with self.assertRaisesRegex(
                    mechanics_guard.EngineMechanicsMismatch,
                    r'^v2_engine_evaluation_device\.make_batch: ' + cause_pat,
                ):
                    device.make_batch(eng, bad_tables, None, lambda *a: None, max_requests=2)
            with self.subTest(role='opponent', switch_legality=bad_val):
                with self.assertRaisesRegex(
                    mechanics_guard.EngineMechanicsMismatch,
                    r'^v2_engine_evaluation_device\.make_batch opponent: ' + cause_pat,
                ):
                    device.make_batch(eng, cand_req, None, lambda *a: None, max_requests=2, opponent_tables=bad_tables)

        # 2. Isolated execution-view numerical control (explicitly patched seam; NOT operational April admission)
        cand_exec = _ObsTables(belief=None, features=_Features('execution'))

        def splash_opp(params, state, public, sides, legal, seeds, requests):
            return jnp.full(len(sides), 3, jnp.int32), jnp.ones(len(sides), bool)

        with (mock.patch('gpu_engine.mechanics_guard.require_admitted_tables', return_value=None),
              mock.patch.object(device.transition, 'initialize_with_public',
                                side_effect=lambda raw, e, *, belief_tables: (raw, init_public)),
              mock.patch.object(device.encoder, 'encode', _encode_with_legal),
              mock.patch.object(device.encoder, 'actor_inputs', _actor_inputs_passthru),
              mock.patch.object(device.encoder, 'map_actions', _map_actions_identity),
              mock.patch.object(device.v5_model, 'forward', _legal_sensitive_forward)):
            play_exec = device.make_batch(eng, cand_exec, None, splash_opp, max_requests=2, opponent_tables=cand_req)
            status, winner, requests = play_exec(
                raw_state, jnp.array([0], jnp.int32), jnp.array([5], jnp.uint32),
                jnp.array([True], bool), None, None,
            )
        np.testing.assert_array_equal(np.asarray(status), [device.COMPLETE])
        np.testing.assert_array_equal(np.asarray(winner), [0])
        np.testing.assert_array_equal(np.asarray(requests), [1])

        # 3. Frozen v2_engine_eval_runner._TableCache separates contracts by switch_legality via encoder_masks()
        world = NS(identity={'world': 'december'})
        dec_contract = ActorContract.for_set_source('sets-24c80eef', ENGINE_MECHANICS_REVISION)
        exec_contract = ActorContract.for_set_source('sets-24c80eef')
        self.assertEqual(dec_contract.encoder_masks().get('switch_legality'), 'request')
        self.assertNotIn('switch_legality', exec_contract.encoder_masks())
        compile_mock = mock.Mock(side_effect=lambda w, c: object())
        cache = runner._TableCache(compile_mock)
        entry_dec = cache.tables(world, dec_contract)
        entry_dec_same = cache.tables(world, replace(dec_contract, checkpoint_sha256='a' * 64))
        entry_exec = cache.tables(world, exec_contract)
        self.assertIs(entry_dec, entry_dec_same)
        self.assertIsNot(entry_dec, entry_exec)
        self.assertEqual(compile_mock.call_count, 2)


if __name__ == '__main__':
    unittest.main()
