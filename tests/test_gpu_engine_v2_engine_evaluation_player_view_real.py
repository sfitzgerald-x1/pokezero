"""Heavy genuine-table evaluator-device proofs for player-view hidden-trap switch legality.

Registered in `tests/gpu_component_heavy.json`. Keeps full-constructor eager witnesses,
separately compiled real observation/action-mapping witnesses, and reduced-engine compiled
wrapper witnesses on controlled December fixture metadata, with fresh-process isolation and
flushed phase timings.
"""
from __future__ import annotations

from dataclasses import replace
import os
from pathlib import Path
import re
import subprocess
import sys
import time
from types import SimpleNamespace as NS
import unittest
from unittest import mock

import numpy as np


def _phase_log(case: str, phase: str, started: float) -> float:
    now = time.monotonic()
    print(f'PHASE {case} {phase}: {now - started:.2f}s', flush=True)
    return now


def _build_genuine_december_admitted_world():
    """Compile real registered December observation tables (law-off and set_posterior_law=3) on
    controlled fixture vocabulary/metadata (real December checkout, dex, sets-24c80eef source, and
    unmodified table builders — NOT independently registered production constructor metadata or trained
    archives), strictly inside an isolated child process.

    Also builds a reduced MoveTable test-only numerical fixture seam (`lean_table`: combat + entry only,
    omitting optional sub-tables including items/Leftovers and public_port) for reduced-engine compiled
    wrapper evidence. Before and after the narrow constructor patch, verifies unpatched guard refusal and
    original-metadata isolation; never returns fixture tables to the parent process and never establishes
    ordinary production admission or full mechanical trajectory equivalence."""
    import jax
    from gpu_engine import combat, entry, mechanics_guard, public_active, transition, v4_encoder
    from gpu_engine.mechanics_pin import ENGINE_MECHANICS_REVISION
    from pokezero import mechanics_revision, randbat, search_tables, set_source
    from pokezero.category_vocab import build_category_vocabulary
    from pokezero.dex import load_showdown_dex_cached, normalize_id, resolve_move_effect
    from pokezero.live_protocol_actor import ActorContract
    from tests.test_engine_mechanics_guard import _real_december_sources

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

    # Test-only numerical fixture seam (combat + entry MoveTable; omits optional mechanics sub-tables
    # including items/Leftovers and public_port). Never ordinary production admission.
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

    # (1) BEFORE patching: full constructor populated mechanics tables incl. items & public_port, while
    # lean_table lacks them; unpatched guard refuses (lean_table, obs_law0) for lacking ordinary December
    # admission, and compile_admitted_observation_tables refuses lean_table against original dec_meta.
    assert eng_tables.items is not None and eng_tables.public_port is not None
    assert lean_table.items is None and lean_table.public_port is None
    try:
        mechanics_guard.require_admitted_tables(lean_table, obs_law0, context='eval_pv_unpatched_neg')
    except mechanics_guard.EngineMechanicsMismatch as exc:
        assert re.search(
            rf'eval_pv_unpatched_neg: raw \(engine_tables, observation_tables\) pair lacks ordinary December '
            rf'admission for mechanics revision {ENGINE_MECHANICS_REVISION}',
            str(exc),
        ), f'unexpected unpatched guard error: {exc}'
    else:
        raise AssertionError('unpatched require_admitted_tables must refuse reduced MoveTable')

    try:
        mechanics_guard.compile_admitted_observation_tables(
            dec_meta, cat_law0, engine_tables=lean_table,
            declared=ENGINE_MECHANICS_REVISION, context='eval_pv_unpatched_obs_neg',
        )
    except mechanics_guard.EngineMechanicsMismatch as exc:
        assert 'engine_tables lack ordinary December admission for this metadata' in str(exc), (
            f'unexpected unpatched observation-table error: {exc}'
        )
    else:
        raise AssertionError('unpatched compile_admitted_observation_tables must refuse reduced MoveTable')

    # (2) Narrow constructor-only patch (guard, observation compiler, digest, and registry untouched)
    # under separate fixture metadata label `lean_meta`.
    with mock.patch.object(transition, 'tables_from_metadata', return_value=lean_table):
        lean_eng, lean_law0 = mechanics_guard.compile_admitted_tables(
            lean_meta, cat_law0, source=raw_src, declared=ENGINE_MECHANICS_REVISION,
            context='eval_pv_lean_law0',
        )
    lean_law3 = mechanics_guard.compile_admitted_observation_tables(
        lean_meta, cat_law3, engine_tables=lean_eng, declared=ENGINE_MECHANICS_REVISION,
        context='eval_pv_lean_law3',
    )

    # (3) AFTER patching: reduced engine STILL cannot acquire an observation association under original dec_meta.
    try:
        mechanics_guard.compile_admitted_observation_tables(
            dec_meta, cat_law0, engine_tables=lean_eng,
            declared=ENGINE_MECHANICS_REVISION, context='eval_pv_post_patch_orig_meta_neg',
        )
    except mechanics_guard.EngineMechanicsMismatch as exc:
        assert 'engine_tables lack ordinary December admission for this metadata' in str(exc), (
            f'unexpected post-patch original-metadata error: {exc}'
        )
    else:
        raise AssertionError('reduced engine must not acquire an observation association under original dec_meta')

    # Real device transfer of both full-constructor and reduced-seam fixture tables.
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


def _build_genuine_battle_state(batch_size: int, idx, *, seed: int = 131):
    """Build a BattleState using controlled December vocabulary indices (Snorlax+Blissey vs Dugtrio+Skarmory)."""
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


def _run_in_child_process(entry_name: str):
    """Run one genuine-table evaluator proof inside a fresh Python child process so fixture registry
    entries stay strictly process-local and XLA compile memory/VMAs are reclaimed per case.

    No shorter nested timeout is imposed; the outer provisioned heavy job owns the deadline, and
    child stdout/stderr stream unbuffered so flushed phase timings survive any outer cutoff.
    """
    code = (
        f'import tests.test_gpu_engine_v2_engine_evaluation_player_view_real as m; '
        f'getattr(m, {entry_name!r})()'
    )
    proc = subprocess.run([sys.executable, '-u', '-B', '-c', code], check=False)
    if proc.returncode != 0:
        raise AssertionError(f'child {entry_name} exited {proc.returncode}')


def _child_admitted_distinct_law0_and_law3_folds():
    """Child-process entry: genuinely distinct law-0 vs law-3 December folds across refusal."""
    import jax
    import jax.numpy as jnp
    from gpu_engine import request_view, transition, v2_engine_evaluation_device as device

    case = 'distinct_law0_law3'
    t0 = t = time.monotonic()
    eng, obs_law0, obs_law3, lean_eng, lean_law0, lean_law3, idx = _build_genuine_december_admitted_world()
    assert obs_law0.belief is not obs_law3.belief
    assert obs_law0.belief.law is None
    assert int(obs_law3.belief.law) == 3
    assert obs_law3.belief.law_strike is not None
    t = _phase_log(case, 'construct_tables', t)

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

    def real_law3_anchor(params, state, public, sides, legal, seeds, requests, *, known_disabled=None):
        obs = device._observe(state, public, sides, legal, obs_law3, known_disabled=known_disabled)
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

    # 1. Full-constructor eager trace verifying distinguishable law-0 vs law-3 carries,
    # real _observe(obs_law3) -> actor_inputs -> map_actions, and bit-identical restoration of state + BOTH carries.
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
    t = _phase_log(case, 'eager_trace', t)

    # 2. Separately compiled jax.jit(device._observe) + jax.jit(encoder.map_actions) on full-constructor obs_law0 & obs_law3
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
    t = _phase_log(case, 'compiled_observe_map', t)

    # 3. Reduced-engine compiled jax.jit(device.make_batch) on the test-only lean MoveTable seam with BOTH
    # unpatched observation table sets (lean_law0 & lean_law3); compiled opponent consumes its OWN lean_law3
    # observation via _observe -> actor_inputs -> _real_actor_legal_sensitive_forward -> _choose -> map_actions,
    # gating validity on obs.error == 0 so the compiled outcome depends directly on a valid law-3 observation.
    def compiled_law3_anchor(params, state, public, sides, legal, seeds, requests, *, known_disabled=None):
        obs = device._observe(state, public, sides, legal, lean_law3, known_disabled=known_disabled)
        out = _real_actor_legal_sensitive_forward(params, device.encoder.actor_inputs(obs), None)
        act, valid = device._choose(out, obs)
        return device.encoder.map_actions(obs, state, sides, act), valid & (obs.error == 0)

    with mock.patch.object(device.v5_model, 'forward', cand_splash_forward):
        play = device.make_batch(lean_eng, lean_law0, None, compiled_law3_anchor,
                                 max_requests=2, opponent_tables=lean_law3)
        status, winner, requests = play(
            raw_state, jnp.array([0, 1], jnp.int32), jnp.array([11, 12], jnp.uint32),
            jnp.array([True, True], bool), None, None,
        )

    np.testing.assert_array_equal(np.asarray(status), [device.COMPLETE, device.COMPLETE])
    np.testing.assert_array_equal(np.asarray(winner), [1, 0])
    np.testing.assert_array_equal(np.asarray(requests), [2, 2])
    _phase_log(case, 'compiled_evaluator', t)
    _phase_log(case, 'total', t0)


def _child_scenario_22_real_production_encoder():
    """Child-process entry: Scenario 22 through real December observation tables, encoder, and action mapping."""
    import jax
    import jax.numpy as jnp
    from gpu_engine import request_view, transition, v2_engine_evaluation_device as device
    from pokezero import showdown

    case = 'scenario_22_real_encoder'
    t0 = t = time.monotonic()
    eng, obs_law0, _, lean_eng, lean_law0, _, idx = _build_genuine_december_admitted_world()
    t = _phase_log(case, 'construct_tables', t)

    raw_state = _build_genuine_battle_state(2, idx, seed=149)
    raw_state = raw_state._replace(
        ability=raw_state.ability.at[0, 1, 0].set(idx.abilities['arenatrap']).at[1, 1, 0].set(idx.abilities['sandveil']),
        base_ability=raw_state.base_ability.at[0, 1, 0].set(idx.abilities['arenatrap']).at[1, 1, 0].set(idx.abilities['sandveil']),
        hp=raw_state.hp.at[:, 1, 0].set(120).at[:, 1, 1].set(0),
    )

    # 1. Separately compiled jax.jit(device._observe) + real encoder.actor_inputs + jax.jit(encoder.map_actions)
    # on full-constructor fixture tables (eng, obs_law0).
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
    t = _phase_log(case, 'compiled_observe_map', t)

    def splash_opp(params, state, public, sides, legal, seeds, requests, *, known_disabled=None):
        return jnp.full(len(sides), 1, jnp.int32), jnp.ones(len(sides), bool)

    # 2. Full-constructor eager make_batch end-to-end execution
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
    t = _phase_log(case, 'eager_trace', t)

    # 3. Reduced-engine compiled jax.jit(device.make_batch) on the test-only lean MoveTable fixture seam
    # with real engine_device_observation.compile_tables (real _observe, encode, actor_inputs, map_actions).
    with mock.patch.object(device.v5_model, 'forward', _real_actor_legal_sensitive_forward):
        play = device.make_batch(lean_eng, lean_law0, None, splash_opp, max_requests=2)
        status, winner, requests = play(
            raw_state, owners, jnp.array([1, 1], jnp.uint32),
            jnp.array([True, True], bool), None, None,
        )

    np.testing.assert_array_equal(np.asarray(status), [device.COMPLETE, device.CAPPED])
    np.testing.assert_array_equal(np.asarray(winner), [0, -1])
    np.testing.assert_array_equal(np.asarray(requests), [2, 2])
    _phase_log(case, 'compiled_evaluator', t)
    _phase_log(case, 'total', t0)


class CompiledEvaluatorPlayerViewRealTests(unittest.TestCase):
    """Heavy genuine-table witnesses for player-view evaluator switch legality (registered in gpu_component_heavy.json)."""

    def test_admitted_distinct_law0_and_law3_folds_restored_bit_identically_across_refusal(self):
        """Scenario 15 + distinct-fold proofs on controlled December fixture metadata (isolated in child process):
        1. Full-constructor eager make_batch with law-off vs set_posterior_law=3 tables and real
           _observe/encode/actor_inputs/map_actions/step_with_public; verifies distinguishable carry treedefs
           and bit-identical restoration of state + BOTH carries across refusal.
        2. Compiled jax.jit(device._observe) and jax.jit(encoder.map_actions) on full-constructor tables.
        3. Compiled jax.jit(device.make_batch) on the test-only lean MoveTable fixture seam with BOTH unpatched
           observation table sets (lean_law0 & lean_law3), where the compiled opponent consumes its own lean_law3
           observation via _observe -> actor_inputs -> forward -> _choose -> map_actions (gated on obs.error == 0).
        """
        _run_in_child_process('_child_admitted_distinct_law0_and_law3_folds')

    def test_scenario_22_real_production_encoder_public_input_identity_and_retry_legality(self):
        """Scenario 22 on controlled December fixture metadata (isolated in child process):
        1. Compiled jax.jit(device._observe) + real encoder.actor_inputs + compiled jax.jit(encoder.map_actions)
           on full-constructor tables; verifies all Observation and actor_inputs leaves are bit-identical before
           refusal, error == [0, 0], and retry flips production NUMERIC_LEGAL[17] 1.0 -> 0.0.
        2. Full-constructor eager make_batch end-to-end execution (Arena Trap vs Sand Veil).
        3. Compiled jax.jit(device.make_batch) on the test-only lean MoveTable fixture seam with unpatched
           engine_device_observation.compile_tables (real _observe/encode/actor_inputs/map_actions).
        """
        _run_in_child_process('_child_scenario_22_real_production_encoder')


if __name__ == '__main__':
    unittest.main()
