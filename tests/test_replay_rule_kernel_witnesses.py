"""Kernel witnesses for part 3's engine-step rules (KERNEL_WITNESSES in tests/replay_rule_enrolment.py).

pursuit_faint_order, phazing_switch_in, truant_state and hazard_ko_source_cleanup: each has a scenario in
tests/fixtures/kernel_witness/, converted from a December-verified directed probe (its provenance names the source probe
and its sha256) and recorded from the December simulator: the inputs, the simulator's own protocol log and the
simulator's truth for the rule's discriminating consequence. The witness runs the real engine step on those inputs
(no simulator at test time) and returns the engine's consequence; tests/replay_rule_witness.py checks the scenario's
digest and revision, the rule's activation predicate on the recorded log, and the engine against the recorded truth.

grudge_source: a census. The admitted December set list (every role's whole movepool, zero-weight rows included) is
read from the verified checkout; no row can carry Grudge, and the census is bound to the set list's digest.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
import unittest

from tests import replay_rule_witness as W

ROOT = Path(__file__).resolve().parents[1]
DECEMBER = '24c80eefdadc02bbcac1d3a3e69c9f89dad244f7'
NODE = os.environ.get('A_NODE') or shutil.which('node')
ATTRACT_BIT = 128
STATUS = ['', 'par', 'brn', 'psn', 'tox', 'slp', 'frz']     # gpu_engine/effect_probe.STATUS


# ---- one projection of a step, read the same way from the simulator snapshot and from the engine state ------------

def project_snapshot(snapshot):
    """The step's comparable consequences from the December simulator's snapshot (gpu_engine/effect_probe.cjs)."""
    sides = []
    for side in snapshot['sides']:
        active = side['active']
        mon = side['mons'][active] if active is not None else None
        v = (mon or {}).get('volatiles') or {}
        alive = mon is not None and mon['hp'] > 0
        sides.append(dict(active=active, hp=None if mon is None else mon['hp'],
                          pp=None if mon is None else list(mon['pp']),
                          boosts=None if mon is None else list(mon['boosts']),
                          status=(mon['status'] or '') if alive else None,
                          attract=bool(v.get('attract')), attract_source=v.get('attract_source')))
    return dict(ended=bool(snapshot['ended']), sides=sides)


def project_view(view):
    """The same consequences from one engine lane (effect_probe.lane_view of the engine's state)."""
    sides = []
    for side in range(2):
        active = int(view['active'][side])
        source = int(view['attract_source'][side, active]) if 'attract_source' in view else -1
        hp = int(view['hp'][side, active])
        sides.append(dict(active=active, hp=hp, pp=[int(x) for x in view['pp'][side, active]],
                          boosts=[int(x) for x in view['boosts'][side, active]],
                          status=STATUS[int(view['status'][side, active])] if hp > 0 else None,
                          attract=bool(int(view['volatile'][side, active]) & ATTRACT_BIT),
                          attract_source=None if source < 0 else source))
    return dict(ended=bool(view['done']), sides=sides)


def consequences(steps, pp_lengths):
    """{key: value} over a run's projected steps (the keys each rule's ACTIVATION entry selects)."""
    def pp(side, step):
        values = step['sides'][side]['pp']
        return None if values is None else values[:pp_lengths[side]]
    return dict(
        final_active=[s['active'] for s in steps[-1]['sides']],
        final_ended=steps[-1]['ended'],
        trajectory_active=[[s['active'] for s in step['sides']] for step in steps],
        trajectory_p1_pp=[pp(0, step) for step in steps],
        trajectory_attract=[[[s['attract'], s['attract_source']] for s in step['sides']] for step in steps],
        trajectory_hp_boosts=[[[s['hp'], s['boosts'], s['status']] for s in step['sides']] for step in steps],
    )


# ---- activation predicates: from the simulator's own protocol lines, the rule really fired -----------------------

def _pursuit_bench_entry_first(log):
    # bench_entry_first: the last foe faints to Pursuit with Destiny Bond up, and our switch-in runs before the win.
    if not any('|move|' in l and '|Pursuit|' in l for l in log):
        return False
    wins = [i for i, l in enumerate(log) if l.startswith('|win|')]
    if not wins or not any('Destiny Bond' in l for l in log):
        return False
    faints = [i for i, l in enumerate(log[:wins[0]]) if l.startswith('|faint|p2a')]
    return bool(faints) and any(l.startswith('|switch|p1a') for l in log[faints[-1]:wins[0]])


def _phazing_drag(log):
    # A drag at equal Speed: Whirlwind or Roar drags the foe's Pokemon in.
    return any(l.startswith('|drag|') for l in log) and any('|Whirlwind|' in l or '|Roar|' in l for l in log)


def _truant_repeat_trace_acts(log):
    # clock_and_volatile: a repeat Trace of Truant with no residual between leaves no volatile, so the holder acts on
    # the next two turns where the clock alone would have it loaf.
    traced = [i for i, l in enumerate(log) if l.startswith('|-ability|p1a') and 'Truant' in l and 'Trace' in l]
    if len(traced) < 2:
        return False
    after = log[traced[-1]:]
    moves = [i for i, l in enumerate(after) if l.startswith('|move|p1a')]
    loafs = [i for i, l in enumerate(after) if l.startswith('|cant|p1a') and 'Truant' in l]
    return len(moves) >= 2 and (not loafs or loafs[0] > moves[1])


def _attract_survives_spikes_ko(log):
    # next_update: the source faints to Spikes on entry and the infatuation still acts afterwards, with no Attract end
    # between (no Update ran).
    for i, line in enumerate(log):
        if line.startswith('|faint|') and any('[from] Spikes' in l for l in log[max(0, i - 3):i]):
            for later in log[i + 1:]:
                if later.startswith('|-end|') and 'Attract' in later:
                    break
                if ('|-activate|' in later and 'move: Attract' in later) or (later.startswith('|cant|') and 'Attract' in later):
                    return True
    return False


W.register_activation('pursuit_faint_order', _pursuit_bench_entry_first, ('final_active', 'final_ended'))
W.register_activation('phazing_switch_in', _phazing_drag, ('trajectory_active',))
W.register_activation('truant_state', _truant_repeat_trace_acts, ('trajectory_p1_pp',))
W.register_activation('hazard_ko_source_cleanup', _attract_survives_spikes_ko, ('trajectory_attract',))


# ---- the engine on a scenario's recorded inputs (no simulator) -----------------------------------------------------

_POOL = {}


def december_metadata():
    """The engine's tables come from a team pool generated at the verified December checkout."""
    if 'metadata' not in _POOL:
        from gpu_engine import effect_probe as probe, team_pool
        from tests._showdown_root import engine_showdown_root
        root = engine_showdown_root()
        with tempfile.TemporaryDirectory(prefix='kernel-witness-') as tmp:
            pool = Path(tmp) / 'pool.npz'
            team_pool.generate(pool, teams=2, seed_start=650000000, node=NODE, showdown_root=root,
                               source_commit_label=DECEMBER)
            _POOL['metadata'], _ = probe.load_pool(pool, None)
    return _POOL['metadata']


def engine_outcome(name):
    """Run the engine step through the scenario's script on its recorded inputs; project each step."""
    import numpy as np
    from gpu_engine import effect_probe as probe
    scenario = W.load_scenario(name)
    inputs = scenario['inputs']
    metadata = december_metadata()
    vocabulary = json.dumps(metadata['vocabulary'], sort_keys=True).encode()
    if hashlib.sha256(vocabulary).hexdigest() != inputs['vocabulary_sha256']:
        raise AssertionError(f'{name}: the pool vocabulary is not the one the scenario was recorded with')
    probe_scenario, case = inputs['probe'], inputs['case']
    engine = probe.Engine(metadata, lanes=1)
    engine.explicit_genders = inputs['genders']
    state = engine.start(inputs['rows'], initial_ties=[probe.step_inputs(probe_scenario, case, 0)[1]['initial_tie']])
    steps, last = [], None
    for step, script in enumerate(probe_scenario['script']):
        pending = bool(np.asarray(state.pending_residual)[0])
        body, aux = probe.step_inputs(probe_scenario, case, step)
        if pending and last is not None:
            body, aux = last[0], dict(last[1], entry_ties=aux['entry_ties'])
        else:
            last = (body, aux)
        tape = dict(schema=probe.TAPE_SCHEMA, nonce=f"{probe_scenario['move']}:0:{step}", **body,
                    entry_ties=list(aux['entry_ties']), resuming=pending)
        active = np.asarray(state.active)
        actions = [[max(0, probe.engine_action(script[s], int(active[0, s]))) for s in range(2)]]
        state = engine.advance(state, actions, [tape], [aux]).state
        arrays, _ = engine.views(state)
        steps.append(project_view(probe.lane_view(arrays, 0)))
        if steps[-1]['ended']:
            break
    return consequences(steps, inputs['pp_lengths'])


class KernelWitnessTests(unittest.TestCase):
    """The engine step against the December simulator's record, one scenario per rule."""

    @W.kernel_witness('pursuit_faint_order', 'pursuit_faint_order.json')
    def test_pursuit_faint_order(self):
        return engine_outcome('pursuit_faint_order.json')

    @W.kernel_witness('phazing_switch_in', 'phazing_switch_in.json')
    def test_phazing_switch_in(self):
        return engine_outcome('phazing_switch_in.json')

    @W.kernel_witness('truant_state', 'truant_state.json')
    def test_truant_state(self):
        return engine_outcome('truant_state.json')

    @W.kernel_witness('hazard_ko_source_cleanup', 'hazard_ko_source_cleanup.json')
    def test_hazard_ko_source_cleanup(self):
        return engine_outcome('hazard_ko_source_cleanup.json')


# ---- grudge_source: the admitted December set list cannot carry Grudge ---------------------------------------------

SETS_JSON = 'data/random-battles/gen3/sets.json'


def grudge_census():
    """(rows that could reach a Grudge source, sha256 of the admitted December set list) at the verified checkout."""
    from tests._showdown_root import engine_showdown_root
    from pokezero.local_showdown import checkout_simulator_revision
    from pokezero.search_tables import load_source
    root = engine_showdown_root()
    if checkout_simulator_revision(root) != DECEMBER:
        raise AssertionError(f'{root} is not the December checkout')
    path = Path(root) / SETS_JSON
    data = json.loads(path.read_text())
    rows = []
    for species, entry in sorted(data.items()):
        for index, role in enumerate(entry.get('sets') or ()):
            if any(''.join(c for c in m.lower() if c.isalnum()) == 'grudge' for m in role.get('movepool') or ()):
                rows.append((species, role.get('role', index)))
    # Every row the generator can draw, zero-weight ones included, is an enumerated variant of the declared pin.
    source = load_source('sets-24c80eef', root)
    rows += [(species, v.variant_id) for species, universe in source.universes.items() for v in universe.variants
             if any(''.join(c for c in m.lower() if c.isalnum()) == 'grudge' for m in v.moves)]
    return rows, hashlib.sha256(path.read_bytes()).hexdigest()


class GrudgeSourceCensus(unittest.TestCase):
    @W.kernel_census('grudge_source')
    def test_grudge_source(self):
        return grudge_census()


if __name__ == '__main__':
    unittest.main()
