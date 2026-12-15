"""Part 1's kernel witnesses: the engine step equals the December simulator on its pinned probes.

Each witness is data only (tests/replay_rule_witness.py runs it). This module registers, for each of part 1's three
engine-step rules, the functions the helper calls by name:
- a runner that replays a scenario's recorded engine inputs (team rows, genders, initial ties, and each step's actions
  and chance tapes) through the real engine step, and returns the witnessed lane's state;
- an observation that reads the rule's consequences from that state, in the simulator snapshot's own terms;
- an activation predicate over the recorded simulator log, which states that the rule really fired.

The scenarios are recorded from the December simulator at the engine's revision, from the probes under
gpu_engine/effect_probes/ (December-verified), and bound by sha256 under tests/fixtures/kernel_witness/.
"""
from __future__ import annotations

import hashlib
import json
import re
import unittest

import numpy as np

from tests import replay_rule_witness as rw

PRESSURE, ENCORE, KNOCKED = 'pressure_extra_pp', 'encore_without_queued_move', 'knocked_off_item'


# ---- runner -----------------------------------------------------------------------------------------------------

def _metadata(name, sha256):
    path = rw.SCENARIO_DIR / name
    if hashlib.sha256(path.read_bytes()).hexdigest() != sha256:
        raise rw.WitnessError(f'the pool metadata {name} does not match its sha256')
    return json.loads(path.read_text())


def replay_engine_steps(*, rows, genders, initial_ties, steps, lane, metadata, metadata_sha256):
    """The real engine step (transition.step_with_chance, through the probe harness's Engine) on recorded inputs."""
    from gpu_engine import effect_probe
    meta = _metadata(metadata, metadata_sha256)
    engine = effect_probe.Engine(meta, len(initial_ties))
    engine.explicit_genders = genders
    state = engine.start(rows, initial_ties=initial_ties)
    for step in steps:
        state = engine.advance(state, step['actions'], step['tapes'], step['auxes']).state
    view = {name: np.asarray(getattr(state, name))[lane] for name in state._fields}
    return dict(view=view, vocabulary=meta['vocabulary'])


# ---- observations (engine state in the simulator snapshot's terms) ----------------------------------------------

def _name(result, kind, index):
    from gpu_engine import effect_probe
    return effect_probe._name(result['vocabulary'], kind, index)


def observe_party_pp(result):
    """Every party member's PP per move slot."""
    pp = result['view']['pp']
    return {'pp': [[[int(x) for x in pp[side, slot, :4]] for slot in range(pp.shape[1])] for side in range(2)]}


def observe_active_encore(result):
    """Each side's active Pokemon's Encore duration and Encored move."""
    view = result['view']
    out = []
    for side in range(2):
        active = int(view['active'][side])
        out.append([int(view['encore_counter'][side, active]), _name(result, 'moves', view['encore_move'][side, active])])
    return {'encore': out}


def observe_party_items(result):
    """Each party member's held item and knocked-off mark."""
    view = result['view']
    items = [[_name(result, 'items', view['item'][side, slot]) for slot in range(view['item'].shape[1])] for side in range(2)]
    knocked = [[bool(view['item_knocked'][side, slot]) for slot in range(view['item'].shape[1])] for side in range(2)]
    return {'item': items, 'item_knocked': knocked}


# ---- activation predicates over the simulator log ---------------------------------------------------------------

def _ident(token):
    """'p2a: Zapdos' -> ('p2', 'Zapdos')."""
    m = re.match(r'(p[12])[a-z]?: (.+)$', token.strip())
    return (m.group(1), m.group(2)) if m else (None, None)


def _split(line):
    return line.split('|')[1:] if line.startswith('|') else []


def pressure_called_through_sleep_talk(log):
    """A move called by Sleep Talk targets a foe whose active Pokemon has announced Pressure."""
    active, pressure = {}, set()
    for line in log:
        parts = _split(line)
        if not parts:
            continue
        if parts[0] in ('switch', 'drag') and len(parts) > 1:
            active[_ident(parts[1])[0]] = _ident(parts[1])
        elif parts[0] == '-ability' and len(parts) > 2 and parts[2] == 'Pressure':
            pressure.add(_ident(parts[1]))
        elif parts[0] == 'move' and len(parts) > 3 and any(re.search(r'\[from\]\s*(move:\s*)?Sleep Talk', p) for p in parts[3:]):
            user, target = _ident(parts[1]), _ident(parts[3])
            if target[0] and target[0] != user[0] and active.get(target[0]) == target and target in pressure:
                return True
    return False


def encore_after_target_moved(log):
    """Encore starts on a Pokemon that has already moved this turn (no move queued)."""
    moved = set()
    for line in log:
        parts = _split(line)
        if not parts:
            continue
        if parts[0] == 'turn':
            moved = set()
        elif parts[0] == 'move' and len(parts) > 1:
            moved.add(_ident(parts[1]))
        elif parts[0] == '-start' and len(parts) > 2 and parts[2].replace('move: ', '') == 'Encore':
            if _ident(parts[1]) in moved:
                return True
    return False


def trick_onto_knocked_off_holder(log):
    """A Pokemon whose item Knock Off removed later receives an item through Trick."""
    knocked = set()
    for line in log:
        parts = _split(line)
        if not parts:
            continue
        if parts[0] == '-enditem' and any('Knock Off' in p for p in parts[3:]):
            knocked.add(_ident(parts[1]))
        elif parts[0] == '-item' and any('Trick' in p for p in parts[3:]) and _ident(parts[1]) in knocked:
            return True
    return False


# ---- registration and witnesses ---------------------------------------------------------------------------------

# Each field's scenarios, bound by sha256: the witness, its observation control and its activation near miss.
FIXTURES = {
    'pressure_extra_pp': {
        'witness': ('part1_pressure_extra_pp_witness.json',
                    '911731b0bcad912cf2faebe5490d22f631667161fe172cec957f70fc5071281e'),
        'control': ('part1_pressure_extra_pp_control.json',
                    '96e0278e4cd548d51194612f2314dd92b62ba54812ec033ad842aa35f086b0a8'),
        'near_miss': ('part1_pressure_extra_pp_near_miss.json',
                    'd8d8d812aa1aad3dec7183edd2875cc8c6037dedf9a80fab1a7930aabcdc45c5'),
    },
    'encore_without_queued_move': {
        'witness': ('part1_encore_without_queued_move_witness.json',
                    'fcceb882c71fab647a2296b5ca28011dea895981dcc1afc9a6c76dab4ef34e02'),
        'control': ('part1_encore_without_queued_move_control.json',
                    '986e7d2adad5a074d77ae7da39f0f4de7b74aca6937de1ada3f1b8bf4e33aa3e'),
        'near_miss': ('part1_encore_without_queued_move_near_miss.json',
                    '502baedd7e39c8d09575dbeb0449230a3ad90fb6d55eaa0b387b1e86b035b4f1'),
    },
    'knocked_off_item': {
        'witness': ('part1_knocked_off_item_witness.json',
                    '8b614eb15a85a25c0d94e4e7ba6c6b769e9baf8f98b4f33023b8a83b65672d33'),
        'control': ('part1_knocked_off_item_control.json',
                    'd968042a6588ccb521be7fb58693f3e7ee0c0e91074f4d8d5fef851faf51ec1d'),
        'near_miss': ('part1_knocked_off_item_near_miss.json',
                    '1237e2820171fa7e9ae762b89bcebed85daf3a277dd15c16c6252e1154492a09'),
    },
}

for _field, _observe, _keys, _predicate in (
        (PRESSURE, observe_party_pp, ('pp',), pressure_called_through_sleep_talk),
        (ENCORE, observe_active_encore, ('encore',), encore_after_target_moved),
        (KNOCKED, observe_party_items, ('item', 'item_knocked'), trick_onto_knocked_off_holder)):
    _f = FIXTURES[_field]
    rw.register_runner(_field, f'replay_engine_steps:{_field}', replay_engine_steps)
    rw.register_observation(_field, _observe.__name__, _observe, keys=_keys, control=_f['control'][0],
                            control_sha256=_f['control'][1])
    rw.register_activation(_field, _predicate.__name__, _predicate, activating=_f['witness'][0],
                           activating_sha256=_f['witness'][1], inactive=_f['near_miss'][0],
                           inactive_sha256=_f['near_miss'][1])


class Part1KernelWitnessTests(unittest.TestCase):
    @rw.kernel_witness(PRESSURE, scenario=FIXTURES[PRESSURE]['witness'][0], sha256=FIXTURES[PRESSURE]['witness'][1],
                       runner=f'replay_engine_steps:{PRESSURE}', observe='observe_party_pp',
                       activation='pressure_called_through_sleep_talk')
    def test_pressure_extra_pp_engine_step_equals_the_december_simulator(self):
        pass

    @rw.kernel_witness(ENCORE, scenario=FIXTURES[ENCORE]['witness'][0], sha256=FIXTURES[ENCORE]['witness'][1],
                       runner=f'replay_engine_steps:{ENCORE}', observe='observe_active_encore',
                       activation='encore_after_target_moved')
    def test_encore_without_queued_move_engine_step_equals_the_december_simulator(self):
        pass

    @rw.kernel_witness(KNOCKED, scenario=FIXTURES[KNOCKED]['witness'][0], sha256=FIXTURES[KNOCKED]['witness'][1],
                       runner=f'replay_engine_steps:{KNOCKED}', observe='observe_party_items',
                       activation='trick_onto_knocked_off_holder')
    def test_knocked_off_item_engine_step_equals_the_december_simulator(self):
        pass


if __name__ == '__main__':
    unittest.main()
