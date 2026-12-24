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

import collections
import copy
import hashlib
import json
import re
from types import SimpleNamespace
import unittest

import numpy as np

from tests import _kernel_witness_tape as kwt
from tests import replay_rule_witness as rw

PRESSURE, ENCORE, KNOCKED = 'pressure_extra_pp', 'encore_without_queued_move', 'knocked_off_item'


# ---- runner -----------------------------------------------------------------------------------------------------

def _metadata(name, sha256):
    path = rw.SCENARIO_DIR / name
    if hashlib.sha256(path.read_bytes()).hexdigest() != sha256:
        raise rw.WitnessError(f'the pool metadata {name} does not match its sha256')
    return json.loads(path.read_text())


# ---- recorded tapes as the engine step takes them -------------------------------------------------------------
#
# The witnesses were recorded before ChanceInputs gained random_power, residual_ties and crit_third. Every step goes through the
# shared compatibility path tests/_kernel_witness_tape.py advance_recorded (reviewed historical generation only;
# non-reachability established on the actual state first; no supplied operand may survive suspension; mutation control).

def replay_engine_steps(*, rows, genders, initial_ties, steps, lane, metadata, metadata_sha256):
    """The real engine step (transition.step_with_chance, through the probe harness's Engine) on recorded inputs."""
    from gpu_engine import effect_probe
    meta = _metadata(metadata, metadata_sha256)
    engine = effect_probe.Engine(meta, len(initial_ties))
    engine.explicit_genders = genders
    state = engine.start(rows, initial_ties=initial_ties)
    for step in steps:
        state = kwt.advance_recorded(engine, state, step['actions'], step['tapes'], step['auxes'],
                                     vocabulary=meta['vocabulary']).state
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
                    '7788e931cf0054d6f311c180f394874b64d814c08d4fd73feb2a450cf8a3a13f'),
        'control': ('part1_pressure_extra_pp_control.json',
                    '8cc718943c7b892e4ec78cae0ee028be01d227d9e69a04e9b4ddfce31651c8a6'),
        'near_miss': ('part1_pressure_extra_pp_near_miss.json',
                    'ffca343df6441cc4edc4beef9e2c6770f01238e74fb62acbd7c180ccb906e0a2'),
    },
    'encore_without_queued_move': {
        'witness': ('part1_encore_without_queued_move_witness.json',
                    '37c2415030c86625cfd9fe1f3d764a96ade5aadfd5f37ba5503989f2f41481a8'),
        'control': ('part1_encore_without_queued_move_control.json',
                    'a9429a59f2138f43ea8913eaecec4aaf2f5921869e371343eea345ac11946cc0'),
        'near_miss': ('part1_encore_without_queued_move_near_miss.json',
                    'd69bf0d50ae830fe8f82cf1de7f31b91f2bb8af2751d40d4023e2fe950c4b5be'),
    },
    'knocked_off_item': {
        'witness': ('part1_knocked_off_item_witness.json',
                    '7911c4c499b670387e2271e6f1921a168ae272a6b3d6c396bce7d3a816e76139'),
        'control': ('part1_knocked_off_item_control.json',
                    '8c8e8ac7c4f7a252f70838fc049175f5eb49abee89d6268a3bc8ac9b5c96befe'),
        'near_miss': ('part1_knocked_off_item_near_miss.json',
                    '1e028f4049f4c8c70a2d44272284de3af97eb550b5d1e58fd20f256d53850bde'),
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


# ---- the shared historical-tape compatibility path (tests/_kernel_witness_tape.py) ------------------------------

_OBSERVE = {PRESSURE: (observe_party_pp, ('pp',)), ENCORE: (observe_active_encore, ('encore',)),
            KNOCKED: (observe_party_items, ('item', 'item_knocked'))}
_FakeState = collections.namedtuple('_FakeState', ('pending_residual', 'random_power_draws', 'residual_tie_draws',
                                                   'crit_third_draws'))
_FakeResult = collections.namedtuple('_FakeResult', ('state', 'invalid_actions'))


class _FakeEngine:
    """A stand-in for effect_probe.Engine with the real ChanceInputs declaration and an empty kernel table: advance
    records the tapes it is given and returns a result whose saved banks copy the supplied operands when `reads`, and
    whose turn is suspended when `suspend`."""

    def __init__(self, transition, *, suspend=False, reads=False):
        import jax
        self.jax, self.transition, self.table = jax, transition, {}
        self.suspend, self.reads, self.calls = suspend, reads, []

    def advance(self, state, actions, tapes, auxes):
        self.calls.append(copy.deepcopy(tapes))
        lanes = len(tapes)
        bank = lambda name, width: (np.asarray([t[name] for t in tapes]) if self.reads
                                    else np.zeros((lanes, width), np.int64))
        return _FakeResult(_FakeState(np.asarray([self.suspend] * lanes), bank('random_power', 2),
                                      bank('residual_ties', 8), bank('crit_third', 12)), np.zeros(lanes, bool))


def _synthetic_state(vocabulary, moves=((), ()), types=((), ()), abilities=((), ()), volatile=((), ()),
                     encore=((), ()), transform=((), ()), items=((), ()), species=((), ()), transform_species=(0, 0)):
    """A one-lane state of the leaves non_reachability reads. moves[side] is [(member, slot, name)], types[side]
    [(member, type)], abilities[side] [(member, ability)], volatile[side] [(member, bit)], encore[side]
    [(member, move)], transform[side] [(slot, move)], items[side] and species[side] [(member, vocabulary index)],
    transform_species the two recorded species indices; every other move slot is Tackle, every type Normal, every
    ability, item, species and other move leaf empty (vocabulary index 0)."""
    move_id, type_id = vocabulary['moves'].index, vocabulary['types'].index
    leaves = dict(moves=np.full((1, 2, 6, 4), move_id('tackle'), np.int64),
                  transform_moves=np.zeros((1, 2, 4), np.int64), encore_move=np.zeros((1, 2, 6), np.int64),
                  charge_move=np.zeros((1, 2, 6), np.int64), choice_move=np.zeros((1, 2, 6), np.int64),
                  types=np.full((1, 2, 6, 2), type_id('normal'), np.int64), ability=np.zeros((1, 2, 6), np.int64),
                  base_ability=np.zeros((1, 2, 6), np.int64), volatile=np.zeros((1, 2, 6), np.uint32),
                  item=np.zeros((1, 2, 6), np.int64), species=np.zeros((1, 2, 6), np.int64),
                  transform_species=np.asarray([transform_species], np.int64))
    for side in range(2):
        for member, index in items[side]:
            leaves['item'][0, side, member] = index
        for member, index in species[side]:
            leaves['species'][0, side, member] = index
        for member, slot, name in moves[side]:
            leaves['moves'][0, side, member, slot] = move_id(name)
        for member, name in types[side]:
            leaves['types'][0, side, member, 0] = type_id(name)
        for member, name in abilities[side]:
            leaves['ability'][0, side, member] = vocabulary['abilities'].index(name)
        for member, bit in volatile[side]:
            leaves['volatile'][0, side, member] |= np.uint32(bit)
        for member, name in encore[side]:
            leaves['encore_move'][0, side, member] = move_id(name)
        for slot, name in transform[side]:
            leaves['transform_moves'][0, side, slot] = move_id(name)
    return SimpleNamespace(**leaves)


if __name__ == '__main__':
    unittest.main()
