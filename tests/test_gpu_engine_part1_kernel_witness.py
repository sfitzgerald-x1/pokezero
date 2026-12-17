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
# The witnesses were recorded before ChanceInputs gained random_power and residual_ties. Every step goes through the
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
_FakeState = collections.namedtuple('_FakeState', ('pending_residual', 'random_power_draws', 'residual_tie_draws'))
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
                                      bank('residual_ties', 8)), np.zeros(lanes, bool))


def _synthetic_state(vocabulary, moves=((), ()), types=((), ()), abilities=((), ()), volatile=((), ()),
                     encore=((), ()), transform=((), ())):
    """A one-lane state of the leaves non_reachability reads. moves[side] is [(member, slot, name)], types[side]
    [(member, type)], abilities[side] [(member, ability)], volatile[side] [(member, bit)], encore[side]
    [(member, move)], transform[side] [(slot, move)]; every other move slot is Tackle, every type Normal, every
    ability and every other move leaf empty (vocabulary index 0)."""
    move_id, type_id = vocabulary['moves'].index, vocabulary['types'].index
    leaves = dict(moves=np.full((1, 2, 6, 4), move_id('tackle'), np.int64),
                  transform_moves=np.zeros((1, 2, 4), np.int64), encore_move=np.zeros((1, 2, 6), np.int64),
                  charge_move=np.zeros((1, 2, 6), np.int64), choice_move=np.zeros((1, 2, 6), np.int64),
                  types=np.full((1, 2, 6, 2), type_id('normal'), np.int64), ability=np.zeros((1, 2, 6), np.int64),
                  base_ability=np.zeros((1, 2, 6), np.int64), volatile=np.zeros((1, 2, 6), np.uint32))
    for side in range(2):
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


class HistoricalTapeCompatibilityTests(unittest.TestCase):
    """The reviewed historical generation only; non-reachability established on the actual state, independently of the
    step comparison; no supplied operand surviving suspension; the mutation control as an additional control."""

    @classmethod
    def setUpClass(cls):
        from gpu_engine import effect_probe as probe, transition
        cls.probe, cls.transition = probe, transition

    def tape(self, drop=(), **changes):
        """A recorded tape of the historical generation (DEFAULT_TAPE without the pair), less `drop`, with `changes`."""
        out = {name: copy.deepcopy(value) for name, value in self.probe.DEFAULT_TAPE.items()
               if name not in kwt.HISTORICAL_ABSENT and name not in drop}
        out.update(copy.deepcopy(changes))
        return out

    def current(self, **changes):
        return dict(copy.deepcopy(self.probe.DEFAULT_TAPE), **copy.deepcopy(changes))

    def generation(self, tapes, auxes=None, transition=None, probe=None):
        auxes = [copy.deepcopy(self.probe.DEFAULT_AUX) for _ in tapes] if auxes is None else auxes
        return kwt.tape_generation(tapes, auxes, transition or self.transition, probe or self.probe)

    def refused(self, pattern, function, *args, **kwargs):
        with self.assertRaisesRegex(rw.WitnessError, pattern):
            function(*args, **kwargs)

    def pressure(self):
        """(metadata, the pressure witness record): the real pool metadata and recorded inputs."""
        record = rw.load_scenario(*FIXTURES[PRESSURE]['witness'])
        kwargs = record['inputs']['kwargs']
        return _metadata(kwargs['metadata'], kwargs['metadata_sha256']), record

    # -- generation --------------------------------------------------------------------------------------------------

    def test_every_replayed_part1_tape_is_the_reviewed_historical_generation(self):
        for field, scenarios in FIXTURES.items():
            for role in ('witness', 'control'):
                record = rw.load_scenario(*scenarios[role])
                for index, step in enumerate(record['inputs']['kwargs']['steps']):
                    with self.subTest(field=field, role=role, step=index):
                        self.assertIs(self.generation(step['tapes'], step['auxes']), True)

    def test_current_and_historical_tapes_are_told_apart(self):
        self.assertIs(self.generation([self.current()]), False)
        self.assertIs(self.generation([self.tape(), self.tape()]), True)

    def test_a_tape_lacking_only_one_of_the_pair_is_an_unknown_generation(self):
        for name in kwt.HISTORICAL_ABSENT:
            with self.subTest(name):
                tape = self.current()
                del tape[name]
                self.refused('unknown tape generation', self.generation, [tape])

    def test_an_incomplete_predecessor_is_refused_by_name(self):
        for name in ('effect', 'shed_skin', 'draws'):
            with self.subTest(name):
                self.refused(f'incomplete predecessor tape.*{name}', self.generation, [self.tape(drop=(name,))])
        tape = self.current()
        del tape['effect']
        self.refused('unknown tape generation.*effect', self.generation, [tape])

    def test_a_later_appended_stream_is_not_licensed_by_field_defaults(self):
        real = self.transition.ChanceInputs
        later = collections.namedtuple('ChanceInputs', real._fields + ('later_stream',),
                                       defaults=[None] * (len(real._field_defaults) + 1))
        transition = SimpleNamespace(ChanceInputs=later)
        probe = SimpleNamespace(DEFAULT_TAPE=dict(self.probe.DEFAULT_TAPE, later_stream=[0, 0]),
                                BOUNDS=dict(self.probe.BOUNDS, later_stream=2), DEFAULT_AUX=self.probe.DEFAULT_AUX,
                                TAPE_SCHEMA=self.probe.TAPE_SCHEMA)
        self.assertIn('later_stream', later._field_defaults)
        self.refused('later_stream', self.generation, [self.tape()], transition=transition, probe=probe)
        self.refused('unknown tape generation.*later_stream', self.generation, [self.current()],
                     transition=transition, probe=probe)

    def test_an_engine_without_the_pair_is_refused(self):
        real = self.transition.ChanceInputs
        fields = tuple(name for name in real._fields if name not in kwt.HISTORICAL_ABSENT)
        older = collections.namedtuple('ChanceInputs', fields,
                                       defaults=[None] * (len(real._field_defaults) - len(kwt.HISTORICAL_ABSENT)))
        self.refused('does not declare random_power', self.generation, [self.tape()],
                     transition=SimpleNamespace(ChanceInputs=older))

    def test_malformed_recorded_values_and_auxiliary_inputs_are_refused_by_name(self):
        draws = copy.deepcopy(self.probe.DEFAULT_TAPE['draws'])
        draws[0][1] = 100
        cases = {
            'stream draws is outside its bounds': [self.tape(draws=draws)],
            'stream shed_skin must be integers of shape': [self.tape(shed_skin=[99])],
            'stream phazing must be integers': [self.tape(phazing=[True, False])],
            'stream effect must be integers': [self.tape(effect=[[15.0, 0, 0, 0, 1], [15, 0, 0, 0, 1]])],
            'stream random_power is outside its bounds': [self.current(random_power=[30300, 0])],
            'stream residual_ties must be integers of shape': [self.current(residual_ties=[0, 0])],
            'tape schema': [self.tape(schema='pokezero.gpu_chance_tape.v5')],
            'mix the current and the historical generation': [self.tape(), self.current()],
            'two non-empty lists': [],
        }
        for pattern, tapes in cases.items():
            with self.subTest(pattern):
                self.refused(pattern, self.generation, tapes)
        aux = copy.deepcopy(self.probe.DEFAULT_AUX)
        del aux['initial_tie']
        self.refused('entry auxiliary inputs must be exactly', self.generation, [self.tape()], [aux])
        aux = dict(copy.deepcopy(self.probe.DEFAULT_AUX), entry_ties=[0, 2])
        self.refused('auxiliary input entry_ties is outside its bounds', self.generation, [self.tape()], [aux])
        aux = dict(copy.deepcopy(self.probe.DEFAULT_AUX), resuming=False)
        self.refused('entry auxiliary inputs must be exactly', self.generation, [self.tape()], [aux])

    # -- non-reachability on the engine's own reader inventory --------------------------------------------------------

    _table_engine = None

    def findings(self, vocabulary=None, **state):
        from gpu_engine import effect_probe
        meta, _ = self.pressure()
        if type(self)._table_engine is None:
            type(self)._table_engine = effect_probe.Engine(meta, 1)
        engine = type(self)._table_engine
        vocabulary = meta['vocabulary'] if vocabulary is None else vocabulary
        return kwt.non_reachability(kwt.host_table(engine), vocabulary, _synthetic_state(meta['vocabulary'], **state))

    def test_no_reader_and_a_non_ghost_curse_on_both_sides_establish_non_reachability(self):
        both = [(0, 0, 'curse'), (0, 1, 'sleeptalk'), (0, 2, 'splash')]
        self.assertEqual(self.findings(moves=(both, both)), [])

    def test_every_random_power_reader_is_found_on_either_side_in_any_slot_or_lock(self):
        for name in ('psywave', 'magnitude', 'present', 'triattack'):
            for side in range(2):
                with self.subTest(reader=name, side=side, where='bench slot'):
                    moves = [[], []]
                    moves[side] = [(3, 2, name)]
                    found = self.findings(moves=tuple(moves))
                    self.assertTrue(any('random_power is reachable' in f and name in f for f in found), found)
                with self.subTest(reader=name, side=side, where='encore lock'):
                    encore = [[], []]
                    encore[side] = [(0, name)]
                    found = self.findings(encore=tuple(encore))
                    self.assertTrue(any('random_power is reachable' in f and name in f for f in found), found)
                with self.subTest(reader=name, side=side, where='transform save'):
                    transform = [[], []]
                    transform[side] = [(1, name)]
                    found = self.findings(transform=tuple(transform))
                    self.assertTrue(any('random_power is reachable' in f and name in f for f in found), found)

    def test_residual_tie_pairs_are_found_and_lone_holders_are_not(self):
        from gpu_engine import chance_consumers as cc
        rooted = int(cc.RESIDUAL_TIES_BITS['ingrain'])
        ghost_curse = ([(0, 0, 'curse')], [(0, 0, 'curse')])
        cases = {
            'residual_ties.0': [dict(moves=([(0, 0, 'ingrain')], [(2, 3, 'ingrain')])),
                                dict(volatile=([(4, rooted)], [(0, rooted)]))],
            'residual_ties.1': [dict(moves=([(0, 0, 'nightmare')], [(5, 1, 'nightmare')]))],
            'residual_ties.2': [dict(moves=ghost_curse, types=([(0, 'ghost')], [(3, 'ghost')])),
                                dict(moves=ghost_curse, abilities=([(2, 'colorchange')], ())),
                                dict(moves=ghost_curse, abilities=((), [(0, 'trace')])),
                                dict(moves=([(0, 0, 'curse'), (0, 1, 'transform')], [(0, 0, 'curse')]))],
        }
        for column, states in cases.items():
            for index, state in enumerate(states):
                with self.subTest(column=column, case=index):
                    found = self.findings(**state)
                    self.assertTrue(any(f'{column} is reachable' in f for f in found), found)
        lone = [dict(moves=([(0, 0, 'ingrain')], [])), dict(moves=([(0, 0, 'nightmare')], [])),
                dict(moves=([(0, 0, 'curse')], [(0, 0, 'curse')]), types=([(0, 'ghost')], ())),
                dict(volatile=([(0, rooted)], []))]
        for index, state in enumerate(lone):
            with self.subTest(lone=index):
                self.assertEqual(self.findings(**state), [])

    def test_a_vocabulary_without_abilities_cannot_exclude_a_ghost_curse(self):
        meta, _ = self.pressure()
        vocabulary = {name: value for name, value in meta['vocabulary'].items() if name not in ('abilities',)}
        found = self.findings(vocabulary=vocabulary)
        self.assertTrue(any('carries no abilities' in f for f in found), found)

    # -- advance_recorded: order of the checks, suspension and the mutation control -----------------------------------

    def test_current_tapes_step_as_recorded_without_a_fill(self):
        engine = _FakeEngine(self.transition)
        tapes = [self.current(random_power=[5, 6])]
        kwt.advance_recorded(engine, None, [[0, 0]], tapes, [copy.deepcopy(self.probe.DEFAULT_AUX)],
                             vocabulary={'moves': ['_none'], 'types': ['_none'], 'abilities': ['_none']})
        self.assertEqual(engine.calls, [tapes])

    def fake_step(self, engine):
        meta, _ = self.pressure()
        tapes = [self.tape()]
        recorded = copy.deepcopy(tapes)
        result = kwt.advance_recorded(engine, _synthetic_state(meta['vocabulary']), [[0, 0]], tapes,
                                      [copy.deepcopy(self.probe.DEFAULT_AUX)], vocabulary=meta['vocabulary'])
        self.assertEqual(tapes, recorded)
        return result

    def test_a_historical_step_is_filled_neutrally_and_perturbed_by_side_and_by_column(self):
        engine = _FakeEngine(self.transition)
        self.fake_step(engine)
        perturbations = kwt.perturbations(self.probe)
        self.assertEqual(len(engine.calls), 1 + len(perturbations))
        neutral = {name: self.probe.DEFAULT_TAPE[name] for name in kwt.HISTORICAL_ABSENT}
        self.assertEqual({name: engine.calls[0][0][name] for name in kwt.HISTORICAL_ABSENT}, neutral)
        for (label, change), tapes in zip(perturbations, engine.calls[1:]):
            with self.subTest(label):
                (name, stream), = change.items()
                changed = [k for k, (a, b) in enumerate(zip(stream, neutral[name])) if a != b]
                self.assertEqual(len(changed), 1)
                self.assertEqual(tapes[0][name], stream)
        labels = [label for label, _ in perturbations]
        self.assertEqual(sum(label.startswith('random_power[0]') for label in labels),
                         sum(label.startswith('random_power[1]') for label in labels))
        self.assertEqual(len({label.split('=')[0] for label in labels if label.startswith('residual_ties')}),
                         len(self.probe.DEFAULT_TAPE['residual_ties']))

    def test_a_suspending_historical_step_is_refused_by_name(self):
        self.refused('suspends its turn', self.fake_step, _FakeEngine(self.transition, suspend=True))

    def test_an_unexplained_changed_successor_is_refused_by_name(self):
        self.refused(r'unexplained changed successor.*random_power\[0\]=1', self.fake_step,
                     _FakeEngine(self.transition, reads=True))

    def test_positive_historical_replay_reproduces_the_recorded_outcome(self):
        # The pressure witness: Snorlax's non-Ghost Curse and Sleep Talk on the historical tape.
        _, record = self.pressure()
        observe, keys = _OBSERVE[PRESSURE]
        observed = observe(replay_engine_steps(**copy.deepcopy(record['inputs']['kwargs'])))
        for key in keys:
            self.assertEqual(observed[key], record['outcome'][key])

    def test_an_outcome_inert_reachable_draw_is_refused_although_the_mutation_control_accepts_it(self):
        # Every move of side 0's lead (Snorlax in the recorded log) becomes Magnitude, against side 0's opponent Zapdos
        # (Electric/Flying): Magnitude reads its random_power column at ModifyMove and then fails on the Ground
        # immunity, so no perturbation changes the step, yet the draw is reachable and the historical tape is refused.
        from gpu_engine import effect_probe
        meta, record = self.pressure()
        kwargs = copy.deepcopy(record['inputs']['kwargs'])
        kwargs['rows'][0][0]['moves'] = [meta['vocabulary']['moves'].index('magnitude')] * 4
        engine = effect_probe.Engine(meta, len(kwargs['initial_ties']))
        engine.explicit_genders = kwargs['genders']
        state = engine.start(kwargs['rows'], initial_ties=kwargs['initial_ties'])
        step = kwargs['steps'][0]
        self.assertIs(kwt.tape_generation(step['tapes'], step['auxes'], engine.transition, effect_probe), True)
        self.assertEqual(kwt.mutation_control(engine, state, step['actions'], step['tapes'], step['auxes']), [])
        self.refused('random_power is reachable.*magnitude', kwt.advance_recorded, engine, state, step['actions'],
                     step['tapes'], step['auxes'], vocabulary=meta['vocabulary'])


if __name__ == '__main__':
    unittest.main()
