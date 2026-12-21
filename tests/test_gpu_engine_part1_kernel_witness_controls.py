"""Part 1's historical-tape compatibility controls, moved verbatim out of the kernel-witness module.

The witnesses and every helper these controls use stay in tests/test_replay_rule_part1_kernel_witness.py, which is
outside the component glob so it is imported once, under its canonical name. This module imports it canonically
(tests.-qualified) and takes only non-TestCase names from it.
"""
from __future__ import annotations

import collections
import copy
from types import SimpleNamespace
import unittest

from tests import _kernel_witness_tape as kwt
from tests import replay_rule_witness as rw
from tests.test_replay_rule_part1_kernel_witness import (
    FIXTURES,
    PRESSURE,
    _FakeEngine,
    _OBSERVE,
    _metadata,
    _synthetic_state,
    replay_engine_steps,
)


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
