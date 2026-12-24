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

import numpy as np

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
        """A recorded tape of the historical generation (DEFAULT_TAPE without HISTORICAL_ABSENT), less `drop`, with
        `changes`."""
        out = {name: copy.deepcopy(value) for name, value in self.probe.DEFAULT_TAPE.items()
               if name not in kwt.HISTORICAL_ABSENT and name not in drop}
        out.update(copy.deepcopy(changes))
        return out

    def current(self, **changes):
        return dict(copy.deepcopy(self.probe.DEFAULT_TAPE), **copy.deepcopy(changes))

    def pre_crit_third(self, **changes):
        """A tape recorded after random_power and residual_ties and before Gen 3 batch W18's crit_third."""
        out = self.current(**changes)
        del out['crit_third']
        return out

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
                        self.assertEqual(self.generation(step['tapes'], step['auxes']), kwt.HISTORICAL)

    def test_the_three_generations_are_told_apart(self):
        self.assertEqual(self.generation([self.current()]), kwt.CURRENT)
        self.assertEqual(self.generation([self.pre_crit_third(), self.pre_crit_third()]), kwt.PRE_CRIT_THIRD)
        self.assertEqual(self.generation([self.tape(), self.tape()]), kwt.HISTORICAL)

    def test_a_tape_lacking_only_part_of_a_generation_is_an_unknown_generation(self):
        for drop in (('random_power',), ('residual_ties',), ('random_power', 'residual_ties'),
                     ('random_power', 'crit_third'), ('residual_ties', 'crit_third')):
            with self.subTest(drop=drop):
                tape = self.current()
                for name in drop:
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

    def test_a_recording_without_conversion_type_steps_unfilled_unless_a_reader_is_held(self):
        # Gen 3 batch W26: the recordings predate the stream. It changes neither generation, is never filled, and a held
        # Conversion or Conversion 2 refuses the step before it runs.
        tape = self.current()
        del tape['conversion_type']
        self.assertIs(self.generation([tape]), False)
        self.assertIs(self.generation([self.tape(drop=('conversion_type',))]), True)
        vocabulary = {'moves': ['_none', 'conversion', 'conversion2', 'splash'], 'types': ['_none'], 'abilities': ['_none']}
        aux = [copy.deepcopy(self.probe.DEFAULT_AUX)]

        def state(move, leaf='moves'):
            import numpy as np
            leaves = {name: np.zeros((1, 2, 6, 4) if name in ('moves', 'transform_moves') else (1, 2, 6), np.int32)
                      for name in kwt._MOVE_LEAVES}
            leaves[leaf][0, 1, 5] = move
            return SimpleNamespace(**leaves)

        engine = _FakeEngine(self.transition)
        kwt.advance_recorded(engine, state(3), [[0, 0]], [tape], aux, vocabulary=vocabulary)
        self.assertEqual(engine.calls, [[tape]])
        for leaf in kwt._MOVE_LEAVES:
            for move in (1, 2):
                with self.subTest(leaf=leaf, move=move):
                    engine = _FakeEngine(self.transition)
                    self.refused('lacks conversion_type and a reader of it is held', kwt.advance_recorded, engine,
                                 state(move, leaf), [[0, 0]], [tape], aux, vocabulary=vocabulary)
                    self.assertEqual(engine.calls, [])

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
            'stream crit_third is outside its bounds': [self.current(crit_third=[[3] + [1] * 5, [1] * 6])],
            "mix tape generations .'current', 'historical'.": [self.tape(), self.current()],
            "mix tape generations .'historical', 'pre_crit_third'.": [self.tape(), self.pre_crit_third()],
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

    def test_crit_third_is_found_exactly_when_a_critical_ratio_of_four_is_reachable(self):
        # An authored critical table (the witness pool need not hold these items): move 1 is high-crit; items 1, 2, 3 are
        # Scope Lens, Lucky Punch, Stick; species 1, 2 are Chansey, Farfetch'd. Move ids 2 / 3: Tackle / Focus Energy.
        from gpu_engine import chance_consumers as cc
        vocabulary = dict(moves=['_none', 'slash', 'tackle', 'focusenergy'], types=['_none', 'normal'],
                          abilities=['_none'])
        host = dict(critical=dict(high=[False, True, False, False], scope_lens=[False, True, False, False],
                                  lucky_punch=[False, False, True, False], stick=[False, False, False, True],
                                  chansey=[False, True, False], farfetchd=[False, False, True]))
        slash, energy = [(0, 0, 'slash')], [(3, 1, 'focusenergy')]
        bit = [(2, cc.FOCUS_ENERGY_BIT)]

        def found(table=host, **state):
            return kwt.non_reachability(table, vocabulary, _synthetic_state(vocabulary, **state), ('crit_third',))

        reachable = [dict(moves=(slash, energy)), dict(moves=(slash, ()), volatile=(bit, ())),
                     dict(items=([(0, 1)], ()), moves=((), energy)),
                     dict(items=([(0, 1)], ()), volatile=((), bit)),
                     dict(moves=(slash, ()), items=([(1, 2)], ()), species=((), [(4, 1)])),
                     dict(moves=(slash, ()), items=((), [(5, 3)]), transform_species=(2, 0))]
        for index, state in enumerate(reachable):
            with self.subTest(reachable=index):
                self.assertTrue(any('crit_third is reachable' in f for f in found(**state)), found(**state))
        unreachable = [{}, dict(moves=(slash, ())), dict(moves=(slash, ()), items=([(0, 1)], ())), dict(moves=(energy, ())),
                       dict(volatile=(bit, bit)), dict(items=([(0, 2)], ()), species=([(0, 1)], ())),
                       dict(moves=(slash, ()), items=([(0, 2), (1, 3)], ()))]
        for index, state in enumerate(unreachable):
            with self.subTest(unreachable=index):
                self.assertEqual(found(**state), [])
        partial = dict(critical=dict(host['critical'], high=None))
        self.assertTrue(any('critical table is partial' in f for f in found(partial)))

    def test_a_vocabulary_without_abilities_cannot_exclude_a_ghost_curse(self):
        meta, _ = self.pressure()
        vocabulary = {name: value for name, value in meta['vocabulary'].items() if name not in ('abilities',)}
        found = self.findings(vocabulary=vocabulary)
        self.assertTrue(any('carries no abilities' in f for f in found), found)

    # -- item_pick (Gen 3 wave 10, W19): the stream every committed recording predates ---------------------------------

    def test_a_recording_before_item_pick_is_filled_only_without_a_flavour_berry(self):
        engine = _FakeEngine(self.transition)
        engine.table = {'items': {'i2_flavour': [0, 0, 3]}}
        aux = [copy.deepcopy(self.probe.DEFAULT_AUX)]
        tape = self.current(random_power=[5, 6])
        del tape['item_pick']
        self.assertEqual(self.generation([tape]), kwt.CURRENT)

        def state(item=0, last=0):
            held = np.zeros((1, 2, 6), np.int64)
            held[0, 1, 4] = item
            return SimpleNamespace(item=held, last_item=np.asarray([[last, 0]]))

        def step(value):
            return kwt.advance_recorded(engine, value, [[0, 0]], [tape], aux, vocabulary={})

        step(state(item=1, last=1))
        self.assertEqual(engine.calls, [[dict(tape, item_pick=[0, 0])]])
        self.refused('item_pick is reachable: item holds', step, state(item=2))
        self.refused('item_pick is reachable: last_item holds', step, state(last=2))
        self.assertEqual(len(engine.calls), 1)
        self.refused('disagree on the item_pick stream', self.generation, [tape, self.current()])

    # -- advance_recorded: order of the checks, suspension and the mutation control -----------------------------------

    def test_current_tapes_step_as_recorded_without_a_fill(self):
        engine = _FakeEngine(self.transition)
        tapes = [self.current(random_power=[5, 6])]
        kwt.advance_recorded(engine, None, [[0, 0]], tapes, [copy.deepcopy(self.probe.DEFAULT_AUX)],
                             vocabulary={'moves': ['_none'], 'types': ['_none'], 'abilities': ['_none']})
        self.assertEqual(engine.calls, [tapes])

    def fake_step(self, engine, tape=None):
        meta, _ = self.pressure()
        tapes = [self.tape() if tape is None else tape]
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
        self.assertEqual(sum(label.startswith('crit_third') for label in labels),
                         np.size(self.probe.DEFAULT_TAPE['crit_third']) * (int(self.probe.BOUNDS['crit_third']) - 1))

    def test_a_pre_crit_third_step_keeps_its_recorded_pair_and_perturbs_crit_third_only(self):
        engine = _FakeEngine(self.transition)
        self.fake_step(engine, self.pre_crit_third(random_power=[5, 6]))
        perturbations = kwt.perturbations(self.probe, kwt.PRE_CRIT_THIRD_ABSENT)
        self.assertTrue(perturbations)
        self.assertEqual({name for _, change in perturbations for name in change}, {'crit_third'})
        self.assertEqual(len(engine.calls), 1 + len(perturbations))
        self.assertEqual(engine.calls[0][0]['crit_third'], self.probe.DEFAULT_TAPE['crit_third'])
        self.assertEqual({tuple(tapes[0]['random_power']) for tapes in engine.calls}, {(5, 6)})

    def test_a_suspending_historical_step_is_refused_by_name(self):
        self.refused('suspends its turn', self.fake_step, _FakeEngine(self.transition, suspend=True))
        self.refused('pre_crit_third tape: the step suspends its turn', self.fake_step,
                     _FakeEngine(self.transition, suspend=True), self.pre_crit_third())

    def test_an_unexplained_changed_successor_is_refused_by_name(self):
        self.refused(r'unexplained changed successor.*random_power\[0\]=1', self.fake_step,
                     _FakeEngine(self.transition, reads=True))
        self.refused(r'unexplained changed successor.*crit_third\[0\]\[0\]=0', self.fake_step,
                     _FakeEngine(self.transition, reads=True), self.pre_crit_third())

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
        self.assertEqual(kwt.tape_generation(step['tapes'], step['auxes'], engine.transition, effect_probe),
                         kwt.HISTORICAL)
        self.assertEqual(kwt.mutation_control(engine, state, step['actions'], step['tapes'], step['auxes']), [])
        self.refused('random_power is reachable.*magnitude', kwt.advance_recorded, engine, state, step['actions'],
                     step['tapes'], step['auxes'], vocabulary=meta['vocabulary'])


if __name__ == '__main__':
    unittest.main()
