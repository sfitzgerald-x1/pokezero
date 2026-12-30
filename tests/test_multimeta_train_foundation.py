"""Cross-meta training foundation: stable LR trunk, linear tail, set-source mixture, shared vocabulary, specialize fork
and the learner matmul declaration.

CPU only, tiny models. The registry holds one real lineage today, so a second record is patched in where a test needs two
formats; nothing here builds a real set source.
"""
import contextlib
from dataclasses import asdict, replace
import hashlib
import io
import json
from pathlib import Path
import tempfile
from types import MappingProxyType, SimpleNamespace as NS
from typing import NamedTuple
import unittest
from unittest import mock

import numpy as np

from pokezero import set_source, set_source_mixture as mixtures, shared_gen3_vocab as shared, v2_fused_state as state
from pokezero import v5_phasec as phase
from pokezero.v2_campaign_schedule import (CampaignSchedule, CampaignStart, CheckpointAnchor, ContinuousSchedule,
    campaign_from_dict, is_stable_trunk, stable_trunk, tail_floor)
from pokezero.v2_lr_start import LRStart, scaled_peak_rate
from _torch_state import restore_after_each_test, torch_state_module_setup

try:
    import torch
except ImportError:
    torch = None

setUpModule = torch_state_module_setup()

HISTORICAL, TARGET = 'sets-24c80eef', 'sets-unit-target'
MECHANICS = '24c80eefdadc02bbcac1d3a3e69c9f89dad244f7'
MILLION = 1_000_000
PEAK = 1.18e-4
DECLARATION_KEYS = {'lr_trunk', 'fork_tail_end_lr', 'learner_matmul_precision', 'set_source_mixture',
                    'set_source_mixture_sha256'}


def lineages(target_model=None):
    """Two registered pins; the target's vocabularies are ``target_model``'s when one is given."""
    record = set_source.LINEAGES[HISTORICAL]
    target = record._replace(lineage='unit-target-1', pin=TARGET, source_hash='0123456789abcdef')
    if target_model is not None:
        target = target._replace(category_vocabulary_binding=target_model.category_vocabulary_sha256,
                                 category_vocab_size=target_model.category_vocab_size,
                                 label_vocabulary_sha256=target_model.label_vocabulary.sha256)
    return mock.patch.object(set_source, 'LINEAGES', MappingProxyType({HISTORICAL: record, TARGET: target}))


def mixture_for(model=None, **changes):
    fields = dict(sampling_seed=7,
                  category_vocabulary_binding='b' * 64 if model is None else model.category_vocabulary_sha256,
                  category_vocab_size=128 if model is None else model.category_vocab_size,
                  label_vocabulary_sha256='c' * 64 if model is None else model.label_vocabulary.sha256)
    if 'formats' not in changes:
        fields['formats'] = (mixtures.MixtureFormat('gen3-older', HISTORICAL, 3),
                             mixtures.MixtureFormat('gen3-newer', TARGET, 1))
    return mixtures.SetSourceMixture(**dict(fields, **changes))


class Games(NamedTuple):
    """The part of a compact plan's game roster that a run's training identity reads."""
    team_start: int
    count: int

    def __len__(self):
        return self.count


def training_fields(run_id='unit', pool_sha256='7' * 64, team_start=0, games=9):
    """The plan fields an actor archive is bound to."""
    return dict(run_id=run_id, pool_sha256=pool_sha256, iterations=((NS(games=Games(team_start, games)),),))


def window(start, end):
    return NS(start_game=start, end_game=end)


class ScheduleTests(unittest.TestCase):
    start = CampaignStart(LRStart('sqrt', 100), PEAK)

    def anchor(self, games=150 * MILLION, rate=PEAK, updates=50_000):
        return CheckpointAnchor('a' * 64, games, updates, rate)

    def rate(self, schedule, begin, end, offset=0, updates=50_000):
        return schedule.window_rate(self.start, window(begin, end), completed_updates=updates, offset=offset,
                                    window_updates=10)

    def test_trunk_warms_up_then_holds_the_peak_past_every_gate(self):
        trunk = stable_trunk()
        self.assertTrue(is_stable_trunk(trunk))
        self.assertFalse(is_stable_trunk(CampaignSchedule()))
        self.assertEqual(self.rate(trunk, 0, 20_000, updates=49), PEAK / 2)
        for games in (0, 75 * MILLION, 100 * MILLION, 150 * MILLION, 199 * MILLION):
            trunk.validate_next_window(self.start, window(games, games + MILLION), 50_000)
            self.assertEqual(self.rate(trunk, games, games + MILLION, offset=9), PEAK)
        self.assertEqual(campaign_from_dict(json.loads(json.dumps(asdict(trunk)))), trunk)

    def test_linear_tail_runs_from_the_applied_rate_to_the_floor(self):
        child = stable_trunk().fork_linear_tail(self.start, self.anchor(), end_game=160 * MILLION, final_rate=2.5e-5)
        begin, end = 150 * MILLION, 160 * MILLION
        rates = [self.rate(child, begin, end, offset=i) for i in range(10)]
        self.assertEqual(rates[0], PEAK)
        self.assertAlmostEqual(rates[5], (PEAK + 2.5e-5) / 2, delta=1e-15)
        self.assertTrue(all(a > b > 2.5e-5 for a, b in zip(rates, rates[1:])))
        self.assertAlmostEqual(child.cooldown.rate_at_game(end), 2.5e-5, delta=1e-15)
        self.assertEqual(campaign_from_dict(json.loads(json.dumps(asdict(child)))), child)
        with self.assertRaisesRegex(ValueError, 'uncooled'):
            child.fork_linear_tail(self.start, self.anchor(end), end_game=end + MILLION, final_rate=1e-5)

    def test_linear_tail_refuses_a_bad_floor_rate_or_parent(self):
        trunk = stable_trunk()
        for floor in (0, -1e-5, PEAK, 1., float('nan'), float('inf'), True, None):
            with self.subTest(floor=floor), self.assertRaisesRegex(ValueError, 'floor above zero'):
                trunk.fork_linear_tail(self.start, self.anchor(), end_game=160 * MILLION, final_rate=floor)
        with self.assertRaisesRegex(ValueError, 'stable campaign rate'):
            trunk.fork_linear_tail(self.start, self.anchor(rate=PEAK / 2), end_game=160 * MILLION, final_rate=1e-5)
        with self.assertRaisesRegex(ValueError, 'before warmup'):
            trunk.fork_linear_tail(self.start, self.anchor(updates=99), end_game=160 * MILLION, final_rate=1e-5)
        with self.assertRaisesRegex(ValueError, 'already|decayed'):
            CampaignSchedule().fork_linear_tail(self.start, self.anchor(95 * MILLION), end_game=100 * MILLION,
                                                final_rate=1e-6)

    def test_a_continuous_parent_forks_a_tail_from_its_own_rate(self):
        parent = ContinuousSchedule('polynomial', 100 * MILLION, .1, exponent=1.)
        rate = PEAK * parent.fraction_at(50 * MILLION)
        child = parent.fork_linear_tail(self.start, self.anchor(50 * MILLION, rate), end_game=56 * MILLION, final_rate=1e-5)
        self.assertEqual(child.cooldown.rate_at_game(50 * MILLION), rate)
        self.assertAlmostEqual(child.cooldown.rate_at_game(56 * MILLION), 1e-5, delta=1e-15)

    def test_floor_is_an_absolute_rate_or_a_fraction_of_the_peak(self):
        self.assertEqual(tail_floor(PEAK, end_lr=2.5e-5), 2.5e-5)
        self.assertEqual(tail_floor(PEAK, floor_fraction=.25), PEAK * .25)
        for options in ({}, dict(end_lr=1e-5, floor_fraction=.1), dict(end_lr=0.), dict(end_lr=PEAK),
                        dict(floor_fraction=0.), dict(floor_fraction=1.)):
            with self.subTest(options=options), self.assertRaises(ValueError):
                tail_floor(PEAK, **options)

    def test_existing_schedules_and_durations_are_unchanged(self):
        self.assertEqual(asdict(CampaignSchedule()), dict(step_down_games=(50 * MILLION, 75 * MILLION), cooldown=None,
                                                          final_cooldown=(90 * MILLION, 100 * MILLION)))
        self.assertTrue(phase.fork_duration_supported(100 * MILLION, 10 * MILLION))
        self.assertFalse(phase.fork_duration_supported(150 * MILLION, 8 * MILLION))
        self.assertTrue(phase.fork_duration_supported(150 * MILLION, 8 * MILLION, linear_tail=True))
        self.assertFalse(phase.fork_duration_supported(150 * MILLION, 5 * MILLION, linear_tail=True))
        for games in phase.CAMPAIGN_TRUNK_GAMES:
            self.assertIn(games // phase.CAMPAIGN_GAMES_PER_ROUND, phase.CAMPAIGN_ROUNDS)

    def test_resume_needs_the_original_tail_flag_and_floor(self):
        tail = stable_trunk().fork_linear_tail(self.start, self.anchor(), end_game=160 * MILLION, final_rate=2.5e-5).cooldown
        state.check_linear_tail_resume(tail, 2.5e-5)
        state.check_linear_tail_resume(None, None)
        for cooldown, floor in ((tail, None), (tail, 2e-5), (None, 2.5e-5)):
            with self.subTest(floor=floor), self.assertRaises(ValueError):
                state.check_linear_tail_resume(cooldown, floor)


class MixtureTests(unittest.TestCase):
    def setUp(self):
        patched = lineages()
        patched.start()
        self.addCleanup(patched.stop)
        self.mixture = mixture_for()

    def test_sampling_is_a_weighted_pure_function_of_the_stream(self):
        ids = range(10_000, 14_000)
        drawn = {i: self.mixture.assign(i) for i in ids}
        self.assertEqual({i: mixture_for().assign(i) for i in reversed(ids)}, drawn)
        self.assertAlmostEqual(sum(a.format_id == 'gen3-older' for a in drawn.values()) / len(drawn), .75, delta=.04)
        lanes = self.mixture.lanes(ids)
        self.assertEqual(sorted(lane for group in lanes for lane in group), list(range(len(ids))))
        for index, group in enumerate(lanes):
            self.assertTrue(all(drawn[ids[lane]].index == index for lane in group))
        for bad in (-1, True, 1.0, '1'):
            with self.assertRaises(ValueError):
                self.mixture.assign(bad)

    def test_unknown_dropout_hides_the_id_and_keeps_the_format(self):
        hidden = mixture_for(unknown_per_10000=2_000)
        pairs = [(self.mixture.assign(i), hidden.assign(i)) for i in range(4_000)]
        self.assertTrue(all((a.index, a.set_source) == (b.index, b.set_source) for a, b in pairs))
        share = sum(b.conditioning_id == mixtures.UNKNOWN_FORMAT for _, b in pairs) / len(pairs)
        self.assertAlmostEqual(share, .2, delta=.04)
        self.assertTrue(all(a.conditioning_id == a.format_id for a, _ in pairs))

    def test_digest_covers_the_whole_declaration_and_round_trips(self):
        document = json.loads(json.dumps(mixtures.write_declaration({}, self.mixture)))
        self.assertEqual(mixtures.read_declaration(document), self.mixture)
        older, newer = self.mixture.formats
        changed = (mixture_for(sampling_seed=8), mixture_for(unknown_per_10000=1), mixture_for(formats=(newer, older)),
                   mixture_for(formats=(replace(older, weight=4), newer)), mixture_for(category_vocab_size=129),
                   mixture_for(category_vocabulary_binding='d' * 64), mixture_for(label_vocabulary_sha256='d' * 64))
        self.assertEqual(len({self.mixture.sha256, *(item.sha256 for item in changed)}), len(changed) + 1)
        tampered = json.loads(json.dumps(document))
        tampered[mixtures.KEY]['formats'][0]['weight'] = 9
        partial = {mixtures.KEY: document[mixtures.KEY]}
        both = dict(document, set_source=HISTORICAL)
        extra = json.loads(json.dumps(document))
        extra[mixtures.KEY]['note'] = 'x'
        for bad in (tampered, partial, both, extra):
            with self.assertRaises(ValueError):
                mixtures.read_declaration(bad)
        self.assertEqual(mixtures.write_declaration({}, None), {})
        self.assertIsNone(mixtures.read_declaration({'set_source': HISTORICAL}))

    def test_malformed_mixtures_are_refused(self):
        older, newer = self.mixture.formats
        for formats in ((), (older,), (older, older), (older, replace(newer, format_id=older.format_id))):
            with self.subTest(formats=formats), self.assertRaises(ValueError):
                mixture_for(formats=formats)
        for arguments in (('unknown', HISTORICAL, 1), ('live/latest', HISTORICAL, 1), ('x', 'sets-none', 1),
                          ('x', None, 1), ('x', HISTORICAL, 0), ('x', HISTORICAL, True), ('X', HISTORICAL, 1)):
            with self.subTest(arguments=arguments), self.assertRaises(ValueError):
                mixtures.MixtureFormat(*arguments)

    def test_router_gives_each_game_its_own_formats_tables(self):
        tables = {item.format_id: NS(source_hash=set_source.lineage(item.set_source).source_hash)
                  for item in self.mixture.formats}
        router = mixtures.FormatRouter(self.mixture, tables)
        for stream in range(200):
            assignment, routed = router.for_game(stream)
            self.assertIs(routed, tables[assignment.format_id])
            self.assertEqual(routed.source_hash, set_source.lineage(assignment.set_source).source_hash)
        self.assertEqual(sorted(lane for _, group, _ in router.for_lanes(range(200)) for lane in group), list(range(200)))
        swapped = dict(zip(tables, reversed(tables.values())))
        for bad in (swapped, {'gen3-older': tables['gen3-older']}, dict(tables, other=tables['gen3-older'])):
            with self.assertRaises(ValueError):
                mixtures.FormatRouter(self.mixture, bad)
        with self.assertRaisesRegex(ValueError, 'no tables'):
            router.for_format('unknown')

    def test_the_single_source_device_route_refuses_a_mixture_by_name(self):
        for declared in (NS(set_source_mixture=self.mixture), mixtures.write_declaration({}, self.mixture)):
            with self.assertRaisesRegex(ValueError, 'cannot be collected by this route'):
                mixtures.refuse_device_collection(declared, context='unit')
        mixtures.refuse_device_collection({'set_source': HISTORICAL}, context='unit')
        mixtures.refuse_device_collection(NS(set_source=HISTORICAL), context='unit')


class SharedVocabularyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from gpu_engine.ported import GEN3_EFFECT_ITEMS, GEN3_NOEFFECT_ITEMS, MAIL
        from pokezero.gen3_universe import Gen3Universe
        cls.effect, cls.noeffect, cls.mail = GEN3_EFFECT_ITEMS, GEN3_NOEFFECT_ITEMS, MAIL
        battle = tuple(sorted(GEN3_EFFECT_ITEMS | {MAIL}))
        moves = ('hiddenpower', *(f'move{i}' for i in range(353)))
        types = tuple(f'hiddenpowertype{i}' for i in range(16))
        abilities = tuple(f'ability{i}' for i in range(76))
        species = tuple(f'species{i}' for i in range(392))
        cls.universe = Gen3Universe(moves=moves, hidden_power_types=types, abilities=abilities,
            items=(*battle, *sorted(GEN3_NOEFFECT_ITEMS)[:45]), battle_items=battle, species=species,
            team_species=species[:389], names={name: name for name in (*moves, *types, *abilities, *battle, *species)})
        cls.groups = dict(moves=[f'{family}{name}' for family in ('move:', 'belief:possible_move:')
                                 for name in (*moves, *types)],
                          abilities=[f'belief:possible_ability:{name}' for name in abilities],
                          species=[f'species:{name}' for name in species], items=['belief:possible_item:leftovers'])
        cls.vocabulary = cls.build()

    @classmethod
    def build(cls, *, groups=None, universe=None, format_ids=('gen3-newer', 'gen3-older')):
        return shared.build_shared_gen3_vocabulary(universe or cls.universe, groups or cls.groups,
                                                   aliases={'move:move1alias': 'move:move1'}, format_ids=format_ids)

    def test_item_36_one_row_per_effect_item_and_mail_and_one_shared_row(self):
        self.assertEqual((len(self.effect), len(self.noeffect), len(shared.REFUSED_ITEMS)), (60, 54, 14))
        own = {self.vocabulary.item_row(item) for item in (*self.effect, self.mail)}
        self.assertEqual(len(own), 61)
        same = {self.vocabulary.item_row(item) for item in self.noeffect}
        self.assertEqual(len(same), 1)
        self.assertFalse(same & own)
        self.assertTrue(all(0 < row <= len(self.vocabulary.category.tokens) for row in own | same))

    def test_item_96_the_fourteen_exceptions_are_refused_everywhere(self):
        for item in shared.REFUSED_ITEMS:
            with self.subTest(item=item):
                with self.assertRaisesRegex(ValueError, 'past-generation item or Berry Juice'):
                    self.vocabulary.item_row(item)
                self.assertFalse(self.vocabulary.category.is_enumerated(f'belief:possible_item:{item}'))
                with self.assertRaisesRegex(ValueError, 'past-generation item or Berry Juice'):
                    self.vocabulary.admit_source(species=(), moves=(), abilities=(), items=('leftovers', item))
        with self.assertRaisesRegex(ValueError, 'past-generation'):
            self.build(groups=dict(self.groups, extra=['belief:possible_item:Berry Juice']))
        with self.assertRaisesRegex(ValueError, 'not a Gen 3 item'):
            self.vocabulary.item_row('lifeorb')

    def test_every_gen3_name_has_its_own_row_and_the_binding_is_stable(self):
        category = self.vocabulary.category
        for family, names in (('move:', self.universe.moves), ('belief:possible_ability:', self.universe.abilities),
                              ('species:', self.universe.species)):
            rows = {category.encode(family + name) for name in names}
            self.assertEqual(len(rows), len(names))
        self.assertEqual(self.build(format_ids=('gen3-older', 'gen3-newer')).binding, self.vocabulary.binding)
        self.assertNotEqual(self.build(format_ids=('gen3-older',)).binding, self.vocabulary.binding)
        self.vocabulary.admit_source(species=('species3',), moves=('move4',), abilities=('ability5',), items=('leftovers',))
        with self.assertRaisesRegex(ValueError, 'no shared-vocabulary row'):
            self.vocabulary.admit_source(species=('unlisted',), moves=(), abilities=(), items=())
        with self.assertRaisesRegex(ValueError, 'closed Gen 3 universe'):
            self.build(universe=replace(self.universe, abilities=self.universe.abilities[1:]))
        with self.assertRaisesRegex(ValueError, 'lack'):
            self.build(groups=dict(self.groups, abilities=self.groups['abilities'][1:]))

    def test_format_ids_condition_one_free_column(self):
        rows = [self.vocabulary.format_row(name) for name in ('gen3-older', 'gen3-newer', 'live/latest', 'unknown')]
        self.assertEqual(len(set(rows)), 4)
        with self.assertRaisesRegex(ValueError, 'no row'):
            self.vocabulary.format_row('gen3-january')
        ids = np.ones((4, 1, 29, 41), np.int64)
        ids[:, 0, shared.FORMAT_TOKEN, shared.FORMAT_COLUMN] = 0
        before = ids.copy()
        result = shared.apply_format_rows(ids, np.asarray(rows))
        np.testing.assert_array_equal(ids, before)
        self.assertEqual(result[:, 0, shared.FORMAT_TOKEN, shared.FORMAT_COLUMN].tolist(), rows)
        self.assertEqual(int((result != before).sum()), 4)
        for bad in (lambda: shared.apply_format_rows(result, np.asarray(rows)),
                    lambda: shared.apply_format_rows(ids, np.zeros(4, np.int64)),
                    lambda: shared.apply_format_rows(ids[:, :, :28], np.asarray(rows))):
            with self.assertRaises(ValueError):
                bad()


class DeclarationTests(unittest.TestCase):
    """The new plan fields, on the compact plan and declaration reader of the worker fixture."""

    def setUp(self):
        import test_v5_run_token_backward as plan_tests
        self.fixture = plan_tests.PlanTests()
        self.addCleanup(self.fixture.doCleanups)
        self.fixture.setUp()
        self.plan = self.fixture.compact

    def test_declared_options_round_trip_and_undeclared_plans_keep_their_bytes(self):
        original = self.plan.manifest()
        self.assertFalse(DECLARATION_KEYS & set(original))
        self.assertEqual(self.fixture.read(self.fixture.declaration(self.plan)), self.plan)
        for changes in (dict(lr_trunk='wsd'), dict(fork_tail_end_lr=2.5e-5), dict(learner_matmul_precision='high'),
                        dict(learner_matmul_precision='highest', lr_trunk='wsd')):
            with self.subTest(changes=changes):
                declared = replace(self.plan, **changes)
                self.assertEqual(declared.manifest(), dict(original, **changes))
                self.assertEqual(self.fixture.read(self.fixture.declaration(declared)), declared)

    def test_malformed_options_and_literal_plans_are_refused(self):
        for changes in (dict(lr_trunk='constant'), dict(lr_trunk=True), dict(fork_tail_end_lr=0.),
                        dict(fork_tail_end_lr=1), dict(fork_tail_end_lr=float('nan')),
                        dict(learner_matmul_precision='medium'), dict(learner_matmul_precision=True),
                        dict(lr_trunk='wsd', fork_tail_end_lr=2.5e-5),
                        dict(learner_matmul_precision='high', learner_token_backward=state.FIXED_ROLE_FP32)):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                replace(self.plan, **changes)
        for changes in (dict(lr_trunk='wsd'), dict(learner_matmul_precision='highest')):
            with self.subTest(literal=changes), self.assertRaisesRegex(ValueError, 'compact plan'):
                replace(self.fixture.recipe, **changes)

    def test_a_mixture_plan_round_trips_and_the_worker_refuses_a_single_source_runtime(self):
        from pokezero import v5_worker
        with lineages():
            mixture = mixture_for(self.plan.model)
            declared = replace(self.plan, set_source_mixture=mixture, mechanics_revision=MECHANICS)
            document = self.fixture.declaration(declared)
            self.assertEqual(document[mixtures.SHA_KEY], mixture.sha256)
            self.assertEqual(self.fixture.read(document), declared)
            document[mixtures.SHA_KEY] = '0' * 64
            with self.assertRaisesRegex(ValueError, 'digest'):
                self.fixture.read(document)
            self.assertIs(type(replace(declared, discount=1).discount), float)   # normalized as on any plan
            for changes in (dict(mechanics_revision=None), dict(set_posterior_law=3), dict(set_source=HISTORICAL),
                            dict(run_id=''), dict(watchdog=None), dict(discount=2.),   # the original validation still runs
                            dict(set_source_mixture=mixture_for(self.plan.model, category_vocab_size=5))):
                with self.subTest(changes=sorted(changes)), self.assertRaises(ValueError):
                    replace(declared, **changes)
            path = self.fixture.root / 'mixture.json'
            path.write_text(json.dumps(declared.manifest()))
            with self.assertRaisesRegex(ValueError, 'a mixture runtime has exactly its own keys'):
                v5_worker.load_inputs(declaration=str(path), arm='B0', enable_v5=True,
                    expected_declaration_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                    runtime=self.fixture.runtime_record['path'],
                    expected_runtime_sha256=self.fixture.runtime_record['sha256'])

    def test_a_launch_states_the_trunk_and_floor_its_plan_declares(self):
        check = state.check_declared_learner_options
        check(self.plan, lr_trunk=None, fork_tail_end_lr=None)
        check(self.plan, lr_trunk='wsd', fork_tail_end_lr=None)
        trunk, tail = replace(self.plan, lr_trunk='wsd'), replace(self.plan, fork_tail_end_lr=2.5e-5)
        check(trunk, lr_trunk='wsd', fork_tail_end_lr=None)
        check(tail, lr_trunk=None, fork_tail_end_lr=2.5e-5)
        for plan, floor in ((trunk, None), (tail, None), (tail, 2e-5)):
            with self.assertRaisesRegex(ValueError, 'every launch needs'):
                check(plan, lr_trunk=None, fork_tail_end_lr=floor)

    def test_matmul_flag_plan_runtime_and_torch_must_agree(self):
        plain, high = self.plan, replace(self.plan, learner_matmul_precision='high')
        check = state.check_learner_matmul
        self.assertIsNone(check(plain, None, None, 'high'))
        self.assertEqual(check(plain, 'highest', 'highest', 'highest'), 'highest')
        self.assertEqual(check(high, 'high', 'high', 'high'), 'high')
        for case in ((plain, 'high', 'high', 'high'), (high, None, 'high', 'high'), (high, 'highest', 'highest', 'highest'),
                     (high, 'high', 'highest', 'high'), (high, 'high', 'high', 'highest'), (plain, 'medium', None, None)):
            with self.subTest(case=case[1:]), self.assertRaises(ValueError):
                check(*case)
        state.check_runtime_matmul(plain, dict(precision_policy=dict(torch_matmul='high')))
        with self.assertRaisesRegex(ValueError, 'runtime document'):
            state.check_runtime_matmul(high, dict(precision_policy=dict(torch_matmul='highest')))

    def test_the_fused_launch_sets_and_records_only_a_stated_precision(self):
        from gpu_engine import v2_fused
        path = self.fixture.root / 'policy.json'
        path.write_text(json.dumps(dict(precision_policy=dict(torch_matmul='high'))))
        args = NS(runtime=str(path), runtime_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                  learner_matmul_precision='high')
        current = ['highest']   # stands in for Torch's process-wide setting
        fake = NS(set_float32_matmul_precision=lambda value: current.__setitem__(0, value),
                  get_float32_matmul_precision=lambda: current[0])
        context = dict(plan=replace(self.plan, learner_matmul_precision='high'), declared=dict(a=1))
        self.assertEqual(v2_fused.select_learner_matmul(context, args, fake), 'high')
        self.assertEqual((current, context['declared']), (['high'], dict(a=1, learner_matmul_precision='high')))
        args.runtime_sha256 = '0' * 64
        with self.assertRaisesRegex(ValueError, 'changed after its binding'):
            v2_fused.select_learner_matmul(context, args, fake)
        current[0] = 'highest'
        plain = dict(plan=self.plan, declared=dict(a=1))
        args.learner_matmul_precision = None
        self.assertIsNone(v2_fused.select_learner_matmul(plain, args, fake))
        self.assertEqual((current, plain['declared']), (['highest'], dict(a=1)))


class FusedOptionTests(unittest.TestCase):
    CHILD = ('--cooldown-child', 'parent', '--cooldown-parent-sha256', 'a' * 64)
    UNGATED = (*CHILD, '--declaration', 'd.json', '--fork-mode', 'specialize')
    GATE, TRUNK = ('--fork-parent-games', '150000000'), ('--fork-parent-identity', 'b' * 64)
    SPECIALIZE = (*UNGATED, *GATE, *TRUNK)
    TAIL = ('--fork-linear-tail', '--fork-tail-end-lr', '2.5e-5')

    def parse(self, *options):
        from gpu_engine.v2_fused import parse_args
        with contextlib.redirect_stderr(io.StringIO()):
            return parse_args(['--reference-run', 'reference', '--out', 'output', '--lr-start', 'sqrt',
                               '--lr-warmup-updates', '8000', '--campaign-anneal', *options])

    def test_defaults_keep_the_original_campaign(self):
        from gpu_engine.v2_fused import base_campaign_of
        args = self.parse()
        self.assertEqual((args.lr_trunk, args.fork_linear_tail, args.fork_mode, args.learner_matmul_precision),
                         (None, False, 'cooldown', None))
        self.assertEqual(base_campaign_of(args), CampaignSchedule())
        for name in ('wsd', 'constant'):
            trunk = self.parse('--lr-trunk', name)
            self.assertEqual(trunk.lr_trunk, 'wsd')
            self.assertTrue(is_stable_trunk(base_campaign_of(trunk)))

    def test_valid_forks_parse(self):
        self.assertEqual(self.parse(*self.CHILD, *self.TAIL).fork_tail_end_lr, 2.5e-5)
        self.parse(*self.SPECIALIZE, '--fork-optimizer', 'carry', '--fork-lr-schedule', 'carry', *self.TAIL)
        self.parse(*self.SPECIALIZE, '--fork-optimizer', 'reset', '--fork-lr-schedule', 'reset', '--lr-trunk', 'wsd')
        self.parse(*self.SPECIALIZE, '--fork-optimizer', 'reset', '--fork-lr-schedule', 'reset', '--lr-decay',
                   'polynomial:end_game=10000000,end_fraction=0.2,exponent=1.0')

    def test_incomplete_or_conflicting_options_are_refused(self):
        both = ('--fork-optimizer', 'carry', '--fork-lr-schedule')
        for options in (self.TAIL, (*self.CHILD, '--fork-linear-tail'), (*self.CHILD, '--fork-tail-end-lr', '1e-5'),
                        (*self.CHILD, '--fork-linear-tail', '--fork-tail-end-lr', '0'),
                        (*self.CHILD, '--fork-linear-tail', '--fork-tail-floor-fraction', '1'),
                        (*self.CHILD, *self.TAIL, '--fork-tail-floor-fraction', '.2'),
                        (*self.CHILD, *self.TAIL, '--fork-lr', '1e-5', '--fork-hold-games', '1', '--fork-final-lr', '1e-6'),
                        (*self.CHILD, '--lr-trunk', 'wsd'), (*self.CHILD, '--fork-optimizer', 'carry'),
                        ('--lr-trunk', 'cosine'), ('--learner-matmul-precision', 'medium'), self.SPECIALIZE,
                        (*self.SPECIALIZE, *both, 'carry'), (*self.SPECIALIZE, *both, 'reset', *self.TAIL),
                        (*self.SPECIALIZE, *both, 'reset', '--frozen-opponent'),
                        (*self.CHILD, '--fork-mode', 'specialize', *both, 'reset')):
            with self.subTest(options=options), self.assertRaises(SystemExit):
                self.parse(*options)

    def test_a_specialize_launch_names_its_parent_gate_and_trunk(self):
        reset = ('--fork-optimizer', 'reset', '--fork-lr-schedule', 'reset', '--lr-trunk', 'wsd')
        args = self.parse(*self.SPECIALIZE, *reset)
        self.assertEqual((args.fork_parent_games, args.fork_parent_identity), (150_000_000, 'b' * 64))
        for options in ((), self.GATE, self.TRUNK, ('--fork-parent-games', '0', *self.TRUNK),
                        (*self.GATE, '--fork-parent-identity', 'trunk')):
            with self.subTest(options=options), self.assertRaises(SystemExit):
                self.parse(*self.UNGATED, *reset, *options)
        for options in (self.GATE, self.TRUNK):   # a cooldown child has its own gate rules
            with self.subTest(cooldown=options), self.assertRaises(SystemExit):
                self.parse(*self.CHILD, *self.TAIL, *options)


class SpecializeParentTests(unittest.TestCase):
    """The committed-ledger reader behind --fork-mode specialize, on synthetic ledgers."""

    def test_the_committed_parent_is_resolved_and_bad_parents_refused(self):
        from gpu_engine import v2_fused
        from pokezero import v5_run

        def batch(start):
            return [dict(games=dict(game_count=20, stream_start=start, identity_seed_start=start, team_start=2 * start),
                         constructor_seed=start, sampling_seed=start, gender_root_start=start)]

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            policy = dict(scaling='sqrt', warmup_updates=1)
            # Three declared rounds of 20 games, of which two are committed.
            declaration = dict(iterations=[batch(0), batch(20), batch(40)], set_source=HISTORICAL, mechanics_revision=MECHANICS,
                               run_id='trunk', pool_sha256='7' * 64, train=dict(learning_rate=1e-4))
            identity = state.declaration_identity(declaration)
            (root / 'declaration.json').write_text(v5_run._json(declaration))
            snapshots = [v5_run.Snapshot(i, f'c{i}.pt', f'{i + 2:064x}', f'a{i}.npz', f'{i + 9:064x}', 'e' * 64)
                         for i in (-1, 0, 1)]
            ledger = dict(snapshots=[asdict(item) for item in snapshots], lr_start=policy, row_order='file',
                          declaration_sha256=v5_run._sha(declaration), reports=[dict(iteration=i, training=dict(
                              steps=5 * (i + 1), rows=7 * (i + 1),
                              lr_start=dict(declared_window=dict(end_game=20 * (i + 1))))) for i in range(2)])

            def resolve(digest=snapshots[1].checkpoint_sha256, start=100, lr_policy=policy, carry=True, games=20,
                        trunk=identity, child_smoke=False, **changes):
                (root / 'state.json').write_text(v5_run._json(dict(ledger, **changes)))
                return v2_fused.specialize_parent(root, digest, lr_policy, carry_schedule=carry, parent_games=games,
                    parent_declaration_identity=trunk, child_declaration=dict(iterations=[batch(start)], smoke=child_smoke),
                    parent_declaration_path=root / 'declaration.json')

            parent = resolve()
            self.assertEqual((parent['snapshot'], parent['origin']), (snapshots[1], (5, 7, 20)))
            self.assertEqual(parent['declaration'], dict(set_source=HISTORICAL, mechanics_revision=MECHANICS,
                set_posterior_law=None, v5_calc_sha256=None, set_source_mixture=None))
            other = dict(policy, warmup_updates=2)
            resolve(lr_policy=other, carry=False)
            resolve(start=60)   # the first address past the whole declared trunk
            self.assertEqual(resolve(digest=snapshots[2].checkpoint_sha256, games=40)['origin'], (10, 14, 40))
            # A launch may replace the train section; anything else makes another trunk.
            launched = dict(declaration, train=dict(learning_rate=2e-4))
            self.assertNotEqual(v5_run._sha(launched), v5_run._sha(declaration))
            self.assertEqual(state.declaration_identity(launched), identity)
            another = [state.declaration_identity(dict(declaration, **change)) for change in (
                dict(run_id='other'), dict(pool_sha256='8' * 64), dict(iterations=declaration['iterations'][:2]))]
            self.assertEqual(len({identity, *another}), 4)
            misstated = json.loads(json.dumps(ledger['reports']))
            misstated[1]['training']['lr_start']['declared_window']['end_game'] = 20
            for pattern, options in (*(('not the intended trunk', dict(trunk=value)) for value in another),
                                     ('requested parent gate of 40', dict(games=40)),
                                     ('requested parent gate of 20', dict(digest=snapshots[2].checkpoint_sha256)),
                                     ('requested parent gate of 20', dict(digest=snapshots[2].checkpoint_sha256,
                                                                          reports=misstated)),
                                     ('reuses a committed or reserved', dict(start=40)),    # declared, not yet committed
                                     ('reuses a committed or reserved', dict(start=59))):
                with self.subTest(pattern=pattern, options=options), self.assertRaisesRegex(ValueError, pattern):
                    resolve(**options)
            [record] = v2_fused.training_lineage(root, None)
            self.assertEqual(record, dict(run_id='trunk', pool_sha256='7' * 64, team_rows=[0, 120],
                                          declaration_identity=identity))
            for pattern, options in (('one committed parent round', dict(digest='f' * 64)),
                                     ('one committed parent round', dict(digest=snapshots[0].checkpoint_sha256)),
                                     ('not itself a fork', dict(cooldown_parent=dict(x=1))),
                                     ('LR-start policy', dict(lr_policy=other)),
                                     ('reuses', dict(start=1))):
                with self.subTest(pattern=pattern), self.assertRaisesRegex(ValueError, pattern):
                    resolve(**options)

            binding = state.specialize_binding(parent, optimizer='carry', lr_schedule='reset')
            self.assertEqual((binding['parent_games'], binding['parent_declaration_identity']), (20, identity))
            self.assertEqual(json.loads(json.dumps(binding)), binding)
            self.assertIsNone(state.read_specialize_receipt(root, binding, committed=False))
            with self.assertRaisesRegex(ValueError, 'original initializer receipt'):
                state.read_specialize_receipt(root, binding, committed=True)

            with self.assertRaisesRegex(ValueError, 'smoke child'):
                resolve(child_smoke=True)
            # Keep the selected checkpoint at 20 games. The entire declaration determines the horizon.
            short = json.loads(json.dumps(declaration))
            short['iterations'][-1][0]['games']['game_count'] = 40_000 - 40
            for smoke_parent in (dict(declaration, smoke=True), short):
                (root / 'declaration.json').write_text(v5_run._json(smoke_parent))
                with self.subTest(parent=smoke_parent), self.assertRaisesRegex(ValueError, 'smoke parent'):
                    resolve(trunk=state.declaration_identity(smoke_parent), declaration_sha256=v5_run._sha(smoke_parent))


@restore_after_each_test
@unittest.skipIf(torch is None, 'requires optional local Torch')
class SpecializeSmokeTests(unittest.TestCase):
    """Tiny end to end: a mixture trunk is trained and saved, specialized onto a target set source, exported as the
    child's first actor, trained, saved and resumed."""

    @classmethod
    def setUpClass(cls):
        from pokezero import v2_trainer as v2, v5_training as v5
        from pokezero.v5_contract import LabelVocabulary
        from test_v2_lr_start import fixture
        cls.v2, cls.v5 = v2, v5
        torch.set_num_threads(1)
        cls.model, cls.loss, cls.train, base, _ = fixture()
        labels = cls.model.label_vocabulary
        cls.target = replace(cls.model, label_vocabulary=LabelVocabulary('d' * 64, labels.moves, tuple(
            (name, count + 1) for name, count in labels.species_variants)))   # same axes, a longer set list
        cls.peak = scaled_peak_rate(cls.train.batch_size, 'sqrt')
        cls.config = replace(base, lr_start=LRStart('sqrt', 3), campaign=stable_trunk())
        cls.directory = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.directory.cleanup)
        cls.path = Path(cls.directory.name) / 'trunk.pt'
        with lineages(cls.target):
            cls.mixture = mixture_for(cls.model)
            cls.trunk = v2.create(cls.model, cls.loss, cls.train, cls.config, enable_v5=True, self_moves=True,
                                  set_source_mixture=cls.mixture, mechanics_revision=MECHANICS)
            cls.report = v2.Trainer(cls.trunk).train(cls.store(cls.model, 0), window=v5.DeclaredGameWindow(0, 20, 40))
            cls.receipt = v2.save_checkpoint(cls.path, cls.trunk, run_declaration=(None, MECHANICS, None, None))

    @classmethod
    def store(cls, model, slot):
        """Fixture rows, labelled under ``model``'s own label vocabulary (the axes are the same)."""
        from test_v2_trainer import varied_batch
        tensors = cls.v5._training_tensors(varied_batch(seed=910 + slot), cls.model, 'cpu')
        return cls.v2.row_store(dict(tensors, label_vocabulary_sha256=model.label_vocabulary.sha256), model, cls.loss,
                                segments=(5, 4), store_id=f'foundation-{slot}')

    def setUp(self):
        torch.set_num_threads(1)
        patched = lineages(self.target)
        patched.start()
        self.addCleanup(patched.stop)

    def specialize(self, optimizer='reset', lr_schedule='reset', **changes):
        parent = dict(set_source=None, set_source_mixture=self.mixture, mechanics_revision=MECHANICS,
                      set_posterior_law=None, v5_calc_sha256=None)
        options = dict(parent_checkpoint_sha256=self.receipt['sha256'], parent_declaration=parent, optimizer=optimizer,
                       lr_schedule=lr_schedule, model_config=self.target, loss_config=self.loss, train_config=self.train,
                       v2_config=self.config, device='cpu', self_moves=True, set_source=TARGET,
                       mechanics_revision=MECHANICS)
        if lr_schedule == 'carry':
            options.update(v2_config=replace(self.config, campaign=None), start_game=20, end_game=40,
                           linear_tail=self.peak / 4)
        return self.v2.load_specialized(self.path, **dict(options, **changes))

    def assert_parent_weights(self, runtime):
        for name, value in self.trunk.model.state_dict().items():
            self.assertTrue(torch.equal(value, runtime.model.state_dict()[name]), name)

    def test_trunk_holds_the_peak_and_records_its_mixture(self):
        rates = [update['learning_rate'] for update in self.report['updates']]
        self.assertAlmostEqual(rates[0], self.peak / 3, delta=1e-15)
        self.assertEqual(set(rates[2:]), {self.peak})
        metadata = self.v2._v5_metadata(self.trunk)
        self.assertEqual(mixtures.read_declaration(metadata), self.mixture)
        plain = self.v2.create(self.model, self.loss, self.train, self.config, enable_v5=True, self_moves=True)
        self.assertFalse(DECLARATION_KEYS & set(self.v2._v5_metadata(plain)))

    def test_the_scratch_receipt_records_the_seed_that_made_the_weights(self):
        from gpu_engine import v2_fused
        train = replace(self.train, seed=self.train.seed + 5)
        plan = NS(model=self.model, loss=self.loss, train=train, self_moves=True, mechanics_revision=MECHANICS,
                  set_source_mixture=self.mixture, selection_seed=train.seed + 1)
        binding = v2_fused.mixture_scratch_binding(plan, 'a' * 64)
        self.assertEqual(binding['weights_seed'], train.seed)
        torch.manual_seed(12345)   # the ambient stream has no part in it
        made = v2_fused.create_mixture_scratch(plan, self.config, binding).model.state_dict()

        def weights(seed):
            return self.v2.create(self.model, self.loss, replace(train, seed=seed), self.config, enable_v5=True,
                                  self_moves=True).model.state_dict()
        same = lambda other: all(torch.equal(value, other[name]) for name, value in made.items())
        self.assertTrue(same(weights(binding['weights_seed'])))
        self.assertFalse(same(weights(plan.selection_seed)))
        with self.assertRaisesRegex(ValueError, 'the receipt records'):
            v2_fused.create_mixture_scratch(plan, self.config, dict(binding, weights_seed=plan.selection_seed))

    def test_reset_starts_a_fresh_clock_and_optimizer_with_the_parent_weights(self):
        child = self.specialize()
        self.assert_parent_weights(child)
        self.assertEqual((child.steps, child.rows, child.window, child.set_source, child.set_source_mixture),
                         (0, 0, None, TARGET, None))
        self.assertFalse(child.optimizer.state_dict()['state'])

    def test_carry_keeps_moments_and_clock_into_a_linear_tail(self):
        child = self.specialize('carry', 'carry')
        self.assert_parent_weights(child)
        self.assertEqual((child.steps, child.rows, child.window), (self.trunk.steps, self.trunk.rows, self.trunk.window))
        old, new = (item.optimizer.state_dict()['state'] for item in (self.trunk, child))
        self.assertEqual(old.keys(), new.keys())
        for key in old:
            for name in ('step', 'exp_avg', 'exp_avg_sq'):
                self.assertTrue(torch.equal(old[key][name], new[key][name]))
        report = self.v2.Trainer(child).train(self.store(self.target, 1), window=self.v5.DeclaredGameWindow(20, 40, 40))
        rates = [update['learning_rate'] for update in report['updates']]
        self.assertEqual(rates[0], self.peak)
        self.assertTrue(all(a > b > self.peak / 4 for a, b in zip(rates, rates[1:])))

    def test_end_to_end_specialize_export_train_and_resume(self):
        from gpu_engine import v2_fused
        from pokezero.v5_run import Snapshot
        original = self.path.read_bytes()
        plan = NS(self_moves=True, set_source=TARGET, mechanics_revision=MECHANICS, set_posterior_law=None)
        declaration = (TARGET, MECHANICS, None, None)
        for optimizer, schedule, games in (('reset', 'reset', (0, 20)), ('carry', 'carry', (20, 40))):
            with self.subTest(optimizer=optimizer, schedule=schedule), tempfile.TemporaryDirectory() as directory:
                out = Path(directory)
                (out / 'artifacts').mkdir()
                child = self.specialize(optimizer, schedule)
                binding = dict(fork_mode='specialize', optimizer=optimizer, lr_schedule=schedule)
                first = v2_fused.publish_specialized_initializer(out, child, plan, binding, None, model_sha256='e' * 64,
                                                                 run_declaration=declaration)
                self.assertEqual(first.iteration, -1)
                self.assertEqual(v2_fused.sha(out / first.archive), first.archive_sha256)
                self.assertEqual(Snapshot(**state.read_specialize_receipt(out, binding, committed=True)), first)
                with self.assertRaisesRegex(ValueError, 'different parent'):
                    state.read_specialize_receipt(out, dict(binding, optimizer='other'), committed=True)
                before = {name: value.clone() for name, value in child.model.state_dict().items()}
                self.v2.Trainer(child).train(self.store(self.target, 1),
                                             window=self.v5.DeclaredGameWindow(*games, 40))
                self.assertTrue(any(not torch.equal(before[name], value)
                                    for name, value in child.model.state_dict().items()))
                path = out / 'artifacts' / 'train-0.pt'
                receipt = self.v2.save_checkpoint(path, child, run_declaration=declaration)
                resumed = self.v2.load_checkpoint(path, enable_v5=True, expected_self_moves=True, set_source=TARGET,
                    mechanics_revision=MECHANICS, expected_checkpoint_sha256=receipt['sha256'],
                    expected_model_config=self.target)
                self.assertEqual((resumed.steps, resumed.v2_config), (child.steps, child.v2_config))
        self.assertEqual(self.path.read_bytes(), original)

    def test_a_plain_resume_still_refuses_to_change_the_set_source(self):
        with self.assertRaises(ValueError):
            self.v2.load_checkpoint(self.path, enable_v5=True, expected_self_moves=True, set_source=TARGET,
                                    mechanics_revision=MECHANICS)
        with tempfile.TemporaryDirectory() as directory, self.assertRaisesRegex(ValueError, 'specialize the checkpoint'):
            self.v2.export_actor(self.path, Path(directory) / 'actor.npz', expected_self_moves=True,
                                 expected_mechanics_revision=MECHANICS, expected_set_posterior_law=None)
        # The frozen exporter, called directly, refuses it too: by the registered category binding this fixture shares
        # with its target, or else because a mixture has a mechanics revision and no set source.
        from gpu_engine import v5_model
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory) / 'actor.npz'
            with self.assertRaisesRegex(ValueError, 'the artifact does not declare|the default set source on mechanics'):
                v5_model.export(self.path, out, expected_checkpoint_sha256=self.receipt['sha256'], enable_v5=True,
                                self_moves=True, expected_mechanics_revision=MECHANICS, expected_set_posterior_law=None)
            self.assertFalse(out.exists())

    def test_vocabulary_shape_and_architecture_mismatches_fail_closed(self):
        labels = self.target.label_vocabulary
        cases = {
            'category_vocab_size': dict(model_config=replace(self.target, category_vocab_size=129)),
            'category_vocabulary_sha256': dict(model_config=replace(self.target, category_vocabulary_sha256='f' * 64)),
            'width': dict(model_config=replace(self.target, width=32)),
            'layers': dict(model_config=replace(self.target, layers=2)),
            'expert_width': dict(model_config=replace(self.target, expert_width=16)),
            'other moves or species': dict(model_config=replace(self.target, label_vocabulary=replace(
                labels, moves=tuple(reversed(labels.moves))))),
        }
        for pattern, changes in cases.items():
            with self.subTest(case=pattern), self.assertRaisesRegex(ValueError, pattern):
                self.specialize(**changes)

    def test_undeclared_or_inconsistent_transfers_are_refused(self):
        wrong = dict(set_source=None, set_source_mixture=mixture_for(self.model, sampling_seed=8),
                     mechanics_revision=MECHANICS, set_posterior_law=None, v5_calc_sha256=None)
        for changes in (dict(optimizer='keep'), dict(set_source=None), dict(parent_declaration=wrong),
                        dict(parent_declaration={}), dict(parent_checkpoint_sha256='0' * 64),
                        dict(linear_tail=self.peak / 4), dict(lr_schedule='carry', linear_tail=None),
                        dict(lr_schedule='carry', linear_tail=0.), dict(lr_schedule='carry', start_game=19),
                        dict(self_moves=False)):
            with self.subTest(changes=sorted(changes)), self.assertRaises(ValueError):
                self.specialize(**changes)

    def test_an_undeclared_single_meta_trunk_cools_to_the_floor(self):
        v2 = self.v2
        runtime = v2.create(self.model, self.loss, self.train, self.config, enable_v5=True, self_moves=True)
        v2.Trainer(runtime).train(self.store(self.model, 0), window=self.v5.DeclaredGameWindow(0, 20, 40))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'plain.pt'
            receipt = v2.save_checkpoint(path, runtime)
            child = v2.load_campaign_cooldown(path, parent_checkpoint_sha256=receipt['sha256'], start_game=20, end_game=40,
                linear_tail=self.peak / 5, enable_v5=True, expected_self_moves=True)
            state.check_linear_tail_resume(child.v2_config.campaign.cooldown, self.peak / 5)
            self.assertIsNone(child.set_source)


if __name__ == '__main__':
    unittest.main()
