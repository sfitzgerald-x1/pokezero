"""The declared opponent pool (pokezero.opponent_pool, v5_run.Plan.opponent_pool, v2_fused --frozen-outsiders) and the
restart receipt of the persistent compilation cache (gpu_engine.restart_compilation_cache, --restart-cache).

Both are opt-in: the defaults' unchanged behaviour is asserted beside each. CPU only."""
from dataclasses import replace
import functools
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

import numpy as np

from gpu_engine import atomic_compilation_cache, restart_compilation_cache as restart, v2_collector, v2_distributed, v2_fused
from pokezero import opponent_pool as pools, v5_run as run
import test_v2_fused_deferred as fused_tests         # module imports, so unittest does not collect their cases here too
import test_v5_run_token_backward as plan_tests
from _torch_state import torch_state_module_setup

setUpModule = torch_state_module_setup()             # the fused fixture changes Torch's thread count

ROOT = Path(__file__).resolve().parents[1]
MODEL = 'a' * 64
RULE = pools.DIVERSE_32_8R_16A_8F
ROUNDS_IN_HALF_MILLION = 25                          # 20,000 games a round


@functools.lru_cache(maxsize=None)
def snapshot(iteration):
    digest = f'{iteration + 2:064x}'
    return run.Snapshot(iteration, f'full-{iteration}', digest, f'actor-{iteration}', digest, MODEL)


def outsiders(count=8, model=MODEL):
    sha = lambda text: hashlib.sha256(text.encode()).hexdigest()
    return tuple(pools.FrozenOutsider(f'anchor-{k}', sha(f'archive {k}'), sha(f'checkpoint {k}'), model) for k in range(count))


def pool(model=MODEL):
    return pools.OpponentPool(RULE, outsiders(model=model))


def campaign(**fields):
    """A plan as the history functions read it. By default it is the existing 24 recent + 8 aged campaign rule."""
    return NS(**dict(dict(compact=True, model=NS(arm='B'), historical_fraction=.5, historical_window=32,
                          historical_anchor_slots=8, selection_seed=7), **fields))


def diverse(**fields):
    return campaign(historical_anchor_slots=0, opponent_pool=pool(), **fields)


def history(completed):
    """(current, past) after ``completed`` rounds. Iteration -1 is the initializer."""
    return snapshot(completed - 1), tuple(snapshot(i) for i in range(-1, completed - 1))


def share_outside_the_last_half_million(plan, completed):
    current, past = history(completed)
    window = run.opponent_history(plan, current, past)
    outside = [slot for slot in window if slot is not None and (
        slot.iteration is None or current.iteration - slot.iteration >= ROUNDS_IN_HALF_MILLION)]
    return plan.historical_fraction * len(outside) / len(window)


class SlotTests(unittest.TestCase):
    def test_a_mature_pool_has_exactly_8_recent_16_aged_and_8_frozen_slots(self):
        current, past = history(8300)
        window = run.opponent_history(diverse(), current, past)
        self.assertEqual(len(window), 32)
        self.assertEqual(window[16:24], past[-8:])
        self.assertEqual(window[24:], outsiders())
        ages = [current.iteration - slot.iteration for slot in reversed(window[:16])]
        self.assertEqual(ages, list(pools.RULES[RULE].aged_rounds))     # 8300 is on a boundary, so the ages are exact
        self.assertEqual(len({slot.archive_sha256 for slot in window}), 32)

    def test_aged_checkpoints_sit_on_boundaries_and_are_at_most_49_rounds_older_than_declared(self):
        for completed in (8301, 8325, 8349):
            current, past = history(completed)
            window = run.opponent_history(diverse(), current, past)
            for age, slot in zip(pools.RULES[RULE].aged_rounds, reversed(window[:16])):
                with self.subTest(completed=completed, age=age):
                    self.assertEqual((slot.iteration + 1) % 50, 0)
                    self.assertIn(current.iteration - slot.iteration - age, range(50))

    def test_every_slot_keeps_its_share_from_the_first_round(self):
        for completed, recent, aged in ((0, 0, 0), (1, 0, 0), (4, 3, 0), (9, 8, 0), (50, 8, 0), (100, 8, 1), (200, 8, 3)):
            with self.subTest(completed=completed):
                current, past = history(completed)
                window = run.opponent_history(diverse(), current, past, warmup_floor=0)
                self.assertEqual(len(window), 32)
                self.assertEqual(sum(slot is not None for slot in window[16:24]), recent)
                self.assertEqual(sum(slot is not None for slot in window[:16]), aged)
                self.assertEqual(window[24:], outsiders())

    def test_checkpoints_before_the_warmup_floor_are_never_selected(self):
        current, past = history(400)
        window = run.opponent_history(diverse(), current, past, warmup_floor=250)
        own = [slot.iteration for slot in window[:24] if slot is not None]
        self.assertTrue(own)
        self.assertGreaterEqual(min(own), 250)

    def test_games_outside_the_last_half_million(self):
        self.assertEqual(share_outside_the_last_half_million(diverse(), 8300), .375)
        self.assertEqual(share_outside_the_last_half_million(diverse(), 5000), .34375)   # 100M: two ages are not reached
        self.assertEqual(share_outside_the_last_half_million(campaign(), 5000), .109375)
        self.assertEqual(share_outside_the_last_half_million(campaign(), 8300), .125)

    def test_the_planner_draws_the_declared_share(self):
        plan = diverse()
        current, past = history(8300)
        window = run.opponent_history(plan, current, past)
        draws = 20_000
        frozen = {item.archive_sha256 for item in outsiders()}
        outside = drawn = 0
        for k in range(draws):
            opponent = run.assignment(plan, NS(stream_id=k + 1), k, current, past, history=window)['opponent']
            drawn += opponent.archive_sha256 in frozen
            outside += opponent.iteration is None or current.iteration - opponent.iteration >= ROUNDS_IN_HALF_MILLION
        self.assertAlmostEqual(outside / draws, .375, delta=.015)
        self.assertAlmostEqual(drawn / draws, .125, delta=.01)

    def test_the_collector_layout_is_the_campaign_layout_from_round_zero(self):
        for completed in (0, 1, 30, 8300):
            current, past = history(completed)
            groups = []
            for plan in (diverse(), campaign()):
                selected = [slot.archive_sha256 for slot in v2_fused.history_window(plan, current, past) if slot is not None]
                slots = v2_fused.collector_history_slots(plan, len(selected))
                groups.append(v2_collector.canonical_groups(current.archive_sha256, selected, slots=slots)[1])
            self.assertEqual(groups[0], groups[1])
            self.assertEqual(len(groups[0]), 65)

    def test_aged_actors_are_reloaded_only_at_boundaries(self):
        """Actor loads per round under main()'s retention: keep the next round's window and the current actor."""
        def loads(plan):
            counts, keep = {}, None
            for completed in range(8300, 8401):
                current, past = history(completed)
                needed = {slot.archive_sha256 for slot in run.opponent_history(plan, current, past) if slot is not None}
                if keep is not None:
                    counts[completed] = len(needed - keep)
                keep = needed | {current.archive_sha256}
            return counts
        new, old = loads(diverse()), loads(campaign())
        self.assertEqual({completed for completed, count in new.items() if count}, {8350, 8400})
        self.assertLessEqual(max(new.values()), 16)
        self.assertEqual(set(old.values()), {8})


class DeclarationTests(unittest.TestCase):
    def setUp(self):
        # The bound compact plan and worker reader of test_v5_run_token_backward, without collecting its tests.
        self.fixture = plan_tests.PlanTests('test_the_plan_spells_the_trainers_mode')
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)
        self.compact = self.fixture.compact
        self.pool = pool(run._sha(self.compact.model.metadata()))
        self.declared = replace(self.compact, opponent_pool=self.pool)

    def test_a_declared_pool_is_in_the_manifest_and_round_trips_through_the_worker(self):
        manifest = self.declared.manifest()
        self.assertEqual(manifest['opponent_rule'], pools.RULES[RULE].opponent_rule)
        table = manifest['opponent_pool']
        self.assertEqual((table['recent_slots'], table['aged_slots'], table['frozen_slots']), (8, 16, 8))
        self.assertEqual([item['label'] for item in table['frozen']], [f'anchor-{k}' for k in range(8)])
        loaded = self.fixture.read(self.fixture.declaration(self.declared))
        self.assertEqual(loaded, self.declared)

    def test_an_undeclared_plan_is_unchanged(self):
        manifest = self.compact.manifest()
        self.assertNotIn('opponent_pool', manifest)
        declared = self.declared.manifest()
        declared.pop('opponent_pool')
        self.assertEqual(dict(declared, opponent_rule=manifest['opponent_rule']), manifest)
        self.assertIsNone(self.fixture.read(self.fixture.declaration(self.compact)).opponent_pool)

    def test_the_plan_refuses_what_a_pool_cannot_be_combined_with(self):
        for plan, changes, pattern in (
                (self.compact, dict(historical_anchor_slots=8), 'exclusive'),
                (self.compact, dict(historical_window=16), 'needs historical_window 32'),
                (self.compact, dict(historical_fraction=0), 'historical'),
                (self.compact, dict(opponent_pool=pool()), 'model metadata differs'),
                (self.compact, dict(opponent_pool=self.pool.metadata()), 'typed opponent pool'),
                (self.fixture.recipe, {}, 'requires a compact plan')):
            with self.subTest(pattern=pattern), self.assertRaisesRegex(ValueError, pattern):
                replace(plan, **dict(dict(opponent_pool=self.pool), **changes))

    def test_the_loader_refuses_any_slot_table_but_the_registered_one(self):
        table = self.pool.metadata()
        frozen = table['frozen']
        cases = {
            'null': (None, 'exactly the fields'),
            'unknown rule': (dict(table, rule='other'), 'unknown opponent pool rule'),
            'missing field': ({k: v for k, v in table.items() if k != 'aged_rounds'}, 'exactly the fields'),
            'extra field': (dict(table, note=''), 'exactly the fields'),
            'slot count': (dict(table, recent_slots=9), 'differ from the registered rule'),
            'age': (dict(table, aged_rounds=[*table['aged_rounds'][:-1], 8250]), 'differ from the registered rule'),
            'seven outsiders': (dict(table, frozen=frozen[:7]), 'exactly 8 frozen outsiders'),
            'nine outsiders': (dict(table, frozen=[*frozen, dict(frozen[0], label='x')]), 'exactly 8 frozen outsiders'),
            'repeated archive': (dict(table, frozen=[*frozen[:7], dict(frozen[0], label='x')]), 'repeat a archive_sha256'),
            'repeated label': (dict(table, frozen=[*frozen[:7], dict(frozen[7], label='anchor-0')]), 'repeat a label'),
            'path in an outsider': (dict(table, frozen=[*frozen[:7], dict(frozen[7], path='x')]), 'exactly the fields'),
            'bad digest': (dict(table, frozen=[*frozen[:7], dict(frozen[7], archive_sha256='x')]), 'must be a SHA-256')}
        for name, (value, pattern) in cases.items():
            with self.subTest(case=name), self.assertRaisesRegex(ValueError, pattern):
                self.fixture.read(self.fixture.declaration(self.compact, opponent_pool=value))

    def test_a_rule_whose_slots_do_not_sum_to_32_cannot_be_registered(self):
        with self.assertRaisesRegex(ValueError, 'sum to 11, not 32'):
            pools.PoolRule('x', 'X', 8, (50,), 50, 2)
        for ages in ((), (50, 50), (75,), (100, 50)):
            with self.subTest(ages=ages), self.assertRaisesRegex(ValueError, 'aged slots'):
                pools.PoolRule('x', 'X', 8, ages, 50, 8)


def write_archives(directory):
    """Eight stand-in archives and the pool that names them by their bytes."""
    items = []
    for k in range(8):
        data = f'outsider archive {k}'.encode()
        digest = hashlib.sha256(data).hexdigest()
        (Path(directory) / f'{digest}.npz').write_bytes(data)
        items.append(pools.FrozenOutsider(f'anchor-{k}', digest, hashlib.sha256(b'checkpoint' + data).hexdigest(), MODEL))
    return pools.OpponentPool(RULE, tuple(items))


class FrozenOutsiderTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.archives = self.root / 'anchors'
        self.archives.mkdir()
        self.pool = write_archives(self.archives)

    def admit(self, declared=True, **changes):
        args = NS(**dict(dict(frozen_outsiders=str(self.archives), frozen_opponent=False, lanes=2048), **changes))
        return v2_fused.admit_frozen_outsiders(campaign(opponent_pool=self.pool if declared else None), args)

    def test_admission_needs_the_declaration_the_flag_the_lanes_and_intact_archives(self):
        self.assertEqual(self.admit(), self.archives.resolve())
        self.assertIsNone(self.admit(declared=False, frozen_outsiders=None))
        self.assertIsNone(v2_fused.admit_frozen_outsiders(NS(), NS()))     # a plan and arguments from before the option
        for changes, pattern in ((dict(declared=False), 'requires a declaration'),
                                 (dict(frozen_outsiders=None), 'requires --frozen-outsiders'),
                                 (dict(frozen_opponent=True), 'exclusive'), (dict(lanes=64), 'at least 65 lanes')):
            with self.subTest(pattern=pattern), self.assertRaisesRegex(ValueError, pattern):
                self.admit(**changes)
        path = self.archives / self.pool.frozen[3].archive
        path.write_bytes(b'other')
        with self.assertRaisesRegex(ValueError, 'anchor-3: archive bytes differ'):
            self.admit()
        path.unlink()
        with self.assertRaisesRegex(ValueError, 'anchor-3: archive .* is missing'):
            self.admit()

    def test_an_outsider_already_in_the_runs_history_is_refused(self):
        roots = {'f' * 64: self.root}
        v2_fused.add_outsider_roots(self.pool.frozen, self.archives, roots)
        self.assertEqual(len(roots), 9)
        with self.assertRaisesRegex(ValueError, "anchor-0 is already an actor of this run's own history"):
            v2_fused.add_outsider_roots(self.pool.frozen, self.archives, roots)

    def test_an_outsider_never_takes_the_initializer_exception(self):
        from gpu_engine.private_self_moves import check_run_actor
        outsider = self.pool.frozen[0]
        self.assertIsNone(outsider.iteration)
        with self.assertRaisesRegex(ValueError, 'self_moves'):
            check_run_actor({}, plan_self_moves=True, iteration=outsider.iteration, context='outsider')

    def construct(self, plan):
        """The real construct() with the device work stubbed: the planner's draws, the kinds and the layout are real."""
        from gpu_engine import v5_device_rollout as rollout
        games = run.GameRange('unit', 0, 4000, 1, 0, 0)
        plan.iterations = ((run.CampaignBatch(games, 1, 2, 3, 4, 5),),)
        plan.model = NS(arm='B', category_vocabulary_sha256='c', label_vocabulary=None)
        context = dict(plan=plan, prepared=NS(source_sha256='s'))
        backend = NS(_construct=lambda batch: np.zeros(1), declaration_sha256='d')
        with (patch.object(rollout, 'Bindings'), patch.object(rollout, 'actor_bank_from_assignments'),
              patch.object(v2_collector, 'roster_from_blocks', return_value=NS(device=np.zeros(1))) as roster):
            _, kinds, count = v2_fused.construct(context, backend, 0, snapshot(-1), (), None)
        return kinds, count, roster.call_args.kwargs

    def test_the_first_round_already_plays_the_outsiders_and_counts_them(self):
        kinds, count, layout = self.construct(campaign(historical_anchor_slots=0, opponent_pool=self.pool))
        self.assertEqual(count, 8)
        self.assertEqual(kinds['SELFPLAY'] + kinds['HISTORICAL'], 4000)
        self.assertEqual(kinds['FROZEN_OUTSIDER'], kinds['HISTORICAL'])     # nothing else exists yet
        self.assertAlmostEqual(kinds['FROZEN_OUTSIDER'] / 4000, .125, delta=.025)
        self.assertEqual(layout['archives'][1:9], tuple(item.archive_sha256 for item in self.pool.frozen))
        self.assertEqual(len(layout['groups']), 65)

    def test_the_default_rule_reports_the_original_kinds(self):
        kinds, count, _ = self.construct(campaign())
        self.assertEqual((kinds, count), (dict(SELFPLAY=4000, HISTORICAL=0), 0))

    def run_main(self, **options):
        """The real fused main() over the CPU fixture, with the pool put on its plan just before admission."""
        loaded, real_sha = [], v2_fused.sha

        def sha(path):
            loaded.append(Path(path))
            return real_sha(path)
        with (patch.object(v2_fused, 'check_declared_token_backward',
                           side_effect=lambda plan, args: setattr(plan, 'opponent_pool', self.pool)),
              patch.object(v2_fused, 'sha', sha)):
            phases = fused_tests.run_fixture(self.root, self.root / 'run', fused_options=(
                '--lanes', '65', '--frozen-outsiders', str(self.archives)), **options)
        return phases, [path.name for path in loaded if path.parent == self.archives.resolve()]

    def test_main_loads_every_outsider_once_per_process_and_again_after_a_restart(self):
        names = sorted(item.archive for item in self.pool.frozen)
        phases, loaded = self.run_main(limit=2)
        self.assertEqual((phases['exit'], phases['collect'], sorted(loaded)), (0, [0, 1], names))
        phases, loaded = self.run_main(limit=3)
        self.assertEqual((phases['exit'], phases['collect'], sorted(loaded)), (0, [2], names))

    def test_an_export_that_collides_with_an_outsider_leaves_the_committed_round_resumable(self):
        from gpu_engine import v5_model
        # Deferred evaluation gives each attempt its own artifact names, as a compact (production) run has.
        policy = run.EvaluationProtocol('c' * 64, 16, 'deferred', 'e' * 64)
        state, outsider, real_export = self.root / 'run' / 'state.json', self.pool.frozen[0], v5_model.export
        phases, _ = self.run_main(limit=1, evaluation=policy)
        self.assertEqual((phases['exit'], phases['collect']), (0, [0]))
        committed = state.read_bytes()

        def export(checkpoint, archive, **options):
            return dict(real_export(checkpoint, archive, **options), weights_archive_sha256=outsider.archive_sha256)
        with patch.object(v5_model, 'export', export), self.assertRaisesRegex(
                ValueError, 'exported by round 1 has the archive digest of frozen outsider anchor-0'):
            self.run_main(limit=2, evaluation=policy)
        self.assertEqual(state.read_bytes(), committed)
        phases, _ = self.run_main(limit=2, evaluation=policy)
        self.assertEqual((phases['exit'], phases['collect'], phases['state']), (0, [1], [2]))
        snapshots = json.loads(state.read_bytes())['snapshots']
        self.assertEqual([item['iteration'] for item in snapshots], [-1, 0, 1])
        self.assertNotIn(outsider.archive_sha256, [item['archive_sha256'] for item in snapshots])

    def test_an_exported_actor_with_its_own_digest_is_admitted(self):
        v2_fused.check_exported_actor('f' * 64, self.pool.frozen, 3)
        v2_fused.check_exported_actor('f' * 64, (), 3)                 # a run without a pool

    def test_main_refuses_a_missing_archive_before_any_round(self):
        (self.archives / self.pool.frozen[0].archive).unlink()
        with self.assertRaisesRegex(ValueError, 'anchor-0: archive .* is missing'):
            self.run_main(limit=1)
        self.assertFalse((self.root / 'run' / 'state.json').exists())

    def test_a_diagnostic_config_cannot_carry_a_pool(self):
        config = self.root / 'config.json'
        config.write_text(json.dumps(dict(opponent_pool=self.pool.metadata())))
        with self.assertRaisesRegex(ValueError, 'the config carries opponent_pool'):
            v2_fused.prepare(v2_fused.parse_args(['--config', str(config), '--reference-run', 'r', '--out', 'o']))


CHILD = '''
import json, sys
import jax, jax.numpy as jnp
from gpu_engine import atomic_compilation_cache, restart_compilation_cache as restart, v2_fused
assert atomic_compilation_cache.install()
cache = restart.RestartCache(v2_fused.parse_args(json.loads(sys.argv[1])), world_size=1)
admitted = cache.admit(verify_entries=True)
value = jnp.ones(7)
with cache.observe('layout') as observed:
    jax.jit(lambda x: jnp.sin(x) * 3 + 1).lower(value).compile()
print(json.dumps([admitted, cache.commit('layout', [observed.used])]))
'''


def entry_key(name):
    """A key of JAX's form: the module name and a SHA-256."""
    return f'jit_{name}-{hashlib.sha256(name.encode()).hexdigest()}'


class ReceiptTests(unittest.TestCase):
    """The pure checker: no cache, no launch."""

    def setUp(self):
        self.names = [entry_key(name) + '-cache' for name in ('one', 'two')]

    def entries(self, **changes):
        return [dict(dict(name=name, size=1, sha256='a' * 64), **changes) for name in self.names]

    def document(self, entries=None, ranks=None, layout='(65, 5000, 0.5)', **fields):
        record = dict(entries=self.entries() if entries is None else entries,
                      ranks=[list(self.names), list(self.names)] if ranks is None else ranks)
        return dict(dict(schema=restart.SCHEMA, identity=dict(world_size=2), device_kind='a device',
                         layouts={layout: record}), **fields)

    def test_a_well_formed_receipt_is_returned_unchanged(self):
        self.assertEqual(restart.check_receipt(self.document()), self.document())
        # Ranks may use different entries, as long as together they use exactly the recorded ones.
        self.assertTrue(restart.check_receipt(self.document(ranks=[self.names[:1], self.names[1:]])))

    def test_malformed_documents_are_refused(self):
        first, second = self.entries()
        name = self.names[0]
        cases = {
            'not an object': [],
            'extra field': self.document(note=''),
            'old schema': self.document(schema='pokezero.restart_cache.v1'),
            'no world size': self.document(identity={}),
            'boolean world size': self.document(identity=dict(world_size=True)),
            'empty device': self.document(device_kind=''),
            'padded device': self.document(device_kind=' a device'),
            'control character in the device': self.document(device_kind='a\ndevice'),
            'device is not text': self.document(device_kind=None),
            'no layouts': self.document(layouts={}),
            'empty layout name': self.document(layout=''),
            'blank layout name': self.document(layout='  '),
            'control character in the layout': self.document(layout='a\0b'),
            'layout without ranks': self.document(layouts={'x': dict(entries=[first])}),
            'no entries': self.document(entries=[]),
            'uppercase digest': self.document(entries=self.entries(sha256='A' * 64)),
            'short digest': self.document(entries=self.entries(sha256='a' * 63)),
            'digest with a newline': self.document(entries=self.entries(sha256='a' * 64 + '\n')),
            'not a hexadecimal digest': self.document(entries=self.entries(sha256='g' * 64)),
            'boolean size': self.document(entries=self.entries(size=True)),
            'zero size': self.document(entries=self.entries(size=0)),
            'repeated entry': self.document(entries=[first, second, dict(first)]),
            'conflicting repeated entry': self.document(entries=[first, second, dict(first, size=2)]),
            'one rank of two': self.document(ranks=[self.names]),
            'an empty rank': self.document(ranks=[self.names, []]),
            'a rank repeats a name': self.document(ranks=[self.names, [name, name]]),
            'a rank names an unrecorded entry': self.document(ranks=[self.names, ['other']]),
            'an entry no rank used': self.document(ranks=[[name], [name]])}
        for bad in ('one', '../' + name, name.replace('-cache', '-atime'), name.replace('-cache', ''), name + '\n',
                    'jit_one-' + 'A' * 64 + '-cache', 'a' * 64 + '-cache'):
            cases[f'entry name {bad!r}'] = self.document(entries=[dict(first, name=bad), second],
                                                         ranks=[[bad, self.names[1]]] * 2)
        for case, value in cases.items():
            with self.subTest(case=case), self.assertRaisesRegex(ValueError, 'restart cache receipt is malformed'):
                restart.check_receipt(value)

    def test_an_entry_shared_by_layouts_must_be_described_identically(self):
        value = self.document()
        record = value['layouts']['(65, 5000, 0.5)']
        value['layouts']['other'] = dict(record, entries=[dict(entry) for entry in record['entries']])
        self.assertTrue(restart.check_receipt(value))
        for change in (dict(size=2), dict(sha256='b' * 64)):
            value['layouts']['other']['entries'] = [dict(record['entries'][0], **change), record['entries'][1]]
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, 'conflicting evidence'):
                restart.check_receipt(value)

    def test_a_repeated_json_name_is_refused_not_overwritten(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / restart.RECEIPT
            self.assertIsNone(restart.read_receipt(path))
            text = json.dumps(self.document())
            path.write_text(text)
            self.assertEqual(restart.read_receipt(path), self.document())
            path.write_text(text.replace('"layouts": {', '"layouts": {"(65, 5000, 0.5)": {}, '))
            with self.assertRaisesRegex(ValueError, 'not valid JSON: an object repeats a name'):
                restart.read_receipt(path)


recorded_source_sha256 = functools.lru_cache(maxsize=None)(restart.source_sha256)   # hashes both packages: once is enough


class RestartCacheTests(unittest.TestCase):
    def setUp(self):
        from jax._src import lru_cache
        self.lru = lru_cache
        source = patch.object(restart, 'source_sha256', recorded_source_sha256)
        source.start()
        self.addCleanup(source.stop)
        self.assertTrue(atomic_compilation_cache.install())
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.entries, self.out = self.root / 'cache', self.root / 'run'
        self.entries.mkdir()
        self.out.mkdir()
        environment = patch.dict(os.environ, {restart.CACHE_ENV: str(self.entries)})
        environment.start()
        self.addCleanup(environment.stop)

    def argv(self, mode, *options):
        return ['--declaration', 'declaration.json', '--declaration-sha256', 'd' * 64, '--runtime', 'runtime.json',
                '--runtime-sha256', 'e' * 64, '--plan-arm', 'B0', '--reference-run', 'reference', '--out', str(self.out),
                *(() if mode is None else ('--restart-cache', mode)), *options]

    def cache(self, mode, *options, world_size=4):
        return restart.RestartCache(v2_fused.parse_args(self.argv(mode, *options)), world_size=world_size)

    def launch(self, mode, *options, world_size=4):
        """Every rank's admitted view of one launch, in rank order."""
        args = v2_fused.parse_args(self.argv(mode, *options))
        ranks = [restart.RestartCache(args, world_size=world_size, rank=rank) for rank in range(world_size)]
        for cache in ranks:
            cache.admit(verify_entries=cache.rank == 0)
        return ranks

    def programs(self, names, persist=True):
        """Stand-in for JAX's compiles: its own get, then a put of each entry that was not there."""
        files = self.lru.LRUCache(str(self.entries), max_size=-1)
        for name in names:
            if files.get(entry_key(name)) is None and persist:
                files.put(entry_key(name), f'program {name}'.encode())

    def observe(self, ranks, layout='layout', names=('one', 'two'), others=None):
        """What each rank observed, one after the other. ``others`` maps a rank to a compile of its own."""
        everyone = []
        for cache in ranks:
            with cache.observe(layout) as observed:
                (others or {}).get(cache.rank, lambda: self.programs(names))()
            everyone.append(observed.used)
        return everyone

    def compile(self, ranks, layout='layout', names=('one', 'two'), others=None):
        return ranks[0].commit(layout, self.observe(ranks, layout, names, others))

    def record(self):
        for path in self.entries.iterdir():                            # always a cold compile
            path.unlink()
        report = self.compile(self.launch('record'))
        # Rank 0 compiles; the others read what it wrote.
        self.assertEqual((report['recorded'], report['problem'], report['writes'], report['hits']), (True, None, 2, 2))

    def path(self, name):
        return self.entries / (entry_key(name) + self.lru._CACHE_SUFFIX)

    def required_restart_fails(self, pattern, names=('one', 'two'), others=None):
        """Admission passes, the compile is refused, and the accepted evidence is left as it was."""
        receipt = (self.out / restart.RECEIPT).read_bytes()
        ranks = self.launch('require')
        everyone = self.observe(ranks, names=names, others=others)
        with self.assertRaisesRegex(ValueError, pattern):
            ranks[0].commit('layout', everyone)
        self.assertEqual((self.out / restart.RECEIPT).read_bytes(), receipt)
        return ranks, everyone

    def is_not_recorded(self, pattern, others):
        """A record launch with this evidence leaves no receipt for a later required restart."""
        report = self.compile(self.launch('record'), others=others)
        self.assertFalse(report['recorded'])
        self.assertRegex(report['problem'], pattern)
        self.refuses('no restart-cache.json')
        return report

    def refuses(self, pattern, *options, **fields):
        with self.assertRaisesRegex(ValueError, pattern):
            self.cache('require', *options, **fields).admit(verify_entries=True)

    def test_a_recorded_run_restarts_warm(self):
        self.record()
        cache = self.cache('require')
        self.assertEqual(cache.admit(verify_entries=True), dict(mode='require', warm=True, problem=None, layouts=1))
        receipt = (self.out / restart.RECEIPT).read_bytes()
        report = self.compile(self.launch('require'))
        self.assertEqual((report['hits'], report['writes'], report['cold'], report['recorded']), (2, 0, 0, True))
        self.assertEqual((self.out / restart.RECEIPT).read_bytes(), receipt)
        self.assertEqual([p.name for p in self.out.iterdir()], [restart.RECEIPT])   # no temporary left

    def test_require_refuses_changed_keys_under_an_unchanged_identity_and_intact_files(self):
        self.record()
        self.assertTrue(self.cache('require').admit(verify_entries=True)['warm'])       # admission alone cannot see it
        def contents():
            return {path.name: path.read_bytes() for path in self.entries.glob('*' + self.lru._CACHE_SUFFIX)}
        before = contents()
        self.assertEqual(len(before), 2)
        _, everyone = self.required_restart_fails('rank 0 looked up an entry that was never recorded: jit_three-',
                                                  names=('one', 'three'))
        self.assertEqual([used['writes'] for used in everyone], [[]] * 4)               # stopped before any compile
        self.assertEqual(contents(), before)
        # An explicit record accepts the new family, and the next required restart is warm with it and only with it.
        self.assertTrue(self.compile(self.launch('record'), names=('one', 'three'))['recorded'])
        self.assertEqual(self.compile(self.launch('require'), names=('one', 'three'))['cold'], 0)
        self.required_restart_fails('rank 0 looked up an entry that was never recorded: jit_two-')

    def test_a_hit_beside_an_unpersisted_miss_is_not_complete(self):
        self.record()
        other = {2: lambda: (self.programs(('one',)), self.programs(('three',), persist=False))}
        self.required_restart_fails('rank 2 looked up an entry that was never recorded', others=other)
        self.assertFalse(self.path('three').exists())
        self.is_not_recorded('rank 2 compiled programs JAX did not persist: 1 .*jit_three-', other)

    def test_a_warm_rank_does_not_hide_a_cold_one(self):
        self.record()
        entry = self.path('two').read_bytes()

        def cold():
            self.path('two').unlink()
            self.programs(('one', 'two'))
        _, everyone = self.required_restart_fails('rank 3 found a recorded entry missing: jit_two-', others={3: cold})
        self.assertEqual([len(used['hits']) for used in everyone], [2, 2, 2, 1])
        self.path('two').write_bytes(entry)
        self.required_restart_fails('rank 3 did not read recorded entries: 1 .*jit_two-',
                                    others={3: lambda: self.programs(('one',))})

    def test_an_empty_rank_observation_is_refused(self):
        self.record()
        self.required_restart_fails('rank 1 observed no cache lookup', others={1: lambda: None})
        self.is_not_recorded('rank 1 observed no cache lookup', {1: lambda: None})

    def test_rejected_bytes_followed_by_a_recompile_are_refused(self):
        def recompile():
            files = self.lru.LRUCache(str(self.entries), max_size=-1)
            files.get(entry_key('one'))
            files.put(entry_key('one'), b'recompiled')                 # read, could not be loaded, compiled again
        self.record()
        self.required_restart_fails('rank 0 could not load a recorded entry: jit_one-', others={0: recompile})
        report = self.is_not_recorded('rank 0 could not load entries: 1 ', {0: recompile})
        self.assertEqual((report['rejected'], report['cold']), (1, 2))

    def test_a_failed_cache_read_is_a_rejected_entry(self):
        self.record()

        def swallowed():
            path = self.path('one')
            data = path.read_bytes()
            path.unlink()
            path.mkdir()                                               # it exists, but reading it raises OSError
            try:
                self.programs(('one',))
            except OSError:                                            # JAX's caller also goes on after a failed read
                pass
            finally:
                path.rmdir()
                path.write_bytes(data)
        self.required_restart_fails('rank 1 could not load a recorded entry: jit_one-', others={1: swallowed})
        self.is_not_recorded('rank 1 could not load entries: 1 ', {1: swallowed})

    def test_commit_refuses_every_other_cold_observation_and_keeps_the_receipt(self):
        """The judgement on its own, whatever stopped or did not stop the lookups."""
        self.record()
        names = sorted(self.path(name).name for name in ('one', 'two'))
        third = self.path('three').name
        warm = dict(lookups=names, hits=names, writes=[], rejected=[], refusal=None)
        receipt = (self.out / restart.RECEIPT).read_bytes()
        for changes, pattern in (
                (dict(hits=[], writes=names), 'rank 2 compiled cold and wrote entries'),
                (dict(hits=names[:1]), 'rank 2 compiled programs JAX did not persist'),
                (dict(lookups=names[:1], hits=names[:1]), 'rank 2 did not read recorded entries'),
                (dict(lookups=[*names, third], hits=[*names, third]), 'rank 2 looked up entries that were never recorded'),
                (dict(rejected=names[:1]), 'rank 2 could not load entries'),
                (dict(lookups=[], hits=[]), 'rank 2 observed no cache lookup'),
                (None, '3 of 4 ranks reported')):
            cache = self.launch('require')[0]
            cache.observe('layout')
            everyone = [warm] * 3 if changes is None else [warm, warm, dict(warm, **changes), warm]
            with self.subTest(pattern=pattern), self.assertRaisesRegex(ValueError, pattern):
                cache.commit('layout', everyone)
            self.assertEqual((self.out / restart.RECEIPT).read_bytes(), receipt)
        cache = self.launch('require')[0]
        cache.observe('layout')
        self.assertTrue(cache.commit('layout', [warm] * 4)['recorded'])                 # control

    def test_a_refusal_reaches_every_rank_and_releases_a_staggered_compile(self):
        from gpu_engine.compile_stagger import CompileStagger
        self.record()
        ranks = self.launch('require')
        stagger = CompileStagger(self.root / 'stagger', 0, None)
        with stagger, ranks[0].observe('layout') as observed:
            self.programs(('three',))
        self.assertTrue(stagger.marker.exists())                       # the other ranks are not left waiting for rank 0
        everyone = [observed.used, *self.observe(ranks[1:])]
        sent = []
        for rank in range(4):
            def broadcast(value, rank=rank):
                if rank == 0:
                    sent.append(value)
                return sent[0]
            with self.subTest(rank=rank), self.assertRaisesRegex(ValueError, 'failed on rank 0: .*never recorded'):
                v2_fused._rank_zero(NS(rank=rank, broadcast=broadcast), 'restart cache receipt',
                                    lambda: ranks[0].commit('layout', everyone))

    def test_main_stops_a_cold_required_restart_before_collection_and_commit(self):
        config = self.root / 'config.json'
        config.write_text('{}')                                        # part of the identity; the fixture never parses it

        def attempt(mode, limit, names):
            return fused_tests.run_fixture(self.root, self.out, limit=limit, compile_programs=lambda: self.programs(names),
                                           fused_options=('--config', str(config), '--restart-cache', mode))
        self.assertEqual(attempt('record', 1, ('one', 'two'))['collect'], [0])
        state, receipt = self.out / 'state.json', self.out / restart.RECEIPT
        committed = state.read_bytes(), receipt.read_bytes()
        artifacts = sorted(path.name for path in (self.out / 'artifacts').iterdir())
        with patch.object(v2_fused, 'behavior_counts', side_effect=AssertionError('collected')), \
                self.assertRaisesRegex(ValueError, 'looked up an entry that was never recorded'):
            attempt('require', 2, ('one', 'three'))
        self.assertEqual((state.read_bytes(), receipt.read_bytes()), committed)
        self.assertEqual(sorted(path.name for path in (self.out / 'artifacts').iterdir()), artifacts)
        phases = attempt('require', 2, ('one', 'two'))
        self.assertEqual((phases['exit'], phases['collect'], phases['state']), (0, [1], [2]))

    def test_a_real_jax_program_is_read_back_by_the_next_process(self):
        def attempt(mode, refusal=None):
            env = dict(os.environ, JAX_PLATFORMS='cpu', JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS='0',
                       PYTHONPATH=os.pathsep.join([str(ROOT / 'src'), str(ROOT), str(ROOT / 'tests')]))
            result = subprocess.run([sys.executable, '-c', CHILD, json.dumps(self.argv(mode))], cwd=ROOT, env=env,
                                    capture_output=True, text=True, timeout=300)
            if refusal is not None:
                self.assertNotEqual(result.returncode, 0)
                self.assertRegex(result.stderr, refusal)
                return None
            self.assertEqual(result.returncode, 0, result.stderr)
            return json.loads(result.stdout.splitlines()[-1])
        _, first = attempt('record')
        self.assertTrue(first['recorded'])
        self.assertGreater(first['writes'], 0)
        admitted, second = attempt('require')
        self.assertTrue(admitted['warm'])
        self.assertEqual((second['hits'], second['writes'], second['cold']), (first['entries'], 0, 0))
        # Entries JAX itself cannot load, under a receipt that matches their bytes: only the load can tell.
        receipt = self.out / restart.RECEIPT
        document = json.loads(receipt.read_bytes())
        damaged = b'not an executable'
        for entry in document['layouts']['layout']['entries']:
            (self.entries / entry['name']).write_bytes(damaged)
            entry.update(size=len(damaged), sha256=hashlib.sha256(damaged).hexdigest())
        receipt.write_text(json.dumps(document))
        accepted = receipt.read_bytes()
        attempt('require', refusal='rank 0 could not load a recorded entry')
        self.assertEqual(receipt.read_bytes(), accepted)

    def test_require_binds_only_a_nondefault_collector_floor(self):
        self.record()
        cache = self.cache('require', '--collector-min-lanes', '128')
        self.assertNotIn('collector_min_lanes', cache.identity['arguments'])
        self.assertTrue(cache.admit(verify_entries=True)['warm'])
        self.refuses(r'differs .* in arguments\.collector_min_lanes', '--collector-min-lanes', '32')

    def test_require_refuses_every_changed_identity_by_name(self):
        self.record()
        self.refuses(r'differs .* in arguments\.lanes', '--lanes', '1024')
        self.refuses(r'differs .* in arguments\.v5_calc_live_gate', '--v5-calc-live-gate', '4')
        self.refuses(r'differs .* in world_size', world_size=1)
        with patch.dict(os.environ, XLA_FLAGS='--xla_changed=1'):
            self.refuses(r'environment\.XLA_FLAGS')
        with patch.object(restart, 'source_sha256', return_value='0' * 64):
            self.refuses('source_sha256')
        with patch.object(restart.metadata, 'version', return_value='0.0'):
            self.refuses(r'packages\.jax')

    def test_learner_and_schedule_options_do_not_change_the_identity(self):
        self.record()
        self.assertTrue(self.cache('require', '--max-iterations', '500', '--require-resume', '--compile-slots', '2')
                        .admit(verify_entries=True)['warm'])

    def test_require_refuses_missing_and_damaged_entries_and_receipts(self):
        self.refuses('no restart-cache.json')
        self.record()
        receipt = self.out / restart.RECEIPT
        good, entry = receipt.read_bytes(), self.path('one').read_bytes()
        self.path('one').write_bytes(entry[:-1])                       # the truncated entry a killed writer leaves
        self.refuses('1 recorded cache entries are missing or changed')
        self.path('one').write_bytes(b'X' * len(entry))
        self.refuses('missing or changed')
        self.path('one').unlink()
        self.refuses('missing or changed')
        self.path('one').write_bytes(entry)
        document = json.loads(good)
        for name, value in (('text', b'{'), ('empty', dict(document, layouts={})), ('schema', dict(document, schema='other'))):
            with self.subTest(receipt=name):
                receipt.write_bytes(value if type(value) is bytes else json.dumps(value).encode())
                self.refuses('receipt is')
        receipt.write_bytes(good)
        self.assertTrue(self.cache('require').admit(verify_entries=True)['warm'])

    def test_require_refuses_an_unrecorded_first_layout_and_another_device(self):
        self.record()
        ranks = self.launch('require')
        with self.assertRaisesRegex(ValueError, 'layout other was never recorded'):
            ranks[0].observe('other')
        with patch.object(restart, '_device_kind', return_value='another device'), \
                self.assertRaisesRegex(ValueError, 'now on another device'):
            ranks[0].observe('layout')
        self.compile(ranks)
        self.assertTrue(self.compile(ranks, 'other', ('three',))['recorded'])     # later layouts are recorded, not refused
        receipt = (self.out / restart.RECEIPT).read_bytes()
        self.assertEqual(sorted(restart.read_receipt(self.out / restart.RECEIPT)['layouts']), ['layout', 'other'])
        # They never take accepted evidence away: neither an incomplete compile nor new keys for a recorded layout.
        self.assertFalse(self.compile(ranks, 'third', others={1: lambda: None})['recorded'])
        self.assertEqual(self.compile(ranks, 'other', ('four',))['cold'], 1)
        self.assertEqual((self.out / restart.RECEIPT).read_bytes(), receipt)

    def test_a_restart_at_a_later_layout_may_look_up_what_an_earlier_one_recorded(self):
        self.record()
        self.assertTrue(self.compile(self.launch('record'), 'later', ('three',))['recorded'])
        self.assertEqual(self.compile(self.launch('require'), 'later', ('one', 'three'))['cold'], 0)

    def test_record_accepts_a_change_and_replaces_the_receipt(self):
        self.record()
        self.assertIn('arguments.lanes', self.cache('record', '--lanes', '1024').admit(verify_entries=True)['problem'])
        self.assertTrue(self.compile(self.launch('record', '--lanes', '1024'), 'new', ('three',))['recorded'])
        self.assertEqual(list(restart.read_receipt(self.out / restart.RECEIPT)['layouts']), ['new'])

    def test_record_drops_a_layout_whose_shared_entry_was_replaced(self):
        self.record()
        self.assertTrue(self.compile(self.launch('record'), 'other', ('one',))['recorded'])
        self.path('one').write_bytes(b'another build of the same program')
        self.assertTrue(self.compile(self.launch('record'))['recorded'])
        self.assertEqual(list(restart.read_receipt(self.out / restart.RECEIPT)['layouts']), ['layout'])

    def test_the_cache_methods_are_restored(self):
        from jax._src import compilation_cache

        def methods():
            return self.lru.LRUCache.get, self.lru.LRUCache.put, compilation_cache.get_executable_and_time
        before = methods()
        with self.assertRaises(RuntimeError), restart.Observation():
            self.assertTrue(self.lru.LRUCache.put.atomic)              # atomic writes stay on while observing
            raise RuntimeError
        self.assertEqual(methods(), before)
        with restart.Observation(allowed=frozenset()) as observed:     # its own refusal ends here and is kept
            self.programs(('one',))
        self.assertIn('never recorded', observed.used['refusal'])
        self.assertEqual(methods(), before)

    def test_the_option_needs_an_enabled_local_cache_directory(self):
        for environment in ({restart.CACHE_ENV: ''}, {restart.CACHE_ENV: 'gs://bucket/cache'},
                            {'JAX_ENABLE_COMPILATION_CACHE': 'false'}):
            with self.subTest(environment=environment), patch.dict(os.environ, environment), \
                    self.assertRaisesRegex(ValueError, '--restart-cache needs'):
                self.cache('record')

    def test_the_coordinator_refuses_a_cold_restart_before_any_rank(self):
        launch = ['--ranks', '4', '--timeout-seconds', '10']
        with patch.object(v2_distributed, '_coordinate', return_value=0) as coordinate:
            with self.assertRaisesRegex(ValueError, 'no restart-cache.json'):
                v2_distributed.main([*launch, *self.argv('require')])
            coordinate.assert_not_called()
            self.record()                                              # recorded for four ranks
            self.assertEqual(v2_distributed.main([*launch, *self.argv('require')]), 0)
            self.assertEqual(v2_distributed.main([*launch, *self.argv(None)]), 0)
            self.assertEqual(coordinate.call_count, 2)

    def test_the_single_process_run_refuses_a_cold_restart_before_preparation(self):
        with patch.object(v2_fused, 'prepare', side_effect=AssertionError('prepared')) as prepare:
            with self.assertRaisesRegex(ValueError, 'no restart-cache.json'):
                v2_fused.main(self.argv('require'))
            prepare.assert_not_called()

    def test_both_options_are_off_by_default(self):
        args = v2_fused.parse_args(self.argv(None))
        self.assertIsNone(args.restart_cache)
        self.assertIsNone(args.frozen_outsiders)


class LaunchTokenTests(unittest.TestCase):
    def test_ranks_of_one_attempt_share_a_token_and_attempts_do_not(self):
        import torch
        devices = [NS(uuid=f'{k}{k}111111-1111-4111-8111-111111111111') for k in (1, 2)]
        process = Mock(returncode=0)
        process.wait.return_value = process.poll.return_value = 0
        tokens = []
        with tempfile.TemporaryDirectory() as folder:
            for _ in range(2):
                with (patch.object(torch.cuda, 'device_count', return_value=2),
                      patch.object(torch.cuda, 'get_device_properties', side_effect=devices.__getitem__),
                      patch.object(v2_distributed.subprocess, 'Popen', return_value=process) as spawn):
                    self.assertEqual(v2_distributed.main(['--ranks', '2', '--timeout-seconds', '10', '--config', 'unused',
                                                          '--reference-run', 'unused', '--out', str(Path(folder) / 'run')]), 0)
                tokens.append({call.kwargs['env']['POKEZERO_LAUNCH_TOKEN'] for call in spawn.call_args_list})
        self.assertEqual([len(attempt) for attempt in tokens], [1, 1])
        self.assertNotEqual(tokens[0], tokens[1])


if __name__ == '__main__':
    unittest.main()
