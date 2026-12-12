"""Mocked view boundary and real publisher tests; not a replay qualification."""
import hashlib
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from gpu_engine import v5_reply_contract as c, v5_reply_data as data, v5_reply_prepare as prep, v5_reply_views as views
from test_gpu_engine_v5_reply_contract import fixture, arrays


def json_copy(value):
    import json
    return json.loads(json.dumps(value))


class FakeProcess:
    def __init__(self, pid): self.pid, self.alive = pid, True
    def poll(self): return None if self.alive else 0


class FakeEnv:
    """The frozen archive env's process surface: config, _process, _start_bridge, close, _validate_runtime."""
    def __init__(self, config):
        from pokezero.local_showdown import LocalShowdownConfig
        self.config = LocalShowdownConfig(showdown_root=config['showdown_root'], node_binary=config['node_binary'],
                                          bridge_path=config['bridge'])
        self._process = None; self.spawned = 0

    def _validate_runtime(self): pass

    def _start_bridge(self):
        self.spawned += 1; self._process = FakeProcess(self.spawned)

    def close(self):
        if self._process is not None: self._process.alive = False
        self._process = None


def encoder_factory(dex, *, binding=0, adapter=0, source='a'*16):
    """A factory-shaped object exposing the actual fields resource_identity reads."""
    from types import SimpleNamespace as NS
    return NS(catalog=NS(source=NS(source_hash=source), dex=dex, binding=np.full(8, binding, np.uint32)),
              tail=NS(tables=NS(binding=np.full(8, adapter, np.uint32))))


class PreparationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.raw = c.canonical(dict(id='game-0', index=0, log='|turn|1', rating=None, vintage='relaxed'))
        old = fixture(purpose='prepared'); doc = old.read()
        doc['games'][0].update(source_sha256=hashlib.sha256(b'|turn|1').hexdigest(), canonical_sha256=c.human_content('|turn|1'),
                              input_sha256=hashlib.sha256(self.raw).hexdigest())
        raw = c.canonical(doc); self.ds = data.Dataset(raw, hashlib.sha256(raw).hexdigest(), old.expected_binding)
        values = arrays(self.ds, n=4)
        rows = views.AdmissionRows(dict(decision_attempted=6, decision_encoded=4, decision_discarded=2,
            decision_count_known=True, **{'censor:prefix_unknown': 2, 'censor:prefix_unknown:p1': 2}))
        for i in range(4):
            row = {k: values[k][i].item() for k in c.SCALARS if k not in ('game', 'opponent_type')}
            row['obs'] = {k: values[k][i] for k in c.OBSERVATIONS}
            if i: row.update(censor=c.CENSORS.index(c.PARTIAL_CENSORS[i-1]), label=-1)
            rows.append(row)
        self.rows = rows

    def run_source(self, **extra):
        with patch.object(prep, 'view_binding', return_value=self.ds.expected_binding):
            return prep.prepare_source(self.root/'build', dataset=self.ds, ordinal=0,
                source_raw=self.raw, factory=object(), session=object(), **extra)

    def test_all_partial_classes_survive_the_shared_publisher(self):
        with patch.object(views, 'human_rows', return_value=self.rows) as called:
            record = self.run_source()
        self.assertEqual(called.call_args.kwargs, {'imputations': 1})
        self.assertEqual(record['rows'], 4)
        self.assertEqual(record['census']['partial'], 3)
        self.assertEqual(record['census']['causes'], {'prefix_unknown': 2})
        self.assertEqual(record['census']['attempted'], 6)

    def test_refused_game_ledger_is_preserved_without_caller_aggregate(self):
        error = views.ViewError('unsupported source'); ledger = dict(self.rows.admission)
        views.reject_game(error, ledger, attempted=6, count_known=True, encoded=2)
        with patch.object(views, 'human_rows', side_effect=error): record = self.run_source()
        self.assertEqual(record['status'], 'refused')
        self.assertEqual(record['census']['discarded'], 6)
        self.assertEqual(record['rows'], 0)

    def test_input_mutation_refuses_before_encoding(self):
        self.raw = self.raw.replace(b'null', b'1500')
        with patch.object(views, 'human_rows', side_effect=AssertionError('should not encode')):
            with self.assertRaises(c.DatasetError): self.run_source()

    def test_archive_reader_refusal_is_counted_but_io_is_fatal(self):
        from gpu_engine import fp_journal_archive as archive
        source = dict(game_id='archive:0', cluster_index=0, split='train', battle_seed=11, fp_seed=12,
                      journal_file_sha256='a'*64, trajectory_sha256='b'*64, decision_count=7)
        self.raw = c.canonical(source); doc = self.ds.read(); seed = [11, 12]
        group = 'seed:'+c.sha([seed]); doc['clusters'] = [dict(id=group, seeds=[seed], members=['fp:archive:0'])]
        doc['games'][0].update(origin='fp', native_id='archive:0', game_id='fp:archive:0', seed=seed,
            split_group=group, input_sha256=hashlib.sha256(self.raw).hexdigest(), source_sha256='a'*64,
            trajectory_sha256='b'*64, canonical_sha256=None)
        raw = c.canonical(doc); self.ds = data.Dataset(raw, hashlib.sha256(raw).hexdigest(), self.ds.expected_binding)
        with patch.object(archive, 'load_replay_bundle', side_effect=archive.ArchiveError('unfinished or capped game')):
            record = self.run_source(env=object())
        self.assertEqual(record['status'], 'refused'); self.assertEqual(record['census']['discarded'], 7)
        with patch.object(archive, 'load_replay_bundle', side_effect=archive.ArchiveError('unavailable', code='io_error')):
            with self.assertRaises(OSError): self.run_source(env=object())

    def test_eligible_archive_game_in_another_evidence_format_is_refused_before_replay(self):
        from gpu_engine import fp_journal_archive as archive, v5_fp_archive_views as replay
        source = dict(game_id='archive:0', cluster_index=0, split='train', battle_seed=11, fp_seed=12,
                      journal_file_sha256='a'*64, trajectory_sha256='b'*64, decision_count=7)
        self.raw = c.canonical(source); doc = self.ds.read(); seed = [11, 12]
        group = 'seed:'+c.sha([seed]); doc['clusters'] = [dict(id=group, seeds=[seed], members=['fp:archive:0'])]
        doc['games'][0].update(origin='fp', native_id='archive:0', game_id='fp:archive:0', seed=seed,
            split_group=group, input_sha256=hashlib.sha256(self.raw).hexdigest(), source_sha256='a'*64,
            trajectory_sha256='b'*64, canonical_sha256=None)
        raw = c.canonical(doc); self.ds = data.Dataset(raw, hashlib.sha256(raw).hexdigest(), self.ds.expected_binding)
        base = dict(opponent_moves=[dict(round=0, seat='p2', choice='move tackle', action=0, request_sha256='1'*12,
                                         tag='captured', reason=None)],
                    own_actions=[dict(decision_index=0, action=1, turn=1)])
        full = dict(base, opponent_moves=[dict(base['opponent_moves'][0], request_sha256='1'*64)])
        turnless = dict(base, own_actions=[dict(decision_index=0, action=1, turn=None)])
        for bundle, reason in ((full, '12-hex'), (turnless, 'owner turns')):
            with patch.object(archive, 'load_replay_bundle', return_value=bundle), \
                    patch.object(replay, 'replay_bundle', side_effect=AssertionError('must not replay')):
                with self.assertRaisesRegex(c.DatasetError, reason): self.run_source(env=object())

    def test_prepared_object_cannot_be_rebound_or_constructed_from_raw_arrays(self):
        captured = []
        original = data.save_prepared
        def capture(directory, prepared, *, dataset):
            captured.append(prepared)
            return original(directory, prepared, dataset=dataset)
        with patch.object(views, 'human_rows', return_value=self.rows), patch.object(data, 'save_prepared', side_effect=capture):
            self.run_source()
        prepared = captured[0]; context = prepared.context; context['ordinal'] = 1
        self.assertEqual(prepared.context['ordinal'], 0)
        with self.assertRaises(AttributeError): prepared.arrays_raw = b'changed'
        doc = self.ds.read(); doc['binding']['checkpoint_sha256'] = 'f'*64
        raw = c.canonical(doc); other = data.Dataset(raw, hashlib.sha256(raw).hexdigest(), doc['binding'])
        with self.assertRaisesRegex(c.DatasetError, 'relabelled'):
            data.save_prepared(self.root/'repacked', prepared, dataset=other)

    def test_actual_resources_checked_per_source_and_after_reconstruction(self):
        from types import SimpleNamespace as NS
        from pokezero.dex import ShowdownDex, SpeciesInfo
        from pokezero.randbat import Gen3RandbatSpeciesUniverse
        import copy
        tables = NS(source=NS(metadata=NS(source_hash='a'*16), move_metadata={}, species_metadata={}),
            dex=ShowdownDex({}, {'fixture': SpeciesInfo('fixture', 'Fixture', ('Normal',), {'hp': 10},
                maybe_trap_abilities=('arenatrap',))}, {}), gen={'hp_ivs': {}}, gender={'fixture': {'base': 'fixture'}},
            universes={'fixture': Gen3RandbatSpeciesUniverse('fixture', 80, ())})
        factory = encoder_factory(tables.dex)
        identity = prep.resource_identity(tables, factory)
        mutations = [lambda t: t.gender['fixture'].update(base='changed'),
            lambda t: t.gen['hp_ivs'].update(ice={'hp': 30}),
            lambda t: t.universes.update(fixture=Gen3RandbatSpeciesUniverse('fixture', 70, ()))]
        doc = self.ds.read(); doc['binding']['resources'] = identity
        raw = c.canonical(doc); self.ds = data.Dataset(raw, hashlib.sha256(raw).hexdigest(), doc['binding'])
        def observed(*args, **kwargs):
            return dict(self.ds.expected_binding, resources=prep.resource_identity(kwargs['tables'], factory))
        # A reconstruction-only dex change no longer matches the encoder's dex at all.
        changed = copy.deepcopy(tables)
        changed.dex.species.update(fixture=SpeciesInfo('fixture', 'Fixture', ('Normal',), {'hp': 10}))
        with self.assertRaisesRegex(c.DatasetError, 'dex differ'): prep.resource_identity(changed, factory)
        for mutate in mutations:
            changed = copy.deepcopy(tables); mutate(changed)
            self.assertNotEqual(prep.resource_identity(changed, factory), identity)
            with patch.object(prep, 'view_binding', side_effect=observed), patch.object(views, 'human_rows') as encode:
                with self.assertRaises(c.DatasetError):
                    prep.prepare_source(self.root/'changed', dataset=self.ds, ordinal=0, source_raw=self.raw,
                        factory=factory, tables=changed, session=object())
                encode.assert_not_called()
        def change_during_encoding(*args, **kwargs):
            tables.gender['fixture']['base'] = 'changed'; return self.rows
        with patch.object(prep, 'view_binding', side_effect=observed), patch.object(views, 'human_rows', side_effect=change_during_encoding):
            with self.assertRaises(c.DatasetError):
                prep.prepare_source(self.root/'changed-during', dataset=self.ds, ordinal=0, source_raw=self.raw,
                    factory=factory, tables=tables, session=object())
        self.assertFalse((self.root/'changed-during').exists())
        tables.source.metadata.source_hash = 'b'*16
        with self.assertRaisesRegex(c.DatasetError, 'source differ'): prep.resource_identity(tables, factory)

    def test_encoder_dex_with_one_changed_move_property_is_refused(self):
        """Two factories sharing source, vocabulary, checkpoint and prior; one move's power differs."""
        from dataclasses import replace
        from types import MappingProxyType, SimpleNamespace as NS
        from pokezero.dex import MoveInfo, ShowdownDex
        move = MoveInfo('tackle', 'Tackle', 'Normal', 'Physical', 'Physical', 35, 95.0, 0, False, False, False,
                        None, {}, 'normal', False, pp=35)
        dex = ShowdownDex({'tackle': move}, {}, {})
        tables = NS(source=NS(metadata=NS(source_hash='a'*16), move_metadata={}, species_metadata={}),
            dex=dex, gen={}, gender={}, universes={})
        # The encoder compiles a frozen read-only copy; equal content must still bind equally.
        frozen = ShowdownDex(MappingProxyType(dict(dex.moves)), MappingProxyType({}), MappingProxyType({}))
        first = encoder_factory(frozen)
        identity = prep.resource_identity(tables, first)
        stale = ShowdownDex(MappingProxyType({'tackle': replace(move, base_power=40)}), MappingProxyType({}), MappingProxyType({}))
        second = encoder_factory(stale, binding=1)
        with self.assertRaisesRegex(c.DatasetError, 'dex differ'): prep.resource_identity(tables, second)
        # Even with an identical dex, a different compiled encoder or adapter is a different resource.
        self.assertNotEqual(prep.resource_identity(tables, encoder_factory(frozen, binding=2)), identity)
        self.assertNotEqual(prep.resource_identity(tables, encoder_factory(frozen, adapter=3)), identity)
        with self.assertRaisesRegex(c.DatasetError, 'bindings required'):
            prep.resource_identity(tables, NS(catalog=NS(source=NS(source_hash='a'*16), dex=frozen, binding=np.zeros(4, np.uint32)),
                                              tail=first.tail))

    def test_resource_sets_are_canonical_but_variant_order_is_bound(self):
        first = dict(moves=frozenset(('tackle', 'rest')), variants=('first', 'second'))
        other = dict(moves=frozenset(('rest', 'tackle')), variants=('first', 'second'))
        self.assertEqual(c.sha(prep._resource_value(first)), c.sha(prep._resource_value(other)))
        other['variants'] = ('second', 'first')
        self.assertNotEqual(c.sha(prep._resource_value(first)), c.sha(prep._resource_value(other)))

    def test_entire_source_archive_pin_not_a_selected_module_list(self):
        archive = self.root/'source.tgz'; archive.write_bytes(b'authored archive identity fixture')
        pin = hashlib.sha256(archive.read_bytes()).hexdigest()
        session = prep.SourceSession(archive, pin)
        self.assertEqual(session.verify(), pin)
        archive.write_bytes(b'changed feature-writer in the source archive')
        with self.assertRaises(c.DatasetError): session.verify()
        with self.assertRaises(c.DatasetError): prep.SourceSession(archive, pin)
        for bad in (None, '', 'g'*64):
            with self.assertRaises(c.DatasetError): prep.SourceSession(archive, bad)

    def test_operational_errors_remain_fatal(self):
        with patch.object(views, 'human_rows', side_effect=OSError('runtime unavailable')):
            with self.assertRaises(OSError): self.run_source()

    # ---------------------------------------------------------------- B'': simulator rejection and replay environment

    def archive_dataset(self, *, resources=None):
        source = dict(game_id='archive:0', cluster_index=0, split='train', battle_seed=11, fp_seed=12,
                      journal_file_sha256='a'*64, trajectory_sha256='b'*64, decision_count=7)
        self.raw = c.canonical(source); doc = self.ds.read(); seed = [11, 12]
        group = 'seed:'+c.sha([seed]); doc['clusters'] = [dict(id=group, seeds=[seed], members=['fp:archive:0'])]
        doc['games'][0].update(origin='fp', native_id='archive:0', game_id='fp:archive:0', seed=seed,
            split_group=group, input_sha256=hashlib.sha256(self.raw).hexdigest(), source_sha256='a'*64,
            trajectory_sha256='b'*64, canonical_sha256=None)
        if resources is not None:
            doc['binding']['resources'] = {k: v for k, v in doc['binding']['resources'].items() if k != 'replay_environment'}
            doc['binding']['resources'].update(resources)
        raw = c.canonical(doc); self.ds = data.Dataset(raw, hashlib.sha256(raw).hexdigest(), doc['binding'])

    def replay_environment(self, tree='d'*64, node='v22.22.2'):
        bridge = self.root/'bridge'; bridge.mkdir(exist_ok=True)
        for name in prep.BRIDGE_MODULES:
            body = 'export const x = 1;\n'
            if name == 'battle_bridge.mjs':
                body = ''.join(f'import {{y}} from "./{m}";\n' for m in prep.BRIDGE_MODULES[1:]) + 'import path from "node:path";\n'
            (bridge/name).write_text(body)
        (self.root/'showdown'/'dist').mkdir(parents=True, exist_ok=True)
        (self.root/'node').write_text('')
        self.tree = dict(sha256=tree, files=3, node=node)
        return prep.ReplayEnvironment(bridge/'battle_bridge.mjs', self.root/'showdown', self.root/'node')

    def fake_node(self):
        from types import SimpleNamespace as NS
        import json
        return patch.object(prep.subprocess, 'run', side_effect=lambda *a, **k: NS(stdout=json.dumps(self.tree)))

    def base_config(self, **change):
        return dict(dict(showdown_root=str(self.root/'showdown'), node_binary=str(self.root/'node')), **change)

    def env_for(self, environment, **change):
        """An environment from the binding's own factory (the frozen make_env replaced by a process fake)."""
        from gpu_engine import v5_fp_archive_views as replay
        with patch.object(replay, 'make_env', side_effect=lambda config, **k: FakeEnv(config)):
            return environment.make_env(self.base_config(**change))

    def archive_bundle(self):
        return dict(opponent_moves=[dict(round=i, seat='p2', choice='move tackle', action=0, request_sha256='1'*12,
                                         tag='captured', reason=None) for i in range(7)],
                    own_actions=[dict(decision_index=0, action=4, turn=1)])

    def run_archive(self, side_effect, environment, env=None):
        from gpu_engine import fp_journal_archive as archive, v5_fp_archive_views as replay
        with self.fake_node():
            env = env or self.env_for(environment)
            with patch.object(archive, 'load_replay_bundle', return_value=self.archive_bundle()), \
                    patch.object(c, 'eligible_representation'), patch.object(c, 'trajectory', return_value='b'*64), \
                    patch.object(replay, 'replay_bundle', side_effect=side_effect) as called:
                record = self.run_source(env=env, environment=environment)
        return record, called

    def test_simulator_rejection_of_recorded_trapped_switch_is_a_counted_whole_game_refusal(self):
        from pokezero.local_showdown import LocalShowdownError
        environment = self.replay_environment()
        with self.fake_node(): self.archive_dataset(resources=dict(replay_environment=environment.identity()))
        rejected = LocalShowdownError("[Unavailable choice] Can't switch: The active Pok\u00e9mon is trapped")
        record, called = self.run_archive(rejected, environment)
        called.assert_called_once()
        self.assertEqual(record['status'], 'refused'); self.assertEqual(record['rows'], 0)
        self.assertEqual(record['census']['discarded'], 7)
        self.assertEqual(record['census']['causes'], {'game_refused:' + prep.SIMULATOR_REJECTION_CAUSE: 7})

    def test_other_simulator_and_runtime_errors_remain_operational(self):
        from pokezero.local_showdown import LocalShowdownError
        environment = self.replay_environment()
        with self.fake_node(): self.archive_dataset(resources=dict(replay_environment=environment.identity()))
        class Subclass(LocalShowdownError): pass
        for error in (LocalShowdownError("[Unavailable choice] Can't move: Tackle is disabled"),
                      LocalShowdownError("[Invalid choice] Can't switch: The active Pok\u00e9mon is trapped"),
                      LocalShowdownError("[Unavailable choice] Can't switch: The active Pok\u00e9mon is trapped "),
                      LocalShowdownError('Unsupported command type: attempt_maybe_trapped_switches'),
                      Subclass("[Unavailable choice] Can't switch: The active Pok\u00e9mon is trapped"),
                      RuntimeError("[Unavailable choice] Can't switch: The active Pok\u00e9mon is trapped")):
            with self.assertRaises(type(error)): self.run_archive(error, environment)
        self.assertFalse((self.root/'build').exists() and any((self.root/'build').iterdir()))

    def test_archive_replay_requires_the_bound_environment_before_replay(self):
        environment = self.replay_environment()
        with self.fake_node(): identity = environment.identity()
        self.archive_dataset(resources=dict(replay_environment=identity))
        never = AssertionError('must not replay')
        with self.assertRaisesRegex(c.DatasetError, 'verified replay environment'):
            self.run_archive(never, None, env=self.env_for(environment))
        # An environment that the binding's factory did not create is refused, even with equal paths.
        with self.assertRaisesRegex(c.DatasetError, 'not created by its binding'):
            self.run_archive(never, environment, env=FakeEnv(dict(self.base_config(), bridge=str(environment.bridge))))
        # The archive configuration must name the bound tree and an absolute bound node.
        other = self.root/'other'; (other/'dist').mkdir(parents=True); (other/'node').write_text('')
        for change in (dict(showdown_root=str(other)), dict(node_binary=str(other/'node')), dict(node_binary='node'),
                       dict(node_binary='./node')):
            with self.assertRaisesRegex(c.DatasetError, 'another simulator or a relative node'):
                self.env_for(environment, **change)
        # A declaration without a replay environment cannot replay an archive game.
        doc = self.ds.read(); doc['binding']['resources'].pop('replay_environment')
        raw = c.canonical(doc); self.ds = data.Dataset(raw, hashlib.sha256(raw).hexdigest(), doc['binding'])
        with self.assertRaisesRegex(c.DatasetError, 'bound replay environment'):
            self.run_archive(never, environment)

    def stage_bridges(self):
        """Two real bridge directories behind one staging symlink: 'old' lacks the guarded command."""
        import shutil
        environment = self.replay_environment()
        new = environment.bridge.parent; old = self.root/'bridge-old'; shutil.copytree(new, old)
        (old/'battle_bridge.mjs').write_text((old/'battle_bridge.mjs').read_text() + '// pre-guard bridge\n')
        staged = self.root/'staged'; staged.symlink_to(old, target_is_directory=True)
        return staged, old, new

    def test_reviewer_reproduction_warm_on_another_bridge_then_repoint_is_refused(self):
        staged, old, new = self.stage_bridges()
        with self.fake_node():
            warm = prep.ReplayEnvironment(staged/'battle_bridge.mjs', self.root/'showdown', self.root/'node')
            env = self.env_for(warm); env._validate_runtime(); env._start_bridge()   # warmed on the pre-guard bridge
            staged.unlink(); staged.symlink_to(new, target_is_directory=True)        # repoint before the replay
            bound = prep.ReplayEnvironment(staged/'battle_bridge.mjs', self.root/'showdown', self.root/'node')
            self.assertEqual(warm.bridge, Path(os.path.realpath(old/'battle_bridge.mjs')))   # real paths, never re-followed
            self.assertEqual(bound.bridge, Path(os.path.realpath(new/'battle_bridge.mjs')))
            self.archive_dataset(resources=dict(replay_environment=bound.identity()))
        never = AssertionError('must not replay')
        with self.assertRaisesRegex(c.DatasetError, 'not created by its binding'):
            self.run_archive(never, bound, env=env)
        env._v5_replay_environment = bound   # even when relabelled, the running process is the pre-guard one
        with self.assertRaisesRegex(c.DatasetError, 'running replay process differs'):
            self.run_archive(never, bound, env=env)
        self.assertEqual(env._process.pid, 1)   # no new process was started for it

    def test_launch_uses_exactly_the_measured_paths(self):
        environment = self.replay_environment()
        other = self.root/'other-bridge'; import shutil; shutil.copytree(environment.bridge.parent, other)
        from gpu_engine import v5_fp_archive_views as replay
        # a factory that launches another bridge than the one the binding names is refused at spawn
        with self.fake_node(), patch.object(replay, 'make_env',
                side_effect=lambda config, **k: FakeEnv(dict(config, bridge=str(other/'battle_bridge.mjs')))):
            env = environment.make_env(self.base_config())
            with self.assertRaisesRegex(c.DatasetError, 'launch paths differ'):
                environment.require_env(env, environment.identity())
        self.assertIsNone(env._process)

    def test_new_inventory_with_replayed_archive_games_must_declare_the_environment(self):
        environment = self.replay_environment()
        with self.fake_node(): identity = environment.identity()
        self.archive_dataset(resources=dict(replay_environment=identity))
        bound = self.ds.read()
        self.assertEqual(prep.declare(bound).sha256, self.ds.sha256)
        unbound = self.ds.read(); unbound['binding']['resources'].pop('replay_environment')
        with self.assertRaisesRegex(c.DatasetError, 'must declare its replay environment'): prep.declare(unbound)
        # the same unbound document stays readable under its own pin (previously pinned stores)
        raw = c.canonical(unbound); data.Dataset(raw, hashlib.sha256(raw).hexdigest(), unbound['binding'])
        # archive games that are never replayed (excluded) do not require it
        excluded = json_copy(unbound); excluded['games'][0]['role'] = 'excluded'
        try: prep.declare(excluded)
        except c.DatasetError as error: self.assertNotIn('replay environment', str(error))

    def test_bare_or_relative_node_is_refused(self):
        environment = self.replay_environment()
        for node in ('node', './node', 'bin/node'):
            with self.assertRaisesRegex(c.DatasetError, 'absolute replay environment paths'):
                prep.ReplayEnvironment(environment.bridge, environment.showdown_root, node)
        for path in ('bridge/battle_bridge.mjs',):
            with self.assertRaisesRegex(c.DatasetError, 'absolute replay environment paths'):
                prep.ReplayEnvironment(path, environment.showdown_root, environment.node)
        with self.fake_node(), self.assertRaisesRegex(c.DatasetError, 'relative node'):
            self.env_for(environment, node_binary='node')

    def test_env_spawned_before_binding_is_refused_and_a_restart_re_records(self):
        environment = self.replay_environment()
        with self.fake_node(): identity = environment.identity()
        self.archive_dataset(resources=dict(replay_environment=identity))
        never = AssertionError('must not replay')
        # spawned by the frozen factory's own start, before the binding's hook existed: no spawn record
        with self.fake_node(): env = self.env_for(environment)
        FakeEnv._start_bridge(env)
        with self.assertRaisesRegex(c.DatasetError, 'running replay process differs'):
            self.run_archive(never, environment, env=env)
        # a dead process is replaced at the check, and the new process re-records
        env._process.alive = False
        accepted = lambda *a, **k: views.AdmissionRows(dict(decision_attempted=0, decision_encoded=0,
                                                            decision_discarded=0, decision_count_known=True))
        record, called = self.run_archive(accepted, environment, env=env)
        self.assertEqual(record['status'], 'accepted'); self.assertEqual(env._process.pid, 2)
        self.assertIs(env._v5_replay_spawn['process'], env._process)
        env._process.alive = False
        self.run_archive(accepted, environment, env=env); self.assertEqual(env._process.pid, 3)
        # a restart DURING a replay (even onto the same files) is refused after it: another process ran
        def restart(*a, **k):
            env._process.alive = False; env.close(); env._start_bridge(); return accepted()
        with self.assertRaisesRegex(c.DatasetError, 'running replay process differs'):
            self.run_archive(restart, environment, env=env)
        from pokezero.local_showdown import LocalShowdownError
        def restart_then_reject(*a, **k):
            env.close(); env._start_bridge()
            raise LocalShowdownError("[Unavailable choice] Can't switch: The active Pok\u00e9mon is trapped")
        with self.assertRaisesRegex(c.DatasetError, 'running replay process differs'):
            self.run_archive(restart_then_reject, environment, env=env)

    def test_replay_environment_identity_binds_bridge_tree_and_node(self):
        environment = self.replay_environment()
        with self.fake_node():
            identity = environment.identity()
            self.assertEqual(set(identity['bridge']), set(prep.BRIDGE_MODULES))
            self.assertEqual((identity['showdown_compiled_tree_sha256'], identity['node_version']), ('d'*64, 'v22.22.2'))
            for name in prep.BRIDGE_MODULES:   # a stale or edited bridge module
                path = environment.bridge.parent/name; old = path.read_text()
                path.write_text(old + '// changed\n'); self.assertNotEqual(environment.identity(), identity); path.write_text(old)
            self.assertEqual(environment.identity(), identity)
            self.tree = dict(self.tree, sha256='e'*64); self.assertNotEqual(environment.identity(), identity)
            self.tree = dict(self.tree, sha256='d'*64, node='v22.22.3'); self.assertNotEqual(environment.identity(), identity)
            self.tree = dict(self.tree, node='v22.22.2'); self.assertEqual(environment.identity(), identity)
            entry = environment.bridge; text = entry.read_text()
            entry.write_text(text + 'import {z} from "./unbound_helper.mjs";\n')
            with self.assertRaisesRegex(c.DatasetError, 'unbound local module'): environment.identity()
            entry.write_text(text); (environment.bridge.parent/prep.BRIDGE_MODULES[3]).unlink()
            with self.assertRaises(c.DatasetError): environment.identity()
            self.tree = dict(sha256='x', files=3, node='v1')
            environment = self.replay_environment(tree='x')
            with self.assertRaisesRegex(c.DatasetError, 'compiled Showdown tree'): environment.identity()
        with self.assertRaisesRegex(c.DatasetError, 'entry script'):
            prep.ReplayEnvironment(self.root/'bridge'/'battle_bridge_witness_port.mjs', self.root/'showdown', self.root/'node')

    def test_declared_replay_environment_shape_is_exact(self):
        environment = self.replay_environment()
        with self.fake_node(): identity = environment.identity()
        self.archive_dataset(resources=dict(replay_environment=identity))
        for change in (lambda e: e['bridge'].pop('battle_bridge_witness_port.mjs'),
                       lambda e: e['bridge'].update({'extra.mjs': 'a'*64}),
                       lambda e: e.update(node_version='22'), lambda e: e.update(showdown_compiled_tree_sha256='x'),
                       lambda e: e.update(showdown_compiled_files=0), lambda e: e.update(extra=1)):
            doc = self.ds.read(); change(doc['binding']['resources']['replay_environment'])
            raw = c.canonical(doc)
            with self.assertRaises(c.DatasetError): data.Dataset(raw, hashlib.sha256(raw).hexdigest(), doc['binding'])

    def test_replay_environment_joins_the_resource_identity_checked_per_source(self):
        from types import SimpleNamespace as NS
        from pokezero.dex import ShowdownDex
        tables = NS(source=NS(metadata=NS(source_hash='a'*16), move_metadata={}, species_metadata={}),
                    dex=ShowdownDex({}, {}, {}), gen={}, gender={}, universes={})
        factory = encoder_factory(tables.dex); environment = self.replay_environment()
        with self.fake_node():
            bound = prep.resource_identity(tables, factory, environment)
            self.assertEqual(bound['replay_environment'], environment.identity())
            self.assertEqual({k: v for k, v in bound.items() if k != 'replay_environment'}, prep.resource_identity(tables, factory))
            with self.assertRaisesRegex(c.DatasetError, 'verified replay environment'):
                prep.resource_identity(tables, factory, NS(identity=lambda: bound['replay_environment']))
            self.archive_dataset(resources=bound)
            def observed(*args, **kwargs):
                return dict(self.ds.expected_binding, resources=prep.resource_identity(kwargs['tables'], factory, kwargs['replay']))
            from gpu_engine import fp_journal_archive as archive, v5_fp_archive_views as replay
            counter = iter(range(100)); env = self.env_for(environment)
            def run(after=None):
                def replayed(*a, **k):
                    if after: after()
                    return views.AdmissionRows(dict(decision_attempted=0, decision_encoded=0, decision_discarded=0,
                                                    decision_count_known=True))
                with patch.object(prep, 'view_binding', side_effect=observed), \
                        patch.object(archive, 'load_replay_bundle', return_value=self.archive_bundle()), \
                        patch.object(c, 'eligible_representation'), patch.object(c, 'trajectory', return_value='b'*64), \
                        patch.object(replay, 'replay_bundle', side_effect=replayed) as called:
                    if True:
                        return prep.prepare_source(self.root/f'build-{next(counter)}', dataset=self.ds, ordinal=0, source_raw=self.raw,
                            factory=factory, tables=tables, session=object(), env=env,
                            environment=environment), called
            record, called = run(); called.assert_called_once(); self.assertEqual(record['status'], 'accepted')
            # changed before the source: refused before replay; changed during replay: refused after it
            for mutate, label in ((lambda: setattr(self, 'tree', dict(self.tree, node='v23.0.0')), 'node'),
                                  (lambda: setattr(self, 'tree', dict(self.tree, sha256='f'*64)), 'tree'),
                                  (lambda: (environment.bridge.parent/'battle_bridge_reference_rest.mjs').write_text('// stale\n'), 'bridge')):
                keep = dict(self.tree); text = (environment.bridge.parent/'battle_bridge_reference_rest.mjs').read_text()
                mutate()
                with self.assertRaises(c.DatasetError, msg=label): run()
                self.tree = keep; (environment.bridge.parent/'battle_bridge_reference_rest.mjs').write_text(text)
                with self.assertRaises(c.DatasetError, msg=label): run(after=mutate)
                self.tree = keep; (environment.bridge.parent/'battle_bridge_reference_rest.mjs').write_text(text)


if __name__ == '__main__': unittest.main()
