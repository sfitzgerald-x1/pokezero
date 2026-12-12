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


def json_dumps(value):
    import json
    return json.dumps(value)


def json_copy(value):
    import json
    return json.loads(json.dumps(value))


FAKE_REPLAY_ID = dict(bridge={m: '1'*64 for m in c.BRIDGE_MODULES}, showdown_compiled_tree_sha256='2'*64,
                      showdown_compiled_files=3, dependency_set_sha256='3'*64, dependency_files=4,
                      python_set_source_sha256='5'*64, python_set_source_files=2, node_version='v22.22.2')


class FakeProcess:
    """A launched bridge: its arguments and the entry-script bytes it loaded at launch."""
    def __init__(self, pid, args):
        self.pid, self.args, self.alive = pid, list(args), True
        bridge = Path(self.args[1]) if len(self.args) > 1 else None
        self.loaded = bridge.read_text() if bridge is not None and bridge.is_file() else ''
    def poll(self): return None if self.alive else 0


class FakeEnv:
    """The frozen archive env's process surface (config, _process, close, the bridge command channel)."""
    def __init__(self, config):
        from pokezero.local_showdown import LocalShowdownConfig
        self.config = LocalShowdownConfig(showdown_root=config['showdown_root'], node_binary=config['node_binary'],
                                          bridge_path=config['bridge'])
        self._process = None; self._events = []

    def _start_bridge(self):   # the frozen factory's own launch (re-reads its mutable config)
        self._process = FakeProcess(-1, [self.config.node_binary, str(self.config.bridge_path)])

    def _send_command(self, payload):
        if 'pre-guard' in self._process.loaded and payload['type'] == 'attempt_maybe_trapped_switches':
            message = 'Unsupported command type: attempt_maybe_trapped_switches'
        else:
            message = f"No running battle for battleId {payload['battleId']}."
        self._events += [dict(type='stream', battleId='other'), dict(type='error', errorOrigin='command', message=message)]

    def _read_event(self, *, timeout):
        return self._events.pop(0) if self._events else None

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
        self.root = Path(self.tmp.name); prep._LOADED_CHECKED.clear(); prep.LOAD_REPORTS.clear()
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
        doc['binding']['resources']['replay_environment'] = FAKE_REPLAY_ID
        raw = c.canonical(doc); self.ds = data.Dataset(raw, hashlib.sha256(raw).hexdigest(), doc['binding'])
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
        doc['binding']['resources']['replay_environment'] = FAKE_REPLAY_ID
        raw = c.canonical(doc); self.ds = data.Dataset(raw, hashlib.sha256(raw).hexdigest(), doc['binding'])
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

    # ---------------------------------------------------------------- B4: simulator rejection; the replay PROCESS bound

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

    def replay_environment(self, staging='bridge', marker=''):
        bridge = self.root/staging; bridge.mkdir(exist_ok=True)
        for name in prep.BRIDGE_MODULES:
            body = 'export const x = 1;\n'
            if name == 'battle_bridge.mjs':
                body = ''.join(f'import {{y}} from "./{m}";\n' for m in prep.BRIDGE_MODULES[1:]) + 'import path from "node:path";\n' + marker
            (bridge/name).write_text(body)
        dist = self.root/'showdown'/'dist'; (dist/'sim').mkdir(parents=True, exist_ok=True)
        (dist/'sim'/'index.js').write_text('module.exports = 1;\n'); (dist/'sets.json').write_text('{}\n')
        (dist/'README.md').write_text('not measured\n')
        for package, main in (('ts-chacha20', 'build/src/chacha20.js'), ('sql-template-strings', 'index.js')):
            base = self.root/'showdown'/'node_modules'/package; (base/main).parent.mkdir(parents=True, exist_ok=True)
            (base/'package.json').write_text(json_dumps(dict(name=package, main=main))); (base/main).write_text('module.exports = 1;\n')
        (self.root/'showdown'/'node_modules'/'unbound-package').mkdir(exist_ok=True)
        (self.root/'showdown'/'node_modules'/'unbound-package'/'index.js').write_text('module.exports = 2;\n')
        (self.root/'showdown'/'config').mkdir(exist_ok=True); (self.root/'showdown'/'config'/'config.js').write_text('exports.x = 1;\n')
        (self.root/'showdown'/'package.json').write_text('{}\n')
        gen3 = self.root/'showdown'/'data'/'random-battles'/'gen3'; gen3.mkdir(parents=True, exist_ok=True)
        (gen3/'sets.json').write_text('{"bulbasaur": {}}\n'); (gen3/'teams.ts').write_text('export {};\n')
        (gen3/'other.ts').write_text('not read\n')
        self.load_extra = []; self.load_globals = []; self.load_fails = False
        (self.root/'node').write_text('')
        self.node_version = 'v22.22.2'; self.bad_tree = False
        return prep.ReplayEnvironment(bridge/'battle_bridge.mjs', self.root/'showdown', self.root/'node')

    def fake_node(self, spawn_hook=None):
        """Node's compiledTree on the argv tree (the Python mirror), a configurable version, and a
        process fake that records the entry-script bytes it loads at launch."""
        from types import SimpleNamespace as NS
        import contextlib, json
        def run(argv, **kw):
            if argv[2] == prep._LOADED:
                root = Path(argv[3]); snapshot = root.parent
                files = [str(root/'dist'/'sim'/'index.js'), str(root/'dist'), str(root/'config'/'config.js')]
                files += [str(p) for p in root.glob('node_modules/*/**/*') if p.is_file()] + self.load_extra
                return NS(returncode=3 if self.load_fails else 0, stderr='Error: Cannot find module' if self.load_fails else '',
                          stdout=json.dumps(dict(turns=[3, 4], files=files, global_paths=self.load_globals, node_path=None)))
            digest, count = prep._tree_digest(argv[-1])
            return NS(stdout=json.dumps(dict(sha256='x' if self.bad_tree else digest, files=count, node=self.node_version)))
        pids = iter(range(1, 1000))
        def spawn(env, launch):
            if spawn_hook: spawn_hook(env, launch)
            env._process = FakeProcess(next(pids), launch.argv); env._events = []
        stack = contextlib.ExitStack()
        stack.enter_context(patch.object(prep.subprocess, 'run', side_effect=run))
        stack.enter_context(patch.object(prep, '_spawn_bridge', side_effect=spawn))
        stack.enter_context(patch.dict(os.environ, POKEZERO_REPLAY_PRIVATE_ROOT=str(self.root/'private')))
        return stack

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

    def run_archive(self, side_effect, environment, env=None, directory='build', spawn_hook=None):
        from gpu_engine import fp_journal_archive as archive, v5_fp_archive_views as replay
        with self.fake_node(spawn_hook):
            env = env or self.env_for(environment)
            with patch.object(archive, 'load_replay_bundle', return_value=self.archive_bundle()), \
                    patch.object(c, 'eligible_representation'), patch.object(c, 'trajectory', return_value='b'*64), \
                    patch.object(replay, 'replay_bundle', side_effect=side_effect) as called, \
                    patch.object(prep, '_env_set_source', side_effect=lambda e: self.ds.expected_binding['resources']['source_sha256']), \
                    patch.object(prep, 'view_binding', return_value=self.ds.expected_binding):
                record = prep.prepare_source(self.root/directory, dataset=self.ds, ordinal=0, source_raw=self.raw,
                                             factory=object(), session=object(), env=env, environment=environment)
        return record, called

    def committed(self, directory):
        d = self.root/directory
        return d.exists() and (any(d.rglob('record.json')) or (d/'manifest.json').exists())

    def bound(self, **kw):
        environment = self.replay_environment(**kw)
        with self.fake_node(): identity = environment.identity()
        self.archive_dataset(resources=dict(replay_environment=identity))
        return environment, identity

    def accepted(self, *a, **k):
        return views.AdmissionRows(dict(decision_attempted=0, decision_encoded=0, decision_discarded=0, decision_count_known=True))

    def test_simulator_rejection_of_recorded_trapped_switch_is_a_counted_whole_game_refusal(self):
        from pokezero.local_showdown import LocalShowdownError
        environment, _ = self.bound()
        rejected = LocalShowdownError("[Unavailable choice] Can't switch: The active Pok\u00e9mon is trapped")
        record, called = self.run_archive(rejected, environment)
        called.assert_called_once()
        self.assertEqual(record['status'], 'refused'); self.assertEqual(record['rows'], 0)
        self.assertEqual(record['census']['discarded'], 7)
        self.assertEqual(record['census']['causes'], {'game_refused:' + prep.SIMULATOR_REJECTION_CAUSE: 7})

    def test_other_simulator_and_runtime_errors_remain_operational(self):
        from pokezero.local_showdown import LocalShowdownError
        environment, _ = self.bound()
        class Subclass(LocalShowdownError): pass
        for error in (LocalShowdownError("[Unavailable choice] Can't move: Tackle is disabled"),
                      LocalShowdownError("[Invalid choice] Can't switch: The active Pok\u00e9mon is trapped"),
                      LocalShowdownError("[Unavailable choice] Can't switch: The active Pok\u00e9mon is trapped "),
                      LocalShowdownError('Unsupported command type: attempt_maybe_trapped_switches'),
                      Subclass("[Unavailable choice] Can't switch: The active Pok\u00e9mon is trapped"),
                      RuntimeError("[Unavailable choice] Can't switch: The active Pok\u00e9mon is trapped")):
            with self.assertRaises(type(error)): self.run_archive(error, environment)
        self.assertFalse(self.committed('build'))

    def test_reviewer_3_unbound_new_inventory_publishes_nothing_even_a_counted_refusal(self):
        """The plain Dataset route with a NEW archive inventory lacking the binding and a changed journal:
        the counted digest-mismatch must not be reached; no record, no manifest."""
        from gpu_engine import fp_journal_archive as archive
        environment, _ = self.bound()
        doc = self.ds.read(); doc['binding']['resources'].pop('replay_environment')
        raw = c.canonical(doc); self.ds = data.Dataset(raw, hashlib.sha256(raw).hexdigest(), doc['binding'])
        mismatch = archive.ArchiveError('replay input changed', code='digest_mismatch')
        with patch.object(archive, 'load_replay_bundle', side_effect=mismatch) as read, \
                patch.object(prep, 'view_binding', return_value=self.ds.expected_binding):
            for env, environment_ in ((object(), environment), (object(), None)):
                with self.assertRaisesRegex(c.DatasetError, 'binds its replay environment'):
                    prep.prepare_source(self.root/'unbound', dataset=self.ds, ordinal=0, source_raw=self.raw,
                                        factory=object(), session=object(), env=env, environment=environment_)
            with patch.dict(prep.HISTORICAL_UNBOUND_ARCHIVE_INVENTORIES, {self.ds.sha256: 'test pin'}), \
                    self.assertRaisesRegex(c.DatasetError, 'readable, not re-preparable'):
                prep.prepare_source(self.root/'unbound', dataset=self.ds, ordinal=0, source_raw=self.raw,
                                    factory=object(), session=object(), env=object(), environment=None)
        read.assert_not_called()
        self.assertFalse(self.committed('unbound'))
        with self.assertRaises(c.DatasetError): data.publish_manifest(self.root/'unbound', dataset=self.ds)
        self.assertFalse(self.committed('unbound'))

    def test_human_source_of_an_unbound_archive_inventory_is_not_prepared(self):
        environment, _ = self.bound()
        doc = self.ds.read(); doc['binding']['resources'].pop('replay_environment')
        human = next(i for i, g in enumerate(doc['games']) if g['origin'] == 'human')
        human_raw = c.canonical(dict(id='game-h', index=human, log='|turn|1', rating=None, vintage='relaxed'))
        doc['games'][human]['input_sha256'] = hashlib.sha256(human_raw).hexdigest()
        raw = c.canonical(doc); self.ds = data.Dataset(raw, hashlib.sha256(raw).hexdigest(), doc['binding'])
        with patch.object(prep, 'view_binding', return_value=self.ds.expected_binding), \
                patch.object(views, 'human_rows', side_effect=AssertionError('must not encode')):
            with self.assertRaisesRegex(c.DatasetError, 'binds its replay environment'):
                prep.prepare_source(self.root/'mixed', dataset=self.ds, ordinal=human, source_raw=human_raw,
                                    factory=object(), session=object())
        self.assertFalse(self.committed('mixed'))

    def test_archive_replay_requires_its_own_binding_and_launch(self):
        environment, identity = self.bound()
        never = AssertionError('must not replay')
        with self.fake_node(): env = self.env_for(environment)
        with self.assertRaisesRegex(c.DatasetError, 'verified replay environment'):
            self.run_archive(never, None, env=env)
        with self.assertRaisesRegex(c.DatasetError, 'not created by its binding'):
            self.run_archive(never, environment, env=FakeEnv(dict(self.base_config(), bridge=str(environment.bridge))))
        other = self.root/'other'; (other/'dist').mkdir(parents=True); (other/'node').write_text('')
        for change in (dict(showdown_root=str(other)), dict(node_binary=str(other/'node')), dict(node_binary='node'),
                       dict(node_binary='./node')):
            with self.fake_node(), self.assertRaisesRegex(c.DatasetError, 'another simulator or a relative node'):
                self.env_for(environment, **change)
        self.assertFalse(self.committed('build'))

    def test_process_runs_the_private_verified_copy_not_the_staging_source(self):
        environment, identity = self.bound()
        with self.fake_node():
            env = self.env_for(environment)
            launch = prep._LAUNCHES[env][1]
            private = os.path.realpath(self.root/'private')
            self.assertTrue(launch.bridge.startswith(private) and launch.showdown_root.startswith(private))
            self.assertEqual(launch.identity, identity)
            import stat   # mode bits, not os.access (which is always true for root in a pod)
            for path in (launch.bridge, Path(launch.bridge).parent, Path(launch.showdown_root)/'dist'/'sets.json'):
                self.assertEqual(stat.S_IMODE(os.stat(path).st_mode) & 0o222, 0, path)
            self.assertFalse((Path(launch.showdown_root)/'dist'/'README.md').exists())   # only bound files are copied
            snapshot = Path(launch.bridge).parent.parent
            # the WHOLE root, nothing linked: no path in the snapshot resolves outside it
            for directory, dirs, names in os.walk(snapshot):
                for name in dirs + names:
                    path = os.path.join(directory, name)
                    self.assertFalse(os.path.islink(path), path)
                    self.assertTrue(os.path.realpath(path).startswith(str(snapshot) + os.sep), path)
            self.assertTrue((Path(launch.showdown_root)/'node_modules'/'ts-chacha20'/'build'/'src'/'chacha20.js').is_file())
            self.assertTrue((Path(launch.showdown_root)/'node_modules'/'sql-template-strings'/'index.js').is_file())
            self.assertFalse((Path(launch.showdown_root)/'node_modules'/'unbound-package').exists())
            self.assertFalse((Path(launch.showdown_root)/'config').exists())
            report = next(iter(prep.LOAD_REPORTS.values()))
            self.assertIn('config/config.js', report['absent_probes'])   # probed, absent from the snapshot: never read
        record, _ = self.run_archive(self.accepted, environment, env=env)
        self.assertEqual(record['status'], 'accepted')
        self.assertEqual(env._process.args, launch.argv)

    def test_reviewer_1_entry_script_replaced_before_node_reads_it(self):
        """Reproduction 1. (a) The staging script is replaced with the pre-guard file after the check
        and before the launch, then restored: the process still loads the bound private copy.
        (b) The file the process actually launches on is replaced before it is read: the functional
        probe refuses at launch, so nothing is committed."""
        environment, identity = self.bound()
        staged = environment.bridge; bound_text = staged.read_text()
        def swap_staging(env, launch):
            staged.write_text('// pre-guard bridge\n')
        with self.fake_node(swap_staging):
            env = self.env_for(environment)
            process = environment.require_env(env, identity)
        staged.write_text(bound_text)
        self.assertNotIn('pre-guard', process.loaded)
        self.assertNotIn(str(staged), process.args)
        record, _ = self.run_archive(self.accepted, environment, env=env, directory='a')
        self.assertEqual(record['status'], 'accepted')
        env.close()
        launched = Path(prep._LAUNCHES[env][1].bridge)
        def swap_launched(env_, launch):
            os.chmod(launched.parent, 0o755); os.chmod(launched, 0o644)
            original = launched.read_text(); launched.write_text('// pre-guard bridge\n')
            swap_launched.restore = lambda: (launched.write_text(original), os.chmod(launched, 0o444), os.chmod(launched.parent, 0o555))
        never = AssertionError('must not replay')
        with self.assertRaisesRegex(c.DatasetError, 'failed the guarded-command probe'):
            self.run_archive(never, environment, env=env, directory='b', spawn_hook=swap_launched)
        swap_launched.restore()
        self.assertFalse(self.committed('b'))

    def test_reviewer_2_config_mutation_during_measurement_cannot_redirect_the_launch(self):
        from dataclasses import replace
        environment, identity = self.bound()
        stale = self.root/'stale-bridge'; import shutil; shutil.copytree(environment.bridge.parent, stale)
        (stale/'battle_bridge.mjs').write_text('// pre-guard bridge\n')
        def mutate(env, launch):   # a concurrent ordinary assignment at launch time
            env.config = replace(env.config, bridge_path=str(stale/'battle_bridge.mjs'), node_binary='node')
        with self.fake_node(mutate):
            env = self.env_for(environment)
            launch = prep._LAUNCHES[env][1]
            process = environment.require_env(env, identity)
        self.assertEqual(process.args, launch.argv); self.assertNotIn('pre-guard', process.loaded)
        never = AssertionError('must not replay')
        # a launch that actually used other arguments is refused, and so is the frozen factory's own launch
        def other_args(env_, launch_):
            prep._PROCESSES.pop(env_, None)
        env.close()
        with self.fake_node(), patch.object(prep, '_spawn_bridge',
                side_effect=lambda env_, launch_: setattr(env_, '_process', FakeProcess(7, [launch_.node, str(stale/'battle_bridge.mjs')]))):
            with self.assertRaisesRegex(c.DatasetError, 'launched arguments differ'):
                environment.require_env(env, identity)
        env.close(); FakeEnv._start_bridge(env)
        with self.assertRaisesRegex(c.DatasetError, 'running replay process differs'):
            self.run_archive(never, environment, env=env, directory='c')
        self.assertFalse(self.committed('c'))

    def test_functional_probe_refuses_a_pre_guard_bridge_at_launch_and_after_replay(self):
        environment, identity = self.bound(marker='// pre-guard bridge\n')
        never = AssertionError('must not replay')
        with self.assertRaisesRegex(c.DatasetError, 'failed the guarded-command probe'):
            self.run_archive(never, environment)
        self.assertFalse(self.committed('build'))
        environment, identity = self.bound(staging='bridge-ok')
        with self.fake_node(): env = self.env_for(environment)
        def becomes_pre_guard(*a, **k):
            env._process.loaded = '// pre-guard bridge'; return self.accepted()
        with self.assertRaisesRegex(c.DatasetError, 'failed the guarded-command probe'):
            self.run_archive(becomes_pre_guard, environment, env=env, directory='after')
        self.assertFalse(self.committed('after'))

    def test_warm_process_on_another_bridge_then_repoint_is_refused(self):
        staged = self.root/'staged'
        environment = self.replay_environment(staging='bridge-new')
        old = self.root/'bridge-old'; import shutil; shutil.copytree(environment.bridge.parent, old)
        (old/'battle_bridge.mjs').write_text((old/'battle_bridge.mjs').read_text() + '// older bridge\n')
        staged.symlink_to(old, target_is_directory=True)
        with self.fake_node():
            warm = prep.ReplayEnvironment(staged/'battle_bridge.mjs', self.root/'showdown', self.root/'node')
            env = self.env_for(warm); warm.require_env(env, warm.identity())
            warm_process = env._process
            staged.unlink(); staged.symlink_to(environment.bridge.parent, target_is_directory=True)
            bound = prep.ReplayEnvironment(staged/'battle_bridge.mjs', self.root/'showdown', self.root/'node')
            self.archive_dataset(resources=dict(replay_environment=bound.identity()))
        never = AssertionError('must not replay')
        with self.assertRaisesRegex(c.DatasetError, 'not created by its binding'):
            self.run_archive(never, bound, env=env)
        prep._LAUNCHES[env] = (bound, prep._LAUNCHES[env][1])
        with self.assertRaisesRegex(c.DatasetError, 'private replay copy differs from its binding'):
            self.run_archive(never, bound, env=env)
        self.assertIs(env._process, warm_process)
        self.assertFalse(self.committed('build'))

    def test_bare_or_relative_node_is_refused(self):
        environment = self.replay_environment()
        for node in ('node', './node', 'bin/node'):
            with self.assertRaisesRegex(c.DatasetError, 'absolute replay environment paths'):
                prep.ReplayEnvironment(environment.bridge, environment.showdown_root, node)
        with self.assertRaisesRegex(c.DatasetError, 'absolute replay environment paths'):
            prep.ReplayEnvironment('bridge/battle_bridge.mjs', environment.showdown_root, environment.node)
        with self.fake_node(), self.assertRaisesRegex(c.DatasetError, 'relative node'):
            self.env_for(environment, node_binary='node')

    def test_foreign_process_is_refused_and_a_restart_re_records(self):
        environment, identity = self.bound()
        never = AssertionError('must not replay')
        with self.fake_node(): env = self.env_for(environment)
        FakeEnv._start_bridge(env)
        with self.assertRaisesRegex(c.DatasetError, 'running replay process differs'):
            self.run_archive(never, environment, env=env)
        env._process.alive = False
        record, _ = self.run_archive(self.accepted, environment, env=env, directory='b1')
        self.assertEqual(record['status'], 'accepted'); first = env._process
        self.assertIs(prep._PROCESSES[env][1], first)
        first.alive = False
        self.run_archive(self.accepted, environment, env=env, directory='b2')
        self.assertIsNot(env._process, first); self.assertIs(prep._PROCESSES[env][1], env._process)
        def restart(*a, **k):
            env.close(); env._start_bridge(); return self.accepted()
        with self.assertRaisesRegex(c.DatasetError, 'running replay process differs'):
            self.run_archive(restart, environment, env=env, directory='b3')
        from pokezero.local_showdown import LocalShowdownError
        def restart_then_reject(*a, **k):
            env.close(); env._start_bridge()
            raise LocalShowdownError("[Unavailable choice] Can't switch: The active Pok\u00e9mon is trapped")
        with self.assertRaisesRegex(c.DatasetError, 'running replay process differs'):
            self.run_archive(restart_then_reject, environment, env=env, directory='b4')
        self.assertFalse(self.committed('b3') or self.committed('b4'))

    def test_private_copy_is_reverified_after_replay(self):
        environment, identity = self.bound()
        with self.fake_node(): env = self.env_for(environment)
        launch = prep._LAUNCHES[env][1]
        def tamper(*a, **k):
            victim = Path(launch.showdown_root)/'dist'/'sets.json'
            os.chmod(victim.parent, 0o755); os.chmod(victim, 0o644); victim.write_text('{"x": 1}\n')
            return self.accepted()
        with self.assertRaisesRegex(c.DatasetError, 'private replay copy changed'):
            self.run_archive(tamper, environment, env=env)
        self.assertFalse(self.committed('build'))

    def test_replay_environment_identity_binds_bridge_tree_and_node(self):
        environment = self.replay_environment()
        with self.fake_node():
            identity = environment.identity()
            self.assertEqual(set(identity['bridge']), set(prep.BRIDGE_MODULES))
            self.assertEqual((identity['showdown_compiled_files'], identity['dependency_files'], identity['python_set_source_files'],
                              identity['node_version']), (2, 5, 2, 'v22.22.2'))
            for rel in prep.REPLAY_SET_SOURCE_FILES:   # a changed set source in staging changes the binding
                path = self.root/'showdown'/rel; old = path.read_bytes()
                path.write_bytes(old + b' '); self.assertNotEqual(environment.identity(), identity); path.write_bytes(old)
            other = self.root/'showdown'/'data'/'random-battles'/'gen3'/'other.ts'; other.write_text('changed\n')
            self.assertEqual(environment.identity(), identity)   # files the loader does not read are not bound
            for dep in ('node_modules/ts-chacha20/build/src/chacha20.js', 'node_modules/sql-template-strings/index.js', 'package.json'):
                path = self.root/'showdown'/dep; old = path.read_bytes()
                path.write_bytes(b''); self.assertNotEqual(environment.identity(), identity); path.write_bytes(old)
            self.assertEqual(environment.identity(), identity)
            unbound = self.root/'showdown'/'node_modules'/'unbound-package'/'index.js'
            unbound.write_text('changed\n'); self.assertEqual(environment.identity(), identity)   # not part of the bound set
            for name in prep.BRIDGE_MODULES:
                path = environment.bridge.parent/name; old = path.read_text()
                path.write_text(old + '// changed\n'); self.assertNotEqual(environment.identity(), identity); path.write_text(old)
            self.assertEqual(environment.identity(), identity)
            tree_file = self.root/'showdown'/'dist'/'sets.json'; old = tree_file.read_text()
            tree_file.write_text('{"a": 1}\n'); self.assertNotEqual(environment.identity(), identity); tree_file.write_text(old)
            self.node_version = 'v22.22.3'; self.assertNotEqual(environment.identity(), identity)
            self.node_version = 'v22.22.2'; self.assertEqual(environment.identity(), identity)
            entry = environment.bridge; text = entry.read_text()
            entry.write_text(text + 'import {z} from "./unbound_helper.mjs";\n')
            with self.assertRaisesRegex(c.DatasetError, 'unbound local module'): environment.identity()
            entry.write_text(text); (environment.bridge.parent/prep.BRIDGE_MODULES[3]).unlink()
            with self.assertRaises(c.DatasetError): environment.identity()
            with self.assertRaisesRegex(c.DatasetError, 'replay bridge module missing'): self.env_for(environment)
        environment = self.replay_environment(); self.bad_tree = True
        with self.fake_node(), self.assertRaisesRegex(c.DatasetError, 'compiled Showdown tree'): environment.identity()
        with self.assertRaisesRegex(c.DatasetError, 'entry script'):
            prep.ReplayEnvironment(self.root/'bridge'/'battle_bridge_witness_port.mjs', self.root/'showdown', self.root/'node')

    def test_python_tree_digest_mirrors_node_compiled_tree(self):
        import shutil, subprocess as sp, json
        self.replay_environment(); dist = self.root/'showdown'/'dist'
        (dist/'z.js').symlink_to(dist/'sets.json')   # symlinks are not counted (Dirent.isFile is false)
        node = shutil.which('node')
        if node is None: self.skipTest('node not installed')
        code = "const p=require(process.argv[1]); console.log(JSON.stringify(p.compiledTree(process.argv[2])));"
        out = json.loads(sp.check_output([node, '-e', code, str(Path(prep.__file__).with_name('gender_policy.cjs')), str(dist)], text=True))
        self.assertEqual((out['sha256'], out['files']), prep._tree_digest(dist))

    def test_reviewer_b4_truncated_dependency_is_refused_and_commits_nothing(self):
        environment, identity = self.bound()
        chacha = self.root/'showdown'/'node_modules'/'ts-chacha20'/'build'/'src'/'chacha20.js'
        chacha.write_bytes(b'')   # the reviewer's case: a zero-byte RNG dependency the seeded replay never calls
        never = AssertionError('must not replay')
        with patch.object(prep, 'view_binding', side_effect=lambda *a, **k: dict(self.ds.expected_binding, resources=dict(
                self.ds.expected_binding['resources'], replay_environment=k['replay'].identity()))):
            from gpu_engine import fp_journal_archive as archive, v5_fp_archive_views as replay
            with self.fake_node():
                with self.assertRaisesRegex(c.DatasetError, 'binding differs'):
                    with patch.object(archive, 'load_replay_bundle', return_value=self.archive_bundle()), \
                            patch.object(c, 'eligible_representation'), patch.object(c, 'trajectory', return_value='b'*64), \
                            patch.object(replay, 'replay_bundle', side_effect=never):
                        prep.prepare_source(self.root/'trunc', dataset=self.ds, ordinal=0, source_raw=self.raw,
                                            factory=object(), session=object(), env=object(), environment=environment)
        self.assertFalse(self.committed('trunc'))
        # declared with the truncated file itself, the snapshot binds it; the declaration then differs from the reviewed one
        with self.fake_node(): self.assertNotEqual(environment.identity(), identity)

    def test_changed_sql_template_strings_is_refused(self):
        environment, identity = self.bound()
        (self.root/'showdown'/'node_modules'/'sql-template-strings'/'index.js').write_text('module.exports = 3;\n')
        with self.fake_node():
            self.assertNotEqual(environment.identity(), identity)
            env = self.env_for(environment)   # a fresh snapshot of the changed source
            with self.assertRaisesRegex(c.DatasetError, 'private replay copy differs from its binding'):
                environment.require_env(env, identity)

    def test_dependency_tampered_inside_the_snapshot_or_an_extra_file_is_refused(self):
        environment, identity = self.bound()
        with self.fake_node(): env = self.env_for(environment)
        launch = prep._LAUNCHES[env][1]; dep = Path(launch.showdown_root)/'node_modules'/'ts-chacha20'
        never = AssertionError('must not replay')
        modules = dep.parent; os.chmod(modules, 0o755); (modules/'extra-module').mkdir(); (modules/'extra-module'/'index.js').write_text('1\n')
        with self.assertRaisesRegex(c.DatasetError, 'holds unbound files'):   # an extra unlisted module beside the bound ones
            self.run_archive(never, environment, env=env)
        (modules/'extra-module'/'index.js').unlink(); (modules/'extra-module').rmdir()
        os.chmod(dep, 0o755); (dep/'extra.js').write_text('1\n')
        with self.assertRaisesRegex(c.DatasetError, 'private replay copy changed'):   # an extra file inside a bound package
            self.run_archive(never, environment, env=env)
        (dep/'extra.js').unlink(); victim = dep/'build'/'src'/'chacha20.js'
        os.chmod(victim.parent, 0o755); os.chmod(victim, 0o644); victim.write_bytes(b'')
        with self.assertRaisesRegex(c.DatasetError, 'private replay copy changed'):
            self.run_archive(never, environment, env=env)
        self.assertFalse(self.committed('build'))

    def test_module_folder_above_the_snapshot_or_a_global_folder_refuses_the_launch(self):
        environment, identity = self.bound()
        extra = self.root/'private'/'node_modules'/'extra-module'; extra.mkdir(parents=True)
        (extra/'index.js').write_text('module.exports = "not loaded";\n')
        with self.fake_node(), self.assertRaisesRegex(c.DatasetError, 'module folder above the replay snapshot'):
            self.env_for(environment)
        import shutil; shutil.rmtree(self.root/'private'/'node_modules')
        prep._LOADED_CHECKED.clear()
        self.load_globals = [str(self.root/'home'/'.node_modules')]; (self.root/'home'/'.node_modules').mkdir(parents=True)
        with self.fake_node(), self.assertRaisesRegex(c.DatasetError, 'global module folder'):
            self.env_for(environment)

    def test_load_outside_the_bound_snapshot_or_a_missing_dependency_refuses_the_launch(self):
        environment, identity = self.bound()
        prep._LOADED_CHECKED.clear()
        self.load_extra = [str(self.root/'showdown'/'node_modules'/'unbound-package'/'index.js')]   # loaded from staging
        with self.fake_node(), self.assertRaisesRegex(c.DatasetError, 'outside the bound snapshot'):
            self.env_for(environment)
        prep._LOADED_CHECKED.clear(); self.load_extra = []; self.load_fails = True   # a module missing from the snapshot
        with self.fake_node(), self.assertRaisesRegex(c.DatasetError, 'load check failed: Error: Cannot find module'):
            self.env_for(environment)

    def commit_inventory(self, directory, *, bound=True):
        """A complete set of committed bundles through the public commit path (prep._seal, data.save_prepared)."""
        from test_gpu_engine_v5_reply_contract import arrays, census
        environment, identity = self.bound()
        if not bound:
            doc = self.ds.read(); doc['binding']['resources'].pop('replay_environment')
            raw = c.canonical(doc); self.ds = data.Dataset(raw, hashlib.sha256(raw).hexdigest(), doc['binding'])
        view = self.ds.read()['binding']
        for i, game in enumerate(self.ds.read()['games']):
            values = arrays(self.ds, i, n=4)
            if game['origin'] == 'fp': values['opponent_type'][:] = 5
            else: values['opponent_type'][:] = np.where(values['rating'] <= 0, 1, np.where(values['rating'] < 1200, 2,
                                                        np.where(values['rating'] < 1500, 3, 4)))
            execution = dict(schema='pokezero.reply.prepared-source.v1', source_archive_sha256=view['source_archive_sha256'],
                             resources_sha256=c.sha(view['resources']), target=None,
                             inputs_sha256=data.array_digest(values), outputs_sha256=data.array_digest(values))
            prepared = prep._seal(values, dataset=self.ds, ordinal=i, census=census(values),
                                  status='excluded' if game['role'] in ('excluded', 'retired', 'unused') else 'accepted', execution=execution)
            data.save_prepared(self.root/directory, prepared, dataset=self.ds)
        return self.root/directory

    def test_reviewer_b4_complete_unbound_bundles_cannot_acquire_a_new_manifest(self):
        build = self.commit_inventory('unbound-complete', bound=False)
        self.assertEqual(len(data.recover_manifest(build, dataset=self.ds, complete=True)), len(self.ds.read()['games']))
        with self.assertRaisesRegex(c.DatasetError, 'requires a declared replay environment'):
            data.publish_manifest(build, dataset=self.ds)
        self.assertFalse((build/'manifest.json').exists())

    def test_bound_inventory_publishes_and_a_historical_manifest_still_opens(self):
        from gpu_engine import v5_reply_store as store
        bound = self.commit_inventory('bound-complete')
        sha = data.publish_manifest(bound, dataset=self.ds)
        self.assertEqual(sha, data.publish_manifest(bound, dataset=self.ds))
        # historical: a manifest published for an unbound inventory before this rule stays readable and fit-loadable
        old = self.commit_inventory('historical', bound=False)
        with patch.object(data, '_require_replay_binding'):   # the publisher as it was before the rule
            historical = data.publish_manifest(old, dataset=self.ds)
        self.assertEqual(data.publish_manifest(old, dataset=self.ds), historical)
        store_sha = store.materialize(old/'manifest.json', self.root/'historical-store', dataset=self.ds, manifest_sha256=historical)
        with store.load_store(self.root/'historical-store', store_sha256=store_sha, dataset_sha256=self.ds.sha256,
                              expected_binding=self.ds.expected_binding, purpose='fit') as loaded:
            self.assertGreater(loaded.count('train'), 0)

    def test_env_python_side_runs_on_the_snapshot_and_its_set_source_must_equal_the_bound_one(self):
        from types import SimpleNamespace as NS
        environment, identity = self.bound()
        with self.fake_node(): env = self.env_for(environment)
        launch = prep._LAUNCHES[env][1]
        # the env's own root (set source, dex) is the snapshot, which holds the bound set-source files
        self.assertEqual(str(env.config.showdown_root), launch.showdown_root)
        for rel in prep.REPLAY_SET_SOURCE_FILES: self.assertTrue((Path(launch.showdown_root)/rel).is_file())
        self.assertFalse((Path(launch.showdown_root)/'data'/'random-battles'/'gen3'/'other.ts').exists())
        bound = self.ds.expected_binding['resources']['source_sha256']
        self.assertIsNone(prep._env_set_source(env))   # no belief engine: refused, never silently accepted
        env._belief_set_source = NS(metadata=NS(source_hash='0123456789abcdef'))
        self.assertEqual(prep._env_set_source(env), c.sha({'pinned_source_hash': '0123456789abcdef'}))
        from gpu_engine import fp_journal_archive as archive, v5_fp_archive_views as replay
        never = AssertionError('must not replay')
        with self.fake_node(), patch.object(archive, 'load_replay_bundle', return_value=self.archive_bundle()), \
                patch.object(c, 'eligible_representation'), patch.object(c, 'trajectory', return_value='b'*64), \
                patch.object(replay, 'replay_bundle', side_effect=never), \
                patch.object(prep, 'view_binding', return_value=self.ds.expected_binding):
            with self.assertRaisesRegex(c.DatasetError, "set source differs from the bound reconstruction source"):
                prep.prepare_source(self.root/'set-source', dataset=self.ds, ordinal=0, source_raw=self.raw,
                                    factory=object(), session=object(), env=env, environment=environment)
        self.assertFalse(self.committed('set-source'))
        # a set source changed DURING replay is refused after it
        def swap(*a, **k):
            env._belief_set_source = NS(metadata=NS(source_hash='fedcba9876543210')); return self.accepted()
        sources = iter([bound, 'other'])
        with self.fake_node(), patch.object(archive, 'load_replay_bundle', return_value=self.archive_bundle()), \
                patch.object(c, 'eligible_representation'), patch.object(c, 'trajectory', return_value='b'*64), \
                patch.object(replay, 'replay_bundle', side_effect=swap), \
                patch.object(prep, '_env_set_source', side_effect=lambda e: next(sources)), \
                patch.object(prep, 'view_binding', return_value=self.ds.expected_binding):
            with self.assertRaisesRegex(c.DatasetError, "set source differs"):
                prep.prepare_source(self.root/'set-source-2', dataset=self.ds, ordinal=0, source_raw=self.raw,
                                    factory=object(), session=object(), env=env, environment=environment)
        self.assertFalse(self.committed('set-source-2'))

    def test_declared_replay_environment_shape_is_exact(self):
        environment, identity = self.bound()
        for change in (lambda e: e['bridge'].pop('battle_bridge_witness_port.mjs'),
                       lambda e: e['bridge'].update({'extra.mjs': 'a'*64}),
                       lambda e: e.update(node_version='22'), lambda e: e.update(showdown_compiled_tree_sha256='x'),
                       lambda e: e.update(showdown_compiled_files=0), lambda e: e.update(extra=1),
                       lambda e: e.pop('dependency_set_sha256'), lambda e: e.update(dependency_files=0),
                       lambda e: e.pop('python_set_source_sha256')):
            doc = self.ds.read(); change(doc['binding']['resources']['replay_environment'])
            raw = c.canonical(doc)
            with self.assertRaises(c.DatasetError): data.Dataset(raw, hashlib.sha256(raw).hexdigest(), doc['binding'])

    def test_new_inventory_with_replayed_archive_games_must_declare_the_environment(self):
        environment, identity = self.bound()
        bound = self.ds.read()
        self.assertEqual(prep.declare(bound).sha256, self.ds.sha256)
        unbound = self.ds.read(); unbound['binding']['resources'].pop('replay_environment')
        with self.assertRaisesRegex(c.DatasetError, 'must declare its replay environment'): prep.declare(unbound)
        raw = c.canonical(unbound); data.Dataset(raw, hashlib.sha256(raw).hexdigest(), unbound['binding'])   # still readable

    def test_replay_environment_joins_the_resource_identity_checked_per_source(self):
        from types import SimpleNamespace as NS
        from pokezero.dex import ShowdownDex
        from gpu_engine import fp_journal_archive as archive, v5_fp_archive_views as replay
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
            counter = iter(range(100)); env = self.env_for(environment)
            def run(after=None):
                def replayed(*a, **k):
                    if after: after()
                    return self.accepted()
                with patch.object(prep, 'view_binding', side_effect=observed), \
                        patch.object(archive, 'load_replay_bundle', return_value=self.archive_bundle()), \
                        patch.object(c, 'eligible_representation'), patch.object(c, 'trajectory', return_value='b'*64), \
                        patch.object(replay, 'replay_bundle', side_effect=replayed) as called, \
                        patch.object(prep, '_env_set_source', side_effect=lambda e: self.ds.expected_binding['resources']['source_sha256']):
                    return prep.prepare_source(self.root/f'build-{next(counter)}', dataset=self.ds, ordinal=0, source_raw=self.raw,
                        factory=factory, tables=tables, session=object(), env=env, environment=environment), called
            record, called = run(); called.assert_called_once(); self.assertEqual(record['status'], 'accepted')
            rest = environment.bridge.parent/'battle_bridge_reference_rest.mjs'
            sets = self.root/'showdown'/'dist'/'sets.json'
            for mutate, label in ((lambda: setattr(self, 'node_version', 'v23.0.0'), 'node'),
                                  (lambda: sets.write_text('{"b": 2}\n'), 'tree'),
                                  (lambda: rest.write_text('// stale\n'), 'bridge')):
                keep = (self.node_version, rest.read_text(), sets.read_text())
                def restore():
                    self.node_version = keep[0]; rest.write_text(keep[1]); sets.write_text(keep[2])
                mutate()
                with self.assertRaises(c.DatasetError, msg=label): run()
                restore()
                with self.assertRaises(c.DatasetError, msg=label): run(after=mutate)
                restore()

if __name__ == '__main__': unittest.main()
