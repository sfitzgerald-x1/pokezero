"""The table byte-identity gate (gpu_engine.table_gate) in full: recorded games replayed through the engine step.

PROVISIONAL: this full gate's one clean base-versus-head run was made on gate code from before the trigger and comparator
corrections; until a clean run on the current gate code, it is not an admission criterion for any change, and a change
that relies on it says that it ran on the provisional gate.

Not in any CI selection: the gate replays the games through the public engine step, whose compile does not fit a hosted
runner; it runs on an accelerator. tests/test_table_gate.py is the nightly encoder-only subset over a stored fixture of
these states.

Base versus head, on a common recording, inside ONE supervised job (docs/table_gate.md): the supervisor launches the
base tree's ``record`` (which also encodes) and the changed tree's ``replay`` twice, in separate processes, on one
device, with a fresh job-private compile cache, and writes the job's manifest; then, in the changed tree:

    python -m gpu_engine.table_gate_world supervise JOB --base-tree BASE --head-tree HEAD --mode replay --device D
    POKEZERO_TABLE_GATE_MANIFEST=JOB/manifest.json POKEZERO_TABLE_GATE_RECORDING=JOB/recording.npz \
        python -B -m unittest tests.test_table_gate_full

The base-versus-head test calls table_gate_job.verdict on the manifest and the job's three files (JOB/base.npz,
JOB/head-1.npz, JOB/head-2.npz), the only qualifying comparison; a refusal fails it. Without
POKEZERO_TABLE_GATE_MANIFEST it skips; a run that is to count must have it run.

Fixture: gpu_engine/table_gate_world.py. The 32 corpus games (CorpusWorld; POKEZERO_TABLE_GATE_CORPUS=0 for the eight
games, whose recording does not match the stored fixture) played on the device engine by a seeded uniform-random legal policy for
both seats; bundle A from the unchanged production preparation.

- the recording is a set of real, distinct decision states (not one state repeated);
- the gate's encoding equals the production encoder, engine step, calculator and actor called directly, compiled here
  and not through the gate's programs (an independent oracle);
- base versus head: the changed tree's encoding of the common recording (encoder, calculator, actor) is 0 differing
  bytes against the base tree's, under the 'complete' profile;
- the determinism control (bundle A against a second, independently compiled bundle of the same tables, in this tree)
  is 0 differing bytes in every channel; it is not the gate: a change in the shared compiler moves both of its sides;
- the gate can fail: one K1 prior lane, one belief fact-mask bit (read by the belief fold in the engine step), one
  calculator class-table entry and one category vocabulary row, each changed in bundle B only, each give differing
  bytes in the channel that reads it;
- the stored fixture of the nightly subset is these states: encoded from storage, it equals the replay's rows; with
  POKEZERO_TABLE_GATE_FIXTURE_OUT set, the fixture is written there instead.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

from _showdown_root import requires_showdown
from gpu_engine.table_gate_world import (CANONICAL, CANONICAL_CORPUS, NON_CANONICAL, ORACLE_STEPS, CorpusWorld,
                                         OracleEngine, World, _emit, _progress, admit_canonical, check_reproduction,
                                         fixture_digest, low_optimization, reuse_evidence)

FIXTURE = Path(__file__).parent / 'fixtures' / 'table_gate' / 'states.npz'
# The stored fixture holds the corpus (CorpusWorld: 32 games chosen for coverage); POKEZERO_TABLE_GATE_CORPUS=0 plays the
# eight games instead (then the stored-fixture test needs POKEZERO_TABLE_GATE_FIXTURE_OUT).
GAMES_WORLD = World if os.environ.get('POKEZERO_TABLE_GATE_CORPUS') == '0' else CorpusWorld


@requires_showdown('the gate plays games on the pinned generator\'s teams and tables')
class TableGateFullTests(GAMES_WORLD, unittest.TestCase):
    _cache = {}

    @classmethod
    def setUpClass(cls):
        cls.build()
        common = os.environ.get('POKEZERO_TABLE_GATE_RECORDING')
        if common and Path(common).exists():
            cls.recording, _ = cls.gate.load_recording(common, cls.engine_tables, cls.initial)
            _progress('setup: loaded the common recording')
        else:
            cls.recording = cls.gate.record(cls.engine_tables, cls.initial, cls.bundle_a, policy_seed=cls.POLICY_SEED,
                                            compile_spec=low_optimization(), progress=_progress)
            if common:
                cls.gate.save_recording(common, cls.recording, **cls.identity())
        _progress(f'setup: recorded {cls.recording.states} decision states in {len(cls.recording.actions)} steps')

    @classmethod
    def tearDownClass(cls):
        cls.cleanup()

    @classmethod
    def encoded(cls, name, bundle, *, full):
        key = ('encoded', name, full)
        if key not in cls._cache:
            options = dict(params=cls.params(), config=cls.config()) if full else {}
            cls._cache[key] = cls.gate.encode(cls.recording, bundle, progress=_progress, **options)
        return cls._cache[key]

    def gate_against_a(self, name, bundle_b, *, full):
        a = self.encoded('a', self.full_bundle_a() if full else self.bundle_a, full=full)
        b = self.gate.encode(self.recording, bundle_b, progress=_progress,
                             **(dict(params=self.params(), config=self.config()) if full else {}))
        report = self.gate._byte_diff(a, b, profile='complete' if full else 'encoder-only')   # in-process test aid
        _emit(name, report)
        return report

    served = {}

    def served_from_cache(self, oracle, name, args, gate_key):
        """Compile one of the oracle's engine programs (OracleEngine.compile: the key it is about to request is
        computed from the one CompileSpec first, and a key other than ``gate_key``, the key the gate's own compile
        requested for these arguments, refuses BEFORE compiling). With a persistent compilation cache configured (an
        accelerator run), ``gate_key`` must already be in it and the compile must be a cache hit and not a miss; else
        this fails, before compiling when the key is absent. Without one (CPU), it compiles."""
        from jax._src import config, monitoring
        directory = config.compilation_cache_dir.value

        def compile_now():
            try:
                return oracle.compile(name, *args, expect=gate_key)
            except self.gate.Refused as refusal:
                self.fail(str(refusal))
        if not directory:
            self.served[name] = 'compiled (no persistent compilation cache configured)'
            return compile_now()
        self.assertTrue((Path(directory) / f'{gate_key}-cache').exists(),
                        f'{name}: the gate\'s key is not in the persistent compilation cache; not compiling it cold')
        events = []

        def listen(event, **kwargs):
            events.append(event)
        monitoring.register_event_listener(listen)
        try:
            identity = compile_now()
        finally:
            monitoring.unregister_event_listener(listen)
        self.assertEqual(identity['cache_key'], gate_key, name)
        self.assertIn('/jax/compilation_cache/cache_hits', events, name)
        self.assertNotIn('/jax/compilation_cache/cache_misses', events, name)
        self.served[name] = 'served from the persistent compilation cache'
        return identity

    @classmethod
    def bundle_b(cls):
        if 'bundle_b' not in cls._cache:
            cls._cache['bundle_b'] = cls.independent_bundle()
        return cls._cache['bundle_b']


    # ------------------------------------------------------------------------------------------- the recording

    def test_recording_is_many_distinct_real_decision_states(self):
        r = self.recording
        self.assertGreaterEqual(r.states, 200)
        self.assertLessEqual(int(r.capped.sum()), 2)                     # the games end
        self.assertGreaterEqual(len(r.actions), 20)
        encoded = self.encoded('a', self.bundle_a, full=False)
        self.assertEqual(encoded.states, r.states)
        rows = [hashlib.sha256(encoded.observation['numeric_features'][n].tobytes()
                               + encoded.observation['categorical_ids'][n].tobytes()).hexdigest() for n in range(encoded.states)]
        # Decision states are distinct (a recorder that repeats one state fails here).
        self.assertGreaterEqual(len(set(rows)), int(0.9 * encoded.states))
        self.assertEqual(len({(int(g), int(s), int(t)) for g, s, t in zip(encoded.game, encoded.seat, encoded.step)}),
                         encoded.states)
        print('TABLE_GATE ' + json.dumps(dict(case='recording', states=r.states, steps=len(r.actions), games=self.GAMES,
                                              capped=int(r.capped.sum()), distinct_states=len(set(rows)),
                                              census=encoded.census), sort_keys=True), file=sys.stderr, flush=True)

    # ------------------------------------------------------------------------------------------- independent oracle

    def test_gate_encoding_equals_direct_production_calls(self):
        """The first ORACLE_STEPS steps rebuilt with the production calls only (initialize/step with public trackers,
        the device encoder with the tracker readout, v5_model.calc_features and v5_model.forward), compiled here and not
        through the gate's programs: every channel bytewise equal to the gate's encoding of the same states."""
        import jax
        from pokezero import v5_calc_model as cm
        from gpu_engine import benchmark_device_selfplay as sampling, engine_device_observation as encoder
        from gpu_engine import engine_device_trackers as trackers, table_gate_fixture as fixture, transition, v5_model
        j = self.j
        self.assertIs(type(self.prepared), fixture.RegressionPrepared)
        table, tables = fixture.unwrap_regression_tables(self.prepared)
        encoded = self.encoded('a', self.full_bundle_a(), full=True)     # the gate's programs compile first

        def observe(state, public, t):
            b = state.hp.shape[0]
            masks = transition.action_mask(state, table)
            return sampling.request_seats(state), [encoder.encode(state, trackers.readout(public, j.full(b, s, j.int32)), t,
                                                                  observer_sides=j.full(b, s, j.int32),
                                                                  legal_action_mask=masks[:, s]) for s in range(2)]
        # The engine programs: called here (OracleEngine), lowered with the gate's argument layout and compiled with
        # the recording's CompileSpec, the one the gate's programs compiled with (TableGateReuseTests shows on CPU that
        # the two lowerings are one module with one compile-cache key, and that both actual compile calls request it).
        # The key the oracle's compile is about to request must be the key the gate's compile requested, else it
        # refuses before compiling; on an accelerator it must then be served from the persistent cache.
        spec = self.recording.compile_spec
        programs = self.gate.engine_programs(table, spec)
        oracle = OracleEngine(table, tables, spec)
        evidence = {}

        def compiled(name, *args):
            gate_key = getattr(programs, name).requested(*args, tables=tables)['cache_key']
            evidence[name] = self.served_from_cache(oracle, name, args, gate_key)
        compiled('initialize', self.initial)
        state, public = oracle('initialize', self.initial)
        observe = jax.jit(observe)
        compiled('advance', state, public, j.asarray(self.recording.actions[0]))
        print('TABLE_GATE ' + json.dumps(dict(case='oracle_reuse', evidence=evidence, served=self.served), sort_keys=True),
              file=sys.stderr, flush=True)
        fields = tuple(self.gate.OBSERVATION_SCHEMA)
        seen = {f: [] for f in fields}
        for t in range(ORACLE_STEPS):
            asked, views = observe(state, public, tables)
            asked = np.asarray(asked)
            np.testing.assert_array_equal(asked, self.recording.requested[t])
            for row, seat in np.argwhere(asked):
                for f in fields:
                    seen[f].append(np.asarray(getattr(views[seat], f))[row])
            state, public, invalid = oracle('advance', state, public, j.asarray(self.recording.actions[t]))
        n = len(seen['numeric_features'])
        self.assertGreaterEqual(n, 16)
        for f in fields:
            mine = np.stack(seen[f])
            self.assertEqual(mine.tobytes(), np.ascontiguousarray(encoded.observation[f][:n]).tobytes(), f)
        # The calculator and the actor on the first 16 decision rows, from the oracle's own rows.
        config, calc = self.config(), self.full_bundle_a().calc
        params = dict(self.params(), **{cm.TABLE_PREFIX + k: v for k, v in calc.items()})
        inputs = dict(numeric_features=j.asarray(np.stack(seen['numeric_features'][:16])[:, None]),
                      categorical_ids=j.asarray(np.stack(seen['categorical_ids'][:16])[:, None]),
                      token_type_ids=j.asarray(np.stack(seen['token_type_ids'][:16])[:, None]),
                      attention_mask=j.asarray(np.stack(seen['attention_mask'][:16])[:, None]),
                      history_mask=j.ones((16, 1), bool))
        features = jax.jit(lambda p, x: v5_model.calc_features(p, x, config))(params, inputs)
        flat = {jax.tree_util.keystr(k): np.asarray(v) for k, v in jax.tree_util.tree_leaves_with_path(features)}
        self.assertEqual(set(flat), set(encoded.calc))
        for k, v in flat.items():
            self.assertEqual(v.tobytes(), np.ascontiguousarray(encoded.calc[k][:16]).tobytes(), k)
        output = jax.jit(lambda p, x: v5_model.forward(p, x, config, compute_dtype='bfloat16'))(params, inputs)
        for name in ('policy_logits', 'value', 'value_logits'):
            self.assertEqual(np.asarray(getattr(output, name)).tobytes(), encoded.outputs[name][:16].tobytes(), name)
        self.assertTrue(np.isfinite(np.asarray(output.policy_logits)).any())

    # ------------------------------------------------------------------------------------------- base versus head

    def test_base_versus_head_on_a_common_recording(self):
        """The gate, through table_gate_job.verdict only: the job's manifest (POKEZERO_TABLE_GATE_MANIFEST) and its three
        files. The verdict refuses unless the files are the ones the supervisor recorded, on the trees it names, the
        head's two launches are on one device and runtime and byte-identical over the complete recording, and base ran
        on that device and runtime; a refusal fails this test, never passes it. This process must run in the manifest's
        head tree, on the manifest's recording. Then base against head-1, 'complete' profile: 0 differing bytes."""
        from gpu_engine import table_gate_job as J
        path = os.environ.get('POKEZERO_TABLE_GATE_MANIFEST')
        if not path:
            self.skipTest('POKEZERO_TABLE_GATE_MANIFEST (the supervised job\'s manifest) is not set')
        job = Path(path).absolute().parent
        try:
            m = J.load_manifest(path)
            self.assertEqual(J.tree_digest(Path(__file__).resolve().parents[1]), m.head_tree,
                             'this test does not run in the manifest\'s head tree')
            recording = os.environ.get('POKEZERO_TABLE_GATE_RECORDING')
            self.assertEqual(m.mode, 'replay')
            self.assertTrue(recording and J.file_digest(recording) == m.recording_file, 'not the manifest\'s recording')
            files = dict({role: str(job / f'{role}.npz') for role in J.ROLES}, recording=str(recording))
            report, receipt = J.verdict(m, files)
        except J.Refused as refusal:
            self.fail(f'the verdict refused (never a pass): {refusal}')
        print('TABLE_GATE ' + json.dumps(dict(case='verdict', receipt=json.loads(J.receipt_json(receipt))),
                                         sort_keys=True), file=sys.stderr, flush=True)
        _emit('base_versus_head', report)
        self.assertEqual(report.states, self.recording.states)
        for channel, c in report.channels.items():
            self.assertEqual(c['differing_bytes'], 0, channel)
        self.assertTrue(report.identical)

    # ------------------------------------------------------------------------------------------- determinism control

    def test_self_gate_replay_is_byte_identical(self):
        """Determinism control, not the gate: the replay under a second, independently compiled set of encoder and belief
        tables (the fold reads them in the engine step) gives the same bytes; encoder channels only."""
        report = self.gate_against_a('self_replay', self.bundle_b()._replace(calc=None), full=False)
        self.assertEqual(report.states, self.recording.states)
        self.assertEqual(set(report.channels), {'categorical_ids', 'numeric_features', 'structure'})
        self.assertEqual(report.differing_bytes, 0)
        self.assertGreater(report.bytes_compared, 0)

    def test_self_gate_is_byte_identical_in_every_channel(self):
        """Determinism control, not the gate, in every channel."""
        report = self.gate_against_a('self', self.bundle_b(), full=True)
        self.assertEqual(set(report.channels), {'categorical_ids', 'numeric_features', 'structure', 'calc_features',
                                                'policy_logits', 'value', 'value_logits'})
        n = report.states
        self.assertEqual(n, self.recording.states)
        expected = dict(categorical_ids=n * 29 * 41 * 4, numeric_features=n * 29 * 132 * 4, policy_logits=n * 9 * 4,
                        value=n * 4, value_logits=n * self.config().value_bins * 4)
        for channel, size in expected.items():
            self.assertEqual(report.channels[channel]['bytes'], size, channel)
        self.assertGreater(report.channels['calc_features']['bytes'], 0)
        self.assertGreater(report.channels['structure']['bytes'], 0)
        self.assertEqual(set(report.channels), {'categorical_ids', 'numeric_features', 'structure', 'calc_features',
                                                'policy_logits', 'value', 'value_logits'})
        for channel, c in report.channels.items():
            self.assertEqual(c['differing_bytes'], 0, channel)
        self.assertTrue(report.identical)
        self.assertEqual(report.differences, [])

    # ------------------------------------------------------------------------------------------- the gate can fail

    def test_fail_one_k1_prior_lane(self):
        """One K1 prior lane (lanes 64-127) of the species game 0's second seat leads with."""
        belief = self.bundle_a.observation.belief
        lead = int(np.asarray(self.initial.species)[0, 1, 0])
        sid = int(np.asarray(belief.source_species)[lead])
        p1 = np.array(belief.law_p1)
        lane = int(np.argmax(p1[sid]))
        self.assertGreater(p1[sid, lane], 0)
        p1[sid, lane] *= np.float32(0.5)
        bundle = self.gate.Bundle(self.bundle_a.observation._replace(belief=belief._replace(law_p1=self.j.asarray(p1))))
        report = self.gate_against_a('k1_prior_lane', bundle, full=False)
        self.assertGreater(report.channels['numeric_features']['differing_bytes'], 0)
        self.assertEqual(report.channels['categorical_ids']['differing_bytes'], 0)
        self.assertTrue(any(d['channel'] == 'numeric_features' and d['position'][0] in range(23, 29)
                            and 64 <= d['position'][1] < 128 for d in report.differences))

    def test_fail_one_belief_fact_mask_bit(self):
        """One move fact-mask bit: the first move a mon revealed in the games, cleared for that mon's true set."""
        public = self.recording.final_public
        row, side, slot, k = next(tuple(int(x) for x in at) for at in np.argwhere(public['observed_moves'] > 0)
                                  if public['species'][at[0], at[1], at[2]] > 0)
        move = int(public['observed_moves'][row, side, slot, k])
        species = int(public['species'][row, side, slot])
        physical = int(np.flatnonzero(public['physical_to_public'][row, side] == slot)[0])
        self.assertEqual(int(np.asarray(self.initial.species)[row, side, physical]), species)
        variant = int(self.true_variant(row, side, physical))
        belief = self.bundle_a.observation.belief
        mask = np.array(belief.move_mask)
        bit = np.uint32(1 << (variant % 32))
        self.assertTrue(mask[species, move, variant // 32] & bit)
        mask[species, move, variant // 32] &= ~bit
        bundle = self.gate.Bundle(self.bundle_a.observation._replace(belief=belief._replace(move_mask=self.j.asarray(mask))))
        report = self.gate_against_a('fact_mask_bit', bundle, full=False)
        self.assertGreater(report.channels['numeric_features']['differing_bytes'], 0)

    def test_fail_one_calculator_class_table_entry(self):
        """One defender-class max HP of the K1 class tables, for the true set of game 0's second-seat lead."""
        from pokezero.randbat import canonical_gen3_randbat_species_id
        lead = int(np.asarray(self.initial.species)[0, 1, 0])
        name = canonical_gen3_randbat_species_id(self.metadata['vocabulary']['species'][lead])
        s = sorted(self.k1()['species']).index(name) + 1
        variant = int(self.true_variant(0, 1, 0))
        calc = {k: np.array(v, copy=True) for k, v in self.full_bundle_a().calc.items()}
        d = int(calc['k.var_def'][s, variant])
        self.assertGreaterEqual(d, 0)
        calc['k.def_max_hp'][s, d] += 37
        report = self.gate_against_a('calc_class_entry', self.bundle_a._replace(calc=calc), full=True)
        self.assertIn('calc_features', report.channels)
        self.assertGreater(report.channels['calc_features']['differing_bytes'], 0)
        for channel in ('categorical_ids', 'numeric_features', 'structure'):
            self.assertEqual(report.channels[channel]['differing_bytes'], 0, channel)

    def test_fail_one_category_vocabulary_row_and_the_actor_sees_it(self):
        """One species' category row remapped to another species' row: names differ, and so do the actor's outputs."""
        observation = self.bundle_a.observation
        own, foe = (int(np.asarray(self.initial.species)[0, side, 0]) for side in (0, 1))
        rows = np.array(observation.species)
        other = foe if rows[foe] != rows[own] else next(i for i in range(1, len(rows)) if rows[i] and rows[i] != rows[own])
        rows[own] = rows[other]
        bundle = self.full_bundle_a()._replace(observation=observation._replace(species=self.j.asarray(rows)))
        report = self.gate_against_a('category_row', bundle, full=True)
        self.assertTrue({'policy_logits', 'value'} <= set(report.channels), sorted(report.channels))
        self.assertGreater(report.channels['categorical_ids']['differing_bytes'], 0)
        self.assertGreater(report.channels['policy_logits']['differing_bytes'], 0)
        self.assertGreater(report.channels['value']['differing_bytes'], 0)

    # ------------------------------------------------------------------------------------------- the stored fixture

    def stored_states_across_mechanics(self):
        """Across a mechanics revision, trajectory-free: the committed fixture's STORED states (admitted), encoded with
        this tree's tables, against the registered per-field expectation with its hashed allow-list
        (table_gate_fixture.compare_stored_state_encoding), and their float bytes against an independently compiled
        bundle in this process. Reads the stored file only: never a fresh recording, its length or its steps, and never
        a fresh replay's rows."""
        from gpu_engine import table_gate_fixture as F
        canonical, canonical_identity = self.gate.load_snapshot(FIXTURE, *self.templates())
        self.assertEqual(self.gate.snapshot_digest(canonical), CANONICAL_CORPUS['snapshot_sha256'])
        print('TABLE_GATE ' + json.dumps(dict(case='fixture_header', header=canonical_identity), sort_keys=True),
              file=sys.stderr, flush=True)
        self.assertEqual(self.mismatches(canonical_identity), [])
        stored = self.gate.encode_snapshot(canonical, self.engine_tables, self.bundle_a)
        try:
            report = F.compare_stored_state_encoding(stored)
        except F.RegressionFixtureError as refusal:
            self.fail(str(refusal))
        self.assertEqual(report['states'], CANONICAL_CORPUS['decision_states'])
        self.assertEqual(report['steps'], canonical.steps.tolist())
        stored_b = self.gate.encode_snapshot(canonical, self.engine_tables, self.bundle_b()._replace(calc=None))
        control = self.gate._byte_diff(stored, stored_b, profile='encoder-only')   # in-process test aid
        self.assertTrue(control.identical, f'fixed-input stored-state encoding differed: {control.differences[:3]}')
        self.assertEqual(control.states, CANONICAL_CORPUS['decision_states'])
        self.assertEqual(control.differing_bytes, 0)
        return report, control

    def test_stored_fixture_is_these_states(self):
        """The nightly subset's fixture: always admits the committed canonical fixture and verifies its stored-bytes
        digest against ``table_gate_fixture.FIXTURE_MECHANICS_REVISION[0]`` (never reading a revision from the stored
        file). Then compares ``FIXTURE_MECHANICS_REVISION[1]`` with the running ``ENGINE_MECHANICS_REVISION``:

        - EQUAL (same mechanics revision as the committed fixture): runs historical reproduction — when
          ``POKEZERO_TABLE_GATE_FIXTURE_OUT`` is set, writes the snapshot and checks discrete reproduction of the
          canonical corpus; compares the stored fixture's encoding byte for byte against the replay's rows.
        - DIFFERENT (across a mechanics revision): explicit named branch (not a skip). Two separate checks. (1) The
          fixed-input comparison is trajectory-free (stored_states_across_mechanics): the stored states, encoded with
          this tree's tables, against the registered per-field expectation and in-process against an independent bundle;
          it reads no fresh recording, length, steps or replay rows. (2) A fresh round trip at the head: record at head,
          save/reload its snapshot, replay at head, the snapshot's encoding equal to its own replay byte for byte.
          ``POKEZERO_TABLE_GATE_FIXTURE_OUT`` never names the committed fixture."""
        from gpu_engine import mechanics_pin, table_gate_fixture as F
        out = os.environ.get('POKEZERO_TABLE_GATE_FIXTURE_OUT')
        if out and Path(out).resolve() == FIXTURE.resolve():
            self.fail('POKEZERO_TABLE_GATE_FIXTURE_OUT names the committed fixture, which is never written')
        is_corpus = issubclass(type(self), CorpusWorld)
        if is_corpus:
            admit_canonical(FIXTURE)                       # the committed fixture: its stored bytes, every one
        stored_fixture_sha = fixture_digest(FIXTURE)
        fixture_rev = F.resolve_fixture_mechanics_revision(stored_fixture_sha)
        running_rev = mechanics_pin.ENGINE_MECHANICS_REVISION
        if (type(running_rev) is not str or len(running_rev) != 40
                or not all(ch in '0123456789abcdef' for ch in running_rev)):
            self.fail(f'malformed ENGINE_MECHANICS_REVISION: {running_rev!r}')

        if running_rev == fixture_rev:
            steps = [t for t in self.FIXTURE_STEPS if t < len(self.recording.actions)]
            if out:
                self.gate.save_snapshot(out, self.gate.snapshot(self.recording, self.bundle_a, steps), **self.identity(),
                                        provenance=self.provenance())
            path = out or FIXTURE
            label = NON_CANONICAL if out else CANONICAL
            snap, identity = self.gate.load_snapshot(path, *self.templates())
            if is_corpus:
                canonical = snap if not out else self.gate.load_snapshot(FIXTURE, *self.templates())[0]
                self.assertEqual(self.gate.snapshot_digest(canonical), CANONICAL_CORPUS['snapshot_sha256'])
                if out:                                    # a newly generated fixture: its discrete content only
                    try:
                        check_reproduction(snap, canonical)
                    except self.gate.Refused as refusal:
                        self.fail(str(refusal))
            print('TABLE_GATE ' + json.dumps(dict(case='fixture_header', header=identity), sort_keys=True),
                  file=sys.stderr, flush=True)
            self.assertEqual(self.mismatches(identity), [])
            self.assertEqual(snap.steps.tolist(), steps)
            stored = self.gate.encode_snapshot(snap, self.engine_tables, self.bundle_a)
            replay = self.encoded('a', self.bundle_a, full=False)
            at = np.isin(replay.step, snap.steps)
            for name in ('game', 'step', 'seat'):
                np.testing.assert_array_equal(getattr(stored, name), getattr(replay, name)[at])
            for name, value in stored.observation.items():
                self.assertEqual(np.ascontiguousarray(value).tobytes(),
                                 np.ascontiguousarray(replay.observation[name][at]).tobytes(), name)
            print('TABLE_GATE ' + json.dumps(dict(
                case='fixture', branch='historical_reproduction',
                fixture_mechanics_revision=fixture_rev, engine_mechanics_revision=running_rev,
                corpus=label, path=Path(path).name, bytes=Path(path).stat().st_size,
                states=stored.states, steps=steps, observation_discrete_sha256=self.gate.discrete_digest(stored)),
                sort_keys=True), file=sys.stderr, flush=True)
            return

        # DIFFERENT mechanics revision: explicit named branch (not a skip).
        # 1. Trajectory-free fixed-input comparison on the stored states (no fresh recording, steps or replay rows).
        if is_corpus:
            stored_report, control = self.stored_states_across_mechanics()
            stored_summary = dict(stored_comparison='trajectory_free', stored_states=stored_report['states'],
                                  stored_steps=stored_report['steps'], stored_fields_differing=stored_report['differing'],
                                  stored_allow_list_sha256=stored_report['allow_list_sha256'],
                                  historical_states=control.states, historical_differing_bytes=control.differing_bytes)
        elif out:
            stored_summary = dict(stored_comparison='not_run: the eight-game world does not hold the stored fixture\'s '
                                                    'games', historical_states=0, historical_differing_bytes=0)
        else:
            self.fail('the stored fixture holds the corpus games; the eight-game world needs '
                      'POKEZERO_TABLE_GATE_FIXTURE_OUT')

        # 2. Fresh round trip at the head, a separate check: record at head, save/reload snapshot, replay at head,
        #    and verify the snapshot's encoding equals its own replay byte for byte.
        head_recording = (
            self.recording if not os.environ.get('POKEZERO_TABLE_GATE_RECORDING')
            else self.gate.record(self.engine_tables, self.initial, self.bundle_a, policy_seed=self.POLICY_SEED,
                                  compile_spec=low_optimization(), progress=_progress)
        )
        fresh_steps = [t for t in self.FIXTURE_STEPS if t < len(head_recording.actions)]
        self.assertTrue(fresh_steps, 'fresh head recording reached no fixture steps')
        fresh_snap = self.gate.snapshot(head_recording, self.bundle_a, fresh_steps)
        with tempfile.TemporaryDirectory(prefix='table-gate-roundtrip-') as scratch:
            roundtrip_path = Path(out) if out else (Path(scratch) / 'fresh_roundtrip.npz')
            self.gate.save_snapshot(roundtrip_path, fresh_snap, **self.identity(), provenance=self.provenance())
            reloaded_snap, reloaded_identity = self.gate.load_snapshot(roundtrip_path, *self.templates())
            roundtrip_bytes = roundtrip_path.stat().st_size
        self.assertEqual(self.mismatches(reloaded_identity), [])
        self.assertEqual(reloaded_snap.steps.tolist(), fresh_steps)
        self.assertEqual(self.gate.snapshot_digest(reloaded_snap), self.gate.snapshot_digest(fresh_snap))
        stored_fresh = self.gate.encode_snapshot(reloaded_snap, self.engine_tables, self.bundle_a)
        replay_fresh = (
            self.encoded('a', self.bundle_a, full=False) if head_recording is self.recording
            else self.gate.encode(head_recording, self.bundle_a, progress=_progress)
        )
        self.assertGreater(stored_fresh.states, 0)
        at = np.isin(replay_fresh.step, reloaded_snap.steps)
        for name in ('game', 'step', 'seat'):
            np.testing.assert_array_equal(getattr(stored_fresh, name), getattr(replay_fresh, name)[at])
        for name, value in stored_fresh.observation.items():
            self.assertEqual(np.ascontiguousarray(value).tobytes(),
                             np.ascontiguousarray(replay_fresh.observation[name][at]).tobytes(), name)
        print('TABLE_GATE ' + json.dumps(dict(
            case='fixture',
            branch='fresh_round_trip_cross_mechanics_revision',
            note='historical trajectory reproduction does not apply across a mechanics revision; '
                 'verified historical fixture admission, a trajectory-free comparison of the stored states with the '
                 'registered expectation, and an in-process head fresh round trip',
            fixture_mechanics_revision=fixture_rev,
            engine_mechanics_revision=running_rev,
            historical_fixture_sha256=stored_fixture_sha,
            **stored_summary,
            corpus=NON_CANONICAL if out else CANONICAL,
            path=Path(out).name if out else 'fresh_roundtrip.npz',
            bytes=roundtrip_bytes,
            states=stored_fresh.states,
            steps=fresh_steps,
            observation_discrete_sha256=self.gate.discrete_digest(stored_fresh)),
            sort_keys=True), file=sys.stderr, flush=True)


@requires_showdown('the oracle is lowered over the pinned generator\'s tables')
class TableGateReuseTests(CorpusWorld, unittest.TestCase):
    """The direct oracle reuses the gate's compiled engine programs (lowered, not compiled; the step's lowering takes
    minutes on CPU, so not in the nightly subset). For the initialisation and the step, on the stored fixture's states:
    the oracle's lowering (OracleEngine) and the gate's (table_gate.engine_programs) are the same module, with the same
    canonical-module digest, StableHLO text and persistent compile-cache key, under the one CompileSpec and under the
    comparison spec below; and each side's ACTUAL compile call (the gate's program called; the oracle's compile with the
    gate's key as its expectation), stopped at the key, requests that same key, with no refusal. And the key is a real
    measurement: it differs between the two programs, and between the gate's spec and an explicitly different
    comparison spec, keyed (not compiled) on every backend."""
    _cache = {}

    @classmethod
    def setUpClass(cls):
        cls.build()

    @classmethod
    def tearDownClass(cls):
        cls.cleanup()

    def test_oracle_lowers_to_the_gates_engine_programs(self):
        import jax
        j, table, tables = self.j, self.engine_tables, self.bundle_a.observation
        snap, _ = self.gate.load_snapshot(FIXTURE, *self.templates())
        state, public = (jax.tree.map(j.asarray, tree) for tree in (snap.states[1], snap.publics[1]))
        actions = j.zeros((state.hp.shape[0], 2), j.int32)
        args = dict(initialize=(self.initial,), advance=(state, public, actions))
        spec = low_optimization()
        oracle = OracleEngine(table, tables, spec)
        programs = self.gate.engine_programs(table, spec)
        # A comparison CompileSpec explicitly different from the gate's, on every backend: none where the gate's spec has
        # options (CPU); one option where it has none (an accelerator). Both lowerings are KEYED under it (a key probe,
        # nothing compiled; the production spec is unchanged). The options are in the key, so on every backend the module
        # digest is the same and the cache key differs.
        comparison = (self.gate.CompileSpec() if spec != self.gate.CompileSpec()
                      else self.gate.CompileSpec.of({'xla_backend_optimization_level': 1}))
        self.assertNotEqual(comparison, spec)
        found = reuse_evidence(programs, oracle, args, tables, also=(('comparison_spec', comparison),))
        print('TABLE_GATE ' + json.dumps(dict(case='oracle_reuse_and_comparison_spec_key_probe', evidence=found),
                                         sort_keys=True),
              file=sys.stderr, flush=True)
        for name, e in found.items():
            self.assertIsNone(e['requested']['oracle_refused'], name)
            self.assertEqual(e['requested']['gate'], e['gate']['cache_key'], f'{name}: the gate requests another key than probed')
            self.assertEqual(e['requested']['oracle'], e['gate']['cache_key'], f'{name}: the oracle requests another key')
            self.assertTrue(e['same'], f'{name}: ' + json.dumps(e, sort_keys=True))
            self.assertEqual(e['gate']['module'], 'jit_run')
            self.assertEqual(len(e['gate']['ir_sha256']), 64)
            # The same module under two different option sets: one digest, two keys (the options are in the key), and the
            # gate and the oracle agree under the comparison spec too.
            self.assertNotEqual(e['gate']['compiler_options'], e['comparison_spec']['gate']['compiler_options'], name)
            self.assertEqual(e['comparison_spec']['gate'], e['comparison_spec']['oracle'], name)
            self.assertEqual(e['gate']['ir_sha256'], e['comparison_spec']['gate']['ir_sha256'], name)
            self.assertNotEqual(e['gate']['cache_key'], e['comparison_spec']['gate']['cache_key'], name)
        self.assertNotEqual(found['initialize']['gate']['cache_key'], found['advance']['gate']['cache_key'])
        self.assertNotEqual(found['initialize']['gate']['ir_sha256'], found['advance']['gate']['ir_sha256'])


if __name__ == '__main__':
    unittest.main()
