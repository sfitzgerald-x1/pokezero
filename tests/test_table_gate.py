"""The table byte-identity gate's nightly subset: the comparator, its profiles and the command line; the gate command and
its admission checks; the report check; and the encoder-only check over a stored fixture of recorded decision states.

tests/test_table_gate_full.py replays whole games through the public engine step, which a hosted runner cannot compile;
it also writes and checks this fixture (tests/fixtures/table_gate/states.npz): the engine states and public tracker
carries of the 32 corpus games (table_gate_world.CorpusWorld) at a few steps. Here the fixture is encoded without the engine step, so the tables
covered are the ones the encoder, the calculator and the actor read (the belief fold's tables are covered by the full
gate only). Bundle A comes from the unchanged production preparation (gpu_engine/table_gate_world.py).

Without a Showdown checkout (ComparatorTests, CommandLineTests, JobBindingTests, RuleTests, OriginTests,
GateCommandTests):
- one flipped byte in every field the 'complete' profile admits is found in its channel, counted once and located;
  0.0 against -0.0 is a difference; a comparison of nothing is never identical; the digests the gate carries across
  runs cover integer, boolean and categorical bytes only (a float moved by one ulp leaves them unchanged);
- the command line's compare refuses, through main(), absent arrays, a missing channel or field, a row count that
  differs from the state count, duplicate or malformed decision coordinates, zero states and headers that do not name
  the same states and actor parameters, and encodings of two jobs, of no job or of one nonce on two runtimes; the
  verdict command refuses without the same job's bit-identical self-comparison, and an altered receipt is refused;
- the rule for computed floats (JobBindingTests): the runtime fingerprint names the device, driver, CUDA, cuBLAS and
  cuDNN (absent on CPU, explicitly), Python, jax, jaxlib, numpy, platform and XLA flags; a job has a fresh 128-bit
  nonce; compare refuses an encoding without a nonce, two jobs, and one nonce with two fingerprints; a process on
  another runtime cannot claim a job, and writes only its own job's encodings; the in-process comparison admits only
  encodings this process computed; the verdict requires a stored self-comparison of two processes of the same job,
  bit-identical; a receipt is checked against its encodings;
- the leaf manifest records every leaf's rank, dtype and whole shape, and nothing else;
- the report check (RuleTests) admits a report as the gate produces it and refuses every inconsistency, whatever its
  types: an unknown or missing field (a decision field among them), a malformed id, a shape of another rank or other
  dimensions than the manifest's, bytes other than the manifest's, the K1 differing-byte total among the totals, and a
  differing leaf's shape or a located example's byte count of another type that Python compares equal ([916.0], true);
- the build child's origin check (OriginTests): a first-party module loaded from outside the tree, from nowhere, or a
  module from the tool's own checkout refuses, in a unit test and in a fresh interpreter whose import path shadows the
  tree;
- the gate command on synthetic repositories (GateCommandTests), leg 1's build replaced by tables made from the
  manifest: identical tables exit 0 and differing tables 3, whatever changed; a ref, an abbreviation, a tree, an id of
  the other object format's length or in upper case, a missing or bad simulator root and every failure of the build
  (an exception, a timeout, nothing returned, a write into its tree) exit 2; the report is created exclusively and
  last, and a failed run writes none, a failure at the final print or flush included; the simulator root is resolved
  once to an absolute path (a relative one included) before its commit is recorded and before the build; the real
  build_trees routing, two distinct dumps differing at the final byte of a leaf, exits 3 and locates it; a symbolic
  link in either tree refuses; the dispatcher imports nothing from the engine; an assume-unchanged or skip-worktree
  edit in the checkout never reaches leg 1; a materialised tree is exactly its commit's tree, before and after the
  build; submodules are recorded and not materialised; a stored report whose base or head tree, folder trees,
  submodules or simulator commit is not its own, whose leaf shapes are not the manifest's (dimensions swapped with the
  same bytes included), or whose redundant shapes and counts are of another type, refuses, as do one on other trees
  and a vacuous one.

With the pinned Showdown checkout (TablesProfileTests, leg 1): this tree's compiled tables built twice, each in its own
interpreter, are identical leaf for leaf and match the manifest; one changed byte, a dtype changed with the same bytes,
a scalar against a one-element vector and a changed K1 padding row are each caught; a leaf removed on one side, a
fold-read or calculator field omitted on both sides, six leaves, zero-byte leaves and a zero-length species axis are
each refused; the dump's shapes equal the production tables' own and the manifest's (an independent oracle); each
build child accounts for the first-party modules it loaded from its tree; and Pressure's never-pressured set changed in
a copy of the tree makes leg 1 find public_foe_targeted differing.

With the pinned Showdown checkout (TableGateTests):
- the fixture is the pinned games, and its measured coverage is the one the documentation states;
- independent oracles: the production encoder, calculator and actor called directly on the stored states equal the
  gate's rows byte for byte, floats included (in-process), and a digest of the encoder rows' integer, boolean and
  categorical fields equals the pinned one (reference architecture x86_64), as does one of bundle A's tables' integer
  and boolean leaves;
- the determinism control (bundle A against an independently compiled bundle that shares no array with it, every leaf
  equal) is 0 differing bytes in every channel;
- the gate can fail: one K1 prior lane, one species pool-mask bit, one calculator class-table entry and one category
  vocabulary row, each changed in bundle B only, each give differing bytes in the channel that reads it.
"""
from __future__ import annotations

import ast
import hashlib
import importlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

from _showdown_root import requires_showdown
from gpu_engine import table_gate as G
from gpu_engine import table_gate_rule as rule
from gpu_engine.table_gate_world import (CANONICAL_CORPUS, CorpusWorld, _emit, admit_canonical, check_reproduction,
                                         fixture_digest)

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = Path(__file__).parent / 'fixtures' / 'table_gate' / 'states.npz'
# Pinned digests cover INTEGER, BOOLEAN AND CATEGORICAL leaves only. No digest of float output is carried across runs:
# XLA's CPU float output differs between x86_64 and ARM64 by up to 1 ulp, so float leaves are compared in-process, both
# sides in one job (the direct production oracle, the determinism control). Reference architecture of both pins: x86_64
# (taken on x86_64 CPU).
# sha256 of bundle A's encoder outputs on the fixture, their integer, boolean and categorical fields (categorical ids,
# token types, attention and legal-action masks, switch and move targets, error bits; table_gate.discrete_digest).
PINNED_OBSERVATION_DISCRETE_SHA256 = '91e503f89f115532d3c707b693087674580efb93824c365186c3c53aae68910c'   # the 32-game corpus fixture
# sha256 of the integer and boolean leaves of bundle A's observation tables (table_gate._digest), which the fixture's
# states were recorded under.
PINNED_TABLES_DISCRETE_SHA256 = '2d881f26273204c0f429395ca5b528213ff456fc236f4608e8c6eadd0fe7ed24'
# What the fixture's states contain (table_gate_world.coverage), as docs/table_gate.md states it.
# The committed leaf manifest's version and its leaves per family (gpu_engine/table_gate_manifest.json).
MANIFEST_VERSION = 1
MANIFEST_COUNTS = {'binding': 1, 'calculator': 129, 'observation': 175}
PINNED_COVERAGE = {'abilities': 71, 'abilities_shown': 27, 'decision_states': 657, 'evidence': {'ability_shown': 346, 'belief_conflicts': 0, 'belief_pin': 0, 'damage_dealt': 390, 'damage_taken': 423, 'excluded_abilities': 0, 'excluded_items': 401, 'item_removed': 203, 'item_shown': 424, 'law_conflict': 0, 'law_evidence': 480, 'law_stay_move': 441, 'move_revealed': 443, 'nonproc_item': 189, 'port_known': 2, 'visible_pin': 0}, 'evidence_decision': {'ability_shown': 219, 'belief_conflicts': 0, 'belief_pin': 0, 'damage_dealt': 258, 'damage_taken': 283, 'excluded_abilities': 0, 'excluded_items': 261, 'item_removed': 101, 'item_shown': 284, 'law_conflict': 0, 'law_evidence': 340, 'law_stay_move': 301, 'move_revealed': 303, 'nonproc_item': 53, 'port_known': 2, 'visible_pin': 0}, 'features': {'charge': 1, 'encore': 1, 'fainted': 346, 'hp_at_most_half': 268, 'hp_at_most_quarter': 166, 'hp_at_most_third': 226, 'hp_below_max': 404, 'recharge': 1, 'spikes': 109, 'status': 307, 'substitute': 24, 'transformed': 0, 'weather': 64, 'wish': 12}, 'features_decision': {'charge': 1, 'encore': 1, 'fainted': 206, 'hp_at_most_half': 190, 'hp_at_most_quarter': 117, 'hp_at_most_third': 158, 'hp_below_max': 293, 'recharge': 1, 'spikes': 55, 'status': 217, 'substitute': 18, 'transformed': 0, 'weather': 39, 'wish': 1}, 'items': 13, 'items_shown': 6, 'moves': 117, 'moves_revealed': 96, 'source_species': 220, 'source_species_active': 208, 'source_species_total': 220, 'species': 221, 'stored_rows': 480, 'weather_values': [0, 1, 2, 3], 'weather_values_decision': [0, 1, 2, 3]}


# ------------------------------------------------------------------------------------------------ synthetic encodings

def _groups():
    return dict(observation=G.OBSERVATION_SCHEMA, calc=G.CALC_SCHEMA, outputs=G.OUTPUT_SCHEMA)


def _channel(group, name):
    if group == 'calc':
        return 'calc_features'
    if group == 'outputs':
        return name
    return next(c for c, fields in G.CHANNELS.items() if name in fields)


# A well-formed job identity for encodings built by hand (no process writes it: save_encoded admits only the job of the
# process that writes, which a test sets in table_gate.JOB_ENV with job_env).
FAKE_JOB = dict(nonce='0123456789abcdef' * 2, fingerprint={k: 'test' for k in G.FINGERPRINT_FIELDS})


def job_env(test, job=None):
    """Put ``test`` in a job for its duration (table_gate.JOB_ENV): ``job`` (a dict), else a new one on this runtime.
    Returns the job as table_gate.current_job gives it."""
    import os
    previous = os.environ.get(G.JOB_ENV)
    os.environ[G.JOB_ENV] = json.dumps(job) if job is not None else G.new_job()
    test.addCleanup(lambda: os.environ.__setitem__(G.JOB_ENV, previous) if previous is not None
                    else os.environ.pop(G.JOB_ENV, None))
    return json.loads(os.environ[G.JOB_ENV]) if job is not None else G.current_job()


def no_job(test):
    import os
    previous = os.environ.pop(G.JOB_ENV, None)
    if previous is not None:
        test.addCleanup(lambda: os.environ.__setitem__(G.JOB_ENV, previous))


class written_by:
    """As a process of ``job`` (a dict, or None: outside any job) on ``job``'s runtime: JOB_ENV holds the job and the
    process's measured fingerprint is the job's (what a process on that device and runtime measures)."""

    def __init__(self, job):
        self.job = job

    def __enter__(self):
        import os
        from unittest import mock
        self.previous = os.environ.pop(G.JOB_ENV, None)
        self.patch = mock.patch.dict(G._FINGERPRINT, {} if self.job is None else self.job['fingerprint'], clear=True)
        self.patch.start()
        if self.job is not None:
            os.environ[G.JOB_ENV] = json.dumps(self.job)

    def __exit__(self, *exc):
        import os
        os.environ.pop(G.JOB_ENV, None)
        if self.previous is not None:
            os.environ[G.JOB_ENV] = self.previous
        self.patch.stop()


def synthetic(n=3, seed=0, job=None, process='p' * 16):
    """An encoding of n decision states that the 'complete' profile admits, with arbitrary contents, made in ``job``
    (default FAKE_JOB) by ``process``."""
    rng = np.random.default_rng(seed)
    groups = {}
    for group, schema in _groups().items():
        groups[group] = {}
        for name, (dtype, trailing) in schema.items():
            dtype = np.dtype(dtype)
            shape = (n,) + tuple(trailing)
            if dtype.kind == 'b':
                value = rng.integers(0, 2, shape).astype(bool)
            elif dtype.kind == 'f':
                value = rng.standard_normal(shape).astype(dtype)
            else:
                value = rng.integers(0, 50, shape).astype(dtype)
            groups[group][name] = value
    steps = np.arange(n, dtype=np.int32)
    job = job or FAKE_JOB
    return G.Encoded(np.zeros(n, np.int32), steps, np.zeros(n, np.int32), groups['observation'], groups['calc'],
                     groups['outputs'], dict(belief_tokens_known=0),
                     dict(kind='fixture', states_from='s' * 64, params='p' * 64, job=json.loads(json.dumps(job)),
                          process=process))


def synthetic_tables(manifest, seed=0):
    """Tables that carry exactly the manifest's leaves, each of its rank, dtype and shape (the species-axis leaves on its
    row count), with arbitrary nonzero contents: what leg 1's comparison admits, built without the simulator."""
    rng = np.random.default_rng(seed)
    rows, axis = manifest['species_axis']['rows'], set(manifest['species_axis']['leaves'])
    out = {}
    for family, leaves in manifest['leaves'].items():
        out[family] = {}
        for path, entry in leaves.items():
            rank, dtype = entry['rank'], np.dtype(entry['dtype'])
            shape = tuple(entry['shape'])
            assert len(shape) == rank and (f'{family}:{path}' not in axis or shape[0] == rows)
            value = rng.integers(0, 2, shape) > 0 if dtype.kind == 'b' else rng.integers(1, 7, shape)
            out[family][path] = np.asarray(value, dtype)
    return out


# The fields the gate adds to leg 1's comparison (table_gate_rule.gate), with well-formed synthetic values.
GATE_FIELDS = dict(schema=rule.REPORT_SCHEMA, commits=dict(base='3' * 40, head='4' * 40),
                   folder_trees=dict(base={'gpu_engine': '5' * 40}, head={'gpu_engine': '6' * 40}),
                   submodules=dict(base={}, head={'third_party/foul-play': '7' * 40}), simulator=dict(commit='8' * 40))


def produced_report(manifest, trees, edit=None, base=None):
    """A gate report as the gate produces it (table_gate_tables.compare on two sides built from the manifest, plus the
    gate's fields), the head side changed by ``edit`` first: what check_report must admit."""
    from gpu_engine import table_gate_tables as tt
    base = synthetic_tables(manifest) if base is None else base
    head = {f: {k: v.copy() for k, v in g.items()} for f, g in base.items()}
    if edit is not None:
        edit(head)
    return with_gate_fields(tt.compare(base, head, manifest=manifest), trees)


def with_gate_fields(report, trees):
    report.update(json.loads(json.dumps(GATE_FIELDS)), trees=dict(trees))
    return report


def flip(tables, family, path, k=0):
    """Flip one bit of one leaf in place."""
    tables[family][path].reshape(-1).view(np.uint8)[k] ^= 1


def copy(e, **changes):
    out = G.Encoded(e.game.copy(), e.step.copy(), e.seat.copy(), {k: v.copy() for k, v in e.observation.items()},
                    None if e.calc is None else {k: v.copy() for k, v in e.calc.items()},
                    None if e.outputs is None else {k: v.copy() for k, v in e.outputs.items()}, dict(e.census), dict(e.header))
    for k, v in changes.items():
        setattr(out, k, v)
    return out


class ComparatorTests(unittest.TestCase):
    """table_gate.compare on synthetic encodings (no engine, no tables)."""

    def test_every_field_one_flipped_byte_is_found_counted_and_located(self):
        a = synthetic(n=3)
        fields = 0
        for group, schema in _groups().items():
            for name in schema:
                b = copy(a)
                value = getattr(b, group)[name]
                element = tuple(s // 2 for s in value.shape[1:])
                position = (2,) + element
                flat = np.ascontiguousarray(value)
                view = flat.view(np.uint8).reshape(flat.shape + (flat.dtype.itemsize,))
                view[position + (flat.dtype.itemsize - 1,)] ^= 1
                getattr(b, group)[name] = flat
                report = G.compare(a, b, profile='complete')
                channel = _channel(group, name)
                self.assertEqual(report.differing_bytes, 1, name)
                self.assertEqual(report.channels[channel]['differing_bytes'], 1, name)
                self.assertEqual(report.channels[channel]['differing_states'], 1, name)
                for other, c in report.channels.items():
                    if other != channel:
                        self.assertEqual(c['differing_bytes'], 0, (name, other))
                self.assertEqual(len(report.differences), 1, name)
                first = report.differences[0]
                self.assertEqual((first['channel'], first['field'], first['state']), (channel, name, 2))
                self.assertEqual(first['position'], list(element), name)
                self.assertFalse(report.identical, name)
                fields += 1
        self.assertEqual(fields, len(G.OBSERVATION_SCHEMA) + len(G.CALC_SCHEMA) + len(G.OUTPUT_SCHEMA))
        self.assertEqual(fields, 29)

    def test_negative_zero_is_a_difference(self):
        a = synthetic(n=2)
        a.observation['numeric_features'][1, 3, 7] = np.float32(0.0)
        b = copy(a)
        b.observation['numeric_features'][1, 3, 7] = np.float32(-0.0)
        self.assertTrue(np.array_equal(a.observation['numeric_features'], b.observation['numeric_features']))
        report = G.compare(a, b, profile='complete')
        self.assertEqual(report.channels['numeric_features']['differing_bytes'], 1)
        self.assertEqual(report.differences[0]['position'], [3, 7])
        self.assertFalse(report.identical)

    def test_digests_never_cover_float_bytes(self):
        """Ruling F: a digest the gate carries across runs covers integer, boolean and categorical bytes only. A float
        field moved by one ulp (float32, float16, bfloat16) leaves table_gate.discrete_digest and table_gate._digest
        unchanged; one changed categorical id, mask bit or integer leaf changes them. Dtype and shape are covered."""
        import jax.numpy as jnp
        e = synthetic(4)
        base = G.discrete_digest(e)
        for group, name in (('observation', 'numeric_features'), ('calc', "['mine']"), ('outputs', 'value_logits')):
            with self.subTest(field=name):
                moved = copy(e)
                value = getattr(moved, group)[name]
                value.reshape(-1)[0] = np.nextafter(value.reshape(-1)[0], value.dtype.type(np.inf))
                self.assertNotEqual(value.tobytes(), getattr(e, group)[name].tobytes())
                self.assertEqual(G.discrete_digest(moved), base)
        for group, name in (('observation', 'categorical_ids'), ('observation', 'attention_mask'), ('calc', "['index']['own_active']")):
            with self.subTest(field=name):
                changed = copy(e)
                value = getattr(changed, group)[name]
                value.reshape(-1).view(np.uint8)[0] ^= 1
                self.assertNotEqual(G.discrete_digest(changed), base)
        tree = dict(ints=np.arange(6, dtype=np.int32), mask=np.array([True, False]), f32=np.ones(3, np.float32),
                    f16=np.ones(3, np.float16), bf16=np.asarray(jnp.ones(3, jnp.bfloat16)))
        first = G._digest(tree)
        for name in ('f32', 'f16', 'bf16'):
            with self.subTest(leaf=name):
                moved = dict(tree, **{name: tree[name].copy()})
                moved[name].reshape(-1).view(np.uint16 if moved[name].itemsize == 2 else np.uint32)[0] += 1
                self.assertEqual(G._digest(moved), first)
        self.assertNotEqual(G._digest(dict(tree, ints=tree['ints'] + 1)), first)
        self.assertNotEqual(G._digest(dict(tree, mask=~tree['mask'])), first)
        self.assertNotEqual(G._digest(dict(tree, f32=np.ones(4, np.float32))), first)
        self.assertFalse(hasattr(G, 'digest'), 'the all-bytes digest of an encoding is gone')

    def test_identical_needs_a_measurement(self):
        a = synthetic(n=2)
        self.assertTrue(G.compare(a, copy(a), profile='complete').identical)
        self.assertFalse(G.Report(0, {}, [], {}).identical)
        self.assertFalse(G.Report(3, dict(x=dict(bytes=0, differing_bytes=0, differing_states=0)), [], {}).identical)

    def test_encoder_only_profile_takes_the_observation_alone(self):
        a = synthetic(n=2)
        with self.assertRaises(Exception) as caught:
            G.compare(a, copy(a), profile='encoder-only')
        self.assertIn('the profile takes no calculator channel', str(caught.exception))
        bare = copy(a, calc=None, outputs=None)
        report = G.compare(bare, copy(bare), profile='encoder-only')
        self.assertEqual(set(report.channels), set(G.CHANNELS))
        self.assertTrue(report.identical)

    def test_profiles_cover_the_whole_encoder_output(self):
        """The observation schema is every field of engine_device_observation.Observation except error_counts (a
        per-call diagnostic count, not a model input); a new encoder output fails here until a profile names it."""
        tree = ast.parse((ROOT / 'gpu_engine' / 'engine_device_observation.py').read_text())
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'Observation')
        fields = {s.target.id for s in cls.body if isinstance(s, ast.AnnAssign)}
        self.assertEqual(set(G.OBSERVATION_SCHEMA), fields - {'error_counts'})
        self.assertEqual(set(G.OBSERVATION_SCHEMA), {f for fields in G.CHANNELS.values() for f in fields})
        self.assertEqual(set(G.OUTPUT_SCHEMA), set(G.OUTPUT_FIELDS))
        self.assertEqual(len(G.CALC_SCHEMA), 18)


# ------------------------------------------------------------------------------------------------ the command line

class CommandLineTests(unittest.TestCase):
    """``python -m gpu_engine.table_gate_world compare`` through main(), on files written as the command writes them."""

    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.k = 0

    def write(self, encoded=None, *, raw=None):
        self.k += 1
        path = Path(self.folder.name) / f'{self.k}.npz'
        if raw is not None:
            with open(path, 'wb') as stream:
                np.savez_compressed(stream, **raw)
        else:
            with written_by((encoded.header or {}).get('job')):    # by a process of the encoding's job
                G.save_encoded(path, encoded)
        return str(path)

    def compare(self, a, b):
        from gpu_engine.table_gate_world import main
        return main(['compare', self.write(a), self.write(b)])

    def refused(self, a, b, message):
        with self.assertRaises(Exception) as caught:
            self.compare(a, b)
        self.assertIn(message, str(caught.exception))

    def test_compare_measures_valid_encodings(self):
        a = synthetic(n=3)
        self.assertEqual(self.compare(a, copy(a)), 0)
        b = copy(a)
        b.outputs['value'][1] += 1
        self.assertEqual(self.compare(a, b), 1)
        from gpu_engine.table_gate_world import _entry
        empty = copy(a, game=a.game[:0], step=a.step[:0], seat=a.seat[:0])
        self.assertEqual(_entry(['compare', self.write(empty), self.write(empty)]), 2)

    def test_refuses_absent_arrays(self):
        a = synthetic(n=3)
        bare = copy(a, observation={}, calc=None, outputs=None)
        self.refused(bare, copy(bare), 'the observation channel is missing')

    def test_refuses_a_missing_channel_or_field(self):
        a = synthetic(n=3)
        for group, name, message in (('observation', 'move_targets', 'missing observation field(s): move_targets'),
                                     ('observation', 'legal_action_mask', 'missing observation field(s): legal_action_mask'),
                                     ('calc', "['theirs']", "missing calculator field(s): ['theirs']"),
                                     ('outputs', 'value_logits', 'missing actor output field(s): value_logits')):
            b = copy(a)
            del getattr(b, group)[name]
            self.refused(b, copy(b), message)
        self.refused(copy(a, calc=None), copy(a, calc=None), 'the calculator channel is missing')
        self.refused(copy(a, outputs=None), copy(a, outputs=None), 'the actor output channel is missing')
        self.refused(copy(a, calc=None, outputs=None), copy(a, calc=None, outputs=None), 'the calculator channel is missing')

    def test_refuses_a_row_count_other_than_the_state_count(self):
        a = synthetic(n=3)
        one = copy(a)
        one.observation = {k: v[:1] for k, v in a.observation.items()}
        self.refused(one, copy(one), 'has 1 rows for 3 states')
        short = copy(a)
        short.calc["['mon']"] = short.calc["['mon']"][:2]
        self.refused(short, copy(short), "calculator field ['mon'] has 2 rows for 3 states")
        wrong = copy(a)
        wrong.observation['numeric_features'] = wrong.observation['numeric_features'][:, :, :100]
        self.refused(wrong, copy(wrong), 'the profile requires float32[29, 132]')

    def test_refuses_duplicate_or_malformed_coordinates(self):
        a = synthetic(n=3)
        duplicate = copy(a, step=np.asarray([0, 1, 1], np.int32))
        self.refused(duplicate, copy(duplicate), 'duplicate or out-of-order decision coordinates')
        unordered = copy(a, step=np.asarray([2, 1, 0], np.int32))
        self.refused(unordered, copy(unordered), 'duplicate or out-of-order decision coordinates')
        seat = copy(a, seat=np.asarray([0, 2, 0], np.int32))
        self.refused(seat, copy(seat), 'malformed decision coordinates')
        floating = copy(a, game=np.zeros(3, np.float32))
        self.refused(floating, copy(floating), 'malformed decision coordinates')
        lengths = copy(a, seat=np.zeros(2, np.int32))
        self.refused(lengths, copy(lengths), 'malformed decision coordinates')
        raw = dict(game=a.game, step=a.step)
        with self.assertRaises(Exception) as caught:
            from gpu_engine.table_gate_world import main
            main(['compare', self.write(raw=raw), self.write(raw=raw)])
        self.assertIn('no decision coordinates', str(caught.exception))
        other = copy(a, step=np.asarray([0, 1, 3], np.int32))
        self.refused(a, other, 'not of the same decision states')

    def test_refuses_zero_states(self):
        a = synthetic(n=3)
        empty = copy(a, game=a.game[:0], step=a.step[:0], seat=a.seat[:0])
        empty.observation = {k: v[:0] for k, v in a.observation.items()}
        empty.calc = {k: v[:0] for k, v in a.calc.items()}
        empty.outputs = {k: v[:0] for k, v in a.outputs.items()}
        self.refused(empty, copy(empty), 'zero decision states')

    def test_refuses_headers_that_do_not_name_the_same_states_and_actor(self):
        a = synthetic(n=3)
        self.refused(a, copy(a, header=dict(a.header, params='q' * 64)), 'not the same states and actor parameters')
        self.refused(a, copy(a, header=dict(a.header, states_from='t' * 64)), 'not the same states and actor parameters')
        self.refused(copy(a, header={}), copy(a, header={}), 'the header does not name its kind')

    def test_compare_refuses_another_job_no_nonce_or_another_runtime(self):
        """The command line's compare, on files each written by a process of its job: two jobs (nonces differ), an
        encoding made outside any job (no nonce, on either side or both) and one nonce on two runtimes (the fingerprints
        differ in cuBLAS) each exit 2; the same job on the same runtime measures (exit 0)."""
        from gpu_engine.table_gate_world import _entry
        a = synthetic(n=3)
        other_job = dict(FAKE_JOB, nonce='f' * 32)
        other_runtime = dict(FAKE_JOB, fingerprint=dict(FAKE_JOB['fingerprint'], cublas='another'))
        outside = copy(a, header={k: v for k, v in a.header.items() if k != 'job'})
        self.assertEqual(_entry(['compare', self.write(a), self.write(copy(a))]), 0)
        for name, b in (('another job', copy(a, header=dict(a.header, job=other_job))),
                        ('no nonce', outside),
                        ('another runtime', copy(a, header=dict(a.header, job=other_runtime)))):
            with self.subTest(name):
                self.assertEqual(_entry(['compare', self.write(a), self.write(b)]), 2)
                self.assertEqual(_entry(['compare', self.write(b), self.write(a)]), 2)
        self.assertEqual(_entry(['compare', self.write(outside), self.write(copy(outside))]), 2)

    def test_the_verdict_command_requires_the_same_jobs_identical_self_comparison(self):
        """self-compare, verdict and check-receipt on files: the verdict refuses (exit 2), never passes, with the
        self-comparison missing, not identical, or from another job; with the same job's identical one it measures
        (0 identical, 1 differs) and its receipt checks (0); a receipt that is altered refuses (2)."""
        from gpu_engine.table_gate_world import _entry
        folder = Path(self.folder.name)
        base, first, second = (synthetic(n=3, process=p * 16) for p in ('a', 'b', 'c'))
        files = dict(base=self.write(base), first=self.write(first), second=self.write(second))
        stored = str(folder / 'self.json')
        self.assertEqual(_entry(['self-compare', files['first'], files['second'], stored]), 0)
        receipt = str(folder / 'receipt.json')
        self.assertEqual(_entry(['verdict', files['base'], files['first'], stored, '--json', receipt]), 0)
        self.assertEqual(_entry(['check-receipt', receipt, files['base'], files['first'], stored]), 0)
        written = json.loads(Path(receipt).read_text())
        self.assertEqual(written['job'], FAKE_JOB)
        self.assertEqual(written['self_comparison']['sha256'], json.loads(Path(stored).read_text())['sha256'])
        for name, change in (('verdict', lambda r: r.update(verdict='differs')),
                             ('nonce', lambda r: r['job'].update(nonce='e' * 32)),
                             ('self-comparison digest', lambda r: r['self_comparison'].update(sha256='0' * 64))):
            with self.subTest(altered=name):
                altered = json.loads(json.dumps(written))
                change(altered)
                path = folder / f'receipt-{name}.json'
                path.write_text(json.dumps(altered))
                self.assertEqual(_entry(['check-receipt', str(path), files['base'], files['first'], stored]), 2)
        changed = copy(base)
        changed.outputs['value'][1] += 1
        self.assertEqual(_entry(['verdict', self.write(changed), files['first'], stored]), 1)
        self.assertEqual(_entry(['verdict', files['base'], files['first'], str(folder / 'missing.json')]), 2)
        noisy = copy(second)
        noisy.outputs['value'][0] += 1
        unequal = str(folder / 'self-unequal.json')
        self.assertEqual(_entry(['self-compare', files['first'], self.write(noisy), unequal]), 1)
        self.assertFalse(json.loads(Path(unequal).read_text())['identical'])
        self.assertEqual(_entry(['verdict', files['base'], files['first'], unequal]), 2)
        other = dict(FAKE_JOB, nonce='d' * 32)
        foreign = str(folder / 'self-foreign.json')
        self.assertEqual(_entry(['self-compare', self.write(copy(first, header=dict(first.header, job=other))),
                                 self.write(copy(second, header=dict(second.header, job=other))), foreign]), 0)
        self.assertEqual(_entry(['verdict', files['base'], files['first'], foreign]), 2)


# ------------------------------------------------------------------------------------------------ job binding

class JobBindingTests(unittest.TestCase):
    """The rule for computed floats, enforced: job identity, the job-bound comparison, the in-process comparison, the
    stored self-comparison, the verdict and its receipt (no engine, no tables)."""

    def test_the_fingerprint_names_every_runtime_field(self):
        fingerprint = G.runtime_fingerprint()
        self.assertEqual(set(fingerprint), {'device', 'device_count', 'cpu', 'driver', 'cuda_driver', 'cuda_runtime',
                                            'cublas', 'cudnn', 'python', 'jax', 'jaxlib', 'numpy', 'platform',
                                            'xla_flags'})
        self.assertEqual(set(G.FINGERPRINT_FIELDS), set(fingerprint))
        self.assertTrue(all(isinstance(v, str) and v for v in fingerprint.values()), fingerprint)
        import jax
        if jax.default_backend() == 'cpu':        # recorded as absent, explicitly, on CPU
            for name in ('driver', 'cuda_driver', 'cuda_runtime', 'cublas', 'cudnn'):
                self.assertEqual(fingerprint[name], G.ABSENT, name)
        self.assertEqual(fingerprint['jax'], jax.__version__)
        self.assertEqual(fingerprint['numpy'], np.__version__)
        print('TABLE_GATE ' + json.dumps(dict(case='job:fingerprint_fields', fields=sorted(fingerprint),
                                              absent=sorted(k for k, v in fingerprint.items() if v == G.ABSENT))),
              file=sys.stderr, flush=True)

    def test_a_new_job_has_a_fresh_128_bit_nonce_and_the_live_fingerprint(self):
        one, two = json.loads(G.new_job()), json.loads(G.new_job())
        self.assertNotEqual(one['nonce'], two['nonce'])
        self.assertGreaterEqual(len(one['nonce']), 32)
        self.assertEqual(one['fingerprint'], G.runtime_fingerprint())
        job = job_env(self, one)
        self.assertEqual(G.current_job(), dict(nonce=job['nonce'], fingerprint=job['fingerprint']))
        for bad in (dict(one, nonce='ab' * 8), dict(one, nonce='G' * 32), {k: v for k, v in one.items() if k != 'nonce'}):
            with self.subTest(bad=bad.get('nonce')):
                job_env(self, bad)
                with self.assertRaises(G.Refused):
                    G.current_job()

    def test_an_encoding_without_a_nonce_cannot_be_compared(self):
        a = synthetic(n=2, job=FAKE_JOB)
        outside = copy(a, header={k: v for k, v in a.header.items() if k != 'job'})
        short = copy(a, header=dict(a.header, job=dict(FAKE_JOB, nonce='abcd')))
        dropped = dict(FAKE_JOB, fingerprint={k: v for k, v in FAKE_JOB['fingerprint'].items() if k != 'cublas'})
        for name, x, y, message in (('base without', outside, a, 'no job identity'),
                                    ('head without', a, outside, 'no job identity'),
                                    ('both without', outside, copy(outside), 'no job identity'),
                                    ('short nonce', short, copy(short), 'no job nonce of at least 128 bits'),
                                    ('fingerprint field dropped', copy(a, header=dict(a.header, job=dropped)),
                                     copy(a, header=dict(a.header, job=dropped)), 'fingerprint is incomplete')):
            with self.subTest(name):
                with self.assertRaises(G.Refused) as caught:
                    G.compare(x, y, profile='complete')
                self.assertIn(message, str(caught.exception))
        self.assertTrue(G.compare(a, copy(a), profile='complete').identical)

    def test_encodings_of_different_jobs_are_refused(self):
        a = synthetic(n=2, job=FAKE_JOB)
        b = copy(a, header=dict(a.header, job=dict(FAKE_JOB, nonce='f' * 32)))
        for x, y in ((a, b), (b, a)):
            with self.assertRaises(G.Refused) as caught:
                G.compare(x, y, profile='complete')
            self.assertIn('different jobs', str(caught.exception))

    def test_a_nonce_reused_across_jobs_is_refused(self):
        """Two encodings carrying the same nonce but different runtime fingerprints (another job reusing the nonce, or
        another device claiming it) are refused, whichever field differs."""
        a = synthetic(n=2, job=FAKE_JOB)
        for name in ('cublas', 'cuda_runtime', 'device', 'driver', 'jaxlib', 'xla_flags'):
            with self.subTest(field=name):
                job = dict(FAKE_JOB, fingerprint=dict(FAKE_JOB['fingerprint'], **{name: 'another'}))
                with self.assertRaises(G.Refused) as caught:
                    G.compare(a, copy(a, header=dict(a.header, job=job)), profile='complete')
                self.assertIn('different runtimes', str(caught.exception))
                self.assertIn(name, str(caught.exception))

    def test_a_process_on_another_runtime_cannot_claim_the_job(self):
        """A job whose declared fingerprint is not this process's live one: this process can neither encode nor write
        for it."""
        live = G.runtime_fingerprint()
        declared = dict(schema=G.JOB_SCHEMA, nonce='c' * 32, fingerprint=dict(live, cublas='12.4.5.8'))
        job_env(self, declared)
        with self.assertRaises(G.Refused) as caught:
            G.current_job()
        self.assertIn("this process's runtime is not the job's", str(caught.exception))
        self.assertIn('cublas', str(caught.exception))
        with tempfile.TemporaryDirectory() as folder, self.assertRaises(G.Refused):
            G.save_encoded(Path(folder) / 'x.npz', synthetic(n=2, job=dict(nonce='c' * 32, fingerprint=declared['fingerprint'])))
        with self.assertRaises(G.Refused):
            G._made_here()

    def test_a_process_writes_only_its_own_jobs_encodings(self):
        a = synthetic(n=2, job=FAKE_JOB)
        outside = copy(a, header={k: v for k, v in a.header.items() if k != 'job'})
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'e.npz'
            with written_by(dict(FAKE_JOB, nonce='9' * 32)), self.assertRaises(G.Refused):
                G.save_encoded(path, a)                                  # another job's encoding
            with written_by(None), self.assertRaises(G.Refused):
                G.save_encoded(path, a)                                  # a process outside any job
            with written_by(FAKE_JOB), self.assertRaises(G.Refused):
                G.save_encoded(path, outside)                            # made outside the job
            with written_by(None):
                G.save_encoded(path, outside)                            # outside a job: records none
            self.assertNotIn('job', G.load_encoded(path).header)
            with written_by(FAKE_JOB):
                G.save_encoded(path, a)
            self.assertEqual(G.load_encoded(path).header['job'], FAKE_JOB)

    # The in-process comparison: only the exact objects the encoder returned in this process (table_gate._COMPUTED, a
    # weak registry keyed by id and checked by identity). _register is the encoder's own marking, used here in place of
    # an engine encoding; everything below is something a caller can do to an Encoded without the encoder.

    def computed(self, seed=0):
        return G._register(synthetic(n=2, seed=seed, job=FAKE_JOB))

    def refused_in_process(self, forged):
        mine = self.computed()
        for x, y in ((mine, forged), (forged, mine)):
            with self.assertRaises(G.Refused) as caught:
                G.compare_in_process(x, y, profile='complete')
            self.assertIn('not computed in this process', str(caught.exception))

    def test_in_process_comparison_admits_the_encoders_own_objects(self):
        a, b = self.computed(), self.computed()
        self.assertTrue(G.computed_here(a))
        self.assertTrue(G.compare_in_process(a, b, profile='complete').identical)

    def test_in_process_refuses_an_encoding_read_by_the_loader(self):
        mine = self.computed()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'e.npz'
            with written_by(FAKE_JOB):
                G.save_encoded(path, mine)
            loaded = G.load_encoded(path)
        self.assertFalse(G.computed_here(loaded))
        self.refused_in_process(loaded)

    def test_in_process_refuses_a_copy(self):
        import copy as copying
        mine = self.computed()
        for name, forged in (('copy.copy', copying.copy(mine)), ('copy.deepcopy', copying.deepcopy(mine))):
            with self.subTest(name):
                self.assertFalse(G.computed_here(forged))
                self.refused_in_process(forged)

    def test_in_process_refuses_a_pickle_round_trip(self):
        import pickle
        forged = pickle.loads(pickle.dumps(self.computed()))
        self.assertFalse(G.computed_here(forged))
        self.refused_in_process(forged)

    def test_in_process_refuses_a_hand_built_encoding(self):
        """Built by hand, from a computed encoding's own fields, with every attribute a caller might think the mark
        lives in set (the mark is not on the object at all), or as a bare object given a computed one's __dict__."""
        import dataclasses
        mine = self.computed()
        fields = {f.name: getattr(mine, f.name) for f in dataclasses.fields(G.Encoded)}
        built = G.Encoded(**fields)
        for name in ('origin', '_origin', 'computed', '_computed', '__computed__', '_ORIGIN', '_COMPUTED'):
            setattr(built, name, True)
        bare = object.__new__(G.Encoded)
        bare.__dict__.update(mine.__dict__)
        for name, forged in (('constructor', built), ('dataclasses.replace', dataclasses.replace(mine)), ('__dict__', bare)):
            with self.subTest(name):
                self.assertFalse(G.computed_here(forged))
                self.refused_in_process(forged)

    def test_in_process_refuses_an_object_at_a_reused_id(self):
        """The registry holds its objects weakly: when a computed encoding dies its entry goes, so a hand-built object
        that the allocator places at the dead one's id is not admitted."""
        import gc
        dead = self.computed(seed=1)
        dead_id = id(dead)
        template = {k: v for k, v in dead.__dict__.items()}
        del dead
        gc.collect()
        found, keep = None, []
        for _ in range(20000):
            candidate = G.Encoded(**template)
            if id(candidate) == dead_id:
                found = candidate
                break
            keep.append(candidate)
        self.assertIsNotNone(found, 'the allocator never reused the id (nothing measured)')
        self.assertFalse(G.computed_here(found))
        self.refused_in_process(found)

    def test_the_job_bound_path_never_uses_the_in_process_comparison(self):
        """compare, self_comparison, verdict, check_receipt and the command line's compare, self-compare, verdict and
        check-receipt all run with compare_in_process made to fail if called (the base-against-head verdict goes
        through the job-bound compare only)."""
        from unittest import mock
        from gpu_engine.table_gate_world import _entry

        def reached(*args, **kwargs):
            raise AssertionError('compare_in_process was reached from the job-bound path')
        base, first, second = self._three()
        with mock.patch.object(G, 'compare_in_process', reached):
            G.compare(base, first, profile='complete')
            record = G.self_comparison(first, second)
            report, receipt = G.verdict(base, first, record)
            self.assertTrue(report.identical)
            G.check_receipt(json.loads(json.dumps(receipt)), base, first, record)
            with tempfile.TemporaryDirectory() as folder:
                files = {}
                for name, e in (('base', base), ('first', first), ('second', second)):
                    files[name] = str(Path(folder) / f'{name}.npz')
                    with written_by(FAKE_JOB):
                        G.save_encoded(files[name], e)
                stored, out = str(Path(folder) / 'self.json'), str(Path(folder) / 'receipt.json')
                self.assertEqual(_entry(['compare', files['base'], files['first']]), 0)
                self.assertEqual(_entry(['self-compare', files['first'], files['second'], stored]), 0)
                self.assertEqual(_entry(['verdict', files['base'], files['first'], stored, '--json', out]), 0)
                self.assertEqual(_entry(['check-receipt', out, files['base'], files['first'], stored]), 0)

    def _three(self, job=FAKE_JOB):
        return tuple(synthetic(n=3, job=job, process=p * 16) for p in ('a', 'b', 'c'))

    def test_the_verdict_requires_a_stored_self_comparison(self):
        base, first, second = self._three()
        record = G.self_comparison(first, second)
        self.assertTrue(record['identical'])
        self.assertEqual(record['sha256'], G._record_digest(record))
        report, receipt = G.verdict(base, first, record)
        self.assertTrue(report.identical)
        self.assertEqual(receipt['job'], FAKE_JOB)
        self.assertEqual(receipt['self_comparison']['sha256'], record['sha256'])
        with self.assertRaises(G.Refused) as caught:
            G.verdict(base, first, None)
        self.assertIn('no stored self-comparison', str(caught.exception))
        with tempfile.TemporaryDirectory() as folder, self.assertRaises(G.Refused):
            G.load_self_comparison(Path(folder) / 'absent.json')

    def test_a_non_identical_self_comparison_is_refused(self):
        base, first, second = self._three()
        noisy = copy(second)
        noisy.observation['numeric_features'].reshape(-1).view(np.uint32)[5] ^= 1
        record = G.self_comparison(first, noisy)
        self.assertFalse(record['identical'])
        self.assertEqual(record['differing_bytes'], 1)
        with self.assertRaises(G.Refused) as caught:
            G.verdict(base, first, record)
        self.assertIn('not bit-identical', str(caught.exception))
        forged = dict(record, identical=True)                             # the flag forged, the digest not redone
        with self.assertRaises(G.Refused):
            G.verdict(base, first, forged)
        forged['sha256'] = G._record_digest(forged)                       # forged with its digest: still 1 differing byte
        with self.assertRaises(G.Refused):
            G.verdict(base, first, forged)

    def test_a_self_comparison_from_another_job_is_refused(self):
        base, first, _ = self._three()
        other = dict(FAKE_JOB, nonce='7' * 32)
        x, y, _ = self._three(job=other)
        record = G.self_comparison(x, y)
        self.assertTrue(record['identical'])
        with self.assertRaises(G.Refused) as caught:
            G.verdict(base, first, record)
        self.assertIn('from another job', str(caught.exception))
        runtime = dict(FAKE_JOB, fingerprint=dict(FAKE_JOB['fingerprint'], cublas='another'))
        x, y, _ = self._three(job=runtime)
        with self.assertRaises(G.Refused):
            G.verdict(base, first, G.self_comparison(x, y))

    def test_a_self_comparison_needs_two_processes(self):
        _, first, _ = self._three()
        with self.assertRaises(G.Refused) as caught:
            G.self_comparison(first, copy(first))
        self.assertIn('separate processes', str(caught.exception))

    def test_a_receipt_is_checked_against_its_encodings(self):
        base, first, second = self._three()
        record = G.self_comparison(first, second)
        _, receipt = G.verdict(base, first, record)
        receipt = json.loads(json.dumps(receipt))
        self.assertEqual(G.check_receipt(receipt, base, first, record), FAKE_JOB)
        for name, change in (('verdict', lambda r: r.update(verdict='differs')),
                             ('bytes', lambda r: r.update(differing_bytes=1)),
                             ('nonce', lambda r: r['job'].update(nonce='e' * 32)),
                             ('fingerprint', lambda r: r['job']['fingerprint'].update(cublas='another')),
                             ('self-comparison digest', lambda r: r['self_comparison'].update(sha256='0' * 64))):
            with self.subTest(altered=name):
                altered = json.loads(json.dumps(receipt))
                change(altered)
                with self.assertRaises(G.Refused):
                    G.check_receipt(altered, base, first, record)
        changed = copy(base)
        changed.outputs['value'][0] += 1
        with self.assertRaises(G.Refused):
            G.check_receipt(receipt, changed, first, record)


# ------------------------------------------------------------------------------------------------ the report check and the manifest

class RuleTests(unittest.TestCase):
    """The report check (check_report) and the committed leaf manifest."""

    def admitted(self, check, *args, **kwargs):
        try:
            check(*args, **kwargs)
        except rule.Refused as refusal:
            self.fail(str(refusal))

    def test_the_report_check_admits_only_a_valid_report(self):
        """check_report, the assertion on a produced or stored report: a report as the gate produces it is admitted,
        with and without differences; every inconsistency refuses (Refused, whatever the types: never another
        exception): an unknown field (a decision field among them) or a missing one, a malformed commit, tree, folder
        tree, submodule or simulator id, a leaf's shape at another rank or of other dimensions than the manifest's (the
        same bytes in another order included), bytes other than the manifest's, a K1 total that is wrong, more differing
        bytes than a leaf holds, a difference in anything but bytes, a located example outside its leaf, wrong JSON
        types and a null report."""
        from gpu_engine import table_gate_tables as tt
        manifest = tt.load_manifest()
        trees = dict(base='1' * 40, head='2' * 40)
        good = produced_report(manifest, trees)
        self.admitted(rule.check_report, good, manifest)
        self.assertEqual(set(good), set(rule.REPORT_KEYS))
        self.assertFalse({'decision', 'value_rule', 'full_gate_required', 'path_rule'} & set(good))
        changed = produced_report(manifest, trees, lambda t: (flip(t, 'observation', '.belief.public_foe_targeted'),
                                                              flip(t, 'calculator', 'k.def_max_hp')))
        self.admitted(rule.check_report, changed, manifest)

        def broken(edit, report=good):
            r = json.loads(json.dumps(report))
            edit(r)
            return r
        leaf = next(iter(manifest['leaves']['calculator']))
        size = good['measured']['calculator'][leaf]
        two = next(p for p, e in manifest['leaves']['observation'].items() if e['rank'] == 2 and e['shape'][0] != e['shape'][1])
        dims = manifest['leaves']['observation'][two]['shape']
        target = manifest['leaves']['observation']['.belief.public_foe_targeted']['shape']
        fold = dict(family='observation', path='.belief.public_foe_targeted', kinds=['bytes'], differing_bytes=1,
                    base_shape=target, head_shape=target)
        cases = [
            (None, 'not a JSON object'),
            ({'differing': []}, 'not internally consistent'),
            (broken(lambda r: r.update(decision=dict(full_gate_required=False))), "unknown ['decision']"),
            (broken(lambda r: r.pop('simulator')), "missing ['simulator']"),
            (broken(lambda r: r.update(schema='x')), 'schema'),
            (broken(lambda r: r.update(manifest_version=manifest['version'] + 1)), 'the committed manifest is version'),
            (broken(lambda r: r.update(manifest_version=True)), 'the committed manifest is version'),
            (broken(lambda r: r.update(profile='complete')), 'not the tables profile'),
            (broken(lambda r: r.pop('trees')), 'identities of the two trees compared'),
            (broken(lambda r: r['trees'].update(head='HEAD')), 'identities of the two trees compared'),
            (broken(lambda r: r['commits'].update(head='4' * 39)), 'the commit ids (commits)'),
            (broken(lambda r: r['commits'].update(head='A' * 40)), 'the commit ids (commits)'),
            (broken(lambda r: r['folder_trees'].update(head=['gpu_engine'])), 'the top-level folder trees'),
            (broken(lambda r: r['submodules']['head'].update({'x': 'y'})), 'the submodule commits'),
            (broken(lambda r: r['simulator'].update(commit='HEAD')), 'the simulator commit (simulator)'),
            (broken(lambda r: r['simulator'].update(root='/somewhere')), 'the simulator commit (simulator)'),
            (broken(lambda r: r['measured']['calculator'].pop(leaf)), 'calculator: 1 manifest leaves not measured'),
            (broken(lambda r: r['measured']['calculator'].update({leaf: 0})), f'calculator:{leaf}: 0 bytes, but the manifest'),
            (broken(lambda r: r['measured']['calculator'].update({leaf: str(size)})), f"calculator:{leaf}: '{size}' bytes"),
            (broken(lambda r: r['measured']['calculator'].update({'c.not_a_leaf': 4})), 'measured leaves not in the manifest'),
            (broken(lambda r: r['measured']['binding'].update({'.binding': 1000})), "but the manifest's uint32"),
            (broken(lambda r: r['shapes']['binding'].update({'.binding': [1, 2, 3, 4, 5]})), 'the manifest says rank'),
            (broken(lambda r: r['shapes']['observation'].update({two: dims[::-1]})),
             f'observation:{two}: shape {dims[::-1]}, the manifest says {dims}'),
            (broken(lambda r: r.pop('measured')), 'the measured leaves'),
            (broken(lambda r: r.update(measured=None)), 'the measured leaves'),
            (broken(lambda r: r['families']['binding'].update(leaves=2)), 'binding: leaves is 2'),
            (broken(lambda r: r['families']['binding'].update(leaves='1')), "binding: leaves is '1'"),
            (broken(lambda r: r['families']['binding'].update(note='x')), 'binding: the counts'),
            (broken(lambda r: r.update(leaves=6)), 'leaves is 6'),
            (broken(lambda r: r.update(bytes=0)), 'bytes is 0'),
            (broken(lambda r: r.update(identical=False)), 'identical is False with 0 differing leaves'),
            (broken(lambda r: r['k1'].update(rows=0)), 'k1: rows is 0'),
            (broken(lambda r: r['differing'].append(dict(fold, path='.belief.a_new_field'))),
             'a differing leaf that is not in the manifest'),
            (broken(lambda r: r['differing'].append(dict(fold, family=['observation']))), 'a differing leaf named'),
            (broken(lambda r: r['differing'].append(dict(fold, kinds={'bytes': 1}))), 'differing kinds'),
            (broken(lambda r: r['differing'].append(dict(fold, kinds=['shape', 'bytes']))), 'differing kinds'),
            (broken(lambda r: r['differing'].append(dict(fold, differing_bytes=None))), 'None differing bytes'),
            (broken(lambda r: r['differing'].append(dict(fold, head_shape=[1]))), 'the manifest says'),
            (broken(lambda r: r['differing'].append(dict(fold, why='x'))), 'a differing leaf with the fields'),
            (broken(lambda r: r.update(differing=[None])), 'the differing leaves (differing) are missing or malformed'),
            (broken(lambda r: r['differences'].append(fold)), 'the located examples are not the first 10 differing leaves'),
        ]
        binding = produced_report(manifest, trees, lambda t: flip(t, 'binding', '.binding'))
        self.admitted(rule.check_report, binding, manifest)
        held = binding['measured']['binding']['.binding']
        cases.append((broken(lambda r: (r['differing'][0].update(differing_bytes=held + 1), r['differences'][0].update(differing_bytes=held + 1),
                                        r['families']['binding'].update(differing_bytes=held + 1)), binding),
                      f'binding:.binding: {held + 1} differing bytes, more than the {held} bytes it holds'))
        cases.append((broken(lambda r: r['differing'][0].update(differing_bytes=0), binding), "0 differing bytes for kinds ['bytes']"))
        cases.append((broken(lambda r: r['differences'][0].update(entry=[10 ** 6]), binding), 'the located example'))
        cases.append((broken(lambda r: r['differences'][0].update(base='int8[1]'), binding), 'the located example'))
        # The redundant fields are held to the exact types (the sixth review: [916.0] and true compare equal in Python).
        floats = lambda shape: [float(n) for n in shape]
        cases.append((broken(lambda r: r['differing'][0].update(base_shape=floats(r['differing'][0]['base_shape'])), binding),
                      'binding:.binding: shapes [8.0] and [8]'))
        cases.append((broken(lambda r: r['differing'][0].update(head_shape=floats(r['differing'][0]['head_shape'])), binding),
                      'binding:.binding: shapes [8] and [8.0]'))
        cases.append((broken(lambda r: r['differences'][0].update(differing_bytes=True), binding),
                      "a located example's differing bytes are not a count"))
        cases.append((broken(lambda r: r['differences'][0].update(differing_bytes=1.0), binding),
                      "a located example's differing bytes are not a count"))
        cases.append((broken(lambda r: (r['differing'][0].update(differing_bytes=True),
                                        r['differences'][0].update(differing_bytes=True)), binding),
                      "True differing bytes for kinds ['bytes']"))
        for report, message in cases:
            with self.subTest(message):
                with self.assertRaises(rule.Refused, msg=message) as caught:
                    rule.check_report(report, manifest)
                self.assertIn(message, str(caught.exception))

    def test_the_k1_total_is_checked(self):
        """The K1 family's differing BYTES must equal the sum over the K1 leaves: a report whose K1 total is 123, -1,
        null or absent (the fourth review's surviving mutation dropped this check) refuses, and so does one that moves
        a K1 leaf's differing bytes out of the K1 total."""
        from gpu_engine import table_gate_tables as tt
        manifest = tt.load_manifest()
        trees = dict(base='1' * 40, head='2' * 40)
        report = produced_report(manifest, trees, lambda t: (flip(t, 'calculator', 'k.def_max_hp'),
                                                             flip(t, 'observation', '.belief.law_p1', 4)))
        self.admitted(rule.check_report, report, manifest)
        self.assertEqual((report['k1']['differing_leaves'], report['k1']['differing_bytes']), (2, 2))
        for value in (123, -1, None, 0, 1, 3, '2', 2.0, True):
            with self.subTest(value=value):
                r = json.loads(json.dumps(report))
                r['k1']['differing_bytes'] = value
                with self.assertRaises(rule.Refused) as caught:
                    rule.check_report(r, manifest)
                self.assertIn(f'k1: differing_bytes is {value!r}, the K1 leaves give 2', str(caught.exception))
        r = json.loads(json.dumps(report))
        del r['k1']['differing_bytes']
        with self.assertRaises(rule.Refused) as caught:
            rule.check_report(r, manifest)
        self.assertIn('k1: differing_bytes is None, the K1 leaves give 2', str(caught.exception))

    def test_the_manifest_is_versioned(self):
        """The committed manifest: its version, its leaves per family, each entry exactly a rank, a dtype and a whole
        shape at that rank (no other field), the species axis; an entry with a zero dimension or another field refuses."""
        from gpu_engine import table_gate_tables as tt
        manifest = tt.load_manifest()
        self.assertEqual(manifest['version'], MANIFEST_VERSION)
        self.assertEqual(manifest['counts'], MANIFEST_COUNTS)
        self.assertEqual({f: len(g) for f, g in manifest['leaves'].items()}, MANIFEST_COUNTS)
        self.assertEqual({k for g in manifest['leaves'].values() for e in g.values() for k in e}, {'rank', 'dtype', 'shape'})
        self.assertEqual(manifest['leaves']['observation']['.belief.law']['rank'], 0)
        self.assertEqual(manifest['leaves']['observation']['.belief.law']['shape'], [])
        self.assertEqual(manifest['species_axis']['rows'], 221)
        for family, leaves in manifest['leaves'].items():
            for path, entry in leaves.items():
                self.assertEqual(len(entry['shape']), entry['rank'], (family, path))
        bad = json.loads(json.dumps(manifest))
        bad['leaves']['binding']['.binding']['shape'] = [0]
        with self.assertRaises(tt.Refused):
            tt._manifest(bad, 'a manifest with a zero dimension')
        bad = json.loads(json.dumps(manifest))
        bad['leaves']['binding']['.binding']['note'] = 'x'
        with self.assertRaises(tt.Refused):
            tt._manifest(bad, 'a manifest entry with another field')


# ------------------------------------------------------------------------------------------------ the build child's imports

class OriginTests(unittest.TestCase):
    """table_gate_tables.check_origins, which the build child runs after its imports: every first-party module must come
    from inside the materialised tree, and none from the checkout the tool runs from."""

    def tree(self, folder, files):
        for path, text in files.items():
            (Path(folder) / path).parent.mkdir(parents=True, exist_ok=True)
            (Path(folder) / path).write_text(text)
        return Path(folder)

    def test_a_first_party_module_from_outside_the_tree_refuses(self):
        import types
        from gpu_engine import table_gate_tables as tt
        with tempfile.TemporaryDirectory() as folder:
            tree = self.tree(Path(folder) / 'tree', {'src/pokezero/__init__.py': '', 'gpu_engine/__init__.py': '',
                                                    'evals/probe.py': '', 'top_module.py': ''})
            outside = self.tree(Path(folder) / 'outside', {'gpu_engine/__init__.py': '', 'gpu_engine/step.py': ''})
            tool = self.tree(Path(folder) / 'tool', {'gpu_engine/table_gate_tables.py': '', 'gpu_engine/helper.py': ''})

            def module(name, file=None, path=None):
                m = types.ModuleType(name)
                if file is not None:
                    m.__file__ = str(file)
                if path is not None:
                    m.__path__ = [str(p) for p in path]
                return m
            inside = {'pokezero': module('pokezero', tree / 'src/pokezero/__init__.py', [tree / 'src/pokezero']),
                      'gpu_engine': module('gpu_engine', tree / 'gpu_engine/__init__.py', [tree / 'gpu_engine']),
                      'numpy': module('numpy', Path(folder) / 'site/numpy/__init__.py'),
                      '__main__': module('__main__', tool / 'gpu_engine/table_gate_tables.py')}
            self.assertEqual(tt.first_party_names(tree) >= {'pokezero', 'gpu_engine', 'scripts', 'evals', 'top_module'}, True)
            self.assertEqual(tt.check_origins(tree, inside, tool=tool), {'pokezero': 1, 'gpu_engine': 1})
            odd = module('thirdparty')
            odd.__path__ = object()      # a third-party module whose __path__ is not a list of folders: not first-party
            self.assertEqual(tt.check_origins(tree, dict(inside, thirdparty=odd), tool=tool), {'pokezero': 1, 'gpu_engine': 1})
            first = module('pokezero.odd')
            first.__path__ = object()
            cases = (
                (dict(inside, **{'gpu_engine.step': module('gpu_engine.step', outside / 'gpu_engine/step.py')}),
                 'gpu_engine.step: a first-party module loaded from'),
                (dict(inside, gpu_engine=module('gpu_engine', outside / 'gpu_engine/__init__.py', [outside / 'gpu_engine'])),
                 'gpu_engine: a first-party module loaded from'),
                (dict(inside, gpu_engine=module('gpu_engine', tree / 'gpu_engine/__init__.py', [tree / 'gpu_engine', outside / 'gpu_engine'])),
                 'gpu_engine: a first-party module loaded from'),
                (dict(inside, **{'evals.probe': module('evals.probe', outside / 'gpu_engine/step.py')}), 'evals.probe'),
                (dict(inside, **{'pokezero.native': module('pokezero.native')}), 'pokezero.native: a first-party module loaded from nowhere'),
                (dict(inside, helper=module('helper', tool / 'gpu_engine/helper.py')), 'in the checkout the tool runs from'),
                ({k: v for k, v in inside.items() if k != 'pokezero'}, 'no first-party module loaded from the tree for pokezero'),
                (dict(inside, **{'pokezero.odd': first}), 'pokezero.odd: a first-party module whose package path'),
            )
            for modules, message in cases:
                with self.subTest(message):
                    with self.assertRaises(tt.Refused) as caught:
                        tt.check_origins(tree, modules, tool=tool)
                    self.assertIn(message, str(caught.exception))

    def test_a_shadowing_import_path_is_caught_in_a_real_interpreter(self):
        """A fresh interpreter whose import path puts another gpu_engine before the tree's (as an installed copy or an
        editable install would): after importing, check_origins refuses it; with the tree first, it admits."""
        import os
        import subprocess
        with tempfile.TemporaryDirectory() as folder:
            tree = self.tree(Path(folder) / 'tree', {'src/pokezero/__init__.py': '', 'gpu_engine/__init__.py': ''})
            outside = self.tree(Path(folder) / 'outside', {'gpu_engine/__init__.py': ''})
            script = ('import importlib.util, json, sys\n'
                      f'spec = importlib.util.spec_from_file_location("tool_tables", {str(ROOT / "gpu_engine" / "table_gate_tables.py")!r})\n'
                      'tt = importlib.util.module_from_spec(spec); spec.loader.exec_module(tt)\n'
                      f'sys.path[:0] = {{paths}}\n'
                      'import pokezero, gpu_engine\n'
                      'try:\n'
                      f'    print(json.dumps(dict(ok=tt.check_origins({str(tree)!r}))))\n'
                      'except tt.Refused as error:\n'
                      '    print(json.dumps(dict(refused=str(error))))\n')
            env = {k: v for k, v in os.environ.items() if not k.startswith('PYTHON')}
            results = []
            for paths in ([str(tree / 'src'), str(outside), str(tree)], [str(tree / 'src'), str(tree), str(outside)]):
                p = subprocess.run([sys.executable, '-B', '-c', script.replace('{paths}', repr(paths))], cwd=folder,
                                   env=env, capture_output=True, text=True, timeout=120)
                self.assertEqual(p.returncode, 0, p.stderr[-2000:])
                results.append(json.loads(p.stdout.strip().splitlines()[-1]))
        self.assertIn('gpu_engine: a first-party module loaded from', results[0].get('refused', ''), results[0])
        self.assertIn('outside the materialised tree', results[0]['refused'])
        self.assertEqual(results[1], dict(ok={'pokezero': 1, 'gpu_engine': 1}))


# ------------------------------------------------------------------------------------------------ the gate command, end to end

class GateCommandTests(unittest.TestCase):
    """table_gate_rule.gate and its command line, on small synthetic git repositories, with leg 1's build replaced by
    tables made from the manifest (synthetic_tables; the real build needs the simulator, TablesProfileTests). Two commit
    ids and a simulator checkout in, a comparison out: exit 0 identical, 3 differs, 2 refused or failed for any reason.
    Each tree is written from git objects into a fresh folder and verified there file by file, so nothing in the
    caller's checkout (an assume-unchanged or skip-worktree edit) reaches leg 1; a tree holding a symbolic link refuses;
    commit ids are admitted only in their canonical form; the report is created exclusively and carries no decision; a
    later consumer of a stored one re-derives everything it may read and refuses a mismatch."""

    COMMITTED = 'def record_move():\n    return 2\n'
    FILES = {
        'gpu_engine/__init__.py': '',
        'gpu_engine/action_history.py': COMMITTED,
        'src/pokezero/__init__.py': '',
        'src/pokezero/belief.py': 'NEVER = frozenset({"protect"})\n',
        'docs/notes.md': 'notes\n',
        'tests/test_x.py': 'pass\n',
        'README.md': 'readme\n',
        '.gitignore': '__pycache__/\n*.pyc\nignored/\n',
    }

    def setUp(self):
        import os
        import subprocess
        self.folder = tempfile.TemporaryDirectory()
        self.repo = Path(self.folder.name) / 'repo'
        self.repo.mkdir()
        self.env = dict(os.environ, GIT_CONFIG_NOSYSTEM='1', GIT_CONFIG_GLOBAL=os.devnull, GIT_AUTHOR_NAME='t',
                        GIT_AUTHOR_EMAIL='t@example.invalid', GIT_COMMITTER_NAME='t', GIT_COMMITTER_EMAIL='t@example.invalid')
        self.git_in = lambda where, *a: subprocess.run(['git', '-C', str(where), *a], env=self.env, check=True,
                                                       capture_output=True, text=True).stdout.strip()
        self.run_git = lambda *a: self.git_in(self.repo, *a)
        self.run_git('init', '-q', '-b', 'main')
        files = dict(self.FILES, **{'gpu_engine/table_gate_manifest.json': (ROOT / 'gpu_engine' / 'table_gate_manifest.json').read_text()})
        self.write(files)
        self.base = self.commit('base')
        # The simulator checkout: an explicit argument, whose commit the report records.
        self.simulator = Path(self.folder.name) / 'simulator'
        self.simulator.mkdir()
        self.git_in(self.simulator, 'init', '-q', '-b', 'main')
        (self.simulator / 'sim.js').write_text('1\n')
        self.git_in(self.simulator, 'add', '-A')
        self.git_in(self.simulator, 'commit', '-q', '-m', 'simulator')
        self.simulator_commit = self.git_in(self.simulator, 'rev-parse', 'HEAD')
        from gpu_engine import table_gate_tables as tt
        self.tt = tt
        self.manifest = tt.load_manifest()
        self.tables = synthetic_tables(self.manifest)
        self.seen, self.head_edit = [], None

    def tearDown(self):
        self.folder.cleanup()

    def write(self, files):
        for path, text in files.items():
            (self.repo / path).parent.mkdir(parents=True, exist_ok=True)
            (self.repo / path).write_text(text)

    def commit(self, message, *, add=True):
        if add:
            self.run_git('add', '-A')
        self.run_git('commit', '-q', '--allow-empty', '-m', message)
        return self.run_git('rev-parse', 'HEAD')

    def leg1(self, base_tree, head_tree, *, simulator_root=None):
        """Leg 1's build, replaced: records what it read from each materialised tree (the engine file and every entry)
        and the simulator root it was given, and returns tables made from the manifest, the head's changed by
        ``head_edit``."""
        def entries(tree):
            return sorted(str(p.relative_to(tree)) for p in Path(tree).rglob('*'))
        engine = lambda tree: (Path(tree) / 'gpu_engine' / 'action_history.py').read_text() if (
            Path(tree) / 'gpu_engine' / 'action_history.py').is_file() else None
        self.seen.append({side: dict(engine=engine(tree), entries=entries(tree), git=(Path(tree) / '.git').exists(),
                                     simulator=simulator_root)
                          for side, tree in (('base', base_tree), ('head', head_tree))})
        base = {f: {k: v.copy() for k, v in g.items()} for f, g in self.tables.items()}
        head = {f: {k: v.copy() for k, v in g.items()} for f, g in self.tables.items()}
        if self.head_edit:
            self.head_edit(head)
        return base, head

    def gate(self, head, base=None, **kwargs):
        """The gate's result, as the command line's exit status gives it: a refusal is code 2."""
        kwargs.setdefault('leg1', self.leg1)
        kwargs.setdefault('simulator_root', str(self.simulator))
        try:
            return rule.gate(base or self.base, head, repo=self.repo, **kwargs)
        except rule.Refused as refusal:
            return dict(code=2, refused=str(refusal))

    def materialised(self, commit, folder):
        try:
            return rule.materialise(self.repo, commit, folder)
        except rule.Refused as refusal:
            self.fail(f'the commit was not materialised from git objects: {refusal}')

    def cli(self, *argv, build=None, stdout=None):
        """The command line through table_gate_world._entry, as a process would run it (the repository and leg 1's build
        patched; ``stdout``, a StringIO, is where it prints): (exit code, printed text). An exception escaping the
        command is a result too, never an exit code."""
        import contextlib
        import io
        from unittest import mock
        from gpu_engine import table_gate_world

        def built(base_tree, head_tree, *, simulator_root):
            return self.leg1(base_tree, head_tree, simulator_root=simulator_root)
        with contextlib.redirect_stderr(io.StringIO()) as err, contextlib.redirect_stdout(stdout or io.StringIO()) as printed, \
                mock.patch.object(rule, 'REPOSITORY', self.repo), mock.patch.object(self.tt, 'build_trees', build or built):
            try:
                code = table_gate_world._entry(list(argv))
            except SystemExit as exit:      # argparse of the commands other than gate
                code = exit.code
            except BaseException as error:    # noqa: BLE001 - an escaping exception is a failed check, not an exit code
                code = f'raised {type(error).__name__}: {error}'
        return code, printed.getvalue() + err.getvalue()

    # -------------------------------------------------------------------------------------------- a comparison, no decision

    def test_identical_tables_exit_0_and_a_difference_exits_3(self):
        """Whatever the change (an engine file here), identical tables exit 0 and differing tables exit 3, whichever
        leaf differs; the report holds the comparison and nothing that decides a full gate."""
        self.write({'gpu_engine/action_history.py': 'def record_move():\n    return 4\n'})
        head = self.commit('engine')
        out = self.gate(head)
        self.assertEqual(out['code'], 0, out.get('refused'))
        self.assertTrue(out['report']['identical'])
        self.assertEqual(set(out['report']), set(rule.REPORT_KEYS))
        self.assertFalse({'decision', 'value_rule', 'full_gate_required', 'path_rule'} & set(out['report']))
        for family, path in (('observation', '.belief.public_foe_targeted'), ('calculator', 'c.mv_bp')):
            with self.subTest(path=path):
                self.head_edit = lambda t: flip(t, family, path)
                out = self.gate(head)
                self.assertEqual(out['code'], 3, out.get('refused'))
                self.assertEqual([(d['family'], d['path']) for d in out['report']['differing']], [(family, path)])

    def test_the_command_line_exits_0_3_or_2(self):
        """``gate BASE HEAD --simulator-root PATH``: 0 identical, 3 differs; 2 for a ref, an abbreviation, a tree, a
        missing or bad simulator root, a report input or repository option, an unknown option and the removed
        ``tables`` and ``triggers`` commands. There is no exit 1."""
        self.write({'gpu_engine/action_history.py': 'def record_move():\n    return 4\n'})
        head = self.commit('engine')
        sim = str(self.simulator)
        code, text = self.cli('gate', self.base, head, '--simulator-root', sim)
        self.assertEqual(code, 0, text)
        self.assertIn(f'simulator commit {self.simulator_commit}', text)
        self.head_edit = lambda t: flip(t, 'binding', '.binding')
        code, text = self.cli('gate', self.base, head, '--simulator-root', sim)
        self.assertEqual(code, 3, text)
        self.head_edit = None
        (Path(self.folder.name) / 'plain').mkdir()
        for argv, message in ((('gate', 'main', head, '--simulator-root', sim), 'not a full commit id'),
                              (('gate', self.base, head[:12], '--simulator-root', sim), 'not a full commit id'),
                              (('gate', self.base, rule.tree_of(self.repo, head), '--simulator-root', sim), 'a tree, not a commit'),
                              (('gate', self.base, head), 'the following arguments are required: --simulator-root'),
                              (('gate', self.base, head, '--simulator-root', str(Path(self.folder.name) / 'none')), 'is not a folder'),
                              (('gate', self.base, head, '--simulator-root', str(Path(self.folder.name) / 'plain')), 'git'),
                              (('gate', self.base, head, '--simulator-root', str(self.repo / 'gpu_engine')),
                               'not the top of a git checkout'),
                              (('gate', self.base, head, '--simulator-root', sim, '--tables', 'x'), 'unrecognized arguments'),
                              (('gate', self.base, head, '--simulator-root', sim, '--repo', str(self.repo)), 'unrecognized arguments'),
                              (('tables', str(self.repo), str(self.repo)), 'invalid choice'),
                              (('triggers', self.base, head), 'invalid choice')):
            with self.subTest(argv=argv):
                code, text = self.cli(*argv)
                self.assertEqual(code, 2, text)
                self.assertIn(message, text)

    def test_a_failed_build_exits_2(self):
        """A build that raises (as a failed build child does), times out, returns nothing usable, or writes into its
        tree, and any other exception, exits 2: never 0 or 3."""
        import subprocess
        self.write({'docs/notes.md': 'the change\n'})
        head = self.commit('docs')

        def raising(error):
            def build(base_tree, head_tree, *, simulator_root):
                raise error
            return build

        def nothing(base_tree, head_tree, *, simulator_root):
            return None

        def half(base_tree, head_tree, *, simulator_root):
            base, _ = self.leg1(base_tree, head_tree)
            return base, {}

        def writes(base_tree, head_tree, *, simulator_root):
            (Path(head_tree) / 'gpu_engine' / 'cache.bin').write_bytes(b'x')
            return self.leg1(base_tree, head_tree)
        cases = (raising(RuntimeError('building the tables failed')), raising(subprocess.TimeoutExpired('python', 3600)),
                 raising(self.tt.Refused('building the tables of the head failed (exit 2)')), raising(KeyError('law')),
                 raising(MemoryError()), raising(KeyboardInterrupt()), nothing, half, writes)
        for build in cases:
            with self.subTest(build=getattr(build, '__name__', build)):
                code, text = self.cli('gate', self.base, head, '--simulator-root', str(self.simulator), build=build)
                self.assertEqual(code, 2, text)

    def test_the_report_is_created_exclusively(self):
        """``--json`` creates the report: an existing file at that path refuses (exit 2) and is left as it was, and a run
        that fails writes nothing, so an earlier report can never look current."""
        self.write({'docs/notes.md': 'the change\n'})
        head = self.commit('docs')
        path = Path(self.folder.name) / 'report.json'
        code, text = self.cli('gate', self.base, head, '--simulator-root', str(self.simulator), '--json', str(path))
        self.assertEqual(code, 0, text)
        stored = json.loads(path.read_text())
        self.assertEqual(rule.check_stored(stored, repo=self.repo)['head'], rule.tree_of(self.repo, head))
        earlier = path.read_bytes()
        self.head_edit = lambda t: flip(t, 'binding', '.binding')
        code, text = self.cli('gate', self.base, head, '--simulator-root', str(self.simulator), '--json', str(path))
        self.assertEqual(code, 2, text)
        self.assertIn('exists', text)
        self.assertEqual(path.read_bytes(), earlier)
        failed = Path(self.folder.name) / 'failed.json'
        code, text = self.cli('gate', self.base, head, '--simulator-root', str(self.simulator / 'none'), '--json', str(failed))
        self.assertEqual(code, 2, text)
        self.assertFalse(failed.exists())
        with self.assertRaises(rule.Refused):
            rule.write_exclusive(path, '{}')
        self.assertEqual(path.read_bytes(), earlier)

    def test_the_report_is_published_last(self):
        """The sixth review's case: a closed pipe at the command's final print exited 2 but left a valid-looking report.
        Every output that can fail is written and flushed before the report is created: a failure at the final print, at
        the flush, or while the report itself is written and flushed, exits 2 and leaves no report; a run that succeeds
        writes and flushes all of its output while no report exists, then creates it, and the report checks."""
        import io
        from unittest import mock
        self.write({'docs/notes.md': 'the change\n'})
        head = self.commit('docs')
        path = Path(self.folder.name) / 'report.json'
        argv = ('gate', self.base, head, '--simulator-root', str(self.simulator), '--json', str(path))

        class Stdout(io.StringIO):
            """Fails at the final print ('{"code"...') or at a flush, as a closed pipe does; records whether the report
            existed when anything was written or flushed."""
            def __init__(self, fail=None):
                super().__init__()
                self.fail, self.saw_report = fail, False

            def write(self, text):
                self.saw_report |= path.exists()
                if self.fail == 'final' and text.startswith('{"code"'):
                    raise BrokenPipeError(32, 'Broken pipe')
                return super().write(text)

            def flush(self):
                self.saw_report |= path.exists()
                if self.fail == 'flush':
                    raise BrokenPipeError(32, 'Broken pipe')
                return super().flush()
        for fail in ('final', 'flush'):
            with self.subTest(fail=fail):
                code, text = self.cli(*argv, stdout=Stdout(fail))
                self.assertEqual(code, 2, text)
                self.assertIn('BrokenPipeError', text)
                self.assertFalse(path.exists(), 'a run that exited 2 left a report')
        with mock.patch.object(rule.os, 'fsync', side_effect=OSError(28, 'No space left on device')):
            code, text = self.cli(*argv)
        self.assertEqual(code, 2, text)
        self.assertFalse(path.exists(), 'a report whose write failed was left')
        stdout = Stdout()
        code, text = self.cli(*argv, stdout=stdout)
        self.assertEqual(code, 0, text)
        self.assertIn('"code": 0', text)
        self.assertFalse(stdout.saw_report, 'output was written or flushed after the report existed')
        self.assertEqual(rule.check_stored(json.loads(path.read_text()), repo=self.repo)['head'], rule.tree_of(self.repo, head))

    def test_the_build_routing_finds_a_difference_at_the_final_byte(self):
        """The sixth review's two surviving mutations (the base dump loaded twice; the last byte of every leaf left out of
        the comparison) passed every test that replaced the whole build or built its two dumps separately. Here the REAL
        table_gate_tables.build_trees routes the gate's two materialised trees, and only the per-tree build child
        (dump_tree) is replaced, by one that writes each tree's dump from what that tree holds: two distinct dump files.
        The head commit changes one engine file, and its tables then differ from the base's in the FINAL byte of one
        calculator leaf and of the binding (each leaf's last entry). The gate exits 3, in-process and at the command line,
        and locates exactly those two leaves at their last entries with one differing byte each; the stored report
        checks; and a head that changes nothing the build reads exits 0 through the same routing."""
        from unittest import mock
        tt, build_trees = self.tt, self.tt.build_trees
        last = (('calculator', 'c.mv_priority'), ('binding', '.binding'))
        calls = []

        def dump_tree(tree, out, *, simulator_root, python=None, timeout=3600):
            changed = 'return 4' in (Path(tree) / 'gpu_engine' / 'action_history.py').read_text()
            tables = synthetic_tables(self.manifest)
            if changed:
                for family, leaf in last:
                    tables[family][leaf].reshape(-1).view(np.uint8)[-1] ^= 1
            tt.save(out, tables)
            calls.append(dict(tree=Path(tree).name, out=str(out), changed=changed, simulator=simulator_root))
            return dict(counts={f: len(g) for f, g in tables.items()}, origins={'gpu_engine': 1, 'pokezero': 1})
        docs_only = (self.write({'docs/notes.md': 'the change\n'}), self.commit('docs'))[1]
        self.write({'gpu_engine/action_history.py': 'def record_move():\n    return 4\n'})
        head = self.commit('engine')
        path = Path(self.folder.name) / 'final-byte.json'
        with mock.patch.object(tt, 'dump_tree', dump_tree):
            same = self.gate(docs_only, leg1=build_trees)
            out = self.gate(head, leg1=build_trees)
            code, text = self.cli('gate', self.base, head, '--simulator-root', str(self.simulator), '--json', str(path),
                                  build=build_trees)
        self.assertEqual(same['code'], 0, same.get('refused'))
        self.assertEqual(out['code'], 3, out.get('refused'))
        self.assertEqual(code, 3, text)
        resolved = str(self.simulator.resolve())
        self.assertEqual([(c['tree'], c['changed'], c['simulator']) for c in calls],
                         [('base', False, resolved), ('head', False, resolved)] + [('base', False, resolved), ('head', True, resolved)] * 2)
        self.assertEqual(len({c['out'] for c in calls[2:4]}), 2, 'the two sides were not two distinct dumps')
        want = {(family, leaf): ([n - 1 for n in self.manifest['leaves'][family][leaf]['shape']], 1) for family, leaf in last}
        report = out['report']
        self.assertEqual({(d['family'], d['path']): (d['entry'], d['differing_bytes']) for d in report['differences']}, want)
        self.assertEqual(want[('calculator', 'c.mv_priority')][0], [915])
        self.assertEqual((report['differing_leaves'], report['families']['calculator']['differing_bytes'],
                          report['families']['binding']['differing_bytes']), (2, 1, 1))
        stored = json.loads(path.read_text())
        self.assertEqual(rule.check_stored(stored, repo=self.repo, simulator_root=self.simulator)['head'],
                         rule.tree_of(self.repo, head))
        self.assertEqual(stored['differing'], report['differing'])

    def test_a_relative_simulator_root_is_resolved_once(self):
        """The sixth review's case: a relative simulator root was validated against the parent's working directory but
        handed as given to build children that run in other directories. It is resolved once, to an absolute path,
        before its commit is recorded and before the build: from another working directory, in-process and at the
        command line, the build receives that absolute path and the report records its commit."""
        import os
        self.write({'docs/notes.md': 'the change\n'})
        head = self.commit('docs')
        where = os.getcwd()
        try:
            os.chdir(self.simulator.parent)
            out = self.gate(head, simulator_root=self.simulator.name)
            code, text = self.cli('gate', self.base, head, '--simulator-root', os.path.join('.', self.simulator.name))
        finally:
            os.chdir(where)
        resolved = str(self.simulator.resolve())
        self.assertEqual(out['code'], 0, out.get('refused'))
        self.assertEqual(out['report']['simulator'], dict(commit=self.simulator_commit))
        self.assertEqual(code, 0, text)
        self.assertIn(f'simulator commit {self.simulator_commit}', text)
        self.assertEqual([{s['simulator'] for s in seen.values()} for seen in self.seen], [{resolved}, {resolved}])
        self.assertTrue(Path(resolved).is_absolute())

    def test_the_simulator_commit_is_recorded(self):
        """The simulator checkout is an explicit argument; the report records its commit, and a consumer given the
        checkout refuses a report naming another."""
        self.write({'docs/notes.md': 'the change\n'})
        head = self.commit('docs')
        out = self.gate(head)
        self.assertEqual(out['report']['simulator'], dict(commit=self.simulator_commit), out.get('refused'))
        self.assertEqual({s['simulator'] for s in self.seen[-1].values()}, {str(self.simulator)})
        report = json.loads(json.dumps(out['report']))
        rule.check_stored(report, repo=self.repo, simulator_root=self.simulator)
        (self.simulator / 'sim.js').write_text('2\n')
        self.git_in(self.simulator, 'commit', '-q', '-am', 'simulator moves')
        with self.assertRaises(rule.Refused) as caught:
            rule.check_stored(report, repo=self.repo, simulator_root=self.simulator)
        self.assertIn('simulator commit is not the given simulator checkout', str(caught.exception))

    # -------------------------------------------------------------------------------------------- admission

    def test_only_a_canonical_commit_id_is_admitted(self):
        """A commit id must be exactly the repository's object-format length (40 here) in lowercase hex, a commit, and
        what git rev-parse resolves it to: the head followed by 24 zeroes (which git resolves to the head), the head in
        upper case, an abbreviation and a ref refuse, at the command and in a stored report."""
        self.assertEqual(rule.object_format(self.repo), 'sha1')
        self.write({'docs/notes.md': 'the change\n'})
        head = self.commit('docs')
        for bad in (head + '0' * 24, head.upper(), head[:39], 'HEAD', head + '\n', ' ' + head):
            with self.subTest(bad=bad):
                out = self.gate(bad)
                self.assertEqual(out['code'], 2)
                self.assertIn('not a full commit id of this repository (40 lowercase hex digits', out['refused'])
        out = self.gate(head)
        report = json.loads(json.dumps(out['report']))
        report['commits']['head'] = head + '0' * 24
        with self.assertRaises(rule.Refused) as caught:
            rule.check_stored(report, repo=self.repo)
        self.assertIn('not a full commit id of this repository', str(caught.exception))

    def test_a_symbolic_link_in_either_tree_refuses(self):
        """Main's tree holds no symbolic link, so none is admitted: a link to an absolute path, a link inside the tree and
        a link that escapes it, at a source path or elsewhere, in the head or in the base, each refuse (exit 2)."""
        import os
        for k, (path, target) in enumerate((('gpu_engine/linked.py', '/etc/hostname'), ('src/pokezero/alias.py', 'belief.py'),
                                            ('docs/out', '../../outside'), ('notes_link', 'README.md'))):
            for side in ('head', 'base'):
                with self.subTest(path=path, side=side):
                    self.run_git('checkout', '-q', '-B', f'links{k}{side}', self.base)
                    os.symlink(target, self.repo / path)
                    linked = self.commit('a link')
                    out = self.gate(linked) if side == 'head' else self.gate(self.base, base=linked)
                    self.assertEqual(out['code'], 2)
                    self.assertIn(f'{side}: the tree holds 1 symbolic link(s) ({path}); the gate admits no symbolic link',
                                  out['refused'])

    def test_the_dispatcher_imports_nothing_from_the_engine(self):
        """``python -m gpu_engine.table_gate_world gate ...`` in a fresh interpreter, through a whole comparison (leg 1's
        build replaced, as above): the parent imports only the gate's own modules, nothing else from the repository
        (no pokezero, no engine module of gpu_engine, not table_gate)."""
        import os
        import subprocess
        self.write({'docs/notes.md': 'the change\n'})
        head = self.commit('docs')
        script = (
            'import json, sys\n'
            'from unittest import mock\n'
            'import numpy as np\n'
            'from gpu_engine import table_gate_world as w, table_gate_rule as rule, table_gate_tables as tt\n'
            'm = tt.load_manifest()\n'
            'def tables():\n'
            '    return {f: {p: np.ones(e["shape"], e["dtype"]) for p, e in g.items()} for f, g in m["leaves"].items()}\n'
            'def build(base_tree, head_tree, *, simulator_root):\n'
            '    return tables(), tables()\n'
            f'with mock.patch.object(rule, "REPOSITORY", {str(self.repo)!r}), mock.patch.object(tt, "build_trees", build):\n'
            f'    code = w._entry(["gate", {self.base!r}, {head!r}, "--simulator-root", {str(self.simulator)!r}])\n'
            'print(json.dumps(dict(code=code, modules=sorted(n for n in sys.modules if n.split(".")[0] in '
            '("gpu_engine", "pokezero", "scripts")))))\n')
        env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(ROOT / 'src'), str(ROOT)]))
        p = subprocess.run([sys.executable, '-B', '-c', script], cwd=str(ROOT), env=env, capture_output=True, text=True,
                           timeout=300)
        self.assertEqual(p.returncode, 0, p.stderr[-2000:])
        out = json.loads(p.stdout.strip().splitlines()[-1])
        self.assertEqual(out['code'], 0, p.stdout[-2000:] + p.stderr[-2000:])
        self.assertEqual(out['modules'], ['gpu_engine', 'gpu_engine.table_gate_rule', 'gpu_engine.table_gate_tables',
                                          'gpu_engine.table_gate_world'])

    # -------------------------------------------------------------------------------------------- the trees from git

    def test_an_assume_unchanged_edit_cannot_reach_leg_1(self):
        """The fourth review's case: an engine file edited in the checkout and marked assume-unchanged, so git status
        is empty. Leg 1 builds from the commits' trees as git objects hold them, and reads the committed file."""
        self.write({'docs/notes.md': 'the change\n'})
        head = self.commit('docs')
        self.run_git('update-index', '--assume-unchanged', 'gpu_engine/action_history.py')
        self.write({'gpu_engine/action_history.py': 'def record_move():\n    return 3\n'})
        self.assertEqual(self.run_git('status', '--porcelain'), '')
        out = self.gate(head)
        self.assertEqual([s['engine'] for s in self.seen[-1].values()], [self.COMMITTED] * 2)
        self.assertEqual([s['git'] for s in self.seen[-1].values()], [False, False])
        self.assertEqual(out['code'], 0, out.get('refused'))
        folder = Path(self.folder.name) / 'm'
        self.materialised(head, folder)
        self.assertEqual((folder / 'gpu_engine' / 'action_history.py').read_text(), self.COMMITTED)

    def test_a_skip_worktree_edit_cannot_reach_leg_1(self):
        """The same with the skip-worktree flag, and an edit of the same size."""
        self.write({'docs/notes.md': 'the change\n'})
        head = self.commit('docs')
        self.run_git('update-index', '--skip-worktree', 'gpu_engine/action_history.py')
        self.write({'gpu_engine/action_history.py': self.COMMITTED.replace('2', '3')})
        self.assertEqual(self.run_git('status', '--porcelain'), '')
        out = self.gate(head)
        self.assertEqual([s['engine'] for s in self.seen[-1].values()], [self.COMMITTED] * 2)
        self.assertEqual(out['code'], 0, out.get('refused'))
        folder = Path(self.folder.name) / 'm'
        self.materialised(head, folder)
        self.assertEqual((folder / 'gpu_engine' / 'action_history.py').read_text(), self.COMMITTED)

    GITMODULES = '[submodule "third_party/sub"]\n\tpath = third_party/sub\n\turl = https://example.invalid/sub.git\n'

    def gitlinks(self, links, message, gitmodules):
        """A commit whose submodules are ``links`` ({path: commit id}), with .gitmodules ``gitmodules``; committed from
        the index, since a gitlink has no checkout here."""
        self.write({'.gitmodules': gitmodules})
        self.run_git('add', '.gitmodules')
        for path, oid in links.items():
            self.run_git('update-index', '--add', '--cacheinfo', f'160000,{oid},{path}')
        return self.commit(message, add=False)

    def test_submodules_are_recorded_and_not_materialised(self):
        """The table build does not need submodule contents: each gitlink is an empty folder in the materialised tree,
        and the report records each side's gitlink commits, which a consumer re-derives."""
        self.base = self.gitlinks({'third_party/sub': '1' * 40}, 'a submodule', self.GITMODULES)
        head = self.gitlinks({'third_party/sub': '2' * 40}, 'the submodule moved', self.GITMODULES)
        out = self.gate(head)
        self.assertEqual(out['code'], 0, out.get('refused'))
        self.assertEqual(out['report']['submodules'], dict(base={'third_party/sub': '1' * 40}, head={'third_party/sub': '2' * 40}))
        head_entries = self.seen[-1]['head']['entries']
        self.assertIn('third_party/sub', head_entries)
        self.assertFalse([e for e in head_entries if e.startswith('third_party/sub/')])
        report = json.loads(json.dumps(out['report']))
        report['submodules']['head']['third_party/sub'] = '1' * 40
        with self.assertRaises(rule.Refused) as caught:
            rule.check_stored(report, repo=self.repo)
        self.assertIn("head: the stored report's submodules are not the head commit's", str(caught.exception))

    def test_a_materialised_tree_is_verified_file_by_file(self):
        """verify_tree: a materialised commit is exactly its tree; a file whose bytes differ (same size), an extra file,
        a missing file, a changed executable bit, a link for a file, a file inside a gitlink's folder, and a folder that
        is not fresh each refuse."""
        import os
        self.base = self.gitlinks({'third_party/sub': '1' * 40}, 'a submodule', self.GITMODULES)
        listing = rule.tree_listing(self.repo, rule.tree_of(self.repo, self.base))
        engine = 'gpu_engine/action_history.py'
        cases = (
            (lambda f: (f / engine).write_text(self.COMMITTED.replace('2', '3')), f"{engine}: its bytes are not the tree's blob"),
            (lambda f: (f / 'gpu_engine' / 'extra.py').write_text(''), 'gpu_engine/extra.py: not in the tree'),
            (lambda f: (f / engine).unlink(), f'1 entries of the tree missing ({engine})'),
            (lambda f: os.chmod(f / engine, 0o755), f'{engine}: mode 100755, the tree says 100644'),
            (lambda f: ((f / engine).unlink(), os.symlink('belief.py', f / engine)), f'{engine}: a symbolic link'),
            (lambda f: (f / 'third_party' / 'sub' / 'x.py').write_text(''), 'third_party/sub: a submodule (gitlink), but not an empty folder'),
            (lambda f: (f / 'gpu_engine' / '__pycache__').mkdir(), 'gpu_engine/__pycache__: a folder the tree does not have'),
        )
        for k, (edit, message) in enumerate(cases):
            with self.subTest(message):
                folder = Path(self.folder.name) / f'm{k}'
                self.assertEqual(self.materialised(self.base, folder)['listing'], listing)
                self.assertEqual(rule.verify_tree(listing, folder), len(listing))
                edit(folder)
                with self.assertRaises(rule.Refused) as caught:
                    rule.verify_tree(listing, folder)
                self.assertIn(message, str(caught.exception))
        with self.assertRaises(rule.Refused) as caught:
            rule.materialise(self.repo, self.base, Path(self.folder.name) / 'm0')
        self.assertIn('not a fresh folder', str(caught.exception))

    def test_a_build_that_changes_its_tree_refuses(self):
        """Both materialised trees are verified again after leg 1's build: a file the build leaves in the base tree, or
        in the head tree, refuses."""
        self.write({'docs/notes.md': 'the change\n'})
        head = self.commit('docs')
        for side in ('base', 'head'):
            with self.subTest(side=side):
                def leg1(base_tree, head_tree, simulator_root=None):
                    tree = base_tree if side == 'base' else head_tree
                    (Path(tree) / 'gpu_engine' / 'cache.bin').write_bytes(b'x')
                    return self.leg1(base_tree, head_tree)
                out = self.gate(head, leg1=leg1)
                self.assertEqual(out['code'], 2)
                self.assertIn(f'/{side}: not the tree it was written from: gpu_engine/cache.bin: not in the tree', out['refused'])

    # -------------------------------------------------------------------------------------------- a stored report

    def stored(self):
        self.write({'docs/notes.md': 'the change\n'})
        head = self.commit('docs')
        self.write({'docs/notes.md': 'another\n'})
        other = self.commit('another')
        out = self.gate(head)
        self.assertEqual(out['code'], 0, out.get('refused'))
        report = json.loads(json.dumps(out['report']))
        self.assertEqual(rule.check_stored(report, repo=self.repo), {s: out['report']['trees'][s] for s in rule.SIDES})
        return report, other

    def refused_stored(self, report):
        with self.assertRaises(rule.Refused) as caught:
            rule.check_stored(report, repo=self.repo)
        return str(caught.exception)

    def test_a_base_only_tree_mismatch_refuses(self):
        """A stored report whose base tree is not its base commit's (the head's is right) refuses, and so does one whose
        base commit is another commit."""
        report, other = self.stored()
        for edit in (lambda r: r['trees'].update(base=rule.tree_of(self.repo, other)), lambda r: r['commits'].update(base=other)):
            r = json.loads(json.dumps(report))
            edit(r)
            message = self.refused_stored(r)
            self.assertIn('base: the stored report names the tree', message)
            self.assertNotIn('head:', message)

    def test_a_head_only_tree_mismatch_refuses(self):
        report, other = self.stored()
        for edit in (lambda r: r['trees'].update(head=rule.tree_of(self.repo, other)), lambda r: r['commits'].update(head=other)):
            r = json.loads(json.dumps(report))
            edit(r)
            message = self.refused_stored(r)
            self.assertIn('head: the stored report names the tree', message)
            self.assertNotIn('base:', message)

    def test_a_stored_report_carries_its_folder_trees(self):
        """The report carries each side's top-level folder trees as git names them (what the corpus packet checks its
        copies against); a stored report whose folder tree differs from its commit's refuses."""
        report, _ = self.stored()
        head = report['commits']['head']
        self.assertEqual(report['folder_trees']['head']['gpu_engine'], self.run_git('rev-parse', f'{head}:gpu_engine'))
        self.assertEqual(sorted(report['folder_trees']['base']), ['docs', 'gpu_engine', 'src', 'tests'])
        report['folder_trees']['head']['gpu_engine'] = report['folder_trees']['head']['src']
        self.assertIn('head: the stored report\'s folder_trees', self.refused_stored(report))

    def test_a_stored_report_is_checked_against_the_manifest_shapes(self):
        """check_stored validates every leaf's shape against the manifest's rank and dimensions, and its bytes against
        the manifest's dtype and shape: a stored report whose leaf has its dimensions swapped (the same bytes), another
        rank, or other dimensions with bytes and totals made to agree, refuses; so does an unknown field."""
        report, _ = self.stored()
        two = next(p for p, e in self.manifest['leaves']['observation'].items()
                   if e['rank'] == 2 and e['shape'][0] != e['shape'][1])
        dims = self.manifest['leaves']['observation'][two]['shape']
        r = json.loads(json.dumps(report))
        r['shapes']['observation'][two] = dims[::-1]
        self.assertIn(f'observation:{two}: shape {dims[::-1]}, the manifest says {dims}', self.refused_stored(r))
        r = json.loads(json.dumps(report))
        r['shapes']['observation'][two] = dims + [1]
        self.assertIn(f'observation:{two}: shape {dims + [1]}, the manifest says rank 2', self.refused_stored(r))
        r = json.loads(json.dumps(report))
        half = report['measured']['observation'][two] // 2
        r['shapes']['observation'][two] = [dims[0], dims[1] // 2]
        r['measured']['observation'][two] = half
        for key in ('bytes',):
            r[key] -= half
            r['families']['observation'][key] -= half
        self.assertIn(f'observation:{two}: shape [{dims[0]}, {dims[1] // 2}], the manifest says {dims}', self.refused_stored(r))
        r = json.loads(json.dumps(report))
        r['decision'] = dict(code=0, full_gate_required=False)
        self.assertIn("unknown ['decision']", self.refused_stored(r))

    def test_a_stored_report_refuses_redundant_fields_of_another_type(self):
        """The sixth review's case, on a stored DIFFERING report (the last entry of c.mv_priority changed): the differing
        leaf's base_shape [916.0] and the located example's differing_bytes true, together or each alone, refuse at the
        consumer (Python compares both equal to the integers they replace); the report as written checks."""
        self.write({'docs/notes.md': 'the change\n'})
        head = self.commit('docs')
        self.head_edit = lambda t: t['calculator']['c.mv_priority'].reshape(-1).view(np.uint8).__setitem__(-1, 0xff)
        out = self.gate(head)
        self.assertEqual(out['code'], 3, out.get('refused'))
        report = json.loads(json.dumps(out['report']))
        rule.check_stored(report, repo=self.repo)
        self.assertEqual(([d['path'] for d in report['differing']], report['differing'][0]['base_shape'],
                          report['differences'][0]['entry'], report['differences'][0]['differing_bytes']),
                         (['c.mv_priority'], [916], [915], 1))
        edits = dict(shape=lambda r: r['differing'][0].update(base_shape=[916.0]),
                     count=lambda r: r['differences'][0].update(differing_bytes=True))
        for name, applied in (('both', ('shape', 'count')), ('shape', ('shape',)), ('count', ('count',))):
            with self.subTest(name):
                r = json.loads(json.dumps(report))
                for edit in applied:
                    edits[edit](r)
                message = self.refused_stored(r)
                if 'shape' in applied:
                    self.assertIn('calculator:c.mv_priority: shapes [916.0] and [916]', message)
                if applied == ('count',):     # with both, the shape refusal is reported first
                    self.assertIn("a located example's differing bytes are not a count", message)

    def test_a_report_on_other_trees_refuses(self):
        report, _ = self.stored()
        report['trees'] = dict(base=report['trees']['head'], head=report['trees']['base'])
        self.assertIn('the stored report names the tree', self.refused_stored(report))

    def test_a_vacuous_report_refuses(self):
        """A stored {"differing": []} (the third review's file), null, and the same with the right commits, trees, folder
        trees and submodules, refuse at the consumer; the command line has no report input at all."""
        report, _ = self.stored()
        for vacuous, message in (({'differing': []}, 'names no commits'), (None, 'must be a JSON object'),
                                 (dict(differing=[], commits=report['commits'], trees=report['trees'],
                                       folder_trees=report['folder_trees'], submodules=report['submodules']),
                                  'not internally consistent')):
            self.assertIn(message, self.refused_stored(vacuous))


# ------------------------------------------------------------------------------------------------ leg 1: the tables profile

@requires_showdown('the tables are compiled from the pinned generator\'s source')
class TablesProfileTests(unittest.TestCase):
    """The 'tables' profile (gpu_engine/table_gate_tables.py): this tree's compiled tables built twice, each in its own
    interpreter, are identical leaf for leaf; and one byte, one removed leaf, a dtype with the same bytes and a K1
    padding row are each caught."""

    @classmethod
    def setUpClass(cls):
        from gpu_engine import table_gate_tables as tt
        from pokezero.local_showdown import default_showdown_root
        cls.tt = tt
        cls.folder = tempfile.TemporaryDirectory()
        root = cls.root = str(default_showdown_root())
        cls.accounts = [tt.dump_tree(ROOT, Path(cls.folder.name) / f'{name}.npz', simulator_root=root) for name in ('a', 'b')]
        (cls.a, cls.meta), (cls.b, _) = (tt.load(Path(cls.folder.name) / f'{n}.npz') for n in ('a', 'b'))

    @classmethod
    def tearDownClass(cls):
        cls.folder.cleanup()

    def copy(self):
        return {family: {k: v.copy() for k, v in group.items()} for family, group in self.b.items()}

    def test_two_interpreters_build_identical_tables(self):
        report = with_gate_fields(self.tt.compare(self.a, self.b), dict(base='a' * 40, head='a' * 40))
        print('TABLE_GATE ' + json.dumps(dict(case='tables:self', families=report['families'], k1=report['k1'],
                                              leaves=report['leaves']), sort_keys=True), file=sys.stderr, flush=True)
        try:   # the profile's own report passes the gate's internal consistency assertion
            rule.check_report(json.loads(json.dumps(report)), self.tt.load_manifest())
        except rule.Refused as refusal:
            self.fail(str(refusal))
        self.assertEqual(sum(len(g) for g in report['measured'].values()), sum(MANIFEST_COUNTS.values()))
        self.assertTrue(report['identical'])
        self.assertEqual(report['differing_leaves'], 0)
        self.assertEqual({f: s['leaves'] for f, s in report['families'].items()}, MANIFEST_COUNTS)
        self.assertEqual(report['manifest_version'], MANIFEST_VERSION)
        self.assertEqual(report['k1']['rows'], 221)
        self.assertGreaterEqual(report['k1']['leaves'], 5)

    def test_the_build_child_accounts_for_its_first_party_imports(self):
        """Each build child checked, after its imports, where its first-party modules came from (check_origins) and
        printed the account: pokezero and gpu_engine modules, all from the tree it built, the same in both builds."""
        for account in self.accounts:
            origins = account['origins']
            self.assertGreater(origins.get('pokezero', 0), 0, account)
            self.assertGreater(origins.get('gpu_engine', 0), 0, account)
            self.assertEqual(account['counts'], MANIFEST_COUNTS)
        self.assertEqual(self.accounts[0]['origins'], self.accounts[1]['origins'])

    def test_one_byte_in_one_leaf_is_found(self):
        b = self.copy()
        leaf = b['calculator']['k.def_max_hp']
        flat = leaf.reshape(-1).view(np.uint8)
        flat[flat.size // 2] ^= 1
        report = self.tt.compare(self.a, b)
        self.assertFalse(report['identical'])
        self.assertEqual(report['differing_leaves'], 1)
        self.assertEqual(report['families']['calculator']['differing_bytes'], 1)
        self.assertEqual(report['k1']['differing_leaves'], 1)
        self.assertEqual((report['differences'][0]['path'], report['differences'][0]['kinds']), ('k.def_max_hp', ['bytes']))

    def test_one_leaf_removed_is_refused(self):
        b = self.copy()
        del b['observation']['.belief.species_types']
        with self.assertRaises(Exception) as caught:
            self.tt.compare(self.a, b)
        self.assertIn("head: the leaves are not the manifest's", str(caught.exception))
        self.assertIn('observation: 1 manifest leaves missing (.belief.species_types)', str(caught.exception))
        with self.assertRaises(Exception) as caught:
            self.tt.compare(b, self.a)
        self.assertIn("base: the leaves are not the manifest's", str(caught.exception))

    def test_a_dtype_changed_with_the_same_bytes_is_found(self):
        b = self.copy()
        leaf = b['observation']['.belief.law_logp']
        self.assertEqual(leaf.dtype, np.int32)
        b['observation']['.belief.law_logp'] = leaf.view(np.uint32)
        self.assertEqual(b['observation']['.belief.law_logp'].tobytes(), self.a['observation']['.belief.law_logp'].tobytes())
        kinds, differing, _, _ = self.tt.compare_leaf(self.a['observation']['.belief.law_logp'], b['observation']['.belief.law_logp'])
        self.assertEqual((kinds, differing), (['dtype'], 0))
        with self.assertRaises(self.tt.Refused) as caught:
            self.tt.compare(self.a, b)
        self.assertIn('.belief.law_logp is uint32 of rank 2 [221, 64], the manifest says int32', str(caught.exception))

    def test_a_padding_row_changed_is_found(self):
        b = self.copy()
        leaf = b['observation']['.belief.law_p1']
        self.assertEqual(leaf.shape[0], 221)
        leaf[0, 5] += np.float32(1)
        report = self.tt.compare(self.a, b)
        self.assertFalse(report['identical'])
        self.assertEqual(report['k1']['differing_leaves'], 1)
        self.assertEqual(report['differences'][0]['entry'], [0, 5])

    def test_a_scalar_against_a_one_element_vector_differs(self):
        """The rank is compared on the original leaves: shape () against (1,) with the same bytes is a shape difference
        (compare_leaf), and a dump whose rank-0 leaf became a vector is refused by the manifest on that side."""
        law = self.a['observation']['.belief.law']
        self.assertEqual(law.shape, ())
        vector = law.reshape(1)
        self.assertEqual(vector.tobytes(), law.tobytes())
        kinds, _, _, _ = self.tt.compare_leaf(law, vector)
        self.assertEqual(kinds, ['shape'])
        b = self.copy()
        b['observation']['.belief.law'] = vector
        with self.assertRaises(self.tt.Refused) as caught:
            self.tt.compare(self.a, b)
        self.assertIn('.belief.law is int32 of rank 1', str(caught.exception))

    def test_the_dump_keeps_the_production_shapes(self):
        """Independent oracle: the production tables built in this process (build_production) and read on device, leaf
        by leaf (jax's own paths, shapes and dtypes, without the dump's host copy), equal the dump's paths, shapes and
        dtypes, and the manifest's shapes (rank and dimensions) and dtypes."""
        import jax
        with tempfile.TemporaryDirectory() as folder:
            prepared, calc, catalog = self.tt.build_production(self.root, folder)
        oracle = dict(observation={jax.tree_util.keystr(p): (tuple(x.shape), str(x.dtype))
                                   for p, x in jax.tree_util.tree_leaves_with_path(prepared.observation_tables)},
                      calculator={k: (tuple(v.shape), str(v.dtype)) for k, v in calc.items()},
                      binding={'.binding': (tuple(catalog.binding.shape), str(catalog.binding.dtype))})
        dumped = {f: {k: (v.shape, str(v.dtype)) for k, v in g.items()} for f, g in self.a.items()}
        self.assertEqual(dumped, oracle)
        manifest = self.tt.load_manifest()
        listed = {f: {k: (tuple(e['shape']), e['dtype']) for k, e in g.items()} for f, g in manifest['leaves'].items()}
        self.assertEqual(oracle, listed)
        self.assertTrue(all(e['rank'] == len(e['shape']) for g in manifest['leaves'].values() for e in g.values()))
        self.assertGreater(sum(1 for g in oracle.values() for s, _ in g.values() if s == ()), 0)

    def test_symmetric_omission_of_a_fold_read_field_is_refused(self):
        a, b = self.copy(), self.copy()
        for side in (a, b):
            del side['observation']['.belief.public_foe_targeted']
        with self.assertRaises(self.tt.Refused) as caught:
            self.tt.compare(a, b)
        self.assertIn('manifest leaves missing (.belief.public_foe_targeted)', str(caught.exception))

    def test_symmetric_omission_of_a_calculator_field_is_refused(self):
        a, b = self.copy(), self.copy()
        for side in (a, b):
            del side['calculator']['c.mv_bp']
        with self.assertRaises(self.tt.Refused) as caught:
            self.tt.compare(a, b)
        self.assertIn('calculator: 1 manifest leaves missing (c.mv_bp)', str(caught.exception))

    def test_six_leaves_on_both_sides_are_refused(self):
        keep = ('.belief.law_valid', '.belief.law_logp', '.belief.law_p1', '.belief.law_count')
        a = dict(observation={k: v for k, v in self.a['observation'].items() if k in keep},
                 calculator={'k.def_max_hp': self.a['calculator']['k.def_max_hp']}, binding=dict(self.a['binding']))
        self.assertEqual(sum(len(g) for g in a.values()), 6)
        with self.assertRaises(self.tt.Refused) as caught:
            self.tt.compare(a, {f: dict(g) for f, g in a.items()})
        self.assertIn('manifest leaves missing', str(caught.exception))

    def test_zero_byte_and_zero_length_species_axes_are_refused(self):
        zero = {f: {k: (v[:0] if v.ndim else v) for k, v in g.items()} for f, g in self.copy().items()}
        with self.assertRaises(self.tt.Refused) as caught:
            self.tt.compare(zero, {f: dict(g) for f, g in zero.items()})
        self.assertIn('empty required leaves', str(caught.exception))
        rows = self.a['observation']['.belief.law_count'].shape[0]
        padding = {f: {k: (v[:1] if v.ndim and v.shape[0] == rows else v) for k, v in g.items()} for f, g in self.copy().items()}
        with self.assertRaises(self.tt.Refused) as caught:
            self.tt.compare(padding, {f: dict(g) for f, g in padding.items()})
        self.assertIn('zero-length species axis', str(caught.exception))

    def test_the_pressure_constant_is_found_by_leg_1(self):
        """Protect removed from src/pokezero/belief.py's never-pressured set (bound at import time) in a copy of this
        tree: leg 1 finds the leaf public_foe_targeted differing (a measured trace of the step would not have seen it).
        The gate reports it; it decides nothing."""
        import shutil
        with tempfile.TemporaryDirectory() as folder:
            tree = Path(folder) / 'tree'
            for part in ('src', 'gpu_engine'):
                shutil.copytree(ROOT / part, tree / part, ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
            belief = tree / 'src' / 'pokezero' / 'belief.py'
            text = belief.read_text()
            old = '"moonlight", "morningsun", "protect", "recover",'
            self.assertEqual(text.count(old), 1)
            belief.write_text(text.replace(old, '"moonlight", "morningsun", "recover",'))
            account = self.tt.dump_tree(tree, Path(folder) / 'pressure.npz', simulator_root=self.root)
            changed, _ = self.tt.load(Path(folder) / 'pressure.npz')
        self.assertGreater(account['origins'].get('pokezero', 0), 0)
        report = self.tt.compare(self.a, changed)
        self.assertFalse(report['identical'])
        differing = {(d['family'], d['path']) for d in report['differing']}
        self.assertIn(('observation', '.belief.public_foe_targeted'), differing)
        print('TABLE_GATE ' + json.dumps(dict(case='tables:pressure', differing=sorted(map(list, differing))), sort_keys=True),
              file=sys.stderr, flush=True)

    def test_vacuous_comparisons_are_refused(self):
        empty = dict(self.copy(), calculator={})
        with self.assertRaises(Exception) as caught:
            self.tt.compare(self.a, empty)
        self.assertIn('calculator: 129 manifest leaves missing', str(caught.exception))
        short = self.copy()
        short['observation']['.belief.law_count'] = short['observation']['.belief.law_count'][:-1]
        with self.assertRaises(Exception) as caught:
            self.tt.compare(self.a, short)
        self.assertIn('disagree on their row count', str(caught.exception))
        path = Path(self.folder.name) / 'tampered.npz'
        arrays = {f'{f}/{k}': v for f, g in self.a.items() for k, v in g.items() if k != '.binding'}
        np.savez(path, meta=np.frombuffer(json.dumps(dict(counts={f: len(g) for f, g in self.a.items()})).encode(), np.uint8),
                 **arrays)
        with self.assertRaises(Exception) as caught:
            self.tt.load(path)
        self.assertIn('disagree with the dump', str(caught.exception))


# ------------------------------------------------------------------------------------------------ the canonical corpus

def _fixture_arrays(path=FIXTURE):
    with np.load(path, allow_pickle=False) as data:
        return {k: data[k] for k in data.files}


def _write_fixture(path, arrays):
    with open(path, 'wb') as stream:
        np.savez_compressed(stream, **arrays)


class CanonicalCorpusTests(unittest.TestCase):
    """The committed fixture is bound to its contents by constants in code (table_gate_world.CANONICAL_CORPUS): its
    counts, checked by name first, then its stored bytes. The reviewer's two substitutions are refused. No engine."""

    def test_committed_fixture_is_the_canonical_corpus(self):
        counts = admit_canonical(FIXTURE)
        self.assertEqual(counts, {k: CANONICAL_CORPUS[k] for k in ('stored_steps', 'stored_rows', 'decision_states')})
        self.assertEqual((counts['stored_steps'], counts['stored_rows'], counts['decision_states']), (15, 480, 657))

    def test_lowered_active_hp_is_refused(self):
        """Active HP lowered by one at 143 decision-bearing positions, everything else (the header included) as
        committed: refused by the stored-bytes digest."""
        arrays = _fixture_arrays()
        changed = 0
        for k in range(len(arrays['steps'])):
            hp, active = arrays[f'{k}/state.hp'].copy(), arrays[f'{k}/state.active']
            for b, seat in np.argwhere(arrays['requested'][k]):
                slot = int(active[b, seat])
                if changed < 143 and hp[b, seat, slot] > 1:
                    hp[b, seat, slot] -= 1
                    changed += 1
            arrays[f'{k}/state.hp'] = hp
        self.assertEqual(changed, 143)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'states.npz'
            _write_fixture(path, arrays)
            with self.assertRaises(Exception) as caught:
                admit_canonical(path)
        self.assertIn("are not the committed corpus's", str(caught.exception))

    def test_first_step_only_is_refused_by_count(self):
        """Only the first of the 15 stored steps kept, with the original header: refused by name, by its step count."""
        arrays = _fixture_arrays()
        kept = {k: v for k, v in arrays.items() if '/' not in k or k.startswith('0/')}
        kept['steps'], kept['requested'] = arrays['steps'][:1], arrays['requested'][:1]
        self.assertEqual(kept['identity'].tobytes(), arrays['identity'].tobytes())
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'states.npz'
            _write_fixture(path, kept)
            with self.assertRaises(Exception) as caught:
                admit_canonical(path)
        self.assertIn('stored_steps is 1, the committed corpus has 15', str(caught.exception))

    def test_stored_input_changed_is_refused_generated_float_ulp_reproduces(self):
        """The two checks told apart. The committed fixture's stored inputs are pinned byte for byte: one stored public
        float moved by one ULP is refused. A NEWLY GENERATED fixture is checked for discrete reproduction only: the same
        one-ULP move in a computed public float reproduces, while one integer state field changed does not."""
        arrays = _fixture_arrays()
        name = '3/public.damage_exact_taken'
        moved = arrays[name].copy()
        index = np.unravel_index(int(np.argmax(np.abs(moved))), moved.shape)
        self.assertNotEqual(float(moved[index]), 0.0)
        moved[index] = np.nextafter(moved[index], np.float32(np.inf))
        stored = dict(arrays, **{name: moved})
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'states.npz'
            _write_fixture(path, stored)
            # The stored-bytes digest sees the moved float (it covers float arrays byte for byte) ...
            self.assertNotEqual(fixture_digest(path), fixture_digest(FIXTURE))
            # ... so admission refuses it.
            with self.assertRaises(Exception) as caught:
                admit_canonical(path)
        self.assertIn("are not the committed corpus's", str(caught.exception))

        def snap(a):
            steps = range(len(a['steps']))
            tree = lambda prefix, k: {key: v for key, v in a.items() if key.startswith(f'{k}/{prefix}')}
            return G.Snapshot(a['steps'], a['requested'], [tree('state', k) for k in steps], [tree('public', k) for k in steps])
        canonical = snap(arrays)
        try:
            check_reproduction(snap(stored), canonical)             # a one-ULP computed float: reproduces
        except G.Refused as refusal:
            self.fail(f'a one-ULP change in a generated float was refused: {refusal}')
        hp = arrays['3/state.hp'].copy()
        hp[np.unravel_index(int(np.argmax(hp)), hp.shape)] -= 1
        with self.assertRaises(Exception) as caught:
            check_reproduction(snap(dict(arrays, **{'3/state.hp': hp})), canonical)
        self.assertIn('does not reproduce the canonical corpus', str(caught.exception))

    def test_recording_digest_covers_the_compile_spec(self):
        """A stored recording whose compile options were changed (xla_backend_optimization_level) no longer
        reproduces its digest: load_recording refuses it."""
        initial = dict(a=np.arange(4, dtype=np.int32))
        spec = G.CompileSpec.of(dict(xla_backend_optimization_level=0))
        recording = G.Recording(None, initial, np.zeros((2, 1, 2), np.int32), np.ones((2, 1, 2), bool), 'final',
                                dict(species=np.zeros((1, 2, 6), np.int32)), np.zeros(1, bool), 5, spec)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'recording.npz'
            G.save_recording(path, recording)
            loaded, _ = G.load_recording(path, None, initial)
            self.assertEqual(loaded.compile_spec, spec)
            with np.load(path, allow_pickle=False) as data:
                stored = {k: data[k] for k in data.files}
            meta = json.loads(stored['meta'].tobytes())
            meta['compiler_options'] = dict(xla_backend_optimization_level=1)
            stored['meta'] = np.frombuffer(json.dumps(meta, sort_keys=True).encode(), np.uint8)
            _write_fixture(path, stored)
            with self.assertRaises(Exception) as caught:
                G.load_recording(path, None, initial)
        self.assertIn('does not reproduce its own digest', str(caught.exception))


# ------------------------------------------------------------------------------------------------ the stored fixture

@requires_showdown('the fixture is bound to the pinned generator\'s teams and tables')
class TableGateTests(CorpusWorld, unittest.TestCase):
    _cache = {}

    @classmethod
    def setUpClass(cls):
        cls.build()
        cls.snap, cls.stored_identity = cls.gate.load_snapshot(FIXTURE, *cls.templates())

    @classmethod
    def tearDownClass(cls):
        cls.cleanup()

    @classmethod
    def encoded(cls, name, bundle, *, full):
        key = ('encoded', name, full)
        if key not in cls._cache:
            options = dict(params=cls.params(), config=cls.config()) if full else {}
            cls._cache[key] = cls.gate.encode_snapshot(cls.snap, cls.engine_tables, bundle, **options)
        return cls._cache[key]

    @classmethod
    def bundle_b(cls):
        if 'bundle_b' not in cls._cache:
            cls._cache['bundle_b'] = cls.independent_bundle()
        return cls._cache['bundle_b']

    def gate_against_a(self, name, bundle_b, *, full):
        a = self.encoded('a', self.full_bundle_a() if full else self.bundle_a, full=full)
        b = self.gate.encode_snapshot(self.snap, self.engine_tables, bundle_b,
                                      **(dict(params=self.params(), config=self.config()) if full else {}))
        report = self.gate.compare_in_process(a, b, profile='complete' if full else 'encoder-only')
        _emit('fixture:' + name, report)
        return report

    # ------------------------------------------------------------------------------------------- the mutation table

    def test_mutation_table_sites_are_unique(self):
        from gpu_engine import table_gate_mutations as mutations
        for m in mutations.MUTATIONS:
            for edit in mutations.edits(m):
                self.assertGreater(mutations.site_line(edit), 0)
            for test in m['tests']:
                name, cls, method = test.rsplit('.', 2)
                owner = getattr(importlib.import_module(name), cls, None)
                self.assertTrue(callable(getattr(owner, method, None)), test)
            self.assertTrue(set(m['expect']) <= set(m['tests']))

    # ------------------------------------------------------------------------------------------- the fixture

    def test_fixture_is_the_pinned_games(self):
        from gpu_engine.table_gate_world import coverage
        self.assertEqual(admit_canonical(FIXTURE)['decision_states'], 657)
        self.assertEqual(self.gate.snapshot_digest(self.snap), CANONICAL_CORPUS['snapshot_sha256'])
        self.assertEqual(self.mismatches(self.stored_identity), [])
        print('TABLE_GATE ' + json.dumps(dict(case='fixture:header', metadata_equal=self.stored_identity['metadata_sha256']
                                              == self.identity()['metadata_sha256'], header=self.stored_identity),
                                         sort_keys=True), file=sys.stderr, flush=True)
        import platform
        tables = self.gate._digest(self.bundle_a.observation)
        print('TABLE_GATE ' + json.dumps(dict(case='fixture:tables_discrete', sha256=tables, machine=platform.machine())),
              file=sys.stderr, flush=True)
        self.assertEqual(tables, PINNED_TABLES_DISCRETE_SHA256)
        encoded = self.encoded('a', self.bundle_a, full=False)
        self.assertGreaterEqual(encoded.states, 60)
        rows = {hashlib.sha256(encoded.observation['numeric_features'][n].tobytes()
                               + encoded.observation['categorical_ids'][n].tobytes()).hexdigest() for n in range(encoded.states)}
        self.assertGreaterEqual(len(rows), int(0.9 * encoded.states))
        self.assertGreater(encoded.census['belief_tokens_known'], 0)
        measured = coverage(self.snap, self)
        print('TABLE_GATE ' + json.dumps(dict(case='fixture:coverage', **measured), sort_keys=True), file=sys.stderr, flush=True)
        self.assertEqual(measured, PINNED_COVERAGE)

    def test_oracles_direct_encoder_calculator_actor_and_pinned_digest(self):
        """The production encoder, calculator (v5_model.calc_features) and actor (v5_model.forward) called directly on
        the stored states, compiled here and not through the gate's programs, equal the gate's rows byte for byte, float
        fields included (in-process, both sides in this job); the calculator and actor run on every decision state in the
        gate's 16-row batches. The pinned digest covers the encoder's integer, boolean and categorical fields only."""
        import jax
        import jax.numpy as j
        from pokezero import v5_calc_model as cm
        from gpu_engine import benchmark_device_selfplay as sampling, engine_device_observation as encoder
        from gpu_engine import engine_device_trackers as trackers, transition, v5_model
        tables, table = self.prepared.observation_tables, self.engine_tables

        @jax.jit
        def observe(state, public):
            b = state.hp.shape[0]
            masks = transition.action_mask(state, table)
            return sampling.request_seats(state), [encoder.encode(state, trackers.readout(public, j.full(b, s, j.int32)), tables,
                                                                  observer_sides=j.full(b, s, j.int32),
                                                                  legal_action_mask=masks[:, s]) for s in range(2)]
        encoded = self.encoded('a', self.full_bundle_a(), full=True)
        fields = tuple(G.OBSERVATION_SCHEMA)
        seen = {f: [] for f in fields}
        for state, public in zip(self.snap.states, self.snap.publics):
            asked, views = observe(jax.tree.map(j.asarray, state), jax.tree.map(j.asarray, public))
            for row, seat in np.argwhere(np.asarray(asked)):
                for f in fields:
                    seen[f].append(np.asarray(getattr(views[seat], f))[row])
        mine = {f: np.stack(v) for f, v in seen.items()}
        for f in fields:
            self.assertEqual(mine[f].tobytes(), np.ascontiguousarray(encoded.observation[f]).tobytes(), f)
        import platform
        found = self.gate.discrete_digest(self.encoded('a', self.bundle_a, full=False))
        print('TABLE_GATE ' + json.dumps(dict(case='fixture:digest', observation_discrete_sha256=found,
                                              machine=platform.machine())), file=sys.stderr, flush=True)
        self.assertEqual(found, PINNED_OBSERVATION_DISCRETE_SHA256)
        # The calculator and the actor, from the oracle's own rows.
        config, calc = self.config(), self.full_bundle_a().calc
        params = dict(self.params(), **{cm.TABLE_PREFIX + k: v for k, v in calc.items()})
        features_of = jax.jit(lambda p, x: v5_model.calc_features(p, x, config))
        forward = jax.jit(lambda p, x: v5_model.forward(p, x, config, compute_dtype='bfloat16'))
        n, rows = len(mine['numeric_features']), 16
        compared = 0
        for start in range(0, n, rows):
            index = np.arange(start, start + rows)
            index = np.where(index < n, index, start)
            keep = min(rows, n - start)
            inputs = dict(numeric_features=j.asarray(mine['numeric_features'][index][:, None]),
                          categorical_ids=j.asarray(mine['categorical_ids'][index][:, None]),
                          token_type_ids=j.asarray(mine['token_type_ids'][index][:, None]),
                          attention_mask=j.asarray(mine['attention_mask'][index][:, None]),
                          history_mask=j.ones((rows, 1), bool))
            try:
                features = features_of(params, inputs)
                output = forward(params, inputs)
            except Exception as error:   # noqa: BLE001 - the oracle must produce a result; anything else fails it
                self.fail(f'the production calculator or actor raised: {error!r}')
            flat = {jax.tree_util.keystr(k): np.asarray(v)[:keep] for k, v in jax.tree_util.tree_leaves_with_path(features)}
            self.assertEqual(set(flat), set(encoded.calc))
            for k, v in flat.items():
                self.assertEqual(v.tobytes(), np.ascontiguousarray(encoded.calc[k][start:start + keep]).tobytes(), k)
            for name in G.OUTPUT_FIELDS:
                self.assertEqual(np.asarray(getattr(output, name))[:keep].tobytes(),
                                 np.ascontiguousarray(encoded.outputs[name][start:start + keep]).tobytes(), name)
            compared += keep
        self.assertEqual(compared, encoded.states)
        print('TABLE_GATE ' + json.dumps(dict(case='fixture:production_oracle', states=compared, calculator_fields=len(encoded.calc),
                                              outputs=list(G.OUTPUT_FIELDS))), file=sys.stderr, flush=True)

    # ------------------------------------------------------------------------------------------- determinism control

    def test_bundles_share_no_array(self):
        """Bundle B of the determinism control shares no array with bundle A: no leaf object and no buffer (a bundle
        reused for both sides would make the control vacuous); and every leaf of the two is equal byte for byte."""
        import jax
        a, b = self.full_bundle_a(), self.bundle_b()

        def leaves(tree):
            return [x for x in jax.tree.leaves(tree) if isinstance(x, (jax.Array, np.ndarray)) and x.size]

        def buffer(x):
            return x.unsafe_buffer_pointer() if isinstance(x, jax.Array) else x.__array_interface__['data'][0]
        counts = {}
        for part in ('observation', 'calc'):
            x, y = leaves(getattr(a, part)), leaves(getattr(b, part))
            self.assertGreater(len(x), 100, part)
            self.assertEqual(len(x), len(y), part)
            same = sum(1 for u in x for v in y if u is v)
            shared = len({buffer(u) for u in x} & {buffer(v) for v in y})
            counts[part] = dict(leaves=len(x), same_objects=same, shared_buffers=shared)
        print('TABLE_GATE ' + json.dumps(dict(case='fixture:disjoint', **counts), sort_keys=True), file=sys.stderr, flush=True)
        for part, c in counts.items():
            self.assertEqual(c['same_objects'], 0, part)
            self.assertEqual(c['shared_buffers'], 0, part)
        # Every leaf, float leaves included, equal byte for byte between the two independently built bundles: compared
        # in-process, both sides in this job (what the pinned digest of the tables' discrete leaves leaves out).
        for part in ('observation', 'calc'):
            x, y = jax.tree.leaves(getattr(a, part)), jax.tree.leaves(getattr(b, part))
            for k, (u, v) in enumerate(zip(x, y)):
                u, v = np.asarray(u), np.asarray(v)
                self.assertEqual((u.shape, u.dtype, u.tobytes()), (v.shape, v.dtype, v.tobytes()), (part, k))

    def test_self_gate_is_byte_identical_in_every_channel(self):
        report = self.gate_against_a('self', self.bundle_b(), full=True)
        self.assertEqual(set(report.channels), {'categorical_ids', 'numeric_features', 'structure', 'calc_features',
                                                'policy_logits', 'value', 'value_logits'})
        n = report.states
        expected = dict(categorical_ids=n * 29 * 41 * 4, numeric_features=n * 29 * 132 * 4, policy_logits=n * 9 * 4, value=n * 4,
                        value_logits=n * self.config().value_bins * 4)
        for channel, size in expected.items():
            self.assertEqual(report.channels[channel]['bytes'], size, channel)
        self.assertGreater(report.channels['calc_features']['bytes'], 0)
        for channel, c in report.channels.items():
            self.assertEqual(c['differing_bytes'], 0, channel)
        self.assertTrue(report.identical)

    # ------------------------------------------------------------------------------------------- the gate can fail

    def test_fail_one_k1_prior_lane(self):
        belief = self.bundle_a.observation.belief
        lead = int(np.asarray(self.initial.species)[0, 1, 0])
        sid = int(np.asarray(belief.source_species)[lead])
        p1 = np.array(belief.law_p1)
        lane = int(np.argmax(p1[sid]))
        p1[sid, lane] *= np.float32(0.5)
        bundle = self.gate.Bundle(self.bundle_a.observation._replace(belief=belief._replace(law_p1=self.j.asarray(p1))))
        report = self.gate_against_a('k1_prior_lane', bundle, full=False)
        self.assertGreater(report.channels['numeric_features']['differing_bytes'], 0)
        self.assertEqual(report.channels['categorical_ids']['differing_bytes'], 0)

    def test_fail_one_species_pool_mask_bit(self):
        """One bit of the species pool mask (the belief tables' species_initial_mask) for the true set of game 0's
        second-seat lead: the encoder's support and its uncertainty denominator read it."""
        belief = self.bundle_a.observation.belief
        lead = int(np.asarray(self.initial.species)[0, 1, 0])
        variant = self.true_variant(0, 1, 0)
        mask = np.array(belief.species_initial_mask)
        bit = np.uint32(1 << (variant % 32))
        self.assertTrue(mask[lead, variant // 32] & bit)
        mask[lead, variant // 32] &= ~bit
        bundle = self.gate.Bundle(self.bundle_a.observation._replace(belief=belief._replace(species_initial_mask=self.j.asarray(mask))))
        report = self.gate_against_a('pool_mask_bit', bundle, full=False)
        self.assertGreater(report.channels['numeric_features']['differing_bytes'], 0)

    def test_fail_one_calculator_class_table_entry(self):
        from pokezero.randbat import canonical_gen3_randbat_species_id
        lead = int(np.asarray(self.initial.species)[0, 1, 0])
        name = canonical_gen3_randbat_species_id(self.metadata['vocabulary']['species'][lead])
        s = sorted(self.k1()['species']).index(name) + 1
        calc = {k: np.array(v, copy=True) for k, v in self.full_bundle_a().calc.items()}
        d = int(calc['k.var_def'][s, self.true_variant(0, 1, 0)])
        self.assertGreaterEqual(d, 0)
        calc['k.def_max_hp'][s, d] += 37
        report = self.gate_against_a('calc_class_entry', self.bundle_a._replace(calc=calc), full=True)
        self.assertIn('calc_features', report.channels)
        self.assertGreater(report.channels['calc_features']['differing_bytes'], 0)
        for channel in ('categorical_ids', 'numeric_features', 'structure'):
            self.assertEqual(report.channels[channel]['differing_bytes'], 0, channel)

    def test_fail_one_category_vocabulary_row_and_the_actor_sees_it(self):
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


if __name__ == '__main__':
    unittest.main()
