"""The table byte-identity gate's nightly subset: the comparator, its profiles and the command line; the gate command and
its admission checks; the advisory classification and closure; and the encoder-only check over a stored fixture of recorded decision states.

tests/test_table_gate_full.py replays whole games through the public engine step, which a hosted runner cannot compile;
it also writes and checks this fixture (tests/fixtures/table_gate/states.npz): the engine states and public tracker
carries of eight recorded games at a few steps. Here the fixture is encoded without the engine step, so the tables
covered are the ones the encoder, the calculator and the actor read (the belief fold's tables are covered by the full
gate only). Bundle A comes from the unchanged production preparation (gpu_engine/table_gate_world.py).

Without a Showdown checkout (ComparatorTests, CommandLineTests, RuleTests, OriginTests, GateCommandTests):
- one flipped byte in every field the 'complete' profile admits is found in its channel, counted once and located;
  0.0 against -0.0 is a difference; a comparison of nothing is never identical; the digests the gate carries across
  runs cover integer, boolean and categorical bytes only (a float moved by one ulp leaves them unchanged);
- the command line's compare refuses, through main(), absent arrays, a missing channel or field, a row count that
  differs from the state count, duplicate or malformed decision coordinates, zero states and headers that do not name
  the same states and actor parameters;
- the advisory classification covers every belief-table field (a new or unclassified field fails, a contradicted
  classification is refused); the advisory static closure follows nested, relative and submodule imports, holds both
  files of a package that shadows a module, and holds src/pokezero/belief.py (Pressure's import-time constant); the
  cross-check refuses a traced file or a measured import outside the closure and an unlisted or unused data file; the
  leaf manifest records every leaf's rank, dtype and whole shape;
- the report check (RuleTests) admits a report as the gate produces it and refuses every inconsistency, whatever its
  types: an unknown or missing field (a decision field among them), a malformed id, a shape of another rank or other
  dimensions than the manifest's, bytes other than the manifest's, the K1 differing-byte total among the totals;
- the build child's origin check (OriginTests): a first-party module loaded from outside the tree, from nowhere, or a
  module from the tool's own checkout refuses, in a unit test and in a fresh interpreter whose import path shadows the
  tree;
- the gate command on synthetic repositories (GateCommandTests), leg 1's build replaced by tables made from the
  manifest: identical tables exit 0 and differing tables 3, whatever changed; a ref, an abbreviation, a tree, an id of
  the other object format's length or in upper case, a missing or bad simulator root and every failure of the build
  (an exception, a timeout, nothing returned, a write into its tree) exit 2; the report is created exclusively and a
  failed run writes none; the simulator commit is recorded; a symbolic link in either tree refuses; the dispatcher
  imports nothing from the engine; an assume-unchanged or skip-worktree edit in the checkout never reaches leg 1; a
  materialised tree is exactly its commit's tree, before and after the build; submodules are recorded and not
  materialised; a stored report whose base or head tree, folder trees, submodules or simulator commit is not its own,
  or whose leaf shapes are not the manifest's (dimensions swapped with the same bytes included), refuses, as do one on
  other trees and a vacuous one.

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
  vocabulary row, each changed in bundle B only, each give differing bytes in the channel that reads it;
- the advisory classification and closure agree with the measured reads: the fields the traced initialisation and
  encoder read, and every file they and the table and game build touch is in the static closure (the measurement
  cross-checks the closure).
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
from gpu_engine.table_gate_world import World, _emit

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = Path(__file__).parent / 'fixtures' / 'table_gate' / 'states.npz'
# Pinned digests cover INTEGER, BOOLEAN AND CATEGORICAL leaves only. No digest of float output is carried across runs:
# XLA's CPU float output differs between x86_64 and ARM64 by up to 1 ulp, so float leaves are compared in-process, both
# sides in one job (the direct production oracle, the determinism control). Reference architecture of both pins: x86_64
# (taken on x86_64 CPU).
# sha256 of bundle A's encoder outputs on the fixture, their integer, boolean and categorical fields (categorical ids,
# token types, attention and legal-action masks, switch and move targets, error bits; table_gate.discrete_digest).
PINNED_OBSERVATION_DISCRETE_SHA256 = 'd7959726e8673e8991b1fd26a73c0b6ca49b0d9bff1430781dc3c8b04395182b'
# sha256 of the integer and boolean leaves of bundle A's observation tables (table_gate._digest), which the fixture's
# states were recorded under.
PINNED_TABLES_DISCRETE_SHA256 = '2d881f26273204c0f429395ca5b528213ff456fc236f4608e8c6eadd0fe7ed24'
# What the fixture's states contain (table_gate_world.coverage), as docs/table_gate.md states it.
# The committed leaf manifest's version and its leaves per family (gpu_engine/table_gate_manifest.json).
MANIFEST_VERSION = 1
MANIFEST_COUNTS = {'binding': 1, 'calculator': 129, 'observation': 175}
PINNED_COVERAGE = {'abilities': 46, 'abilities_shown': 2, 'decision_states': 124, 'evidence': {'ability_shown': 29, 'belief_conflicts': 0, 'belief_pin': 0, 'damage_dealt': 44, 'damage_taken': 50, 'excluded_abilities': 0, 'excluded_items': 35, 'item_removed': 4, 'item_shown': 49, 'law_conflict': 0, 'law_evidence': 64, 'law_stay_move': 55, 'move_revealed': 55, 'nonproc_item': 11, 'port_known': 0, 'visible_pin': 0}, 'features': {'charge': 0, 'encore': 0, 'fainted': 35, 'hp_at_most_half': 40, 'hp_at_most_quarter': 19, 'hp_at_most_third': 28, 'hp_below_max': 51, 'recharge': 0, 'spikes': 4, 'status': 22, 'substitute': 0, 'transformed': 0, 'weather': 0, 'wish': 1}, 'items': 8, 'items_shown': 3, 'moves': 76, 'moves_revealed': 52, 'source_species': 79, 'source_species_total': 220, 'species': 79, 'stored_rows': 64, 'weather_values': [0]}


# ------------------------------------------------------------------------------------------------ synthetic encodings

def _groups():
    return dict(observation=G.OBSERVATION_SCHEMA, calc=G.CALC_SCHEMA, outputs=G.OUTPUT_SCHEMA)


def _channel(group, name):
    if group == 'calc':
        return 'calc_features'
    if group == 'outputs':
        return name
    return next(c for c, fields in G.CHANNELS.items() if name in fields)


def synthetic(n=3, seed=0):
    """An encoding of n decision states that the 'complete' profile admits, with arbitrary contents."""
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
    return G.Encoded(np.zeros(n, np.int32), steps, np.zeros(n, np.int32), groups['observation'], groups['calc'],
                     groups['outputs'], dict(belief_tokens_known=0), dict(kind='fixture', states_from='s' * 64, params='p' * 64))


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


# ------------------------------------------------------------------------------------------------ advisory rules and the report

class RuleTests(unittest.TestCase):
    """The advisory classification (read from the source with the AST), the advisory closure and its cross-check, and
    the report check."""

    def admitted(self, check, *args, **kwargs):
        try:
            check(*args, **kwargs)
        except rule.Refused as refusal:
            self.fail(str(refusal))

    @classmethod
    def closure(cls):
        if not hasattr(cls, '_closure'):
            cls._closure = rule.static_closure()
        return cls._closure

    def test_every_belief_table_field_is_classified(self):
        schema = rule.schema_fields()
        self.assertEqual(len(schema), 41)
        self.admitted(rule.check_fields, schema, rule.BELIEF_FIELDS)
        self.admitted(rule.check_closure, self.closure())
        print('TABLE_GATE ' + json.dumps(dict(case='rule:counts', closure=len(self.closure()), **rule.counts()), sort_keys=True),
              file=sys.stderr, flush=True)

    def test_a_new_field_fails_closed(self):
        schema = rule.schema_fields() + ('new_lane_table',)
        with self.assertRaises(Exception) as caught:
            rule.check_fields(schema, rule.BELIEF_FIELDS)
        self.assertIn('unclassified belief-table field(s): new_lane_table', str(caught.exception))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'schema.py'
            path.write_text('class Tables:\n    first: object\n    # second: object (a comment is not a field)\n'
                            '    third: object = None\n')
            self.assertEqual(rule.schema_fields(folder, 'schema.py'), ('first', 'third'))

    def test_a_removed_classification_fails_closed(self):
        classes = {k: v for k, v in rule.BELIEF_FIELDS.items() if k != 'source_move_evidence'}
        with self.assertRaises(Exception) as caught:
            rule.check_fields(rule.schema_fields(), classes)
        self.assertIn('unclassified belief-table field(s): source_move_evidence', str(caught.exception))

    def test_a_contradicted_classification_is_refused(self):
        schema = rule.schema_fields()
        fold = {f for f, (c, _) in rule.BELIEF_FIELDS.items() if c == rule.FOLD}
        encoder = {f for f, (c, _) in rule.BELIEF_FIELDS.items() if c == rule.ENCODER_ONLY}
        self.admitted(rule.check_fields, schema, rule.BELIEF_FIELDS, fold_reads=fold, encoder_reads=encoder | fold)
        classes = dict(rule.BELIEF_FIELDS, source_move_evidence=(rule.ENCODER_ONLY, ''))
        with self.assertRaises(Exception) as caught:
            rule.check_fields(schema, classes, fold_reads=fold, encoder_reads=encoder)
        self.assertIn('source_move_evidence: classified encoder-only, measured fold-read', str(caught.exception))

    def test_the_closure_follows_nested_relative_and_submodule_imports(self):
        """A synthetic tree: imports nested in a function, relative imports one and two levels up, 'from P import name'
        resolving to the submodule P.name, parent packages; a comment, a string and an unimported file add nothing."""
        files = {
            'gpu_engine/__init__.py': '',
            'gpu_engine/entry.py': ('import numpy\nfrom .sub import deep\n# import gpu_engine.commented\n'
                                    'TEXT = "import gpu_engine.in_string"\n'
                                    'def later():\n    if True:\n        from . import nested\n    return nested\n'),
            'gpu_engine/nested.py': 'from pokezero.belief_like import NEVER\n',
            'gpu_engine/sub/__init__.py': '',
            'gpu_engine/sub/deep.py': 'from .. import parent_rel\nfrom ..pkg2 import thing\n',
            'gpu_engine/parent_rel.py': '',
            'gpu_engine/pkg2/__init__.py': '',
            'gpu_engine/pkg2/thing.py': 'class C:\n    def m(self):\n        import gpu_engine.method_nested\n',
            'gpu_engine/method_nested.py': '',
            'gpu_engine/commented.py': '', 'gpu_engine/in_string.py': '', 'gpu_engine/outside.py': '',
            'src/pokezero/__init__.py': '',
            'src/pokezero/belief_like.py': 'NEVER = frozenset({"protect"})\n',
        }
        with tempfile.TemporaryDirectory() as folder:
            for path, text in files.items():
                (Path(folder) / path).parent.mkdir(parents=True, exist_ok=True)
                (Path(folder) / path).write_text(text)
            closure = rule.static_closure(('gpu_engine/entry.py',), tree=rule._Tree(folder))
        self.assertEqual(set(closure), {
            'gpu_engine/entry.py', 'gpu_engine/__init__.py', 'gpu_engine/sub/__init__.py', 'gpu_engine/sub/deep.py',
            'gpu_engine/nested.py', 'gpu_engine/parent_rel.py', 'gpu_engine/pkg2/__init__.py', 'gpu_engine/pkg2/thing.py',
            'gpu_engine/method_nested.py', 'src/pokezero/__init__.py', 'src/pokezero/belief_like.py'})
        self.assertEqual(rule.chain(closure, 'src/pokezero/belief_like.py'),
                         ['gpu_engine/entry.py', 'gpu_engine/nested.py', 'src/pokezero/belief_like.py'])
        self.assertEqual(rule.chain(closure, 'gpu_engine/method_nested.py'),
                         ['gpu_engine/entry.py', 'gpu_engine/sub/deep.py', 'gpu_engine/pkg2/thing.py',
                          'gpu_engine/method_nested.py'])

    def test_a_package_shadowing_a_module_is_in_the_closure(self):
        """The import system prefers gpu_engine/action_history/__init__.py to gpu_engine/action_history.py (the review's
        case): the advisory closure holds both, and the cross-check refuses a measured import the closure lacks."""
        files = {
            'gpu_engine/__init__.py': '',
            'gpu_engine/entry.py': 'from gpu_engine.action_history import record_move\n',
            'gpu_engine/action_history.py': 'def record_move():\n    return 2\n',
            'gpu_engine/action_history/__init__.py': 'from gpu_engine.kind_three import record_move\n',
            'gpu_engine/kind_three.py': 'def record_move():\n    return 3\n',
        }
        with tempfile.TemporaryDirectory() as folder:
            for path, text in files.items():
                (Path(folder) / path).parent.mkdir(parents=True, exist_ok=True)
                (Path(folder) / path).write_text(text)
            closure = rule.static_closure(('gpu_engine/entry.py',), tree=rule._Tree(folder))
        self.assertEqual(set(closure), set(files))
        package = 'gpu_engine/action_history/__init__.py'
        self.assertEqual(rule.chain(closure, 'gpu_engine/kind_three.py'), ['gpu_engine/entry.py', package, 'gpu_engine/kind_three.py'])
        without = {p: v for p, v in self.closure().items()}
        self.admitted(rule.check_closure, without, imported={'gpu_engine/engine_device_law.py'})
        with self.assertRaises(rule.Refused) as caught:
            rule.check_closure(without, imported={package})
        self.assertIn(f'{package}: a measured run imports it, but it is not in the static closure', str(caught.exception))

    def test_the_advisory_closure_holds_the_pressure_constant(self):
        """src/pokezero/belief.py binds _NEVER_PRESSURED_POOL_MOVES at import time and gpu_engine/public_moves.py turns
        it into the fold-read field public_foe_targeted: the advisory closure (``gate --advise``) holds both, each with
        an importer chain from an entry module. Advisory: nothing reads it to decide anything."""
        closure = self.closure()
        self.assertEqual(rule.BELIEF_FIELDS['public_foe_targeted'][0], rule.FOLD)
        for path in ('src/pokezero/belief.py', 'gpu_engine/public_moves.py'):
            self.assertIn(path, closure)
            self.assertIn(rule.chain(closure, path)[0], rule.CLOSURE_ENTRIES)

    def test_the_cross_check_refuses_what_the_closure_misses(self):
        closure = self.closure()
        inside = 'gpu_engine/engine_device_law.py'
        self.admitted(rule.check_closure, closure, traced={inside, 'gpu_engine/table_gate_world.py'},
                      imported={inside, 'tests/test_table_gate.py'}, opened=set(rule.BUILD_DATA))
        cases = [
            (dict(traced={'gpu_engine/not_in_the_closure.py'}), 'gpu_engine/not_in_the_closure.py: a measured run executes it'),
            (dict(imported={'gpu_engine/not_in_the_closure.py'}), 'gpu_engine/not_in_the_closure.py: a measured run imports it'),
            (dict(opened=set(rule.BUILD_DATA) | {'src/pokezero/data/new_table.json'}),
             'src/pokezero/data/new_table.json: the build opens or runs it, but it is not listed'),
            (dict(opened=set(list(rule.BUILD_DATA)[1:])), 'listed as build data, but the build neither opens nor runs it'),
            (dict(data=dict(rule.BUILD_DATA, **{'gpu_engine/no_such.json': 'x'})), 'gpu_engine/no_such.json: listed build data, no such file'),
        ]
        for kwargs, message in cases:
            with self.assertRaises(rule.Refused, msg=message) as caught:
                rule.check_closure(closure, **kwargs)
            self.assertIn(message, str(caught.exception))

    def test_the_build_measurement_counts_only_files_opened(self):
        """An attempt to open a missing file or a folder (as the import system does with a path entry that is not a
        folder, e.g. a missing directory on PYTHONPATH) is not build data; a data file read is."""
        import os
        data, by_bytes = 'src/pokezero/data/gen3_generator_weights.json', 'src/pokezero/data/set_posterior_p1_contexts.json'
        with rule.watch_build() as seen:
            for attempt in (ROOT / 'gpu_engine' / 'no_such_table.json', ROOT / 'tests', ROOT / 'no_such_folder'):
                try:
                    open(attempt, 'rb').close()
                except OSError:
                    pass
            (ROOT / data).read_bytes()
            with open(os.fsencode(ROOT / by_bytes), 'rb'):     # a bytes path is seen like a str one
                pass
        self.assertEqual(rule.build_data(seen), {data, by_bytes})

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

    def test_the_manifest_is_versioned_and_classified_by_the_rule(self):
        from gpu_engine import table_gate_tables as tt
        manifest = tt.load_manifest()
        self.assertEqual(manifest['version'], MANIFEST_VERSION)
        self.assertEqual(manifest['counts'], MANIFEST_COUNTS)
        self.assertEqual({f: len(g) for f, g in manifest['leaves'].items()}, MANIFEST_COUNTS)
        for family, leaves in manifest['leaves'].items():
            for path, entry in leaves.items():
                self.assertEqual(entry['class'], rule.leaf_class(family, path), (family, path))
        fold = {p for p, e in manifest['leaves']['observation'].items() if e['class'] == rule.FOLD}
        self.assertIn('.belief.public_foe_targeted', fold)
        self.assertEqual({p.split('.')[2] for p in fold},
                         {f for f, (c, _) in rule.BELIEF_FIELDS.items() if c == rule.FOLD} - {'posterior'})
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

    def cli(self, *argv, build=None):
        """The command line through table_gate_world._entry, as a process would run it (the repository and leg 1's build
        patched): (exit code, printed text). An exception escaping the command is a result too, never an exit code."""
        import contextlib
        import io
        from unittest import mock
        from gpu_engine import table_gate_world

        def built(base_tree, head_tree, *, simulator_root):
            return self.leg1(base_tree, head_tree, simulator_root=simulator_root)
        with contextlib.redirect_stderr(io.StringIO()) as err, contextlib.redirect_stdout(io.StringIO()) as printed, \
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


# ------------------------------------------------------------------------------------------------ the stored fixture

@requires_showdown('the fixture is bound to the pinned generator\'s teams and tables')
class TableGateTests(World, unittest.TestCase):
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
        report = self.gate.compare(a, b, profile='complete' if full else 'encoder-only')
        _emit('fixture:' + name, report)
        return report

    # ------------------------------------------------------------------------------------------- the rule, measured

    def test_full_gate_rule_matches_the_measured_reads(self):
        """The measurements cross-check the advisory field classification, closure and data list; the gate reads none of
        it. Trace the engine step's initialisation and the encoder with the belief tables wrapped (attribute
        reads) and labelled (jaxpr data flow): the fields read must agree with the field classification. Every file the
        traces find, every Python file the table and game build runs and every first-party module it imports must be
        in the static closure (or be the gate's own); every data file or script the build opens or runs must be listed
        build data, and every listed one opened. The engine step itself
        is traced in tests/test_table_gate_full.py (minutes and several GB)."""
        measured = self.measure_reads(self.snap.states[1], self.snap.publics[1], step=False)
        built = self.measure_build()
        closure = rule.static_closure()
        traced = (measured['step_files'] | measured['encoder_files']
                  | {p for p in built['build'] | built['calculator'] if p.endswith('.py')})
        print('TABLE_GATE ' + json.dumps(dict(case='rule:measured', fold_at_initialisation=sorted(measured['fold']),
                                              encoder=sorted(measured['encoder']), seconds=measured['seconds'],
                                              closure=len(closure), traced=len(traced), imported=len(built['imported']),
                                              opened=sorted(built['opened'])), sort_keys=True),
              file=sys.stderr, flush=True)
        self.assertEqual(measured['state_outputs_on_tables'], dict(init=0))
        try:
            rule.check_fields(rule.schema_fields(), rule.BELIEF_FIELDS, fold_reads=measured['fold'],
                              encoder_reads=measured['encoder'], fold_complete=False)
            rule.check_closure(closure, traced=traced, imported=built['imported'], opened=built['opened'])
        except rule.Refused as refusal:
            self.fail(str(refusal))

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
