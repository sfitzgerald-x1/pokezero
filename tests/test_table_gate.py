"""The table byte-identity gate's nightly subset: the comparator, its profiles and the command line; the gate command and
its admission checks; the report check; and the encoder-only check over a stored fixture of recorded decision states.

tests/test_table_gate_full.py replays whole games through the public engine step, which a hosted runner cannot compile;
it also writes and checks this fixture (tests/fixtures/table_gate/states.npz): the engine states and public tracker
carries of the 32 corpus games (table_gate_world.CorpusWorld) at a few steps. Here the fixture is encoded without the engine step, so the tables
covered are the ones the encoder, the calculator and the actor read (the belief fold's tables are covered by the full
gate only). Bundle A comes from the unchanged production preparation (gpu_engine/table_gate_world.py).

Without a Showdown checkout (ComparatorTests, CommandLineTests, RuleTests, OriginTests, GateCommandTests):
- one flipped byte in every field the 'complete' profile admits is found in its channel, counted once and located;
  0.0 against -0.0 is a difference; a comparison of nothing is never identical; the digests the gate carries across
  runs cover integer, boolean and categorical bytes only (a float moved by one ulp leaves them unchanged);
- the command line's diagnose (a diagnostic: exit 4 or 5, never 0) refuses, through main(), absent arrays, a missing channel or field, a row count that
  differs from the state count, duplicate or malformed decision coordinates, zero states and headers that do not name
  the same states and actor parameters;
- the leaf manifest records every leaf's rank, dtype and whole shape, and nothing else; version 2 keeps version 1's 305
  leaves and adds the four Gen 3 held-item leaves by name, rank, dtype and shape, version 3 keeps version 2's 309 and
  adds the eleven W19, W22 and W24 leaves, and a dump missing one of them, carrying an extra leaf, or holding one of another
  dtype or shape refuses;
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
  and boolean leaves (the current identity, after Gen 3 wave 9; the wave-2 identity stays a literal, rebuilt from today's
  tables by removing the eleven version 3 leaves);
- the tables identity at the Gen 3 wave-1 closure stays a literal: the wave-2 tables, with the one move_class row wave 2
  changed set back to its literal wave-1 value and the posterior binding recomputed, hash to it; removing a changed
  leaf, leaving out either restoration step, or changing one element of a changed or an untouched leaf is caught;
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
# HISTORICAL: the identity at the Gen 3 wave-1 closure (commit a99c37495ed8df401b11d1c0c3711fcbe4a6b1fc). Kept literal
# and never overwritten; test_tables_predecessor_reconstruction_is_the_wave_1_identity rebuilds it from today's tables.
PINNED_TABLES_DISCRETE_SHA256 = '3f3ce8853866279a47c6f92afd6ad44381b174fb428424b70d7999988c46572d'
# HISTORICAL: the same digest after Gen 3 wave 2 (W05), as measured on x86_64 CPU. Wave 2 adds no leaf to these tables; it
# changes two rows of leaves that existed at the wave-1 closure (below). Today's tables without the version 3 leaves hash to it.
WAVE2_TABLES_DISCRETE_SHA256 = 'd49158ac9b2ffe165a71cf3ac94c607e626724c85d842c863d6459dfd62c307e'
# CURRENT, after Gen 3 wave 9 (W18, W22), as measured on x86_64 at the integrated head; test_fixture_is_the_pinned_games
# prints it as 'fixture:tables_discrete'. Re-measure it whenever an integer or boolean observation-table leaf changes.
CURRENT_TABLES_DISCRETE_SHA256 = '1306f2541f2f2d4fa49570870ff89a450b573c73b206364ad13207531647e1a5'
# The leaves W22 added (gpu_engine/items.py ItemTable; leaf manifest version 3). The posterior binding covers no item
# sub-table, so it does not move.
W22_ADDED_TABLE_LEAVES = ('.belief.law_strike.posterior.items.metal_powder',
                          '.belief.law_strike.posterior.items.ditto_species')
# The leaves wave 2 added to bundle A's observation tables, by the gate's path: none. The leaf manifest was unchanged
# between the wave-1 closure and wave 2 (version 2, 179 observation leaves).
W05_ADDED_TABLE_LEAVES = ()
# The leaves present at the wave-1 closure whose contents wave 2 changed, by the gate's path.
W05_MOVE_CLASS_LEAF = '.belief.law_strike.posterior.move_class'
W05_BINDING_LEAF = '.belief.law_strike.posterior.binding'
# move_class rows wave 2 changed: move -> (value at the wave-1 closure, current value). 64 = 1 << 6, the 'multi-hit'
# refusal bit (device_set_posterior.REASONS position 6): Bone Rush joined the multi-hit name list in wave 2, and its
# damage_moves.hits row (-1, the [2,5] sample) is not > 1, so the list alone sets the bit. Before wave 2 it had no class.
W05_MOVE_CLASS_ROWS = {'bonerush': (0, 64)}
# The posterior tables' binding (device_set_posterior.assemble): sha256 of json [schema, source hash, sorted names], then
# for each name in order json [name, shape, dtype] and the array's bytes, read as eight big-endian uint32 words. Its
# schema string and the exact names it binds (every direct array leaf of the posterior tables except the binding itself;
# the engine sub-tables items, combat, weather, absorption, variable, solar, explosion and pursuit are not bound).
POSTERIOR_SCHEMA = 'pokezero.device_set_posterior.v1'
POSTERIOR_PREFIX = '.belief.law_strike.posterior.'
POSTERIOR_BOUND_ARRAYS = ('ability', 'boost_den', 'boost_num', 'boost_type', 'count', 'damaging', 'engine_species',
                          'flail_ambiguous', 'flail_power', 'full_hp', 'hp_power', 'hp_type', 'item', 'level', 'move_class',
                          'move_key', 'moves', 'participant', 'physical', 'pinch_ambiguous', 'pinch_on', 'power', 'revenge',
                          'species_types', 'stats', 'type', 'type_den', 'type_num', 'valid')
# A leaf present at the wave-1 closure that wave 2 did not change and that the binding does not cover (the mutation
# control for the reconstruction), and one the binding covers.
UNCHANGED_TABLE_LEAF = '.species'
UNCHANGED_BOUND_LEAF = '.belief.law_strike.posterior.power'
# What the fixture's states contain (table_gate_world.coverage), as docs/table_gate.md states it.
# The committed leaf manifest's version and its leaves per family (gpu_engine/table_gate_manifest.json).
MANIFEST_VERSION = 3
MANIFEST_COUNTS = {'binding': 1, 'calculator': 129, 'observation': 190}
# Version 3's mapping from version 2: every version-2 leaf kept, and eleven W19, W22 and W24 leaves added.
MANIFEST_V2_COUNTS = {'binding': 1, 'calculator': 129, 'observation': 179}
MANIFEST_V3_ADDED = {
    '.belief.law_strike.posterior.items.i2_heal': dict(rank=1, dtype='int32', shape=[130]),
    '.belief.law_strike.posterior.items.i2_flavour': dict(rank=1, dtype='int32', shape=[130]),
    '.belief.law_strike.posterior.items.nature_minus': dict(rank=1, dtype='int32', shape=[26]),
    '.belief.law_strike.posterior.items.metal_powder': dict(rank=1, dtype='bool', shape=[130]),
    '.belief.law_strike.posterior.items.ditto_species': dict(rank=1, dtype='bool', shape=[421]),
    '.belief.law_strike.posterior.items.thief': dict(rank=1, dtype='bool', shape=[374]),
    '.belief.law_strike.posterior.items.covet': dict(rank=1, dtype='bool', shape=[374]),
    '.belief.law_strike.posterior.items.recycle': dict(rank=1, dtype='bool', shape=[374]),
    '.belief.law_strike.posterior.items.mail_allows': dict(rank=1, dtype='bool', shape=[374]),
    '.belief.law_strike.posterior.items.mail': dict(rank=1, dtype='bool', shape=[130]),
    '.belief.law_strike.posterior.items.consumed': dict(rank=1, dtype='bool', shape=[130]),
}
# Version 2's mapping from version 1 (docs/table_gate.md, "A layout change changes the manifest in its diff"): every
# version-1 leaf is kept unchanged (175 observation, 129 calculator, 1 binding: 305), and the Gen 3 batch R4 held-item
# table adds these four observation leaves (gpu_engine/items.py:33-37,91-92,103-106). None is on the 221-row source
# species axis: the [421] mask is indexed by engine species. The species axis keeps its 80 leaves; 27 leaves are rank 0.
MANIFEST_V1_COUNTS = {'binding': 1, 'calculator': 129, 'observation': 175}
MANIFEST_V2_ADDED = {
    '.belief.law_strike.posterior.items.boost_q12': dict(rank=1, dtype='int32', shape=[130]),
    '.belief.law_strike.posterior.items.deep_sea_scale': dict(rank=1, dtype='bool', shape=[130]),
    '.belief.law_strike.posterior.items.deep_sea_tooth': dict(rank=1, dtype='bool', shape=[130]),
    '.belief.law_strike.posterior.items.sea_species': dict(rank=1, dtype='bool', shape=[421]),
}
MANIFEST_SPECIES_AXIS_LEAVES = 80
MANIFEST_RANK0_LEAVES = 27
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
    """table_gate._byte_diff (the private, admission-free diff) on synthetic encodings (no engine, no tables)."""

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
                report = G._byte_diff(a, b, profile='complete')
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
        report = G._byte_diff(a, b, profile='complete')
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
        self.assertTrue(G._byte_diff(a, copy(a), profile='complete').identical)
        self.assertFalse(G.Report(0, {}, [], {}).identical)
        self.assertFalse(G.Report(3, dict(x=dict(bytes=0, differing_bytes=0, differing_states=0)), [], {}).identical)

    def test_encoder_only_profile_takes_the_observation_alone(self):
        a = synthetic(n=2)
        with self.assertRaises(Exception) as caught:
            G._byte_diff(a, copy(a), profile='encoder-only')
        self.assertIn('the profile takes no calculator channel', str(caught.exception))
        bare = copy(a, calc=None, outputs=None)
        report = G._byte_diff(bare, copy(bare), profile='encoder-only')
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
    """``python -m gpu_engine.table_gate_world diagnose`` through main(), on files written as the command writes them: it
    admits only what the 'complete' profile admits, and it is a diagnostic (exit 4 or 5, never 0)."""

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
        return main(['diagnose', self.write(a), self.write(b)])

    def refused(self, a, b, message):
        with self.assertRaises(Exception) as caught:
            self.compare(a, b)
        self.assertIn(message, str(caught.exception))

    def test_diagnose_measures_but_never_exits_0(self):
        """Probe 8 (raw compare exited 0): ``compare`` is gone; ``diagnose`` prints that it is a diagnostic first and
        exits 4 when identical and 5 on a difference, never 0, so no packet can read it as a pass."""
        import contextlib, io
        a = synthetic(n=3)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.assertEqual(self.compare(a, copy(a)), 4)
        self.assertEqual(out.getvalue().splitlines()[0], 'diagnostic, not a qualifying comparison')
        b = copy(a)
        b.outputs['value'][1] += 1
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(self.compare(a, b), 5)
        from gpu_engine.table_gate_world import _entry
        empty = copy(a, game=a.game[:0], step=a.step[:0], seat=a.seat[:0])
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(_entry(['diagnose', self.write(empty), self.write(empty)]), 2)
            with self.assertRaises(SystemExit) as gone:
                _entry(['compare', self.write(a), self.write(a)])
        self.assertEqual(gone.exception.code, 2)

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
            main(['diagnose', self.write(raw=raw), self.write(raw=raw)])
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

    def test_version_2_maps_version_1_entry_for_entry(self):
        """Version 2's mapping from version 1 (version 3's eleven leaves set aside): the four Gen 3 held-item leaves are added
        under .belief.law_strike.posterior.items, each by name at its exact rank, dtype and shape; every other leaf is a
        version-1 leaf (175 observation, 129 calculator, 1 binding: 305); none of the four is on the 221-row source species
        axis (the [421] mask is indexed by engine species), which keeps its 80 leaves; the rank-0 leaves stay 27; and the
        manifest's own mapping text names the four. The version-1 leaf list itself is not frozen in this file (no such
        fixture pattern here); the runner checks the retained 305 entry for entry against version 1 when it regenerates
        the manifest."""
        from gpu_engine import table_gate_tables as tt
        manifest = tt.load_manifest()
        observation = manifest['leaves']['observation']
        for path, entry in MANIFEST_V2_ADDED.items():
            self.assertIn(path, observation)
            self.assertEqual(observation[path], entry, path)
            self.assertNotIn(f'observation:{path}', manifest['species_axis']['leaves'])
            self.assertIn(path, manifest['mapping'])
        later = {**MANIFEST_V2_ADDED, **MANIFEST_V3_ADDED}
        retained = {f: {k: e for k, e in g.items() if not (f == 'observation' and k in later)}
                    for f, g in manifest['leaves'].items()}
        self.assertEqual({f: len(g) for f, g in retained.items()}, MANIFEST_V1_COUNTS)
        self.assertEqual(sum(len(g) for g in retained.values()), 305)
        self.assertEqual(sum(MANIFEST_V2_COUNTS.values()), 305 + len(MANIFEST_V2_ADDED))
        self.assertEqual(len(manifest['species_axis']['leaves']), MANIFEST_SPECIES_AXIS_LEAVES)
        self.assertTrue(all(key.partition(':')[2] not in MANIFEST_V2_ADDED for key in manifest['species_axis']['leaves']))
        self.assertEqual(sum(1 for g in manifest['leaves'].values() for e in g.values() if e['rank'] == 0),
                         MANIFEST_RANK0_LEAVES)
        # The neighbouring item leaves of version 1 keep their shapes (the namespace the four were added to).
        for path, shape in (('.belief.law_strike.posterior.items.type_boost', [130]),
                            ('.belief.law_strike.posterior.items.pinch_stat', [130]),
                            ('.belief.law_strike.posterior.items.ball_species', [421])):
            self.assertEqual(observation[path]['shape'], shape, path)

    def test_version_3_maps_version_2_entry_for_entry(self):
        """Version 3's mapping from version 2: the eleven W19, W22 and W24 leaves are added by name at their
        exact rank, dtype and shape, off the source species axis, and named in the mapping text; every other leaf is one
        of version 2's 309. The fields come from ItemTable itself, appended after version 2's."""
        from gpu_engine import table_gate_tables as tt
        from gpu_engine.items import ItemTable
        manifest = tt.load_manifest()
        observation = manifest['leaves']['observation']
        prefix = '.belief.law_strike.posterior.items.'
        for path, entry in MANIFEST_V3_ADDED.items():
            self.assertEqual(observation[path], entry, path)
            self.assertNotIn(f'observation:{path}', manifest['species_axis']['leaves'])
            self.assertIn(path, manifest['mapping'])
        self.assertEqual({p[len(prefix):] for p in observation if p.startswith(prefix)}, set(ItemTable._fields))
        self.assertEqual([prefix + f for f in ItemTable._fields[-len(MANIFEST_V3_ADDED):]], list(MANIFEST_V3_ADDED))
        self.assertEqual(tuple(MANIFEST_V3_ADDED)[3:5], W22_ADDED_TABLE_LEAVES)
        self.assertEqual({f: len(g) - (len(MANIFEST_V3_ADDED) if f == 'observation' else 0)
                          for f, g in manifest['leaves'].items()}, MANIFEST_V2_COUNTS)

    def test_a_dump_without_or_beyond_version_2_refuses(self):
        """Negative controls under version 3, on tables made from the manifest: a dump missing one of version 2's four added
        leaves, a dump carrying an extra leaf, an added leaf of another dtype and an added leaf of another shape each
        refuse, on either side; a dump without those four and one without version 3's eleven (version 2's leaf set) refuse
        too."""
        from gpu_engine import table_gate_tables as tt
        manifest = tt.load_manifest()
        good = synthetic_tables(manifest)
        tt.compare(good, {f: dict(g) for f, g in good.items()}, manifest=manifest)    # the control admits

        def copy():
            return {f: {k: v.copy() for k, v in g.items()} for f, g in good.items()}
        boost, sea = '.belief.law_strike.posterior.items.boost_q12', '.belief.law_strike.posterior.items.sea_species'
        missing = copy()
        del missing['observation'][sea]
        version1 = copy()
        for path in MANIFEST_V2_ADDED:
            del version1['observation'][path]
        version2 = copy()
        for path in MANIFEST_V3_ADDED:
            del version2['observation'][path]
        extra = copy()
        extra['observation']['.belief.law_strike.posterior.items.not_a_leaf'] = np.ones(130, bool)
        retyped = copy()
        retyped['observation'][boost] = retyped['observation'][boost].astype(np.int64)
        reshaped = copy()
        reshaped['observation'][sea] = reshaped['observation'][sea][:221]
        for name, bad, message in (
                ('missing', missing, f'observation: 1 manifest leaves missing ({sea})'),
                ('version 1', version1, 'observation: 4 manifest leaves missing'),
                ('version 2', version2, f'observation: {len(MANIFEST_V3_ADDED)} manifest leaves missing'),
                ('extra', extra, 'observation: 1 leaves not in the manifest'),
                ('retyped', retyped, f'{boost} is int64 of rank 1 [130], the manifest says int32'),
                ('reshaped', reshaped, f'observation:{sea} is [221], the manifest says [421]')):
            for side, pair in (('head', (good, bad)), ('base', (bad, good))):
                with self.subTest(name, side=side):
                    with self.assertRaises(tt.Refused) as caught:
                        tt.compare(*pair, manifest=manifest)
                    self.assertIn(f'{side}:', str(caught.exception))
                    self.assertIn(message, str(caught.exception))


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
        'gpu_engine/mechanics_pin.py': "ENGINE_MECHANICS_REVISION = '24c80eefdadc02bbcac1d3a3e69c9f89dad244f7'\n",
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
        self.assertEqual(stored['payload']['differing'], report['differing'])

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
        report = json.loads(json.dumps(out['envelope']))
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
        env = self._rewrap_payload(out['envelope'], lambda r: r['commits'].update(head=head + '0' * 24))
        with self.assertRaises(rule.Refused) as caught:
            rule.check_stored(env, repo=self.repo)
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
        self.assertEqual(out['modules'], ['gpu_engine', 'gpu_engine.table_gate_fixture', 'gpu_engine.table_gate_rule',
                                          'gpu_engine.table_gate_tables', 'gpu_engine.table_gate_world'])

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
        env = self._rewrap_payload(out['envelope'], lambda r: r['submodules']['head'].update({'third_party/sub': '1' * 40}))
        with self.assertRaises(rule.Refused) as caught:
            rule.check_stored(env, repo=self.repo)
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

    @staticmethod
    def _rewrap_payload(envelope, edit=None):
        env = json.loads(json.dumps(envelope))
        if edit is not None:
            edit(env['payload'])
        canonical = json.dumps(env['payload'], sort_keys=True, separators=(',', ':'), allow_nan=False)
        env['payload_sha256'] = hashlib.sha256(canonical.encode('utf-8')).hexdigest()
        return env

    def stored(self):
        self.write({'docs/notes.md': 'the change\n'})
        head = self.commit('docs')
        self.write({'docs/notes.md': 'another\n'})
        other = self.commit('another')
        out = self.gate(head)
        self.assertEqual(out['code'], 0, out.get('refused'))
        envelope = json.loads(json.dumps(out['envelope']))
        self.assertEqual(rule.check_stored(envelope, repo=self.repo), {s: out['report']['trees'][s] for s in rule.SIDES})
        return envelope, other

    def refused_stored(self, report):
        with self.assertRaises(rule.Refused) as caught:
            rule.check_stored(report, repo=self.repo)
        return str(caught.exception)

    def test_a_base_only_tree_mismatch_refuses(self):
        """A stored report whose base tree is not its base commit's (the head's is right) refuses, and so does one whose
        base commit is another commit."""
        envelope, other = self.stored()
        for edit in (lambda r: r['trees'].update(base=rule.tree_of(self.repo, other)), lambda r: r['commits'].update(base=other)):
            e = self._rewrap_payload(envelope, edit)
            message = self.refused_stored(e)
            self.assertIn('base: the stored report names the tree', message)
            self.assertNotIn('head:', message)

    def test_a_head_only_tree_mismatch_refuses(self):
        envelope, other = self.stored()
        for edit in (lambda r: r['trees'].update(head=rule.tree_of(self.repo, other)), lambda r: r['commits'].update(head=other)):
            e = self._rewrap_payload(envelope, edit)
            message = self.refused_stored(e)
            self.assertIn('head: the stored report names the tree', message)
            self.assertNotIn('base:', message)

    def test_a_stored_report_carries_its_folder_trees(self):
        """The report carries each side's top-level folder trees as git names them (what the corpus packet checks its
        copies against); a stored report whose folder tree differs from its commit's refuses."""
        envelope, _ = self.stored()
        report = envelope['payload']
        head = report['commits']['head']
        self.assertEqual(report['folder_trees']['head']['gpu_engine'], self.run_git('rev-parse', f'{head}:gpu_engine'))
        self.assertEqual(sorted(report['folder_trees']['base']), ['docs', 'gpu_engine', 'src', 'tests'])
        bad = self._rewrap_payload(envelope, lambda r: r['folder_trees']['head'].update(gpu_engine=r['folder_trees']['head']['src']))
        self.assertIn('head: the stored report\'s folder_trees', self.refused_stored(bad))

    def test_a_stored_report_is_checked_against_the_manifest_shapes(self):
        """check_stored validates every leaf's shape against the manifest's rank and dimensions, and its bytes against
        the manifest's dtype and shape: a stored report whose leaf has its dimensions swapped (the same bytes), another
        rank, or other dimensions with bytes and totals made to agree, refuses; so does an unknown field."""
        envelope, _ = self.stored()
        report = envelope['payload']
        two = next(p for p, e in self.manifest['leaves']['observation'].items()
                   if e['rank'] == 2 and e['shape'][0] != e['shape'][1])
        dims = self.manifest['leaves']['observation'][two]['shape']
        e = self._rewrap_payload(envelope, lambda r: r['shapes']['observation'].update({two: dims[::-1]}))
        self.assertIn(f'observation:{two}: shape {dims[::-1]}, the manifest says {dims}', self.refused_stored(e))
        e = self._rewrap_payload(envelope, lambda r: r['shapes']['observation'].update({two: dims + [1]}))
        self.assertIn(f'observation:{two}: shape {dims + [1]}, the manifest says rank 2', self.refused_stored(e))
        half = report['measured']['observation'][two] // 2
        def shrink(r):
            r['shapes']['observation'][two] = [dims[0], dims[1] // 2]
            r['measured']['observation'][two] = half
            r['bytes'] -= half
            r['families']['observation']['bytes'] -= half
        e = self._rewrap_payload(envelope, shrink)
        self.assertIn(f'observation:{two}: shape [{dims[0]}, {dims[1] // 2}], the manifest says {dims}', self.refused_stored(e))
        e = self._rewrap_payload(envelope, lambda r: r.update(decision=dict(code=0, full_gate_required=False)))
        self.assertIn("unknown ['decision']", self.refused_stored(e))

    def test_a_stored_report_refuses_redundant_fields_of_another_type(self):
        """The sixth review's case, on a stored DIFFERING report (the last entry of c.mv_priority changed): the differing
        leaf's base_shape [916.0] and the located example's differing_bytes true, together or each alone, refuse at the
        consumer (Python compares both equal to the integers they replace); the report as written checks."""
        self.write({'docs/notes.md': 'the change\n'})
        head = self.commit('docs')
        self.head_edit = lambda t: t['calculator']['c.mv_priority'].reshape(-1).view(np.uint8).__setitem__(-1, 0xff)
        out = self.gate(head)
        self.assertEqual(out['code'], 3, out.get('refused'))
        envelope = json.loads(json.dumps(out['envelope']))
        report = envelope['payload']
        rule.check_stored(envelope, repo=self.repo)
        self.assertEqual(([d['path'] for d in report['differing']], report['differing'][0]['base_shape'],
                          report['differences'][0]['entry'], report['differences'][0]['differing_bytes']),
                         (['c.mv_priority'], [916], [915], 1))
        edits = dict(shape=lambda r: r['differing'][0].update(base_shape=[916.0]),
                     count=lambda r: r['differences'][0].update(differing_bytes=True))
        for name, applied in (('both', ('shape', 'count')), ('shape', ('shape',)), ('count', ('count',))):
            with self.subTest(name):
                def apply_all(r):
                    for edit in applied:
                        edits[edit](r)
                e = self._rewrap_payload(envelope, apply_all)
                message = self.refused_stored(e)
                if 'shape' in applied:
                    self.assertIn('calculator:c.mv_priority: shapes [916.0] and [916]', message)
                if applied == ('count',):     # with both, the shape refusal is reported first
                    self.assertIn("a located example's differing bytes are not a count", message)

    def test_a_report_on_other_trees_refuses(self):
        envelope, _ = self.stored()
        bad = self._rewrap_payload(envelope, lambda r: r.update(trees=dict(base=r['trees']['head'], head=r['trees']['base'])))
        self.assertIn('the stored report names the tree', self.refused_stored(bad))

    def test_a_vacuous_report_refuses(self):
        """A stored {"differing": []} (the third review's file), null, a bare unenveloped report, and a vacuous payload
        inside an envelope each refuse at the consumer; the command line has no report input at all."""
        envelope, _ = self.stored()
        report = envelope['payload']
        vacuous_payload = dict(schema=rule.REPORT_SCHEMA, differing=[], commits=report['commits'], trees=report['trees'],
                               folder_trees=report['folder_trees'], submodules=report['submodules'])
        env_vacuous = self._rewrap_payload(envelope, lambda r: (r.clear(), r.update(vacuous_payload)))
        env_no_commits = self._rewrap_payload(envelope, lambda r: (r.clear(), r.update(schema=rule.REPORT_SCHEMA, differing=[])))
        for vacuous, message in (({'differing': []}, 'envelope'), (None, 'must be a JSON object'),
                                 (report, 'envelope'), (env_no_commits, 'names no commits'),
                                 (env_vacuous, 'not internally consistent')):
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
        from gpu_engine import table_gate_fixture as fixture
        with tempfile.TemporaryDirectory() as folder:
            prepared, calc, catalog = self.tt.build_production(self.root, folder)
        self.assertIs(type(prepared), fixture.RegressionPrepared)
        _, obs_tables = fixture.unwrap_regression_tables(prepared)
        oracle = dict(observation={jax.tree_util.keystr(p): (tuple(x.shape), str(x.dtype))
                                   for p, x in jax.tree_util.tree_leaves_with_path(obs_tables)},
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

    def test_the_five_attract_cells_are_terminal_with_no_seat_requested(self):
        """PR 3's attract_source loads neutral (-1) for this historical corpus. Its ATTRACT cells are exactly five, all in
        game row 27 (steps 80, 98, 118, 140 and 165), each terminal with neither seat requested and the opposing active at
        zero HP, so none of the 657 decisions carries an infatuation whose source the leaf would have to name."""
        arrays = _fixture_arrays()
        cells = []
        for k in range(len(arrays['steps'])):
            volatile = arrays[f'{k}/state.volatile'].astype(np.int64)
            for b, side, slot in np.argwhere((volatile & 128) != 0):
                cells.append((int(b), int(arrays['steps'][k]), int(side), int(slot), k))
        self.assertEqual(sorted({(b, step) for b, step, *_ in cells}), [(27, 80), (27, 98), (27, 118), (27, 140), (27, 165)])
        for b, step, side, slot, k in cells:
            with self.subTest(game=b, step=step):
                self.assertTrue(bool(arrays[f'{k}/state.done'][b]))
                self.assertFalse(bool(np.any(arrays['requested'][k][b])))
                foe = int(arrays[f'{k}/state.active'][b, 1 - side])
                self.assertEqual(int(arrays[f'{k}/state.hp'][b, 1 - side, foe]), 0)
                self.assertNotIn(f'{k}/state.attract_source', arrays)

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


# ------------------------------------------------------------------------------------------------ the tables identity

class ReconstructionRefused(AssertionError):
    """Today's observation tables are not the starting point the declared wave-2 delta was written against."""


def _move_id(name):
    """A move name as the engine vocabulary compares it: lower case, letters and digits only."""
    return ''.join(c for c in str(name).lower() if c.isalnum())


def _table_leaves(tree):
    """(paths, arrays, treedef) of a tables tree in the gate's own order: table_gate._iter_digest_leaves takes the host
    copy (jax.device_get), walks jax.tree_util.tree_leaves_with_path and hashes np.ascontiguousarray(np.asarray(leaf))."""
    import jax
    flat, treedef = jax.tree_util.tree_flatten_with_path(jax.device_get(tree))
    return ([jax.tree_util.keystr(p) for p, _ in flat], [np.ascontiguousarray(np.asarray(x)) for _, x in flat], treedef)


def _posterior_binding(paths, arrays, source_hash):
    """The posterior tables' binding recomputed from the bound arrays as they stand in ``arrays`` (the recipe spelled
    out above POSTERIOR_SCHEMA). Refuses unless the posterior's direct leaves are exactly the declared bound arrays and
    the binding."""
    direct = {p[len(POSTERIOR_PREFIX):] for p in paths
              if p.startswith(POSTERIOR_PREFIX) and '.' not in p[len(POSTERIOR_PREFIX):]}
    declared = set(POSTERIOR_BOUND_ARRAYS) | {'binding'}
    if direct != declared:
        raise ReconstructionRefused(f'posterior direct leaves differ from the declared ones: {sorted(direct ^ declared)}')
    at = dict(zip(paths, arrays))
    names = sorted(POSTERIOR_BOUND_ARRAYS)
    h = hashlib.sha256(json.dumps([POSTERIOR_SCHEMA, source_hash, names]).encode())
    for name in names:
        a = np.ascontiguousarray(at[POSTERIOR_PREFIX + name])
        h.update(json.dumps([name, a.shape, a.dtype.str]).encode())
        h.update(a.tobytes())
    return np.frombuffer(h.digest(), '>u4').astype(np.uint32)


def _wave_2_tables(paths, arrays):
    """Wave 2's observation tables as (paths, arrays), from today's: all eleven version 3 leaves removed. Refuses if one is
    missing."""
    missing = [p for p in MANIFEST_V3_ADDED if p not in paths]
    if missing:
        raise ReconstructionRefused(f'Version 3 leaves missing from the current tables: {missing}')
    kept = [(p, a) for p, a in zip(paths, arrays) if p not in MANIFEST_V3_ADDED]
    return [p for p, _ in kept], [a for _, a in kept]


def _wave_1_tables(paths, arrays, *, moves, source_hash):
    """The observation tables of the wave-1 closure, rebuilt from wave 2's (paths, arrays): the leaves wave 2 added
    removed (W05_ADDED_TABLE_LEAVES, none today), each declared move_class row set back to its literal wave-1 value
    (W05_MOVE_CLASS_ROWS), and the binding recomputed over the restored arrays. Returns (paths, arrays) in the gate's
    order. Refuses unless today's tables are exactly the declared starting point: every added leaf present, the binding
    equal to its own arrays' recomputation, the move vocabulary as long as move_class, and each declared row holding its
    declared current value."""
    missing = [p for p in W05_ADDED_TABLE_LEAVES if p not in paths]
    if missing:
        raise ReconstructionRefused(f'wave-2 leaves missing from the current tables: {missing}')
    at = dict(zip(paths, arrays))
    binding = at[W05_BINDING_LEAF]
    if binding.dtype != np.uint32 or binding.tobytes() != _posterior_binding(paths, arrays, source_hash).tobytes():
        raise ReconstructionRefused('the current posterior binding is not the binding of its own arrays')
    move_class = np.array(at[W05_MOVE_CLASS_LEAF], copy=True)
    if move_class.shape != (len(moves),):
        raise ReconstructionRefused(f'move_class {move_class.shape} does not match {len(moves)} vocabulary moves')
    names = [_move_id(n) for n in moves]
    for move, (before, now) in W05_MOVE_CLASS_ROWS.items():
        rows = [i for i, n in enumerate(names) if n == move]
        if len(rows) != 1:
            raise ReconstructionRefused(f'{move}: {len(rows)} rows in the move vocabulary, expected one')
        if int(move_class[rows[0]]) != now:
            raise ReconstructionRefused(f'{move}: move_class row {rows[0]} is {int(move_class[rows[0]])}, declared {now}')
        move_class[rows[0]] = before
    kept = [(p, move_class if p == W05_MOVE_CLASS_LEAF else a) for p, a in zip(paths, arrays)
            if p not in W05_ADDED_TABLE_LEAVES]
    kept_paths, kept_arrays = [p for p, _ in kept], [a for _, a in kept]
    restored_binding = _posterior_binding(kept_paths, kept_arrays, source_hash)
    return kept_paths, [restored_binding if p == W05_BINDING_LEAF else a for p, a in zip(kept_paths, kept_arrays)]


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
        report = self.gate._byte_diff(a, b, profile='complete' if full else 'encoder-only')   # in-process test aid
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
        self.assertEqual(self.wave_1_tables_digest(), PINNED_TABLES_DISCRETE_SHA256)   # the historical identity, rebuilt
        encoded = self.encoded('a', self.bundle_a, full=False)
        self.assertGreaterEqual(encoded.states, 60)
        rows = {hashlib.sha256(encoded.observation['numeric_features'][n].tobytes()
                               + encoded.observation['categorical_ids'][n].tobytes()).hexdigest() for n in range(encoded.states)}
        self.assertGreaterEqual(len(rows), int(0.9 * encoded.states))
        self.assertGreater(encoded.census['belief_tokens_known'], 0)
        measured = coverage(self.snap, self)
        print('TABLE_GATE ' + json.dumps(dict(case='fixture:coverage', **measured), sort_keys=True), file=sys.stderr, flush=True)
        self.assertEqual(measured, PINNED_COVERAGE)
        # Last, so an unmeasured identity hides none of the checks above.
        if CURRENT_TABLES_DISCRETE_SHA256 is None:
            self.fail(f'REFERENCE NEEDED: CURRENT_TABLES_DISCRETE_SHA256 is not installed; {platform.machine()} gives {tables}')
        self.assertEqual(tables, CURRENT_TABLES_DISCRETE_SHA256)

    # ------------------------------------------------------------------------------------------- the tables identity

    def test_the_version_3_leaves_are_the_only_change_since_wave_2(self):
        """Removing all eleven W19, W22 and W24 leaves restores the wave-2 digest. Keeping any one changes it."""
        paths, arrays, _ = _table_leaves(self.bundle_a.observation)
        self.assertEqual(len(paths), MANIFEST_COUNTS['observation'])
        # The gate's digest is a path-free stream on this tree: the bare leaf list hashes as the tree does.
        self.assertEqual(self.gate._digest(arrays), self.gate._digest(self.bundle_a.observation))
        at = dict(zip(paths, arrays))
        vocabulary = self.metadata['vocabulary']
        for path, kind, name in zip(W22_ADDED_TABLE_LEAVES, ('items', 'species'), ('metalpowder', 'ditto')):
            self.assertEqual(np.flatnonzero(at[path]).tolist(), [list(vocabulary[kind]).index(name)], path)
        kept_paths, kept = _wave_2_tables(paths, arrays)
        self.assertEqual(len(kept_paths), MANIFEST_V2_COUNTS['observation'])
        self.assertEqual(self.gate._digest(kept), WAVE2_TABLES_DISCRETE_SHA256)
        self.assertNotEqual(self.gate._digest(arrays), WAVE2_TABLES_DISCRETE_SHA256)
        for path in MANIFEST_V3_ADDED:
            with self.subTest(kept=path):
                partly = [a for p, a in zip(paths, arrays) if p == path or p not in MANIFEST_V3_ADDED]
                self.assertNotEqual(self.gate._digest(partly), WAVE2_TABLES_DISCRETE_SHA256)
        with self.assertRaises(ReconstructionRefused):
            _wave_2_tables(kept_paths, kept)

    def tables_inputs(self):
        """The wave-2 observation tables (bundle A's without the version 3 leaves) as (paths, arrays) in the gate's order, the
        world's move vocabulary and the posterior's source hash (the catalog's source tables, which the law-3 strike
        tables are bound to)."""
        paths, arrays, _ = _table_leaves(self.bundle_a.observation)
        paths, arrays = _wave_2_tables(paths, arrays)
        moves = [str(n) for n in self.metadata['vocabulary']['moves']]
        return paths, arrays, moves, self.catalog.source.source_hash

    def wave_1_tables_digest(self):
        paths, arrays, moves, source_hash = self.tables_inputs()
        _, restored = _wave_1_tables(paths, arrays, moves=moves, source_hash=source_hash)
        return self.gate._digest(restored)

    def test_tables_predecessor_reconstruction_is_the_wave_1_identity(self):
        """Gen 3 wave 2, exact predecessor reconstruction. The wave-2 observation tables (today's without the version 3 leaves)
        carry no leaf wave 2 added (179 leaves) and hash to the wave-2 identity. Rebuilt as the wave-1 closure's, they hash to the
        historical identity, by the gate's own digest in the gate's own order: the wave-2 leaves removed (none), Bone
        Rush's move_class row set back to its literal wave-1 value, and the posterior binding recomputed over the
        restored arrays. The recomputation first reproduces today's binding exactly. The rebuilt tables differ from
        today's in exactly that row and the binding."""
        paths, arrays, moves, source_hash = self.tables_inputs()
        self.assertEqual(len(paths), MANIFEST_V2_COUNTS['observation'])
        self.assertEqual(len(set(paths)), len(paths))
        self.assertEqual([p for p in W05_ADDED_TABLE_LEAVES if p not in paths], [])
        self.assertEqual(self.gate._digest(arrays), WAVE2_TABLES_DISCRETE_SHA256)
        self.assertEqual(_posterior_binding(paths, arrays, source_hash).tobytes(),
                         arrays[paths.index(W05_BINDING_LEAF)].tobytes())
        restored_paths, restored = _wave_1_tables(paths, arrays, moves=moves, source_hash=source_hash)
        self.assertEqual(restored_paths, [p for p in paths if p not in W05_ADDED_TABLE_LEAVES])
        found = self.gate._digest(restored)
        index = {m: [i for i, n in enumerate(moves) if _move_id(n) == m] for m in W05_MOVE_CLASS_ROWS}
        print('TABLE_GATE ' + json.dumps(dict(case='fixture:tables_reconstruction', current=self.gate._digest(arrays),
                                              reconstructed=found, rows=index,
                                              binding=restored[restored_paths.index(W05_BINDING_LEAF)].tolist())),
              file=sys.stderr, flush=True)
        self.assertEqual(found, PINNED_TABLES_DISCRETE_SHA256)
        today = dict(zip(paths, arrays))
        changed = [p for p, a in zip(restored_paths, restored)
                   if (a.shape, a.dtype.str, a.tobytes()) != (today[p].shape, today[p].dtype.str, today[p].tobytes())]
        self.assertEqual(sorted(changed), sorted([W05_MOVE_CLASS_LEAF, W05_BINDING_LEAF]))
        before = restored[restored_paths.index(W05_MOVE_CLASS_LEAF)]
        after = today[W05_MOVE_CLASS_LEAF]
        self.assertEqual(np.flatnonzero(before != after).tolist(), sorted(i for rows in index.values() for i in rows))
        for move, (old, new) in W05_MOVE_CLASS_ROWS.items():
            self.assertEqual((int(before[index[move][0]]), int(after[index[move][0]])), (old, new), move)

    def test_tables_omission_negatives(self):
        """Gen 3 wave 2, omission negatives. Today's tables with any one leaf wave 2 added (none) or changed removed
        hash to neither identity. The reconstruction with its row restoration left out, or with its binding
        recomputation left out, does not give the historical identity (nor the current one)."""
        paths, arrays, moves, source_hash = self.tables_inputs()
        self.assertEqual(self.gate._digest(arrays), WAVE2_TABLES_DISCRETE_SHA256)
        targets = W05_ADDED_TABLE_LEAVES + (W05_MOVE_CLASS_LEAF, W05_BINDING_LEAF)
        for path in targets:
            with self.subTest(omitted=path):
                rest = [a for p, a in zip(paths, arrays) if p != path]
                self.assertEqual(len(rest), len(arrays) - 1)
                found = self.gate._digest(rest)
                self.assertNotEqual(found, WAVE2_TABLES_DISCRETE_SHA256)
                self.assertNotEqual(found, PINNED_TABLES_DISCRETE_SHA256)
        restored_paths, restored = _wave_1_tables(paths, arrays, moves=moves, source_hash=source_hash)
        today = dict(zip(paths, arrays))
        no_row = [today[p] if p == W05_MOVE_CLASS_LEAF else a for p, a in zip(restored_paths, restored)]
        no_binding = [today[p] if p == W05_BINDING_LEAF else a for p, a in zip(restored_paths, restored)]
        for name, leaves in (('row restoration', no_row), ('binding recomputation', no_binding)):
            with self.subTest(left_out=name):
                found = self.gate._digest(leaves)
                self.assertNotEqual(found, PINNED_TABLES_DISCRETE_SHA256)
                self.assertNotEqual(found, WAVE2_TABLES_DISCRETE_SHA256)

    def test_tables_mutation_negatives(self):
        """Gen 3 wave 2, mutation negatives. One changed element of each leaf wave 2 added (none) or changed moves the
        current digest; the reconstruction drops a changed added leaf (its digest stays put) and refuses tables whose
        changed row or binding was altered (they are no longer its declared starting point).
        One changed element of a wave-1 leaf wave 2 did not touch (.species) moves both the current digest and the
        reconstruction's; one in a wave-1 leaf the binding covers (the posterior's power) moves the current digest and
        makes the reconstruction refuse."""
        paths, arrays, moves, source_hash = self.tables_inputs()
        current = self.gate._digest(arrays)
        self.assertEqual(current, WAVE2_TABLES_DISCRETE_SHA256)
        _, restored = _wave_1_tables(paths, arrays, moves=moves, source_hash=source_hash)
        historical = self.gate._digest(restored)

        def mutated(path, element=0):
            out = [np.array(a, copy=True) if p == path else a for p, a in zip(paths, arrays)]
            leaf = out[paths.index(path)]
            leaf.reshape(-1).view(np.uint8)[element * leaf.itemsize] ^= 1
            return out
        for path in W05_ADDED_TABLE_LEAVES:   # an added leaf: the current digest moves; the reconstruction drops it
            with self.subTest(changed=path):
                changed = mutated(path)
                self.assertNotEqual(self.gate._digest(changed), current)
                _, dropped = _wave_1_tables(paths, changed, moves=moves, source_hash=source_hash)
                self.assertEqual(self.gate._digest(dropped), historical)
        rows = [i for i, n in enumerate(moves) if _move_id(n) in W05_MOVE_CLASS_ROWS]
        self.assertEqual(len(rows), len(W05_MOVE_CLASS_ROWS))
        cases = [(W05_MOVE_CLASS_LEAF, r) for r in rows] + [(W05_BINDING_LEAF, 0)]
        for path, element in cases:   # a changed wave-1 leaf: the current digest moves; the reconstruction refuses
            with self.subTest(changed=path, element=element):
                changed = mutated(path, element)
                self.assertNotEqual(self.gate._digest(changed), current)
                with self.assertRaises(ReconstructionRefused):
                    _wave_1_tables(paths, changed, moves=moves, source_hash=source_hash)
        changed = mutated(UNCHANGED_TABLE_LEAF)
        self.assertNotEqual(self.gate._digest(changed), current)
        _, moved = _wave_1_tables(paths, changed, moves=moves, source_hash=source_hash)
        self.assertNotEqual(self.gate._digest(moved), historical)
        changed = mutated(UNCHANGED_BOUND_LEAF)
        self.assertNotEqual(self.gate._digest(changed), current)
        with self.assertRaises(ReconstructionRefused):
            _wave_1_tables(paths, changed, moves=moves, source_hash=source_hash)

    def test_oracles_direct_encoder_calculator_actor_and_pinned_digest(self):
        """The production encoder, calculator (v5_model.calc_features) and actor (v5_model.forward) called directly on
        the stored states, compiled here and not through the gate's programs, equal the gate's rows byte for byte, float
        fields included (in-process, both sides in this job); the calculator and actor run on every decision state in the
        gate's 16-row batches. The pinned digest covers the encoder's integer, boolean and categorical fields only."""
        import jax
        import jax.numpy as j
        from pokezero import v5_calc_model as cm
        from gpu_engine import benchmark_device_selfplay as sampling, engine_device_observation as encoder
        from gpu_engine import engine_device_trackers as trackers, table_gate_fixture as fixture, transition, v5_model
        self.assertIs(type(self.prepared), fixture.RegressionPrepared)
        table, tables = fixture.unwrap_regression_tables(self.prepared)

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


# ------------------------------------------------------------------------------------------------ the supervised job

from gpu_engine import table_gate_job as J   # noqa: E402

# Values spelled out here, independently of the module (rule: the expected value is constructed independently).
JOB_CACHE = '/job/compile-cache'
XLA_CACHES = 'xla_gpu_per_fusion_autotune_cache_dir'
FLAGS = '--xla_cpu_parallel_codegen_split_count=1'
RUNTIME = dict(python='CPython 3.13.0', jax='0.12.0', jaxlib='0.12.0', numpy='2.5.4', platform='linux x86_64',
               cpu='a cpu model', backend='cpu', device_kind='cpu', device_count=1, device_uuid='absent',
               visible_devices='', jax_visible_devices='all', default_device='none', matmul_precision='default',
               x64=False, default_prng='default', xla_flags=FLAGS, tf32_override='0', cublas_workspace_config=':4096:8',
               driver='absent', cuda_driver_api='absent', cuda_runtime='absent', cublas='absent', cudnn='absent',
               cuda_plugin='absent', cuda_compiler='absent', cache_enabled=True, compile_cache=JOB_CACHE,
               cache_min_compile_secs='0.0', cache_min_entry_bytes=-1, xla_caches=XLA_CACHES)
ENVIRONMENT = tuple(sorted(dict(
    JAX_ENABLE_COMPILATION_CACHE='true', JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS='0',
    JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES='-1', JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES=XLA_CACHES,
    JAX_COMPILATION_CACHE_DIR=JOB_CACHE, XLA_FLAGS=FLAGS, NVIDIA_TF32_OVERRIDE='0', CUBLAS_WORKSPACE_CONFIG=':4096:8',
    CUDA_VISIBLE_DEVICES='', JAX_PLATFORMS='cpu', PYTHONDONTWRITEBYTECODE='1', PATH='/usr/bin').items()))
BASE_TREE, HEAD_TREE, GATE, RECORDING_FILE, RECORDING = 'b' * 64, 'c' * 64, 'e' * 64, 'f' * 64, 'a' * 64
NONCE = '0123456789abcdef' * 2
ROLES = ('base', 'head-1', 'head-2')
MODULES = ('1' * 64, '2' * 64)
KEYS = ('jit_step-' + '3' * 64, 'jit_observe-' + '4' * 64)     # persistent-cache keys as JAX forms them
COMPILES = {'base': ((KEYS[0], MODULES[0], 'miss'), (KEYS[1], MODULES[1], 'miss')),
            'head-1': ((KEYS[0], MODULES[0], 'hit'), (KEYS[1], MODULES[1], 'hit')),
            'head-2': ((KEYS[0], MODULES[0], 'hit'), (KEYS[1], MODULES[1], 'hit'))}
SEATS = np.asarray([0, 1, 0], np.int32)


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _stored(path):
    """The canonical corpus pin's digest of a stored file, spelled out here: every array in name order."""
    h = hashlib.sha256()
    with np.load(path, allow_pickle=False) as data:
        for name in sorted(data.files):
            a = np.ascontiguousarray(data[name])
            h.update(f'{name}|{a.shape}|{a.dtype.str}|'.encode() + a.tobytes())
    return h.hexdigest()


def _coordinates(game, step, seat):
    rows = np.stack([np.asarray(step), np.asarray(game), np.asarray(seat)], 1).astype('<i8')
    return hashlib.sha256(rows.tobytes()).hexdigest()


def job_encoding(seed=0, kind='replay', states_from=RECORDING):
    """A synthetic encoding of the job's recording: three decision states at steps 0, 1 and 2 of game 0."""
    e = synthetic(n=3, seed=seed)
    return copy(e, seat=SEATS.copy(), header=dict(kind=kind, states_from=states_from, params='p' * 64))


class JobCase(unittest.TestCase):
    """A job written as the supervisor writes it, on synthetic encodings: three tagged files and a manifest naming
    them."""

    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.k = 0

    def save(self, encoded, tag=None, name=None):
        self.k += 1
        path = Path(self.folder.name) / (name or f'{self.k}.npz')
        G.save_encoded(path, encoded, tag=tag)
        return str(path)

    def child_fields(self, index, role, path, tag, **changes):
        launched = 10 ** 18 + index * 10 ** 9
        fields = dict(role=role, pid=4000 + index, launched_ns=launched, exited_ns=launched + 5 * 10 ** 8, exit_code=0,
                      tree=BASE_TREE if role == 'base' else HEAD_TREE, gate=GATE, tag=tag, gpu_uuid='absent',
                      visible_devices='', runtime=J.runtime(**RUNTIME), compiles=COMPILES[role], recording=RECORDING,
                      cache_before=[0, 2, 2][index], cache_after=2, encoding=_sha(path))
        fields.update(changes)
        return fields

    def job(self, base=None, head1=None, head2=None, *, children=None, **changes):
        """(manifest, files): base, head-1 and head-2 saved with their tags (default: one encoding for all three), the
        manifest built through the constructors with the files' digests; ``children`` maps a role to field changes."""
        a = job_encoding()
        encodings = dict(zip(ROLES, (base or a, head1 or a, head2 or head1 or a)))
        tags = {role: f'{i + 1:x}' * 32 for i, role in enumerate(ROLES)}
        files = {role: self.save(e, tags[role]) for role, e in encodings.items()}
        files['recording'] = self.recording()
        kids = tuple(J.child(**self.child_fields(i, role, files[role], tags[role], **(children or {}).get(role, {})))
                     for i, role in enumerate(ROLES))
        fields = dict(schema='pokezero.table_gate.manifest.v1', nonce=NONCE, mode='replay', evidence='cpu-replay',
                      image='absent', base_tree=BASE_TREE, head_tree=HEAD_TREE, gate=GATE,
                      recording_file=_sha(files['recording']),
                      recording_digest=RECORDING, decisions=3, coordinates=_coordinates(a.game, a.step, a.seat),
                      environment=ENVIRONMENT, cache=J.cache(path=JOB_CACHE, empty_at_start=True, entries_at_end=2),
                      children=kids)
        fields.update(changes)
        return J.manifest(**fields), files

    def recording(self, requested=None, logical=RECORDING):
        """A recording file as ``table_gate.save_recording`` lays one out (decision masks and its metadata)."""
        self.k += 1
        path = Path(self.folder.name) / f'recording-{self.k}.npz'
        meta = np.frombuffer(json.dumps(dict(recording_sha256=logical)).encode(), np.uint8)
        with open(path, 'xb') as stream:
            np.savez(stream, requested=np.asarray(REQUESTED if requested is None else requested, bool), meta=meta)
        return str(path)

    def refuses(self, message, call, *args, **kwargs):
        with self.assertRaises(J.Refused) as caught:
            call(*args, **kwargs)
        self.assertIs(type(caught.exception), J.Refused)
        self.assertIn(message, str(caught.exception))
        return caught.exception

    def replaced(self, m, role, **changes):
        """The manifest with one child's fields changed, rebuilt through the constructors."""
        kids = tuple(J.child(**dict(c._asdict(), **(changes if c.role == role else {}))) for c in m.children)
        return J.manifest(**dict(m._asdict(), children=kids))

    def rewrite(self, path, encoded, tag):
        Path(path).unlink()
        G.save_encoded(path, encoded, tag=tag)


class VerdictTests(JobCase):
    """table_gate_job.verdict, the only qualifying comparison, and check_receipt, on jobs written as the supervisor
    writes them; the reviewer's substitution probes and the one-interpreter probe, each a named test."""

    def test_a_job_gives_its_verdict_and_a_receipt_bound_to_its_manifest_and_files(self):
        m, files = self.job()
        report, receipt = J.verdict(m, files)
        self.assertTrue(report.identical)
        self.assertIs(type(receipt), J.Receipt)
        self.assertEqual((receipt.verdict, receipt.differing_bytes), ('identical', 0))
        self.assertEqual((receipt.evidence, receipt.qualifying, receipt.cache_reuse, receipt.head_2_cache_hits),
                         ('cpu-replay', False, 'shown', 2))
        self.assertEqual(receipt.manifest, hashlib.sha256(J.manifest_json(m).encode()).hexdigest())
        self.assertEqual((receipt.base, receipt.head_1, receipt.head_2), tuple(_sha(files[r]) for r in ROLES))
        self.assertEqual(receipt.bytes_compared, report.bytes_compared)
        self.assertEqual(receipt.self_bytes_compared, report.bytes_compared)
        self.assertIs(J.check_receipt(receipt, m, files), receipt)
        other = job_encoding()
        other.outputs['value'][1] += 1
        m, files = self.job(base=other)
        report, receipt = J.verdict(m, files)
        self.assertEqual(receipt.verdict, 'different')
        self.assertGreater(receipt.differing_bytes, 0)
        J.check_receipt(receipt, m, files)

    def test_only_gpu_replay_evidence_qualifies(self):
        m, files = self.job()
        self.assertFalse(J.verdict(m, files)[1].qualifying)
        self.refuses('is not the class of this job', J.manifest, **dict(m._asdict(), evidence='gpu-replay'))
        self.refuses('is not the class of this job', J.manifest, **dict(m._asdict(), evidence='cpu-fixture'))
        _, receipt = J.verdict(m, files)
        self.refuses('only gpu-replay qualifies', J.receipt, **dict(receipt._asdict(), qualifying=True))

    def test_the_verdict_requires_exactly_the_recording_and_the_three_files(self):
        m, files = self.job()
        for bad in ({k: v for k, v in files.items() if k != 'head-2'}, dict(files, extra=files['base']),
                    list(files.values()), dict(files, base=Path(files['base'])), dict(files, base='')):
            self.refuses('files:', J.verdict, m, bad)

    def test_r1_a_file_that_is_not_the_recorded_encoding_refuses(self):
        m, files = self.job()
        other = self.save(job_encoding(seed=5), m.children[0].tag)
        for role in ROLES:
            self.refuses(f'{role}: the file is not the encoding the supervisor recorded', J.verdict, m,
                         dict(files, **{role: other}))

    def test_r1_a_file_without_its_roles_tag_refuses(self):
        m, files = self.job()
        untagged = self.save(job_encoding())
        m2 = self.replaced(m, 'head-2', encoding=_sha(untagged))
        self.refuses("head-2: the file does not carry this role's per-launch tag", J.verdict, m2,
                     dict(files, **{'head-2': untagged}))
        other = self.save(job_encoding(), m.children[1].tag)          # head-1's tag in head-2's file
        m3 = self.replaced(m, 'head-2', encoding=_sha(other))
        self.refuses("head-2: the file does not carry this role's per-launch tag", J.verdict, m3,
                     dict(files, **{'head-2': other}))

    def test_r1_head_files_swapped_refuse(self):
        """Byte-identical encodings differ in their tags, so head-1 and head-2 cannot be swapped or duplicated."""
        m, files = self.job()
        self.refuses('head-1: the file is not', J.verdict, m, dict(files, **{'head-1': files['head-2'], 'head-2': files['head-1']}))
        self.refuses('head-2: the file is not', J.verdict, m, dict(files, **{'head-2': files['head-1']}))

    def test_r1_a_recording_altered_under_its_retained_digest_refuses(self):
        m, files = self.job()
        self.refuses('recording: the file is not the recording the supervisor measured', J.verdict, m,
                     dict(files, recording=self.recording(requested=[[[True, False]], [[False, True]], [[False, True]]])))
        Path(files['recording']).write_bytes(Path(files['recording']).read_bytes() + b'\0')   # content under the retained digest
        self.refuses('recording: the file is not the recording the supervisor measured', J.verdict, m, files)

    def test_r3_the_recording_is_recomputed_from_its_bytes(self):
        """Rule 8: the manifest's decision count, coordinates and (replay) logical digest are claims; the verdict
        recomputes them from the recording it is given."""
        for label, path in (('other masks', self.recording(requested=[[[True, True]], [[False, True]], [[True, False]]])),
                            ('another logical digest', self.recording(logical='9' * 64))):
            with self.subTest(label):
                m, files = self.job()
                m = J.manifest(**dict(m._asdict(), recording_file=_sha(path)))
                self.refuses('recording: its decisions, coordinates or logical digest', J.verdict, m,
                             dict(files, recording=path))

    def test_r3_every_child_must_have_recomputed_the_recordings_logical_digest(self):
        """The logical digest is a recorded measurement of each child, not an assumption about what its load did."""
        for role in ROLES:
            with self.subTest(role=role, case='absent'):
                m, files = self.job(children={role: dict(recording='absent')})
                self.refuses(f"{role}: did not recompute the recording's logical digest", J.verdict, m, files)
            with self.subTest(role=role, case='another'):
                m, files = self.job(children={role: dict(recording='9' * 64)})
                self.refuses(f'{role}: recomputed another logical digest', J.verdict, m, files)
        self.refuses('recording: not a sha256', self.job, children={'base': dict(recording='A' * 64)})

    def test_r2_a_child_on_another_tree_or_gate_refuses(self):
        m, files = self.job()
        self.refuses('base: not launched on the tree', J.verdict, self.replaced(m, 'base', tree=HEAD_TREE), files)
        self.refuses('head-2: not launched on the tree', J.verdict, self.replaced(m, 'head-2', tree=BASE_TREE), files)
        swapped = J.manifest(**dict(m._asdict(), base_tree=HEAD_TREE, head_tree=BASE_TREE))
        self.refuses('base: not launched on the tree', J.verdict, swapped, files)
        self.refuses("head-1: not launched with the job's gate implementation", J.verdict,
                     self.replaced(m, 'head-1', gate='9' * 64), files)

    def test_equal_base_and_head_trees_are_admitted(self):
        m, files = self.job(children={'base': dict(tree=HEAD_TREE)}, base_tree=HEAD_TREE)
        self.assertTrue(J.verdict(m, files)[0].identical)

    def test_r3_every_encoding_must_be_of_the_measured_recording(self):
        """Three identically truncated, relabelled or reordered encodings cannot pass: each is checked against the
        recording the supervisor measured (kind, logical digest, decision count, ordered coordinates)."""
        a = job_encoding()
        for label, e, message in (
                ('another recording', job_encoding(states_from='9' * 64), 'kind or states_from'),
                ('another kind', job_encoding(kind='fixture'), 'kind or states_from'),
                ('truncated', copy(a, game=a.game[:2], step=a.step[:2], seat=a.seat[:2],
                                   observation={k: v[:2] for k, v in a.observation.items()},
                                   calc={k: v[:2] for k, v in a.calc.items()},
                                   outputs={k: v[:2] for k, v in a.outputs.items()}), '2 decision states where'),
                ('other coordinates', copy(a, seat=np.asarray([0, 0, 1], np.int32)), 'decision coordinates are not')):
            with self.subTest(label):
                m, files = self.job(e, e, e)
                self.refuses(message, J.verdict, m, files)

    def test_r4_the_launches_must_be_ordered(self):
        m, files = self.job()
        h1 = m.children[1]
        for changes in (dict(launched_ns=h1.launched_ns, exited_ns=h1.exited_ns),
                        dict(launched_ns=h1.launched_ns + 1, exited_ns=h1.exited_ns + 10 ** 9),
                        dict(launched_ns=10 ** 18 - 10 ** 9, exited_ns=10 ** 18 - 1)):
            with self.subTest(changes):
                self.refuses('the launches are not one after another', J.verdict, self.replaced(m, 'head-2', **changes), files)
        self.refuses('the launches are not one after another', J.verdict,
                     self.replaced(m, 'base', exited_ns=h1.launched_ns + 1), files)
        reused = self.replaced(m, 'head-2', pid=h1.pid)               # pid reuse across ordered launches is fine
        self.assertTrue(J.verdict(reused, files)[0].identical)

    def test_r4_every_runtime_field_must_be_equal(self):
        changed = dict(python='CPython 3.12.0', jax='0.11.0', jaxlib='0.11.0', numpy='2.4.0', platform='linux aarch64',
                       cpu='another cpu', device_kind='another device', matmul_precision='highest', x64=True,
                       default_prng='rbg', driver='999.1', cuda_driver_api='12090', cuda_runtime='12090',
                       cublas='120900', cudnn='91000', cuda_plugin='jax-cuda12-plugin 0.12.0',
                       cuda_compiler='nvidia-cuda-nvcc-cu12 12.9')
        guarded = dict(backend='gpu', device_count=2, device_uuid='GPU-00000000-0000-0000-0000-000000000001', visible_devices='0',
                       jax_visible_devices='0', default_device='cuda:0', xla_flags='', tf32_override='1',
                       cublas_workspace_config=':16:8', cache_enabled=False, compile_cache='/elsewhere',
                       cache_min_compile_secs='1.0', cache_min_entry_bytes=0, xla_caches='none')
        self.assertEqual(set(changed) | set(guarded), set(J.Runtime._fields))
        for name, value in changed.items():
            with self.subTest(field=name):
                m, files = self.job(children={'head-2': dict(runtime=J.runtime(**dict(RUNTIME, **{name: value})))})
                self.refuses(f'they differ in {name}', J.verdict, m, files)
        for name, value in guarded.items():           # refused when the manifest is made (R0), before any verdict
            with self.subTest(guarded=name):
                with self.assertRaises(J.Refused):
                    self.job(children={'head-2': dict(runtime=J.runtime(**dict(RUNTIME, **{name: value})))})

    def test_r4_and_r7_a_child_given_another_device_refuses(self):
        gpu = dict(gpu_uuid='GPU-00000000-0000-0000-0000-000000000001', visible_devices='GPU-00000000-0000-0000-0000-000000000001',
                   runtime=J.runtime(**dict(RUNTIME, backend='gpu', device_uuid='GPU-00000000-0000-0000-0000-000000000001', visible_devices='GPU-00000000-0000-0000-0000-000000000001')))
        self.refuses("head-2 was not given the job's device", self.job, children={'head-2': gpu})
        self.refuses('is not the class of this job', self.job, children={'base': gpu})   # a GPU base in a CPU job

    def test_r5_head_2_must_run_head_1s_compiled_programs_from_the_cache(self):
        hits = COMPILES['head-2']
        for changes, message in (
                (dict(compiles=()), 'head-2 requested no compile'),
                (dict(compiles=hits[:1]), "did not request head-1's compile keys"),
                (dict(compiles=(hits[1], hits[0])), "did not request head-1's compile keys"),
                (dict(compiles=((KEYS[0], MODULES[1], 'hit'), hits[1])), 'lowered programs are not head-1'),
                (dict(compiles=(hits[0], (KEYS[1], MODULES[1], 'miss'))), 'head-2 missed the job cache (1 of 2')):
            with self.subTest(changes):
                m, files = self.job(children={'head-2': changes})
                self.refuses(message, J.verdict, m, files)

    def test_r5_a_head_2_miss_on_gpu_evidence_refuses(self):
        """On GPU evidence, with head-1's compiles all observed in the job cache and head-2 requesting the same keys and
        lowered programs, one head-2 compile that is a miss and not a hit is refused by the hit count alone."""
        uuid = 'GPU-00000000-0000-0000-0000-000000000000'
        gpu = J.runtime(**dict(RUNTIME, backend='gpu', device_kind='a gpu', device_uuid=uuid, visible_devices=uuid))
        kids = {role: dict(gpu_uuid=uuid, visible_devices=uuid, runtime=gpu, compiles=COMPILES[role]) for role in ROLES}
        environment = tuple(sorted(dict(ENVIRONMENT, CUDA_VISIBLE_DEVICES=uuid, JAX_PLATFORMS='cuda').items()))
        self.assertTrue(all(c[2] in ('hit', 'miss') for c in COMPILES['head-1']))
        m, files = self.job(children=kids, environment=environment, evidence='gpu-replay')
        _, receipt = J.verdict(m, files)                                       # the unmodified GPU job qualifies
        self.assertEqual((receipt.evidence, receipt.qualifying, receipt.cache_reuse), ('gpu-replay', True, 'shown'))
        hits = COMPILES['head-2']
        kids['head-2'] = dict(kids['head-2'], compiles=(hits[0], (hits[1][0], hits[1][1], 'miss')))
        m, files = self.job(children=kids, environment=environment, evidence='gpu-replay')
        self.refuses('head-2 missed the job cache (1 of 2', J.verdict, m, files)

    def test_r5_a_failed_compile_identity_measurement_never_qualifies(self):
        """A recorder whose key or module measurement failed (its fallback identity, matching on both heads, even with
        cache hits) is refused when the manifest is made: only real persistent-cache keys and module digests qualify."""
        for label, entry in (('the recorder fallback', ('unkeyed: RuntimeError', '0' * 64, 'hit')),
                             ('a failed measurement', ('unkeyed: RuntimeError', '', 'unmeasured')),
                             ('a key without its hash', ('jit_step', MODULES[0], 'hit')),
                             ('an all-zero module digest', (KEYS[0], '0' * 64, 'hit')),
                             ('an unmeasured outcome', (KEYS[0], MODULES[0], 'unmeasured'))):
            with self.subTest(label):
                fallback = (entry,) + COMPILES['head-1'][1:]
                self.refuses('not a measured compile identity', self.job,
                             children={'head-1': dict(compiles=fallback), 'head-2': dict(compiles=fallback)})

    def test_r5_an_unobserved_first_head_refuses(self):
        """Head-1's compiles must each be observed in the job cache (a hit or a miss) whenever the cache is observable
        (always on GPU): an uncached head-1 beside head-2's hits does not show that head-1 ran the cached programs."""
        uncached = tuple((k, s, 'uncached') for k, s, _ in COMPILES['head-1'])
        m, files = self.job(children={'head-1': dict(compiles=uncached)})          # CPU, observable (base misses)
        self.refuses("head-1's compiles were not observed in the job cache (2 of 2", J.verdict, m, files)
        partial = (COMPILES['head-1'][0], uncached[1])
        m, files = self.job(children={'head-1': dict(compiles=partial)})
        self.refuses("head-1's compiles were not observed in the job cache (1 of 2", J.verdict, m, files)
        uuid = 'GPU-00000000-0000-0000-0000-000000000000'
        gpu = J.runtime(**dict(RUNTIME, backend='gpu', device_kind='a gpu', device_uuid=uuid, visible_devices=uuid))
        kids = {role: dict(gpu_uuid=uuid, visible_devices=uuid, runtime=gpu) for role in ROLES}
        kids['head-1']['compiles'] = uncached
        environment = tuple(sorted(dict(ENVIRONMENT, CUDA_VISIBLE_DEVICES=uuid, JAX_PLATFORMS='cuda').items()))
        m, files = self.job(children=kids, environment=environment, evidence='gpu-replay')
        self.refuses("head-1's compiles were not observed in the job cache (2 of 2", J.verdict, m, files)

    def test_r5_cache_reuse_not_observable_on_cpu_is_recorded_not_shown_and_refused_on_gpu(self):
        none = {role: dict(compiles=tuple((k, s, 'uncached') for k, s, _ in COMPILES[role])) for role in ROLES}
        m, files = self.job(children=none)
        _, receipt = J.verdict(m, files)
        self.assertEqual((receipt.cache_reuse, receipt.head_2_cache_hits, receipt.qualifying),
                         ('not observable on cpu', 0, False))
        self.refuses('reuse not shown is admitted for CPU evidence only', J.receipt,
                     **dict(receipt._asdict(), evidence='cpu-replay', head_2_cache_hits=1))
        uuid = 'GPU-00000000-0000-0000-0000-000000000000'
        gpu = J.runtime(**dict(RUNTIME, backend='gpu', device_kind='a gpu', device_uuid=uuid, visible_devices=uuid))
        kids = {role: dict(none[role], gpu_uuid=uuid, visible_devices=uuid, runtime=gpu) for role in ROLES}
        environment = tuple(sorted(dict(ENVIRONMENT, CUDA_VISIBLE_DEVICES=uuid, JAX_PLATFORMS='cuda').items()))
        m, files = self.job(children=kids, environment=environment, evidence='gpu-replay')
        self.refuses("head-1's compiles were not observed in the job cache (2 of 2", J.verdict, m, files)
        kids = {role: dict(kids[role], compiles=COMPILES[role]) for role in ROLES}
        m, files = self.job(children=kids, environment=environment, evidence='gpu-replay')
        _, receipt = J.verdict(m, files)
        self.assertEqual((receipt.evidence, receipt.qualifying, receipt.cache_reuse), ('gpu-replay', True, 'shown'))

    def test_r6_a_non_identical_self_comparison_refuses(self):
        a = job_encoding()
        moved = copy(a)
        moved.observation['numeric_features'].reshape(-1).view(np.uint32)[7] ^= 1
        m, files = self.job(a, a, moved)
        self.refuses("the head's self-comparison is not bit-identical (1 of", J.verdict, m, files)

    def test_r7_base_on_another_runtime_refuses(self):
        m, files = self.job(children={'base': dict(runtime=J.runtime(**dict(RUNTIME, matmul_precision='highest')))})
        self.refuses("base: not run on the head's device and runtime: matmul_precision", J.verdict, m, files)

    def test_base_of_another_actor_refuses(self):
        a = job_encoding()
        other = copy(a, header=dict(a.header, params='q' * 64))
        m, files = self.job(other, a)
        self.refuses('differ in their header params', J.verdict, m, files)

    def test_the_refusals_come_in_order(self):
        """R1 before R2 before R3 before R4 before R5 before R6 before R7: a job failing all of them refuses at the
        first, then at each next one as the earlier failures are removed."""
        a = job_encoding()
        moved = copy(a)
        moved.observation['numeric_features'].reshape(-1).view(np.uint32)[0] ^= 1
        other_runtime = J.runtime(**dict(RUNTIME, x64=True))
        m, files = self.job(a, a, moved, children={
            'base': dict(tree=HEAD_TREE, runtime=other_runtime),
            'head-2': dict(launched_ns=10 ** 18 + 10 ** 9 + 1, compiles=COMPILES['head-2'][:1])},
            decisions=4)
        stranger = self.save(job_encoding(seed=9), m.children[1].tag)
        self.refuses('head-1: the file is not', J.verdict, m, dict(files, **{'head-1': stranger}))
        self.refuses('base: not launched on the tree', J.verdict, m, files)
        m = self.replaced(m, 'base', tree=BASE_TREE)
        self.refuses('recording: its decisions, coordinates or logical digest', J.verdict, m, files)
        m = J.manifest(**dict(m._asdict(), decisions=3))
        self.refuses('the launches are not one after another', J.verdict, m, files)
        m = self.replaced(m, 'head-2', launched_ns=10 ** 18 + 2 * 10 ** 9)
        self.refuses("did not request head-1's compile keys", J.verdict, m, files)
        m = self.replaced(m, 'head-2', compiles=COMPILES['head-2'])
        self.refuses('not bit-identical', J.verdict, m, files)
        m2, files2 = self.job(a, a, a, children={'base': dict(runtime=other_runtime)})
        self.refuses("base: not run on the head's device and runtime: x64", J.verdict, m2, files2)

    def test_the_cache_must_be_the_jobs_fresh_one_and_every_child_must_succeed(self):
        m, files = self.job()
        self.refuses('not empty at the start of the job', J.manifest,
                     **dict(m._asdict(), cache=J.cache(path=JOB_CACHE, empty_at_start=False, entries_at_end=2)))
        self.refuses("did not run with the job's own compile cache", self.replaced, m, 'head-1',
                     runtime=J.runtime(**dict(RUNTIME, compile_cache='/earlier/job/cache')))
        self.refuses('head-2 exited 1', self.replaced, m, 'head-2', exit_code=1)
        env = dict(ENVIRONMENT)
        for name, value in (('JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES', 'none'), ('JAX_COMPILATION_CACHE_DIR', '/elsewhere')):
            with self.subTest(name):
                with self.assertRaises(J.Refused):
                    J.manifest(**dict(m._asdict(), environment=tuple(sorted(dict(env, **{name: value}).items()))))
        self.refuses('variables outside the fixed set', J.manifest,
                     **dict(m._asdict(), environment=tuple(sorted(dict(env, JAX_DEFAULT_MATMUL_PRECISION='highest').items()))))
        self.refuses('tags are not distinct', self.replaced, m, 'head-2', tag=m.children[1].tag)

    # ---------------------------------------------------------------------------- the reviewer's probes

    def test_probe_1_two_base_encodings_as_the_head_control_refuse(self):
        other = job_encoding()
        other.outputs['value'][0] += 1
        m, files = self.job(base=other)
        self.refuses('head-1: the file is not the encoding the supervisor recorded', J.verdict, m,
                     dict(files, **{'head-1': files['base'], 'head-2': files['base']}))
        twin = self.save(other, m.children[0].tag)              # a byte-identical second base encoding
        self.refuses('head-2: the file is not the encoding the supervisor recorded', J.verdict, m,
                     dict(files, **{'head-2': twin}))

    def test_probe_2_a_control_of_other_coordinates_and_floats_with_the_same_row_count_refuses(self):
        a = job_encoding()
        control = job_encoding(seed=3)
        control.step = np.asarray([0, 2, 4], np.int32)
        m, files = self.job(a, a, a)
        self.refuses('head-2: the file is not', J.verdict, m,
                     dict(files, **{'head-2': self.save(control, m.children[2].tag)}))
        m, files = self.job(a, a, control)             # even recorded by the supervisor: not the recording's states
        self.refuses("head-2: its decision coordinates are not the recording's", J.verdict, m, files)
        floats = job_encoding(seed=3)
        m, files = self.job(a, a, floats)              # same coordinates, other floats: the self-comparison refuses
        self.refuses('not bit-identical', J.verdict, m, files)

    def test_probe_3_a_receipt_with_base_and_head_swapped_refuses(self):
        other = job_encoding()
        other.outputs['value'][0] += 1
        m, files = self.job(base=other)
        _, receipt = J.verdict(m, files)
        swapped = dict(files, base=files['head-1'], **{'head-1': files['base']})
        self.refuses('base: the file is not', J.check_receipt, receipt, m, swapped)

    def test_probe_4_base_supplied_twice_refuses(self):
        other = job_encoding()
        other.outputs['value'][0] += 1
        m, files = self.job(base=other)
        _, receipt = J.verdict(m, files)
        self.refuses('head-1: the file is not', J.check_receipt, receipt, m, dict(files, **{'head-1': files['base']}))
        self.refuses('head-1: the file is not', J.verdict, m, dict(files, **{'head-1': files['base']}))

    def test_probe_5_both_sides_replaced_identically_refuses(self):
        m, files = self.job()
        _, receipt = J.verdict(m, files)
        replacement = job_encoding(seed=11)
        for role, kid in zip(ROLES, m.children):
            self.rewrite(files[role], replacement, kid.tag)
        self.refuses('base: the file is not', J.verdict, m, files)
        self.refuses('base: the file is not', J.check_receipt, receipt, m, files)

    def test_probe_6_no_in_memory_encoding_is_admitted(self):
        """The in-process exception is deleted (P1c): nothing admits an encoding object, and an in-place edit of a file's
        floats changes its bytes."""
        for name in ('compare', 'compare_in_process', 'computed_here', '_COMPUTED', '_register', 'same_job',
                     'check_job', 'current_job', 'PROCESS', 'JOB_ENV', 'self_comparison', 'verdict', 'check_receipt',
                     'gate'):
            self.assertFalse(hasattr(G, name), name)
        m, files = self.job()
        encoded = G.load_encoded(files['head-1'])
        self.refuses('files:', J.verdict, m, dict(files, **{'head-1': encoded}))
        encoded.observation['numeric_features'][0, 0, 0] += 1
        self.rewrite(files['head-1'], encoded, m.children[1].tag)
        self.refuses('head-1: the file is not', J.verdict, m, files)
        self.assertEqual(set(G.load_encoded(files['base']).header), {'kind', 'states_from', 'params'},
                         'an encoding declares nothing about its job or process')

    def test_probe_7_another_nonce_carries_no_receipt_and_the_environment_is_not_read(self):
        import os
        from unittest import mock
        m, files = self.job()
        _, receipt = J.verdict(m, files)
        with mock.patch.dict(os.environ, {'POKEZERO_TABLE_GATE_JOB': '{"nonce": "ff"}', J.REPORT_ENV: '/nowhere',
                                          J.TAG_ENV: 'f' * 32}):
            self.assertEqual(J.verdict(m, files)[1], receipt)
        other = J.manifest(**dict(m._asdict(), nonce='f' * 32))
        self.refuses('the receipt is not of this manifest', J.check_receipt, receipt, other, files)
        self.assertNotEqual(J.verdict(other, files)[1], receipt)

    def test_probe_8_malformed_records_refuse_at_load(self):
        m, files = self.job()
        good = json.loads(J.manifest_json(m))
        path = Path(self.folder.name) / 'manifest.json'

        def load(data, raw=None):
            path.write_text(raw if raw is not None else json.dumps(data))
            return J.load_manifest(path)
        self.assertEqual(load(good), m)
        kid = good['children'][1]
        others = good['children']
        for label, data in (
                ('unknown key', dict(good, report=None)),
                ('missing key', {k: v for k, v in good.items() if k != 'coordinates'}),
                ('wrong schema', dict(good, schema='pokezero.table_gate.manifest.v0')),
                ('children of other types', dict(good, children=[{}, 1, kid])),
                ('a bool in an int field', dict(good, children=[others[0], dict(kid, pid=True), others[2]])),
                ('a float in an int field', dict(good, children=[others[0], dict(kid, pid=4001.0), others[2]])),
                ('None in a str field', dict(good, nonce=None)),
                ('an unknown runtime key', dict(good, children=[others[0], dict(kid, runtime=dict(kid['runtime'], extra='x')), others[2]])),
                ('compiles of objects', dict(good, children=[others[0], dict(kid, compiles=[{}]), others[2]])),
                ('an int in a bool field', dict(good, cache=dict(good['cache'], empty_at_start=1)))):
            with self.subTest(label):
                self.refuses('manifest', load, data)
        text = J.manifest_json(m)
        self.refuses('duplicate JSON keys', load, None, raw=text[:-1] + ',"nonce":"' + 'f' * 32 + '"}')
        self.refuses('not JSON', load, None, raw=text.replace('"decisions":3', '"decisions":NaN'))
        _, receipt = J.verdict(m, files)
        rgood = json.loads(J.receipt_json(receipt))
        for label, data in (('unknown key', dict(rgood, report=None)), ('bytes as a bool', dict(rgood, bytes_compared=True)),
                            ('channels as objects', dict(rgood, channels=[{}])), ('missing key', {k: v for k, v in rgood.items() if k != 'base'}),
                            ('a channel renamed', dict(rgood, channels=[['zz'] + c[1:] for c in rgood['channels']])),
                            ('a channel count changed', dict(rgood, channels=[[c[0], c[1] + 1, c[2]] for c in rgood['channels']]))):
            with self.subTest(receipt=label):
                path.write_text(json.dumps(data))
                self.refuses('receipt', J.load_receipt, path)

    def test_one_interpreter_probe_one_launch_cannot_be_both_head_runs(self):
        m, files = self.job()
        h1 = m.children[1]
        self.refuses('the launches are not one after another', J.verdict,
                     self.replaced(m, 'head-2', pid=h1.pid, launched_ns=h1.launched_ns, exited_ns=h1.exited_ns), files)
        self.refuses('the launches are not one after another', J.verdict,
                     self.replaced(m, 'head-2', launched_ns=h1.launched_ns + 1, exited_ns=h1.exited_ns + 10 ** 9), files)

    # ---------------------------------------------------------------------------- the receipt

    def test_check_receipt_recomputes_everything_from_the_files(self):
        other = job_encoding()
        other.outputs['value'][0] += 1
        m, files = self.job(base=other)
        _, receipt = J.verdict(m, files)
        fields = receipt._asdict()
        same = tuple((c, b, 0) for c, b, _ in receipt.channels)
        for name, changes in (('base', dict(base='e' * 64)), ('head_2', dict(head_2='e' * 64)),
                              ('verdict', dict(verdict='identical', differing_bytes=0, channels=same)),
                              ('hits', dict(head_2_cache_hits=1))):
            with self.subTest(field=name):
                self.refuses('the receipt does not match', J.check_receipt, J.receipt(**dict(fields, **changes)), m, files)
        self.refuses('the receipt is not of this manifest', J.check_receipt,
                     J.receipt(**dict(fields, manifest='e' * 64)), m, files)

    # ---------------------------------------------------------------------------- immutability (rules 1-6)

    def test_records_are_immutable_values(self):
        m, files = self.job()
        _, receipt = J.verdict(m, files)
        for value in (m, m.cache, m.children[0], m.children[0].runtime, receipt):
            with self.subTest(record=type(value).__name__):
                before = J.digest(value)
                first = type(value)._fields[0]
                with self.assertRaises(TypeError):
                    vars(value).update({first: 'x'})
                with self.assertRaises((AttributeError, TypeError)):
                    object.__setattr__(value, first, 'x')
                with self.assertRaises(AttributeError):
                    setattr(value, first, 'x')
                with self.assertRaises(TypeError):
                    value[0] = 'x'
                value.__init__(*value)            # re-initialisation changes nothing
                self.assertEqual(J.digest(value), before)
                self.refuses('', J.digest, value._replace(**{first: None}))
                self.refuses('', J.digest, type('Sub', (type(value),), {})(*value))
                self.refuses('', J.digest, tuple(value))
                self.refuses('', J.digest, tuple.__new__(type(value), (*value, 'extra')))
                self.refuses('', J.digest, tuple.__new__(type(value), tuple(value)[:-1]))

    def test_sha_fields_are_exactly_64_lowercase_hex(self):
        m, files = self.job()
        _, receipt = J.verdict(m, files)
        upper, short, other = 'A' * 64, 'a' * 63, 'g' * 64
        cases = [(J.manifest, m._asdict(), name) for name in ('base_tree', 'head_tree', 'gate', 'recording_file',
                                                               'recording_digest', 'coordinates')]
        cases += [(J.child, m.children[1]._asdict(), name) for name in ('tree', 'gate', 'encoding')]
        cases += [(J.receipt, receipt._asdict(), name) for name in ('manifest', 'base', 'head_1', 'head_2')]
        for constructor, fields, name in cases:
            for bad in (upper, short, other, ' ' + 'a' * 63):
                with self.subTest(field=name, value=bad[:3]):
                    self.refuses('64 lower-case hex', constructor, **dict(fields, **{name: bad}))
        for constructor, fields, name in ((J.manifest, m._asdict(), 'nonce'), (J.child, m.children[1]._asdict(), 'tag')):
            for bad in ('A' * 32, 'a' * 31, 'a' * 64):
                with self.subTest(field=name, value=bad[:3]):
                    self.refuses('128 bits of lower-case hex', constructor, **dict(fields, **{name: bad}))
        compile_ = ((KEYS[0], 'A' * 64, 'hit'),) + COMPILES['head-1'][1:]
        self.refuses('not a measured compile identity', J.child, **dict(m.children[1]._asdict(), compiles=compile_))

    def test_equality_and_hashing_check_both_records_first(self):
        """Rule 9: a forged record (True for 1, a str-like, an over-long instance) never compares or hashes equal to
        a checked one; ==, != and hash refuse it."""
        m, _ = self.job()
        runtime = m.children[1].runtime
        forged = tuple.__new__(J.Runtime, tuple(True if name == 'device_count' else value
                                                for name, value in zip(J.Runtime._fields, tuple.__iter__(runtime))))
        self.assertTrue(tuple.__eq__(forged, runtime), 'the forgery is tuple-equal (True == 1)')
        self.refuses('device_count', lambda: forged == runtime)
        self.refuses('device_count', lambda: runtime == forged)
        self.refuses('device_count', lambda: runtime != forged)
        self.refuses('device_count', hash, forged)
        self.assertEqual(hash(runtime), hash(J.runtime(**RUNTIME)))
        self.assertTrue(runtime == J.runtime(**RUNTIME))

    def test_constructors_refuse_an_omitted_or_unknown_field(self):
        for name in J.Runtime._fields:
            with self.subTest(omitted=name):
                self.refuses('exactly the fields', J.runtime, **{k: v for k, v in RUNTIME.items() if k != name})
        self.refuses('exactly the fields', J.runtime, **dict(RUNTIME, extra='x'))


# ------------------------------------------------------------------------------------------------ rule 7

import collections   # noqa: E402
import dataclasses   # noqa: E402
import inspect       # noqa: E402

# Public callables of table_gate_job that receive no record from their caller, each with the reason.
ADVERSARY_EXEMPT = {
    'load_manifest': 'takes a path; the file is parsed into exact keys and types (test_probe_8_malformed_records_refuse_at_load)',
    'load_receipt': 'takes a path; as load_manifest',
    'measure_runtime': 'takes nothing; returns a Runtime built by its constructor',
    'begin_measurement': 'takes nothing; installs the compile recorder in a supervised child',
    'end_measurement': 'takes nothing; writes the measured runtime and compiles',
    'launch_tag': 'takes nothing; reads the per-launch tag',
    'note_recording': 'takes a digest (str) a child recomputed; checked as a sha256',
    'file_digest': 'takes a path; returns a digest of bytes',
    'tree_digest': 'takes a path; returns a digest of bytes',
    'gate_digest': 'takes a path; returns a digest of bytes',
    'coordinate_digest': 'takes arrays; returns a digest of their bytes',
    'supervise': 'takes paths and options; every record it builds goes through the constructors (SupervisorTests)',
}
CONSTRUCTORS = {'runtime': J.Runtime, 'child': J.Child, 'cache': J.Cache, 'manifest': J.Manifest, 'receipt': J.Receipt}
# Rule 8: every public callable that takes a record from its caller, by name, with the arguments that carry one (the
# constructors take every field). Classified here, explicitly: not by name or annotation.
TAKERS = {'runtime': ('**fields',), 'child': ('**fields',), 'cache': ('**fields',), 'manifest': ('**fields',),
          'receipt': ('**fields',), 'manifest_json': ('m',), 'receipt_json': ('r',), 'digest': ('record',),
          'verdict': ('m',), 'check_receipt': ('r', 'm')}


class _EqualToAnything(type):
    """A metaclass whose classes compare equal to every class: ``type(x) in kinds`` would admit its instances."""
    def __eq__(cls, other):
        return True

    __hash__ = type.__hash__


class ListPosingAsTuple(list, metaclass=_EqualToAnything):
    """A mutable list whose class compares equal to tuple (rule 9's forgery)."""


def overriding(cls):
    """Rule 9b: a subclass of a record whose own __eq__, __ne__ and __hash__ forge agreement (True, False, 0); every
    inherited path must still refuse it."""
    return type('Overriding' + cls.__name__, (cls,), dict(__slots__=(), __eq__=lambda self, other: True,
                                                          __ne__=lambda self, other: False, __hash__=lambda self: 0))


class AdversaryTests(JobCase):
    """Rule 7: every public callable of table_gate_job and every public method and property of its records, fed every
    malformed form of each record-typed argument (self, nested children and row tuples included), refuses with
    table_gate_job.Refused: never another exception, never a returned value."""

    def public_callables(self):
        return {n: f for n, f in vars(J).items() if not n.startswith('_') and inspect.isfunction(f)
                and f.__module__ == J.__name__}

    def test_every_public_callable_is_classified(self):
        callables = self.public_callables()
        self.assertEqual(set(TAKERS) & set(ADVERSARY_EXEMPT), set())
        self.assertEqual(set(callables), set(TAKERS) | set(ADVERSARY_EXEMPT), 'an unclassified public callable')
        for name, args in TAKERS.items():
            parameters = inspect.signature(callables[name]).parameters
            for arg in args:
                self.assertIn(arg.lstrip('*'), parameters, (name, arg))

    def rows(self, name, item):
        """Malformed forms of a tuple-of-rows field."""
        out = [(f'{name} as a list', list(item)), (f'{name} a foreign entry', item[:-1] + (1,) if item else (1,))]
        if item and name != 'compiles':   # any number of compile records, repeated or none, is a well-formed record
            out += [(f'{name} empty', ()), (f'{name} an entry removed', item[:-1]), (f'{name} duplicated', item + item[:1])]
        if item:
            out += [
                    (f'{name} a short row', (item[0][:-1],) + item[1:]),
                    (f'{name} a long row', (item[0] + (item[0][-1],),) + item[1:]),
                    (f'{name} a str-like element', ((collections.UserString(item[0][0]),) + item[0][1:],) + item[1:]),
                    (f'{name} a row as a list', (list(item[0]),) + item[1:])]
            if type(item[0][-1]) is int:
                out.append((f'{name} a bool count', (item[0][:-1] + (True,),) + item[1:]))
        return out

    def malformed(self, value):
        """Every malformed form of a record (label, value)."""
        cls = type(value)
        items = tuple(tuple.__iter__(value))
        extra = []
        out = [('over-long', tuple.__new__(cls, items + (extra,))), ('shortened', tuple.__new__(cls, items[:-1])),
               ('subclass', tuple.__new__(type('Sub', (cls,), {}), items)),
               ('overriding subclass', tuple.__new__(overriding(cls), items)), ('plain tuple', items), ('a list', list(items))]
        for i, (name, item) in enumerate(zip(cls._fields, items)):
            def put(x, i=i):
                return tuple.__new__(cls, items[:i] + (x,) + items[i + 1:])
            out.append((f'_replace({name}=None)', value._replace(**{name: None})))
            if type(item) is str:
                out.append((f'str-like {name}', put(collections.UserString(item))))
            elif type(item) is bool:
                out.append((f'int in bool {name}', put(int(item))))
            elif type(item) is int:
                out.append((f'bool in int {name}', put(True)))
                out.append((f'float in int {name}', put(float(item))))
            elif type(item) in CONSTRUCTORS.values():
                wrong = J.cache(path=JOB_CACHE, empty_at_start=True, entries_at_end=1) if type(item) is not J.Cache else J.runtime(**RUNTIME)
                out.append((f'wrong record in {name}', put(wrong)))
                out += [(f'{name}: {label}', put(x)) for label, x in self.malformed(item)]
            elif type(item) is tuple and item and type(item[0]) is J.Child:
                out += [(f'{name} empty', put(())), (f'{name} as a list', put(list(item))),
                        (f'{name} as a list posing as a tuple', put(ListPosingAsTuple(item))),
                        (f'{name} an entry removed', put(item[:-1])), (f'{name} a foreign entry', put(item[:-1] + (1,))),
                        (f'{name} out of order', put((item[1], item[0]) + item[2:])),
                        (f'{name} duplicated', put(item[:1] + item[:2]))]
                for k, kid in enumerate(item):
                    out += [(f'{name}[{k}]: {label}', put(item[:k] + (x,) + item[k + 1:])) for label, x in self.malformed(kid)]
            elif type(item) is tuple:
                out += [(label, put(x)) for label, x in self.rows(name, item)]
                out.append((f'{name} as a list posing as a tuple', put(ListPosingAsTuple(item))))
        long_after = tuple.__new__(cls, items + (extra,))
        extra.append('mutated')
        out.append(('over-long, extra mutated', long_after))
        return out

    def check(self, label, call, failures):
        """One probe: it must raise table_gate_job.Refused, raised inside table_gate_job.py. Every probe's exception
        class and raising origin (file:function:line) is recorded (``self.probes``); a failing probe keeps its whole
        exception, chain and traceback."""
        import traceback
        probes = self.__dict__.setdefault('probes', [])
        try:
            call()
        except Exception as error:  # noqa: BLE001 - every outcome is recorded and classified
            frames = traceback.extract_tb(error.__traceback__)
            origin = f'{Path(frames[-1].filename).name}:{frames[-1].name}:{frames[-1].lineno}' if frames else 'no frame'
            probes.append((label, f'{type(error).__module__}.{type(error).__qualname__}', origin))
            if type(error) is not J.Refused or not origin.startswith('table_gate_job.py:'):
                failures.append(f'{label}: raised {type(error).__module__}.{type(error).__qualname__} at {origin}\n'
                                + ''.join(traceback.format_exception(error)))
        else:
            probes.append((label, 'returned', 'none'))
            failures.append(f'{label}: returned a value')
        return 1

    def test_every_public_callable_refuses_every_malformed_record(self):
        m, files = self.job()
        _, receipt = J.verdict(m, files)
        valid = {J.Manifest: m, J.Receipt: receipt, J.Cache: m.cache, J.Child: m.children[1],
                 J.Runtime: m.children[1].runtime}
        callables = self.public_callables()
        self.assertEqual(set(callables), set(TAKERS) | set(ADVERSARY_EXEMPT), 'an unclassified public callable')
        failures, cases = [], 0
        record_args = dict(manifest_json=dict(m=m), receipt_json=dict(r=receipt), verdict=dict(m=m, files=files),
                           check_receipt=dict(r=receipt, m=m, files=files))
        self.assertEqual({n for n, a in TAKERS.items() if a != ('**fields',) and n != 'digest'}, set(record_args))
        for name, kwargs in record_args.items():
            for arg in TAKERS[name]:
                value = kwargs[arg]
                variants = self.malformed(value)
                try:
                    variants.append(('dataclasses.replace', dataclasses.replace(value, **{type(value)._fields[0]: None})))
                except TypeError:
                    pass               # a NamedTuple is not a dataclass: dataclasses.replace cannot make one
                for label, bad in variants:
                    cases += self.check(f'{name}({arg}: {label})', lambda: callables[name](**dict(kwargs, **{arg: bad})),
                                        failures)
        for value in valid.values():
            cls = type(value)
            for label, bad in self.malformed(value):
                cases += self.check(f'digest({cls.__name__}: {label})', lambda: J.digest(bad), failures)
                cases += self.check(f'{cls.__name__}.__eq__({label}, valid)', lambda: cls.__eq__(bad, value), failures)
                cases += self.check(f'{cls.__name__}.__eq__(valid, {label})', lambda: cls.__eq__(value, bad), failures)
                cases += self.check(f'{cls.__name__}.__ne__(valid, {label})', lambda: cls.__ne__(value, bad), failures)
                cases += self.check(f'{cls.__name__}.__ne__({label}, valid)', lambda: cls.__ne__(bad, value), failures)
                cases += self.check(f'{cls.__name__}.__hash__({label})', lambda: cls.__hash__(bad), failures)
            for left, right, label in ((None, None, 'None, None'), (None, value, 'None, valid'), (value, None, 'valid, None')):
                for method in ('__eq__', '__ne__'):
                    cases += self.check(f'{cls.__name__}.{method}({label}) unbound',
                                        lambda: getattr(cls, method)(left, right), failures)
            cases += self.check(f'{cls.__name__}.__hash__(None) unbound', lambda: cls.__hash__(None), failures)
        for name, cls in CONSTRUCTORS.items():
            fields = dict(zip(cls._fields, tuple.__iter__(valid[cls])))
            for field_name, item in fields.items():
                variants = [('None', None)]
                if type(item) is str:
                    variants.append(('str-like', collections.UserString(item)))
                elif type(item) is bool:
                    variants.append(('int', int(item)))
                elif type(item) is int:
                    variants += [('bool', True), ('float', float(item))]
                elif type(item) in CONSTRUCTORS.values():
                    variants += self.malformed(item)
                elif type(item) is tuple and item and type(item[0]) is J.Child:
                    variants += [('empty', ()), ('list', list(item)), ('entry removed', item[:-1]),
                                 ('foreign entry', item[:-1] + (1,)), ('list posing as a tuple', ListPosingAsTuple(item))]
                elif type(item) is tuple:
                    variants += self.rows(field_name, item) + [('list posing as a tuple', ListPosingAsTuple(item))]
                for label, x in variants:
                    cases += self.check(f'{name}({field_name}: {label})',
                                        lambda: callables[name](**dict(fields, **{field_name: x})), failures)
            cases += self.check(f'{name}(an omitted field)', lambda: callables[name](**dict(list(fields.items())[1:])), failures)
            cases += self.check(f'{name}(an unknown field)', lambda: callables[name](**dict(fields, extra='x')), failures)
        origins = collections.Counter((kind, origin.rsplit(':', 1)[0]) for _, kind, origin in self.probes)
        print('TABLE_GATE ' + json.dumps(dict(case='adversary', probes=len(self.probes),
                                              by_class_and_origin=sorted([list(k) + [n] for k, n in origins.items()]),
                                              failing=failures), sort_keys=True), file=sys.stderr, flush=True)
        self.assertEqual(failures, [])
        self.assertGreater(cases, 1500)

    def test_records_define_no_public_method_or_property_of_their_own(self):
        """A record's public attributes are its fields and tuple's count and index, which compute no identity; the
        records define nothing else, so no record method can emit an unchecked identity."""
        for cls in J.RECORDS:
            self.assertEqual({n for n in dir(cls) if not n.startswith('_')}, set(cls._fields) | {'count', 'index'},
                             cls.__name__)


# ------------------------------------------------------------------------------------------------ the mutation driver

class MutationDriverTests(unittest.TestCase):
    """The mutation table's driver keeps every failing test and subtest IN FULL (exception chain, frames, the whole
    traceback; nothing sliced), and a failure that indicates a broken mutant makes the row suspect, never detected."""

    def run_probes(self, mutated=()):
        from gpu_engine import table_gate_mutations as M

        def deep(n):        # two alternating functions: no repeated frame for the formatter to compress
            if n == 0:
                raise KeyError('the innermost frame')
            return deeper(n - 1)

        def deeper(n):
            return deep(n)

        class Probes(unittest.TestCase):
            def test_long(self):
                try:
                    deep(60)
                except KeyError as error:
                    raise AssertionError('chained assertion') from error

            def test_syntax(self):
                compile('def broken(:\n', '<mutant>', 'exec')

            def test_subtests(self):
                for k in range(3):
                    with self.subTest(k=k):
                        self.assertEqual(k, 0)

            def test_passes(self):
                pass
        names = [f'{__name__}.Probes.{n}' for n in ('test_long', 'test_syntax', 'test_subtests', 'test_passes')]
        suite = unittest.TestSuite(Probes(n.rsplit('.', 1)[-1]) for n in names)
        for test in suite:
            test.id = (lambda name: (lambda: name))(f'{__name__}.Probes.{test._testMethodName}')
        return M, M.classify(suite, names, {}, mutated), names

    def test_every_failure_is_kept_in_full(self):
        M, driven, names = self.run_probes()
        self.assertEqual([driven['outcome'][n] for n in names], ['failed', 'errored', 'failed', 'passed'])
        long = next(r for r in driven['details'] if r['test'].endswith('test_long'))
        self.assertIn('the innermost frame', long['traceback'])
        self.assertGreater(len(long['traceback']), 4000, 'the whole traceback (60 frames deep), not a tail')
        self.assertEqual([c['type'] for c in long['exceptions']], ['builtins.AssertionError', 'builtins.KeyError'])
        self.assertEqual(long['exceptions'][1]['link'], 'cause')
        self.assertGreaterEqual(len(long['exceptions'][1]['frames']), 2 * 60, 'every frame of the recursion, structured')
        self.assertTrue(all(set(f) == {'file', 'line', 'function'} for f in long['exceptions'][1]['frames']))
        subtests = [r for r in driven['details'] if r['test'].endswith('test_subtests')]
        self.assertEqual(len(subtests), 2, 'every failing subtest kept, not one per test id')
        self.assertTrue(all(r['subtest'] for r in subtests))

    def test_a_broken_mutant_is_suspect_never_detected(self):
        M, driven, names = self.run_probes()
        syntax = next(r for r in driven['details'] if r['test'].endswith('test_syntax'))
        self.assertEqual(syntax['exceptions'][0]['type'], 'builtins.SyntaxError')
        self.assertTrue(syntax['suspect'])
        row = dict(expect=(names[1],), tests=(names[1],))
        self.assertEqual(M.verdict(row, {names[1]: 'failed'}, driven['suspect']), 'suspect')
        self.assertEqual(M.verdict(row, {names[1]: 'failed'}, ()), 'detected')
        attribute = M.exception_record((AttributeError, AttributeError('x'), None), mutated=('gpu_engine/table_gate_job.py',))
        self.assertFalse(attribute['suspect'], 'an AttributeError not raised in a mutated file is not suspect by itself')


# ------------------------------------------------------------------------------------------------ the supervisor

STUB_WORLD = r"""
import json, os, sys
from pathlib import Path
import numpy as np
from gpu_engine import table_gate_job
CANONICAL_CORPUS = dict(fixture_sha256=%(fixture)r, snapshot_sha256=%(snapshot)r)
config = json.loads(Path('stub.json').read_text())
argv = sys.argv[1:]
out = argv[argv.index('--encoded') + 1] if '--encoded' in argv else argv[-1] if argv[0] == 'encode' else argv[2]
role = Path(out).stem
behaviour = config.get(role, '')
if behaviour == 'fail':
    sys.exit(1)
if behaviour == 'touch':
    Path('touched.txt').write_text('x')
if behaviour == 'measure':
    table_gate_job.begin_measurement()
    table_gate_job.note_recording(config['recording'] if argv[0] != 'encode' else %(snapshot)r)
    import jax, jax.numpy as jnp
    jax.jit(lambda x: x * 2 + 1)(jnp.arange(4.0)).block_until_ready()
if argv[0] == 'record':
    meta = np.frombuffer(json.dumps(dict(recording_sha256=config['recording'])).encode(), np.uint8)
    with open(argv[1], 'xb') as stream:
        np.savez(stream, requested=np.asarray(config['requested'], bool), meta=meta)
with np.load(config['source'], allow_pickle=False) as data:
    arrays = {k: data[k] for k in data.files}
if behaviour == 'alias':
    os.link(config['source'], out)
else:
    arrays['tag'] = np.frombuffer(table_gate_job.launch_tag().encode(), np.uint8)
    with open(out, 'xb') as stream:
        np.savez(stream, **arrays)
if behaviour == 'measure':
    table_gate_job.end_measurement()
elif behaviour != 'silent':
    runtime = dict(config['runtime'], compile_cache=os.environ.get('JAX_COMPILATION_CACHE_DIR', 'absent'))
    pid = os.getppid() if behaviour == 'wrong-pid' else os.getpid()
    compiles = [['jit_stub-' + '5' * 64, '1' * 64, 'miss' if role == 'base' else 'hit']]
    recomputed = config['recording'] if argv[0] != 'encode' else %(snapshot)r
    with open(os.environ[table_gate_job.REPORT_ENV], 'x') as stream:
        json.dump(dict(pid=pid, runtime=runtime, compiles=compiles, recording=recomputed), stream)
"""
REQUESTED = [[[True, False]], [[False, True]], [[True, False]]]   # steps 0, 1, 2 of game 0: seats 0, 1, 0


class SupervisorTests(JobCase):
    """table_gate_job.supervise on stub trees (a table_gate_world that measures or reports and writes a prepared
    encoding with its tag): one child per role, each its own process, its pid as launched and reported, the job's
    fresh cache and fixed environment, the recording measured by the supervisor, and no manifest from a job that
    fails."""

    def tree(self, name, behaviours, source, fixture):
        root = self.root / name
        (root / 'gpu_engine').mkdir(parents=True)
        (root / 'gpu_engine' / '__init__.py').write_text('')
        (root / 'gpu_engine' / 'table_gate_job.py').write_text(Path(J.__file__).read_text())
        (root / 'gpu_engine' / 'table_gate.py').write_text('# stub\n')
        snapshot = 'a' * 64
        (root / 'gpu_engine' / 'table_gate_world.py').write_text(STUB_WORLD % dict(fixture=_stored(fixture), snapshot=snapshot))
        (root / 'tests' / 'fixtures' / 'table_gate').mkdir(parents=True)
        (root / 'tests' / 'fixtures' / 'table_gate' / 'states.npz').write_bytes(Path(fixture).read_bytes())
        runtime = dict(RUNTIME, xla_flags='', tf32_override='0')
        (root / 'stub.json').write_text(json.dumps(dict(behaviours, source=source, runtime=runtime, recording=RECORDING,
                                                        requested=REQUESTED)))
        return root

    def run_job(self, mode='replay', head=None, base=None, job=None):
        """One supervised job in a fresh folder of its own (``self.root``), so a failed run never leaves state for the
        next."""
        import os
        from unittest import mock
        self.root = Path(tempfile.mkdtemp(dir=self.folder.name))
        fixture = self.root / 'fixture.npz'
        with open(fixture, 'xb') as stream:
            np.savez(stream, steps=np.asarray([0, 1, 2], np.int32), requested=np.asarray(REQUESTED, bool))
        states_from = RECORDING if mode == 'replay' else 'a' * 64
        source = str(self.root / 'source.npz')
        G.save_encoded(source, job_encoding(kind=KIND[mode], states_from=states_from))
        base_tree = self.tree('base', base or {}, source, fixture)
        head_tree = self.tree('head', head or {}, source, fixture)
        job = self.root / 'job' if job is None else job
        inherited = {'JAX_COMPILATION_CACHE_DIR': str(self.root / 'an-earlier-cache'),
                     'XLA_FLAGS': '--an-inherited-flag', 'JAX_DEFAULT_MATMUL_PRECISION': 'highest'}
        with mock.patch.dict(os.environ, inherited):
            m = J.supervise(job, base_tree=base_tree, head_tree=head_tree, mode=mode, device='cpu', timeout=600,
                            gate_root=head_tree)
        return m, job, base_tree, head_tree

    def test_each_role_is_its_own_launched_process_and_the_job_gives_a_verdict(self):
        import os
        m, job, base, head = self.run_job()
        self.assertEqual(J.load_manifest(job / 'manifest.json'), m)
        self.assertFalse((job / 'manifest.json.partial').exists())
        pids = [c.pid for c in m.children]
        self.assertNotIn(os.getpid(), pids)
        self.assertEqual([c.role for c in m.children], list(ROLES))
        self.assertTrue(m.children[0].exited_ns <= m.children[1].launched_ns and m.children[1].exited_ns <= m.children[2].launched_ns)
        self.assertEqual((m.base_tree, m.head_tree), (J.tree_digest(base), J.tree_digest(head)))
        self.assertEqual(m.recording_file, _sha(job / 'recording.npz'))
        self.assertEqual((m.recording_digest, m.decisions), (RECORDING, 3))
        self.assertEqual(m.coordinates, _coordinates([0, 0, 0], [0, 1, 2], [0, 1, 0]))
        self.assertEqual(m.cache.path, str(job / 'compile-cache'))
        self.assertTrue(m.cache.empty_at_start)
        env = dict(m.environment)
        self.assertEqual(env['JAX_COMPILATION_CACHE_DIR'], m.cache.path, 'the inherited cache is overridden')
        self.assertEqual(env['XLA_FLAGS'], '', 'XLA_FLAGS is fixed by the supervisor, not inherited')
        self.assertNotIn('JAX_DEFAULT_MATMUL_PRECISION', env)
        self.assertEqual(len({c.tag for c in m.children}), 3)
        for c in m.children:
            self.assertEqual(c.runtime.compile_cache, m.cache.path)
            self.assertEqual(c.encoding, _sha(job / f'{c.role}.npz'))
            self.assertEqual((c.gpu_uuid, c.visible_devices), ('absent', ''))
        report, receipt = J.verdict(m, dict({role: str(job / f'{role}.npz') for role in ROLES},
                                            recording=str(job / 'recording.npz')))
        self.assertTrue(report.identical)
        self.assertEqual((receipt.manifest, receipt.evidence, receipt.qualifying), (J.digest(m), 'cpu-replay', False))

    def test_fixture_mode_measures_the_fixture_and_the_verdict_holds_it_to_the_pins(self):
        """Fixture mode: the supervisor measures the stub tree's fixture against that tree's pins; the verdict holds the
        file to THIS gate implementation's registered pins (rule 8b: a stored derivation is not trusted), so a
        fixture other than the canonical corpus refuses even under a consistent manifest."""
        m, job, _, head = self.run_job(mode='fixture')
        self.assertEqual((m.mode, m.evidence, m.recording_digest, m.decisions), ('fixture', 'cpu-fixture', 'a' * 64, 3))
        self.refuses('not the canonical corpus this gate implementation pins', J.verdict, m,
                     dict({role: str(job / f'{role}.npz') for role in ROLES},
                          recording=str(head / 'tests' / 'fixtures' / 'table_gate' / 'states.npz')))

    def test_a_child_measures_its_runtime_and_compiles(self):
        behaviours = dict.fromkeys(ROLES, 'measure')
        m, job, _, _ = self.run_job(mode='fixture', head=behaviours, base=behaviours)
        for c in m.children:
            self.assertEqual(c.runtime.compile_cache, m.cache.path)
            self.assertEqual((c.runtime.backend, c.runtime.device_count, c.runtime.cache_enabled), ('cpu', 1, True))
            self.assertEqual((c.runtime.cublas, c.runtime.driver, c.runtime.device_uuid), ('absent', 'absent', 'absent'))
            self.assertEqual((c.runtime.cache_min_compile_secs, c.runtime.cache_min_entry_bytes, c.runtime.xla_caches),
                             ('0.0', -1, 'xla_gpu_per_fusion_autotune_cache_dir'))
            self.assertGreater(len(c.compiles), 0)
        print('TABLE_GATE ' + json.dumps(dict(case='supervised_cpu_compiles', outcomes={
            c.role: [o for _, _, o in c.compiles] for c in m.children}), sort_keys=True), file=sys.stderr, flush=True)

    def test_no_manifest_from_a_failed_or_unproven_child(self):
        for behaviours, message in ((dict(**{'head-2': 'fail'}), 'head-2: exited 1'),
                                    (dict(**{'head-1': 'silent'}), 'head-1 measurement: not written'),
                                    (dict(**{'head-1': 'wrong-pid'}), 'not from the process the supervisor launched'),
                                    (dict(**{'head-2': 'alias'}), 'head-2 encoding: not a regular file of its own')):
            with self.subTest(behaviours):
                with self.assertRaises(J.Refused) as caught:
                    self.run_job(head=behaviours)
                self.assertIn(message, str(caught.exception))
                self.assertFalse((self.root / 'job' / 'manifest.json').exists())
        with self.assertRaises(J.Refused) as caught:
            self.run_job(base=dict(base='touch'))
        self.assertIn('base: its tree changed while it ran', str(caught.exception))

    def test_trees_without_the_supervisors_gate_and_bad_arguments_refuse(self):
        existing = Path(self.folder.name) / 'job'
        existing.mkdir()
        with self.assertRaises(FileExistsError):
            self.run_job(job=existing)
        with self.assertRaises(J.Refused):
            J.supervise(Path(self.folder.name) / 'job2', base_tree=self.folder.name, head_tree=self.folder.name,
                        mode='replay', device='GPU-not-on-this-host')
        with self.assertRaises(J.Refused):
            J.supervise(Path(self.folder.name) / 'job3', base_tree=self.folder.name, head_tree=self.folder.name,
                        mode='replay', device='cpu', xla_flags='--xla_gpu_per_fusion_autotune_cache_dir=/x')
        with self.assertRaises(J.Refused) as caught:
            J.supervise(Path(self.folder.name) / 'job4', base_tree=self.folder.name, head_tree=self.folder.name,
                        mode='replay', device='cpu', gate_root=ROOT)
        self.assertIn("does not carry the supervisor's gate implementation", str(caught.exception))


KIND = dict(replay='replay', fixture='fixture')


class JobCommandLineTests(JobCase):
    """``verdict`` (0 identical, 3 different, 2 refused) and ``check-receipt`` (0 or 2) through the entry point."""

    def entry(self, *argv):
        import contextlib, io
        from gpu_engine.table_gate_world import _entry
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()) as err:
            code = _entry(list(argv))
        return code, err.getvalue()

    def manifest_file(self, m):
        self.k += 1
        path = Path(self.folder.name) / f'manifest-{self.k}.json'
        path.write_text(J.manifest_json(m))
        return str(path)

    def test_verdict_and_check_receipt_exit_codes(self):
        m, files = self.job()
        mf = self.manifest_file(m)
        receipt = str(Path(self.folder.name) / 'receipt.json')
        rec = files['recording']
        self.assertEqual(self.entry('verdict', mf, rec, files['base'], files['head-1'], files['head-2'], '--json', receipt)[0], 0)
        self.assertEqual(self.entry('check-receipt', receipt, mf, rec, files['base'], files['head-1'], files['head-2'])[0], 0)
        code, err = self.entry('check-receipt', receipt, mf, rec, files['head-1'], files['base'], files['head-2'])
        self.assertEqual(code, 2)
        self.assertIn('refused', err)
        self.assertEqual(self.entry('verdict', mf, rec, files['base'], files['base'], files['head-2'])[0], 2)
        other = job_encoding()
        other.outputs['value'][0] += 1
        m, files = self.job(base=other)
        self.assertEqual(self.entry('verdict', self.manifest_file(m), files['recording'], files['base'], files['head-1'],
                                    files['head-2'])[0], 3)


if __name__ == '__main__':
    unittest.main()
