"""Added-leaf snapshot schema identity, trusted historical fixture admission, path-bound extension digests, negative
controls, and immutable-record validator / introspective adversary tests for ``gpu_engine.table_gate``.

Separated from ``tests/test_table_gate.py`` so snapshot-compatibility and extension-digest coverage stays independent
of the job-binding / comparator tests. Needs no Showdown checkout.
"""
from __future__ import annotations

from collections import UserString, namedtuple
import json
from pathlib import Path
import tempfile
from types import MappingProxyType
import unittest
from unittest import mock

import numpy as np

from gpu_engine import table_gate as G
from gpu_engine.table_gate_world import World, discrete_snapshot_digest


def _encode_identity(obj):
    return np.frombuffer(json.dumps(obj, sort_keys=True).encode(), np.uint8)


_REGISTRY_ATTRS = (
    '_PRESCRIBED_ADDED_LEAVES',
    '_PRESCRIBED_SNAPSHOT_SCHEMAS',
    '_PRESCRIBED_TRUSTED_HISTORICAL_FIXTURES',
    'ADDED_LEAVES',
    'SNAPSHOT_SCHEMAS',
    'TRUSTED_HISTORICAL_FIXTURES',
    'LEGACY_SNAPSHOT_SCHEMA',
    'CURRENT_SNAPSHOT_SCHEMA',
)
_ORIGINAL_REGISTRY_OBJECTS = {attr: getattr(G, attr) for attr in _REGISTRY_ATTRS}


def _assert_registry_identities_restored():
    """Verify every registry global and prescription in ``gpu_engine.table_gate`` holds its exact original object."""
    for attr, orig in _ORIGINAL_REGISTRY_OBJECTS.items():
        cur = getattr(G, attr)
        if cur is not orig:
            raise AssertionError(
                f'gpu_engine.table_gate.{attr} was not restored to its original object identity '
                f'(got id={id(cur)}, expected id={id(orig)})'
            )
    G.validate_added_leaves(G.ADDED_LEAVES)
    G.validate_snapshot_schemas(G.SNAPSHOT_SCHEMAS, G.ADDED_LEAVES)
    G.validate_trusted_historical_fixtures(
        G.TRUSTED_HISTORICAL_FIXTURES, G.SNAPSHOT_SCHEMAS, G.ADDED_LEAVES)


def setUpModule():
    _assert_registry_identities_restored()
    unittest.addModuleCleanup(_assert_registry_identities_restored)


def tearDownModule():
    unittest.doModuleCleanups()


NEUTRAL_SOURCE = np.full((2, 2, 6), -1, np.int32)


class SnapshotAddedLeavesTests(unittest.TestCase):
    """Snapshot schema identity (``SNAPSHOT_SCHEMAS``), trusted historical admission (``TRUSTED_HISTORICAL_FIXTURES``),
    full-path domain-separated extension digests (``_digest``, ``snapshot_digest``, ``discrete_snapshot_digest``),
    negative controls, and immutable-record validation for ``AddedLeaf``/``ADDED_LEAVES``,
    ``SnapshotSchema``/``SNAPSHOT_SCHEMAS``, and ``TrustedHistoricalFixture``/``TRUSTED_HISTORICAL_FIXTURES``."""

    def _templates(self):
        # attract_source (PR 3) defaults to its neutral value so the PR 2 cases below keep their three-leaf spelling.
        S = namedtuple('S', 'hp queued_switch_target queued_run_switch attract_source', defaults=(NEUTRAL_SOURCE,))
        P = namedtuple('P', 'turn')
        state = S(np.ones((2, 2), np.int32), np.full((2, 2), -1, np.int32), np.zeros((2, 2), np.bool_))
        public = P(np.ones((2,), np.int32))
        return S, P, state, public

    def _historical_arrays(self, identity=None):
        header = {'schema': G.SCHEMA} if identity is None else identity
        return dict(
            steps=np.zeros(1, np.int32),
            requested=np.zeros((1, 2, 2), np.bool_),
            identity=_encode_identity(header),
            **{'0/state.hp': np.full((2, 2), 7, np.int32), '0/public.turn': np.full((2,), 3, np.int32)},
        )

    def test_historical_v1_loads_only_under_trusted_fixture_or_explicit_expected_schema(self):
        """Historical v1 loading is permitted ONLY under an externally established ``expected_schema`` or a trusted
        historical fixture whose byte-complete stored digest matches ``TRUSTED_HISTORICAL_FIXTURES``. General/unpinned
        calls require ``CURRENT_SNAPSHOT_SCHEMA`` by default."""
        _, _, state, public = self._templates()
        # 1. Explicit expected_schema=v1 admits both legacy header and explicit v1 stamp.
        for label, header in (
            ('legacy_header_only', {'schema': G.SCHEMA, 'games': 2}),
            ('explicit_v1', {'schema': G.SCHEMA, 'snapshot_schema': 'pokezero.table_gate.snapshot.v1', 'games': 2}),
        ):
            with self.subTest(label=label), tempfile.TemporaryDirectory() as d:
                path = Path(d) / f'{label}.npz'
                np.savez(path, **self._historical_arrays(header))
                snap, ident = G.load_snapshot(path, state, public, expected_schema='pokezero.table_gate.snapshot.v1')
                self.assertEqual(ident, header)
                self.assertEqual(snap.states[0].hp.tolist(), [[7, 7], [7, 7]])
                self.assertEqual(snap.states[0].queued_switch_target.dtype, np.dtype('int32'))
                self.assertEqual(snap.states[0].queued_switch_target.shape, (2, 2))
                self.assertEqual(snap.states[0].queued_switch_target.tolist(), [[-1, -1], [-1, -1]])
                self.assertEqual(snap.states[0].queued_run_switch.dtype, np.dtype('bool'))
                self.assertEqual(snap.states[0].queued_run_switch.shape, (2, 2))
                self.assertEqual(snap.states[0].queued_run_switch.tolist(), [[False, False], [False, False]])
                self.assertEqual(snap.publics[0].turn.tolist(), [3, 3])
        # 2. A file whose computed byte-complete digest is registered in TRUSTED_HISTORICAL_FIXTURES loads with default
        #    expected_schema=None without trusting its header alone.
        with tempfile.TemporaryDirectory() as d:
            arrays = self._historical_arrays({'schema': G.SCHEMA, 'games': 2})
            path = Path(d) / 'trusted_hist.npz'
            np.savez(path, **arrays)
            with np.load(path, allow_pickle=False) as loaded_npz:
                sha = G._stored_fixture_digest({k: loaded_npz[k] for k in loaded_npz.files})
            trusted_prescribed = ((sha, G.LEGACY_SNAPSHOT_SCHEMA),)
            trusted_reg = MappingProxyType({
                sha: G.make_trusted_historical_fixture(sha, G.LEGACY_SNAPSHOT_SCHEMA),
            })
            with mock.patch.multiple(
                G,
                _PRESCRIBED_TRUSTED_HISTORICAL_FIXTURES=trusted_prescribed,
                TRUSTED_HISTORICAL_FIXTURES=trusted_reg,
            ):
                snap, ident = G.load_snapshot(path, state, public)
            _assert_registry_identities_restored()
            self.assertEqual(snap.states[0].queued_switch_target.tolist(), [[-1, -1], [-1, -1]])
            self.assertEqual(snap.states[0].queued_run_switch.tolist(), [[False, False], [False, False]])

    def test_downgrading_current_snapshot_to_historical_or_null_refuses(self):
        """Finding A negative controls: downgrading a current v2 snapshot (a) by deleting ``snapshot_schema`` AND ALL
        extension leaves, or (b) by substituting an explicit historical ``snapshot_schema`` (with or without deleting
        extension leaves), or (c) by writing explicit ``snapshot_schema: null``, MUST be refused against the default
        and against explicit ``expected_schema=CURRENT_SNAPSHOT_SCHEMA`` (and explicit ``null`` refuses even under
        ``expected_schema=LEGACY_SNAPSHOT_SCHEMA``)."""
        S, P, state_tpl, public_tpl = self._templates()
        live_state = S(
            np.full((2, 2), 9, np.int32),
            np.array([[2, -1], [-1, 4]], np.int32),
            np.array([[True, False], [False, True]], np.bool_),
        )
        live_public = P(np.full((2,), 5, np.int32))
        snap = G.Snapshot(np.zeros(1, np.int32), np.zeros((1, 2, 2), np.bool_), [live_state], [live_public])
        with tempfile.TemporaryDirectory() as d:
            cur_path = Path(d) / 'current.npz'
            G.save_snapshot(cur_path, snap, schema=G.SCHEMA, games=2)
            with np.load(cur_path, allow_pickle=False) as data:
                full = {k: data[k] for k in data.files}
            ext_keys = ('0/state.queued_switch_target', '0/state.queued_run_switch', '0/state.attract_source')
            stripped_arrays = {k: v for k, v in full.items() if k not in ext_keys}

            # (a) Delete snapshot_schema stamp AND all extension leaves -> refused by default & explicit v2.
            downgrade_stripped = dict(stripped_arrays, identity=_encode_identity({'schema': G.SCHEMA, 'games': 2}))
            p_stripped = Path(d) / 'downgrade_stripped.npz'
            np.savez(p_stripped, **downgrade_stripped)
            for kw in ({}, {'expected_schema': G.CURRENT_SNAPSHOT_SCHEMA}):
                with self.subTest(attack='strip_stamp_and_all_ext', kw=kw):
                    with self.assertRaises(G.Refused) as caught:
                        G.load_snapshot(p_stripped, state_tpl, public_tpl, **kw)
                    self.assertIn('missing snapshot_schema stamp', str(caught.exception))

            # (b) Substitute explicit historical v1 stamp (both with leaves stripped and with leaves retained) -> refused.
            for label, base_map in (('explicit_v1_stripped', stripped_arrays), ('explicit_v1_with_leaves', full)):
                tampered = dict(base_map, identity=_encode_identity({
                    'schema': G.SCHEMA, 'games': 2, 'snapshot_schema': G.LEGACY_SNAPSHOT_SCHEMA}))
                p_sub = Path(d) / f'{label}.npz'
                np.savez(p_sub, **tampered)
                for kw in ({}, {'expected_schema': G.CURRENT_SNAPSHOT_SCHEMA}):
                    with self.subTest(attack=label, kw=kw):
                        with self.assertRaises(G.Refused) as caught:
                            G.load_snapshot(p_sub, state_tpl, public_tpl, **kw)
                        self.assertIn('historical downgrade refused', str(caught.exception))

            # (c) Explicit null snapshot_schema is distinct from missing stamp and ALWAYS refused, even under v1.
            for label, base_map in (('null_with_leaves', full), ('null_stripped', stripped_arrays)):
                tampered = dict(base_map, identity=_encode_identity({
                    'schema': G.SCHEMA, 'games': 2, 'snapshot_schema': None}))
                p_null = Path(d) / f'{label}.npz'
                np.savez(p_null, **tampered)
                for kw in ({}, {'expected_schema': G.CURRENT_SNAPSHOT_SCHEMA},
                           {'expected_schema': G.LEGACY_SNAPSHOT_SCHEMA}):
                    with self.subTest(attack=label, kw=kw):
                        with self.assertRaises(G.Refused) as caught:
                            G.load_snapshot(p_null, state_tpl, public_tpl, **kw)
                        self.assertIn('explicit null is refused', str(caught.exception))

    def test_save_snapshot_stamps_current_schema_and_round_trips(self):
        """``save_snapshot`` stamps ``CURRENT_SNAPSHOT_SCHEMA``, refuses non-current/malformed ``snapshot_schema``,
        and round-trips non-neutral values through ``load_snapshot`` and ``World.mismatches``."""
        S, P, state_tpl, public_tpl = self._templates()
        live_state = S(
            np.full((2, 2), 9, np.int32),
            np.array([[2, -1], [-1, 4]], np.int32),
            np.array([[True, False], [False, True]], np.bool_),
        )
        live_public = P(np.full((2,), 5, np.int32))
        snap = G.Snapshot(np.zeros(1, np.int32), np.zeros((1, 2, 2), np.bool_), [live_state], [live_public])
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'current.npz'
            G.save_snapshot(path, snap, schema=G.SCHEMA, games=2)
            with np.load(path, allow_pickle=False) as raw_data:
                raw_ident = json.loads(raw_data['identity'].tobytes())
            self.assertEqual(raw_ident.get('snapshot_schema'), 'pokezero.table_gate.snapshot.v2')
            loaded, ident = G.load_snapshot(path, state_tpl, public_tpl)
            self.assertEqual(ident['snapshot_schema'], 'pokezero.table_gate.snapshot.v2')
            self.assertEqual(ident['schema'], G.SCHEMA)
            self.assertEqual(loaded.states[0].hp.tolist(), [[9, 9], [9, 9]])
            self.assertEqual(loaded.states[0].queued_switch_target.tolist(), [[2, -1], [-1, 4]])
            self.assertEqual(loaded.states[0].queued_run_switch.tolist(), [[True, False], [False, True]])
            self.assertEqual(loaded.publics[0].turn.tolist(), [5, 5])
            with mock.patch.object(World, 'identity', classmethod(lambda cls: {'schema': G.SCHEMA, 'games': 2})):
                self.assertEqual(World.mismatches(ident), [])
            for bad in ('pokezero.table_gate.snapshot.v1', 'pokezero.table_gate.snapshot.unknown',
                        UserString('pokezero.table_gate.snapshot.v2'), 2, None):
                with self.subTest(bad_schema=bad):
                    with self.assertRaises(G.Refused) as caught:
                        G.save_snapshot(Path(d) / 'bad.npz', snap, snapshot_schema=bad)
                    self.assertIn('snapshot_schema must be', str(caught.exception))

    def test_fixture_identity_compares_exact_primitive_types(self):
        """Rule 2b: World.mismatches compares each decoded identity field with exact keys and recursively exact
        primitive types before equality. A boolean for an integer, an integral float for an integer and an extra null
        key are mismatches; the exact header matches."""
        mine = {'schema': G.SCHEMA, 'games': 2, 'teams': [1, 23], 'metadata_sha256': 'a' * 64}
        with mock.patch.object(World, 'identity', classmethod(lambda cls: dict(mine))):
            self.assertEqual(World.mismatches(dict(mine)), [])
            self.assertEqual(World.mismatches(dict(mine, teams=[True, 23])), ['teams'])
            self.assertEqual(World.mismatches(dict(mine, teams=[1, 23.0])), ['teams'])
            self.assertEqual(World.mismatches(dict(mine, games=2.0)), ['games'])
            self.assertEqual(World.mismatches(dict(mine, games=True)), ['games'])
            self.assertEqual(World.mismatches(dict(mine, extra=None)), ['extra'])
            self.assertEqual(World.mismatches(dict(mine, teams=(1, 23))), ['teams'])
            missing = dict(mine); del missing['games']
            self.assertEqual(World.mismatches(missing), ['games'])

    def test_deleted_live_leaf_in_current_schema_snapshot_refuses(self):
        """Deleting any live leaf (extension or core) from a current-schema snapshot refuses."""
        S, P, state_tpl, public_tpl = self._templates()
        snap = G.Snapshot(
            np.zeros(1, np.int32),
            np.zeros((1, 2, 2), np.bool_),
            [S(np.full((2, 2), 7, np.int32), np.array([[1, -1], [-1, 3]], np.int32),
               np.array([[True, False], [False, False]], np.bool_))],
            [P(np.full((2,), 3, np.int32))],
        )
        with tempfile.TemporaryDirectory() as d:
            base_path = Path(d) / 'full.npz'
            G.save_snapshot(base_path, snap, schema=G.SCHEMA)
            with np.load(base_path, allow_pickle=False) as data:
                full = {k: data[k] for k in data.files}
            for deleted in (
                ('0/state.queued_switch_target',),
                ('0/state.queued_run_switch',),
                ('0/state.queued_switch_target', '0/state.queued_run_switch'),
                ('0/state.hp',),
                ('0/public.turn',),
            ):
                with self.subTest(deleted=deleted):
                    tampered = {k: v for k, v in full.items() if k not in deleted}
                    out = Path(d) / f'del_{len(deleted)}_{deleted[0].replace("/", "_")}.npz'
                    np.savez(out, **tampered)
                    with self.assertRaises(G.Refused) as caught:
                        G.load_snapshot(out, state_tpl, public_tpl)
                    self.assertIn('missing required leaf', str(caught.exception))
                    self.assertIn('pokezero.table_gate.snapshot.v2', str(caught.exception))
            # Core leaf deletion under explicit historical v1 also refuses.
            for missing_key in ('0/state.hp', '0/public.turn'):
                with self.subTest(v1_missing=missing_key):
                    arrays = self._historical_arrays()
                    del arrays[missing_key]
                    out = Path(d) / f'v1_del_{missing_key.replace("/", "_")}.npz'
                    np.savez(out, **arrays)
                    with self.assertRaises(G.Refused) as caught:
                        G.load_snapshot(out, state_tpl, public_tpl, expected_schema=G.LEGACY_SNAPSHOT_SCHEMA)
                    self.assertIn('missing required leaf', str(caught.exception))

    def test_partial_current_layout_and_unrecognised_schema_refuse(self):
        """A partial layout (one extension leaf present, another omitted) refuses under every schema, as do v2 leaves
        present under v1, mixed-step layouts, missing/unknown schema headers, extra leaves, and mismatched templates."""
        _, _, state_tpl, public_tpl = self._templates()
        one_qst = {'0/state.queued_switch_target': np.full((2, 2), -1, np.int32)}
        one_qrs = {'0/state.queued_run_switch': np.zeros((2, 2), np.bool_)}
        both = dict(one_qst, **one_qrs)
        src = {'0/state.attract_source': np.full((2, 2, 6), -1, np.int32)}
        cases = [
            ('v2_only_qst', {'schema': G.SCHEMA, 'snapshot_schema': 'pokezero.table_gate.snapshot.v2'},
             dict(one_qst, **src), {}, 'missing required leaf 0/state.queued_run_switch'),
            ('v2_only_qrs', {'schema': G.SCHEMA, 'snapshot_schema': 'pokezero.table_gate.snapshot.v2'},
             dict(one_qrs, **src), {}, 'missing required leaf 0/state.queued_switch_target'),
            ('v1_legacy_only_qst', {'schema': G.SCHEMA}, one_qst,
             {'expected_schema': G.LEGACY_SNAPSHOT_SCHEMA}, 'partial or mismatched layout'),
            ('v1_legacy_only_qrs', {'schema': G.SCHEMA}, one_qrs,
             {'expected_schema': G.LEGACY_SNAPSHOT_SCHEMA}, 'partial or mismatched layout'),
            ('v1_explicit_only_qst', {'snapshot_schema': 'pokezero.table_gate.snapshot.v1'}, one_qst,
             {'expected_schema': G.LEGACY_SNAPSHOT_SCHEMA}, 'partial or mismatched layout'),
            ('v1_legacy_with_both', {'schema': G.SCHEMA}, both,
             {'expected_schema': G.LEGACY_SNAPSHOT_SCHEMA}, 'partial or mismatched layout'),
            ('empty_identity_default', {}, {}, {}, 'missing snapshot_schema stamp'),
            ('empty_identity_v1', {}, {}, {'expected_schema': G.LEGACY_SNAPSHOT_SCHEMA},
             'declares neither snapshot_schema'),
            ('unknown_schema_header_v1', {'schema': 'pokezero.table_gate.v99'}, {},
             {'expected_schema': G.LEGACY_SNAPSHOT_SCHEMA}, 'declares neither snapshot_schema'),
            ('unknown_snapshot_schema', {'snapshot_schema': 'pokezero.table_gate.snapshot.v99'},
             both, {}, 'unrecognised snapshot_schema'),
            ('non_str_snapshot_schema', {'snapshot_schema': 2}, both, {}, 'expected exact str'),
            ('extra_leaf', {'snapshot_schema': 'pokezero.table_gate.snapshot.v2'},
             dict(both, **src, **{'0/state.extra': np.zeros((2, 2), np.int32)}), {}, 'leaves the template lacks'),
        ]
        for label, header, extra, kw, msg in cases:
            with self.subTest(case=label), tempfile.TemporaryDirectory() as d:
                arrays = self._historical_arrays(header)
                arrays.update(extra)
                path = Path(d) / f'{label}.npz'
                np.savez(path, **arrays)
                with self.assertRaises(G.Refused) as caught:
                    G.load_snapshot(path, state_tpl, public_tpl, **kw)
                self.assertIn(msg, str(caught.exception))
        # Multi-step snapshot: step 0 matches v1, step 1 sneaks in a v2 leaf -> refuses even under expected_schema=v1.
        with tempfile.TemporaryDirectory() as d:
            arrays = dict(
                steps=np.array([0, 1], np.int32),
                requested=np.zeros((2, 2, 2), np.bool_),
                identity=_encode_identity({'schema': G.SCHEMA}),
                **{
                    '0/state.hp': np.full((2, 2), 7, np.int32),
                    '0/public.turn': np.full((2,), 3, np.int32),
                    '1/state.hp': np.full((2, 2), 8, np.int32),
                    '1/public.turn': np.full((2,), 4, np.int32),
                    '1/state.queued_switch_target': np.full((2, 2), 2, np.int32),
                },
            )
            path = Path(d) / 'mixed_steps.npz'
            np.savez(path, **arrays)
            with self.assertRaises(G.Refused) as caught:
                G.load_snapshot(path, state_tpl, public_tpl, expected_schema=G.LEGACY_SNAPSHOT_SCHEMA)
            self.assertIn('partial or mismatched layout', str(caught.exception))
        # Template lacking a leaf that the historical schema declares omitted -> refuses.
        S_short = namedtuple('S_short', 'hp queued_switch_target')
        short_tpl = S_short(np.ones((2, 2), np.int32), np.full((2, 2), -1, np.int32))
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'short_tpl.npz'
            np.savez(path, **self._historical_arrays())
            with self.assertRaises(G.Refused) as caught:
                G.load_snapshot(path, short_tpl, public_tpl, expected_schema=G.LEGACY_SNAPSHOT_SCHEMA)
            self.assertIn('template lacks registered extension leaf', str(caught.exception))
            self.assertIn('state.queued_run_switch', str(caught.exception))

    def test_missing_stored_leaf_and_missing_template_leaf_together_refuses(self):
        """Completeness negative control: deleting a stored extension leaf from a current-stamped snapshot AND passing
        a template whose field is ``None`` (a supported historical representation in ``gpu_engine/state.py``) or absent
        MUST refuse; passing an incomplete template against an intact current or historical snapshot MUST also refuse."""
        S, P, state_tpl, public_tpl = self._templates()
        S_old = namedtuple('S_old', 'hp')
        live_state = S(
            np.full((2, 2), 9, np.int32),
            np.array([[2, -1], [-1, 4]], np.int32),
            np.array([[True, False], [False, True]], np.bool_),
        )
        live_public = P(np.full((2,), 5, np.int32))
        snap = G.Snapshot(np.zeros(1, np.int32), np.zeros((1, 2, 2), np.bool_), [live_state], [live_public])
        with tempfile.TemporaryDirectory() as d:
            cur_path = Path(d) / 'current.npz'
            G.save_snapshot(cur_path, snap, schema=G.SCHEMA, games=2)
            with np.load(cur_path, allow_pickle=False) as data:
                full = {k: data[k] for k in data.files}
            # 1. Missing stored leaf AND missing (None or absent) template leaf together under current v2 schema.
            combined_cases = (
                ('delete_qst_and_none_tpl', ('0/state.queued_switch_target',),
                 state_tpl._replace(queued_switch_target=None), 'state.queued_switch_target'),
                ('delete_qrs_and_none_tpl', ('0/state.queued_run_switch',),
                 state_tpl._replace(queued_run_switch=None), 'state.queued_run_switch'),
                ('delete_both_and_both_none_tpl', ('0/state.queued_switch_target', '0/state.queued_run_switch'),
                 state_tpl._replace(queued_switch_target=None, queued_run_switch=None), 'state.queued_run_switch'),
                ('delete_qst_and_legacy_tpl', ('0/state.queued_switch_target',),
                 S_old(state_tpl.hp), 'state.queued_switch_target'),
                ('delete_both_and_legacy_tpl', ('0/state.queued_switch_target', '0/state.queued_run_switch'),
                 S_old(state_tpl.hp), 'state.queued_switch_target'),
            )
            for label, deleted, bad_tpl, expected_leaf in combined_cases:
                with self.subTest(case=label):
                    tampered = {k: v for k, v in full.items() if k not in deleted}
                    p = Path(d) / f'{label}.npz'
                    np.savez(p, **tampered)
                    with self.assertRaises(G.Refused) as caught:
                        G.load_snapshot(p, bad_tpl, public_tpl)
                    self.assertIn('template lacks registered extension leaf', str(caught.exception))
                    self.assertIn(expected_leaf, str(caught.exception))
            # 2. Intact current v2 file loaded with a template missing any registered extension leaf refuses.
            for label, bad_tpl, expected_leaf in (
                ('intact_v2_none_qst_tpl', state_tpl._replace(queued_switch_target=None), 'state.queued_switch_target'),
                ('intact_v2_none_qrs_tpl', state_tpl._replace(queued_run_switch=None), 'state.queued_run_switch'),
                ('intact_v2_legacy_tpl', S_old(state_tpl.hp), 'state.queued_switch_target'),
            ):
                with self.subTest(case=label):
                    with self.assertRaises(G.Refused) as caught:
                        G.load_snapshot(cur_path, bad_tpl, public_tpl)
                    self.assertIn('template lacks registered extension leaf', str(caught.exception))
                    self.assertIn(expected_leaf, str(caught.exception))
            # 3. Historical v1 file loaded with a template whose extension field is None or absent refuses.
            v1_path = Path(d) / 'v1.npz'
            np.savez(v1_path, **self._historical_arrays())
            for label, bad_tpl, expected_leaf in (
                ('v1_none_qst_tpl', state_tpl._replace(queued_switch_target=None), 'state.queued_switch_target'),
                ('v1_none_qrs_tpl', state_tpl._replace(queued_run_switch=None), 'state.queued_run_switch'),
                ('v1_legacy_tpl', S_old(state_tpl.hp), 'state.queued_switch_target'),
            ):
                with self.subTest(case=label):
                    with self.assertRaises(G.Refused) as caught:
                        G.load_snapshot(v1_path, bad_tpl, public_tpl, expected_schema=G.LEGACY_SNAPSHOT_SCHEMA)
                    self.assertIn('template lacks registered extension leaf', str(caught.exception))
                    self.assertIn(expected_leaf, str(caught.exception))
            # 4. Multi-step v2 snapshot: step 0 complete, step 1 missing an extension leaf -> refuses.
            snap2 = G.Snapshot(
                np.array([0, 1], np.int32),
                np.zeros((2, 2, 2), np.bool_),
                [live_state, live_state],
                [live_public, live_public],
            )
            p2 = Path(d) / 'two_steps.npz'
            G.save_snapshot(p2, snap2, schema=G.SCHEMA, games=2)
            with np.load(p2, allow_pickle=False) as d2:
                arr2 = {k: d2[k] for k in d2.files}
            del arr2['1/state.queued_switch_target']
            p2_bad = Path(d) / 'two_steps_missing_s1.npz'
            np.savez(p2_bad, **arr2)
            with self.assertRaises(G.Refused) as caught:
                G.load_snapshot(p2_bad, state_tpl, public_tpl)
            self.assertIn('missing required leaf 1/state.queued_switch_target', str(caught.exception))

    def test_incomplete_or_malformed_current_writer_input_refuses(self):
        """Writer completeness negative control: ``save_snapshot`` must verify that every step carries the complete
        current registered extension-leaf set with declared shapes, dtypes and positive consistent batch dimensions
        BEFORE stamping or creating the output file."""
        S, P, state_tpl, public_tpl = self._templates()
        S_old = namedtuple('S_old', 'hp')
        steps = np.zeros(1, np.int32)
        req = np.zeros((1, 2, 2), np.bool_)
        hp = np.full((2, 2), 7, np.int32)
        turn = np.full((2,), 3, np.int32)
        good_state = S(hp, np.full((2, 2), -1, np.int32), np.zeros((2, 2), np.bool_))
        good_pub = P(turn)
        cases = [
            ('none_qst', G.Snapshot(steps, req, [good_state._replace(queued_switch_target=None)], [good_pub]),
             'missing required extension leaf'),
            ('none_qrs', G.Snapshot(steps, req, [good_state._replace(queued_run_switch=None)], [good_pub]),
             'missing required extension leaf'),
            ('both_none', G.Snapshot(steps, req, [S(hp, None, None)], [good_pub]),
             'missing required extension leaf'),
            ('legacy_tree_omitting_ext', G.Snapshot(steps, req, [S_old(hp)], [good_pub]),
             'missing required extension leaf'),
            ('step1_missing_ext', G.Snapshot(
                np.array([0, 1], np.int32), np.zeros((2, 2, 2), np.bool_),
                [good_state, good_state._replace(queued_run_switch=None)], [good_pub, good_pub]),
             'step 1 is missing required extension leaf'),
            ('wrong_dtype_int64', G.Snapshot(
                steps, req, [S(hp, np.full((2, 2), -1, np.int64), np.zeros((2, 2), np.bool_))], [good_pub]),
             'expected registered dtype'),
            ('wrong_dtype_float32', G.Snapshot(
                steps, req, [S(hp, np.full((2, 2), -1.0, np.float32), np.zeros((2, 2), np.bool_))], [good_pub]),
             'expected registered dtype'),
            ('wrong_dtype_int32_for_bool', G.Snapshot(
                steps, req, [S(hp, np.full((2, 2), -1, np.int32), np.zeros((2, 2), np.int32))], [good_pub]),
             'expected registered dtype'),
            ('wrong_shape_suffix', G.Snapshot(
                steps, req, [S(hp, np.full((2, 3), -1, np.int32), np.zeros((2, 2), np.bool_))], [good_pub]),
             'expected shape'),
            ('inconsistent_batch', G.Snapshot(
                steps, req, [S(hp, np.full((3, 2), -1, np.int32), np.zeros((2, 2), np.bool_))], [good_pub]),
             'disagrees with surrounding batch'),
            ('empty_batch_ext_only', G.Snapshot(
                steps, req, [S(hp, np.empty((0, 2), np.int32), np.zeros((2, 2), np.bool_))], [good_pub]),
             'batch dimension must be positive'),
            ('empty_batch_everywhere', G.Snapshot(
                steps, np.zeros((1, 0, 2), np.bool_),
                [S(np.empty((0, 2), np.int32), np.empty((0, 2), np.int32), np.empty((0, 2), np.bool_), np.empty((0, 2, 6), np.int32))],
                [P(np.empty((0,), np.int32))]),
             'batch dimension must be positive'),
            ('empty_steps', G.Snapshot(np.zeros(0, np.int32), np.zeros((0, 2, 2), np.bool_), [], []),
             'non-empty 1-D array'),
            ('step_count_mismatch', G.Snapshot(np.array([0, 1], np.int32), np.zeros((2, 2, 2), np.bool_),
                                               [good_state], [good_pub]),
             'must match 2 step'),
        ]
        with tempfile.TemporaryDirectory() as d:
            for label, bad_snap, msg in cases:
                with self.subTest(writer_case=label):
                    out = Path(d) / f'{label}.npz'
                    with self.assertRaises(G.Refused) as caught:
                        G.save_snapshot(out, bad_snap, schema=G.SCHEMA)
                    self.assertIn(msg, str(caught.exception))
                    self.assertFalse(out.exists(), f'refused save_snapshot must not write {out}')

    def test_present_extension_with_agreeing_malformed_template_and_stored_array_refuses(self):
        """Declaration-vs-template negative control: a present extension leaf whose malformed stored array AND
        caller-supplied template AGREE (wrong dtype, wrong shape suffix, inconsistent batch, or empty batch) MUST still
        refuse against the ``ADDED_LEAVES`` declaration."""
        S, P, state_tpl, public_tpl = self._templates()
        base_v2 = self._historical_arrays({'schema': G.SCHEMA, 'snapshot_schema': 'pokezero.table_gate.snapshot.v2'})
        base_v2['0/state.queued_switch_target'] = np.full((2, 2), -1, np.int32)
        base_v2['0/state.queued_run_switch'] = np.zeros((2, 2), np.bool_)
        base_v2['0/state.attract_source'] = np.full((2, 2, 6), -1, np.int32)
        agreeing_cases = (
            ('qst_int64', '0/state.queued_switch_target', 'queued_switch_target',
             np.full((2, 2), -1, np.int64), 'expected registered dtype'),
            ('qst_float32', '0/state.queued_switch_target', 'queued_switch_target',
             np.full((2, 2), -1.0, np.float32), 'expected registered dtype'),
            ('qst_bool', '0/state.queued_switch_target', 'queued_switch_target',
             np.zeros((2, 2), np.bool_), 'expected registered dtype'),
            ('qrs_int32', '0/state.queued_run_switch', 'queued_run_switch',
             np.zeros((2, 2), np.int32), 'expected registered dtype'),
            ('qst_wrong_suffix', '0/state.queued_switch_target', 'queued_switch_target',
             np.full((2, 3), -1, np.int32), 'expected shape'),
            ('qrs_wrong_rank', '0/state.queued_run_switch', 'queued_run_switch',
             np.zeros((2, 2, 1), np.bool_), 'expected shape'),
            ('qst_inconsistent_batch', '0/state.queued_switch_target', 'queued_switch_target',
             np.full((3, 2), -1, np.int32), 'disagrees with surrounding batch'),
            ('qrs_inconsistent_batch', '0/state.queued_run_switch', 'queued_run_switch',
             np.zeros((3, 2), np.bool_), 'disagrees with surrounding batch'),
            ('qst_empty_batch', '0/state.queued_switch_target', 'queued_switch_target',
             np.empty((0, 2), np.int32), 'batch dimension must be positive'),
        )
        with tempfile.TemporaryDirectory() as d:
            for label, stored_key, field_name, bad_arr, msg in agreeing_cases:
                with self.subTest(agreeing=label):
                    arrays = dict(base_v2)
                    arrays[stored_key] = bad_arr
                    bad_tpl = state_tpl._replace(**{field_name: bad_arr})
                    path = Path(d) / f'{label}.npz'
                    np.savez(path, **arrays)
                    with self.assertRaises(G.Refused) as caught:
                        G.load_snapshot(path, bad_tpl, public_tpl)
                    self.assertIn(msg, str(caught.exception))
            # Empty batch (B=0) agreeing across EVERY array (requested, hp, turn, and both extension leaves).
            with self.subTest(agreeing='all_empty_batch'):
                empty_arrays = dict(
                    steps=np.zeros(1, np.int32),
                    requested=np.zeros((1, 0, 2), np.bool_),
                    identity=_encode_identity({'schema': G.SCHEMA, 'snapshot_schema': 'pokezero.table_gate.snapshot.v2'}),
                    **{
                        '0/state.hp': np.empty((0, 2), np.int32),
                        '0/state.queued_switch_target': np.empty((0, 2), np.int32),
                        '0/state.queued_run_switch': np.empty((0, 2), np.bool_),
                        '0/public.turn': np.empty((0,), np.int32),
                    },
                )
                empty_st_tpl = S(np.empty((0, 2), np.int32), np.empty((0, 2), np.int32), np.empty((0, 2), np.bool_), np.empty((0, 2, 6), np.int32))
                empty_pub_tpl = P(np.empty((0,), np.int32))
                p_empty = Path(d) / 'all_empty.npz'
                np.savez(p_empty, **empty_arrays)
                with self.assertRaises(G.Refused) as caught:
                    G.load_snapshot(p_empty, empty_st_tpl, empty_pub_tpl)
                self.assertIn('batch dimension must be positive', str(caught.exception))
            # Historical v1 load where template extension leaf has wrong dtype, wrong shape, inconsistent or empty batch.
            v1_path = Path(d) / 'v1.npz'
            np.savez(v1_path, **self._historical_arrays())
            for label, bad_tpl, msg in (
                ('v1_tpl_int64', state_tpl._replace(queued_switch_target=np.full((2, 2), -1, np.int64)),
                 'expected registered dtype'),
                ('v1_tpl_wrong_suffix', state_tpl._replace(queued_switch_target=np.full((2, 3), -1, np.int32)),
                 'expected shape'),
                ('v1_tpl_inconsistent_batch', state_tpl._replace(queued_switch_target=np.full((3, 2), -1, np.int32)),
                 'disagrees with surrounding batch'),
                ('v1_tpl_empty_batch', state_tpl._replace(queued_switch_target=np.empty((0, 2), np.int32)),
                 'batch dimension must be positive'),
            ):
                with self.subTest(v1_malformed_tpl=label):
                    with self.assertRaises(G.Refused) as caught:
                        G.load_snapshot(v1_path, bad_tpl, public_tpl, expected_schema=G.LEGACY_SNAPSHOT_SCHEMA)
                    self.assertIn(msg, str(caught.exception))

    def test_present_added_leaf_with_wrong_dtype_or_shape_refuses(self):
        _, _, state_tpl, public_tpl = self._templates()
        base_v2 = self._historical_arrays({'schema': G.SCHEMA, 'snapshot_schema': 'pokezero.table_gate.snapshot.v2'})
        base_v2['0/state.queued_switch_target'] = np.full((2, 2), -1, np.int32)
        base_v2['0/state.queued_run_switch'] = np.zeros((2, 2), np.bool_)
        base_v2['0/state.attract_source'] = np.full((2, 2, 6), -1, np.int32)
        cases = (
            ('0/state.queued_switch_target', np.full((2, 2), -1, np.int64), 'expected registered dtype'),
            ('0/state.queued_switch_target', np.full((2, 2), False, np.bool_), 'expected registered dtype'),
            ('0/state.queued_switch_target', np.full((2, 3), -1, np.int32), 'expected shape'),
            ('0/state.queued_run_switch', np.zeros((2, 2), np.int32), 'expected registered dtype'),
            ('0/state.queued_run_switch', np.zeros((2, 2), np.uint8), 'expected registered dtype'),
            ('0/state.queued_run_switch', np.zeros((2, 3), np.bool_), 'expected shape'),
            ('0/state.hp', np.full((2, 2), 7, np.int64), 'differs from the template'),
        )
        for key, bad, msg in cases:
            with self.subTest(key=key, shape=bad.shape, dtype=str(bad.dtype)), tempfile.TemporaryDirectory() as d:
                arrays = dict(base_v2)
                arrays[key] = bad
                path = Path(d) / 'bad.npz'
                np.savez(path, **arrays)
                with self.assertRaises(G.Refused) as caught:
                    G.load_snapshot(path, state_tpl, public_tpl)
                self.assertIn(msg, str(caught.exception))
        # Historical v1 load against a template whose added leaf disagrees with ADDED_LEAVES also refuses.
        S = type(state_tpl)
        bad_tpl = S(state_tpl.hp, np.full((2, 2), -1, np.int64), state_tpl.queued_run_switch)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'v1.npz'
            np.savez(path, **self._historical_arrays())
            with self.assertRaises(G.Refused) as caught:
                G.load_snapshot(path, bad_tpl, public_tpl, expected_schema=G.LEGACY_SNAPSHOT_SCHEMA)
            self.assertIn('ADDED_LEAVES', str(caught.exception))
            self.assertIn('expected registered dtype', str(caught.exception))

    def test_digests_omit_only_neutral_added_leaves_and_refuse_malformed_extensions(self):
        """Finding C checks:
        - Legacy stream preserved identically for neutral extension leaves (fill -1 int32, False bool).
        - Integer 0 (both partial and all-zeros) in a leaf registered with fill -1 is LIVE and hashed.
        - Changed public carry changes snapshot_digest and discrete_snapshot_digest.
        - Wrong dtype (including float32!), wrong shape suffix, empty batch (0, 2), and inconsistent batch size all
          REFUSE (``Refused``) in ``_digest``, ``snapshot_digest``, and ``discrete_snapshot_digest``."""
        S_old = namedtuple('S_old', 'hp')
        S_new, P, _, _ = self._templates()
        hp = np.full((2, 2), 7, np.int32)
        turn = np.full((2,), 3, np.int32)
        steps, req = np.zeros(1, np.int32), np.zeros((1, 2, 2), np.bool_)
        old_state = S_old(hp)
        none_state = S_new(hp, None, None)
        neutral_state = S_new(hp, np.full((2, 2), -1, np.int32), np.zeros((2, 2), np.bool_))
        old_snap = G.Snapshot(steps, req, [old_state], [P(turn)])
        none_snap = G.Snapshot(steps, req, [none_state], [P(turn)])
        neutral_snap = G.Snapshot(steps, req, [neutral_state], [P(turn)])
        # Legacy stream preserved identically for neutral extension leaves (and None representation) across all three digests.
        self.assertEqual(G.snapshot_digest(neutral_snap), G.snapshot_digest(old_snap))
        self.assertEqual(G._digest(neutral_state), G._digest(old_state))
        self.assertEqual(discrete_snapshot_digest(neutral_snap), discrete_snapshot_digest(old_snap))
        self.assertEqual(G.snapshot_digest(none_snap), G.snapshot_digest(old_snap))
        self.assertEqual(G._digest(none_state), G._digest(old_state))
        self.assertEqual(discrete_snapshot_digest(none_snap), discrete_snapshot_digest(old_snap))
        # Integer 0 in a fill=-1 leaf (both single 0 and all-zeros!) and True in bool leaf are LIVE and hashed.
        single_zero_qst = S_new(hp, np.array([[0, -1], [-1, -1]], np.int32), np.zeros((2, 2), np.bool_))
        all_zero_qst = S_new(hp, np.zeros((2, 2), np.int32), np.zeros((2, 2), np.bool_))
        non_neutral_qrs = S_new(hp, np.full((2, 2), -1, np.int32), np.array([[True, False], [False, False]], np.bool_))
        for label, changed in (('single_zero_in_minus1_leaf', single_zero_qst),
                               ('all_zeros_in_minus1_leaf', all_zero_qst),
                               ('true_in_bool_leaf', non_neutral_qrs)):
            with self.subTest(live=label):
                changed_snap = G.Snapshot(steps, req, [changed], [P(turn)])
                self.assertNotEqual(G.snapshot_digest(changed_snap), G.snapshot_digest(old_snap))
                self.assertNotEqual(G._digest(changed), G._digest(old_state))
                self.assertNotEqual(discrete_snapshot_digest(changed_snap), discrete_snapshot_digest(old_snap))
        # Changed public carry changes snapshot_digest and discrete_snapshot_digest.
        changed_pub = G.Snapshot(steps, req, [neutral_state], [P(np.array([3, 4], np.int32))])
        self.assertNotEqual(G.snapshot_digest(changed_pub), G.snapshot_digest(neutral_snap))
        self.assertNotEqual(discrete_snapshot_digest(changed_pub), discrete_snapshot_digest(neutral_snap))
        # Wrong dtype (including float32!), wrong shape suffix, empty batch, and inconsistent batch ALL REFUSE.
        bad_states = [
            ('float32_dtype', S_new(hp, np.full((2, 2), -1.0, np.float32), np.zeros((2, 2), np.bool_)), 'expected registered dtype'),
            ('int64_dtype', S_new(hp, np.full((2, 2), -1, np.int64), np.zeros((2, 2), np.bool_)), 'expected registered dtype'),
            ('bool_for_int32', S_new(hp, np.zeros((2, 2), np.bool_), np.zeros((2, 2), np.bool_)), 'expected registered dtype'),
            ('int32_for_bool', S_new(hp, np.full((2, 2), -1, np.int32), np.zeros((2, 2), np.int32)), 'expected registered dtype'),
            ('wrong_suffix', S_new(hp, np.full((2, 3), -1, np.int32), np.zeros((2, 2), np.bool_)), 'expected shape'),
            ('empty_batch', S_new(hp, np.empty((0, 2), np.int32), np.zeros((2, 2), np.bool_)), 'batch dimension must be positive'),
            ('inconsistent_batch', S_new(hp, np.full((3, 2), -1, np.int32), np.zeros((2, 2), np.bool_)), 'disagrees with surrounding batch'),
        ]
        for label, bad_st, msg in bad_states:
            bad_snap = G.Snapshot(steps, req, [bad_st], [P(turn)])
            with self.subTest(bad_ext=label):
                with self.assertRaises(G.Refused) as c1:
                    G._digest(bad_st)
                self.assertIn(msg, str(c1.exception))
                with self.assertRaises(G.Refused) as c2:
                    G.snapshot_digest(bad_snap)
                self.assertIn(msg, str(c2.exception))
                with self.assertRaises(G.Refused) as c3:
                    discrete_snapshot_digest(bad_snap)
                self.assertIn(msg, str(c3.exception))
        # Empty batch on EVERY leaf (including requested=(1, 0, 2)) also refuses.
        empty_st = S_new(np.empty((0, 2), np.int32), np.empty((0, 2), np.int32), np.empty((0, 2), np.bool_), np.empty((0, 2, 6), np.int32))
        empty_snap = G.Snapshot(steps, np.zeros((1, 0, 2), np.bool_), [empty_st], [P(np.empty((0,), np.int32))])
        for fn, arg in ((G._digest, empty_st), (G.snapshot_digest, empty_snap), (discrete_snapshot_digest, empty_snap)):
            with self.assertRaises(G.Refused) as caught:
                fn(arg)
            self.assertIn('batch dimension must be positive', str(caught.exception))

    def test_attract_source_leaf_is_required_neutral_filled_historically_and_hashed_when_live(self):
        """PR 3's infatuation source: registered with neutral -1 (shape (2, 6), int32); a historical v1 snapshot loads it
        neutral; a current snapshot without it, partial, None, wrong dtype or shape, or an inconsistent batch refuses;
        one non-neutral source moves both digests; a slot swap and a removal are each caught. The digest's neutral
        omission is not a validator of the source-bit relation (tested in the engine and the comparators)."""
        self.assertEqual(tuple(G.ADDED_LEAVES['state.attract_source']), ('state.attract_source', (2, 6), 'int32', -1))
        self.assertIn('state.attract_source', G.SNAPSHOT_SCHEMAS[G.LEGACY_SNAPSHOT_SCHEMA].omitted_leaves)
        self.assertNotIn('state.attract_source', G.SNAPSHOT_SCHEMAS[G.CURRENT_SNAPSHOT_SCHEMA].omitted_leaves)
        S, P, state_tpl, public_tpl = self._templates()
        hp = np.full((2, 2), 7, np.int32); qst = np.full((2, 2), -1, np.int32); qrs = np.zeros((2, 2), np.bool_)
        steps, req, pub = np.zeros(1, np.int32), np.zeros((1, 2, 2), np.bool_), P(np.full((2,), 3, np.int32))
        def snap(source):
            return G.Snapshot(steps, req, [S(hp, qst, qrs, source)], [pub])
        neutral = np.full((2, 2, 6), -1, np.int32)
        live = neutral.copy(); live[1, 0, 2] = 4
        swapped = neutral.copy(); swapped[1, 0, 3] = 4
        other = neutral.copy(); other[1, 0, 2] = 5
        digests = {}
        for label, source in (('neutral', neutral), ('live', live), ('swapped', swapped), ('other', other)):
            digests[label] = (G.snapshot_digest(snap(source)), discrete_snapshot_digest(snap(source)))
        for label in ('live', 'swapped', 'other'):
            with self.subTest(changed=label):
                self.assertNotEqual(digests[label][0], digests['neutral'][0])
                self.assertNotEqual(digests[label][1], digests['neutral'][1])
        self.assertNotEqual(digests['live'][0], digests['swapped'][0]); self.assertNotEqual(digests['live'][1], digests['swapped'][1])
        self.assertNotEqual(digests['live'][0], digests['other'][0]); self.assertNotEqual(digests['live'][1], digests['other'][1])
        # removal: the live source back to neutral equals the neutral digest, distinct from the live one (caught)
        self.assertEqual(G.snapshot_digest(snap(neutral.copy())), digests['neutral'][0])
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'live.npz'
            G.save_snapshot(path, snap(live), schema=G.SCHEMA, games=2)
            loaded, _ = G.load_snapshot(path, state_tpl, public_tpl)
            self.assertEqual(loaded.states[0].attract_source.dtype, np.dtype('int32'))
            self.assertEqual(loaded.states[0].attract_source.tolist(), live.tolist())
            with np.load(path, allow_pickle=False) as data:
                full = {k: data[k] for k in data.files}
            stripped = {k: v for k, v in full.items() if k != '0/state.attract_source'}
            out = Path(d) / 'stripped.npz'; np.savez(out, **stripped)
            with self.assertRaises(G.Refused) as caught:
                G.load_snapshot(out, state_tpl, public_tpl)
            self.assertIn('missing required leaf 0/state.attract_source', str(caught.exception))
            for label, bad, msg in (('int64', live.astype(np.int64), 'expected registered dtype'),
                                    ('wrong_suffix', np.full((2, 2), -1, np.int32), 'expected shape'),
                                    ('inconsistent_batch', np.full((3, 2, 6), -1, np.int32), 'disagrees with surrounding batch')):
                with self.subTest(bad=label):
                    tampered = dict(full); tampered['0/state.attract_source'] = bad
                    out = Path(d) / f'bad_{label}.npz'; np.savez(out, **tampered)
                    with self.assertRaises(G.Refused) as caught:
                        G.load_snapshot(out, state_tpl, public_tpl)
            with self.assertRaises(G.Refused):
                G.save_snapshot(Path(d) / 'none.npz', snap(None), schema=G.SCHEMA, games=2)
            # Historical v1 (no attract_source anywhere): neutral -1 fill.
            hist = Path(d) / 'hist.npz'; np.savez(hist, **self._historical_arrays({'schema': G.SCHEMA, 'games': 2}))
            old, _ = G.load_snapshot(hist, state_tpl, public_tpl, expected_schema=G.LEGACY_SNAPSHOT_SCHEMA)
            self.assertEqual(old.states[0].attract_source.dtype, np.dtype('int32'))
            self.assertEqual(old.states[0].attract_source.tolist(), neutral.tolist())

    def test_swapped_same_shape_extension_leaves_produce_distinct_digests(self):
        """Negative control: two registered extension leaves of identical shape and dtype (e.g. reflect_turns and
        light_screen_turns, both int32 (2,) fill 0) MUST produce distinct digests when their non-neutral value moves
        from one leaf to the other, in ``_digest``, ``snapshot_digest`` and ``discrete_snapshot_digest``."""
        S_old = namedtuple('S_old', 'hp')
        S_ext = namedtuple('S_ext', 'hp reflect_turns light_screen_turns')
        P_old = namedtuple('P_old', 'turn')
        P_ext = namedtuple('P_ext', 'turn side_screens')
        custom_prescribed = (
            ('state.reflect_turns', (2,), 'int32', 0),
            ('state.light_screen_turns', (2,), 'int32', 0),
            ('public.side_screens', (2, 2), 'int32', 0),
        )
        custom_leaves = MappingProxyType({
            'state.reflect_turns': G.make_added_leaf('state.reflect_turns', (2,), 'int32', 0),
            'state.light_screen_turns': G.make_added_leaf('state.light_screen_turns', (2,), 'int32', 0),
            'public.side_screens': G.make_added_leaf('public.side_screens', (2, 2), 'int32', 0),
        })
        hp = np.full((2, 2), 7, np.int32)
        turn = np.full((2,), 3, np.int32)
        zeros_s = np.zeros((2, 2), np.int32)
        active_s = np.array([[4, 0], [0, 0]], np.int32)
        zeros_p = np.zeros((2, 2, 2), np.int32)
        active_p = np.zeros((2, 2, 2), np.int32)
        active_p[0, 0, 0] = 4
        steps, req = np.zeros(1, np.int32), np.zeros((1, 2, 2), np.bool_)
        with mock.patch.multiple(G, _PRESCRIBED_ADDED_LEAVES=custom_prescribed, ADDED_LEAVES=custom_leaves):
            old_snap = G.Snapshot(steps, req, [S_old(hp)], [P_old(turn)])
            neutral_snap = G.Snapshot(steps, req, [S_ext(hp, zeros_s, zeros_s)], [P_ext(turn, zeros_p)])
            self.assertEqual(G.snapshot_digest(neutral_snap), G.snapshot_digest(old_snap))
            self.assertEqual(G._digest(S_ext(hp, zeros_s, zeros_s)), G._digest(S_old(hp)))
            self.assertEqual(discrete_snapshot_digest(neutral_snap), discrete_snapshot_digest(old_snap))
            state_reflect = S_ext(hp, active_s, zeros_s)
            state_screen = S_ext(hp, zeros_s, active_s)
            snap_reflect = G.Snapshot(steps, req, [state_reflect], [P_ext(turn, zeros_p)])
            snap_screen = G.Snapshot(steps, req, [state_screen], [P_ext(turn, zeros_p)])
            self.assertNotEqual(G._digest(state_reflect), G._digest(state_screen))
            self.assertNotEqual(G.snapshot_digest(snap_reflect), G.snapshot_digest(snap_screen))
            self.assertNotEqual(discrete_snapshot_digest(snap_reflect), discrete_snapshot_digest(snap_screen))
            snap_pub = G.Snapshot(steps, req, [S_ext(hp, zeros_s, zeros_s)], [P_ext(turn, active_p)])
            self.assertNotEqual(G.snapshot_digest(snap_pub), G.snapshot_digest(old_snap))
            self.assertNotEqual(discrete_snapshot_digest(snap_pub), discrete_snapshot_digest(old_snap))
            self.assertNotEqual(G._digest(P_ext(turn, active_p)), G._digest(P_old(turn)))
            # Step-index binding even with zero legacy leaves.
            S_only = namedtuple('S_only', 'reflect_turns')
            P_empty = namedtuple('P_empty', ())
            steps2, req2 = np.array([0, 1], np.int32), np.zeros((2, 2, 2), np.bool_)
            snap_step0 = G.Snapshot(steps2, req2, [S_only(active_s), S_only(zeros_s)], [P_empty(), P_empty()])
            snap_step1 = G.Snapshot(steps2, req2, [S_only(zeros_s), S_only(active_s)], [P_empty(), P_empty()])
            self.assertNotEqual(G.snapshot_digest(snap_step0), G.snapshot_digest(snap_step1))
            self.assertNotEqual(discrete_snapshot_digest(snap_step0), discrete_snapshot_digest(snap_step1))
        _assert_registry_identities_restored()
        # Ambiguous bare untyped tree refuses when both state.dup and public.dup exist, while snapshots resolve by prefix.
        dup_prescribed = (('state.dup', (2,), 'int32', 0), ('public.dup', (2,), 'int32', 0))
        dup_leaves = MappingProxyType({
            'state.dup': G.make_added_leaf('state.dup', (2,), 'int32', 0),
            'public.dup': G.make_added_leaf('public.dup', (2,), 'int32', 0),
        })
        T_dup = namedtuple('T_dup', 'dup')
        with mock.patch.multiple(G, _PRESCRIBED_ADDED_LEAVES=dup_prescribed, ADDED_LEAVES=dup_leaves):
            with self.assertRaises(G.Refused) as caught:
                G._digest(T_dup(zeros_s))
            self.assertIn('ambiguous added leaf path', str(caught.exception))
            s_a = G.Snapshot(steps, req, [T_dup(active_s)], [T_dup(zeros_s)])
            s_b = G.Snapshot(steps, req, [T_dup(zeros_s)], [T_dup(active_s)])
            self.assertNotEqual(G.snapshot_digest(s_a), G.snapshot_digest(s_b))
            self.assertNotEqual(discrete_snapshot_digest(s_a), discrete_snapshot_digest(s_b))
        _assert_registry_identities_restored()

    def test_nested_and_cross_prefix_same_name_impostors_never_match(self):
        """Full-path matching only: a nested field with the same attribute name, a dict entry with the same key, and
        a cross-prefix leaf (a ``state.*`` leaf inside ``public`` or a ``public.*`` leaf inside ``state``) must NEVER
        be skipped as neutral added leaves."""
        S_old = namedtuple('S_old', 'hp')
        Sub = namedtuple('Sub', 'queued_switch_target')
        S_nested = namedtuple('S_nested', 'hp sub')
        P_plain = namedtuple('P_plain', 'turn')
        P_impostor = namedtuple('P_impostor', 'turn queued_switch_target')
        hp = np.full((2, 2), 7, np.int32)
        turn = np.full((2,), 3, np.int32)
        neutral_qst = np.full((2, 2), -1, np.int32)
        steps, req = np.zeros(1, np.int32), np.zeros((1, 2, 2), np.bool_)
        base_state = S_old(hp)
        nested_state = S_nested(hp, Sub(neutral_qst))
        base_snap = G.Snapshot(steps, req, [base_state], [P_plain(turn)])
        nested_snap = G.Snapshot(steps, req, [nested_state], [P_plain(turn)])
        self.assertNotEqual(G._digest(nested_state), G._digest(base_state))
        self.assertNotEqual(G.snapshot_digest(nested_snap), G.snapshot_digest(base_snap))
        self.assertNotEqual(discrete_snapshot_digest(nested_snap), discrete_snapshot_digest(base_snap))
        self.assertNotEqual(G._digest({'hp': hp, 'queued_switch_target': neutral_qst}), G._digest({'hp': hp}))
        cross_pub_snap = G.Snapshot(steps, req, [base_state], [P_impostor(turn, neutral_qst)])
        self.assertNotEqual(G.snapshot_digest(cross_pub_snap), G.snapshot_digest(base_snap))
        self.assertNotEqual(discrete_snapshot_digest(cross_pub_snap), discrete_snapshot_digest(base_snap))
        S_cross = namedtuple('S_cross', 'hp side_screens')
        custom_prescribed = (('public.side_screens', (2, 2), 'int32', 0),)
        custom_leaves = MappingProxyType({
            'public.side_screens': G.make_added_leaf('public.side_screens', (2, 2), 'int32', 0),
        })
        with mock.patch.multiple(G, _PRESCRIBED_ADDED_LEAVES=custom_prescribed, ADDED_LEAVES=custom_leaves):
            cross_state_snap = G.Snapshot(steps, req, [S_cross(hp, np.zeros((2, 2, 2), np.int32))], [P_plain(turn)])
            self.assertNotEqual(G.snapshot_digest(cross_state_snap), G.snapshot_digest(base_snap))
            self.assertNotEqual(discrete_snapshot_digest(cross_state_snap), discrete_snapshot_digest(base_snap))
        _assert_registry_identities_restored()

    def test_no_reachable_mutable_backing_dict_and_prescribed_registry_negatives(self):
        """Finding B checks: no reachable mutable backing dict in ``gpu_engine.table_gate``, and missing-key,
        extra-key, changed-fill, changed-dtype, changed-shape, changed-omission-set, key/path disagreement, and
        retained-name substitution ALL refuse."""
        # 1. No module global in gpu_engine.table_gate is a mutable dict containing any registered leaf/schema/fixture key.
        registered_keys = set(G.ADDED_LEAVES) | set(G.SNAPSHOT_SCHEMAS) | set(G.TRUSTED_HISTORICAL_FIXTURES)
        for attr, val in vars(G).items():
            if type(val) is dict:
                self.assertFalse(registered_keys & set(val),
                                 f'module global {attr} is a reachable mutable dict holding registered keys')
        # 2. Prescribed ADDED_LEAVES negatives (exact keys + field-by-field values).
        qst = G.make_added_leaf('state.queued_switch_target', (2,), 'int32', -1)
        qrs = G.make_added_leaf('state.queued_run_switch', (2,), 'bool', False)
        leaf_negatives = [
            ('missing_key', MappingProxyType({'state.queued_switch_target': qst})),
            ('extra_key', MappingProxyType({
                'state.queued_switch_target': qst,
                'state.queued_run_switch': qrs,
                'state.extra_leaf': G.make_added_leaf('state.extra_leaf', (2,), 'int32', 0),
            })),
            ('changed_fill_retained_name', MappingProxyType({
                'state.queued_switch_target': G.make_added_leaf('state.queued_switch_target', (2,), 'int32', 4),
                'state.queued_run_switch': qrs,
            })),
            ('changed_bool_fill_retained_name', MappingProxyType({
                'state.queued_switch_target': qst,
                'state.queued_run_switch': G.make_added_leaf('state.queued_run_switch', (2,), 'bool', True),
            })),
            ('changed_dtype', MappingProxyType({
                'state.queued_switch_target': G.make_added_leaf('state.queued_switch_target', (2,), 'int64', -1),
                'state.queued_run_switch': qrs,
            })),
            ('changed_shape', MappingProxyType({
                'state.queued_switch_target': G.make_added_leaf('state.queued_switch_target', (3,), 'int32', -1),
                'state.queued_run_switch': qrs,
            })),
            ('key_path_disagreement', MappingProxyType({
                'state.queued_switch_target': qrs,
                'state.queued_run_switch': qst,
            })),
        ]
        for label, bad_reg in leaf_negatives:
            with self.subTest(leaf_registry=label):
                with self.assertRaises(G.Refused):
                    G.validate_added_leaves(bad_reg)
        # 3. Prescribed SNAPSHOT_SCHEMAS negatives (missing/extra key, changed omission set on v1 or v2).
        v1 = G.make_snapshot_schema('pokezero.table_gate.snapshot.v1',
                                    ('state.queued_run_switch', 'state.queued_switch_target'))
        v2 = G.make_snapshot_schema('pokezero.table_gate.snapshot.v2', ())
        schema_negatives = [
            ('missing_v1', MappingProxyType({v2.name: v2})),
            ('extra_v99', MappingProxyType({
                v1.name: v1, v2.name: v2,
                'pokezero.table_gate.snapshot.v99': G.make_snapshot_schema('pokezero.table_gate.snapshot.v99', ()),
            })),
            ('changed_v1_omission_set', MappingProxyType({
                v1.name: G.make_snapshot_schema(v1.name, ('state.queued_switch_target',)),
                v2.name: v2,
            })),
            ('changed_v2_omission_set_nonempty', MappingProxyType({
                v1.name: v1,
                v2.name: G.make_snapshot_schema(v2.name, ('state.queued_switch_target',)),
            })),
            ('key_name_disagreement', MappingProxyType({v1.name: v2, v2.name: v1})),
        ]
        for label, bad_schemas in schema_negatives:
            with self.subTest(schema_registry=label):
                with self.assertRaises(G.Refused):
                    G.validate_snapshot_schemas(bad_schemas)
        # 4. Prescribed TRUSTED_HISTORICAL_FIXTURES negatives.
        canon_sha = 'c754f58c164c8eaa0b76ee853e49f2b52886b78021ffc52f05698a607398ced9'
        other_sha = 'a' * 64
        fixture_negatives = [
            ('extra_fixture', MappingProxyType({
                canon_sha: G.make_trusted_historical_fixture(canon_sha, v1.name),
                other_sha: G.make_trusted_historical_fixture(other_sha, v1.name),
            })),
            ('replaced_sha', MappingProxyType({
                other_sha: G.make_trusted_historical_fixture(other_sha, v1.name),
            })),
            ('non_historical_schema_v2', MappingProxyType({
                canon_sha: G.make_trusted_historical_fixture(canon_sha, v2.name),
            })),
            ('key_sha_disagreement', MappingProxyType({
                other_sha: G.make_trusted_historical_fixture(canon_sha, v1.name),
            })),
        ]
        for label, bad_fix in fixture_negatives:
            with self.subTest(fixture_registry=label):
                with self.assertRaises(G.Refused):
                    G.validate_trusted_historical_fixtures(bad_fix)

    def test_immutable_record_validator_checklist_and_introspective_adversary(self):
        """Full WORKER-RULES.md immutable-record validator checklist (rules 1-9) and introspective adversary test
        covering ``AddedLeaf``/``ADDED_LEAVES``, ``SnapshotSchema``/``SNAPSHOT_SCHEMAS``, and
        ``TrustedHistoricalFixture``/``TRUSTED_HISTORICAL_FIXTURES`` plus an explicit classification table of EVERY
        public callable in ``gpu_engine.table_gate``."""
        class _StrSub(str):
            pass

        class _ListSub(list):
            pass

        class _TupleSub(tuple):
            pass

        class _DictSub(dict):
            pass

        class _LeafSub(G.AddedLeaf):
            __slots__ = ()

        class _SchemaSub(G.SnapshotSchema):
            __slots__ = ()

        class _FixtureSub(G.TrustedHistoricalFixture):
            __slots__ = ()

        canon_sha = 'c754f58c164c8eaa0b76ee853e49f2b52886b78021ffc52f05698a607398ced9'
        v1_omitted = ('state.attract_source', 'state.queued_run_switch', 'state.queued_switch_target')

        # ------------------------------------------------------------------ independent expectations
        self.assertIs(type(G.ADDED_LEAVES), MappingProxyType)
        self.assertEqual(set(G.ADDED_LEAVES), {'state.queued_switch_target', 'state.queued_run_switch', 'state.attract_source'})
        for path, suffix, dtype, fill in (
            ('state.queued_switch_target', (2,), 'int32', -1),
            ('state.queued_run_switch', (2,), 'bool', False),
            ('state.attract_source', (2, 6), 'int32', -1),
        ):
            rec = G.ADDED_LEAVES[path]
            self.assertIs(type(rec), G.AddedLeaf)
            self.assertEqual((rec.path, rec.shape_suffix, rec.dtype, rec.fill), (path, suffix, dtype, fill))
            self.assertIs(type(rec.fill), type(fill))
            self.assertEqual(G.get_added_leaf(path), G.make_added_leaf(path, suffix, dtype, fill))
            with self.assertRaises(TypeError):
                vars(rec).update({'fill': 0})
            with self.assertRaises(AttributeError):
                object.__setattr__(rec, 'fill', 0)
            with self.assertRaises(TypeError):
                rec.__init__(path, suffix, dtype, fill)
            with self.assertRaises(AttributeError):
                rec.fill = 0
            with self.assertRaises(TypeError):
                rec[0] = 'state.other'
            with self.assertRaises(G.Refused):
                rec._replace(path='bad')
            with self.assertRaises(G.Refused):
                rec._replace(unknown=1)
        with self.assertRaises(TypeError):
            G.ADDED_LEAVES['state.x'] = G.make_added_leaf('state.x', (2,), 'int32', 0)
        with self.assertRaises(TypeError):
            vars(G.ADDED_LEAVES)
        with self.assertRaises(AttributeError):
            object.__setattr__(G.ADDED_LEAVES, 'x', 1)
        with self.assertRaises(TypeError):
            G.make_added_leaf('state.x', (2,), 'int32')
        # Forged bool-as-int record must NOT compare equal or hash equal to a valid int record (Rule 9).
        int_zero = G.make_added_leaf('state.x', (2,), 'int32', 0)
        forged_false_fill = tuple.__new__(G.AddedLeaf, ('state.x', (2,), 'int32', False))
        for bad_cmp in (forged_false_fill, tuple.__new__(G.AddedLeaf, ('state.x', (2,), 'int32', True))):
            with self.assertRaises(G.Refused):
                _ = int_zero == bad_cmp
            with self.assertRaises(G.Refused):
                _ = bad_cmp == int_zero
            with self.assertRaises(G.Refused):
                hash(bad_cmp)

        self.assertIs(type(G.SNAPSHOT_SCHEMAS), MappingProxyType)
        self.assertEqual(G.LEGACY_SNAPSHOT_SCHEMA, 'pokezero.table_gate.snapshot.v1')
        self.assertEqual(G.CURRENT_SNAPSHOT_SCHEMA, 'pokezero.table_gate.snapshot.v2')
        self.assertEqual(set(G.SNAPSHOT_SCHEMAS), {
            'pokezero.table_gate.snapshot.v1',
            'pokezero.table_gate.snapshot.v2',
        })
        for name, omitted in (
            ('pokezero.table_gate.snapshot.v1', v1_omitted),
            ('pokezero.table_gate.snapshot.v2', ()),
        ):
            srec = G.SNAPSHOT_SCHEMAS[name]
            self.assertIs(type(srec), G.SnapshotSchema)
            self.assertEqual((srec.name, srec.omitted_leaves), (name, omitted))
            self.assertEqual(G.get_snapshot_schema(name), G.make_snapshot_schema(name, omitted))
            with self.assertRaises(TypeError):
                vars(srec).update({'name': 'x'})
            with self.assertRaises(AttributeError):
                object.__setattr__(srec, 'name', 'x')
            with self.assertRaises(TypeError):
                srec.__init__(name, omitted)
            with self.assertRaises(AttributeError):
                srec.name = 'x'
            with self.assertRaises(TypeError):
                srec[0] = 'x'
            with self.assertRaises(G.Refused):
                srec._replace(name='bad')
            with self.assertRaises(G.Refused):
                srec._replace(unknown=1)
        with self.assertRaises(TypeError):
            G.SNAPSHOT_SCHEMAS['pokezero.table_gate.snapshot.v9'] = G.make_snapshot_schema(
                'pokezero.table_gate.snapshot.v9', ())
        with self.assertRaises(TypeError):
            vars(G.SNAPSHOT_SCHEMAS)
        with self.assertRaises(AttributeError):
            object.__setattr__(G.SNAPSHOT_SCHEMAS, 'x', 1)
        with self.assertRaises(TypeError):
            G.make_snapshot_schema('pokezero.table_gate.snapshot.v9')

        self.assertIs(type(G.TRUSTED_HISTORICAL_FIXTURES), MappingProxyType)
        self.assertEqual(set(G.TRUSTED_HISTORICAL_FIXTURES), {canon_sha})
        frec = G.TRUSTED_HISTORICAL_FIXTURES[canon_sha]
        self.assertIs(type(frec), G.TrustedHistoricalFixture)
        self.assertEqual((frec.fixture_sha256, frec.schema_name), (canon_sha, 'pokezero.table_gate.snapshot.v1'))
        self.assertEqual(G.get_trusted_historical_fixture(canon_sha),
                         G.make_trusted_historical_fixture(canon_sha, 'pokezero.table_gate.snapshot.v1'))
        with self.assertRaises(TypeError):
            vars(frec).update({'schema_name': 'x'})
        with self.assertRaises(AttributeError):
            object.__setattr__(frec, 'schema_name', 'x')
        with self.assertRaises(TypeError):
            frec.__init__(canon_sha, 'pokezero.table_gate.snapshot.v1')
        with self.assertRaises(AttributeError):
            frec.schema_name = 'x'
        with self.assertRaises(TypeError):
            frec[0] = '0' * 64
        with self.assertRaises(G.Refused):
            frec._replace(fixture_sha256='bad')
        with self.assertRaises(G.Refused):
            frec._replace(unknown=1)
        with self.assertRaises(TypeError):
            G.TRUSTED_HISTORICAL_FIXTURES['0' * 64] = frec
        with self.assertRaises(TypeError):
            vars(G.TRUSTED_HISTORICAL_FIXTURES)
        with self.assertRaises(AttributeError):
            object.__setattr__(G.TRUSTED_HISTORICAL_FIXTURES, 'x', 1)
        with self.assertRaises(TypeError):
            G.make_trusted_historical_fixture(canon_sha)

        # Positive resolve_snapshot_schema lookups.
        self.assertEqual(G.resolve_snapshot_schema({'snapshot_schema': 'pokezero.table_gate.snapshot.v2'}),
                         G.make_snapshot_schema('pokezero.table_gate.snapshot.v2', ()))
        self.assertEqual(
            G.resolve_snapshot_schema({'schema': G.SCHEMA}, expected_schema='pokezero.table_gate.snapshot.v1'),
            G.make_snapshot_schema('pokezero.table_gate.snapshot.v1', v1_omitted))

        # ------------------------------------------------------------------ malformed generators
        extra_leaf_mut = ['mutable']
        over_long_leaf = tuple.__new__(G.AddedLeaf, ('state.queued_switch_target', (2,), 'int32', -1, extra_leaf_mut))
        over_long_leaf_after = tuple.__new__(G.AddedLeaf, ('state.queued_switch_target', (2,), 'int32', -1, extra_leaf_mut))
        extra_leaf_mut.append('changed')
        malformed_leaves = [
            ('subclass', tuple.__new__(_LeafSub, ('state.queued_switch_target', (2,), 'int32', -1))),
            ('plain_tuple', ('state.queued_switch_target', (2,), 'int32', -1)),
            ('over_long_before', over_long_leaf),
            ('over_long_after', over_long_leaf_after),
            ('shortened', tuple.__new__(G.AddedLeaf, ('state.queued_switch_target', (2,), 'int32'))),
            ('userstring_path', tuple.__new__(G.AddedLeaf, (UserString('state.queued_switch_target'), (2,), 'int32', -1))),
            ('strsub_path', tuple.__new__(G.AddedLeaf, (_StrSub('state.queued_switch_target'), (2,), 'int32', -1))),
            ('userstring_dtype', tuple.__new__(G.AddedLeaf, ('state.queued_switch_target', (2,), UserString('int32'), -1))),
            ('strsub_dtype', tuple.__new__(G.AddedLeaf, ('state.queued_switch_target', (2,), _StrSub('int32'), -1))),
            ('bool_in_int_fill', tuple.__new__(G.AddedLeaf, ('state.queued_switch_target', (2,), 'int32', False))),
            ('int_in_bool_fill', tuple.__new__(G.AddedLeaf, ('state.queued_run_switch', (2,), 'bool', 0))),
            ('bool_in_shape', tuple.__new__(G.AddedLeaf, ('state.queued_switch_target', (True,), 'int32', -1))),
            ('list_shape', tuple.__new__(G.AddedLeaf, ('state.queued_switch_target', [2], 'int32', -1))),
            ('listsub_shape', tuple.__new__(G.AddedLeaf, ('state.queued_switch_target', _ListSub([2]), 'int32', -1))),
            ('tuplesub_shape', tuple.__new__(G.AddedLeaf, ('state.queued_switch_target', _TupleSub((2,)), 'int32', -1))),
            ('empty_shape', tuple.__new__(G.AddedLeaf, ('state.queued_switch_target', (), 'int32', -1))),
            ('zero_dim', tuple.__new__(G.AddedLeaf, ('state.queued_switch_target', (0,), 'int32', -1))),
            ('neg_dim', tuple.__new__(G.AddedLeaf, ('state.queued_switch_target', (-2,), 'int32', -1))),
            ('bad_prefix', tuple.__new__(G.AddedLeaf, ('other.x', (2,), 'int32', -1))),
            ('empty_name', tuple.__new__(G.AddedLeaf, ('state.', (2,), 'int32', -1))),
            ('nul_in_path', tuple.__new__(G.AddedLeaf, ('state.a\x00b', (2,), 'int32', -1))),
            ('empty_segment', tuple.__new__(G.AddedLeaf, ('state..x', (2,), 'int32', -1))),
            ('non_ident_path', tuple.__new__(G.AddedLeaf, ('state.1bad', (2,), 'int32', -1))),
            ('bad_dtype', tuple.__new__(G.AddedLeaf, ('state.x', (2,), 'float32', 0))),
            ('overflow_int32', tuple.__new__(G.AddedLeaf, ('state.x', (2,), 'int32', 2**31))),
            ('overflow_int8_high', tuple.__new__(G.AddedLeaf, ('state.x', (2,), 'int8', 257))),
            ('overflow_int8_low', tuple.__new__(G.AddedLeaf, ('state.x', (2,), 'int8', -129))),
            ('underflow_uint8', tuple.__new__(G.AddedLeaf, ('state.x', (2,), 'uint8', -1))),
        ]

        extra_schema_mut = ['mutable']
        over_long_schema = tuple.__new__(
            G.SnapshotSchema, ('pokezero.table_gate.snapshot.v1', v1_omitted, extra_schema_mut))
        over_long_schema_after = tuple.__new__(
            G.SnapshotSchema, ('pokezero.table_gate.snapshot.v1', v1_omitted, extra_schema_mut))
        extra_schema_mut.append('changed')
        malformed_schemas = [
            ('subclass', tuple.__new__(_SchemaSub, ('pokezero.table_gate.snapshot.v1', v1_omitted))),
            ('plain_tuple', ('pokezero.table_gate.snapshot.v1', v1_omitted)),
            ('over_long_before', over_long_schema),
            ('over_long_after', over_long_schema_after),
            ('shortened', tuple.__new__(G.SnapshotSchema, ('pokezero.table_gate.snapshot.v1',))),
            ('userstring_name', tuple.__new__(G.SnapshotSchema, (UserString('pokezero.table_gate.snapshot.v1'), v1_omitted))),
            ('strsub_name', tuple.__new__(G.SnapshotSchema, (_StrSub('pokezero.table_gate.snapshot.v1'), v1_omitted))),
            ('bad_prefix_name', tuple.__new__(G.SnapshotSchema, ('pokezero.other.v1', v1_omitted))),
            ('empty_suffix_name', tuple.__new__(G.SnapshotSchema, ('pokezero.table_gate.snapshot.', v1_omitted))),
            ('whitespace_name', tuple.__new__(G.SnapshotSchema, ('pokezero.table_gate.snapshot.v1 ', v1_omitted))),
            ('list_omitted', tuple.__new__(G.SnapshotSchema, ('pokezero.table_gate.snapshot.v1', list(v1_omitted)))),
            ('listsub_omitted', tuple.__new__(G.SnapshotSchema, ('pokezero.table_gate.snapshot.v1', _ListSub(v1_omitted)))),
            ('tuplesub_omitted', tuple.__new__(G.SnapshotSchema, ('pokezero.table_gate.snapshot.v1', _TupleSub(v1_omitted)))),
            ('userstring_omitted_item', tuple.__new__(
                G.SnapshotSchema, ('pokezero.table_gate.snapshot.v1', (UserString('state.queued_run_switch'),)))),
            ('strsub_omitted_item', tuple.__new__(
                G.SnapshotSchema, ('pokezero.table_gate.snapshot.v1', (_StrSub('state.queued_run_switch'),)))),
            ('unsorted_omitted', tuple.__new__(
                G.SnapshotSchema, ('pokezero.table_gate.snapshot.v1', ('state.queued_switch_target', 'state.queued_run_switch')))),
            ('duplicate_omitted', tuple.__new__(
                G.SnapshotSchema, ('pokezero.table_gate.snapshot.v1', ('state.queued_run_switch', 'state.queued_run_switch')))),
            ('bad_omitted_path', tuple.__new__(
                G.SnapshotSchema, ('pokezero.table_gate.snapshot.v1', ('other.queued_run_switch',)))),
        ]

        extra_fix_mut = ['mutable']
        over_long_fix = tuple.__new__(
            G.TrustedHistoricalFixture, (canon_sha, 'pokezero.table_gate.snapshot.v1', extra_fix_mut))
        over_long_fix_after = tuple.__new__(
            G.TrustedHistoricalFixture, (canon_sha, 'pokezero.table_gate.snapshot.v1', extra_fix_mut))
        extra_fix_mut.append('changed')
        malformed_fixtures = [
            ('subclass', tuple.__new__(_FixtureSub, (canon_sha, 'pokezero.table_gate.snapshot.v1'))),
            ('plain_tuple', (canon_sha, 'pokezero.table_gate.snapshot.v1')),
            ('over_long_before', over_long_fix),
            ('over_long_after', over_long_fix_after),
            ('shortened', tuple.__new__(G.TrustedHistoricalFixture, (canon_sha,))),
            ('userstring_sha', tuple.__new__(G.TrustedHistoricalFixture, (UserString(canon_sha), 'pokezero.table_gate.snapshot.v1'))),
            ('strsub_sha', tuple.__new__(G.TrustedHistoricalFixture, (_StrSub(canon_sha), 'pokezero.table_gate.snapshot.v1'))),
            ('short_sha', tuple.__new__(G.TrustedHistoricalFixture, (canon_sha[:63], 'pokezero.table_gate.snapshot.v1'))),
            ('upper_sha', tuple.__new__(G.TrustedHistoricalFixture, (canon_sha.upper(), 'pokezero.table_gate.snapshot.v1'))),
            ('nonhex_sha', tuple.__new__(G.TrustedHistoricalFixture, ('g' * 64, 'pokezero.table_gate.snapshot.v1'))),
            ('userstring_schema', tuple.__new__(G.TrustedHistoricalFixture, (canon_sha, UserString('pokezero.table_gate.snapshot.v1')))),
            ('strsub_schema', tuple.__new__(G.TrustedHistoricalFixture, (canon_sha, _StrSub('pokezero.table_gate.snapshot.v1')))),
            ('bad_schema_prefix', tuple.__new__(G.TrustedHistoricalFixture, (canon_sha, 'other.v1'))),
        ]

        valid_leaf = G.make_added_leaf('state.queued_switch_target', (2,), 'int32', -1)
        valid_leaf2 = G.make_added_leaf('state.queued_run_switch', (2,), 'bool', False)
        valid_v1 = G.make_snapshot_schema('pokezero.table_gate.snapshot.v1', v1_omitted)
        valid_v2 = G.make_snapshot_schema('pokezero.table_gate.snapshot.v2', ())
        valid_fix = G.make_trusted_historical_fixture(canon_sha, 'pokezero.table_gate.snapshot.v1')

        malformed_leaf_registries = [
            ('plain_dict', dict(G.ADDED_LEAVES)),
            ('dictsub', _DictSub(G.ADDED_LEAVES)),
            ('empty', MappingProxyType({})),
            ('non_str_key', MappingProxyType({1: valid_leaf})),
            ('userstring_key', MappingProxyType({UserString(valid_leaf.path): valid_leaf, valid_leaf2.path: valid_leaf2})),
            ('strsub_key', MappingProxyType({_StrSub(valid_leaf.path): valid_leaf, valid_leaf2.path: valid_leaf2})),
            ('key_path_mismatch', MappingProxyType({'state.other': valid_leaf})),
            ('malformed_entry', MappingProxyType({valid_leaf.path: over_long_leaf, valid_leaf2.path: valid_leaf2})),
            ('missing_entry', MappingProxyType({valid_leaf.path: valid_leaf})),
            ('changed_fill', MappingProxyType({
                valid_leaf.path: G.make_added_leaf('state.queued_switch_target', (2,), 'int32', 0),
                valid_leaf2.path: valid_leaf2,
            })),
        ]

        malformed_schema_registries = [
            ('plain_dict', dict(G.SNAPSHOT_SCHEMAS)),
            ('dictsub', _DictSub(G.SNAPSHOT_SCHEMAS)),
            ('empty', MappingProxyType({})),
            ('non_str_key', MappingProxyType({1: valid_v2})),
            ('userstring_key', MappingProxyType({valid_v1.name: valid_v1, UserString(valid_v2.name): valid_v2})),
            ('strsub_key', MappingProxyType({valid_v1.name: valid_v1, _StrSub(valid_v2.name): valid_v2})),
            ('key_name_mismatch', MappingProxyType({'pokezero.table_gate.snapshot.other': valid_v2})),
            ('malformed_entry', MappingProxyType({valid_v1.name: over_long_schema, valid_v2.name: valid_v2})),
            ('unregistered_omitted_leaf', MappingProxyType({
                'pokezero.table_gate.snapshot.v1': G.make_snapshot_schema(
                    'pokezero.table_gate.snapshot.v1', ('state.not_registered',)),
                valid_v2.name: valid_v2,
            })),
            ('no_current_schema', MappingProxyType({valid_v1.name: valid_v1})),
            ('changed_omission_set', MappingProxyType({
                valid_v1.name: G.make_snapshot_schema(valid_v1.name, ('state.queued_switch_target',)),
                valid_v2.name: valid_v2,
            })),
        ]

        malformed_fixture_registries = [
            ('plain_dict', dict(G.TRUSTED_HISTORICAL_FIXTURES)),
            ('dictsub', _DictSub(G.TRUSTED_HISTORICAL_FIXTURES)),
            ('empty', MappingProxyType({})),
            ('non_str_key', MappingProxyType({1: valid_fix})),
            ('userstring_key', MappingProxyType({UserString(canon_sha): valid_fix})),
            ('strsub_key', MappingProxyType({_StrSub(canon_sha): valid_fix})),
            ('key_sha_mismatch', MappingProxyType({'a' * 64: valid_fix})),
            ('malformed_entry', MappingProxyType({canon_sha: over_long_fix})),
            ('current_schema_bound', MappingProxyType({
                canon_sha: G.make_trusted_historical_fixture(canon_sha, 'pokezero.table_gate.snapshot.v2')})),
            ('unregistered_sha', MappingProxyType({
                'a' * 64: G.make_trusted_historical_fixture('a' * 64, 'pokezero.table_gate.snapshot.v1')})),
        ]

        malformed_leaf_names = [
            ('non_str', 1),
            ('userstring', UserString('state.queued_switch_target')),
            ('strsub', _StrSub('state.queued_switch_target')),
            ('bad_prefix', 'other.x'),
            ('unregistered', 'state.unknown_leaf'),
        ]

        malformed_schema_names = [
            ('non_str', 1),
            ('userstring', UserString('pokezero.table_gate.snapshot.v2')),
            ('strsub', _StrSub('pokezero.table_gate.snapshot.v2')),
            ('unregistered', 'pokezero.table_gate.snapshot.v99'),
        ]

        malformed_fixture_names = [
            ('non_str', 1),
            ('userstring', UserString(canon_sha)),
            ('strsub', _StrSub(canon_sha)),
            ('short_hex', canon_sha[:32]),
            ('upper_hex', canon_sha.upper()),
            ('unregistered', '0' * 64),
        ]

        malformed_identities = [
            ('non_dict', []),
            ('dictsub', _DictSub({'snapshot_schema': 'pokezero.table_gate.snapshot.v2'})),
            ('empty', {}),
            ('unstamped_legacy_header_by_default', {'schema': G.SCHEMA}),
            ('explicit_null_stamp', {'schema': G.SCHEMA, 'snapshot_schema': None}),
            ('historical_v1_downgrade_by_default', {'snapshot_schema': 'pokezero.table_gate.snapshot.v1'}),
            ('userstring_snapshot_schema', {'snapshot_schema': UserString('pokezero.table_gate.snapshot.v2')}),
            ('strsub_snapshot_schema', {'snapshot_schema': _StrSub('pokezero.table_gate.snapshot.v2')}),
            ('unknown_snapshot_schema', {'snapshot_schema': 'pokezero.table_gate.snapshot.v99'}),
            ('unknown_legacy_schema', {'schema': 'pokezero.table_gate.v99'}),
        ]

        # ------------------------------------------------------------------ introspective record method adversary (Rules 6, 7, 9, 9b)
        class _LeafOverrideEq(G.AddedLeaf):
            __slots__ = ()
            __hash__ = G.AddedLeaf.__hash__

            def __eq__(self, other):
                return True

        class _SchemaOverrideEq(G.SnapshotSchema):
            __slots__ = ()
            __hash__ = G.SnapshotSchema.__hash__

            def __eq__(self, other):
                return True

        class _FixtureOverrideEq(G.TrustedHistoricalFixture):
            __slots__ = ()
            __hash__ = G.TrustedHistoricalFixture.__hash__

            def __eq__(self, other):
                return True

        self.assertEqual(sorted(n for n in dir(G.AddedLeaf) if not n.startswith('_')),
                         ['count', 'dtype', 'fill', 'index', 'path', 'shape_suffix'])
        for label, bad in malformed_leaves:
            if type(bad) is G.AddedLeaf:
                for attr in ('path', 'shape_suffix', 'dtype', 'fill', 'count', 'index',
                             '_asdict', '_replace', '__repr__', '__getnewargs__', '__hash__',
                             '__eq__fwd', '__eq__rev', '__ne__fwd', '__ne__rev'):
                    with self.subTest(record='AddedLeaf', leaf=label, attr=attr):
                        with self.assertRaises(G.Refused):
                            if attr in ('path', 'shape_suffix', 'dtype', 'fill'):
                                getattr(bad, attr)
                            elif attr == 'count':
                                bad.count(-1)
                            elif attr == 'index':
                                bad.index(tuple.__getitem__(bad, 0))
                            elif attr == '_asdict':
                                bad._asdict()
                            elif attr == '_replace':
                                bad._replace(fill=-1)
                            elif attr == '__repr__':
                                repr(bad)
                            elif attr == '__getnewargs__':
                                bad.__getnewargs__()
                            elif attr == '__hash__':
                                hash(bad)
                            elif attr == '__eq__fwd':
                                _ = bad == valid_leaf
                            elif attr == '__eq__rev':
                                _ = valid_leaf == bad
                            elif attr == '__ne__fwd':
                                _ = bad != valid_leaf
                            elif attr == '__ne__rev':
                                _ = valid_leaf != bad
        # Rule 9b: unbound foreign receivers (None, plain tuple) & __eq__-overriding subclass on every method/property.
        leaf_sub_valid_fields = tuple.__new__(_LeafOverrideEq, ('state.queued_switch_target', (2,), 'int32', -1))
        leaf_sub_bad_fields = tuple.__new__(_LeafOverrideEq, ('state.queued_switch_target', (2,), 'int32', False))
        for rlabel, recv in (
            ('none', None),
            ('plain_tuple', ('state.queued_switch_target', (2,), 'int32', -1)),
            ('override_eq_sub_valid_fields', leaf_sub_valid_fields),
            ('override_eq_sub_bad_fields', leaf_sub_bad_fields),
        ):
            for attr in ('path', 'shape_suffix', 'dtype', 'fill', 'count', 'index',
                         '_asdict', '_replace', '__repr__', '__getnewargs__', '__hash__',
                         '__eq__valid', '__eq__self', '__ne__valid', '__ne__self'):
                with self.subTest(rule='9b', record='AddedLeaf', receiver=rlabel, attr=attr):
                    with self.assertRaises(G.Refused):
                        if attr in ('path', 'shape_suffix', 'dtype', 'fill'):
                            getattr(G.AddedLeaf, attr).fget(recv)
                        elif attr == 'count':
                            G.AddedLeaf.count(recv, -1)
                        elif attr == 'index':
                            G.AddedLeaf.index(recv, 'state.queued_switch_target')
                        elif attr == '_asdict':
                            G.AddedLeaf._asdict(recv)
                        elif attr == '_replace':
                            G.AddedLeaf._replace(recv, fill=-1)
                        elif attr == '__repr__':
                            G.AddedLeaf.__repr__(recv)
                        elif attr == '__getnewargs__':
                            G.AddedLeaf.__getnewargs__(recv)
                        elif attr == '__hash__':
                            G.AddedLeaf.__hash__(recv)
                        elif attr == '__eq__valid':
                            G.AddedLeaf.__eq__(recv, valid_leaf)
                        elif attr == '__eq__self':
                            G.AddedLeaf.__eq__(recv, recv)
                        elif attr == '__ne__valid':
                            G.AddedLeaf.__ne__(recv, valid_leaf)
                        elif attr == '__ne__self':
                            G.AddedLeaf.__ne__(recv, recv)
        for slabel, sub in (('valid_fields', leaf_sub_valid_fields), ('bad_fields', leaf_sub_bad_fields)):
            for attr in ('path', 'shape_suffix', 'dtype', 'fill', 'count', 'index',
                         '_asdict', '_replace', '__repr__', '__getnewargs__', '__hash__',
                         'ne_fwd', 'ne_rev'):
                with self.subTest(rule='9b_inherited', record='AddedLeaf', sub=slabel, attr=attr):
                    with self.assertRaises(G.Refused):
                        if attr in ('path', 'shape_suffix', 'dtype', 'fill'):
                            getattr(sub, attr)
                        elif attr == 'count':
                            sub.count(-1)
                        elif attr == 'index':
                            sub.index('state.queued_switch_target')
                        elif attr == '_asdict':
                            sub._asdict()
                        elif attr == '_replace':
                            sub._replace(fill=-1)
                        elif attr == '__repr__':
                            repr(sub)
                        elif attr == '__getnewargs__':
                            sub.__getnewargs__()
                        elif attr == '__hash__':
                            hash(sub)
                        elif attr == 'ne_fwd':
                            _ = sub != valid_leaf
                        elif attr == 'ne_rev':
                            _ = valid_leaf != sub

        self.assertEqual(sorted(n for n in dir(G.SnapshotSchema) if not n.startswith('_')),
                         ['count', 'index', 'name', 'omitted_leaves'])
        for label, bad in malformed_schemas:
            if type(bad) is G.SnapshotSchema:
                for attr in ('name', 'omitted_leaves', 'count', 'index',
                             '_asdict', '_replace', '__repr__', '__getnewargs__', '__hash__',
                             '__eq__fwd', '__eq__rev', '__ne__fwd', '__ne__rev'):
                    with self.subTest(record='SnapshotSchema', schema=label, attr=attr):
                        with self.assertRaises(G.Refused):
                            if attr in ('name', 'omitted_leaves'):
                                getattr(bad, attr)
                            elif attr == 'count':
                                bad.count(v1_omitted)
                            elif attr == 'index':
                                bad.index(tuple.__getitem__(bad, 0))
                            elif attr == '_asdict':
                                bad._asdict()
                            elif attr == '_replace':
                                bad._replace(omitted_leaves=())
                            elif attr == '__repr__':
                                repr(bad)
                            elif attr == '__getnewargs__':
                                bad.__getnewargs__()
                            elif attr == '__hash__':
                                hash(bad)
                            elif attr == '__eq__fwd':
                                _ = bad == valid_v1
                            elif attr == '__eq__rev':
                                _ = valid_v1 == bad
                            elif attr == '__ne__fwd':
                                _ = bad != valid_v1
                            elif attr == '__ne__rev':
                                _ = valid_v1 != bad
        schema_sub_valid_fields = tuple.__new__(_SchemaOverrideEq, ('pokezero.table_gate.snapshot.v1', v1_omitted))
        schema_sub_bad_fields = tuple.__new__(_SchemaOverrideEq, ('pokezero.table_gate.snapshot.v1', list(v1_omitted)))
        for rlabel, recv in (
            ('none', None),
            ('plain_tuple', ('pokezero.table_gate.snapshot.v1', v1_omitted)),
            ('override_eq_sub_valid_fields', schema_sub_valid_fields),
            ('override_eq_sub_bad_fields', schema_sub_bad_fields),
        ):
            for attr in ('name', 'omitted_leaves', 'count', 'index',
                         '_asdict', '_replace', '__repr__', '__getnewargs__', '__hash__',
                         '__eq__valid', '__eq__self', '__ne__valid', '__ne__self'):
                with self.subTest(rule='9b', record='SnapshotSchema', receiver=rlabel, attr=attr):
                    with self.assertRaises(G.Refused):
                        if attr in ('name', 'omitted_leaves'):
                            getattr(G.SnapshotSchema, attr).fget(recv)
                        elif attr == 'count':
                            G.SnapshotSchema.count(recv, v1_omitted)
                        elif attr == 'index':
                            G.SnapshotSchema.index(recv, 'pokezero.table_gate.snapshot.v1')
                        elif attr == '_asdict':
                            G.SnapshotSchema._asdict(recv)
                        elif attr == '_replace':
                            G.SnapshotSchema._replace(recv, omitted_leaves=())
                        elif attr == '__repr__':
                            G.SnapshotSchema.__repr__(recv)
                        elif attr == '__getnewargs__':
                            G.SnapshotSchema.__getnewargs__(recv)
                        elif attr == '__hash__':
                            G.SnapshotSchema.__hash__(recv)
                        elif attr == '__eq__valid':
                            G.SnapshotSchema.__eq__(recv, valid_v1)
                        elif attr == '__eq__self':
                            G.SnapshotSchema.__eq__(recv, recv)
                        elif attr == '__ne__valid':
                            G.SnapshotSchema.__ne__(recv, valid_v1)
                        elif attr == '__ne__self':
                            G.SnapshotSchema.__ne__(recv, recv)
        for slabel, sub in (('valid_fields', schema_sub_valid_fields), ('bad_fields', schema_sub_bad_fields)):
            for attr in ('name', 'omitted_leaves', 'count', 'index',
                         '_asdict', '_replace', '__repr__', '__getnewargs__', '__hash__',
                         'ne_fwd', 'ne_rev'):
                with self.subTest(rule='9b_inherited', record='SnapshotSchema', sub=slabel, attr=attr):
                    with self.assertRaises(G.Refused):
                        if attr in ('name', 'omitted_leaves'):
                            getattr(sub, attr)
                        elif attr == 'count':
                            sub.count(v1_omitted)
                        elif attr == 'index':
                            sub.index('pokezero.table_gate.snapshot.v1')
                        elif attr == '_asdict':
                            sub._asdict()
                        elif attr == '_replace':
                            sub._replace(omitted_leaves=())
                        elif attr == '__repr__':
                            repr(sub)
                        elif attr == '__getnewargs__':
                            sub.__getnewargs__()
                        elif attr == '__hash__':
                            hash(sub)
                        elif attr == 'ne_fwd':
                            _ = sub != valid_v1
                        elif attr == 'ne_rev':
                            _ = valid_v1 != sub

        self.assertEqual(sorted(n for n in dir(G.TrustedHistoricalFixture) if not n.startswith('_')),
                         ['count', 'fixture_sha256', 'index', 'schema_name'])
        for label, bad in malformed_fixtures:
            if type(bad) is G.TrustedHistoricalFixture:
                for attr in ('fixture_sha256', 'schema_name', 'count', 'index',
                             '_asdict', '_replace', '__repr__', '__getnewargs__', '__hash__',
                             '__eq__fwd', '__eq__rev', '__ne__fwd', '__ne__rev'):
                    with self.subTest(record='TrustedHistoricalFixture', fixture=label, attr=attr):
                        with self.assertRaises(G.Refused):
                            if attr in ('fixture_sha256', 'schema_name'):
                                getattr(bad, attr)
                            elif attr == 'count':
                                bad.count(canon_sha)
                            elif attr == 'index':
                                bad.index(tuple.__getitem__(bad, 0))
                            elif attr == '_asdict':
                                bad._asdict()
                            elif attr == '_replace':
                                bad._replace(schema_name='pokezero.table_gate.snapshot.v1')
                            elif attr == '__repr__':
                                repr(bad)
                            elif attr == '__getnewargs__':
                                bad.__getnewargs__()
                            elif attr == '__hash__':
                                hash(bad)
                            elif attr == '__eq__fwd':
                                _ = bad == valid_fix
                            elif attr == '__eq__rev':
                                _ = valid_fix == bad
                            elif attr == '__ne__fwd':
                                _ = bad != valid_fix
                            elif attr == '__ne__rev':
                                _ = valid_fix != bad
        fix_sub_valid_fields = tuple.__new__(_FixtureOverrideEq, (canon_sha, 'pokezero.table_gate.snapshot.v1'))
        fix_sub_bad_fields = tuple.__new__(_FixtureOverrideEq, ('Z' * 64, 'pokezero.table_gate.snapshot.v1'))
        for rlabel, recv in (
            ('none', None),
            ('plain_tuple', (canon_sha, 'pokezero.table_gate.snapshot.v1')),
            ('override_eq_sub_valid_fields', fix_sub_valid_fields),
            ('override_eq_sub_bad_fields', fix_sub_bad_fields),
        ):
            for attr in ('fixture_sha256', 'schema_name', 'count', 'index',
                         '_asdict', '_replace', '__repr__', '__getnewargs__', '__hash__',
                         '__eq__valid', '__eq__self', '__ne__valid', '__ne__self'):
                with self.subTest(rule='9b', record='TrustedHistoricalFixture', receiver=rlabel, attr=attr):
                    with self.assertRaises(G.Refused):
                        if attr in ('fixture_sha256', 'schema_name'):
                            getattr(G.TrustedHistoricalFixture, attr).fget(recv)
                        elif attr == 'count':
                            G.TrustedHistoricalFixture.count(recv, canon_sha)
                        elif attr == 'index':
                            G.TrustedHistoricalFixture.index(recv, canon_sha)
                        elif attr == '_asdict':
                            G.TrustedHistoricalFixture._asdict(recv)
                        elif attr == '_replace':
                            G.TrustedHistoricalFixture._replace(recv, schema_name='pokezero.table_gate.snapshot.v1')
                        elif attr == '__repr__':
                            G.TrustedHistoricalFixture.__repr__(recv)
                        elif attr == '__getnewargs__':
                            G.TrustedHistoricalFixture.__getnewargs__(recv)
                        elif attr == '__hash__':
                            G.TrustedHistoricalFixture.__hash__(recv)
                        elif attr == '__eq__valid':
                            G.TrustedHistoricalFixture.__eq__(recv, valid_fix)
                        elif attr == '__eq__self':
                            G.TrustedHistoricalFixture.__eq__(recv, recv)
                        elif attr == '__ne__valid':
                            G.TrustedHistoricalFixture.__ne__(recv, valid_fix)
                        elif attr == '__ne__self':
                            G.TrustedHistoricalFixture.__ne__(recv, recv)
        for slabel, sub in (('valid_fields', fix_sub_valid_fields), ('bad_fields', fix_sub_bad_fields)):
            for attr in ('fixture_sha256', 'schema_name', 'count', 'index',
                         '_asdict', '_replace', '__repr__', '__getnewargs__', '__hash__',
                         'ne_fwd', 'ne_rev'):
                with self.subTest(rule='9b_inherited', record='TrustedHistoricalFixture', sub=slabel, attr=attr):
                    with self.assertRaises(G.Refused):
                        if attr in ('fixture_sha256', 'schema_name'):
                            getattr(sub, attr)
                        elif attr == 'count':
                            sub.count(canon_sha)
                        elif attr == 'index':
                            sub.index(canon_sha)
                        elif attr == '_asdict':
                            sub._asdict()
                        elif attr == '_replace':
                            sub._replace(schema_name='pokezero.table_gate.snapshot.v1')
                        elif attr == '__repr__':
                            repr(sub)
                        elif attr == '__getnewargs__':
                            sub.__getnewargs__()
                        elif attr == '__hash__':
                            hash(sub)
                        elif attr == 'ne_fwd':
                            _ = sub != valid_fix
                        elif attr == 'ne_rev':
                            _ = valid_fix != sub

        # ------------------------------------------------------------------ Rule 7/8 explicit public callable table
        public_callable_table = {
            # Takers of AddedLeaf / SnapshotSchema / TrustedHistoricalFixture / registries / names / identities:
            'AddedLeaf': ('taker', ('constructor',)),
            'make_added_leaf': ('taker', ('constructor',)),
            'validate_added_leaf': ('taker', ('leaf',)),
            'validate_added_leaves': ('taker', ('leaf_registry',)),
            'get_added_leaf': ('taker', ('leaf_name',)),
            'SnapshotSchema': ('taker', ('constructor',)),
            'make_snapshot_schema': ('taker', ('constructor',)),
            'validate_snapshot_schema': ('taker', ('schema',)),
            'validate_snapshot_schemas': ('taker', ('schema_registry', 'leaf_registry')),
            'get_snapshot_schema': ('taker', ('schema_name',)),
            'TrustedHistoricalFixture': ('taker', ('constructor',)),
            'make_trusted_historical_fixture': ('taker', ('constructor',)),
            'validate_trusted_historical_fixture': ('taker', ('fixture',)),
            'validate_trusted_historical_fixtures': ('taker', ('fixture_registry', 'schema_registry', 'leaf_registry')),
            'get_trusted_historical_fixture': ('taker', ('fixture_name',)),
            'resolve_snapshot_schema': ('taker', ('identity', 'expected_schema_name')),
            # Non-takers:
            'Bundle': ('non_taker', 'table bundle container'),
            'CompileSpec': ('non_taker', 'XLA compiler options container'),
            'Encoded': ('non_taker', 'encoded decision rows container'),
            'Recording': ('non_taker', 'recorded game actions container'),
            'Refused': ('non_taker', 'refusal exception class'),
            'Report': ('non_taker', 'byte comparison report container'),
            'Snapshot': ('non_taker', 'host snapshot arrays container'),
            'compare': ('non_taker', 'compares two Encoded objects'),
            'discrete_digest': ('non_taker', 'digests an Encoded object'),
            'encode': ('non_taker', 'replays a Recording under a Bundle'),
            'encode_snapshot': ('non_taker', 'encodes a Snapshot under a Bundle'),
            'engine_programs': ('non_taker', 'returns compiled engine programs'),
            'gate': ('non_taker', 'encodes and compares two Bundles'),
            'load_encoded': ('non_taker', 'reads an Encoded npz'),
            'load_recording': ('non_taker', 'reads a Recording npz'),
            'load_snapshot': ('non_taker', 'reads a Snapshot npz; validates registries and trusted/expected schema internally'),
            'lowered_identity': ('non_taker', 'computes lowered StableHLO cache key'),
            'params_digest': ('non_taker', 'digests actor parameters'),
            'record': ('non_taker', 'records uniform-random games'),
            'recording_digest': ('non_taker', 'digests a Recording'),
            'save_encoded': ('non_taker', 'writes an Encoded npz'),
            'save_recording': ('non_taker', 'writes a Recording npz'),
            'save_snapshot': ('non_taker', 'writes a Snapshot npz; validates schema internally'),
            'snapshot': ('non_taker', 'extracts chosen steps from a Recording'),
            'snapshot_digest': ('non_taker', 'digests a Snapshot; validates ADDED_LEAVES internally'),
            'stop_at_cache_key': ('non_taker', 'intercepts JAX compile cache key'),
            'validate': ('non_taker', 'validates an Encoded against a comparison profile'),
        }
        discovered = sorted(
            name for name, obj in vars(G).items()
            if not name.startswith('_') and callable(obj) and getattr(obj, '__module__', None) == G.__name__
        )
        self.assertEqual(discovered, sorted(public_callable_table),
                         'Every public callable in gpu_engine.table_gate must be explicitly classified')

        for name, (kind, roles) in public_callable_table.items():
            if kind != 'taker':
                continue
            fn = getattr(G, name)
            for role in roles:
                if role == 'leaf':
                    for label, bad in malformed_leaves:
                        with self.subTest(callable=name, role=role, case=label):
                            with self.assertRaises(G.Refused):
                                fn(bad)
                elif role == 'leaf_registry':
                    for label, bad in malformed_leaf_registries:
                        with self.subTest(callable=name, role=role, case=label):
                            with self.assertRaises(G.Refused):
                                if name == 'validate_snapshot_schemas':
                                    fn(G.SNAPSHOT_SCHEMAS, bad)
                                elif name == 'validate_trusted_historical_fixtures':
                                    fn(G.TRUSTED_HISTORICAL_FIXTURES, G.SNAPSHOT_SCHEMAS, bad)
                                else:
                                    fn(bad)
                elif role == 'leaf_name':
                    for label, bad in malformed_leaf_names:
                        with self.subTest(callable=name, role=role, case=label):
                            with self.assertRaises(G.Refused):
                                fn(bad)
                elif role == 'schema':
                    for label, bad in malformed_schemas:
                        with self.subTest(callable=name, role=role, case=label):
                            with self.assertRaises(G.Refused):
                                fn(bad)
                elif role == 'schema_registry':
                    for label, bad in malformed_schema_registries:
                        with self.subTest(callable=name, role=role, case=label):
                            with self.assertRaises(G.Refused):
                                if name == 'validate_trusted_historical_fixtures':
                                    fn(G.TRUSTED_HISTORICAL_FIXTURES, bad, G.ADDED_LEAVES)
                                else:
                                    fn(bad)
                elif role == 'schema_name':
                    for label, bad in malformed_schema_names:
                        with self.subTest(callable=name, role=role, case=label):
                            with self.assertRaises(G.Refused):
                                fn(bad)
                elif role == 'fixture':
                    for label, bad in malformed_fixtures:
                        with self.subTest(callable=name, role=role, case=label):
                            with self.assertRaises(G.Refused):
                                fn(bad)
                elif role == 'fixture_registry':
                    for label, bad in malformed_fixture_registries:
                        with self.subTest(callable=name, role=role, case=label):
                            with self.assertRaises(G.Refused):
                                fn(bad)
                elif role == 'fixture_name':
                    for label, bad in malformed_fixture_names:
                        with self.subTest(callable=name, role=role, case=label):
                            with self.assertRaises(G.Refused):
                                fn(bad)
                elif role == 'identity':
                    for label, bad in malformed_identities:
                        with self.subTest(callable=name, role=role, case=label):
                            with self.assertRaises(G.Refused):
                                fn(bad)
                elif role == 'expected_schema_name':
                    for label, bad in malformed_schema_names:
                        with self.subTest(callable=name, role=role, case=label):
                            with self.assertRaises(G.Refused):
                                fn({'snapshot_schema': 'pokezero.table_gate.snapshot.v2'}, expected_schema=bad)
                elif role == 'constructor':
                    if name in ('AddedLeaf', 'make_added_leaf'):
                        for label, bad in malformed_leaves:
                            if type(bad) is G.AddedLeaf and len(bad) == 4:
                                with self.subTest(callable=name, role=role, case=label):
                                    with self.assertRaises(G.Refused):
                                        fn(*tuple.__iter__(bad))
                    elif name in ('SnapshotSchema', 'make_snapshot_schema'):
                        for label, bad in malformed_schemas:
                            if type(bad) is G.SnapshotSchema and len(bad) == 2:
                                with self.subTest(callable=name, role=role, case=label):
                                    with self.assertRaises(G.Refused):
                                        fn(*tuple.__iter__(bad))
                    elif name in ('TrustedHistoricalFixture', 'make_trusted_historical_fixture'):
                        for label, bad in malformed_fixtures:
                            if type(bad) is G.TrustedHistoricalFixture and len(bad) == 2:
                                with self.subTest(callable=name, role=role, case=label):
                                    with self.assertRaises(G.Refused):
                                        fn(*tuple.__iter__(bad))
                    else:
                        self.fail(f'unhandled constructor {name}')
                else:
                    self.fail(f'unhandled role {role}')


if __name__ == '__main__':
    unittest.main()
