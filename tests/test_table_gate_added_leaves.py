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


# The mechanism tests below are the engine sprint's (its second pull request), verbatim. They are written against that
# pull request's registry (the two queued-switch leaves, layouts v1 and v2). On this branch the module's registry holds
# the three screen leaves instead (tests/test_gpu_engine_state_schemas.py TableGateScreenRegistryTests checks that
# registry and the screen leaves on real engine trees), so this class runs the mechanism against the sprint's registry,
# substituted for the duration of the class through the module's own constructors and validators.
def _sprint_registry():
    leaves = (('state.queued_switch_target', (2,), 'int32', -1), ('state.queued_run_switch', (2,), 'bool', False))
    v1, v2 = 'pokezero.table_gate.snapshot.v1', 'pokezero.table_gate.snapshot.v2'
    schemas = ((v1, ('state.queued_run_switch', 'state.queued_switch_target')), (v2, ()))
    return dict(_PRESCRIBED_ADDED_LEAVES=leaves, _PRESCRIBED_SNAPSHOT_SCHEMAS=schemas, CURRENT_SNAPSHOT_SCHEMA=v2)


def setUpModule():
    global _PATCHER
    values = _sprint_registry()
    _PATCHER = mock.patch.multiple(G, **values)
    _PATCHER.start()
    try:
        added = G.validate_added_leaves(MappingProxyType({p: G.make_added_leaf(p, s, d, f)
                                                          for p, s, d, f in values['_PRESCRIBED_ADDED_LEAVES']}))
        schemas = G.validate_snapshot_schemas(MappingProxyType({n: G.make_snapshot_schema(n, o)
                                                                for n, o in values['_PRESCRIBED_SNAPSHOT_SCHEMAS']}), added)
        fixtures = G.validate_trusted_historical_fixtures(MappingProxyType(
            {sha: G.make_trusted_historical_fixture(sha, name) for sha, name in G._PRESCRIBED_TRUSTED_HISTORICAL_FIXTURES}),
            schemas, added)
        _PATCHER.stop()
        _PATCHER = mock.patch.multiple(G, ADDED_LEAVES=added, SNAPSHOT_SCHEMAS=schemas, TRUSTED_HISTORICAL_FIXTURES=fixtures,
                                       **values)
        _PATCHER.start()
    except BaseException:
        _PATCHER.stop()
        raise


def tearDownModule():
    _PATCHER.stop()


class SnapshotAddedLeavesTests(unittest.TestCase):
    """Snapshot schema identity (``SNAPSHOT_SCHEMAS``), trusted historical admission (``TRUSTED_HISTORICAL_FIXTURES``),
    full-path domain-separated extension digests (``_digest``, ``snapshot_digest``, ``discrete_snapshot_digest``),
    negative controls, and immutable-record validation for ``AddedLeaf``/``ADDED_LEAVES``,
    ``SnapshotSchema``/``SNAPSHOT_SCHEMAS``, and ``TrustedHistoricalFixture``/``TRUSTED_HISTORICAL_FIXTURES``."""

    def _templates(self):
        S = namedtuple('S', 'hp queued_switch_target queued_run_switch')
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
            with mock.patch.object(G, '_PRESCRIBED_TRUSTED_HISTORICAL_FIXTURES', trusted_prescribed), \
                    mock.patch.object(G, 'TRUSTED_HISTORICAL_FIXTURES', trusted_reg):
                snap, ident = G.load_snapshot(path, state, public)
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
            ext_keys = ('0/state.queued_switch_target', '0/state.queued_run_switch')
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
        cases = [
            ('v2_only_qst', {'schema': G.SCHEMA, 'snapshot_schema': 'pokezero.table_gate.snapshot.v2'},
             one_qst, {}, 'missing required leaf 0/state.queued_run_switch'),
            ('v2_only_qrs', {'schema': G.SCHEMA, 'snapshot_schema': 'pokezero.table_gate.snapshot.v2'},
             one_qrs, {}, 'missing required leaf 0/state.queued_switch_target'),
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
             dict(both, **{'0/state.extra': np.zeros((2, 2), np.int32)}), {}, 'leaves the template lacks'),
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
            self.assertIn('template lacks omitted leaf', str(caught.exception))

    def test_present_added_leaf_with_wrong_dtype_or_shape_refuses(self):
        _, _, state_tpl, public_tpl = self._templates()
        base_v2 = self._historical_arrays({'schema': G.SCHEMA, 'snapshot_schema': 'pokezero.table_gate.snapshot.v2'})
        base_v2['0/state.queued_switch_target'] = np.full((2, 2), -1, np.int32)
        base_v2['0/state.queued_run_switch'] = np.zeros((2, 2), np.bool_)
        cases = (
            ('0/state.queued_switch_target', np.full((2, 2), -1, np.int64)),
            ('0/state.queued_switch_target', np.full((2, 2), False, np.bool_)),
            ('0/state.queued_switch_target', np.full((2, 3), -1, np.int32)),
            ('0/state.queued_run_switch', np.zeros((2, 2), np.int32)),
            ('0/state.queued_run_switch', np.zeros((2, 2), np.uint8)),
            ('0/state.queued_run_switch', np.zeros((2, 3), np.bool_)),
        )
        for key, bad in cases:
            with self.subTest(key=key, shape=bad.shape, dtype=str(bad.dtype)), tempfile.TemporaryDirectory() as d:
                arrays = dict(base_v2)
                arrays[key] = bad
                path = Path(d) / 'bad.npz'
                np.savez(path, **arrays)
                with self.assertRaises(G.Refused) as caught:
                    G.load_snapshot(path, state_tpl, public_tpl)
                self.assertIn('differs from the template', str(caught.exception))
        # Historical v1 load against a template whose added leaf disagrees with ADDED_LEAVES also refuses.
        S = type(state_tpl)
        bad_tpl = S(state_tpl.hp, np.full((2, 2), -1, np.int64), state_tpl.queued_run_switch)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'v1.npz'
            np.savez(path, **self._historical_arrays())
            with self.assertRaises(G.Refused) as caught:
                G.load_snapshot(path, bad_tpl, public_tpl, expected_schema=G.LEGACY_SNAPSHOT_SCHEMA)
            self.assertIn('differs from ADDED_LEAVES', str(caught.exception))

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
        neutral_state = S_new(hp, np.full((2, 2), -1, np.int32), np.zeros((2, 2), np.bool_))
        old_snap = G.Snapshot(steps, req, [old_state], [P(turn)])
        neutral_snap = G.Snapshot(steps, req, [neutral_state], [P(turn)])
        # Legacy stream preserved identically for neutral extension leaves across all three digests.
        self.assertEqual(G.snapshot_digest(neutral_snap), G.snapshot_digest(old_snap))
        self.assertEqual(G._digest(neutral_state), G._digest(old_state))
        self.assertEqual(discrete_snapshot_digest(neutral_snap), discrete_snapshot_digest(old_snap))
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
        empty_st = S_new(np.empty((0, 2), np.int32), np.empty((0, 2), np.int32), np.empty((0, 2), np.bool_))
        empty_snap = G.Snapshot(steps, np.zeros((1, 0, 2), np.bool_), [empty_st], [P(np.empty((0,), np.int32))])
        for fn, arg in ((G._digest, empty_st), (G.snapshot_digest, empty_snap), (discrete_snapshot_digest, empty_snap)):
            with self.assertRaises(G.Refused) as caught:
                fn(arg)
            self.assertIn('batch dimension must be positive', str(caught.exception))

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
        with mock.patch.object(G, '_PRESCRIBED_ADDED_LEAVES', custom_prescribed), \
                mock.patch.object(G, 'ADDED_LEAVES', custom_leaves):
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
        # Ambiguous bare untyped tree refuses when both state.dup and public.dup exist, while snapshots resolve by prefix.
        dup_prescribed = (('state.dup', (2,), 'int32', 0), ('public.dup', (2,), 'int32', 0))
        dup_leaves = MappingProxyType({
            'state.dup': G.make_added_leaf('state.dup', (2,), 'int32', 0),
            'public.dup': G.make_added_leaf('public.dup', (2,), 'int32', 0),
        })
        T_dup = namedtuple('T_dup', 'dup')
        with mock.patch.object(G, '_PRESCRIBED_ADDED_LEAVES', dup_prescribed), \
                mock.patch.object(G, 'ADDED_LEAVES', dup_leaves):
            with self.assertRaises(G.Refused) as caught:
                G._digest(T_dup(zeros_s))
            self.assertIn('ambiguous added leaf path', str(caught.exception))
            s_a = G.Snapshot(steps, req, [T_dup(active_s)], [T_dup(zeros_s)])
            s_b = G.Snapshot(steps, req, [T_dup(zeros_s)], [T_dup(active_s)])
            self.assertNotEqual(G.snapshot_digest(s_a), G.snapshot_digest(s_b))
            self.assertNotEqual(discrete_snapshot_digest(s_a), discrete_snapshot_digest(s_b))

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
        with mock.patch.object(G, '_PRESCRIBED_ADDED_LEAVES', custom_prescribed), \
                mock.patch.object(G, 'ADDED_LEAVES', custom_leaves):
            cross_state_snap = G.Snapshot(steps, req, [S_cross(hp, np.zeros((2, 2, 2), np.int32))], [P_plain(turn)])
            self.assertNotEqual(G.snapshot_digest(cross_state_snap), G.snapshot_digest(base_snap))
            self.assertNotEqual(discrete_snapshot_digest(cross_state_snap), discrete_snapshot_digest(base_snap))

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
            ('extra_v3', MappingProxyType({
                v1.name: v1, v2.name: v2,
                'pokezero.table_gate.snapshot.v3': G.make_snapshot_schema('pokezero.table_gate.snapshot.v3', ()),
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
        v1_omitted = ('state.queued_run_switch', 'state.queued_switch_target')

        # ------------------------------------------------------------------ independent expectations
        self.assertIs(type(G.ADDED_LEAVES), MappingProxyType)
        self.assertEqual(set(G.ADDED_LEAVES), {'state.queued_switch_target', 'state.queued_run_switch'})
        for path, suffix, dtype, fill in (
            ('state.queued_switch_target', (2,), 'int32', -1),
            ('state.queued_run_switch', (2,), 'bool', False),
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

        # ------------------------------------------------------------------ introspective record method adversary
        self.assertEqual(sorted(n for n in dir(G.AddedLeaf) if not n.startswith('_')),
                         ['count', 'dtype', 'fill', 'index', 'path', 'shape_suffix'])
        for label, bad in malformed_leaves:
            if type(bad) is G.AddedLeaf:
                for attr in ('path', 'shape_suffix', 'dtype', 'fill', 'count', 'index',
                             '_asdict', '_replace', '__hash__', '__eq__', '__ne__'):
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
                            elif attr == '__hash__':
                                hash(bad)
                            elif attr == '__eq__':
                                _ = bad == valid_leaf
                            elif attr == '__ne__':
                                _ = bad != valid_leaf

        self.assertEqual(sorted(n for n in dir(G.SnapshotSchema) if not n.startswith('_')),
                         ['count', 'index', 'name', 'omitted_leaves'])
        for label, bad in malformed_schemas:
            if type(bad) is G.SnapshotSchema:
                for attr in ('name', 'omitted_leaves', 'count', 'index',
                             '_asdict', '_replace', '__hash__', '__eq__', '__ne__'):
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
                            elif attr == '__hash__':
                                hash(bad)
                            elif attr == '__eq__':
                                _ = bad == valid_v1
                            elif attr == '__ne__':
                                _ = bad != valid_v1

        self.assertEqual(sorted(n for n in dir(G.TrustedHistoricalFixture) if not n.startswith('_')),
                         ['count', 'fixture_sha256', 'index', 'schema_name'])
        for label, bad in malformed_fixtures:
            if type(bad) is G.TrustedHistoricalFixture:
                for attr in ('fixture_sha256', 'schema_name', 'count', 'index',
                             '_asdict', '_replace', '__hash__', '__eq__', '__ne__'):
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
                            elif attr == '__hash__':
                                hash(bad)
                            elif attr == '__eq__':
                                _ = bad == valid_fix
                            elif attr == '__ne__':
                                _ = bad != valid_fix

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
