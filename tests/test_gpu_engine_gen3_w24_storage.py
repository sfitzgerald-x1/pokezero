"""Gen 3 batch W24 (PROVISIONAL, written ahead): storage of BattleState.last_item, the persistent per-position lastItem.

Reviewer ruling 4: a historical layout without last_item REFUSES unless provenance establishes zero history (a fresh
initialisation, or demonstrably inactive history: an engine item table whose vocabulary names no eaten or used item).
"No berry held now" is not evidence. Every complete intermediate layout (W13 -> +W05 -> +W09 (no change) -> +W19 -> +W24)
is covered (WIRE-RULINGS "Waves" item 5). The wave-10 integration put W05's generation under W19's, so the table-gate
numbers here are one higher than in the W24 patch (v6 current, v5 = W19):
- gpu_engine/finite_gameplay_comparison.py: STATE_FIELDS (complete W24 layout), PRE_LAST_ITEM_FIELDS (complete W19),
  HISTORICAL_LAST_ITEM_UNAVAILABLE, zero_last_item_history / historical_last_item;
- gpu_engine/ordinary_panel.py: _batched fills last_item only through historical_last_item;
- gpu_engine/table_gate.py: ADDED_LEAVES state.last_item, schema v6 current, v5 historical (omits exactly last_item);
  a historical load fills last_item only with zero-history provenance (refuse_historical_last_item: fresh rows, or
  world metadata bound by the snapshot's recorded metadata_sha256; else HISTORICAL_LAST_ITEM_REFUSAL), marks the fill
  (Snapshot.historical_fills, kept when a Snapshot is rebuilt from its parts) and save_snapshot refuses a filled
  snapshot (review fix 1, round 2); the W19 nature gate extended to last_item (an I2 berry recyclable from last_item needs a nature);
- gpu_engine/future_state.py: LAST_ITEM_FIELD rows and LAST_ITEM_UNREPRESENTED.

Nothing in this file has been run by its author (written without a shell).
"""
from collections import namedtuple
import dataclasses
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
HAS_JAX = bool(importlib.util.find_spec('jax'))


def _layout_and_packet(fields, **live):
    """A one-battle packet from empty_state (turn 0, done: a never-started template); `live` overrides leaves."""
    from gpu_engine.state import empty_state
    s = empty_state(1, seed=24)
    packet, layout = {}, {}
    for name in fields:
        value = np.asarray(live[name]) if name in live else np.asarray(getattr(s, name))
        packet[name] = value
        layout[name] = {'shape': list(value.shape[1:]), 'dtype': str(value.dtype)}
    return s, packet, layout


def _started(fields):
    """The same packet for a battle in progress (turn 3, not done, entries made): no zero-history provenance."""
    return _layout_and_packet(fields, turn=np.asarray([3], np.int32), done=np.asarray([False]),
                              entry_pending=np.zeros((1, 2), bool))


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class ComparisonLayoutTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from gpu_engine import finite_gameplay_comparison as fgc, items
        from gpu_engine.state import BattleState
        from tests.test_gpu_engine_gen3_w24 import transition_metadata, ITEMS
        cls.f, cls.State = fgc, BattleState
        cls.table = items.from_metadata(transition_metadata())
        meta = transition_metadata()
        meta['vocabulary'] = dict(meta['vocabulary'], items=['_none', '#noeffect', 'leftovers', 'mail', 'choiceband'])
        cls.inactive = items.from_metadata(meta)          # no eaten / used item in the vocabulary
        cls.items = ITEMS

    def test_the_complete_layouts(self):
        f = self.f
        self.assertEqual(f.LAST_ITEM_FIELDS, ('last_item',))
        self.assertEqual(f.STATE_FIELDS, frozenset(self.State._fields))
        self.assertEqual(f.PRE_COPY_FIELDS - f.PRE_LAST_ITEM_FIELDS, frozenset({'last_item'}))
        self.assertEqual(f.PRE_LAST_ITEM_FIELDS - f.PRE_CRIT_THIRD_FIELDS, frozenset({'crit_third_draws'}))
        self.assertEqual(f.PRE_CRIT_THIRD_FIELDS - f.PRE_HELD_EXTRA_FIELDS, frozenset({'quick_claw_draw', 'held_extra_draws'}))
        self.assertEqual(f.STATE_SCHEMAS[:7], (f.STATE_FIELDS, f.PRE_CALLER_FIELDS, f.PRE_BOUNCE_ACCURACY_FIELDS,
                                               f.PRE_COPY_FIELDS, f.PRE_LAST_ITEM_FIELDS, f.PRE_CRIT_THIRD_FIELDS,
                                               f.PRE_HELD_EXTRA_FIELDS))
        self.assertEqual(len(f.STATE_FIELDS), 127)
        self.assertEqual(len(f.STATE_SCHEMAS), 22)
        self.assertEqual(len(set(f.STATE_SCHEMAS)), len(f.STATE_SCHEMAS))
        for schema in f.STATE_SCHEMAS[4:]:
            self.assertNotIn('last_item', schema)

    def test_round_trip_of_the_complete_w24_layout(self):
        _, packet, layout = _started(self.State._fields)
        packet['last_item'] = np.asarray([[5, 0]], np.int32)
        out = self.f.decode_state(packet, layout)
        self.assertEqual(np.asarray(out.last_item).tolist(), [[5, 0]])
        for name in self.State._fields:
            np.testing.assert_array_equal(np.asarray(getattr(out, name)), np.asarray(packet[name]), name)

    def test_fresh_template_of_every_older_layout_zero_fills(self):
        for schema in self.f.STATE_SCHEMAS[4:]:
            if schema - frozenset(self.State._fields):
                continue
            with self.subTest(schema=len(schema)):
                _, packet, layout = _layout_and_packet([n for n in self.State._fields if n in schema])
                try:
                    out = self.f.decode_state(packet, layout)
                except ValueError as error:
                    self.assertNotIn('LAST_ITEM', str(error))   # older layouts refuse on their own grounds only
                    continue
                self.assertEqual(np.asarray(out.last_item).tolist(), [[0, 0]])

    def test_a_started_historical_root_refuses_by_name(self):
        """No berry is held now, yet the history is unknown: refused (reviewer ruling 4)."""
        for schema in (self.f.PRE_LAST_ITEM_FIELDS, self.f.PRE_ITEM_PICK_FIELDS, self.f.PRE_MULTIHIT_FIELDS):
            with self.subTest(schema=len(schema)):
                _, packet, layout = _started(sorted(schema))
                with self.assertRaisesRegex(ValueError, self.f.HISTORICAL_LAST_ITEM_UNAVAILABLE):
                    self.f.decode_state(packet, layout, installations=self.f.FRESH_CONSTRUCTION,
                                        consumed=np.asarray(self.table.consumed))

    def test_demonstrably_inactive_history_zero_fills(self):
        _, packet, layout = _started(sorted(self.f.PRE_LAST_ITEM_FIELDS))
        out = self.f.decode_state(packet, layout, consumed=np.asarray(self.inactive.consumed))
        self.assertEqual(np.asarray(out.last_item).tolist(), [[0, 0]])

    def test_zero_history_predicate(self):
        z = self.f.zero_last_item_history
        fresh = dict(turn=np.asarray([0]), entry_pending=np.ones((1, 2), bool), done=np.asarray([False]))
        template = dict(turn=np.asarray([0]), entry_pending=np.zeros((1, 2), bool), done=np.asarray([True]))
        started = dict(turn=np.asarray([0]), entry_pending=np.zeros((1, 2), bool), done=np.asarray([False]))
        later = dict(turn=np.asarray([4]), entry_pending=np.ones((1, 2), bool), done=np.asarray([False]))
        self.assertTrue(z(fresh));self.assertTrue(z(template))
        self.assertFalse(z(started));self.assertFalse(z(later))
        self.assertTrue(z(later, np.zeros(5, bool)))
        self.assertFalse(z(later, np.asarray([False, True])))

    def test_partial_and_malformed_last_item_refuse(self):
        _, packet, layout = _layout_and_packet(self.State._fields)
        bad = dict(layout, last_item={'shape': [2, 6], 'dtype': 'int32'})
        with self.assertRaisesRegex(ValueError, 'actual state shape/type changed: last_item'):
            self.f.decode_state(packet, bad)
        # last_item without W19's leaves, or without W05's copy, is no complete layout.
        for missing in (('nature', 'item_pick_draws'), ('multihit_draws',), ('multihit_draws', 'nature', 'item_pick_draws')):
            with self.subTest(missing=missing):
                fields = [n for n in self.State._fields if n not in missing]
                _, packet, layout = _layout_and_packet(fields)
                with self.assertRaisesRegex(ValueError, 'literal complete actual state packet required'):
                    self.f.decode_state(packet, layout)

    def test_the_nature_gate_reads_last_item(self):
        """Reviewer correction 9: an I2 berry only in last_item (recyclable) needs a verified nature, as a held one."""
        from tests.test_gpu_engine_gen3_w24 import ORAN
        _, packet, layout = _layout_and_packet(self.State._fields)
        packet['last_item'] = np.asarray([[ORAN, 0]], np.int32)
        packet['nature'] = np.zeros((1, 2, 6), np.int32)
        with self.assertRaisesRegex(ValueError, self.f.HISTORICAL_I2_NATURE_UNAVAILABLE):
            self.f.refuse_historical_i2({name: packet[name] for name in packet}, self.table)
        with self.assertRaisesRegex(ValueError, self.f.HISTORICAL_I2_NATURE_UNAVAILABLE):
            self.f.decode_state(packet, layout, i2_table=self.table)


def _root(fields, **overrides):
    from gpu_engine.state import empty_state
    s = empty_state(1, seed=24)
    out = {name: np.asarray(getattr(s, name))[0].tolist() for name in fields}
    out.update(overrides)
    return out


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class OrdinaryPanelLayoutTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from gpu_engine import finite_gameplay_comparison as fgc, items, ordinary_panel
        from gpu_engine.state import BattleState
        from tests.test_gpu_engine_gen3_w24 import transition_metadata
        cls.p, cls.f, cls.State = ordinary_panel, fgc, BattleState
        cls.table = items.from_metadata(transition_metadata())

    def test_the_current_root_keeps_last_item(self):
        root = _root(self.State._fields, last_item=[7, 0], turn=3, done=False)
        out = self.p._batched(root, i2_table=self.table)
        self.assertEqual(np.asarray(out.last_item).tolist(), [[7, 0]])

    def test_recyclable_berry_needs_valid_natures(self):
        from tests.test_gpu_engine_gen3_w24 import ORAN
        root = _root(self.State._fields, last_item=[ORAN, 0], nature=[[0] * 6] * 2)
        with self.assertRaisesRegex(ValueError, self.f.HISTORICAL_I2_NATURE_UNAVAILABLE):
            self.p._batched(root, i2_table=self.table)

    def test_a_wave9_root_zero_fills_only_with_zero_history(self):
        fields = [n for n in self.State._fields if n in self.f.PRE_LAST_ITEM_FIELDS]
        out = self.p._batched(_root(fields), i2_table=self.table)
        self.assertEqual(np.asarray(out.last_item).tolist(), [[0, 0]])
        started = _root(fields, turn=3, done=False, entry_pending=[False, False])
        with self.assertRaisesRegex(ValueError, self.f.HISTORICAL_LAST_ITEM_UNAVAILABLE):
            self.p._batched(started, i2_table=self.table)

    def test_last_item_on_a_layout_before_w19_refuses(self):
        fields = [n for n in self.State._fields if n not in ('nature', 'item_pick_draws')]
        with self.assertRaises(ValueError):
            self.p._batched(_root(fields), i2_table=self.table)


class TableGateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from gpu_engine import table_gate as G
        cls.G = G

    def _state(self, turn=3, entry=False, done=False):
        """A two-battle state carrying hp, the battle-progress leaves and every registered extension leaf (neutral)."""
        G = self.G
        names = {path: path.split('.', 1)[1] for path in G.ADDED_LEAVES}
        S = namedtuple('S', ['hp', 'turn', 'entry_pending', 'done'] + list(names.values()))
        values = dict(hp=np.full((2, 2), 7, np.int32), turn=np.full((2,), turn, np.int32),
                      entry_pending=np.full((2, 2), entry), done=np.full((2,), done))
        for path, spec in G.ADDED_LEAVES.items():
            values[names[path]] = np.full((2,) + tuple(spec.shape_suffix), spec.fill, np.dtype(spec.dtype))
        return S(**values)

    # Review round 2: world metadata is evidence only when the snapshot records it (identity metadata_sha256).
    NO_EATEN = {'vocabulary': {'items': ['_none', 'leftovers']}}
    EATEN = {'vocabulary': {'items': ['_none', 'leftovers', 'oranberry']}}

    def _v13_file(self, d, state, metadata=None, name='v13'):
        """``state`` saved under the current layout, then rewritten as the historical v13 layout (last_item dropped). With
        ``metadata`` the header records that world's canonical digest (metadata_sha256), as a recorded fixture does."""
        G = self.G
        P = namedtuple('P', 'turn')
        snap = G.Snapshot(np.zeros(1, np.int32), np.zeros((1, 2, 2), np.bool_), [state], [P(np.full((2,), 3, np.int32))])
        current = Path(d) / f'{name}_current.npz'
        G.save_snapshot(current, snap, schema=G.SCHEMA, games=2)
        v13_drop = {'0/state.last_item', '0/state.mimic_restore', '0/state.pp_ups',
                    '0/state.last_used_move', '0/state.last_used_type', '0/state.conversion_type_draws',
                    '0/state.bounce_accuracy_draws', '0/state.last_attacked_move', '0/state.last_attacker',
                    '0/state.prev_attacked_move', '0/state.prev_attacker',
                    '0/state.caller_pick_draws', '0/state.metronome_draws'}
        with np.load(current, allow_pickle=False) as data:
            stored = {k: data[k] for k in data.files if k not in v13_drop}
        header = {'schema': G.SCHEMA, 'games': 2, 'snapshot_schema': G.V13_SNAPSHOT_SCHEMA}
        if metadata is not None:
            header['metadata_sha256'] = G.metadata_digest(metadata)
        stored['identity'] = np.frombuffer(json.dumps(header, sort_keys=True).encode(), np.uint8)
        path = Path(d) / f'{name}.npz'
        np.savez(path, **stored)
        return current, path, P(np.ones((2,), np.int32))

    def test_a_started_historical_snapshot_refuses_without_provenance(self):
        """Review fix 1 (ruling C1): a v13 snapshot of battles in progress stored no last_item; no lastItem is invented.
        Review round 2: a caller's table or vocabulary is evidence only when the snapshot itself records that world."""
        G = self.G
        Table = namedtuple('Table', 'consumed')
        with tempfile.TemporaryDirectory() as d:
            started = self._state(turn=3)
            _, path, public = self._v13_file(d, started)
            _, eaten_path, _ = self._v13_file(d, started, metadata=self.EATEN, name='eaten')
            cases = (
                ('nothing given', path, {}),
                ('an item table without the column', path, dict(item_table=namedtuple('T', 'x')(1))),
                ('a hand-made all-false consumed table (an unbound object proves nothing)', path,
                 dict(item_table=Table(np.zeros(4, np.bool_)))),
                ('a consumable-free vocabulary the snapshot does not record', path, dict(world_metadata=self.NO_EATEN)),
                ('a consumable-free vocabulary other than the recorded world', eaten_path,
                 dict(world_metadata=self.NO_EATEN)),
                ('the recorded world, whose vocabulary has an eaten item', eaten_path, dict(world_metadata=self.EATEN)))
            for label, where, given in cases:
                with self.subTest(label), self.assertRaisesRegex(G.Refused, G.HISTORICAL_LAST_ITEM_REFUSAL):
                    G.load_snapshot(where, started, public, expected_schema=G.V13_SNAPSHOT_SCHEMA, **given)
            # Turn 0 with the entries made and the battle not over is no fresh initialisation either.
            _, path, public = self._v13_file(d, self._state(turn=0, entry=False, done=False))
            with self.assertRaisesRegex(G.Refused, G.HISTORICAL_LAST_ITEM_REFUSAL):
                G.load_snapshot(path, started, public, expected_schema=G.V13_SNAPSHOT_SCHEMA)

    def test_zero_history_provenance_admits_the_fill_and_marks_it(self):
        G = self.G
        with tempfile.TemporaryDirectory() as d:
            for label, state, metadata in (
                    ('fresh initialisation', self._state(turn=0, entry=True), None),
                    ('never-started template', self._state(turn=0, done=True), None),
                    ('the recorded world names no eaten or used item', self._state(turn=3), self.NO_EATEN)):
                with self.subTest(label):
                    current, path, public = self._v13_file(d, state, metadata=metadata)
                    snap, ident = G.load_snapshot(path, state, public, expected_schema=G.V13_SNAPSHOT_SCHEMA,
                                                  world_metadata=metadata)
                    self.assertEqual(ident['snapshot_schema'], G.V13_SNAPSHOT_SCHEMA)
                    self.assertEqual(np.asarray(snap.states[0].last_item).tolist(), [[0, 0], [0, 0]])
                    self.assertEqual(snap.historical_fills, (
                        'state.bounce_accuracy_draws', 'state.caller_pick_draws', 'state.conversion_type_draws',
                        'state.last_attacked_move', 'state.last_attacker', 'state.last_item', 'state.last_used_move',
                        'state.last_used_type', 'state.metronome_draws', 'state.mimic_restore', 'state.pp_ups',
                        'state.prev_attacked_move', 'state.prev_attacker'))
                    # A proven fill is still never restamped as the current layout, nor a replay root.
                    with self.assertRaisesRegex(G.Refused, G.HISTORICAL_LAST_ITEM_REFUSAL):
                        G.save_snapshot(Path(d) / 'restamped.npz', snap, schema=G.SCHEMA, games=2)
                    self.assertFalse((Path(d) / 'restamped.npz').exists())
                    with self.assertRaisesRegex(G.Refused, G.HISTORICAL_LAST_ITEM_REFUSAL):
                        G.refuse_last_item_fill(snap)
                    # Review round 2: the mark survives a Snapshot rebuilt from the load's parts, and a replace that
                    # drops it; a mark removed by hand still refuses (the filled arrays are registered by identity).
                    rebuilt = G.Snapshot(snap.steps, snap.requested, snap.states, snap.publics)
                    self.assertEqual(rebuilt.historical_fills, ('state.last_item',))
                    self.assertEqual(dataclasses.replace(snap, historical_fills=()).historical_fills, ('state.last_item',))
                    rebuilt.historical_fills = ()
                    with self.assertRaisesRegex(G.Refused, G.HISTORICAL_LAST_ITEM_REFUSAL):
                        G.save_snapshot(Path(d) / 'rebuilt.npz', rebuilt, schema=G.SCHEMA, games=2)
                    # Documented limit: a COPY of the leaf is a new object and carries no mark.
                    copied = G.Snapshot(snap.steps, snap.requested,
                                        [s._replace(last_item=np.array(s.last_item)) for s in snap.states], snap.publics)
                    self.assertEqual(copied.historical_fills, ())
                    # The current layout's load fills nothing and saves again.
                    loaded, _ = G.load_snapshot(current, state, public)
                    self.assertEqual(loaded.historical_fills, ())
                    G.refuse_last_item_fill(loaded)
                    G.save_snapshot(Path(d) / 'again.npz', loaded, schema=G.SCHEMA, games=2)

    def test_a_state_without_progress_leaves_establishes_nothing(self):
        G = self.G
        Bare = namedtuple('Bare', 'hp')
        with self.assertRaisesRegex(G.Refused, G.HISTORICAL_LAST_ITEM_REFUSAL):
            G.refuse_historical_last_item([Bare(np.ones((2, 2), np.int32))], None)

    def test_world_metadata_binds_to_the_recorded_digest(self):
        """Review round 2: only the snapshot's own recorded world (identity metadata_sha256) is evidence."""
        G = self.G
        bare = [namedtuple('Bare', 'hp')(np.ones((2, 2), np.int32))]
        recorded = {'metadata_sha256': G.metadata_digest(self.NO_EATEN)}
        G.refuse_historical_last_item(bare, recorded, self.NO_EATEN)      # bound, consumable-free: admitted
        # A recorded vocabulary may hold display names; the world normalises them (table_gate_world._id), so must this.
        display = {'vocabulary': {'items': ['_none', 'Lum Berry']}}
        for label, identity, metadata in (
                ('bound, an eaten item under its display name', {'metadata_sha256': G.metadata_digest(display)},
                 display),
                ('no recorded digest', {}, self.NO_EATEN),
                ('not a dict identity', None, self.NO_EATEN),
                ('another world', {'metadata_sha256': G.metadata_digest(self.EATEN)}, self.NO_EATEN),
                ('bound, but an eaten item', {'metadata_sha256': G.metadata_digest(self.EATEN)}, self.EATEN),
                ('bound, but no item vocabulary', {'metadata_sha256': G.metadata_digest({'x': 1})}, {'x': 1})):
            with self.subTest(label), self.assertRaisesRegex(G.Refused, G.HISTORICAL_LAST_ITEM_REFUSAL):
                G.refuse_historical_last_item(bare, identity, metadata)

    def test_the_canonical_v1_fixture_is_digest_bound_encode_only(self):
        """The single SHA-256-pinned canonical v1 corpus in TRUSTED_HISTORICAL_FIXTURES (c754f58c...) loads for
        encode_snapshot consumers only (observe never reads state.last_item), while still carrying the filled-last_item
        marker so save_snapshot and refuse_last_item_fill refuse it; direct refuse_historical_last_item and any
        1-byte-modified copy still fail closed by name."""
        G = self.G
        with np.load(ROOT / 'tests' / 'fixtures' / 'table_gate' / 'states.npz', allow_pickle=False) as data:
            stored = {k: data[k] for k in data.files}
        self.assertEqual(G.TRUSTED_HISTORICAL_FIXTURES[G._stored_fixture_digest(stored)].schema_name,
                         G.LEGACY_SNAPSHOT_SCHEMA)
        self.assertIn('state.last_item', G.SNAPSHOT_SCHEMAS[G.LEGACY_SNAPSHOT_SCHEMA].omitted_leaves)
        Progress = namedtuple('Progress', 'turn entry_pending done')
        states = [Progress(stored[f'{k}/state.turn'], stored[f'{k}/state.entry_pending'], stored[f'{k}/state.done'])
                  for k in range(len(stored['steps']))]
        with self.assertRaisesRegex(G.Refused, G.HISTORICAL_LAST_ITEM_REFUSAL):
            G.refuse_historical_last_item(states, None)

    @unittest.skipUnless(HAS_JAX, 'requires JAX')
    def test_canonical_v1_fixture_loads_marked_and_modified_copy_refuses(self):
        import os, shutil, tempfile, dataclasses, jax
        from _showdown_root import has_showdown, showdown_root
        from pokezero.dex import load_showdown_dex_cached
        from pokezero.live_protocol_actor import ActorContract
        from pokezero.randbat import load_gen3_randbat_source_cached
        from pokezero.randbat_vocab import gen3_category_vocabulary
        from gpu_engine import engine_device_observation as encoder, source_provenance, table_gate_fixture as F, team_pool, transition
        from gpu_engine.state import empty_state
        from gpu_engine.table_gate_world import FIXTURE
        if not has_showdown():
            self.skipTest('the fixture is bound to the pinned generator\'s teams and tables')
        G = self.G
        root = str(showdown_root())
        node_bin = os.environ.get('NODE') or shutil.which('node') or 'node'
        with tempfile.TemporaryDirectory() as td:
            folder = Path(td)
            team_pool.generate(folder / 'teams.npz', teams=4, seed_start=1, node=node_bin,
                               showdown_root=root, source_commit_label=F.APRIL_SHOWDOWN_COMMIT)
            metadata = source_provenance.load_constructor_pool(folder / 'teams.npz').metadata()
            contract = dataclasses.replace(ActorContract.champion(), self_moves=True, set_posterior_law=3)
            catalog = F._compile_fixture_catalog(
                load_gen3_randbat_source_cached(root), load_showdown_dex_cached(root),
                gen3_category_vocabulary(root, include_feature_pack_v4=True), contract)
            obs_tables = encoder.compile_tables(metadata, catalog=catalog)
            engine_tables = transition.tables_from_metadata(metadata)
            out_shape = jax.eval_shape(
                lambda s: transition.initialize_with_public(s, engine_tables, belief_tables=obs_tables.belief),
                empty_state(32))
            state_tpl, public_tpl = out_shape.state, out_shape.trackers
            snap, identity = G.load_snapshot(FIXTURE, state_tpl, public_tpl)
            self.assertEqual(G.snapshot_digest(snap), F.STORED_STATE_SNAPSHOT_SHA256)
            self.assertIn('state.last_item', snap.historical_fills)
            # Encode-only proof: encode_snapshot succeeds and never reads state.last_item (bit-identical under perturbation).
            bundle = G.Bundle(obs_tables)
            enc0 = G.encode_snapshot(snap, engine_tables, bundle)
            perturbed = G.Snapshot(
                snap.steps, snap.requested,
                [s._replace(last_item=np.full_like(np.asarray(s.last_item), 17)) for s in snap.states],
                snap.publics,
            )
            enc1 = G.encode_snapshot(perturbed, engine_tables, bundle)
            for name in sorted(enc0.observation):
                np.testing.assert_array_equal(enc0.observation[name], enc1.observation[name], name)
            with self.assertRaisesRegex(G.Refused, G.HISTORICAL_LAST_ITEM_REFUSAL):
                G.refuse_last_item_fill(snap)
            out = folder / 'restamp.npz'
            with self.assertRaisesRegex(G.Refused, G.HISTORICAL_LAST_ITEM_REFUSAL):
                G.save_snapshot(out, snap, schema=G.SCHEMA, games=32)
            # Perturb 1 byte of the canonical fixture: file_sha no longer matches TRUSTED_HISTORICAL_FIXTURES -> refuses!
            with np.load(FIXTURE, allow_pickle=False) as data:
                mutated = {k: data[k].copy() for k in data.files}
            mutated['1/state.turn'][0] = mutated['1/state.turn'][0] + 1
            bad = folder / 'mutated.npz'
            np.savez(bad, **mutated)
            with self.assertRaisesRegex(G.Refused, G.HISTORICAL_LAST_ITEM_REFUSAL):
                G.load_snapshot(bad, state_tpl, public_tpl, expected_schema=G.LEGACY_SNAPSHOT_SCHEMA)

    def test_registry_and_schemas(self):
        G = self.G
        w26 = ('state.bounce_accuracy_draws', 'state.caller_pick_draws', 'state.conversion_type_draws',
               'state.last_attacked_move', 'state.last_attacker', 'state.last_used_move', 'state.last_used_type',
               'state.metronome_draws', 'state.mimic_restore', 'state.pp_ups',
               'state.prev_attacked_move', 'state.prev_attacker')
        self.assertEqual(G.CURRENT_SNAPSHOT_SCHEMA, 'pokezero.table_gate.snapshot.v17')
        self.assertEqual(G.V16_SNAPSHOT_SCHEMA, 'pokezero.table_gate.snapshot.v16')
        self.assertEqual(G.V15_SNAPSHOT_SCHEMA, 'pokezero.table_gate.snapshot.v15')
        self.assertEqual(G.V14_SNAPSHOT_SCHEMA, 'pokezero.table_gate.snapshot.v14')
        self.assertEqual(G.V13_SNAPSHOT_SCHEMA, 'pokezero.table_gate.snapshot.v13')
        spec = G.ADDED_LEAVES['state.last_item']
        self.assertEqual((spec.path, tuple(spec.shape_suffix), spec.dtype, spec.fill), ('state.last_item', (2,), 'int32', 0))
        self.assertEqual(tuple(G.SNAPSHOT_SCHEMAS[G.V13_SNAPSHOT_SCHEMA].omitted_leaves), tuple(sorted(('state.last_item',) + w26)))
        self.assertEqual(tuple(G.SNAPSHOT_SCHEMAS[G.V14_SNAPSHOT_SCHEMA].omitted_leaves), w26)
        self.assertEqual(tuple(G.SNAPSHOT_SCHEMAS[G.CURRENT_SNAPSHOT_SCHEMA].omitted_leaves), ())
        for name in (G.LEGACY_SNAPSHOT_SCHEMA, G.V2_SNAPSHOT_SCHEMA, G.V3_SNAPSHOT_SCHEMA, G.V4_SNAPSHOT_SCHEMA,
                     G.V5_SNAPSHOT_SCHEMA, G.V6_SNAPSHOT_SCHEMA, G.V7_SNAPSHOT_SCHEMA, G.V8_SNAPSHOT_SCHEMA,
                     G.V9_SNAPSHOT_SCHEMA, G.V10_SNAPSHOT_SCHEMA, G.V11_SNAPSHOT_SCHEMA, G.V12_SNAPSHOT_SCHEMA):
            self.assertIn('state.last_item', set(G.SNAPSHOT_SCHEMAS[name].omitted_leaves), name)

    @unittest.skipUnless(HAS_JAX, 'requires JAX')
    def test_the_nature_gate_reads_last_item(self):
        from collections import namedtuple
        from gpu_engine import items
        from tests.test_gpu_engine_gen3_w24 import transition_metadata, ORAN, LEFTOVERS
        G = self.G
        table = items.from_metadata(transition_metadata())
        S = namedtuple('S', 'item nature last_item')
        held = np.full((2, 2, 6), LEFTOVERS, np.int32)
        last = np.zeros((2, 2), np.int32);last[1, 0] = ORAN
        with self.assertRaisesRegex(G.Refused, G.HISTORICAL_I2_NATURE_REFUSAL):
            G.refuse_missing_i2_nature([S(held, np.zeros((2, 2, 6), np.int32), last)], table)
        nature = np.zeros((2, 2, 6), np.int32);nature[1] = 9
        G.refuse_missing_i2_nature([S(held, nature, last)], table)
        # Review fix 5: the leaf is read directly. A state without it cannot rule out a recyclable I2 berry, so it is
        # refused by name even where its held items and natures would pass.
        Old = namedtuple('Old', 'item nature')
        with self.assertRaisesRegex(G.Refused, G.HISTORICAL_I2_NATURE_REFUSAL):
            G.refuse_missing_i2_nature([Old(held, nature)], table)


class FutureStateTests(unittest.TestCase):
    """The mapper itself (future_state.native_input_from_jax on authored dictionaries, the native side the authored FAKE
    module of tests/test_gpu_engine_future_state.py). Review fix 2 (ruling G): Recycle in the inventory refuses unless
    no lastItem exists now and none can be written later."""

    def setUp(self):
        from gpu_engine import future_state as fs
        from tests.test_gpu_engine_future_state import FAKE, fixture
        self.fs, self.fake = fs, FAKE
        self.data, self.meta = fixture()
        self.meta['vocabulary']['moves'] = self.meta['vocabulary']['moves'] + ['recycle']
        self.meta['vocabulary']['items'] = self.meta['vocabulary']['items'] + ['leftovers', 'lumberry', 'oranberry']
        self.recycle = self.meta['vocabulary']['moves'].index('recycle')
        self.ids = {name: self.meta['vocabulary']['items'].index(name) for name in ('leftovers', 'lumberry', 'oranberry')}

    def codes(self, data):
        out = self.fs.native_input_from_jax(data, None, self.meta, module=self.fake)
        return {(g.field, g.code) for g in getattr(out, 'gaps', ())}

    def with_recycle(self, data, side=0, slot=0):
        data['moves'][side][slot][1] = self.recycle
        return data

    def test_policy_rows(self):
        fs = self.fs
        self.assertEqual(fs.LAST_ITEM_FIELD, 'last_item')
        self.assertIn('last_item', fs.FIELD_POLICY)
        self.assertEqual(tuple(fs.SHAPES['last_item']), (2,))

    @unittest.skipUnless(HAS_JAX, 'requires JAX')
    def test_the_consumable_set_is_the_engine_s(self):
        from gpu_engine import item_transfer
        self.assertEqual(self.fs.RECYCLE_CONSUMABLE_ITEMS, frozenset(item_transfer.CONSUMED_ITEMS))

    def test_recycle_with_nothing_to_recycle_maps(self):
        from copy import deepcopy
        gap = ('last_item', 'LAST_ITEM_UNREPRESENTED')
        self.assertNotIn(gap, self.codes(self.with_recycle(deepcopy(self.data))))
        held = self.with_recycle(deepcopy(self.data))
        held['item'][1][3] = self.ids['leftovers']                      # held, but nothing eats or uses it
        self.assertNotIn(gap, self.codes(held))

    def test_recycle_refuses_whenever_a_lastitem_can_exist(self):
        from copy import deepcopy
        gap = ('last_item', 'LAST_ITEM_UNREPRESENTED')
        cases = {}
        last = self.with_recycle(deepcopy(self.data)); last['last_item'] = [self.ids['lumberry'], 0]
        cases['a nonzero last_item'] = last
        own = self.with_recycle(deepcopy(self.data)); own['item'][0][0] = self.ids['oranberry']
        cases['the Recycle user holds a berry (last_item 0)'] = own
        foe = self.with_recycle(deepcopy(self.data)); foe['item'][1][4] = self.ids['lumberry']
        cases['a foe bench Pokemon holds a stealable berry (last_item 0)'] = foe
        historical = self.with_recycle(deepcopy(self.data)); del historical['last_item']
        cases['a historical state without the leaf'] = historical
        for label, data in cases.items():
            with self.subTest(label):
                self.assertIn(gap, self.codes(data))

    # Callers and move acquisitions that can reach Recycle outside the fixed inventory: Metronome (Recycle is
    # Metronome-callable), Assist (a teammate's Recycle), Mimic / Sketch (the foe's last move) and Transform (the foe's
    # moves). Mirror Move cannot (Recycle has no mirror flag); Gen 3 Nature Power always calls Swift.
    RECYCLE_REACHERS = ('metronome', 'assist', 'mimic', 'sketch', 'transform')

    def test_guard_the_ordinary_key_rests_on_the_recycle_refusals(self):
        """Review round 2 GUARD. The ordinary CanonicalFuture key (canonical_jax_future) does not carry the successor's
        last_item, so its safety rests entirely on two refusals: LAST_ITEM_UNREPRESENTED (Recycle in the fixed
        inventory while a lastItem can exist) and DYNAMIC_HISTORY_CONTEXT_UNRESOLVED (a caller or acquisition that can
        reach Recycle). This fails if either refusal is retired while the ordinary key still ignores last_item; binding
        last_item into the ordinary key (two states differing only in it get different keys, or the changed one
        refuses) releases both. JAX-free (the authored FAKE native module); not run on the authoring machine."""
        from copy import deepcopy
        fs = self.fs
        data = deepcopy(self.data)
        native = fs.native_input_from_jax(data, None, self.meta, module=self.fake)
        self.assertIsInstance(native, fs.NativeInput, getattr(native, 'gaps', native))
        changed = deepcopy(data); changed['last_item'] = [self.ids['lumberry'], 0]
        left = fs.canonical_jax_future(data, None, self.meta, certificate=native.certificate)
        right = fs.canonical_jax_future(changed, None, self.meta, certificate=native.certificate)
        self.assertIsInstance(left, fs.CanonicalFuture)
        if isinstance(right, fs.CanonicalFuture):
            if right.key != left.key:
                return   # the ordinary key now distinguishes last_item: the two refusals below may be retired
        elif any(gap.field == 'last_item' for gap in right.gaps):
            return   # the changed state refuses on last_item itself: the ordinary key no longer ignores it
        else:
            self.fail(f'the changed state refused for a reason unrelated to last_item: {right.gaps}')
        unbound = ('the ordinary CanonicalFuture key ignores last_item, so this refusal must stand until the '
                   "successor's last_item is added to that key")
        recycle = self.with_recycle(deepcopy(self.data)); recycle['item'][0][0] = self.ids['oranberry']
        self.assertIn(('last_item', 'LAST_ITEM_UNREPRESENTED'), self.codes(recycle), unbound)
        self.meta['vocabulary']['moves'] = self.meta['vocabulary']['moves'] + list(self.RECYCLE_REACHERS)
        for name in self.RECYCLE_REACHERS:
            with self.subTest(caller=name):
                self.assertIn(name, fs.DYNAMIC_INVENTORY, unbound)
                caller = deepcopy(self.data)
                caller['moves'][0][0][1] = self.meta['vocabulary']['moves'].index(name)
                self.assertIn(('moves', 'DYNAMIC_HISTORY_CONTEXT_UNRESOLVED'), self.codes(caller), unbound)

    def test_without_recycle_no_last_item_gap(self):
        from copy import deepcopy
        data = deepcopy(self.data)
        data['last_item'] = [self.ids['lumberry'], 0]
        data['item'][0][0] = self.ids['oranberry']
        self.assertNotIn('LAST_ITEM_UNREPRESENTED', {code for _, code in self.codes(data)})
        historical = deepcopy(self.data); del historical['last_item']
        self.assertNotIn('LAST_ITEM_UNREPRESENTED', {code for _, code in self.codes(historical)})


class ConditionedKeyTests(unittest.TestCase):
    """Review fix 3 (ruling G, future-state identity): the bound suspended certificate drops the inactive addresses, so
    conditioned_future._complete_key binds the persistent last_item itself (required keyword-only argument). Authored
    inputs only (tests/test_gpu_engine_future_state.py's fixture and FAKE native module); no JAX, no native oracle."""

    def setUp(self):
        from types import SimpleNamespace
        from gpu_engine import conditioned_future as c, future_state as fs
        self.c, self.fs = c, fs
        self.physical = SimpleNamespace(
            key=(('hp', 1), *((f'party_order[{s}][{p}]', p) for s in range(2) for p in range(6))),
            certificate=None, raw_jax=(), raw_native=None)

    def banks(self):
        """The saved banks _complete_key requires beside last_item (a closed root's zeros)."""
        c = self.c
        return dict(saved_residual_ties=c._NO_RESIDUAL_TIES, saved_multihit=c._NO_MULTIHIT,
                    saved_delayed_accuracy=(0, 0), saved_lock_fatigue=(0, 0),
                    saved_item_pick=c._NO_ITEM_PICK, saved_quick_claw=c.NO_QUICK_CLAW_ROLL,
                    saved_held_extra=c._NO_HELD_EXTRA, saved_crit_third=c._NO_CRIT_THIRD,
                    saved_conversion_type=c._NO_CONVERSION_TYPE, saved_bounce_accuracy=c._NO_BOUNCE_ACCURACY)

    def key(self, last_item):
        c = self.c
        return c._complete_key(self.physical, (), c._NO_BLOCK, (0, 0), (0, 0), last_item=last_item, **self.banks())

    def test_states_differing_only_in_last_item_have_distinct_keys(self):
        zero, first, second = self.key((0, 0)), self.key((5, 0)), self.key((0, 5))
        self.assertNotEqual(zero.key, first.key)
        self.assertNotEqual(zero.key, second.key)
        self.assertNotEqual(first.key, second.key)       # the position is part of the identity
        self.assertEqual(zero.key, self.key([0, 0]).key)
        self.assertIn(('persistent.last_item[0]', 5), first.key)

    def test_the_argument_is_required_and_validated(self):
        import inspect
        c = self.c
        parameter = inspect.signature(c._complete_key).parameters['last_item']
        self.assertIs(parameter.kind, inspect.Parameter.KEYWORD_ONLY)
        self.assertIs(parameter.default, inspect.Parameter.empty)
        with self.assertRaisesRegex(TypeError, 'last_item'):
            c._complete_key(self.physical, (), c._NO_BLOCK, (0, 0), (0, 0), **self.banks())
        for bad in ((5,), (-1, 0), (1.0, 0), ((1, 2),), (True, 0)):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, 'INVALID_LAST_ITEM'):
                self.key(bad)
        with self.assertRaisesRegex(ValueError, 'MISSING_LAST_ITEM'):
            c._last_item({})

    def _bound(self):
        """A bound suspended input over the authored fixture (closed root, last_item (0, 0)), digest-consistent."""
        from dataclasses import replace
        from tests.test_gpu_engine_future_state import FAKE, fixture
        c, fs = self.c, self.fs
        data, meta = fixture()
        data.update(pending_residual=False, forced_switch=[False, False], baton_pass=[False, False])
        native = fs.native_input_from_jax(data, None, meta, module=FAKE)
        self.assertIsInstance(native, fs.NativeInput, getattr(native, 'gaps', native))
        raw = fs._freeze(data)
        certificate = replace(native.certificate, input_fields=raw)
        capsule = c._from_data(data)
        digest = c._binding_digest('native', raw, capsule, certificate, certificate)
        return c.SuspendedNativeInput('native', raw, capsule, certificate, certificate, digest), data, meta

    def test_a_resumed_successor_whose_last_item_changed_refuses_by_name(self):
        from copy import deepcopy
        c = self.c
        bound, data, meta = self._bound()
        same = c.canonical_resumed_jax(deepcopy(data), None, meta, native_input=bound)
        self.assertNotIn(c.LAST_ITEM_RESUMED_UNREPRESENTED, {g.code for g in getattr(same, 'gaps', ())})
        if not isinstance(same, self.fs.Refused):
            self.assertIn(('persistent.last_item[0]', 0), same.key)
        eaten = deepcopy(data)
        eaten['last_item'] = [1, 0]
        out = c.canonical_resumed_jax(eaten, None, meta, native_input=bound)
        self.assertIsInstance(out, self.fs.Refused)
        self.assertIn(c.LAST_ITEM_RESUMED_UNREPRESENTED, {g.code for g in out.gaps})

    def test_the_bound_input_must_carry_last_item(self):
        from dataclasses import replace
        c = self.c
        bound, _, _ = self._bound()
        raw = tuple((k, v) for k, v in bound.raw_jax if k != 'last_item')
        legacy = replace(bound, raw_jax=raw, certificate=replace(bound.certificate, input_fields=raw))
        with self.assertRaisesRegex(ValueError, 'MISSING_LAST_ITEM'):
            c._check_binding(legacy)


if __name__ == '__main__':
    unittest.main()
