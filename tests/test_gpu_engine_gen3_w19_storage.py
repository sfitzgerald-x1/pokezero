"""Gen 3 batch W19 (wave 6): storage of BattleState.nature and item_pick_draws.

Condition 5 ("covered by the state-schema and storage tests for every complete intermediate layout"):
- gpu_engine/finite_gameplay_comparison.py: STATE_FIELDS (complete W19 layout), PRE_ITEM_PICK_FIELDS (the complete W05
  layout), every older STATE_SCHEMAS layout restoring both W19 leaves as zero; a partial W19 layout refuses; a historical
  root holding an I2 berry refuses by name (HISTORICAL_I2_NATURE_UNAVAILABLE), never a neutral nature;
- gpu_engine/table_gate.py: ADDED_LEAVES state.nature / state.item_pick_draws, schema v5 current, v4 (W05) historical
  (omits exactly the two W19 leaves), the named refusal TABLE_GATE_HISTORICAL_SNAPSHOT_I2_NATURE_UNAVAILABLE;
- gpu_engine/future_state.py: FIELD_POLICY / SHAPES rows.

Nothing in this file has been run by its author (written without a shell).
"""
import importlib.util
from pathlib import Path
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
HAS_JAX = bool(importlib.util.find_spec('jax'))
W19_LEAVES = ('nature', 'item_pick_draws')


def _layout_and_packet(fields):
    from gpu_engine.state import empty_state
    s = empty_state(1, seed=19)
    packet, layout = {}, {}
    for name in fields:
        value = np.asarray(getattr(s, name))
        packet[name] = value
        layout[name] = {'shape': list(value.shape[1:]), 'dtype': str(value.dtype)}
    return s, packet, layout


def _nature_controls():
    """(label, item [2][6], nature [2][6], refused) for a root that stores `nature`. Side 0's lead holds the berry with a
    valid nature unless it is the member under test; every other member is only a potential Trick recipient."""
    from tests.test_gpu_engine_gen3_w19 import FIGY, LEFTOVERS, NATURES, ORAN
    assert len(NATURES) == 26                                                     # '_none' and the 25 Gen 3 natures
    empty = [[0] * 6, [0] * 6]
    figy = [[FIGY] + [0] * 5, [0] * 6]
    for value in range(1, 26):
        yield f'every member nature {value}', figy, [[value] * 6, [value] * 6], False
    for berry in (FIGY, ORAN):
        item = [[berry] + [0] * 5, [0] * 6]
        for member, side, mon in (('holder', 0, 0), ('bench ally', 0, 3), ('foe active', 1, 0), ('foe bench', 1, 5)):
            for bad in (0, -1, 26, 99):
                nature = [[1] * 6, [1] * 6]
                nature[side][mon] = bad
                yield f'item {berry}: {member} nature {bad}', item, nature, True
    yield 'a bench holder, all unset', [[0] * 6, [0] * 5 + [FIGY]], empty, True
    yield 'no item, unset natures', empty, empty, False
    yield 'Leftovers, unset natures', [[LEFTOVERS] * 6, [0] * 6], empty, False


def _nature_layouts(f):
    """Every complete layout that stores `nature`: W25's (127), W27's (121), W26's (120), W24's (115), W18's (114), W21's (113), W17's (111), W11's (108), W10's (106) and W19's (103)."""
    return f.STATE_FIELDS, f.PRE_CALLER_FIELDS, f.PRE_BOUNCE_ACCURACY_FIELDS, f.PRE_COPY_FIELDS, f.PRE_LAST_ITEM_FIELDS, f.PRE_CRIT_THIRD_FIELDS, f.PRE_HELD_EXTRA_FIELDS, f.PRE_PARTY_ORDER_FIELDS, f.PRE_LOCK_ON_FIELDS, f.PRE_RESTRICTION_FIELDS


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class ComparisonLayoutTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from gpu_engine import finite_gameplay_comparison as fgc
        from gpu_engine.state import BattleState
        cls.f, cls.State = fgc, BattleState

    def test_the_complete_layouts(self):
        f = self.f
        self.assertEqual(f.ITEM_PICK_FIELDS, W19_LEAVES)
        self.assertEqual(f.STATE_FIELDS, frozenset(self.State._fields))
        self.assertEqual(f.PRE_RESTRICTION_FIELDS - f.PRE_ITEM_PICK_FIELDS, frozenset(W19_LEAVES))
        self.assertEqual(f.PRE_ITEM_PICK_FIELDS - f.PRE_LOCK_FIELDS, frozenset(f.LOCK_FIELDS))
        self.assertEqual(f.STATE_SCHEMAS[:12], (f.STATE_FIELDS, f.PRE_CALLER_FIELDS, f.PRE_BOUNCE_ACCURACY_FIELDS,
                                                f.PRE_COPY_FIELDS, f.PRE_LAST_ITEM_FIELDS, f.PRE_CRIT_THIRD_FIELDS,
                                                f.PRE_HELD_EXTRA_FIELDS, f.PRE_PARTY_ORDER_FIELDS, f.PRE_LOCK_ON_FIELDS,
                                                f.PRE_RESTRICTION_FIELDS, f.PRE_ITEM_PICK_FIELDS, f.PRE_LOCK_FIELDS))
        self.assertEqual(len(set(f.STATE_SCHEMAS)), len(f.STATE_SCHEMAS))
        for schema in f.STATE_SCHEMAS[10:]:
            self.assertFalse(set(W19_LEAVES) & schema, 'an older layout carries a W19 leaf')

    def test_round_trip_of_the_complete_w19_layout(self):
        s, packet, layout = _layout_and_packet(self.State._fields)
        packet['nature'] = np.full((1, 2, 6), 9, np.int32)
        packet['item_pick_draws'] = np.asarray([[17, 42]], np.int32)
        out = self.f.decode_state(packet, layout)
        self.assertEqual(np.asarray(out.nature).tolist(), packet['nature'].tolist())
        self.assertEqual(np.asarray(out.item_pick_draws).tolist(), [[17, 42]])
        for name in self.State._fields:
            np.testing.assert_array_equal(np.asarray(getattr(out, name)), np.asarray(packet[name]), name)

    def test_every_older_complete_layout_decodes_with_zero_w19_leaves(self):
        historical = self.f.STATE_SCHEMAS[len(_nature_layouts(self.f)):]
        self.assertEqual(len(historical), 12)
        for schema in historical:
            with self.subTest(schema=len(schema)):
                _, packet, layout = _layout_and_packet([n for n in self.State._fields if n in schema])
                if schema == self.f.PRE_TRANSFORM_FIELDS:
                    # This generation predates the fifth effect column.
                    packet['effect_draws'] = np.zeros((1, 2, 4), np.int32)
                    layout['effect_draws']['shape'] = [2, 4]
                out = self.f.decode_state(packet, layout, installations=self.f.FRESH_CONSTRUCTION)
                self.assertEqual(np.asarray(out.nature).tolist(), [[[0] * 6] * 2])
                self.assertEqual(np.asarray(out.item_pick_draws).tolist(), [[0, 0]])

    def test_the_w05_layout_against_the_complete_layout_declaration(self):
        _, packet, layout = _layout_and_packet(sorted(self.f.PRE_ITEM_PICK_FIELDS))
        bank = np.zeros((1, 2, 20), np.int32);bank[0, 0, 0] = 7;bank[0, 1, 19] = 3
        packet['multihit_draws'] = bank
        _, _, full = _layout_and_packet(self.State._fields)
        for label, declared in (('own', layout), ('complete', full)):
            with self.subTest(layout=label):
                out = self.f.decode_state(packet, declared, installations=self.f.FRESH_CONSTRUCTION)
                self.assertEqual(np.asarray(out.item_pick_draws).tolist(), [[0, 0]])
                np.testing.assert_array_equal(np.asarray(out.multihit_draws), bank)   # W05's own copy is kept

    def test_partial_w19_layout_refuses(self):
        for keep in W19_LEAVES:
            with self.subTest(keep=keep):
                fields = [n for n in self.State._fields if n not in W19_LEAVES or n == keep]
                _, packet, layout = _layout_and_packet(fields)
                with self.assertRaisesRegex(ValueError, 'literal complete actual state packet required'):
                    self.f.decode_state(packet, layout)
        # Both W19 leaves on a layout that skips W05's copy.
        fields = [n for n in self.State._fields if n != 'multihit_draws']
        _, packet, layout = _layout_and_packet(fields)
        with self.assertRaisesRegex(ValueError, 'literal complete actual state packet required'):
            self.f.decode_state(packet, layout)

    def test_malformed_w19_leaves_refuse(self):
        _, packet, layout = _layout_and_packet(self.State._fields)
        for name, shape in (('nature', [2, 5]), ('item_pick_draws', [8])):
            with self.subTest(name=name):
                bad = dict(layout, **{name: {'shape': shape, 'dtype': 'int32'}})
                with self.assertRaisesRegex(ValueError, 'actual state shape/type changed: ' + name):
                    self.f.decode_state(packet, bad)
        for value in ([[60, 0]], [[0, -1]]):
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, 'outside its saved column bounds: item_pick_draws'):
                    self.f.decode_state(dict(packet, item_pick_draws=np.asarray(value, np.int32)), layout)

    def test_historical_root_with_an_i2_berry_refuses_by_name(self):
        from gpu_engine import items
        from tests.test_gpu_engine_gen3_w19 import transition_metadata, FIGY, LEFTOVERS
        table = items.from_metadata(transition_metadata())
        _, packet, layout = _layout_and_packet(sorted(self.f.PRE_ITEM_PICK_FIELDS))
        packet['item'] = np.zeros((1, 2, 6), np.int32);packet['item'][0, 1, 4] = FIGY
        with self.assertRaisesRegex(ValueError, self.f.HISTORICAL_I2_NATURE_UNAVAILABLE):
            self.f.decode_state(packet, layout, i2_table=table, installations=self.f.FRESH_CONSTRUCTION)
        packet['item'][0, 1, 4] = LEFTOVERS
        out = self.f.decode_state(packet, layout, i2_table=table, installations=self.f.FRESH_CONSTRUCTION)
        self.assertEqual(np.asarray(out.nature).tolist(), [[[0] * 6] * 2])

    def test_a_root_storing_nature_with_an_i2_berry_needs_a_known_nature_on_every_member(self):
        from gpu_engine import items
        from tests.test_gpu_engine_gen3_w19 import transition_metadata
        table = items.from_metadata(transition_metadata())
        self.assertEqual([len(fields) for fields in _nature_layouts(self.f)], [127, 121, 120, 115, 114, 113, 111, 108, 106, 103])
        for fields in _nature_layouts(self.f):
            _, packet, layout = _layout_and_packet(sorted(fields))
            for label, item, nature, refused in _nature_controls():
                with self.subTest(label, fields=len(fields)):
                    root = dict(packet, item=np.asarray([item], np.int32), nature=np.asarray([nature], np.int32))
                    if refused:
                        with self.assertRaisesRegex(ValueError, self.f.HISTORICAL_I2_NATURE_UNAVAILABLE):
                            self.f.decode_state(root, layout, i2_table=table, installations=self.f.FRESH_CONSTRUCTION)
                    else:
                        out = self.f.decode_state(root, layout, i2_table=table, installations=self.f.FRESH_CONSTRUCTION)
                        self.assertEqual(np.asarray(out.nature).tolist(), [nature])
                    self.f.decode_state(root, layout, installations=self.f.FRESH_CONSTRUCTION)  # no item table: not checked


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class ChanceControlTests(unittest.TestCase):
    """finite_gameplay_comparison.ChanceControl.begin with the item_pick stream (the W05 multihit rule, for W19)."""

    def begin(self, fields, *, pending, saved=None, item_pick=None):
        import json
        import tempfile
        from gpu_engine import finite_gameplay_comparison as g
        _, packet, layout = _layout_and_packet(sorted(fields))
        packet['pending_residual'] = np.asarray([pending])
        if saved is not None:
            packet['item_pick_draws'] = np.asarray(saved, np.int32)
        chance = dict(draws=np.zeros((1, 2, 12), int).tolist(), phazing=[[0, 0]], secondary=[[0, 0]],
                      sleep_talk=[[0, 0]], entry_ties=[[0, 0]], initial_tie=[0])
        if item_pick is not None:
            chance['item_pick'] = item_pick
        with tempfile.TemporaryDirectory() as folder:
            control = object.__new__(g.ChanceControl)
            control.control = Path(folder) / 'chance.json'
            try:
                kw = {} if frozenset(fields) == g.STATE_FIELDS else {'installations': g.FRESH_CONSTRUCTION}
                value = control.begin(dict(before=dict(state=packet), chance=chance, stream_id=1, request=2), layout, **kw)
            except ValueError:
                self.assertFalse(control.control.exists())       # nothing is written for a refused turn
                raise
            self.assertEqual(json.loads(control.control.read_text()), value)
        return value

    def test_saved_copy_on_a_suspended_turn_else_the_input(self):
        from gpu_engine import finite_gameplay_comparison as g
        self.assertEqual(self.begin(g.STATE_FIELDS, pending=False, saved=[[0, 0]], item_pick=[[5, 59]])['item_pick'], [5, 59])
        self.assertEqual(self.begin(g.STATE_FIELDS, pending=True, saved=[[17, 42]], item_pick=[[5, 59]])['item_pick'],
                         [17, 42])
        self.assertNotIn('item_pick', self.begin(g.STATE_FIELDS, pending=True, saved=[[17, 42]]))

    def test_a_suspended_w05_packet_never_had_the_copy(self):
        from gpu_engine import finite_gameplay_comparison as g
        with self.assertRaisesRegex(ValueError, '^actual original finite chance operands required: item_pick$'):
            self.begin(g.PRE_ITEM_PICK_FIELDS, pending=True, item_pick=[[5, 59]])
        # Controls: the same packet closed replays the input; suspended without the stream it has no tape key.
        self.assertEqual(self.begin(g.PRE_ITEM_PICK_FIELDS, pending=False, item_pick=[[5, 59]])['item_pick'], [5, 59])
        self.assertNotIn('item_pick', self.begin(g.PRE_ITEM_PICK_FIELDS, pending=True))


def _root(fields, **overrides):
    """One unbatched saved root (ordinary_panel._batched's input), from the storage template."""
    from gpu_engine.state import empty_state
    s = empty_state(1, seed=19)
    out = {name: np.asarray(getattr(s, name))[0].tolist() for name in fields}
    out.update(overrides)
    return out


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class OrdinaryPanelLayoutTests(unittest.TestCase):
    """ordinary_panel._batched (the third storage reader): historical roots zero-fill a demonstrably inactive leaf and
    REFUSE where a real value would be needed. A W05 root with no I2 berry decodes with zero W19 leaves; a W05 root
    holding one refuses by name."""

    @classmethod
    def setUpClass(cls):
        from gpu_engine import finite_gameplay_comparison as fgc, items, ordinary_panel
        from gpu_engine.state import BattleState
        from tests.test_gpu_engine_gen3_w19 import transition_metadata
        cls.f, cls.panel, cls.State = fgc, ordinary_panel, BattleState
        cls.table = items.from_metadata(transition_metadata())

    def test_the_current_root_keeps_both_leaves(self):
        nature = [[9] * 6, [3] * 6]
        raw = _root(self.State._fields, nature=nature, item_pick_draws=[17, 42], pending_residual=True)
        out = self.panel._batched(raw, i2_table=self.table)
        self.assertEqual((np.asarray(out.nature).tolist(), np.asarray(out.nature).dtype), ([nature], np.int32))
        self.assertEqual((np.asarray(out.item_pick_draws).tolist(), np.asarray(out.item_pick_draws).dtype),
                         ([[17, 42]], np.int32))

    def test_a_w05_root_without_an_i2_berry_zero_fills(self):
        from tests.test_gpu_engine_gen3_w19 import LEFTOVERS
        raw = _root(sorted(self.f.PRE_ITEM_PICK_FIELDS), item=[[LEFTOVERS] * 6, [0] * 6])
        for table in (self.table, None):
            with self.subTest(table=table is not None):
                out = self.panel._batched(raw, i2_table=table, installations=self.f.FRESH_CONSTRUCTION)
                self.assertEqual(np.asarray(out.nature).tolist(), [[[0] * 6] * 2])
                self.assertEqual(np.asarray(out.item_pick_draws).tolist(), [[0, 0]])
                self.assertEqual(np.asarray(out.item_pick_draws).dtype, np.int32)
        # Older complete layouts (W13, W03b) zero-fill the later copies and both W19 leaves too.
        for fields in (self.f.PRE_MULTIHIT_FIELDS, self.f.PRE_RESIDUAL_TIES_FIELDS):
            with self.subTest(fields=len(fields)):
                out = self.panel._batched(_root(sorted(fields)), i2_table=self.table,
                                          installations=self.f.FRESH_CONSTRUCTION)
                self.assertEqual(np.asarray(out.nature).tolist(), [[[0] * 6] * 2])
                self.assertEqual(np.asarray(out.item_pick_draws).tolist(), [[0, 0]])
                self.assertEqual(np.asarray(out.multihit_draws).tolist(), [[[0] * 20] * 2])
                self.assertEqual(np.asarray(out.residual_tie_draws).tolist(), [[0] * 8])

    def test_a_w05_root_holding_an_i2_berry_refuses_by_name(self):
        from tests.test_gpu_engine_gen3_w19 import FIGY, ORAN
        for berry, side in ((FIGY, 1), (ORAN, 0)):
            with self.subTest(berry=berry, side=side):
                item = [[0] * 6, [0] * 6];item[side][4] = berry
                raw = _root(sorted(self.f.PRE_ITEM_PICK_FIELDS), item=item)
                with self.assertRaisesRegex(ValueError, self.f.HISTORICAL_I2_NATURE_UNAVAILABLE):
                    self.panel._batched(raw, i2_table=self.table)

    def test_partial_misplaced_and_malformed_w19_layouts_refuse(self):
        for keep in W19_LEAVES:
            with self.subTest(keep=keep):
                raw = _root([n for n in sorted(self.f.PRE_RESTRICTION_FIELDS) if n not in W19_LEAVES or n == keep])
                with self.assertRaisesRegex(ValueError, 'partial W19 nature / item_pick layout: refused'):
                    self.panel._batched(raw, i2_table=self.table)
        for fields in (self.f.PRE_MULTIHIT_FIELDS, self.f.PRE_RESIDUAL_TIES_FIELDS):
            with self.subTest(older=len(fields)):
                raw = _root(sorted(fields | frozenset(W19_LEAVES)))
                with self.assertRaisesRegex(ValueError, 'W19 nature / item_pick copy on a layout from before W06: refused'):
                    self.panel._batched(raw, i2_table=self.table)
        for bad in ([0], [0, 60], [-1, 0], [0.5, 0], [True, 0]):
            with self.subTest(bad=bad):
                with self.assertRaisesRegex(ValueError, 'actual state shape/type changed: item_pick_draws'):
                    self.panel._batched(_root(self.State._fields, item_pick_draws=bad), i2_table=self.table)

    def test_a_root_storing_nature_with_an_i2_berry_needs_a_known_nature_on_every_member(self):
        for fields in _nature_layouts(self.f):
            for label, item, nature, refused in _nature_controls():
                with self.subTest(label, fields=len(fields)):
                    raw = _root(sorted(fields), item=item, nature=nature)
                    if refused:
                        with self.assertRaisesRegex(ValueError, self.f.HISTORICAL_I2_NATURE_UNAVAILABLE):
                            self.panel._batched(raw, i2_table=self.table, installations=self.f.FRESH_CONSTRUCTION)
                    else:
                        out = self.panel._batched(raw, i2_table=self.table, installations=self.f.FRESH_CONSTRUCTION)
                        self.assertEqual(np.asarray(out.nature).tolist(), [nature])
                    self.panel._batched(raw, installations=self.f.FRESH_CONSTRUCTION)  # no item table: not checked

    def test_a_malformed_stored_nature_refuses(self):
        for fields in _nature_layouts(self.f):
            for bad in ([0] * 6, [[1] * 5] * 2, [[1.0] * 6] * 2, [[True] * 6] * 2):
                for table in (self.table, None):
                    with self.subTest(fields=len(fields), bad=bad, table=table is not None):
                        with self.assertRaisesRegex(ValueError, 'actual state shape/type changed: nature'):
                            self.panel._batched(_root(sorted(fields), nature=bad), i2_table=table)

    def test_audit_dispatch_passes_the_engine_item_table(self):
        source = (ROOT / 'gpu_engine' / 'ordinary_panel.py').read_text(encoding='utf-8')
        body = source[source.index('def audit_dispatch'):]
        self.assertIn('batched=_batched(raw,i2_table=tables.items)', body)
        self.assertNotIn('_batched(raw)', body)


class _MetadataPool:
    """A stand-in with source_provenance.ConstructorPool's metadata() accessor (the production compare_saved pool)."""
    def __init__(self, metadata):
        self._metadata = metadata

    def metadata(self):
        return self._metadata


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class SavedPacketI2Tests(unittest.TestCase):
    """finite_stream_comparison_saved.compare_saved (the fourth storage reader; "if eligibility cannot be established,
    refuse"): a legacy packet (no stored nature) is decoded with the I2 columns built from the measurement's own pool; a
    root holding an I2 berry, or any legacy root whose pool metadata cannot establish eligibility, stays UNKNOWN by name
    (HISTORICAL_I2_NATURE_UNAVAILABLE) and never reaches the constructor comparison. A root without an I2 berry decodes
    with zero W19 leaves; a packet that stores its natures (current, W10's or W19's layout) keeps its leaves, and a root of
    one holding an I2 berry with an unknown nature on any member stays UNKNOWN by the same name."""

    @classmethod
    def setUpClass(cls):
        from gpu_engine import finite_gameplay_comparison as fgc, finite_stream_comparison_saved as saved
        from gpu_engine.state import BattleState
        cls.f, cls.saved, cls.State = fgc, saved, BattleState

    def measured(self, fields, items):
        from gpu_engine.state import empty_state
        s = empty_state(2, seed=19)
        state = {name: np.asarray(getattr(s, name)).tolist() for name in fields}
        state['item'] = items
        obs = dict(numeric_features=np.zeros((23, 132), np.float32).tolist(),
                   categorical_ids=np.zeros((23, 41), np.int32).tolist(),
                   token_type_ids=np.zeros((23,), np.int32).tolist(),
                   attention_mask=np.ones((23,), bool).tolist(),
                   legal_action_mask=np.ones((9,), bool).tolist())
        return dict(original_denominator=2,
                    cohort=[dict(stream_id=101, team_indices=[0, 1]), dict(stream_id=102, team_indices=[2, 3])],
                    initial_engine_state=state,
                    initial_frame_input_witness=dict(owner_full_words=np.zeros((2, 2, 64, 16), np.int32).tolist(),
                                                     owner_full_valid=np.zeros((2, 2, 64), bool).tolist(),
                                                     owner_full_more=np.zeros((2, 2), bool).tolist()),
                    initial_engine_observations=[dict(stream_id=101, owners={'0': obs}),
                                                 dict(stream_id=102, owners={'1': obs})])

    def run_saved(self, measured, pool):
        from unittest.mock import patch
        seen = []

        def collect(pool_arg, teams, state, captured, catalog, **kwargs):
            seen.append((kwargs['root_ids'][0], np.asarray(state.nature).tolist(),
                         np.asarray(state.item_pick_draws).tolist()))
            return dict(rows=[dict(root_id=kwargs['root_ids'][0], state_status='UNKNOWN', owners=[])])

        with patch.object(self.saved.comparison, 'collect_constructors', side_effect=collect):
            result = self.saved.compare_saved(measured, pool, None, showdown_root='/not-read', node='not-run',
                                              native_seed_start=700)
        return result, seen

    def test_a_legacy_root_holding_an_i2_berry_stays_unknown_by_name(self):
        from tests.test_gpu_engine_gen3_w19 import transition_metadata, FIGY, LEFTOVERS
        pool = _MetadataPool(transition_metadata())
        items = [[[LEFTOVERS] * 6, [0] * 6], [[0] * 6, [0, 0, 0, 0, FIGY, 0]]]   # root 102 holds Figy (side 1)
        result, seen = self.run_saved(self.measured(sorted(self.f.PRE_ITEM_PICK_FIELDS), items), pool)
        self.assertEqual(seen, [(101, [[[0] * 6] * 2], [[0, 0]])])
        rows = {row['root_id']: row for row in result['rows']}
        self.assertEqual(rows[102]['state_status'], 'UNKNOWN')
        self.assertEqual(rows[102]['error']['type'], self.f.HISTORICAL_I2_NATURE_UNAVAILABLE)

    def test_a_legacy_packet_whose_pool_cannot_establish_eligibility_stays_unknown(self):
        from tests.test_gpu_engine_gen3_w19 import LEFTOVERS
        items = [[[LEFTOVERS] * 6, [0] * 6], [[0] * 6, [0] * 6]]
        for label, pool in (('no_vocabulary', _MetadataPool({})),
                            ('no_items', _MetadataPool({'vocabulary': {'moves': ['_none']}}))):
            with self.subTest(pool=label):
                result, seen = self.run_saved(self.measured(sorted(self.f.PRE_ITEM_PICK_FIELDS), items), pool)
                self.assertEqual(seen, [])
                self.assertEqual([row['error']['type'] for row in result['rows']],
                                 [self.f.HISTORICAL_I2_NATURE_UNAVAILABLE] * 2)

    def test_a_root_storing_an_unknown_nature_stays_unknown_by_name(self):
        """Root 101 holds Figy and one member's nature is unknown; root 102 holds no I2 berry and keeps nature 0."""
        from tests.test_gpu_engine_gen3_w19 import transition_metadata, FIGY
        items = [[[FIGY] + [0] * 5, [0] * 6], [[0] * 6, [0] * 6]]
        for fields in _nature_layouts(self.f):
            for bad in (0, -1, 26):
                with self.subTest(fields=len(fields), nature=bad):
                    measured = self.measured(sorted(fields), items)
                    measured['initial_engine_state']['nature'] = [[[5] * 6, [5] * 5 + [bad]], [[0] * 6, [0] * 6]]
                    result, seen = self.run_saved(measured, _MetadataPool(transition_metadata()))
                    self.assertEqual([root for root, _, _ in seen], [102])
                    rows = {row['root_id']: row for row in result['rows']}
                    self.assertEqual(rows[101]['error']['type'], self.f.HISTORICAL_I2_NATURE_UNAVAILABLE)

    def test_a_packet_storing_known_natures_keeps_its_leaves(self):
        from tests.test_gpu_engine_gen3_w19 import transition_metadata, FIGY
        items = [[[FIGY] * 6, [0] * 6], [[0] * 6, [0] * 6]]
        for fields in _nature_layouts(self.f):
            measured = self.measured(sorted(fields), items)
            measured['initial_engine_state']['nature'] = [[[5] * 6, [5] * 6], [[0] * 6, [0] * 6]]
            measured['initial_engine_state']['item_pick_draws'] = [[3, 59], [0, 0]]
            for pool in (_MetadataPool(transition_metadata()), _MetadataPool({}), None):
                with self.subTest(fields=len(fields), pool=type(pool).__name__):
                    _, seen = self.run_saved(measured, pool)
                    self.assertEqual(seen, [(101, [[[5] * 6, [5] * 6]], [[3, 59]]),
                                            (102, [[[0] * 6] * 2], [[0, 0]])])


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class TableGateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from gpu_engine import table_gate as G
        cls.G = G

    def test_registry_and_schemas(self):
        G = self.G
        self.assertEqual(G.CURRENT_SNAPSHOT_SCHEMA, 'pokezero.table_gate.snapshot.v17')
        self.assertEqual(G.V7_SNAPSHOT_SCHEMA, 'pokezero.table_gate.snapshot.v7')
        self.assertEqual(G.V8_SNAPSHOT_SCHEMA, 'pokezero.table_gate.snapshot.v8')
        for path, suffix in (('state.nature', (2, 6)), ('state.item_pick_draws', (2,))):
            spec = G.get_added_leaf(path)
            self.assertEqual((spec.path, tuple(spec.shape_suffix), spec.dtype, spec.fill), (path, suffix, 'int32', 0))
        # v7 (Wave 5) omits the two W19 leaves plus Wave 7's; v8 (Wave 6) carries W19's leaves.
        self.assertTrue({'state.item_pick_draws', 'state.nature'} <= set(G.SNAPSHOT_SCHEMAS[G.V7_SNAPSHOT_SCHEMA].omitted_leaves))
        self.assertFalse({'state.item_pick_draws', 'state.nature'} & set(G.SNAPSHOT_SCHEMAS[G.V8_SNAPSHOT_SCHEMA].omitted_leaves))
        self.assertEqual(tuple(G.SNAPSHOT_SCHEMAS[G.CURRENT_SNAPSHOT_SCHEMA].omitted_leaves), ())
        for name in (G.LEGACY_SNAPSHOT_SCHEMA, G.V2_SNAPSHOT_SCHEMA, G.V3_SNAPSHOT_SCHEMA, G.V4_SNAPSHOT_SCHEMA,
                     G.V5_SNAPSHOT_SCHEMA, G.V6_SNAPSHOT_SCHEMA):
            omitted = set(G.SNAPSHOT_SCHEMAS[name].omitted_leaves)
            self.assertTrue({'state.nature', 'state.item_pick_draws'} <= omitted, name)

    def test_historical_snapshot_with_an_i2_holder_refuses_by_name(self):
        from collections import namedtuple
        from gpu_engine import items
        from tests.test_gpu_engine_gen3_w19 import transition_metadata, ORAN, LEFTOVERS
        G = self.G
        table = items.from_metadata(transition_metadata())
        S = namedtuple('S', 'item nature last_item', defaults=(np.zeros((2, 2), np.int32),))
        held = np.zeros((2, 2, 6), np.int32);held[1, 0, 2] = ORAN
        with self.assertRaisesRegex(G.Refused, G.HISTORICAL_I2_NATURE_REFUSAL):
            G.refuse_missing_i2_nature([S(held, np.zeros((2, 2, 6), np.int32))], table)
        # A recorded nature for every member of the I2 battle passes; battle 0 (no I2 berry) may keep 0.
        nature = np.zeros((2, 2, 6), np.int32);nature[1] = 9
        G.refuse_missing_i2_nature([S(held, nature)], table)
        # No I2 berry anywhere: nothing to refuse.
        G.refuse_missing_i2_nature([S(np.full((2, 2, 6), LEFTOVERS, np.int32), np.zeros((2, 2, 6), np.int32))], table)
        # No I2 columns: nothing checked.
        G.refuse_missing_i2_nature([S(held, np.zeros((2, 2, 6), np.int32))], None)

    def test_an_i2_battle_needs_a_known_nature_on_every_member(self):
        from collections import namedtuple
        from gpu_engine import items
        from tests.test_gpu_engine_gen3_w19 import transition_metadata
        table = items.from_metadata(transition_metadata())
        S = namedtuple('S', 'item nature last_item')
        for label, item, nature, refused in _nature_controls():
            with self.subTest(label):
                states = [S(np.asarray([item], np.int32), np.asarray([nature], np.int32), np.zeros((1, 2), np.int32))]
                if refused:
                    with self.assertRaisesRegex(self.G.Refused, self.G.HISTORICAL_I2_NATURE_REFUSAL):
                        self.G.refuse_missing_i2_nature(states, table)
                else:
                    self.G.refuse_missing_i2_nature(states, table)


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class FutureStateTests(unittest.TestCase):
    def test_policy_rows(self):
        from gpu_engine import future_state as fs
        self.assertEqual((fs.ITEM_PICK_FIELD, fs.NATURE_FIELD), ('item_pick_draws', 'nature'))
        self.assertIn('item_pick_draws', fs.FIELD_POLICY)
        self.assertIn('nature', fs.FIELD_POLICY)
        self.assertEqual(tuple(fs.SHAPES['item_pick_draws']), (2,))
        self.assertEqual(tuple(fs.SHAPES['nature']), (2, 6))


if __name__ == '__main__':
    unittest.main()
