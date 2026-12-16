"""A knocked-off Pokemon's received item at its next switch-in or drag-in, in the three readers outside the Python ledger.

Showdown 24c80eef (sim/battle-actions.ts switchIn, gens 3-4): a Pokemon whose item Knock Off removed can receive an item
again (Trick, Thief, Covet); each switch-in, drag-in included, then clears it, printing only a -hint. At f76228a1 Trick,
Thief and Covet fail on a knocked-off Pokemon, so the state never arises. The rule is the replay-rule registry's
knocked_off_item ('never_received' at f76228a1, 'stripped_on_switch_in' at 24c80eef), read by each reader through one lookup:
- the compiled wire fold (v4_encoder over public_wire / public_inputs / public_context / public_items) by the WORLD's
  revision, its move catalog's PP ledger rule: public_items.knocked_item_lost_on_switch_in;
- the device public hooks by the ENGINE's revision: engine_device_public_hooks.knocked_item_lost_on_switch_in;
- the constructor's completion by the revision its tables were admitted under: constructor_worlds.knocked_holder_admitted.

Four facts stay separate: current possession, item removed, the knocked-off mark and the revealed name. A consumed item is
removed without the mark, and a marked Pokemon can hold an item again (the marked-but-holding interval).
"""
import importlib.util
from dataclasses import replace
import unittest
from unittest.mock import patch

import numpy as np

from gpu_engine.mechanics_pin import ENGINE_MECHANICS_REVISION

APRIL = 'f76228a1354b5d0f307ca2d16101294ad3a2308b'
DECEMBER = ENGINE_MECHANICS_REVISION
HAS_JAX = bool(importlib.util.find_spec('jax'))


class RuleLookupTests(unittest.TestCase):
    """Each reader's lookup is the replay-rule registry's record for the world or engine it reads, never a value of its own."""

    def test_the_registry_records_say_december_strips_and_april_never_receives(self):
        from pokezero import replay_rules
        self.assertEqual(replay_rules.described_rules(APRIL).knocked_off_item, 'never_received')
        self.assertEqual(replay_rules.described_rules(DECEMBER).knocked_off_item, 'stripped_on_switch_in')

    @unittest.skipUnless(HAS_JAX, 'requires JAX')
    def test_the_wire_lookup_reads_the_worlds_ledger_rule(self):
        from gpu_engine import public_items, public_moves
        from gpu_engine.replay_rules_device import CompiledRules
        self.assertIs(public_items.knocked_item_lost_on_switch_in(public_moves.ledger_rules(APRIL)), False)
        self.assertIs(public_items.knocked_item_lost_on_switch_in(public_moves.ledger_rules(DECEMBER)), True)
        for bad in (None, DECEMBER, (DECEMBER,), object.__new__(CompiledRules)):
            with self.subTest(bad=bad), self.assertRaises(public_moves.UnregisteredSimulatorRevision):
                public_items.knocked_item_lost_on_switch_in(bad)

    @unittest.skipUnless(HAS_JAX, 'requires JAX')
    def test_the_device_lookup_reads_the_engines_registry_record(self):
        from pokezero import replay_rules
        from gpu_engine import engine_device_public_hooks as hooks
        self.assertEqual(replay_rules.ENGINE_REVISION, DECEMBER)
        self.assertEqual(replay_rules.engine_rules().knocked_off_item, 'stripped_on_switch_in')
        self.assertIs(hooks.knocked_item_lost_on_switch_in(), True)
        with patch.object(replay_rules, 'ENGINE_REVISION', APRIL):   # the champion's record: the state never arises
            self.assertEqual(replay_rules.engine_rules().knocked_off_item, 'never_received')
            self.assertIs(hooks.knocked_item_lost_on_switch_in(), False)

    @unittest.skipUnless(HAS_JAX, 'requires JAX')
    def test_the_constructor_lookup_reads_the_admitted_revision(self):
        from pokezero.belief import SimulatorRevisionError
        from gpu_engine import constructor_worlds as cw
        rows = np.zeros((2, 2), np.int32)
        self.assertIs(cw.knocked_holder_admitted(cw._table(rows, simulator_revision=None)), False)   # no admission: no revision-bound relaxation
        self.assertIs(cw.knocked_holder_admitted(cw._table(rows, simulator_revision=APRIL)), False)
        self.assertIs(cw.knocked_holder_admitted(cw._table(rows, simulator_revision=DECEMBER)), True)
        for bad in ('0' * 40, DECEMBER.upper(), 1):
            with self.subTest(bad=bad), self.assertRaises(SimulatorRevisionError):cw._table(rows, simulator_revision=bad)


# The compiled wire fold ---------------------------------------------------------------------------------------------------
PREFIX = ['|switch|p1a: Snorlax|Snorlax, L80|100/100', '|switch|p2a: Absol|Absol, L80|100/100', '|turn|1']
KNOCK_P1 = ['|-damage|p1a: Snorlax|90/100', '|-enditem|p1a: Snorlax|Leftovers|[from] move: Knock Off|[of] p2a: Absol']
# Snorlax receives Absol's Choice Band: as the Trick target (Absol tricks it) or as the Trick user (Snorlax tricks Absol).
TARGET_P1 = ['|-activate|p2a: Absol|move: Trick|[of] p1a: Snorlax', '|-item|p1a: Snorlax|Choice Band|[from] move: Trick',
             '|-enditem|p2a: Absol|Choice Band|[silent]|[from] move: Trick']
USER_P1 = ['|-activate|p1a: Snorlax|move: Trick|[of] p2a: Absol', '|-enditem|p2a: Absol|Choice Band|[silent]|[from] move: Trick',
           '|-item|p1a: Snorlax|Choice Band|[from] move: Trick']
OUT_P1 = ['|turn|2', '|switch|p1a: Gardevoir|Gardevoir, L80|100/100']
SWITCH_P1 = ['|turn|3', '|switch|p1a: Snorlax|Snorlax, L80|90/100']
DRAG_P1 = ['|turn|3', '|drag|p1a: Snorlax|Snorlax, L80|90/100']
# The mirror side: Absol knocked off by Snorlax, then given Snorlax's Leftovers... as a Trick target.
KNOCK_P2 = ['|-damage|p2a: Absol|90/100', '|-enditem|p2a: Absol|Choice Band|[from] move: Knock Off|[of] p1a: Snorlax']
TARGET_P2 = ['|-activate|p1a: Snorlax|move: Trick|[of] p2a: Absol', '|-item|p2a: Absol|Leftovers|[from] move: Trick',
             '|-enditem|p1a: Snorlax|Leftovers|[silent]|[from] move: Trick']
OUT_P2 = ['|turn|2', '|switch|p2a: Gardevoir|Gardevoir, L80|100/100']
SWITCH_P2 = ['|turn|3', '|switch|p2a: Absol|Absol, L80|90/100']
DRAG_P2 = ['|turn|3', '|drag|p2a: Absol|Absol, L80|90/100']
# Never knocked off: the Leftovers is CONSUMED (removed, no mark), then a Choice Band arrives by Trick.
CONSUMED_P1 = ['|-enditem|p1a: Snorlax|Leftovers']


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class CompiledWireStripTests(unittest.TestCase):
    """v4_encoder.compile_encoder's fold (the production wire path) under each revision's catalog, read at every checkpoint
    of each transcript, against the Python ledger replaying the same lines under the same revision."""

    @classmethod
    def setUpClass(cls):
        import jax
        import test_gpu_engine_v4_encoder as fixtures
        fixtures.V4EncoderTests.setUpClass.__func__(cls)
        from gpu_engine import v4_encoder
        cls.catalogs = {DECEMBER: cls.catalog, APRIL: v4_encoder.compile_encoder(cls.source, cls.inputdex, cls.vocab,
            checkpoint_sha256='a' * 64, feature_masks=cls.masks, simulator_revision=APRIL)}
        cls.folds = {rev: jax.jit(lambda s, c, catalog=catalog: v4_encoder.fold_chunk(s, c, catalog))
                     for rev, catalog in cls.catalogs.items()}
        cls.encoders = {}

    def fold_state(self, lines, revision):
        """The compiled wire fold's state after `lines` under `revision`'s catalog."""
        from gpu_engine import public_inputs, public_wire, v4_encoder
        catalog = self.catalogs[revision]
        projections = public_wire.project_lines(public_wire.WireState(), lines, **v4_encoder.wire_kwargs(catalog))[1]
        p = projections[0]
        bindings = {name: np.asarray(getattr(p, name), np.uint32) for name in (
            'species_binding', 'ability_binding', 'move_binding', 'item_binding', 'context_binding', 'field_binding',
            'active_binding', 'damage_binding', 'type_binding', 'sleep_binding', 'toxic_binding', 'tendency_binding')}
        state = v4_encoder.initialize(catalog, stream_ids=self.j.array([1], self.j.int32))
        for chunk in public_inputs.pack_chunks(np.array([1], np.int32), [[e for x in projections for e in x.events]],
                                               source_binding=catalog.source.device.binding, **bindings):
            state, error = self.folds[revision](state, chunk);self.assertEqual(error.tolist(), [0])
        return state

    def encoded_opponent(self, lines, revision):
        """(JAX encode, Python encoder) numeric rows of p2's opponent six (p1's Snorlax first) after `lines`: the removed-item
        readers (public_belief_features' known-item column, v4_encoder's assembly) against pokezero.showdown's, each under
        the same revision (the Python encoder reads the bound ledger's item_removed)."""
        import json
        from dataclasses import replace as dc_replace
        from pokezero import showdown as source
        from gpu_engine import v4_encoder
        import test_gpu_engine_v4_encoder as fixtures
        catalog = self.catalogs[revision];owner = 1
        raw = fixtures.V4EncoderTests.request(self, owner)
        encode = self.encoders.setdefault(revision, self.jax.jit(lambda s, o, p, catalog=catalog: v4_encoder.encode(s, o, catalog, observer_sides=p)))
        own = v4_encoder.parse_own_requests(catalog, [raw], owner_sides=[owner])
        actual = encode(self.fold_state(lines, revision), own, self.j.array([owner], self.j.int32)).observation
        self.assertEqual(actual.admitted.tolist(), [True])
        replay = source.parse_showdown_replay([*lines, '|request|' + json.dumps(raw)], battle_id='knocked-item-strip')
        normalized = source.normalize_for_player(replay, player_id='p2', configured_showdown_slot='p2', format_id='gen3randombattle',
            set_source=self.public.source, simulator_revision=revision)
        masks = dc_replace(source.DEFAULT_OBSERVATION_FEATURE_MASKS, exact_state=True, opponent_tendency_stats_block=True,
            feature_pack_last_move=True, transition_token_budget=0)
        expected = source.observation_from_player_state(normalized, category_vocab=self.vocab, spec=source.V4_REPLAY_OBSERVATION_SPEC,
            dex=catalog.dex, feature_masks=masks)
        return np.asarray(actual.numeric_features[0])[7:13], np.asarray(expected.numeric_features)[7:13]

    def test_the_removed_item_readers_encode_possession_by_revision(self):
        from pokezero import showdown as source
        column = source.v4_numeric_index(source.NUMERIC_REVEALED_ITEM)
        base = PREFIX + KNOCK_P1 + TARGET_P1 + OUT_P1
        for revision in (DECEMBER, APRIL):
            for name, lines, held in (('holding on the bench', base, 1.0), ('switched back in', base + SWITCH_P1, None),
                                      ('dragged back in', base + DRAG_P1, None)):
                with self.subTest(revision=revision[:8], at=name):
                    jax_rows, python_rows = self.encoded_opponent(lines, revision)
                    self.assertTrue(np.allclose(jax_rows, python_rows, atol=1e-6, rtol=0),
                                    str(np.argwhere(abs(jax_rows - python_rows) > 1e-6).tolist()))
                    want = held if held is not None else (0.0 if revision == DECEMBER else 1.0)
                    self.assertEqual(float(jax_rows[0, column]), want)   # Snorlax: the known item is held, or gone

    def fold(self, lines, revision):
        """The wire fold's item ledger after `lines`: {side: {species: (removed, current, revealed, knocked, mutated)}}."""
        from gpu_engine import public_inputs, public_wire, v4_encoder
        catalog = self.catalogs[revision]
        projections = public_wire.project_lines(public_wire.WireState(), lines, **v4_encoder.wire_kwargs(catalog))[1]
        p = projections[0]
        bindings = {name: np.asarray(getattr(p, name), np.uint32) for name in (
            'species_binding', 'ability_binding', 'move_binding', 'item_binding', 'context_binding', 'field_binding',
            'active_binding', 'damage_binding', 'type_binding', 'sleep_binding', 'toxic_binding', 'tendency_binding')}
        state = v4_encoder.initialize(catalog, stream_ids=self.j.array([1], self.j.int32))
        for chunk in public_inputs.pack_chunks(np.array([1], np.int32), [[e for x in projections for e in x.events]],
                                               source_binding=catalog.source.device.binding, **bindings):
            state, error = self.folds[revision](state, chunk);self.assertEqual(error.tolist(), [0])
        items, names = state.context.items, catalog.items.names
        knocked = getattr(items, 'knocked', None)   # read leniently so a tree without the mark reports its possession facts
        species = np.asarray(state.mons.species)[0]
        out = {}
        for side in (0, 1):
            row = {}
            for k in range(6):
                if int(np.asarray(state.mons.encounter)[0, side, k]) <= 0:continue
                name = catalog.species.names[int(species[side, k])].lower()
                row[name] = (bool(items.removed[0, side, k]), names[int(items.current[0, side, k])],
                             names[int(items.revealed[0, side, k])], None if knocked is None else bool(knocked[0, side, k]),
                             bool(items.mutated[0, side, k]))
            out[side] = row
        return out

    def reference(self, lines, revision):
        """The Python ledger's (removed, current, revealed) per side and species for the same lines and revision."""
        from pokezero import showdown
        from pokezero.belief import PublicBattleBeliefEngine
        from pokezero.dex import normalize_id
        engine = PublicBattleBeliefEngine.from_events([showdown._public_event_from_line(x) for x in lines],
            format_id='gen3randombattle', set_source=self.public.source, simulator_revision=revision)
        snap = engine.snapshot()
        return {side: {b.species.lower(): (b.item_removed, normalize_id(b.current_public_item or ''), normalize_id(b.revealed_item or ''))
                       for b in snap.side(f'p{side + 1}')} for side in (0, 1)}

    def check(self, lines, revision, side, species, expected):
        """The fold's facts of one mon equal `expected` (removed, current, revealed, knocked, mutated) and the Python ledger's."""
        got = self.fold(lines, revision)[side][species]
        if revision == APRIL:   # an April ledger does not track the mark at all (bound to the world's rule at trace time)
            expected = expected[:3] + (None,) + expected[4:]
        # Possession (removed, current, revealed) and the separate mark and mutation, each its own subtest so a failure
        # of one never hides the other.
        with self.subTest(fact='possession', at=lines[-1]):
            self.assertEqual(got[:3], expected[:3], ('possession', revision, lines[-1]))
            self.assertEqual(got[:3], self.reference(lines, revision)[side][species], ('python ledger', revision, lines[-1]))
        with self.subTest(fact='knocked mark, mutated', at=lines[-1]):
            self.assertEqual(got[3:], expected[3:], ('knocked mark, mutated', revision, lines[-1]))

    def test_knocked_target_strips_at_switch_in_and_drag_in_by_revision(self):
        held = (False, 'choiceband', 'choiceband', True, True)       # the marked-but-holding interval
        stripped = (True, '', 'choiceband', True, True)
        for give in (TARGET_P1, USER_P1):                            # both transfer directions
            base = PREFIX + KNOCK_P1
            for revision in (DECEMBER, APRIL):
                with self.subTest(direction='target' if give is TARGET_P1 else 'user', revision=revision[:8]):
                    self.check(base, revision, 0, 'snorlax', (True, '', 'leftovers', True, True))
                    self.check(base + give, revision, 0, 'snorlax', held)
                    self.check(base + give + OUT_P1, revision, 0, 'snorlax', held)      # on the bench it still holds it
                    for back in (SWITCH_P1, DRAG_P1):
                        self.check(base + give + OUT_P1 + back, revision, 0, 'snorlax', stripped if revision == DECEMBER else held)

    def test_the_mirror_side_strips_the_same_way(self):
        base = PREFIX + KNOCK_P2 + TARGET_P2
        for revision in (DECEMBER, APRIL):
            with self.subTest(revision=revision[:8]):
                self.check(base + OUT_P2, revision, 1, 'absol', (False, 'leftovers', 'leftovers', True, True))
                for back in (SWITCH_P2, DRAG_P2):
                    want = (True, '', 'leftovers', True, True) if revision == DECEMBER else (False, 'leftovers', 'leftovers', True, True)
                    self.check(base + OUT_P2 + back, revision, 1, 'absol', want)

    def test_a_consumed_item_is_removed_without_the_mark_and_a_later_receipt_survives_re_entry(self):
        base = PREFIX + CONSUMED_P1
        for revision in (DECEMBER, APRIL):
            with self.subTest(revision=revision[:8]):
                self.check(base, revision, 0, 'snorlax', (True, '', 'leftovers', False, False))
                for back in (SWITCH_P1, DRAG_P1):
                    self.check(base + TARGET_P1 + OUT_P1 + back, revision, 0, 'snorlax', (False, 'choiceband', 'choiceband', False, True))

    def test_the_knock_off_operation_is_its_own_lexical_fact(self):
        from gpu_engine import public_items
        items = self.catalogs[DECEMBER].items
        for tracked, knock_op in ((True, public_items.KNOCK_OFF), (False, public_items.REMOVE)):
            with self.subTest(tracked=tracked):
                knock = public_items.project_line(KNOCK_P1[1], items=items, knock_off=tracked).facts
                trick = public_items.project_line(TARGET_P1[2], items=items, knock_off=tracked).facts
                eaten = public_items.project_line(CONSUMED_P1[0], items=items, knock_off=tracked).facts
                self.assertEqual([op for _, op, _ in knock], [knock_op])   # untracked: exactly the operation before the mark
                self.assertEqual([op for _, op, _ in trick], [public_items.REMOVE])
                self.assertEqual([op for _, op, _ in eaten], [public_items.CONSUME])

    def test_a_december_world_tracks_the_mark_and_an_april_world_does_not(self):
        """The tracking is bound to the world's rule when the fold is traced: the December world's item ledger carries the
        knocked-off leaf and its wire lexes Knock Off as KNOCK_OFF; the April world's ledger has no leaf (None, so its
        program carries none of it) and its wire lexes Knock Off as REMOVE, the stream it always produced."""
        from gpu_engine import public_items, public_wire, v4_encoder
        for revision, tracked in ((DECEMBER, True), (APRIL, False)):
            with self.subTest(revision=revision[:8]):
                catalog = self.catalogs[revision]
                state = v4_encoder.initialize(catalog, stream_ids=self.j.array([1], self.j.int32))
                self.assertIs(public_items.tracks_knocked(state.context.items), tracked)
                self.assertIs(state.context.items.knocked is None, not tracked)
                self.assertEqual(public_items.last_operation(state.context.items),
                                 public_items.KNOCK_OFF if tracked else public_items.OTHER_END)
                projections = public_wire.project_lines(public_wire.WireState(), PREFIX + KNOCK_P1, **v4_encoder.wire_kwargs(catalog))[1]
                kinds = [e for x in projections for e in x.events if e.kind.name == 'ITEM']
                self.assertTrue(kinds)
                self.assertEqual({int(e.payload[2]) for e in kinds},
                                 {public_items.KNOCK_OFF if tracked else public_items.REMOVE})


# The device public hooks driven by the engine ----------------------------------------------------------------------------
TYPES = ['_none', 'normal', 'fire', 'water', 'electric', 'grass', 'ice', 'fighting', 'poison', 'ground', 'flying', 'psychic', 'bug',
         'rock', 'ghost', 'dragon', 'dark', 'steel']
NORMAL, PSYCHIC, DARK = 1, 11, 16
MOVES = ['_none', 'struggle', 'splash', 'knockoff', 'trick', 'roar']
STRUGGLE, SPLASH, KNOCKOFF, TRICK, ROAR = range(1, 6)
ITEMS = ['_none', 'leftovers', 'choiceband']
LEFTOVERS, BAND = 1, 2
SWITCH = 4   # the engine action switching between public members 0 and 1, either way (effect_probe.engine_action)


def engine_metadata():
    def row(name, power, typ, category, accuracy=100, flags=None, priority=0):
        return dict(id=name, base_power=power, type=typ, source_type=TYPES[typ].title(), category=category, pp=10,
                    accuracy=accuracy, priority=priority, flags={'protect': 1} if flags is None else flags)
    rows = [None, row('struggle', 50, NORMAL, 'Physical', True, {'contact': 1}), row('splash', 0, NORMAL, 'Status', True, {}),
            row('knockoff', 20, DARK, 'Physical', 100, {'contact': 1, 'protect': 1}),
            row('trick', 0, PSYCHIC, 'Status', 100, {'protect': 1, 'mirror': 1}),
            row('roar', 0, NORMAL, 'Status', 100, {'sound': 1, 'bypasssub': 1}, priority=-6)]
    chart = np.ones((17, 17))
    return {'vocabulary': dict(moves=MOVES, abilities=['_none', 'keeneye'], items=ITEMS, species=['_none', 'a', 'b', 'c', 'd', 'e', 'f'],
                               types=TYPES), 'moves': rows, 'type_chart': chart.tolist()}


# Per lane: (name, the knocked-off side (None: never knocked), items {(side, slot): item}, four (side 0, side 1) actions).
# Side 0 (faster) slot 0: Knock Off, Trick, Roar, Splash. Side 1 slot 0: Splash, Trick, Knock Off, Roar. Every other
# member: Splash. Members 2-5 of both sides have fainted, so a Roar drags in the one benched member.
LANES = (
    ('target_switch', 1, {(0, 0): LEFTOVERS, (1, 0): BAND}, ((0, 0), (1, 0), (3, SWITCH), (3, SWITCH))),
    ('target_drag', 1, {(0, 0): LEFTOVERS, (1, 0): BAND}, ((0, 0), (1, 0), (3, SWITCH), (2, 0))),
    ('user_switch', 1, {(0, 0): LEFTOVERS, (1, 0): LEFTOVERS}, ((0, 0), (3, 1), (3, SWITCH), (3, SWITCH))),
    ('user_drag', 1, {(0, 0): LEFTOVERS, (1, 0): LEFTOVERS}, ((0, 0), (3, 1), (3, SWITCH), (2, 0))),
    ('never_knocked', None, {(0, 0): LEFTOVERS}, ((3, 0), (1, 0), (3, SWITCH), (3, SWITCH))),
    ('mirror_switch', 0, {(0, 0): BAND, (1, 0): LEFTOVERS}, ((3, 2), (3, 1), (SWITCH, 0), (SWITCH, 0))),
    ('mirror_drag', 0, {(0, 0): BAND, (1, 0): LEFTOVERS}, ((3, 2), (3, 1), (SWITCH, 0), (0, 3))),
)


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class DevicePossessionStripTests(unittest.TestCase):
    """transition.step_with_public on authored lanes: the engine strips the item physically, and the device carry's
    possession (item_removed, read by ITEM_HELD and the known-item column) follows at the same re-entry, switch or drag."""

    @classmethod
    def setUpClass(cls):
        import jax
        import jax.numpy as j
        from gpu_engine import transition
        from gpu_engine.state import empty_state
        cls.jax, cls.j, cls.t = jax, j, transition
        cls.table = transition.tables_from_metadata(engine_metadata())
        n = len(LANES);s = empty_state(n, seed=77)
        moves = np.full((n, 2, 6, 4), SPLASH, np.int32);moves[:, 0, 0] = (KNOCKOFF, TRICK, ROAR, SPLASH);moves[:, 1, 0] = (SPLASH, TRICK, KNOCKOFF, ROAR)
        item = np.zeros((n, 2, 6), np.int32)
        for lane, (_, _, items, _) in enumerate(LANES):
            for (side, slot), value in items.items():item[lane, side, slot] = value
        hp = np.full((n, 2, 6), 300, np.int32);hp[:, :, 2:] = 0
        stats = np.full((n, 2, 6, 6), 200, np.int32);stats[..., 0] = 300;stats[:, 0, :, 5] = 301
        types = np.zeros((n, 2, 6, 2), np.int32);types[..., 0] = NORMAL
        cls.initial = s._replace(hp=j.asarray(hp), max_hp=j.full_like(s.max_hp, 300), stats=j.asarray(stats), level=j.full_like(s.level, 100),
            types=j.asarray(types), base_types=j.asarray(types), species=j.broadcast_to(j.arange(1, 7, dtype=j.int32), (n, 2, 6)),
            moves=j.asarray(moves), pp=j.full_like(s.pp, 10), item=j.asarray(item), done=j.zeros(n, bool))

    def chance(self):
        j = self.j;n = len(LANES);d = np.zeros((n, 2, 12), np.int32);d[:, :, 1:3] = 99;d[:, :, 4] = 15;d[:, :, 5] = 15
        z = j.zeros((n, 2), j.int32)
        return self.t.ChanceInputs(draws=j.asarray(d), phazing=z, secondary=j.full((n, 2), 99, j.int32), sleep_talk=z, entry_ties=z,
                                   initial_tie=j.zeros(n, j.int32), effect=j.zeros((n, 2, 4), j.int32))

    def play(self):
        """[(state, trackers)] on the host after each of the four steps. Eager (jax.disable_jit), as the effect probe's device
        mode runs step_with_public: its CPU compile peaks above 16 GiB even on this table; op by op it is the same engine
        code, and a patched rule is read at every call."""
        j = self.j;table = self.table;out = []
        with self.jax.disable_jit():
            init = self.t.initialize_with_public(self.initial, table);state, trackers = init.state, init.trackers
            for k in range(4):
                actions = j.asarray([[a[k][0], a[k][1]] for _, _, _, a in LANES], j.int32)
                result = self.t.step_with_public(state, actions, table, trackers, chance_inputs=self.chance())
                self.assertFalse(bool(np.asarray(result.step.invalid_actions).any()), f'step {k}')
                state, trackers = result.step.state, result.trackers;out.append(self.jax.device_get((state, trackers)))
        return out

    @staticmethod
    def facts(state, trackers, lane, side):
        """(physical item, item_knocked, carry item_removed, carry shown_item) of `side`'s physical member 0 in `lane`."""
        slot = int(np.asarray(trackers.physical_to_public)[lane, side, 0])
        return (int(np.asarray(state.item)[lane, side, 0]), bool(np.asarray(state.item_knocked)[lane, side, 0]),
                bool(np.asarray(trackers.item_removed)[lane, side, slot]), int(np.asarray(trackers.shown_item)[lane, side, slot]))

    def expected(self, name, victim, stripping):
        """The four steps' facts of the receiving member (the knocked-off one; side 1's in the control). Every lane hands
        it a Leftovers: Knock Off took a Choice Band (target, mirror) or a Leftovers (user) before."""
        side = 1 if victim is None else victim
        if victim is None:
            return side, [(0, False, False, 0)] + [(LEFTOVERS, False, False, LEFTOVERS)] * 3
        knocked_item = BAND if name.startswith(('target', 'mirror')) else LEFTOVERS
        return side, [(0, True, True, knocked_item), (LEFTOVERS, True, False, LEFTOVERS), (LEFTOVERS, True, False, LEFTOVERS),
                      (0, True, stripping, LEFTOVERS)]

    def test_the_carry_drops_possession_at_switch_in_and_drag_in(self):
        played = self.play()
        for lane, (name, victim, _, _) in enumerate(LANES):
            side, steps = self.expected(name, victim, stripping=True)
            for k, want in enumerate(steps):
                with self.subTest(lane=name, step=k):self.assertEqual(self.facts(*played[k], lane, side), want)

    def test_under_an_april_engine_revision_the_carry_keeps_the_item(self):
        """The control: the hooks read the ENGINE's registry record. Under the champion's record they keep the received item,
        exactly as before the fix (the engine's own physical strip is unconditional, so physics still clears it)."""
        from pokezero import replay_rules
        with patch.object(replay_rules, 'ENGINE_REVISION', APRIL):played = self.play()
        for lane, (name, victim, _, _) in enumerate(LANES):
            side, steps = self.expected(name, victim, stripping=False)
            for k, want in enumerate(steps):
                with self.subTest(lane=name, step=k):self.assertEqual(self.facts(*played[k], lane, side), want)


# The constructor's completion ---------------------------------------------------------------------------------------------
KNOCK_LINES = ['|switch|p1a: Sableye|Sableye, L91, M|239/239', '|switch|p2a: Lax|Snorlax, L74, M|100/100', '|turn|1',
    '|move|p1a: Sableye|Knock Off|p2a: Lax', '|-damage|p2a: Lax|94/100',
    '|-enditem|p2a: Lax|Leftovers|[from] move: Knock Off|[of] p1a: Sableye', '|upkeep', '|turn|2',
    '|move|p1a: Sableye|Trick|p2a: Lax', '|-activate|p1a: Sableye|move: Trick|[of] p2a: Lax',
    '|-item|p2a: Lax|Choice Band|[from] move: Trick', '|-enditem|p1a: Sableye|Choice Band|[silent]|[from] move: Trick', '|upkeep', '|turn|3']
OUT_LINES = ['|switch|p2a: Muk|Muk, L84, M|100/100', '|upkeep', '|turn|4']
BACK_LINES = {'switch': ['|switch|p2a: Lax|Snorlax, L74, M|94/100', '|upkeep', '|turn|5'],
              'drag': ['|drag|p2a: Lax|Snorlax, L74, M|94/100', '|upkeep', '|turn|5']}
KNOCK_SPECIES = ['', 'sableye', 'snorlax', 'muk']
KNOCK_ITEMS = ['_none', 'leftovers', 'choiceband']


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class ConstructorKnockedHolderTests(unittest.TestCase):
    """fix_knocked_items (complete_carry's first fill) admits a knocked-off member's world item only where the admitted
    revision lets it hold one again AND the lines show it holding exactly that item."""

    def tables(self, revision):
        from gpu_engine import constructor_worlds as cw
        return cw._table(np.zeros((len(KNOCK_SPECIES), 2), np.int32), species_names=KNOCK_SPECIES, item_names=KNOCK_ITEMS,
                         simulator_revision=revision)

    def state(self, snorlax_item):
        import jax.numpy as j
        from gpu_engine.state import empty_state
        s = empty_state(1)
        species = np.asarray([[1, 0, 0, 0, 0, 0], [2, 3, 0, 0, 0, 0]], np.int32);item = np.zeros((2, 6), np.int32);item[1, 0] = snorlax_item
        return s._replace(species=j.asarray(species[None]), item=j.asarray(item[None]))

    def test_line_facts_hold_the_received_item_until_an_end_or_a_re_entry(self):
        from gpu_engine import constructor_worlds as cw
        holding = ((), (('snorlax', 'choiceband'),))
        self.assertEqual(cw.line_facts(KNOCK_LINES[:8], 0).knocked_holding, ((), ()))     # knocked, nothing received yet
        for owner in (0, 1):
            self.assertEqual(cw.line_facts(KNOCK_LINES, owner).knocked_holding, holding)
            self.assertEqual(cw.line_facts(KNOCK_LINES + OUT_LINES, owner).knocked_holding, holding)   # still held on the bench
            for kind, back in BACK_LINES.items():
                with self.subTest(owner=owner, back=kind):
                    self.assertEqual(cw.line_facts(KNOCK_LINES + OUT_LINES + back, owner).knocked_holding, ((), ()))
        eaten = KNOCK_LINES + ['|-enditem|p2a: Lax|Choice Band']
        self.assertEqual(cw.line_facts(eaten, 0).knocked_holding, ((), ()))
        never = [x for x in KNOCK_LINES if 'Knock Off' not in x]
        self.assertEqual(cw.line_facts(never, 0).knocked_holding, ((), ()))                   # never knocked: no such fact
        self.assertEqual(cw.line_facts(never, 0).knocked, ((), ()))

    def test_december_admits_the_evidenced_holder_and_marks_it_knocked(self):
        from gpu_engine import constructor_worlds as cw
        facts = cw.line_facts(KNOCK_LINES + OUT_LINES, 0)
        try:fixed = cw.fix_knocked_items(self.state(2), 0, facts, self.tables(DECEMBER))
        except cw.KnockedItemUnavailable as error:self.fail(f'a December-legal knocked holder refused: {error}')
        self.assertTrue(bool(np.asarray(fixed.item_knocked)[0, 1, 0]))
        self.assertEqual(int(np.asarray(fixed.item)[0, 1, 0]), 2)                             # possession kept
        with self.assertRaises(cw.KnockedItemUnavailable):cw.fix_knocked_items(self.state(0), 0, facts, self.tables(DECEMBER))

    def test_every_unevidenced_or_april_holder_still_refuses(self):
        from gpu_engine import constructor_worlds as cw
        facts = cw.line_facts(KNOCK_LINES + OUT_LINES, 0)
        cases = {'another item': (self.state(1), facts, DECEMBER),
                 'after the switch-in strip': (self.state(2), cw.line_facts(KNOCK_LINES + OUT_LINES + BACK_LINES['switch'], 0), DECEMBER),
                 'after the drag-in strip': (self.state(2), cw.line_facts(KNOCK_LINES + OUT_LINES + BACK_LINES['drag'], 0), DECEMBER),
                 'no receipt on the lines': (self.state(2), cw.line_facts(KNOCK_LINES[:8], 0), DECEMBER),
                 'April tables': (self.state(2), facts, APRIL),
                 'tables never admitted': (self.state(2), facts, None)}
        for name, (state, f, revision) in cases.items():
            with self.subTest(name), self.assertRaises(cw.KnockedItemUnavailable):
                cw.fix_knocked_items(state, 0, f, self.tables(revision))

    def test_tables_without_a_revision_refuse_a_received_item_by_name_even_an_empty_world_item(self):
        # No revision names the rule for a knocked-off member that received an item again, so any world refuses by name:
        # an empty world item too, which April's rule would keep and December's refuses.
        from gpu_engine import constructor_worlds as cw
        facts = cw.line_facts(KNOCK_LINES + OUT_LINES, 0)
        for item in (0, 2):
            with self.subTest(item=item), self.assertRaisesRegex(cw.KnockedItemUnavailable,
                                                                 'KNOCKED_HOLDER_SIMULATOR_REVISION_REQUIRED'):
                cw.fix_knocked_items(self.state(item), 0, facts, self.tables(None))
        # without a receipt on the lines the revision is not needed: an empty item at the knocked member is admitted
        plain = cw.line_facts(KNOCK_LINES[:8], 0)
        fixed = cw.fix_knocked_items(self.state(0), 0, plain, self.tables(None))
        self.assertTrue(bool(np.asarray(fixed.item_knocked)[0, 1, 0]))

    def test_the_april_catalog_route_is_refused_before_any_completion(self):
        """Classification: carry_tables (the only builder of admitted tables) refuses an April catalog by name, before it
        reads anything else, so no completion route admits an April world's knocked holder."""
        # A compiled April catalog (the admission reads the whole authenticated catalog, so a stand-in is refused
        # earlier, as not a catalog at all): carry_tables refuses it by name as another revision than the engine's.
        import test_gpu_engine_v4_encoder as fixtures
        from types import SimpleNamespace as NS
        from gpu_engine import constructor_worlds as cw, public_moves, v4_encoder
        held = NS()
        fixtures.V4EncoderTests.setUpClass.__func__(held)
        catalog = v4_encoder.compile_encoder(held.source, held.inputdex, held.vocab, checkpoint_sha256='a' * 64,
                                             feature_masks=held.masks, simulator_revision=APRIL)
        with self.assertRaises(public_moves.SimulatorRevisionMismatch):cw.carry_tables({'vocabulary': {}}, catalog)



# The native carry ------------------------------------------------------------------------------------------------------
class NativeCarryKnockedTests(unittest.TestCase):
    """future_state's native correspondence (native_input_from_jax, the production entry) for a knocked-off member under each
    engine record. The native engine has no itemKnockedOff: under the successor's record a knocked-off holder of a received
    item (or an in-tree item giver beside a knocked member) refuses as unrepresented; under the champion's record the state is
    invalid and Trick beside a knocked member refuses as before."""

    def codes(self, *, holding, giver, revision):
        from pokezero import replay_rules
        from gpu_engine import future_state as f
        from test_gpu_engine_future_state import FAKE, fixture
        data, meta = fixture()
        meta['vocabulary']['moves'] = list(meta['vocabulary']['moves']) + ['trick']
        data['item_knocked'][1][1] = True                                   # side 2's benched member, knocked off
        if holding:data['item'][1][1] = 1                                   # ... and holding a received item
        if giver:data['moves'][0][0] = [len(meta['vocabulary']['moves']) - 1, 1, 1, 1]
        with patch.object(replay_rules, 'ENGINE_REVISION', revision):
            out = f.native_input_from_jax(data, None, meta, module=FAKE)
        return {g.code for g in out.gaps if g.field.endswith('item_knocked')} if isinstance(out, f.Refused) else set()

    def test_the_successor_record_refuses_a_knocked_holder_as_unrepresented(self):
        self.assertEqual(self.codes(holding=True, giver=False, revision=DECEMBER), {'KNOCKED_ITEM_STRIP_UNREPRESENTED'})
        self.assertEqual(self.codes(holding=False, giver=True, revision=DECEMBER), {'KNOCKED_ITEM_STRIP_UNREPRESENTED'})
        self.assertEqual(self.codes(holding=False, giver=False, revision=DECEMBER), set())

    def test_the_champion_record_keeps_its_refusals(self):
        self.assertEqual(self.codes(holding=True, giver=False, revision=APRIL), {'INVALID_KNOCKED_ITEM'})
        self.assertEqual(self.codes(holding=False, giver=True, revision=APRIL), {'KNOCKED_ITEM_TRICK_UNREPRESENTED'})
        self.assertEqual(self.codes(holding=False, giver=False, revision=APRIL), set())



# The direct-world materialization payload ------------------------------------------------------------------------------
LEDGER_LINES = ['|switch|p1a: Dusclops|Dusclops, L84|210/210', '|switch|p2a: Snorlax|Snorlax, L74|400/400', '|turn|1',
    '|move|p1a: Dusclops|Knock Off|p2a: Snorlax', '|-damage|p2a: Snorlax|372/400',
    '|-enditem|p2a: Snorlax|Leftovers|[from] move: Knock Off|[of] p1a: Dusclops', '|turn|2',
    '|move|p2a: Snorlax|Trick|p1a: Dusclops', '|-activate|p2a: Snorlax|move: Trick|[of] p1a: Dusclops',
    '|-enditem|p1a: Dusclops|Choice Band|[silent]|[from] move: Trick', '|-item|p2a: Snorlax|Choice Band|[from] move: Trick',
    '|turn|3', '|switch|p2a: Swellow|Swellow, L82|240/240']
LEDGER_BACK = ['|turn|4', '|switch|p2a: Snorlax|Snorlax, L74|372/400']


class MaterializationKnockedMarkTests(unittest.TestCase):
    """local_showdown's direct-world payload (_apply_public_item_materialization_state over the ledger's own snapshot) carries
    the knocked-off mark with a received item, so the bridge no longer clears itemKnockedOff and the simulator decides the
    item's fate at re-entry. The giver of that item is always item_removed, so production materialization of this state
    stays blocked; the payload is still exact."""

    def payload(self, lines, revision):
        from pokezero import showdown
        from pokezero.belief import PublicBattleBeliefEngine
        from pokezero.local_showdown import _apply_public_item_materialization_state
        engine = PublicBattleBeliefEngine.from_events([showdown._public_event_from_line(x) for x in lines], simulator_revision=revision)
        out = {}
        for side, names in (('p1', ('Dusclops',)), ('p2', ('Snorlax', 'Swellow'))):
            rows = [{'species': name} for name in names];blockers = set()
            _apply_public_item_materialization_state(rows, engine.snapshot().side(side), blockers, knocked_off=engine.knocked_off_keys())
            out[side] = (rows, blockers)
        return out

    def test_the_marked_holder_keeps_its_mark_in_the_payload(self):
        for revision in (DECEMBER, APRIL):
            with self.subTest(revision=revision[:8]):
                out = self.payload(LEDGER_LINES, revision)
                self.assertEqual(out['p2'][0][0], {'species': 'Snorlax', 'currentItem': 'Choice Band', 'itemKnockedOff': True})
                self.assertEqual(out['p2'][0][1], {'species': 'Swellow'})
                self.assertEqual(out['p1'][1], {'item-state-removed:Dusclops'})        # the giver: production stays blocked
                back = self.payload(LEDGER_LINES + LEDGER_BACK, revision)['p2']
                if revision == DECEMBER:                                               # the ledger's strip: removed, blocked
                    self.assertEqual((back[0][0], back[1]), ({'species': 'Snorlax'}, {'item-state-removed:Snorlax'}))
                else:
                    self.assertEqual(back[0][0], {'species': 'Snorlax', 'currentItem': 'Choice Band', 'itemKnockedOff': True})

    def test_a_never_knocked_receiver_carries_no_mark(self):
        lines = [x for x in LEDGER_LINES if 'Knock Off' not in x and '-damage' not in x]
        out = self.payload(lines, DECEMBER)
        self.assertEqual(out['p2'][0][0], {'species': 'Snorlax', 'currentItem': 'Choice Band'})

    def test_the_bridge_carries_the_mark_and_refuses_a_malformed_one(self):
        from pathlib import Path
        text = (Path(__file__).resolve().parents[1] / 'scripts' / 'battle_bridge.mjs').read_text()
        body = text[text.index('function applyKnownCurrentItem('):text.index('function applySelfActiveRequestState(')]
        self.assertIn('pokemon.itemKnockedOff = knockedOff === true;', body)
        self.assertIn('typeof knockedOff !== "boolean"', body)
        self.assertNotIn('pokemon.itemKnockedOff = false;', body)
        self.assertIn('row.currentItem, sideId, row.species, row.itemKnockedOff)', text)


if __name__ == '__main__':
    unittest.main()
