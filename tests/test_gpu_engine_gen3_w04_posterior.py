"""Gen 3 batch W04, reviewer ruling T1: the 'unvalidated:screen' refusal in BOTH device set-posterior producers.

The host refuses a damage strike whenever the defender's side holds Reflect or Light Screen, whatever the move's
category and whether or not it was a critical hit (src/pokezero/set_posterior.py _refusal: 'unvalidated:screen' on
context.defender_screens). Before this change neither device producer did (gpu_engine/device_set_posterior.py in_tree
built its precondition bits with no screen bit; gpu_engine/engine_device_law.py strike built `common` likewise), so a
screened lane fitted halved damage against unscreened variants.

Under test (production code, not re-derived here):
- device_set_posterior.in_tree, Narrowing A's producer, on real BattleState values (state.empty_state through the W04
  step harness of tests/test_gpu_engine_gen3_w04.py);
- engine_device_law.strike, law 3's producer: D7 (their hit on our active) and D8 (our hit on theirs from a shown 100%),
  both observer directions (side 0 attacking side 1 and side 1 attacking side 0, mixed in one batch);
- device_set_posterior.screen_layout / defender_screened: the actual state leaves; the declared legacy layout (neither
  leaf) and the refused partial layout (one leaf).

The step-driven controls (Brick Break, Pursuit) run transition.step_with_public EAGERLY (jax.disable_jit) with the two
producer hooks recorded, as tests/test_gpu_engine_gen3_w03_public.py FalseSwipeRefusalControlTests records them; the
recorded state and operands are then fed to the REAL producers above. What the step contributes is the state each hook
receives (the counters after Brick Break's removal; the Pursuit intercept's pre-intercept state).

Authored tables: one source species (engine species 1, Normal, level 100) with two variants, both knowing Tackle,
Surf, Brick Break and Pursuit: variant 0 is the harness mon (HP 320, every other stat 200), variant 1 has Atk, Def, SpA
and SpD 400. Every lane's actives are engine species 1 on both sides, so the one source species serves D7 and D8.
"""
import sys
import unittest
from collections import namedtuple
from pathlib import Path
from types import SimpleNamespace
from typing import NamedTuple
from unittest import mock

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import test_gpu_engine_gen3_w04 as w04  # noqa: E402
from test_gpu_engine_gen3_w04 import (  # noqa: E402
    HAS_JAX, NORMAL, SPLASH, TACKLE, SURF, BRICKBREAK, counters, merge, EVADES, PROTECTS, GHOSTLY)

DARK = w04.TYPES.index('dark')
PURSUIT = len(w04.TRANSITION_MOVES)   # appended after the W04 vocabulary
SCREEN = 'unvalidated:screen'
ALL = 0xFFFFFFFF
SPECIES = 7   # the W04 metadata's species vocabulary: '_none', 'a'..'f'


def metadata():
    """tests/test_gpu_engine_gen3_w04.py's metadata with Pursuit appended (Dark, 40, SPECIAL in Gen 3: Dark is a Special
    type there, data/mods/gen3/scripts.ts:5-13; gpu_engine/pursuit.py:2 and its gen3_damage call, physical=False)."""
    meta = w04.transition_metadata()
    meta['vocabulary'] = dict(meta['vocabulary'], moves=list(meta['vocabulary']['moves']) + ['pursuit'])
    meta['moves'] = list(meta['moves']) + [dict(id='pursuit', base_power=40, type=DARK, source_type='Dark',
                                                 category='Special', pp=20, accuracy=100, priority=0,
                                                 flags={'protect': 1, 'mirror': 1, 'contact': 1})]
    return meta


def posterior_tables(meta):
    """PosteriorTables by the production device_set_posterior.assemble (the authored-array shape of
    tests/test_gpu_engine_gen3_w03_public.py authored_posterior)."""
    from gpu_engine import device_set_posterior as dsp
    n = 2
    arrays = dict(count=np.zeros(n, np.int32), species_types=np.zeros((n, 2), np.int32), engine_species=np.zeros(n, np.int32),
                  valid=np.zeros((n, 64), bool), participant=np.zeros((n, 64), bool), level=np.zeros((n, 64), np.int32),
                  stats=np.zeros((n, 64, 6), np.int32), ability=np.zeros((n, 64), np.int32), item=np.zeros((n, 64), np.int32),
                  moves=np.full((n, 64, 4), -1, np.int32), hp_type=np.zeros((n, 64), np.int32),
                  hp_power=np.zeros((n, 64), np.int32))
    arrays['count'][1] = 2;arrays['species_types'][1] = [NORMAL, 0];arrays['engine_species'][1] = 1
    for v, stats in enumerate(([320, 200, 200, 200, 200, 200], [320, 400, 400, 400, 400, 200])):
        arrays['valid'][1, v] = arrays['participant'][1, v] = True
        arrays['level'][1, v] = 100;arrays['stats'][1, v] = stats
        arrays['moves'][1, v] = [TACKLE, SURF, BRICKBREAK, PURSUIT]
    return dsp.assemble(arrays, meta, flail=SimpleNamespace(id='flail', base_power=0), source_hash='authored-w04-t1')


class _NoFlailDex:
    @staticmethod
    def move_info(name):
        return None


# --------------------------------------------------------------------------- Narrowing A's carry (in_tree)

class Belief(NamedTuple):
    species_initial_mask: object
    ability_mask: object
    item_mask: object
    source_species: object
    posterior: object


class Carry(NamedTuple):
    error: object
    physical_to_public: object
    species: object
    present: object
    belief_mask: object
    hp_percent: object
    mon_features: object
    visible_belief: object = None
    type_changed: object = None


def belief(posterior):
    import jax.numpy as j
    pool = np.zeros((SPECIES, 2), np.uint32);pool[1] = [3, 0]
    source = np.zeros(SPECIES, np.int32);source[1] = 1
    return Belief(j.asarray(pool), j.zeros((SPECIES, 4, 2), j.uint32), j.zeros((SPECIES, 4, 2), j.uint32),
                  j.asarray(source), posterior)


def public_slots(b):
    mapping = np.full((b, 2, 6), -1, np.int32);mapping[:, :, 0] = 0
    species = np.zeros((b, 2, 6), np.int32);species[:, :, 0] = 1
    hard = np.zeros((b, 2, 6, 2), np.uint32);hard[:, :, 0] = [3, 0]   # both variants, both sides' actives
    return mapping, species, hard


def carry(b, type_changed=None):
    import jax.numpy as j
    mapping, species, hard = public_slots(b)
    changed = np.zeros((b, 2), bool) if type_changed is None else np.asarray(type_changed, bool)
    return Carry(j.zeros(b, j.int32), j.asarray(mapping), j.asarray(species), j.asarray(species > 0), j.asarray(hard),
                 j.full((b, 2, 6), 100, j.int32), {'item_mutated': j.zeros((b, 2, 6), j.int32)},
                 type_changed=j.asarray(changed))


# --------------------------------------------------------------------------- law 3's carry (engine_device_law.strike)

class LawCarry(NamedTuple):
    species: object
    belief_mask: object
    visible_belief: object
    shown_item: object
    mon_features: object
    law: object
    physical_to_public: object
    type_changed: object
    hp_percent: object


class LawTables(NamedTuple):
    species_initial_mask: object
    source_species: object
    law_valid: object
    item_mask: object
    species_types: object
    law_strike: object


def law_carry(b, type_changed=None, fresh_sub=None):
    import jax.numpy as j
    from gpu_engine import engine_device_law as edl
    mapping, species, hard = public_slots(b)
    changed = np.zeros((b, 2), bool) if type_changed is None else np.asarray(type_changed, bool)
    fold = edl.empty(b)
    if fresh_sub is not None:
        fold = fold._replace(fresh_sub=j.asarray(np.asarray(fresh_sub, bool)))
    z = j.zeros((b, 2, 6), j.int32)
    return LawCarry(j.asarray(species), j.asarray(hard), None, z, {'item_mutated': z, 'item_original': z}, fold,
                    j.asarray(mapping), j.asarray(changed), j.full((b, 2, 6), 100, j.int32))


def law_tables(posterior):
    import jax.numpy as j
    from gpu_engine import device_set_posterior_out as dso
    from gpu_engine import engine_device_law as edl
    pool = np.zeros((SPECIES, 2), np.uint32);pool[1] = [3, 0]
    source = np.zeros(SPECIES, np.int32);source[1] = 1
    valid = np.zeros((2, 2), np.uint32);valid[1] = [3, 0]
    types = np.zeros((SPECIES, 2), np.int32);types[1:, 0] = NORMAL
    strike = edl.LawStrike(posterior, dso.compile_out_tables(_NoFlailDex(), 400), j.asarray(0, j.int32), j.asarray(0, j.int32))
    return LawTables(j.asarray(pool), j.asarray(source), j.asarray(valid), j.asarray(np.full((SPECIES, 2, 2), ALL, np.uint32)),
                     j.asarray(types), strike)


def variants(words):
    w = np.asarray(words)
    return [v for v in range(64) if int(w[v // 32]) >> (v % 32) & 1]


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class Harness(w04.StepHarness):
    """The W04 step harness (320-HP level-100 Normal lanes, every stat 200) with Pursuit in the vocabulary, plus the
    authored producer tables."""

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        from gpu_engine import transition
        cls.meta = metadata()
        cls.table = transition.tables_from_metadata(cls.meta)
        cls.posterior = posterior_tables(cls.meta)
        cls.belief = belief(cls.posterior)
        cls.law = law_tables(cls.posterior)

    # The harness's own damage function (mechanics.gen3_damage, roll 100): what the step deals.
    def dealt(self, move, *, screened=False, crit=False):
        if move == TACKLE:
            return self.damage(35, True, stab=True, screen=screened and not crit, critical=crit)
        if move == SURF:
            return self.damage(95, False, stab=False, screen=screened and not crit, critical=crit)
        raise ValueError(move)

    @staticmethod
    def arr(values, dtype=np.int32):
        import jax.numpy as j
        return j.asarray(np.asarray(values, dtype))

    def narrowing(self, state, sides, moves, *, crit, dealt, callers=None, hits_sub=None, endured=None,
                  type_changed=None):
        from gpu_engine import device_set_posterior as dsp
        n = len(moves)
        dealt = np.asarray(dealt, np.int32)
        trackers, reduced = dsp.in_tree(carry(n, type_changed), self.belief, state, self.arr(sides), self.arr(moves),
            self.arr(moves if callers is None else callers), self.arr(crit, bool),
            self.arr(np.zeros(n) if hits_sub is None else hits_sub, bool),
            self.arr(np.zeros(n) if endured is None else endured, bool), self.arr(dealt), self.arr(np.full(n, 320)),
            self.arr(320 - dealt), self.arr(np.ones(n)), self.arr(np.ones(n)), self.arr(np.ones(n), bool))
        return trackers, reduced

    def law3(self, state, sides, moves, *, crit, dealt, callers=None, hits_sub=None, endured=None, type_changed=None,
             fresh_sub=None, sub_before=None, sub_after=None, shown_before=None):
        from gpu_engine import engine_device_law as edl
        n = len(moves)
        dealt = np.asarray(dealt, np.int32)
        hp_after = np.where(np.zeros(n, bool) if hits_sub is None else np.asarray(hits_sub, bool), 320, 320 - dealt)
        before = law_carry(n, type_changed, fresh_sub)
        after, verdict = edl.strike(before, self.law, state, self.arr(sides), self.arr(moves),
            self.arr(moves if callers is None else callers), self.arr(crit, bool),
            self.arr(np.zeros(n) if hits_sub is None else hits_sub, bool),
            self.arr(np.zeros(n) if endured is None else endured, bool), self.arr(dealt), self.arr(np.full(n, 320)),
            self.arr(hp_after), self.arr(np.ones(n)), self.arr(np.ones(n)), self.arr(np.ones(n), bool),
            sub_before=self.arr(np.zeros(n) if sub_before is None else sub_before),
            sub_after=self.arr(np.zeros(n) if sub_after is None else sub_after),
            shown_before=self.arr(np.full(n, 100) if shown_before is None else shown_before))
        return before, after, verdict

    @staticmethod
    def names(reasons):
        from gpu_engine import device_set_posterior as dsp
        return [dsp.REASONS[int(x)] for x in np.asarray(reasons)]


# Direct batch: (attacking side, move, crit, screen edits on ABSOLUTE sides). Mixed lanes and acting sides in one batch.
DIRECT = [
    (0, TACKLE, False, dict(reflect=(1, 3))),        # 0 matching category: Reflect vs Physical
    (0, TACKLE, False, dict(lightscreen=(1, 3))),    # 1 non-matching: Light Screen vs Physical (no halving, still refused)
    (0, SURF, False, dict(lightscreen=(1, 3))),      # 2 matching: Light Screen vs Special (Water in Gen 3)
    (0, SURF, False, dict(reflect=(1, 3))),          # 3 non-matching: Reflect vs Special
    (0, TACKLE, True, dict(reflect=(1, 3))),         # 4 a crit (ignores the screen in damage, still refused)
    (0, SURF, True, dict(lightscreen=(1, 5))),       # 5 a crit, Light Screen at its first turn's value
    (0, TACKLE, False, dict(reflect=(0, 3), lightscreen=(0, 3))),   # 6 attacker-only screens: positive control
    (0, TACKLE, False, {}),                          # 7 no screen: positive control
    (1, TACKLE, False, dict(reflect=(0, 1))),        # 8 the other observer direction; Reflect on its last turn
    (1, SURF, False, dict(lightscreen=(1, 2))),      # 9 side 1 attacks holding its own Light Screen: positive control
    (1, TACKLE, True, {}),                           # 10 side 1 crit, no screen: positive control
    (0, SURF, False, {}),                            # 11 Special, no screen: positive control
]


def foe_screened(side, edits):
    return any(s == 1 - side and turns > 0 for s, turns in edits.values())


def category_screened(side, move, edits):
    name = 'reflect' if move == TACKLE else 'lightscreen'
    return name in edits and edits[name][0] == 1 - side and edits[name][1] > 0


class DirectRefusalTests(Harness, unittest.TestCase):
    """Both producers on one mixed batch of real BattleState lanes."""

    def batch(self):
        lanes = [(SPLASH, counters(**edits)) for _, _, _, edits in DIRECT]
        state = self.build(lanes)
        sides = [side for side, _, _, _ in DIRECT]
        moves = [move for _, move, _, _ in DIRECT]
        crit = [c for _, _, c, _ in DIRECT]
        dealt = [self.dealt(move, screened=category_screened(side, move, edits), crit=c) for side, move, c, edits in DIRECT]
        expected = [SCREEN if foe_screened(side, edits) else '' for side, _, _, edits in DIRECT]
        return state, sides, moves, crit, dealt, expected

    def test_the_state_carries_the_authored_counters(self):
        state, *_ = self.batch()
        self.assertEqual(np.asarray(state.reflect_counter)[:, 1].tolist(), [3, 0, 0, 3, 3, 0, 0, 0, 0, 0, 0, 0])
        self.assertEqual(np.asarray(state.reflect_counter)[:, 0].tolist(), [0] * 6 + [3, 0, 1, 0, 0, 0])
        self.assertEqual(np.asarray(state.light_screen_counter)[:, 1].tolist(), [0, 3, 3, 0, 0, 5, 0, 0, 0, 2, 0, 0])
        self.assertEqual(np.asarray(state.light_screen_counter)[:, 0].tolist(), [0] * 6 + [3] + [0] * 5)

    def test_narrowing_a_refuses_either_screen_on_the_defender_any_category_and_crit(self):
        from gpu_engine import device_set_posterior as dsp
        state, sides, moves, crit, dealt, expected = self.batch()
        trackers, reduced = self.narrowing(state, sides, moves, crit=crit, dealt=dealt)
        self.assertEqual(self.names(reduced.reason), expected)
        fit = np.asarray(reduced.fit)
        vb = trackers.visible_belief
        for lane, (side, _, _, _) in enumerate(DIRECT):
            with self.subTest(lane=lane):
                pin, active = np.asarray(vb.pin)[lane, side, 0], bool(np.asarray(vb.pin_active)[lane, side, 0])
                self.assertEqual(int(np.asarray(vb.conflicts)[lane, side, 0]), 0)
                if expected[lane] == SCREEN:
                    # Refused: no survivor bits, the standing pin untouched (inactive, empty), no conflict.
                    self.assertEqual(variants(fit[lane]), [])
                    self.assertEqual((variants(pin), active), ([], False))
                else:
                    # Positive control: admitted, the true variant 0 fits and variant 1 (stats 400) does not.
                    self.assertEqual(variants(fit[lane]), [0])
                    self.assertEqual((variants(pin), active), ([0], True))
        self.assertEqual(dsp.CODE[SCREEN], 16)

    def test_law3_d7_and_d8_refuse_in_both_observer_directions(self):
        state, sides, moves, crit, dealt, expected = self.batch()
        _, _, verdict = self.law3(state, sides, moves, crit=crit, dealt=dealt)
        self.assertEqual(self.names(verdict.incoming.reason), expected)
        # D8 (our hit on their active from a shown 100%): the defender's side is the same side, so the same lanes.
        self.assertEqual(self.names(verdict.outgoing.reason), expected)
        for direction in (verdict.incoming, verdict.outgoing):
            admitted, conflict = np.asarray(direction.admitted), np.asarray(direction.conflict)
            counts = np.asarray(direction.counts)
            for lane in range(len(DIRECT)):
                with self.subTest(lane=lane):
                    self.assertFalse(bool(conflict[lane]))
                    if expected[lane] == SCREEN:
                        self.assertFalse(bool(admitted[lane]));self.assertEqual(int(counts[lane].sum()), 0)
                    else:
                        self.assertTrue(bool(admitted[lane]))
                        self.assertGreater(int(counts[lane, 0]), 0);self.assertEqual(int(counts[lane, 1]), 0)

    def test_law3_refusal_leaves_evidence_likelihood_and_conflict_unchanged(self):
        from gpu_engine import engine_device_law as edl
        state, sides, moves, crit, dealt, expected = self.batch()
        before, after, _ = self.law3(state, sides, moves, crit=crit, dealt=dealt)
        settled = edl.settled(before.law, before, self.law)
        for lane, (side, _, _, _) in enumerate(DIRECT):
            for seat, label in ((side, 'D7 attacker'), (1 - side, 'D8 defender')):
                with self.subTest(lane=lane, seat=label):
                    evid_before, evid_after = np.asarray(settled.evid)[lane, seat, 0], np.asarray(after.law.evid)[lane, seat, 0]
                    lik_before, lik_after = np.asarray(settled.loglik)[lane, seat, 0], np.asarray(after.law.loglik)[lane, seat, 0]
                    conflict = bool(np.asarray(after.law.conflict)[lane, seat, 0])
                    self.assertFalse(conflict)
                    if expected[lane] == SCREEN:
                        np.testing.assert_array_equal(evid_after, evid_before)
                        np.testing.assert_array_equal(lik_after, lik_before)
                    else:
                        # The admitted twin edits: variant 1 fits no roll, so its evidence bit is cleared; variant 0
                        # keeps its bit (and only variant 0 can gain LOG_Q, never a support-external lane).
                        self.assertIn(1, variants(evid_before));self.assertIn(0, variants(evid_before))
                        self.assertNotIn(1, variants(evid_after));self.assertIn(0, variants(evid_after))
                        np.testing.assert_array_equal(lik_after[1:], lik_before[1:])

    def test_law3_refusal_does_not_block_an_independent_move_reveal(self):
        """The refused strike edits nothing, and the same slot's move reveal (H5's first free move) still records."""
        import jax.numpy as j
        from gpu_engine import engine_device_law as edl
        state, sides, moves, crit, dealt, expected = self.batch()
        _, after, _ = self.law3(state, sides, moves, crit=crit, dealt=dealt)
        n = len(DIRECT)
        noted = edl.note_move(after, self.law, self.arr(sides), j.zeros(n, j.int32), self.arr(moves), j.ones(n, bool),
                              j.ones(n, bool), j.asarray(0, j.int32))
        stay = np.asarray(noted.law.stay_move)
        for lane, (side, move, _, _) in enumerate(DIRECT):
            self.assertEqual(int(stay[lane, side, 0]), move, lane)


class PrecedenceTests(Harness, unittest.TestCase):
    """Every lane has Reflect 3 on the defender's side (side 1) unless marked; side 0 attacks with Tackle. The screen code
    (16) sits after transform / type-change / item-changed / ability-overridden and before no-hp-drop (17) and
    unknown-defender (19, which only replaces an admitted or a later code): the existing order is kept."""
    REFLECT = counters(reflect=(1, 3))
    ROWS = [
        # (edits, operands, narrowing A, law D7)
        (REFLECT, dict(hits_sub=True), 'hit-substitute', 'hit-substitute'),
        (REFLECT, dict(called=True), 'called', 'called'),
        (REFLECT, dict(endured=True), 'endure-or-focusband', 'endure-or-focusband'),
        (merge(REFLECT, {'transformed': [((0,), True)]}), {}, 'transform', 'transform'),
        (REFLECT, dict(type_changed=True), 'type-change', 'type-change'),
        (merge(REFLECT, {'ability': [((0, 0), 1)]}), {}, 'ability-overridden', 'ability-overridden'),
        (REFLECT, dict(no_drop=True), SCREEN, SCREEN),
        (merge(REFLECT, {'species': [((1, 1), 1)]}), {}, SCREEN, SCREEN),          # duplicate own defender
        (REFLECT, dict(fresh_sub=True), 'hit-substitute', SCREEN),                  # law: fresh Substitute interval fit
        ({}, dict(no_drop=True), 'no-hp-drop', 'no-hp-drop'),                       # controls without the screen
        ({'species': [((1, 1), 1)]}, {}, 'unknown-defender', 'unknown-defender'),
        (REFLECT, {}, SCREEN, SCREEN),
    ]

    def operands(self):
        n = len(self.ROWS)
        state = self.build([(SPLASH, edits) for edits, _, _, _ in self.ROWS])
        flag = lambda name:[bool(ops.get(name)) for _, ops, _, _ in self.ROWS]
        tackle = self.dealt(TACKLE, screened=True)
        dealt = [0 if ops.get('no_drop') else min(tackle, 80) if (ops.get('hits_sub') or ops.get('fresh_sub')) else tackle
                 for _, ops, _, _ in self.ROWS]
        hits_sub = [a or b for a, b in zip(flag('hits_sub'), flag('fresh_sub'))]
        callers = [SPLASH if c else TACKLE for c in flag('called')]
        changed = np.zeros((n, 2), bool);changed[:, 0] = flag('type_changed')
        fresh = np.zeros((n, 2), bool);fresh[:, 1] = flag('fresh_sub')
        sub_before = np.where(hits_sub, 80, 0)
        sub_after = np.where(hits_sub, 80 - np.asarray(dealt), 0)
        return state, n, dealt, hits_sub, callers, changed, fresh, sub_before, sub_after

    def test_existing_refusal_order_is_kept_in_both_producers(self):
        state, n, dealt, hits_sub, callers, changed, fresh, sub_before, sub_after = self.operands()
        kw = dict(crit=[False] * n, dealt=dealt, callers=callers, hits_sub=hits_sub,
                  endured=[bool(ops.get('endured')) for _, ops, _, _ in self.ROWS], type_changed=changed)
        _, reduced = self.narrowing(state, [0] * n, [TACKLE] * n, **kw)
        self.assertEqual(self.names(reduced.reason), [row[2] for row in self.ROWS])
        _, _, verdict = self.law3(state, [0] * n, [TACKLE] * n, fresh_sub=fresh, sub_before=sub_before,
                                  sub_after=sub_after, **kw)
        self.assertEqual(self.names(verdict.incoming.reason), [row[3] for row in self.ROWS])


class LayoutTests(Harness, unittest.TestCase):
    """The production path reads the actual BattleState leaves; only the declared legacy layout may lack both."""

    def test_battle_state_always_reads_both_leaves(self):
        from gpu_engine import device_set_posterior as dsp
        from gpu_engine.state import BattleState
        self.assertEqual(dsp.SCREEN_FIELDS, ('reflect_counter', 'light_screen_counter'))
        self.assertLessEqual(set(dsp.SCREEN_FIELDS), set(BattleState._fields))
        self.assertEqual(BattleState._field_defaults, {})   # no default can stand in for a missing leaf
        state = self.build([(SPLASH, counters(reflect=(1, 2))), (SPLASH, counters(lightscreen=(0, 4))), (SPLASH, {})])
        self.assertTrue(dsp.screen_layout(state))
        import jax.numpy as j
        r = j.arange(3)
        self.assertEqual(np.asarray(dsp.defender_screened(state, r, j.asarray([1, 1, 1]))).tolist(), [True, False, False])
        self.assertEqual(np.asarray(dsp.defender_screened(state, r, j.asarray([0, 0, 0]))).tolist(), [False, True, False])

    def test_declared_legacy_layout_has_neither_leaf_and_holds_no_screen(self):
        from gpu_engine import device_set_posterior as dsp
        state = self.build([(SPLASH, {})] * 2)
        fields = [f for f in state._fields if f not in dsp.SCREEN_FIELDS]
        Legacy = namedtuple('LegacyState', fields)
        legacy = Legacy(**{f: getattr(state, f) for f in fields})
        self.assertFalse(dsp.screen_layout(legacy))
        dealt = [self.dealt(TACKLE)] * 2
        _, modern = self.narrowing(state, [0, 1], [TACKLE] * 2, crit=[False] * 2, dealt=dealt)
        _, old = self.narrowing(legacy, [0, 1], [TACKLE] * 2, crit=[False] * 2, dealt=dealt)
        self.assertEqual(self.names(old.reason), ['', ''])
        np.testing.assert_array_equal(np.asarray(old.reason), np.asarray(modern.reason))
        np.testing.assert_array_equal(np.asarray(old.fit), np.asarray(modern.fit))

    def test_one_leaf_without_the_other_is_refused_in_both_producers(self):
        from gpu_engine import device_set_posterior as dsp
        state = self.build([(SPLASH, counters(reflect=(1, 3)))] * 2)
        for missing in dsp.SCREEN_FIELDS:
            fields = [f for f in state._fields if f != missing]
            Partial = namedtuple('PartialState', fields)
            partial = Partial(**{f: getattr(state, f) for f in fields})
            with self.subTest(missing=missing):
                with self.assertRaisesRegex(ValueError, 'partial screen layout'):
                    dsp.screen_layout(partial)
                with self.assertRaisesRegex(ValueError, 'partial screen layout'):
                    self.narrowing(partial, [0, 0], [TACKLE] * 2, crit=[False] * 2, dealt=[20, 20])
                with self.assertRaisesRegex(ValueError, 'partial screen layout'):
                    self.law3(partial, [0, 0], [TACKLE] * 2, crit=[False] * 2, dealt=[20, 20])

    def test_an_unnamed_structure_is_refused(self):
        from gpu_engine import device_set_posterior as dsp
        with self.assertRaises(TypeError):
            dsp.screen_layout(SimpleNamespace(reflect_counter=None, light_screen_counter=None))


class StepRecorder(Harness):
    """One eager public step with both producer hooks recorded (the w03_public pattern); the recorded state and operands
    are replayed through the real producers."""

    def record(self, state, actions, chance):
        import jax
        import jax.numpy as j
        from gpu_engine import engine_device_public_hooks as hooks
        from gpu_engine import transition
        calls = {'narrowing': [], 'law': []}
        keys = ('side', 'move', 'caller_move', 'critical', 'hits_sub', 'endured', 'dealt', 'hp_before', 'hp_after', 'num',
                'den', 'use')

        def narrowing(c, st, *args, pursuit=False, hit_by=None, hard_mask=None):
            calls['narrowing'].append(dict(zip(keys, args), state=st, pursuit=pursuit))
            return c

        def law(c, st, *args, sub_before, sub_after, pursuit=False, hit_by=None, hard_mask=None, locked=None):
            calls['law'].append(dict(zip(keys, args), state=st, pursuit=pursuit, sub_before=sub_before,
                                     sub_after=sub_after, locked=locked))
            return c

        def step_sites_only(c):
            return sys._getframe(1).f_globals.get('__name__') == transition.__name__
        with mock.patch.object(hooks, 'set_posterior_enabled', lambda c: True), \
                mock.patch.object(hooks, 'set_posterior_strike', narrowing), \
                mock.patch.object(hooks, 'posterior_move_hard', lambda *a, **k: None), \
                mock.patch.object(hooks, 'law3_enabled', step_sites_only), \
                mock.patch.object(hooks, 'law_move_hard', lambda *a, **k: None), \
                mock.patch.object(hooks, 'law_strike', law), jax.disable_jit():
            init = transition.initialize_with_public(state, self.table)
            out = transition.step_with_public(init.state, j.asarray(actions, j.int32), self.table, init.trackers,
                                              chance_inputs=chance)
        self.assertFalse(bool(np.asarray(out.step.invalid_actions).any()), np.asarray(out.step.invalid_actions))
        return init, out, calls

    def acting(self, calls, n, *, pursuit=None):
        """{lane: the side-0 call whose `use` is set on that lane} (at most one per lane in these lanes)."""
        found = {}
        for call in calls:
            if pursuit is not None and bool(call['pursuit']) != pursuit:
                continue
            side = np.broadcast_to(np.asarray(call['side']), (n,))
            use = np.broadcast_to(np.asarray(call['use']), (n,)).astype(bool) & (side == 0)
            for lane in np.flatnonzero(use):
                self.assertNotIn(int(lane), found)
                found[int(lane)] = call
        return found

    def replay_narrowing(self, call, n):
        from gpu_engine import device_set_posterior as dsp
        _, reduced = dsp.in_tree(carry(n), self.belief, call['state'], call['side'], call['move'], call['caller_move'],
            call['critical'], call['hits_sub'], call['endured'], call['dealt'], call['hp_before'], call['hp_after'],
            call['num'], call['den'], call['use'], pursuit=call['pursuit'])
        return self.names(reduced.reason)

    def replay_law(self, call, n):
        import jax.numpy as j
        from gpu_engine import engine_device_law as edl
        from gpu_engine.engine_device_trackers import _percent
        shown = _percent(j.asarray(call['hp_before']), j.full((n,), 320, j.int32))
        _, verdict = edl.strike(law_carry(n), self.law, call['state'], call['side'], call['move'], call['caller_move'],
            call['critical'], call['hits_sub'], call['endured'], call['dealt'], call['hp_before'], call['hp_after'],
            call['num'], call['den'], call['use'], sub_before=call['sub_before'], sub_after=call['sub_after'],
            shown_before=shown, pursuit=call['pursuit'], locked=call['locked'])
        return self.names(verdict.incoming.reason), self.names(verdict.outgoing.reason)

    @staticmethod
    def screens(call, lane, side):
        state = call['state']
        return (int(np.asarray(state.reflect_counter)[lane, side]), int(np.asarray(state.light_screen_counter)[lane, side]))


class BrickBreakTests(StepRecorder, unittest.TestCase):
    """Side 1 holds Reflect 3 and Light Screen 3. Turn 1, side 0: 0 Brick Break hits; 1 misses (evasion +1, roll 99);
    2 Protect; 3 a Ghost (immune); 4 an 80-HP Substitute (Brick Break removes both screens through it); 5 a Tackle
    control. Turn 2 (the next strike), side 0 Surf (Water reaches the Ghost), side 1 Splash: lanes 0 and 4 see zero
    screens, lanes 1, 2, 3 and 5 still see them (2 after turn 1's residual). Brick Break's removal precedes its own
    damage hook (transition.py: the W04 removal block, then the set-posterior hooks), so its own strike sees zero."""
    _cache = {}
    SCREENS = counters(reflect=(1, 3), lightscreen=(1, 3))
    LANES = [(BRICKBREAK, SCREENS), (BRICKBREAK, merge(SCREENS, EVADES)), (BRICKBREAK, merge(SCREENS, PROTECTS)),
             (BRICKBREAK, merge(SCREENS, GHOSTLY)), (BRICKBREAK, merge(SCREENS, {'substitute_hp': [((1, 0), 80)]})),
             (w04.TACKLE, SCREENS)]

    def run_two_turns(self):
        if 'run' not in self._cache:
            import jax.numpy as j
            n = len(self.LANES)
            first = self.record(self.build(self.LANES), np.zeros((n, 2), np.int32),
                                self.chance(n, accuracy=[0, 99, 0, 0, 0, 0]))
            after = first[1].step.state
            moves = np.array(after.moves);moves[:, 0, :, 0] = SURF;moves[:, 1, :, 0] = SPLASH
            second = self.record(after._replace(moves=j.asarray(moves, after.moves.dtype)), np.zeros((n, 2), np.int32),
                                 self.chance(n))
            self._cache['run'] = (first, second)
        return self._cache['run']

    def test_the_hook_states_see_the_counters_after_the_removal(self):
        first, second = self.run_two_turns()
        n = len(self.LANES)
        turn1 = self.acting(first[2]['narrowing'], n)
        self.assertEqual(sorted(turn1), [0, 4, 5])   # a miss, Protect and the immune Ghost reach no damage hook
        self.assertEqual(self.screens(turn1[0], 0, 1), (0, 0))   # Brick Break's own strike: removed before its damage
        self.assertEqual(self.screens(turn1[4], 4, 1), (0, 0))   # through the Substitute
        self.assertEqual(self.screens(turn1[5], 5, 1), (3, 3))   # the Tackle control
        turn2 = self.acting(second[2]['narrowing'], n)
        self.assertEqual(sorted(turn2), list(range(n)))
        self.assertEqual([self.screens(turn2[lane], lane, 1) for lane in range(n)],
                         [(0, 0), (2, 2), (2, 2), (2, 2), (0, 0), (2, 2)])

    def test_narrowing_a_and_law3_follow_the_removal(self):
        first, second = self.run_two_turns()
        n = len(self.LANES)
        turn1 = self.acting(first[2]['narrowing'], n)
        law1 = self.acting(first[2]['law'], n)
        got = {lane: self.replay_narrowing(call, n)[lane] for lane, call in turn1.items()}
        self.assertEqual(got, {0: '', 4: 'hit-substitute', 5: SCREEN})
        d7 = {lane: self.replay_law(call, n)[0][lane] for lane, call in law1.items()}
        d8 = {lane: self.replay_law(call, n)[1][lane] for lane, call in law1.items()}
        self.assertEqual(d7, {0: '', 4: 'hit-substitute', 5: SCREEN})
        self.assertEqual(d8, {0: '', 4: 'hit-substitute', 5: SCREEN})
        # The next strike: Brick Break's success leaves it unscreened; a miss, Protect or immunity leaves it screened.
        turn2 = self.acting(second[2]['narrowing'], n)
        law2 = self.acting(second[2]['law'], n)
        want = ['', SCREEN, SCREEN, SCREEN, 'hit-substitute', SCREEN]
        self.assertEqual([self.replay_narrowing(turn2[lane], n)[lane] for lane in range(n)], want)
        self.assertEqual([self.replay_law(law2[lane], n)[0][lane] for lane in range(n)], want)


class PursuitTests(StepRecorder, unittest.TestCase):
    """Side 0 Pursuit, side 1 switches out (action 4). Lane 0: side 1 holds Reflect 3; lane 1: no screen; lane 2: side 1
    holds Light Screen 3. The intercept's hooks receive the PRE-intercept state (transition.py: _device_pursuit_before),
    the switching target still active, with its side's counters.

    Pursuit is SPECIAL in Gen 3 (Dark; gpu_engine/pursuit.py:2, :84-96, physical=False): W04b's Light Screen halves the
    intercept (a non-crit; side_conditions.screen_flag(counters, foe, physical=False)) and Reflect never applies. The
    damage the step deals is the harness's own gen3_damage at power 80 (pursuit.py:90, the switching-target doubling),
    SpA 200 vs SpD 200, no STAB (a Normal attacker), neutral (the W04 chart is all ones off Ghost), roll 85 + 15 = 100.
    Both producers refuse EITHER screen on the defender's side ('unvalidated:screen', device_set_posterior.py:638-648),
    so the Light Screen lane and the Reflect lane are refused and the unscreened lane is not."""
    _cache = {}
    REFLECT_LANE, OPEN_LANE, LIGHT_SCREEN_LANE = 0, 1, 2
    LANES = [(PURSUIT, counters(reflect=(1, 3))), (PURSUIT, {}), (PURSUIT, counters(lightscreen=(1, 3)))]

    def run_intercept(self):
        if 'run' not in self._cache:
            n = len(self.LANES)
            self._cache['run'] = self.record(self.build(self.LANES), [[0, 4]] * n, self.chance(n))
        return self._cache['run']

    def pursuit_damage(self, *, light_screen):
        return self.damage(80, False, stab=False, screen=light_screen)

    @staticmethod
    def lane_value(call, key, lane, n):
        return int(np.broadcast_to(np.asarray(call[key]), (n,))[lane])

    def test_the_intercept_hook_reads_the_pre_switch_counters(self):
        _, out, calls = self.run_intercept()
        n = len(self.LANES)
        for kind in ('narrowing', 'law'):
            hooked = self.acting(calls[kind], n, pursuit=True)
            with self.subTest(hook=kind):
                self.assertEqual(sorted(hooked), [0, 1, 2])
                for lane, call in hooked.items():
                    self.assertEqual(int(np.asarray(call['state'].active)[lane, 1]), 0)   # the target has not switched yet
                # (Reflect, Light Screen) on the outgoing target's side, read from the pre-switch hook state.
                self.assertEqual(self.screens(hooked[self.REFLECT_LANE], self.REFLECT_LANE, 1), (3, 0))
                self.assertEqual(self.screens(hooked[self.OPEN_LANE], self.OPEN_LANE, 1), (0, 0))
                self.assertEqual(self.screens(hooked[self.LIGHT_SCREEN_LANE], self.LIGHT_SCREEN_LANE, 1), (0, 3))
        self.assertEqual(np.asarray(out.step.state.active)[:, 1].tolist(), [1, 1, 1])   # then the switch completes

    def test_light_screen_reduces_the_outgoing_targets_hp_loss_and_reflect_does_not(self):
        _, out, calls = self.run_intercept()
        n = len(self.LANES)
        open_hit = self.pursuit_damage(light_screen=False)
        screened_hit = self.pursuit_damage(light_screen=True)
        self.assertGreater(screened_hit, 0)
        self.assertLess(screened_hit, open_hit)   # the harness's own gen3_damage: Light Screen halves a Special non-crit
        want = {self.REFLECT_LANE: open_hit, self.OPEN_LANE: open_hit, self.LIGHT_SCREEN_LANE: screened_hit}
        # The outgoing target (side 1, slot 0, now benched) after the step.
        lost = (320 - np.asarray(out.step.state.hp)[:, 1, 0]).tolist()
        self.assertEqual(lost, [want[lane] for lane in range(n)])
        # Reflect must NOT reduce Pursuit: its lane loses exactly the unscreened lane's HP.
        self.assertEqual(lost[self.REFLECT_LANE], lost[self.OPEN_LANE])
        self.assertLess(lost[self.LIGHT_SCREEN_LANE], lost[self.OPEN_LANE])
        # The operands both hooks receive carry the same HP loss (dealt = hp_before - hp_after, transition.py:825,:840).
        for kind in ('narrowing', 'law'):
            hooked = self.acting(calls[kind], n, pursuit=True)
            for lane in range(n):
                with self.subTest(hook=kind, lane=lane):
                    call = hooked[lane]
                    self.assertEqual(self.lane_value(call, 'dealt', lane, n), want[lane])
                    self.assertEqual(self.lane_value(call, 'hp_before', lane, n), 320)
                    self.assertEqual(self.lane_value(call, 'hp_after', lane, n), 320 - want[lane])
                    self.assertFalse(bool(np.broadcast_to(np.asarray(call['critical']), (n,))[lane]))

    def test_both_producers_refuse_either_screened_intercept(self):
        _, _, calls = self.run_intercept()
        n = len(self.LANES)
        hooked = self.acting(calls['narrowing'], n, pursuit=True)
        law = self.acting(calls['law'], n, pursuit=True)
        # Narrowing A.
        self.assertEqual(self.replay_narrowing(hooked[self.REFLECT_LANE], n)[self.REFLECT_LANE], SCREEN)
        self.assertNotEqual(self.replay_narrowing(hooked[self.OPEN_LANE], n)[self.OPEN_LANE], SCREEN)
        self.assertEqual(self.replay_narrowing(hooked[self.LIGHT_SCREEN_LANE], n)[self.LIGHT_SCREEN_LANE], SCREEN)
        # Law 3: D7 (incoming) and D8 (outgoing).
        d7, d8 = self.replay_law(law[self.REFLECT_LANE], n)
        self.assertEqual((d7[self.REFLECT_LANE], d8[self.REFLECT_LANE]), (SCREEN, SCREEN))
        d7, d8 = self.replay_law(law[self.OPEN_LANE], n)
        self.assertNotEqual(d7[self.OPEN_LANE], SCREEN);self.assertNotEqual(d8[self.OPEN_LANE], SCREEN)
        d7, d8 = self.replay_law(law[self.LIGHT_SCREEN_LANE], n)
        self.assertEqual((d7[self.LIGHT_SCREEN_LANE], d8[self.LIGHT_SCREEN_LANE]), (SCREEN, SCREEN))


class MixedRunLawTests(unittest.TestCase):
    """src/pokezero/set_posterior_law.py: the historical December declaration stays byte for byte (so every recorded law
    hash still verifies); the mixed-run law drops only 'unvalidated:screen' from its unreachable list and so has its own
    identity. No JAX needed."""
    HISTORICAL_LINE = ("UNREACHABLE_REFUSALS = frozenset({'ohko', 'unmodelled:charge', 'unmodelled:mud/water-sport', "
                       "'unvalidated:screen'})\n")

    @staticmethod
    def document_sha(LAW, law, unreachable):
        """The pre-change law_sha256 body, verbatim, with the unreachable list as a parameter."""
        import hashlib
        import json
        document = dict(spec=LAW.LAW_SPEC, law=law, q=LAW.Q, log_q=LAW.LOG_Q[1:], floor=LAW.FLOOR, refusals=LAW.REFUSALS,
                        unreachable=sorted(unreachable), hard_rules=LAW.HARD_RULES, h6=LAW.H6_RULES if law == 3 else (),
                        soft_rules=LAW.SOFT_RULES if law == 3 else (), engine_gap_items=sorted(LAW.ENGINE_GAP_ITEMS),
                        engine_gap_abilities=sorted(LAW.ENGINE_GAP_ABILITIES), engine_gap_item_types=LAW.ENGINE_GAP_ITEM_TYPES,
                        prior_sha256='p' * 64, source_binding='s')
        return hashlib.sha256(json.dumps(document, sort_keys=True, separators=(',', ':')).encode()).hexdigest()

    def test_the_historical_declaration_is_byte_for_byte(self):
        from pokezero import set_posterior_law as LAW
        source = (Path(__file__).resolve().parents[1] / 'src' / 'pokezero' / 'set_posterior_law.py').read_text(encoding='utf-8')
        self.assertEqual(source.count(self.HISTORICAL_LINE), 1)
        self.assertEqual(LAW.UNREACHABLE_REFUSALS, frozenset({'ohko', 'unmodelled:charge', 'unmodelled:mud/water-sport', SCREEN}))
        for law in LAW.LAWS:
            with self.subTest(law=law):
                historical = self.document_sha(LAW, law, LAW.UNREACHABLE_REFUSALS)
                self.assertEqual(LAW.law_sha256(law=law, prior_sha256='p' * 64, source_binding='s'), historical)
                self.assertEqual(LAW.law_sha256(law=law, prior_sha256='p' * 64, source_binding='s', mixed_run=False),
                                 historical)

    def test_the_mixed_run_law_drops_only_the_screen_and_is_a_new_identity(self):
        from pokezero import set_posterior_law as LAW
        # Gen 3 batch W14 (M09c) makes Charge, Mud Sport and Water Sport reachable too, so the mixed run drops their two
        # refusals with the screen's; the historical declaration above is unchanged.
        self.assertEqual(LAW.MIXED_RUN_UNREACHABLE_REFUSALS,
                         LAW.UNREACHABLE_REFUSALS - {SCREEN, 'unmodelled:charge', 'unmodelled:mud/water-sport'})
        self.assertNotIn(SCREEN, LAW.MIXED_RUN_UNREACHABLE_REFUSALS)
        self.assertIn(SCREEN, LAW.PRECONDITION_REFUSALS)   # still a refusal of the law, now a reachable one
        for law in LAW.LAWS:
            with self.subTest(law=law):
                mixed = LAW.law_sha256(law=law, prior_sha256='p' * 64, source_binding='s', mixed_run=True)
                self.assertEqual(mixed, self.document_sha(LAW, law, LAW.MIXED_RUN_UNREACHABLE_REFUSALS))
                self.assertNotEqual(mixed, LAW.law_sha256(law=law, prior_sha256='p' * 64, source_binding='s'))
        for bad in (1, 0, None, 'yes'):
            with self.assertRaises(ValueError):
                LAW.law_sha256(law=3, prior_sha256='p' * 64, source_binding='s', mixed_run=bad)


if __name__ == '__main__':
    unittest.main()
