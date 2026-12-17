"""Gen 3 batch M08-mod: the move-restriction module gpu_engine/restrictions.py (Taunt, Torment, Disable, Imprison,
Spite, Grudge).

Module only: nothing here runs the step (the wire batch connects the module to gpu_engine/state.py and
gpu_engine/transition.py).

Four kinds of check:
- rows: each member's cells and the module's constants against the simulator's numbers, written here as literals with
  their source lines;
- identity: with the members named, the table equals the one where their slots hold unknown names, except the
  members' own `kind` cells;
- simulator data (needs node and a built Showdown): the literals against gpu_engine/move_proof.load_facts, and the
  kind / Status rows over the whole Gen 3 move list;
- behaviour: request-mask terms, BeforeMove blocks, set sites and failures, durations, Spite's amounts, Grudge.
"""
import importlib.util
import os
from pathlib import Path
import shutil
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
HAS_JAX = bool(importlib.util.find_spec('jax'))
BATCH_MOVES = ('taunt', 'torment', 'disable', 'imprison', 'spite', 'grudge')
# (name, metadata category) of the non-member fixture moves.
OTHER_MOVES = (('tackle', 'Physical'), ('thunderbolt', 'Special'), ('swordsdance', 'Status'), ('sleeptalk', 'Status'),
               ('struggle', 'Physical'), ('hiddenpower', 'Physical'), ('hiddenpowerfire', 'Special'),
               ('hiddenpowergrass', 'Special'))
TYPES = ['_none', 'normal', 'fire', 'water', 'electric', 'grass', 'ice', 'fighting', 'poison', 'ground', 'flying',
         'psychic', 'bug', 'rock', 'ghost', 'dragon', 'dark', 'steel']
MOVES = ['_none', *[n for n, _ in OTHER_MOVES], *BATCH_MOVES]
CATEGORY = dict(OTHER_MOVES, **{n: 'Status' for n in BATCH_MOVES})
TACKLE, THUNDERBOLT, SWORDSDANCE, SLEEPTALK, STRUGGLE, HP, HPFIRE, HPGRASS = range(1, 9)
TAUNT, TORMENT, DISABLE, IMPRISON, SPITE, GRUDGE = range(9, 15)

# The simulator's Gen 3 view of each member (Dex.forGen(3): the gen3 mod entry over the inherited ones).
SIMULATOR = {
    # data/mods/gen3/moves.ts:622-634 (flags :624, condition duration 2 :627) over data/mods/gen4/moves.ts:1401-1430
    # over data/moves.ts:18981-19023 (accuracy 100 :18983, pp 20 :18987, volatileStatus :18990, target :19019,
    # type Dark :19020).
    'taunt': dict(accuracy=100, basePower=0, pp=20, priority=0, type='Dark', category='Status', target='normal',
                  flags={'protect': 1, 'bypasssub': 1, 'metronome': 1}, volatileStatus='taunt'),
    # data/mods/gen4/moves.ts:1436-1439 (flags :1438) over data/moves.ts:19708-19739 (accuracy 100 :19710, pp 15
    # :19714, volatileStatus :19717, target :19735, type Dark :19736).
    'torment': dict(accuracy=100, basePower=0, pp=15, priority=0, type='Dark', category='Status', target='normal',
                    flags={'protect': 1, 'mirror': 1, 'bypasssub': 1, 'metronome': 1}, volatileStatus='torment'),
    # data/mods/gen3/moves.ts:201-213 (accuracy 55 :203, flags :204) over data/mods/gen4/moves.ts:297-330 over
    # data/moves.ts:3651-3722 (pp 20 :3657, volatileStatus :3660, target :3718, type Normal :3719).
    'disable': dict(accuracy=55, basePower=0, pp=20, priority=0, type='Normal', category='Status', target='normal',
                    flags={'protect': 1, 'mirror': 1, 'bypasssub': 1, 'metronome': 1}, volatileStatus='disable'),
    # data/mods/gen4/moves.ts:687-698 (flags :689) over data/moves.ts:9494-9528 (accuracy true :9496, pp 10 :9500,
    # volatileStatus :9503, target self :9524, type Psychic :9525).
    'imprison': dict(accuracy=True, basePower=0, pp=10, priority=0, type='Psychic', category='Status', target='self',
                     flags={'bypasssub': 1, 'metronome': 1}, volatileStatus='imprison'),
    # data/mods/gen3/moves.ts:580-590 (onHit) with flags data/mods/gen4/moves.ts:1279 over data/moves.ts:17646-17668
    # (accuracy 100 :17648, pp 10 :17652, target :17664, type Ghost :17665).
    'spite': dict(accuracy=100, basePower=0, pp=10, priority=0, type='Ghost', category='Status', target='normal',
                  flags={'protect': 1, 'mirror': 1, 'bypasssub': 1, 'metronome': 1}, volatileStatus=None),
    # data/mods/gen8/moves.ts:328-331 (isNonstandard null) over data/moves.ts:7889-7928 (accuracy true :7891, pp 5
    # :7896, flags :7898, volatileStatus :7899, target self :7924, type Ghost :7925).
    'grudge': dict(accuracy=True, basePower=0, pp=5, priority=0, type='Ghost', category='Status', target='self',
                   flags={'bypasssub': 1, 'metronome': 1}, volatileStatus='grudge'),
}
# Function-valued fields of each merged Gen 3 entry (move_proof FACTS_SCRIPT `fns`; conditions merge field by field,
# sim/dex.ts:737-742). Taunt: gen3 :628 removes gen4's durationCallback; Disable keeps gen3's durationCallback (:207).
FNS = {
    'taunt': dict(move=[], condition=['onBeforeMove', 'onDisableMove', 'onEnd', 'onStart'], self=[]),
    'torment': dict(move=[], condition=['onDisableMove', 'onEnd', 'onStart'], self=[]),
    'disable': dict(move=['onTryHit'],
                    condition=['durationCallback', 'onBeforeMove', 'onDisableMove', 'onEnd', 'onStart'], self=[]),
    'imprison': dict(move=['onTryHit'], condition=['onFoeBeforeMove', 'onFoeDisableMove', 'onStart'], self=[]),
    'spite': dict(move=['onHit'], condition=[], self=[]),
    'grudge': dict(move=[], condition=['onBeforeMove', 'onFaint', 'onStart'], self=[]),
}
# Mechanism numbers.
TAUNT_DURATION = 2              # data/mods/gen3/moves.ts:627
TAUNT_RESIDUAL = (10, 15)       # data/mods/gen4/moves.ts:1413-1414
DISABLE_RANGE = (2, 5)          # data/mods/gen3/moves.ts:208 random(2,6); +1 when !willMove (gen4 :308-310)
SPITE_RANGE = (2, 5)            # data/mods/gen3/moves.ts:583 random(2,6)
BEFORE_MOVE = {'grudge': 100,   # data/moves.ts:7918
               'disable': 7,    # data/moves.ts:3703
               'imprison': 4,   # data/moves.ts:9516 (onFoeBeforeMovePriority)
               'taunt': 0}      # data/mods/gen3/moves.ts:632 undefined -> sim/battle.ts:970 `|| 0`
BITS = {'TORMENT': 1048576, 'IMPRISON': 2097152, 'GRUDGE': 4194304}   # docs/gen3/g07_volatile_bits.md 1.1, bits 20-22


def metadata(moves, category=None):
    category = category or CATEGORY
    rows = [None] + [dict(id=name, base_power=0, type=1, source_type='Normal', category=category.get(name, 'Physical'),
                          pp=5, accuracy=100, priority=0, flags={}) for name in moves[1:]]
    return {'vocabulary': dict(moves=list(moves), abilities=['_none'], items=['_none'], species=['_none', 'a'],
                               types=TYPES), 'moves': rows, 'type_chart': np.ones((17, 17)).tolist()}


def showdown_root():
    root = os.environ.get('POKEZERO_SHOWDOWN_ROOT')
    return Path(root) if root and (Path(root) / 'dist/sim/index.js').exists() else None


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class RowTests(unittest.TestCase):
    """Each member's cells and the module constants against the simulator literals above."""
    @classmethod
    def setUpClass(cls):
        from gpu_engine import restrictions
        cls.r = restrictions
        cls.t = restrictions.from_metadata(metadata(MOVES))

    def test_kind_rows(self):
        kind = np.asarray(self.t.kind)
        want = {'taunt': self.r.TAUNT, 'torment': self.r.TORMENT_MOVE, 'disable': self.r.DISABLE,
                'imprison': self.r.IMPRISON_MOVE, 'spite': self.r.SPITE, 'grudge': self.r.GRUDGE_MOVE}
        self.assertEqual(len(set(want.values()) | {self.r.NONE}), 7)
        for i, move in enumerate(MOVES):
            with self.subTest(move=move):
                self.assertEqual(int(kind[i]), want.get(move, self.r.NONE))
        self.assertEqual((kind.dtype, kind.shape), (np.int32, (len(MOVES),)))

    def test_status_canon_and_struggle_columns(self):
        """is_status follows the metadata category (Taunt keys on category Status, data/mods/gen4/moves.ts:1417,1424);
        every Hidden Power id shares one identity (sim/pokemon.ts:378-380, :1637-1646)."""
        status = np.asarray(self.t.is_status)
        for i, move in enumerate(MOVES):
            with self.subTest(move=move):
                self.assertEqual(bool(status[i]), CATEGORY.get(move) == 'Status')
        canon = np.asarray(self.t.canon).tolist()
        self.assertEqual(canon[HP], canon[HPFIRE])
        self.assertEqual(canon[HP], canon[HPGRASS])
        self.assertEqual(canon[HP], HP)
        others = [i for i in range(len(MOVES)) if i not in (HP, HPFIRE, HPGRASS)]
        self.assertEqual([canon[i] for i in others], others)
        self.assertEqual(int(self.t.struggle), STRUGGLE)

    def test_module_constants_equal_the_simulator(self):
        self.assertEqual(set(self.r.KINDS), set(BATCH_MOVES))
        self.assertEqual(self.r.TAUNT_DURATION, TAUNT_DURATION)
        self.assertEqual((self.r.TAUNT_RESIDUAL_ORDER, self.r.TAUNT_RESIDUAL_SUBORDER), TAUNT_RESIDUAL)
        self.assertEqual((self.r.DISABLE_MIN, self.r.DISABLE_MIN + self.r.DRAW_BOUND - 1), DISABLE_RANGE)
        self.assertEqual((self.r.SPITE_MIN, self.r.SPITE_MIN + self.r.DRAW_BOUND - 1), SPITE_RANGE)
        self.assertEqual(self.r.BEFORE_MOVE_PRIORITY, BEFORE_MOVE)
        self.assertEqual({k: getattr(self.r, k) for k in BITS}, BITS)
        # Baton Pass: copyVolatileFrom skips noCopy (sim/pokemon.ts:1272); Torment :19719, Imprison :9505 and Disable
        # :3671 are noCopy, Grudge and Taunt are not.
        self.assertEqual(self.r.BATON_COPY_BITS, BITS['GRUDGE'])
        self.assertEqual(self.r.BATON_COPY_LEAVES, ('taunt_counter',))

    def test_vocabulary_without_struggle_or_hidden_power(self):
        t = self.r.from_metadata(metadata(['_none', 'tackle', 'taunt']))
        self.assertEqual(int(t.struggle), -1)
        self.assertEqual(np.asarray(t.canon).tolist(), [0, 1, 2])

    def test_metadata_mismatch_raises(self):
        md = metadata(MOVES)
        md['moves'] = md['moves'][:-1]
        with self.assertRaises(ValueError):
            self.r.from_metadata(md)


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class IdentityTests(unittest.TestCase):
    def test_only_the_batch_cells_change(self):
        from gpu_engine import restrictions
        named = restrictions.from_metadata(metadata(MOVES))
        renamed = [mv if mv not in BATCH_MOVES else f'unknown{i}' for i, mv in enumerate(MOVES)]
        category = dict(CATEGORY, **{f'unknown{i}': 'Status' for i, mv in enumerate(MOVES) if mv in BATCH_MOVES})
        other = restrictions.from_metadata(metadata(renamed, category))
        members = {MOVES.index(mv) for mv in BATCH_MOVES}
        allowed = {'kind': members, 'is_status': set(), 'canon': set(), 'struggle': set()}
        self.assertEqual(set(named._fields), set(allowed))
        for field in named._fields:
            a, b = np.asarray(getattr(named, field)), np.asarray(getattr(other, field))
            self.assertEqual((a.shape, a.dtype), (b.shape, b.dtype), field)
            changed = set() if a.ndim == 0 and a == b else ({0} if a.ndim == 0 else
                                                             {int(i) for i in np.argwhere(a != b)[:, 0]})
            self.assertEqual(changed, allowed[field], field)
        self.assertFalse(np.asarray(other.kind).any())          # unknown names carry no kind


@unittest.skipUnless(HAS_JAX and shutil.which('node') and showdown_root(), 'requires JAX, node and a built Showdown')
class SimulatorDataTests(unittest.TestCase):
    """The literals against the pinned simulator's Gen 3 data (the oracle), not against constants in the code."""
    @classmethod
    def setUpClass(cls):
        from gpu_engine import restrictions, move_proof
        cls.r = restrictions
        cls.facts = move_proof.load_facts(shutil.which('node'), showdown_root())['moves']
        cls.moves = ['_none'] + sorted(cls.facts)
        cls.all = restrictions.from_metadata(metadata(cls.moves, {m: f['category'] for m, f in cls.facts.items()}))

    def test_literals_equal_the_simulator(self):
        for move, want in SIMULATOR.items():
            with self.subTest(move=move):
                f = self.facts[move]
                for key, value in want.items():
                    self.assertEqual(f[key], value, key)
                self.assertEqual(f['fns'], FNS[move])
                self.assertEqual(f['secondaries'], [])
                self.assertIsNone(f['damage'])

    def test_kind_rows_over_the_whole_move_list(self):
        kind = np.asarray(self.all.kind)
        named = {self.moves[i] for i in np.flatnonzero(kind)}
        self.assertEqual(named, set(BATCH_MOVES))

    def test_status_rows_over_the_whole_move_list(self):
        status = np.asarray(self.all.is_status)
        for i, move in enumerate(self.moves[1:], start=1):
            with self.subTest(move=move):
                self.assertEqual(bool(status[i]), self.facts[move]['category'] == 'Status')


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class BehaviourTests(unittest.TestCase):
    """The module's lane functions, one lane per case."""
    @classmethod
    def setUpClass(cls):
        import jax.numpy as j
        from gpu_engine import restrictions
        cls.j, cls.r = j, restrictions
        cls.t = restrictions.from_metadata(metadata(MOVES))

    def arr(self, values, dtype=None):
        return self.j.asarray(values, dtype or self.j.int32)

    def u32(self, values):
        return self.j.asarray(values, self.j.uint32)

    def tf(self, *values):
        return self.j.asarray(values, bool)

    def bools(self, rows):
        return self.j.asarray(rows, bool)

    def out(self, x):
        return np.asarray(x).tolist()

    SLOTS = [TACKLE, SWORDSDANCE, HPFIRE, TAUNT]

    # ------------------------------------------------------------------ request mask

    def test_mask_terms(self):
        """Lane 0 taunted: the Status slots (Swords Dance, Taunt) go (data/mods/gen4/moves.ts:1415-1421). Lane 1
        tormented after Tackle: Tackle goes (data/moves.ts:19731-19733). Lane 2 tormented after Struggle: nothing.
        Lane 3: the living foe imprisons with Hidden Power Grass and Swords Dance, so Swords Dance and the user's
        Hidden Power Fire go (one identity, sim/pokemon.ts:378-380; data/moves.ts:9509-9515). Lane 4: the same with a
        fainted imprisoner: nothing. Lane 5: tormented after Hidden Power Fire."""
        T, I = self.r.TORMENT, self.r.IMPRISON
        foe = [HPGRASS, SWORDSDANCE, 0, 0]
        got = self.r.mask_terms(
            self.t, self.arr([self.SLOTS] * 6), taunt_counter=self.arr([2, 0, 0, 0, 0, 0]),
            volatile=self.u32([0, T, T, 0, 0, T]), last_move=self.arr([0, TACKLE, STRUGGLE, 0, 0, HPFIRE]),
            foe_volatile=self.u32([0, 0, 0, I, I, 0]), foe_moves=self.arr([foe] * 6),
            foe_alive=self.tf(True, True, True, True, False, True))
        self.assertEqual(self.out(got.taunt)[0], [False, True, False, True])
        self.assertFalse(np.asarray(got.taunt)[1:].any())
        self.assertEqual(self.out(got.torment), [[False] * 4, [True, False, False, False], [False] * 4, [False] * 4,
                                                 [False] * 4, [False, False, True, False]])
        self.assertEqual(self.out(got.imprison), [[False] * 4, [False] * 4, [False] * 4, [False, True, True, False],
                                                  [False] * 4, [False] * 4])
        self.assertEqual(self.out(got.legal_private), [[True, False, True, False], [False, True, True, True],
                                                       [True] * 4, [True, False, False, True], [True] * 4,
                                                       [True, True, False, True]])

    def test_mask_ignores_empty_slots_and_struggle_in_imprison(self):
        """Imprison skips Struggle (data/moves.ts:9511); no term ever names an empty slot, and an empty slot is never
        legal or shown."""
        got = self.r.mask_terms(self.t, self.arr([[TACKLE, 0, 0, 0]]), taunt_counter=self.arr([2]),
                                volatile=self.u32([self.r.TORMENT]), last_move=self.arr([0]),
                                foe_volatile=self.u32([self.r.IMPRISON]), foe_moves=self.arr([[STRUGGLE, 0, 0, 0]]))
        for term in (got.taunt, got.torment, got.imprison):
            self.assertEqual(self.out(term), [[False] * 4])
        self.assertEqual(self.out(got.legal_private), [[True, False, False, False]])
        self.assertEqual(self.out(got.observed_request), [[True, False, False, False]])

    def test_private_and_observed_masks_have_distinct_names(self):
        """Reviewer M08 item 1: the two Imprison outputs must not be confusable; there is no single shared mask."""
        fields = self.r.MaskTerms._fields
        self.assertIn('legal_private', fields)
        self.assertIn('observed_request', fields)
        self.assertNotIn('allowed', fields)

    def test_imprison_private_legal_mask_versus_observed_request(self):
        """Imprison disables with disableMove(id, true) and sets maybeDisabled (data/moves.ts:9509-9515). For the last
        active the request shows a 'hidden' slot enabled (sim/pokemon.ts:1046-1048, :1116, isLastActive :1213-1220) and
        exposes maybeDisabled unless hard-locked (:1133-1147); the validator uses getMoves() without restrictData
        (sim/side.ts:629) and rejects the hidden move with a choice error (:741-756), or turns any choice into Struggle
        when no slot is left (:709-720).
        L0 singles, the living imprisoner knows Swords Dance and Hidden Power Grass: Swords Dance and Hidden Power Fire
        are illegal but shown, choosing either is rejected. L1 the imprisoner shares nothing: maybeDisabled is still set
        (:9514 runs unconditionally). L2 not the last active: the hidden slots show as disabled, no maybeDisabled.
        L3 hard-locked: no maybeDisabled. L4 every slot imprisoned: nothing legal, forced Struggle, the request still
        shows both moves, no choice error. L5 Taunt (visible, data/mods/gen4/moves.ts:1415-1421) with Tackle already
        out of the base mask: both masks agree. L6 a fainted imprisoner: nothing."""
        I, T, F = self.r.IMPRISON, True, False
        shared = [HPGRASS, SWORDSDANCE, 0, 0]
        got = self.r.mask_terms(
            self.t, self.arr([self.SLOTS] * 4 + [[SWORDSDANCE, HPFIRE, 0, 0]] + [self.SLOTS] * 2),
            taunt_counter=self.arr([0, 0, 0, 0, 0, 2, 0]), volatile=self.u32([0] * 7), last_move=self.arr([0] * 7),
            foe_volatile=self.u32([I, I, I, I, I, 0, I]),
            foe_moves=self.arr([shared, [THUNDERBOLT, 0, 0, 0], shared, shared, [SWORDSDANCE, HPGRASS, 0, 0],
                                [0] * 4, shared]),
            foe_alive=self.tf(T, T, T, T, T, T, F),
            base_usable=self.bools([[T] * 4] * 5 + [[F, T, T, T], [T] * 4]),
            last_active=self.tf(T, T, F, T, T, T, T), hard_locked=self.tf(F, F, F, T, F, F, F))
        self.assertEqual(self.out(got.legal_private), [
            [T, F, F, T], [T, T, T, T], [T, F, F, T], [T, F, F, T], [F, F, F, F], [F, F, T, F], [T, T, T, T]])
        observed = self.out(got.observed_request)
        self.assertEqual([observed[i] for i in (0, 1, 2, 4, 5, 6)], [
            [T, T, T, T], [T, T, T, T], [T, F, F, T], [T, T, F, F], [F, F, T, F], [T, T, T, T]])
        self.assertEqual(self.out(got.maybe_disabled), [T, T, F, F, T, F, F])
        self.assertEqual(self.out(got.rejected_choice), [
            [F, T, T, F], [F] * 4, [F] * 4, [F, T, T, F], [F] * 4, [F] * 4, [F] * 4])
        self.assertEqual(self.out(got.forced_struggle), [F, F, F, F, T, F, F])

    # ------------------------------------------------------------------ BeforeMove

    def test_before_move_blocks(self):
        """L0 Swords Dance and L1 Sleep Talk (the caller; Status) under Taunt fail (gen4 :1423-1428); L2 Tackle does not.
        L3 Tackle disabled fails (data/moves.ts:3703-3709). L4 Hidden Power Fire against a living imprisoner holding
        Hidden Power Grass fails (hasMove folds the type, sim/pokemon.ts:1637-1646). L5 Struggle passes all three
        (Taunt keys on Status; Imprison excludes it, :9518). L6 a fainted imprisoner blocks nothing. L7 Disable recorded
        'hiddenpower' blocks Hidden Power Fire (the id comparison of :3705). L8 Disable's id with its counter at 0
        (ended) blocks nothing."""
        I = self.r.IMPRISON
        got = self.r.before_move_block(
            self.t, self.arr([SWORDSDANCE, SLEEPTALK, TACKLE, TACKLE, HPFIRE, STRUGGLE, TACKLE, HPFIRE, TACKLE]),
            taunt_counter=self.arr([1, 1, 1, 0, 0, 1, 0, 0, 0]),
            disable_move=self.arr([0, 0, 0, TACKLE, 0, TACKLE, 0, HP, TACKLE]),
            disable_counter=self.arr([0, 0, 0, 2, 0, 2, 0, 1, 0]),
            foe_volatile=self.u32([0, 0, 0, 0, I, I, I, 0, 0]),
            foe_moves=self.arr([[0] * 4] * 4 + [[HPGRASS, 0, 0, 0], [STRUGGLE, TACKLE, 0, 0], [TACKLE, 0, 0, 0]]
                               + [[0] * 4] * 2),
            foe_alive=self.tf(True, True, True, True, True, True, False, True, True))
        self.assertEqual(self.out(got.taunt), [True, True, False, False, False, False, False, False, False])
        self.assertEqual(self.out(got.disable), [False, False, False, True, False, False, False, True, False])
        self.assertEqual(self.out(got.imprison), [False, False, False, False, True, False, False, False, False])
        self.assertEqual(self.out(got.blocked), [True, True, False, True, True, False, False, True, False])

    # ------------------------------------------------------------------ Taunt

    def test_taunt_start_and_failure(self):
        """Duration 2 (gen3 :627); an active Taunt fails (no onRestart); a miss changes nothing."""
        got = self.r.taunt_start(hit=self.tf(True, True, False), counter=self.arr([0, 1, 0]))
        self.assertEqual(self.out(got.value), [2, 1, 0])
        self.assertEqual(self.out(got.started), [True, False, False])
        self.assertEqual(self.out(got.failed), [False, True, False])

    def test_taunt_lasts_two_residuals(self):
        """Taunted in turn T: 2 -> 1 at T's residual, -> 0 (ended, silent) at T+1's (sim/battle.ts:530-537)."""
        counter, seen = self.arr([2]), []
        for _ in range(3):
            tick = self.r.taunt_tick(counter, eligible=self.tf(True))
            counter = tick.counter
            seen.append((int(counter[0]), bool(tick.ended[0])))
        self.assertEqual(seen, [(1, False), (0, True), (0, False)])
        held = self.r.taunt_tick(self.arr([2]), eligible=self.tf(False))
        self.assertEqual(self.out(held.counter), [2])

    # ------------------------------------------------------------------ Torment

    def test_torment_start_and_failure(self):
        T = self.r.TORMENT
        got = self.r.torment_start(self.u32([0, T, 0]), hit=self.tf(True, True, False))
        self.assertEqual(self.out(got.value), [T, T, 0])
        self.assertEqual(self.out(got.started), [True, False, False])
        self.assertEqual(self.out(got.failed), [False, True, False])

    # ------------------------------------------------------------------ Disable

    def test_disable_start(self):
        """L0 roll 0, target still to move: 2. L1 roll 3, target already moved: 3+2+1 = 6 (gen4 :308-310). L2 lastMove
        Swords Dance at 0 PP fails (:316-317). L3 no lastMove and L4 Struggle fail (base onTryHit :3661-3668). L5
        lastMove not in the slots fails (gen4 :325). L6 already disabled fails and keeps its state. L7 a miss does
        nothing. L8 lastMove Hidden Power matches the Hidden Power Fire slot, roll 1, will move: 3, and the recorded id is
        'hiddenpower'. L9 the FIRST Tackle slot has 0 PP: fails. L10 both Tackle slots are disabled
        (data/moves.ts:3710-3716)."""
        slots, pp = self.SLOTS, [10, 0, 5, 5]
        dup = [TACKLE, TACKLE, SWORDSDANCE, 0]
        none = [False] * 4
        got = self.r.disable_start(
            self.t, self.arr([0, 3, 0, 0, 0, 0, 0, 0, 1, 0, 0]),
            hit=self.tf(True, True, True, True, True, True, True, False, True, True, True),
            last_move=self.arr([TACKLE, TACKLE, SWORDSDANCE, 0, STRUGGLE, THUNDERBOLT, TACKLE, TACKLE, HP, TACKLE,
                                TACKLE]),
            move_ids=self.arr([slots] * 9 + [dup, dup]), pp=self.arr([pp] * 9 + [[0, 5, 5, 0], [5, 0, 5, 0]]),
            counter=self.arr([0, 0, 0, 0, 0, 0, 3, 0, 0, 0, 0]),
            disable_move=self.arr([0, 0, 0, 0, 0, 0, TACKLE, 0, 0, 0, 0]),
            will_move=self.tf(True, False, True, True, True, True, True, True, True, True, True))
        self.assertEqual(self.out(got.succeeded),
                         [True, True, False, False, False, False, False, False, True, False, True])
        self.assertEqual(self.out(got.failed), [False, False, True, True, True, True, True, False, False, True, False])
        self.assertEqual(self.out(got.counter), [2, 6, 0, 0, 0, 0, 3, 0, 3, 0, 2])
        self.assertEqual(self.out(got.move), [TACKLE, TACKLE, 0, 0, 0, 0, TACKLE, 0, HP, 0, TACKLE])
        self.assertEqual(self.out(got.disabled), [
            [True, False, False, False], [True, False, False, False], none, none, none, none,
            [True, False, False, False], none, [False, False, True, False], none, [True, True, False, False]])

    def test_disable_draw_consumed_versus_succeeded(self):
        """Reviewer M08 item 3. addVolatile (sim/pokemon.ts:2006-2035) returns on an existing volatile (:2006-2007)
        BEFORE durationCallback draws random(2,6) (:2029-2030, gen3 :207-209), and onStart (:2032) fails only after the
        draw. onTryHit (base :3661-3668) runs before addVolatile. So: L0 success: drawn. L1 first slot at 0 PP: drawn,
        not started. L2 no slot with lastMove: drawn, not started. L3 no lastMove (TryHit): no draw. L4 Struggle
        (TryHit): no draw. L5 Disable already active: no draw. L6 a miss: no draw."""
        got = self.r.disable_start(
            self.t, self.arr([2] * 7), hit=self.tf(True, True, True, True, True, True, False),
            last_move=self.arr([TACKLE, SWORDSDANCE, THUNDERBOLT, 0, STRUGGLE, TACKLE, TACKLE]),
            move_ids=self.arr([self.SLOTS] * 7), pp=self.arr([[10, 0, 5, 5]] * 7),
            counter=self.arr([0, 0, 0, 0, 0, 4, 0]), disable_move=self.arr([0, 0, 0, 0, 0, SWORDSDANCE, 0]),
            will_move=self.tf(*([True] * 7)))
        self.assertEqual(self.out(got.draw_consumed), [True, True, True, False, False, False, False])
        self.assertEqual(self.out(got.succeeded), [True, False, False, False, False, False, False])
        self.assertEqual(self.out(got.failed), [False, True, True, True, True, True, False])
        self.assertEqual(self.out(got.counter), [4, 0, 0, 0, 0, 4, 0])
        self.assertEqual(self.out(got.move), [TACKLE, 0, 0, 0, 0, SWORDSDANCE, 0])

    def test_disable_duration_range(self):
        """random(2,6) gives 2..5 (gen3 :208); +1 makes 3..6 when the target will not move again."""
        hit = self.tf(*([True] * 8))
        got = self.r.disable_start(
            self.t, self.arr([0, 1, 2, 3] * 2), hit=hit, last_move=self.arr([TACKLE] * 8),
            move_ids=self.arr([self.SLOTS] * 8), pp=self.arr([[10] * 4] * 8), counter=self.arr([0] * 8),
            disable_move=self.arr([0] * 8), will_move=self.tf(*([True] * 4 + [False] * 4)))
        self.assertEqual(self.out(got.counter), [2, 3, 4, 5, 3, 4, 5, 6])

    def test_disable_tick_ends_and_clears_the_id(self):
        counter, move, seen = self.arr([2]), self.arr([TACKLE]), []
        for _ in range(3):
            tick = self.r.disable_tick(counter, move, eligible=self.tf(True))
            counter, move = tick.counter, tick.move
            mask = self.r.disable_mask(self.t, self.arr([self.SLOTS]), disable_move=move, counter=counter)
            seen.append((int(counter[0]), int(move[0]), self.out(mask)[0], bool(tick.ended[0])))
        self.assertEqual(seen, [(1, TACKLE, [True, False, False, False], False), (0, 0, [False] * 4, True),
                                (0, 0, [False] * 4, False)])

    def test_disable_mask_by_recorded_id(self):
        """onDisableMove disables every current slot with the recorded id at each request (base :3710-3716,
        sim/battle.ts:1719-1732). L0 Tackle moved to slot 1; L1 the new set lacks it; L2 Disable is not active; L3
        'hiddenpower' covers Hidden Power Grass."""
        none = [False] * 4
        got = self.r.disable_mask(
            self.t, self.arr([[SWORDSDANCE, TACKLE, 0, 0], [THUNDERBOLT, SWORDSDANCE, 0, 0], [TACKLE, 0, 0, 0],
                              [HPGRASS, 0, 0, 0]]),
            disable_move=self.arr([TACKLE, TACKLE, TACKLE, HP]), counter=self.arr([2, 2, 0, 3]))
        self.assertEqual(self.out(got), [[False, True, False, False], none, none, [True, False, False, False]])

    def test_disabled_identity_outlives_every_slot_through_double_transform(self):
        """Reviewer M08 item 3, reachable in Gen 3: Transform replaces moveSlots and keeps volatiles (sim/pokemon.ts:
        1326-1347), and a transformed user may Transform again (only gen >= 5 refuses, :1295). Disabled on Tackle, the
        holder Transforms into a foe without Tackle (no slot holds it), then into a replacement foe that knows Tackle:
        Showdown disables Tackle again (base :3710-3716) and its BeforeMove still blocks it (:3705). The `disabled`
        mask after step 1 is all False, so only the carried id gives step 2."""
        d = self.r.disable_start(self.t, self.arr([1]), hit=self.tf(True), last_move=self.arr([TACKLE]),
                                 move_ids=self.arr([self.SLOTS]), pp=self.arr([[10] * 4]), counter=self.arr([0]),
                                 disable_move=self.arr([0]), will_move=self.tf(True))
        self.assertEqual((self.out(d.counter), self.out(d.move)), ([3], [TACKLE]))
        step1 = self.r.disable_mask(self.t, self.arr([[THUNDERBOLT, SWORDSDANCE, 0, 0]]), disable_move=d.move,
                                    counter=d.counter)
        self.assertEqual(self.out(step1), [[False] * 4])
        step2 = self.r.disable_mask(self.t, self.arr([[SWORDSDANCE, TACKLE, 0, 0]]), disable_move=d.move,
                                    counter=d.counter)
        self.assertEqual(self.out(step2), [[False, True, False, False]])
        block = self.r.before_move_block(self.t, self.arr([TACKLE]), taunt_counter=self.arr([0]),
                                         disable_move=d.move, disable_counter=d.counter, foe_volatile=self.u32([0]),
                                         foe_moves=self.arr([[0] * 4]))
        self.assertEqual(self.out(block.disable), [True])

    # ------------------------------------------------------------------ Imprison

    def test_imprison_start(self):
        """gen4 onTryHit (:690-697): L0 shares Swords Dance -> starts; L1 shares nothing -> fails; L2 Hidden Power of
        different types is shared; L3 already imprisoning fails; L4 no living foe fails; L5 not executed."""
        I = self.r.IMPRISON
        user = [TACKLE, SWORDSDANCE, HPFIRE, IMPRISON]
        got = self.r.imprison_start(
            self.t, self.u32([0, 0, 0, I, 0, 0]), acts=self.tf(True, True, True, True, True, False),
            user_moves=self.arr([user] * 6),
            foe_moves=self.arr([[THUNDERBOLT, SWORDSDANCE, 0, 0], [THUNDERBOLT, SLEEPTALK, 0, 0], [HPGRASS, 0, 0, 0],
                                [SWORDSDANCE, 0, 0, 0], [SWORDSDANCE, 0, 0, 0], [SWORDSDANCE, 0, 0, 0]]),
            foe_alive=self.tf(True, True, True, True, False, True))
        self.assertEqual(self.out(got.started), [True, False, True, False, False, False])
        self.assertEqual(self.out(got.failed), [False, True, False, True, True, False])
        self.assertEqual(self.out(got.value), [I, 0, I, I, 0, 0])

    # ------------------------------------------------------------------ Spite

    def test_spite(self):
        """gen3 :582-589 with deductPP (sim/pokemon.ts:909-923). L0 roll 0: 2 off the FIRST Tackle slot (the second
        keeps 8). L1 roll 3: 5. L2 Swords Dance at 3 PP, roll 3: 3 removed but the message reports the roll, 5
        (gen3 :585 prints `roll`). L3 lastMove Hidden Power, slot at 0 PP: fails. L4 no lastMove and L5 Struggle (no
        slot) fail. L6 a miss does nothing. random(2,6) runs at :583 before the lastMove / deductPP test at :584, so the
        draw is consumed in L0-L5 and only the miss (no onHit) keeps it."""
        slots, pp = [TACKLE, SWORDSDANCE, HPFIRE, TACKLE], [10, 3, 0, 8]
        got = self.r.spite(self.t, self.arr([0, 3, 3, 0, 0, 0, 0]),
                           hit=self.tf(True, True, True, True, True, True, False),
                           last_move=self.arr([TACKLE, TACKLE, SWORDSDANCE, HP, 0, STRUGGLE, TACKLE]),
                           move_ids=self.arr([slots] * 7), pp=self.arr([pp] * 7))
        self.assertEqual(self.out(got.pp), [[8, 3, 0, 8], [5, 3, 0, 8], [10, 0, 0, 8], pp, pp, pp, pp])
        self.assertEqual(self.out(got.pp_removed), [2, 5, 3, 0, 0, 0, 0])
        self.assertEqual(self.out(got.reported), [2, 5, 5, 0, 0, 0, 0])
        self.assertEqual(self.out(got.draw_consumed), [True, True, True, True, True, True, False])
        self.assertEqual(self.out(got.succeeded), [True, True, True, False, False, False, False])
        self.assertEqual(self.out(got.failed), [False, False, False, True, True, True, False])

    # ------------------------------------------------------------------ Grudge

    def test_grudge_start_and_clear(self):
        G, T = self.r.GRUDGE, self.r.TORMENT
        got = self.r.grudge_start(self.u32([0, G]), acts=self.tf(True, False))
        self.assertEqual(self.out(got.value), [G, G])
        self.assertEqual(self.out(got.started), [True, False])
        self.assertFalse(np.asarray(got.failed).any())
        cleared = self.r.grudge_clear(self.u32([G | T, G]), attempt=self.tf(True, False))
        self.assertEqual(self.out(cleared), [T, G])

    def test_grudge_faint_cause_literals(self):
        """The cause codes are distinct and only the two Move-by-a-living-foe causes trigger (data/moves.ts:7905-7906)."""
        codes = [self.r.FAINT_OTHER, self.r.FAINT_DIRECT_MOVE, self.r.FAINT_PURSUIT_INTERCEPT,
                 self.r.FAINT_FUTURE_ATTACK, self.r.FAINT_RESIDUAL, self.r.FAINT_SELF]
        self.assertEqual(len(set(codes)), 6)
        self.assertEqual(set(self.r.GRUDGE_CAUSES), {self.r.FAINT_DIRECT_MOVE, self.r.FAINT_PURSUIT_INTERCEPT})

    def test_grudge_on_faint_per_event(self):
        """data/moves.ts:7904-7917, evaluated per faint event with the actual cause (sim/battle.ts:2609-2615).
        L0 a direct move by a living source: every source slot with its lastMove id goes to 0. L1 the Pursuit intercept
        of the switching holder triggers the same way (the fixture has no Pursuit id; the hook keys only on the source's
        lastMove id, here Thunderbolt). Nothing when: L2 the source is at 0 HP when the faint is processed (Explosion,
        `!source?.hp`, :7905); L3 residual; L4 future attack (flags.futuremove, :7906); L5 a self KO; L6 another
        non-Move effect (Destiny Bond's source.faint(), :3511, has no effect); L7 no Grudge; L8 the source has no
        lastMove; L10 the lastMove is in no slot (Struggle). L9 Hidden Power matches the Hidden Power Fire slot."""
        r, G = self.r, self.r.GRUDGE
        slots, pp = [TACKLE, SWORDSDANCE, TACKLE, HPFIRE], [10, 5, 7, 4]
        pursuer, pursuer_pp = [THUNDERBOLT, TACKLE, 0, 0], [6, 9, 0, 0]
        got = r.grudge_on_faint(
            self.t, holder_volatile=self.u32([G, G, G, G, G, G, G, 0, G, G, G]),
            cause=self.arr([r.FAINT_DIRECT_MOVE, r.FAINT_PURSUIT_INTERCEPT, r.FAINT_DIRECT_MOVE, r.FAINT_RESIDUAL,
                            r.FAINT_FUTURE_ATTACK, r.FAINT_SELF, r.FAINT_OTHER, r.FAINT_DIRECT_MOVE,
                            r.FAINT_DIRECT_MOVE, r.FAINT_DIRECT_MOVE, r.FAINT_DIRECT_MOVE]),
            source_hp=self.arr([50, 50, 0, 50, 50, 50, 50, 50, 50, 50, 50]),
            source_last_move=self.arr([TACKLE, THUNDERBOLT, TACKLE, TACKLE, TACKLE, TACKLE, TACKLE, TACKLE, 0, HP,
                                       STRUGGLE]),
            source_moves=self.arr([slots, pursuer] + [slots] * 9),
            source_pp=self.arr([pp, pursuer_pp] + [pp] * 9))
        self.assertEqual(self.out(got.pp), [[0, 5, 0, 4], [0, 9, 0, 0], pp, pp, pp, pp, pp, pp, pp, [10, 5, 7, 0], pp])
        self.assertEqual(self.out(got.activated),
                         [True, True, False, False, False, False, False, False, False, True, False])

    def test_grudge_pp_loss_survives_the_source_fainting_later(self):
        """The PP written at the holder's faint is final: a later faint of the source (e.g. residual damage) runs no
        Grudge hook of its own and nothing restores moveSlot.pp (data/moves.ts:7910-7912 is the only writer here)."""
        r, G = self.r, self.r.GRUDGE
        first = r.grudge_on_faint(self.t, holder_volatile=self.u32([G]), cause=self.arr([r.FAINT_DIRECT_MOVE]),
                                  source_hp=self.arr([20]), source_last_move=self.arr([TACKLE]),
                                  source_moves=self.arr([[TACKLE, SWORDSDANCE, 0, 0]]),
                                  source_pp=self.arr([[12, 5, 0, 0]]))
        self.assertEqual(self.out(first.pp), [[0, 5, 0, 0]])
        # The source later faints to residual damage; the source holds no Grudge, so its faint cannot change PP.
        later = r.grudge_on_faint(self.t, holder_volatile=self.u32([0]), cause=self.arr([r.FAINT_RESIDUAL]),
                                  source_hp=self.arr([0]), source_last_move=self.arr([TACKLE]),
                                  source_moves=self.arr([[TACKLE, SWORDSDANCE, 0, 0]]), source_pp=first.pp)
        self.assertEqual(self.out(later.pp), [[0, 5, 0, 0]])
        self.assertEqual(self.out(later.activated), [False])

    # ------------------------------------------------------------------ shapes

    def test_jit_and_both_sides_shape(self):
        """usable_moves works on [B,2,4]: side 0 is taunted, side 1 imprisoned by side 0 (the foe is the other side)."""
        import jax
        I = self.r.IMPRISON
        moves = self.arr([[[TACKLE, SWORDSDANCE, 0, 0], [SWORDSDANCE, THUNDERBOLT, 0, 0]]])
        volatile = self.u32([[I, 0]])
        fn = jax.jit(lambda mv, tc, v, lm, alive: self.r.mask_terms(
            self.t, mv, taunt_counter=tc, volatile=v, last_move=lm, foe_volatile=v[:, ::-1], foe_moves=mv[:, ::-1],
            foe_alive=alive[:, ::-1]).legal_private)
        got = fn(moves, self.arr([[2, 0]]), volatile, self.arr([[0, 0]]), self.tf(True, True)[None])
        self.assertEqual(got.shape, (1, 2, 4))
        # Empty slots are never legal (base_usable & present).
        self.assertEqual(self.out(got), [[[True, False, False, False], [False, True, False, False]]])


if __name__ == '__main__':
    unittest.main()
