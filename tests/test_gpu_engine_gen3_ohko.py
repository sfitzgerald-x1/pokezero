"""Gen 3 batch M02-mod: the OHKO module gpu_engine/ohko.py (Fissure, Guillotine, Horn Drill, Sheer Cold; Sturdy).

Module only: nothing here runs the step (the wire batch connects the module to gpu_engine/transition.py).

Four kinds of check:
- rows: each member's cells against the simulator's numbers, written here as literals with their source lines;
- identity: with the members named, the table equals the one where their slots hold unknown names, except the
  members' own cells;
- simulator data (needs node and a built Showdown): the literals and rows against gpu_engine/move_proof.load_facts,
  and the OHKO row over the whole Gen 3 move list;
- behaviour: the accuracy law (30 + level difference, failure on a higher-level target, no stages or accuracy
  modifiers), Sturdy's block, damage equal to the target's current HP, no critical hit.
"""
import importlib.util
import os
from pathlib import Path
import shutil
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
HAS_JAX = bool(importlib.util.find_spec('jax'))
BATCH_MOVES = ('fissure', 'guillotine', 'horndrill', 'sheercold')
BATCH_ABILITIES = ('sturdy',)
OTHER_MOVES = ('tackle', 'seismictoss', 'sonicboom', 'splash', 'thunderwave', 'earthquake')
OTHER_ABILITIES = ('levitate', 'wonderguard', 'hustle', 'compoundeyes', 'sandveil', 'rockhead')
TYPES = ['_none', 'normal', 'fire', 'water', 'electric', 'grass', 'ice', 'fighting', 'poison', 'ground', 'flying',
         'psychic', 'bug', 'rock', 'ghost', 'dragon', 'dark', 'steel']
MOVES = ['_none', *OTHER_MOVES, *BATCH_MOVES]
ABILITIES = ['_none', *OTHER_ABILITIES, *BATCH_ABILITIES]

# The simulator's Gen 3 view of each move member (Dex.forGen(3): the gen3 mod entry over the inherited ones).
SIMULATOR = {
    # data/moves.ts:5519-5534 (accuracy 30 :5521, basePower 0 :5522, ohko true :5528); no gen3-gen8 mod entry.
    'fissure': dict(ohko=True, accuracy=30, basePower=0, type='Ground', target='normal', pp=5),
    # data/moves.ts:8007-8022 (accuracy 30 :8009, ohko true :8016); no gen3-gen8 mod entry.
    'guillotine': dict(ohko=True, accuracy=30, basePower=0, type='Normal', target='normal', pp=5),
    # data/moves.ts:8985-9000 (accuracy 30 :8987, ohko true :8994); no gen3-gen8 mod entry.
    'horndrill': dict(ohko=True, accuracy=30, basePower=0, type='Normal', target='normal', pp=5),
    # data/moves.ts:16202-16217 (accuracy 30 :16204, ohko 'Ice' :16211); data/mods/gen6/moves.ts:109-112 ohko true
    # (inherited by Gen 3: no Ice-type immunity). load_facts reports `!!m.ohko`, so True either way.
    'sheercold': dict(ohko=True, accuracy=30, basePower=0, type='Ice', target='normal', pp=5),
}
# data/mods/gen3/scripts.ts:370: `accuracy = 30`; :372 `accuracy += (pokemon.level - target.level)`.
BASE_ACCURACY = 30
# Sturdy's Gen 3 handlers: data/abilities.ts:4684 onTryHit; data/mods/gen4/abilities.ts:495 onDamage: undefined.
STURDY_HANDLERS = ('onTryHit',)


def metadata(moves, abilities):
    rows = [None] + [dict(id=name, base_power=0, type=1, source_type='Normal', category='Physical', pp=5, accuracy=30,
                          priority=0, flags={'protect': 1}) for name in moves[1:]]
    return {'vocabulary': dict(moves=list(moves), abilities=list(abilities), items=['_none', 'leftovers'],
                               species=['_none', 'a'], types=TYPES), 'moves': rows,
            'type_chart': np.ones((17, 17)).tolist()}


def showdown_root():
    root = os.environ.get('POKEZERO_SHOWDOWN_ROOT')
    return Path(root) if root and (Path(root) / 'dist/sim/index.js').exists() else None


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class RowTests(unittest.TestCase):
    """Each member's cells against the simulator literals above."""
    @classmethod
    def setUpClass(cls):
        from gpu_engine import ohko
        cls.ohko = ohko
        cls.t = ohko.from_metadata(metadata(MOVES, ABILITIES))

    def test_ohko_rows(self):
        row = np.asarray(self.t.ohko)
        for move in MOVES:
            with self.subTest(move=move):
                want = SIMULATOR[move]['ohko'] if move in SIMULATOR else False
                self.assertEqual(bool(row[MOVES.index(move)]), want)
        self.assertEqual(row.dtype, np.bool_)
        self.assertEqual(row.shape, (len(MOVES),))

    def test_sturdy_row(self):
        row = np.asarray(self.t.sturdy)
        self.assertEqual(row.tolist(), [a == 'sturdy' for a in ABILITIES])
        self.assertEqual(row.dtype, np.bool_)

    def test_module_constants_equal_the_simulator(self):
        self.assertEqual(self.ohko.BASE_ACCURACY, BASE_ACCURACY)
        self.assertEqual(set(self.ohko.OHKO_MOVES), set(BATCH_MOVES))
        self.assertEqual(self.ohko.STURDY, 'sturdy')
        for move in BATCH_MOVES:
            # The constant 30 equals each member's own accuracy (scripts.ts:370 ignores move.accuracy anyway).
            self.assertEqual(SIMULATOR[move]['accuracy'], BASE_ACCURACY, move)


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class IdentityTests(unittest.TestCase):
    def test_only_the_batch_cells_change(self):
        from gpu_engine import ohko
        named = ohko.from_metadata(metadata(MOVES, ABILITIES))
        renamed_moves = [m if m not in BATCH_MOVES else f'unknown{i}' for i, m in enumerate(MOVES)]
        renamed_abilities = [a if a not in BATCH_ABILITIES else f'unknown{i}' for i, a in enumerate(ABILITIES)]
        other = ohko.from_metadata(metadata(renamed_moves, renamed_abilities))
        allowed = {'ohko': {MOVES.index(m) for m in BATCH_MOVES},
                   'sturdy': {ABILITIES.index(a) for a in BATCH_ABILITIES}}
        self.assertEqual(set(named._fields), set(allowed))
        for field in named._fields:
            a, b = np.asarray(getattr(named, field)), np.asarray(getattr(other, field))
            self.assertEqual((a.shape, a.dtype), (b.shape, b.dtype), field)
            rows = {int(i) for i in np.argwhere(a != b)[:, 0]}
            self.assertEqual(rows, allowed[field], field)
            self.assertFalse(b.any(), field)                        # unknown names carry no OHKO or Sturdy cell


@unittest.skipUnless(HAS_JAX and shutil.which('node') and showdown_root(), 'requires JAX, node and a built Showdown')
class SimulatorDataTests(unittest.TestCase):
    """The rows against the pinned simulator's Gen 3 data (the oracle), not against constants in the code."""
    @classmethod
    def setUpClass(cls):
        from gpu_engine import move_proof, ohko
        facts = move_proof.load_facts(shutil.which('node'), showdown_root())
        cls.facts, cls.abilities = facts['moves'], facts['abilities']
        cls.moves = ['_none'] + sorted(cls.facts)
        cls.ability_ids = ['_none'] + sorted(cls.abilities)
        cls.all = ohko.from_metadata(metadata(cls.moves, cls.ability_ids))

    def test_literals_equal_the_simulator(self):
        for move, want in SIMULATOR.items():
            with self.subTest(move=move):
                f = self.facts[move]
                for key, value in want.items():
                    self.assertEqual(f[key], value, key)
                self.assertEqual(f['fns']['move'], [])               # no handler beyond the plain ohko field

    def test_every_ohko_row_matches_the_simulator(self):
        """Over the whole Gen 3 move list the OHKO row is set exactly for the simulator's ohko moves."""
        row = np.asarray(self.all.ohko)
        for i, move in enumerate(self.moves[1:], start=1):
            with self.subTest(move=move):
                self.assertEqual(bool(row[i]), bool(self.facts[move]['ohko']))
        self.assertEqual({m for m, f in self.facts.items() if f['ohko']}, set(BATCH_MOVES))

    def test_sturdy_gen3_handlers(self):
        """Gen 3 Sturdy has the OHKO TryHit only: the gen4 mod removes the full-HP onDamage."""
        handlers = self.abilities['sturdy']['handlers']
        # load_facts keeps every defined `on*` key; the inherited onDamagePriority (data/abilities.ts:4690) is a
        # number, not a handler, so only keys that are not plain numbers are compared.
        functions = tuple(sorted(k for k, v in handlers.items() if not v.lstrip('-').isdigit()))
        self.assertEqual(functions, STURDY_HANDLERS)
        self.assertNotIn('onDamage', handlers)
        self.assertIn('ohko', handlers['onTryHit'])
        self.assertEqual(np.asarray(self.all.sturdy).tolist(), [a == 'sturdy' for a in self.ability_ids])


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class BehaviourTests(unittest.TestCase):
    """The module's lane functions, one lane per case."""
    @classmethod
    def setUpClass(cls):
        import jax.numpy as j
        from gpu_engine import mechanics, ohko
        cls.j, cls.m, cls.ohko = j, mechanics, ohko
        cls.t = ohko.from_metadata(metadata(MOVES, ABILITIES))

    def mv(self, *names):
        return self.j.asarray([MOVES.index(n) for n in names], self.j.int32)

    def ab(self, *names):
        return self.j.asarray([ABILITIES.index(n) for n in names], self.j.int32)

    def arr(self, values, dtype=None):
        return self.j.asarray(values, dtype or self.j.int32)

    def test_accuracy_count_is_30_plus_level_difference(self):
        # data/mods/gen3/scripts.ts:370-372
        got = np.asarray(self.ohko.accuracy_count(self.arr([50, 55, 100, 100, 71]), self.arr([50, 50, 30, 31, 70])))
        self.assertEqual(got.tolist(), [30, 35, 100, 99, 31])

    def test_roll_boundary_at_equal_and_higher_level(self):
        """randomChance(acc, 100) is random(100) < acc (sim/prng.ts:115-117): roll acc-1 hits, roll acc misses."""
        n = 6
        out = self.ohko.accuracy(self.t, self.mv(*['horndrill'] * n), self.arr([50, 50, 55, 55, 100, 100]),
                                 self.arr([50, 50, 50, 50, 30, 30]), self.arr([29, 30, 34, 35, 99, 0]),
                                 ordinary_hit=self.arr([True] * n, bool))
        self.assertEqual(np.asarray(out.hit).tolist(), [True, False, True, False, True, True])
        self.assertFalse(np.asarray(out.level_fail).any())

    def test_lower_level_user_fails_whatever_the_roll(self):
        """User level below the target's: -immune|[ohko] before the roll and before the Accuracy event
        (scripts.ts:371-375), so neither roll 0 nor a sure hit (Lock-On) helps."""
        out = self.ohko.accuracy(self.t, self.mv('fissure', 'guillotine', 'sheercold', 'horndrill'),
                                 self.arr([49, 49, 1, 49]), self.arr([50, 50, 100, 50]), self.arr([0, 0, 0, 0]),
                                 ordinary_hit=self.arr([True] * 4, bool),
                                 sure_hit=self.arr([False, True, True, False], bool))
        self.assertEqual(np.asarray(out.hit).tolist(), [False] * 4)
        self.assertEqual(np.asarray(out.level_fail).tolist(), [True] * 4)

    def test_sure_hit_skips_the_roll_only_when_the_level_check_passes(self):
        out = self.ohko.accuracy(self.t, self.mv('fissure', 'fissure'), self.arr([50, 50]), self.arr([50, 50]),
                                 self.arr([99, 99]), ordinary_hit=self.arr([False, False], bool),
                                 sure_hit=self.arr([True, False], bool))
        self.assertEqual(np.asarray(out.hit).tolist(), [True, False])

    def test_semi_invulnerable_lower_level_locked_on_hits(self):
        """The reviewer's counterexample (gen3/scripts.ts:369): against a semi-invulnerable target the OHKO level gate
        and the 30 + level accuracy are skipped entirely, and Lock-On's onSourceAccuracy returns true
        (data/moves.ts:10424-10426), so a level-40 user locked onto a level-60 Fly/Dig target hits on the worst roll.
        Without the lock the same lane is not hit (the Invulnerability event returned false at :322-327, since no OHKO
        move is in a hit-through list, data/moves.ts:5926, :3617) and is neither a level failure nor a roll miss.
        The non-semi-invulnerable control lane is a level failure as before."""
        out = self.ohko.accuracy(
            self.t, self.mv('fissure', 'fissure', 'fissure', 'horndrill', 'sheercold', 'tackle'),
            self.arr([40, 40, 40, 50, 70, 40]), self.arr([60, 60, 60, 50, 50, 60]), self.arr([99, 99, 99, 99, 0, 99]),
            ordinary_hit=self.arr([False, False, False, False, True, True], bool),
            sure_hit=self.arr([True, False, True, True, False, False], bool),
            semi_invulnerable=self.arr([True, True, False, True, True, True], bool))
        self.assertEqual(np.asarray(out.hit).tolist(), [True, False, False, True, False, True])
        self.assertEqual(np.asarray(out.level_fail).tolist(), [False, False, True, False, False, False])
        self.assertEqual(np.asarray(out.miss).tolist(), [False] * 6)
        self.assertEqual(np.asarray(out.roll_used).tolist(), [False] * 6)

    def test_default_semi_invulnerable_reproduces_the_two_output_interface(self):
        """W02 calls accuracy(...) without `semi_invulnerable`: omitted and explicit False give the same `hit` and
        `level_fail` literals as the boundary and level tests above (30 + level difference, roll < accuracy)."""
        args = (self.t, self.mv('horndrill', 'horndrill', 'fissure', 'guillotine', 'tackle'),
                self.arr([50, 50, 49, 50, 1]), self.arr([50, 50, 50, 50, 100]), self.arr([29, 30, 0, 99, 99]))
        kw = dict(ordinary_hit=self.arr([True, True, True, False, True], bool),
                  sure_hit=self.arr([False, False, True, True, False], bool))
        omitted = self.ohko.accuracy(*args, **kw)
        explicit = self.ohko.accuracy(*args, **kw, semi_invulnerable=self.arr([False] * 5, bool))
        for out in (omitted, explicit):
            self.assertEqual(np.asarray(out.hit).tolist(), [True, False, False, True, True])
            self.assertEqual(np.asarray(out.level_fail).tolist(), [False, False, True, False, False])
        self.assertEqual(self.ohko.OhkoAccuracy._fields[:2], ('hit', 'level_fail'))

    def test_level_failure_and_accuracy_miss_are_separate_outputs(self):
        """-immune|[ohko] returns before the Accuracy event and the roll (scripts.ts:371-375); -miss follows a drawn
        roll that is not below the accuracy (:386, :402-408); a sure hit draws nothing (:386 `accuracy !== true`)."""
        out = self.ohko.accuracy(self.t, self.mv('horndrill', 'horndrill', 'horndrill', 'horndrill', 'tackle'),
                                 self.arr([49, 50, 50, 50, 50]), self.arr([50, 50, 50, 50, 50]),
                                 self.arr([0, 30, 29, 99, 99]), ordinary_hit=self.arr([True, True, True, True, False], bool),
                                 sure_hit=self.arr([False, False, False, True, False], bool))
        self.assertEqual(np.asarray(out.hit).tolist(), [False, False, True, True, False])
        self.assertEqual(np.asarray(out.level_fail).tolist(), [True, False, False, False, False])
        self.assertEqual(np.asarray(out.miss).tolist(), [False, True, False, False, False])
        self.assertEqual(np.asarray(out.roll_used).tolist(), [False, True, True, False, False])

    def test_stages_and_accuracy_modifiers_do_not_apply(self):
        """The step's ordinary result (accuracy/evasion stages, Hustle, Compound Eyes, Sand Veil) is ignored on
        OHKO rows: accuracy is reset to 30 after the stages and ModifyAccuracy is skipped (scripts.ts:368-380)."""
        j, m = self.j, self.m
        # Ordinary result of a 30% move at +6 accuracy / -6 evasion with Compound Eyes: a roll of 80 hits.
        boosted = m.accuracy_hit(j.asarray([30, 30]), j.asarray([6, 6]), j.asarray([-6, -6]), j.asarray([80, 80]),
                                 compound_eyes=j.asarray([True, True]))
        self.assertTrue(np.asarray(boosted).all())
        # Same lanes at -6 accuracy / +6 evasion with Hustle and Sand Veil: a roll of 20 misses.
        lowered = m.accuracy_hit(j.asarray([30, 30]), j.asarray([-6, -6]), j.asarray([6, 6]), j.asarray([20, 20]),
                                 hustle=j.asarray([True, True]), sand_veil=j.asarray([True, True]))
        self.assertFalse(np.asarray(lowered).any())
        hi = self.ohko.accuracy(self.t, self.mv('guillotine', 'tackle'), self.arr([50, 50]), self.arr([50, 50]),
                                self.arr([80, 80]), ordinary_hit=boosted)
        lo = self.ohko.accuracy(self.t, self.mv('guillotine', 'tackle'), self.arr([50, 50]), self.arr([50, 50]),
                                self.arr([20, 20]), ordinary_hit=lowered)
        self.assertEqual(np.asarray(hi.hit).tolist(), [False, True])  # OHKO: 80 >= 30 misses; Tackle keeps its hit
        self.assertEqual(np.asarray(lo.hit).tolist(), [True, False])  # OHKO: 20 < 30 hits; Tackle keeps its miss

    def test_ordinary_moves_pass_through(self):
        out = self.ohko.accuracy(self.t, self.mv('tackle', 'seismictoss', 'earthquake', 'splash'),
                                 self.arr([1, 1, 100, 1]), self.arr([100, 100, 1, 100]), self.arr([99, 0, 50, 99]),
                                 ordinary_hit=self.arr([True, False, True, False], bool),
                                 sure_hit=self.arr([False, True, False, True], bool))
        self.assertEqual(np.asarray(out.hit).tolist(), [True, False, True, False])
        self.assertFalse(np.asarray(out.level_fail).any())          # the level rule is OHKO-only

    def test_sturdy_blocks_ohko_only(self):
        """data/abilities.ts:4684-4689: Sturdy returns null from TryHit for an OHKO move; no other move is blocked
        (the Gen 3 view has no full-HP onDamage, data/mods/gen4/abilities.ts:495)."""
        moves = self.mv('fissure', 'guillotine', 'horndrill', 'sheercold', 'tackle', 'seismictoss', 'fissure',
                        'sheercold')
        abilities = self.ab('sturdy', 'sturdy', 'sturdy', 'sturdy', 'sturdy', 'sturdy', '_none', 'levitate')
        got = np.asarray(self.ohko.sturdy_blocks(self.t, moves, abilities))
        self.assertEqual(got.tolist(), [True, True, True, True, False, False, False, False])

    def test_damage_is_current_hp(self):
        """Gen 3 getDamage returns target.hp, not maxhp (sim/battle-actions.ts:1664); 0 on a type immunity
        (:1660-1662, e.g. Horn Drill on a Ghost, Fissure on a Flying or Levitate target); others unchanged."""
        moves = self.mv('horndrill', 'fissure', 'sheercold', 'guillotine', 'horndrill', 'fissure', 'tackle',
                        'seismictoss')
        hp = self.arr([1, 137, 250, 300, 300, 300, 300, 300])
        ordinary = self.arr([0, 0, 0, 0, 0, 0, 42, 100])
        immune = self.arr([False, False, False, False, True, True, False, False], bool)
        got = np.asarray(self.ohko.damage(self.t, moves, hp, ordinary, immune=immune))
        self.assertEqual(got.tolist(), [1, 137, 250, 300, 0, 0, 42, 100])
        self.assertEqual(got.dtype, np.int32)

    def test_no_critical_hit(self):
        """getDamage returns at battle-actions.ts:1664, before the crit roll at :1682-1699."""
        got = self.ohko.critical(self.t, self.mv('horndrill', 'sheercold', 'tackle', 'tackle'),
                                 self.arr([True, True, True, False], bool))
        self.assertEqual(np.asarray(got).tolist(), [False, False, True, False])

    def test_sheer_cold_hits_an_ice_target_in_gen3(self):
        """Gen 3 Sheer Cold is `ohko: true` (data/mods/gen6/moves.ts:111), not 'Ice': the target's Ice type is no
        immunity, so the module has no type rule beyond the step's ordinary immunity (Ice is not immune to Ice)."""
        out = self.ohko.accuracy(self.t, self.mv('sheercold'), self.arr([60]), self.arr([60]), self.arr([0]),
                                 ordinary_hit=self.arr([False], bool))
        self.assertEqual(np.asarray(out.hit).tolist(), [True])
        got = self.ohko.damage(self.t, self.mv('sheercold'), self.arr([200]), self.arr([0]),
                               immune=self.arr([False], bool))
        self.assertEqual(np.asarray(got).tolist(), [200])

    def test_jit_and_batched_shapes(self):
        import jax
        fn = jax.jit(lambda mv, ul, tl, r, oh: self.ohko.accuracy(self.t, mv, ul, tl, r, ordinary_hit=oh))
        out = fn(self.mv('fissure', 'tackle'), self.arr([50, 50]), self.arr([40, 40]), self.arr([39, 39]),
                 self.arr([False, False], bool))
        self.assertEqual(np.asarray(out.hit).tolist(), [True, False])  # 30 + 10 = 40 > 39
        self.assertEqual(out.hit.shape, (2,))


if __name__ == '__main__':
    unittest.main()
