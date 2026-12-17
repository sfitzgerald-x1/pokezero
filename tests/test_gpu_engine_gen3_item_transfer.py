"""Gen 3 batch M10-mod: Thief, Covet, Recycle, Mail and the shared no-effect item id in the module
gpu_engine/item_transfer.py (not wired yet).

Members: Thief, Covet, Recycle, Mail, and the held-item behaviour of the shared no-effect id (census group G9, design
docs/gen3/g09_item_state.md; the engine item id of the shared item is 1 and "no item" is 0, per the v6 freeze section
3.6). The wire batch (W24) adds the `last_item` leaf and the call sites.

Four kinds of check:
- rows: the module's constants and each member's table cell against the simulator, written here as literals with
  their source lines;
- identity: with the members named, the table equals the one where those slots hold unknown names, except the
  members' own cells;
- simulator data (needs node and a built Showdown): each member's Gen 3 data and handler names against
  gpu_engine/move_proof.load_facts;
- behaviour: the take rule (Sticky Hold, Mail, an item-holding user, the AfterHit gate, a target KO'd by the hit),
  Trick's Mail failure and its swap (Mail on either side, id 1), Recycle, the lastItem write, eagerly and under jit.
"""
import importlib.util
import os
from pathlib import Path
import shutil
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
HAS_JAX = bool(importlib.util.find_spec('jax'))
BATCH_MOVES = ('thief', 'covet', 'recycle')
OTHER_MOVES = ('tackle', 'knockoff', 'trick', 'struggle')
MOVES = ['_none', *OTHER_MOVES, *BATCH_MOVES]
ABILITIES = ['_none', 'stickyhold', 'intimidate']
# The lineage-2 engine item order (v6 freeze section 3.6): 0 no item, 1 the shared no-effect id, then battle items
# sorted by Showdown id. A subset of the 61 is enough here.
ITEMS = ['_none', '#noeffect', 'choiceband', 'leftovers', 'lumberry', 'mail', 'whiteherb']
NONE, NOEFFECT, BAND, LEFTOVERS, LUM, MAIL, HERB = range(len(ITEMS))
TYPES = ['_none', 'normal', 'fire', 'water', 'electric', 'grass', 'ice', 'fighting', 'poison', 'ground', 'flying',
         'psychic', 'bug', 'rock', 'ghost', 'dragon', 'dark', 'steel']

# The simulator's Gen 3 view of each move (Dex.forGen(3): the gen3 mod entry over the inherited ones; the Gen 3 scripts'
# init re-derives damaging categories from type, data/mods/gen3/scripts.ts:4-14).
SIMULATOR = {
    # data/moves.ts:19309-19337 (accuracy 100 :19311, flags :19317 with contact, onAfterHit :19318-19333, target
    # normal :19334, Dark :19335); data/mods/gen5/moves.ts:926-930 basePower 40, pp 10; Dark is Special in Gen 3.
    'thief': dict(type='Dark', category='Special', basePower=40, accuracy=100, pp=10, priority=0, target='normal',
                  contact=True, move_fns={'onAfterHit'}),
    # data/moves.ts:3102-3131 (accuracy 100 :3104, onAfterHit :3111-3127, target normal :3128, Normal :3129);
    # data/mods/gen5/moves.ts:158-161 pp 40; data/mods/gen4/moves.ts:252-255 basePower 40;
    # data/mods/gen3/moves.ts:184-187 flags {protect, mirror, noassist} (no contact).
    'covet': dict(type='Normal', category='Physical', basePower=40, accuracy=100, pp=40, priority=0, target='normal',
                  contact=False, move_fns={'onAfterHit'}),
    # data/moves.ts:14826-14846 (accuracy true :14828, pp 10 :14832, onHit :14835-14841, target self :14842);
    # data/mods/gen4/moves.ts:1122-1125 flags {metronome} (no snatch in Gen 3).
    'recycle': dict(type='Normal', category='Status', basePower=0, accuracy=True, pp=10, priority=0, target='self',
                    contact=False, move_fns={'onHit'}),
}
# data/items.ts:3768: Mail's onTakeItem lets only these three moves take it.
SIM_MAIL_ALLOWED = ('knockoff', 'thief', 'covet')


def metadata(moves, items=ITEMS, abilities=ABILITIES):
    rows = [None] + [dict(id=name, base_power=0, type=1, source_type='Normal', category='Status', pp=10, accuracy=100,
                          priority=0, flags={}) for name in moves[1:]]
    return {'vocabulary': dict(moves=list(moves), abilities=list(abilities), items=list(items),
                               species=['_none', 'a'], types=TYPES),
            'moves': rows, 'type_chart': np.ones((17, 17)).tolist()}


def showdown_root():
    root = os.environ.get('POKEZERO_SHOWDOWN_ROOT')
    return Path(root) if root and (Path(root) / 'dist/sim/index.js').exists() else None


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class RowTests(unittest.TestCase):
    def setUp(self):
        from gpu_engine import item_transfer
        self.x = item_transfer
        self.t = item_transfer.from_metadata(metadata(MOVES))

    def test_constants_match_the_simulator(self):
        self.assertEqual(tuple(self.x.MAIL_ALLOWED_MOVES), SIM_MAIL_ALLOWED)
        # data/moves.ts:19318 (Thief) and :3111 (Covet) carry the same onAfterHit take rule.
        self.assertEqual(tuple(self.x.TAKE_MOVES), ('thief', 'covet'))
        self.assertEqual(self.x.MAIL_ITEM, 'mail')

    def test_each_cell(self):
        cells = {'thief': ['thief'], 'covet': ['covet'], 'recycle': ['recycle'], 'trick': ['trick'],
                 'mail_allows': list(SIM_MAIL_ALLOWED)}
        for field, names in cells.items():
            with self.subTest(field=field):
                got = np.asarray(getattr(self.t, field))
                self.assertEqual(got.shape, (len(MOVES),))
                self.assertEqual(np.flatnonzero(got).tolist(), sorted(MOVES.index(n) for n in names))
        mail = np.asarray(self.t.mail)
        self.assertEqual(mail.shape, (len(ITEMS),))
        self.assertEqual(np.flatnonzero(mail).tolist(), [MAIL])
        # The shared no-effect id is a held item but never Mail (v6 freeze 3.2: Mail keeps its own id).
        self.assertFalse(bool(mail[NOEFFECT]))
        sticky = np.asarray(self.t.sticky_hold)
        self.assertEqual(np.flatnonzero(sticky).tolist(), [ABILITIES.index('stickyhold')])

    def test_sticky_hold_cells_equal_the_items_table(self):
        from gpu_engine import items
        held = items.from_metadata(metadata(MOVES))
        self.assertTrue(np.array_equal(np.asarray(held.sticky_hold), np.asarray(self.t.sticky_hold)))
        self.assertTrue(np.array_equal(np.asarray(held.trick), np.asarray(self.t.trick)))

    def test_identity_only_the_batch_cells_change(self):
        moves = [m if m not in BATCH_MOVES else f'unknown{i}' for i, m in enumerate(MOVES)]
        items = [i if i != 'mail' else 'unknownitem' for i in ITEMS]
        other = self.x.from_metadata(metadata(moves, items))
        move_rows = {MOVES.index(m) for m in BATCH_MOVES}
        for field in self.t._fields:
            a, b = np.asarray(getattr(self.t, field)), np.asarray(getattr(other, field))
            self.assertEqual((a.shape, a.dtype), (b.shape, b.dtype), field)
            changed = {int(i) for i in np.flatnonzero(a != b)}
            allowed = {MAIL} if field == 'mail' else move_rows if a.shape == (len(MOVES),) else set()
            self.assertTrue(changed <= allowed, field)
        self.assertFalse(np.asarray(other.mail).any())
        self.assertFalse(np.asarray(other.thief).any() | np.asarray(other.covet).any()
                         | np.asarray(other.recycle).any())
        # Knock Off stays a Mail-allowed move with the batch renamed.
        self.assertEqual(np.flatnonzero(np.asarray(other.mail_allows)).tolist(), [MOVES.index('knockoff')])


@unittest.skipUnless(HAS_JAX and shutil.which('node') and showdown_root(), 'requires JAX, node and a built Showdown')
class SimulatorDataTests(unittest.TestCase):
    """Each member's Gen 3 data against the pinned simulator (the oracle), not against constants in the code."""
    @classmethod
    def setUpClass(cls):
        from gpu_engine import move_proof
        cls.facts = move_proof.load_facts(shutil.which('node'), showdown_root())

    def test_move_data(self):
        moves = self.facts['moves']
        for move, want in SIMULATOR.items():
            with self.subTest(move=move):
                fact = moves[move]
                for key in ('type', 'category', 'basePower', 'accuracy', 'pp', 'priority', 'target'):
                    self.assertEqual(fact[key], want[key], key)
                self.assertEqual(bool(fact['flags'].get('contact')), want['contact'])
                self.assertEqual(fact['secondaries'], [])
                self.assertTrue(want['move_fns'] <= set(fact['fns']['move']), fact['fns'])

    def test_recycle_is_not_snatchable_in_gen3(self):
        # data/mods/gen4/moves.ts:1124 flags {metronome} replaces the base {snatch, metronome} (data/moves.ts:14834).
        self.assertFalse(self.facts['moves']['recycle']['flags'].get('snatch'))

    def test_mail_take_item_handler(self):
        # data/items.ts:3766-3769; Mail is in the Gen 3 dex (isNonstandard null, data/mods/gen5/items.ts:263-266).
        src = self.facts['items']['mail']['handlers']['onTakeItem']
        for move in SIM_MAIL_ALLOWED:
            self.assertIn(move, src)
        self.assertNotIn('trick', src)

    def test_sticky_hold_gen3_handler(self):
        # data/mods/gen4/abilities.ts:481-486: refuses any other taker or Knock Off, with no HP check.
        src = self.facts['abilities']['stickyhold']['handlers']['onTakeItem']
        self.assertIn('knockoff', src)
        self.assertNotIn('.hp', src)


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class BehaviourTests(unittest.TestCase):
    def setUp(self):
        import jax
        import jax.numpy as j
        from gpu_engine import item_transfer
        self.jax, self.j, self.x = jax, j, item_transfer
        self.t = item_transfer.from_metadata(metadata(MOVES))
        self.TACKLE, self.KNOCKOFF, self.TRICK, _, self.THIEF, self.COVET, self.RECYCLE = range(1, len(MOVES))
        self.STICKY, self.INTIM = ABILITIES.index('stickyhold'), ABILITIES.index('intimidate')

    def ints(self, x):
        return np.asarray(x).astype(int).tolist()

    def bools(self, x):
        return np.asarray(x).tolist()

    def test_take_rule(self):
        j = self.j
        T, F = True, False
        cases = [  # (move, user_item, target_item, target_ability, user_hp, after_hit) -> (user, target, taken, sticky)
            ((self.THIEF, NONE, LEFTOVERS, 0, 100, T), (LEFTOVERS, NONE, T, F)),
            ((self.COVET, NONE, LEFTOVERS, 0, 100, T), (LEFTOVERS, NONE, T, F)),
            ((self.THIEF, NONE, NOEFFECT, 0, 100, T), (NOEFFECT, NONE, T, F)),      # the shared id is taken
            ((self.THIEF, NOEFFECT, LEFTOVERS, 0, 100, T), (NOEFFECT, LEFTOVERS, F, F)),  # holding it skips (:19319)
            ((self.THIEF, NONE, MAIL, 0, 100, T), (MAIL, NONE, T, F)),              # Mail allows Thief (:3768)
            ((self.COVET, NONE, MAIL, 0, 100, T), (MAIL, NONE, T, F)),              # and Covet
            ((self.THIEF, NONE, LEFTOVERS, self.STICKY, 100, T), (NONE, LEFTOVERS, F, T)),  # gen4 Sticky Hold
            ((self.COVET, NONE, MAIL, self.STICKY, 100, T), (NONE, MAIL, F, T)),
            ((self.THIEF, BAND, LEFTOVERS, self.STICKY, 100, T), (BAND, LEFTOVERS, F, F)),  # returns before takeItem
            ((self.THIEF, NONE, NONE, self.STICKY, 100, T), (NONE, NONE, F, F)),    # empty target: takeItem undefined
            ((self.THIEF, NONE, LEFTOVERS, self.INTIM, 100, T), (LEFTOVERS, NONE, T, F)),
            ((self.THIEF, NONE, LEFTOVERS, 0, 0, T), (NONE, LEFTOVERS, F, F)),      # attacker at 0 HP: no AfterHit
            ((self.THIEF, NONE, LEFTOVERS, 0, 100, F), (NONE, LEFTOVERS, F, F)),    # miss / Substitute / immune
            ((self.KNOCKOFF, NONE, LEFTOVERS, 0, 100, T), (NONE, LEFTOVERS, F, F)), # Knock Off is items.py's
            ((self.TACKLE, NONE, LEFTOVERS, 0, 100, T), (NONE, LEFTOVERS, F, F)),
        ]
        args = [j.array(a) for a in zip(*[c[0] for c in cases])]
        r = self.x.take(self.t, args[0], args[1], args[2], args[3], args[4], after_hit=args[5])
        self.assertEqual(self.ints(r.user_item), [c[1][0] for c in cases])
        self.assertEqual(self.ints(r.target_item), [c[1][1] for c in cases])
        self.assertEqual(self.bools(r.taken), [c[1][2] for c in cases])
        self.assertEqual(self.bools(r.sticky_blocked), [c[1][3] for c in cases])

    def test_take_when_the_hit_kos_the_target(self):
        """KO transition. The hit's damage is numeric, so the KO'd target stays in damagedTargets and AfterHit runs while
        the attacker has HP (sim/battle-actions.ts:1171-1188); takeItem (sim/pokemon.ts:1874-1889) and the Gen 4
        Sticky Hold (data/mods/gen4/abilities.ts:481-486) check no target HP. So an empty-handed attacker takes the item
        of a target its hit KOs. Lanes: 0 Thief KOs a Leftovers holder, 1 Covet KOs a holder of id 1, 2 Thief KOs a Mail
        holder (Mail allows Thief), 3 Thief KOs a Sticky Hold holder (still refused), 4 the same hit without a KO."""
        j = self.j
        target_hp_before = [30, 12, 1, 40, 200]
        damage = [30, 40, 25, 40, 40]
        target_hp_after = [max(h - d, 0) for h, d in zip(target_hp_before, damage)]
        self.assertEqual(target_hp_after, [0, 0, 0, 0, 160])
        user_hp = [100, 100, 100, 100, 100]
        # The AfterHit gate (:1174-1184): numeric damage on a reached target, attacker HP > 0; not the target's HP.
        after_hit = [d > 0 and hp > 0 for d, hp in zip(damage, user_hp)]
        moves = [self.THIEF, self.COVET, self.THIEF, self.THIEF, self.THIEF]
        user_before = [NONE, NONE, NONE, NONE, NONE]
        target_before = [LEFTOVERS, NOEFFECT, MAIL, LEFTOVERS, LEFTOVERS]
        abilities = [0, 0, 0, self.STICKY, 0]
        r = self.x.take(self.t, j.array(moves), j.array(user_before), j.array(target_before), j.array(abilities),
                        j.array(user_hp), after_hit=j.array(after_hit))
        self.assertEqual(self.ints(r.user_item), [LEFTOVERS, NOEFFECT, MAIL, NONE, LEFTOVERS])
        self.assertEqual(self.ints(r.target_item), [NONE, NONE, NONE, LEFTOVERS, NONE])
        self.assertEqual(self.bools(r.taken), [True, True, True, False, True])
        self.assertEqual(self.bools(r.sticky_blocked), [False, False, False, True, False])
        # Literal ids: before (user, target) -> after (user, target) for the KO lane 0.
        self.assertEqual((user_before[0], target_before[0], int(r.user_item[0]), int(r.target_item[0])),
                         (0, 3, 3, 0))

    def test_trick_swap(self):
        """Trick's onHit exchange (data/moves.ts:19884-19913): Mail on either side refuses it (data/items.ts:3766-3769);
        both empty fails (:19887); one empty side still swaps (:19901-19912); id 1 swaps like any held item."""
        j = self.j
        T, F = True, False
        cases = [  # (move, user_item, target_item, hits) -> (user, target, swapped, failed)
            ((self.TRICK, LEFTOVERS, BAND, T), (BAND, LEFTOVERS, T, F)),
            ((self.TRICK, NOEFFECT, BAND, T), (BAND, NOEFFECT, T, F)),         # id 1 from the user
            ((self.TRICK, LEFTOVERS, NOEFFECT, T), (NOEFFECT, LEFTOVERS, T, F)),  # id 1 from the target
            ((self.TRICK, NONE, NOEFFECT, T), (NOEFFECT, NONE, T, F)),          # empty user takes id 1
            ((self.TRICK, NOEFFECT, NONE, T), (NONE, NOEFFECT, T, F)),          # id 1 given to an empty target
            ((self.TRICK, NOEFFECT, NOEFFECT, T), (NOEFFECT, NOEFFECT, T, F)),
            ((self.TRICK, MAIL, LEFTOVERS, T), (MAIL, LEFTOVERS, F, T)),        # Mail on the user: refused
            ((self.TRICK, LEFTOVERS, MAIL, T), (LEFTOVERS, MAIL, F, T)),        # Mail on the target: refused
            ((self.TRICK, MAIL, NONE, T), (MAIL, NONE, F, T)),
            ((self.TRICK, NONE, MAIL, T), (NONE, MAIL, F, T)),
            ((self.TRICK, NOEFFECT, MAIL, T), (NOEFFECT, MAIL, F, T)),          # id 1 against Mail: refused
            ((self.TRICK, MAIL, NOEFFECT, T), (MAIL, NOEFFECT, F, T)),
            ((self.TRICK, NONE, NONE, T), (NONE, NONE, F, T)),                  # both empty (:19887)
            ((self.TRICK, LEFTOVERS, BAND, F), (LEFTOVERS, BAND, F, F)),        # missed / Sticky Hold / Substitute
            ((self.TACKLE, LEFTOVERS, BAND, T), (LEFTOVERS, BAND, F, F)),
            ((self.THIEF, NONE, BAND, T), (NONE, BAND, F, F)),
        ]
        args = [j.array(a) for a in zip(*[c[0] for c in cases])]
        r = self.x.trick_swap(self.t, args[0], args[1], args[2], hits=args[3])
        self.assertEqual(self.ints(r.user_item), [c[1][0] for c in cases])
        self.assertEqual(self.ints(r.target_item), [c[1][1] for c in cases])
        self.assertEqual(self.bools(r.swapped), [c[1][2] for c in cases])
        self.assertEqual(self.bools(r.failed), [c[1][3] for c in cases])

    def test_trick_swap_leaves_last_item_and_recycle(self):
        """takeItem never writes lastItem (sim/pokemon.ts:1874-1889): after id 1 is swapped away, the user's position
        still has lastItem 0, so Recycle fails even though the user is now empty-handed."""
        j, x, t = self.j, self.x, self.t
        s = x.trick_swap(t, j.array([self.TRICK]), j.array([NOEFFECT]), j.array([NONE]), hits=j.array([True]))
        self.assertEqual((self.ints(s.user_item), self.ints(s.target_item)), ([NONE], [NOEFFECT]))
        r = x.recycle(t, j.array([self.RECYCLE]), s.user_item, j.array([NONE]), eligible=j.array([True]))
        self.assertEqual((self.bools(r.restored), self.bools(r.failed), self.ints(r.item)), ([False], [True], [NONE]))

    def test_trick_fails_on_mail_either_side(self):
        j = self.j
        cases = [  # (move, user_item, target_item) -> fails
            ((self.TRICK, MAIL, NONE), True), ((self.TRICK, NONE, MAIL), True),
            ((self.TRICK, MAIL, LEFTOVERS), True), ((self.TRICK, LEFTOVERS, MAIL), True),
            ((self.TRICK, MAIL, MAIL), True),
            ((self.TRICK, LEFTOVERS, BAND), False),
            ((self.TRICK, NOEFFECT, NONE), False), ((self.TRICK, NONE, NOEFFECT), False),  # the shared id swaps
            ((self.TRICK, NONE, NONE), False),  # both empty fails by the existing gate, not by this rule
            ((self.THIEF, NONE, MAIL), False), ((self.KNOCKOFF, NONE, MAIL), False),
            ((self.TACKLE, MAIL, MAIL), False),
        ]
        args = [j.array(a) for a in zip(*[c[0] for c in cases])]
        got = self.bools(self.x.trick_fails(self.t, *args))
        self.assertEqual(got, [c[1] for c in cases])

    def test_recycle(self):
        j = self.j
        T, F = True, False
        cases = [  # (move, item, last_item, eligible) -> (item, last_item, restored, failed)
            ((self.RECYCLE, NONE, LUM, T), (LUM, NONE, T, F)),
            ((self.RECYCLE, NONE, HERB, T), (HERB, NONE, T, F)),
            ((self.RECYCLE, LEFTOVERS, LUM, T), (LEFTOVERS, LUM, F, T)),   # holds an item (:14836)
            ((self.RECYCLE, NOEFFECT, LUM, T), (NOEFFECT, LUM, F, T)),     # the shared id is an item
            ((self.RECYCLE, NONE, NONE, T), (NONE, NONE, F, T)),           # no lastItem (:14836)
            ((self.RECYCLE, NONE, LUM, F), (NONE, LUM, F, F)),             # did not execute
            ((self.TACKLE, NONE, LUM, T), (NONE, LUM, F, F)),
        ]
        args = [j.array(a) for a in zip(*[c[0] for c in cases])]
        r = self.x.recycle(self.t, args[0], args[1], args[2], eligible=args[3])
        self.assertEqual(self.ints(r.item), [c[1][0] for c in cases])
        self.assertEqual(self.ints(r.last_item), [c[1][1] for c in cases])
        self.assertEqual(self.bools(r.restored), [c[1][2] for c in cases])
        self.assertEqual(self.bools(r.failed), [c[1][3] for c in cases])

    def test_record_consumption(self):
        j = self.j
        cases = [  # (last_item, item_before, consumed) -> last_item
            ((NONE, LUM, True), LUM), ((HERB, LUM, True), LUM), ((HERB, LUM, False), HERB),
            ((NONE, NONE, True), NONE), ((LUM, NONE, True), LUM),
        ]
        args = [j.array(a) for a in zip(*[c[0] for c in cases])]
        got = self.ints(self.x.record_consumption(args[0], args[1], consumed=args[2]))
        self.assertEqual(got, [c[1] for c in cases])

    def test_sequence_eat_recycle_steal_recycle(self):
        """One position: Lum eaten (lastItem Lum), Recycle restores it, a foe's Thief takes it (lastItem untouched,
        sim/pokemon.ts:1874-1889), so a second Recycle fails."""
        j, x, t = self.j, self.x, self.t
        item, last = j.array([LUM]), j.array([NONE])
        after = j.array([NONE])  # items.consume_lum zeroed it
        last = x.record_consumption(last, item, consumed=(item > 0) & (after == 0))
        item = after
        self.assertEqual(self.ints(last), [LUM])
        r = x.recycle(t, j.array([self.RECYCLE]), item, last, eligible=j.array([True]))
        item, last = r.item, r.last_item
        self.assertEqual((self.ints(item), self.ints(last)), ([LUM], [NONE]))
        s = x.take(t, j.array([self.THIEF]), j.array([NONE]), item, j.array([0]), j.array([50]),
                   after_hit=j.array([True]))
        self.assertEqual((self.ints(s.user_item), self.ints(s.target_item)), ([LUM], [NONE]))
        item = s.target_item
        r = x.recycle(t, j.array([self.RECYCLE]), item, last, eligible=j.array([True]))
        self.assertEqual(self.bools(r.failed), [True])
        self.assertEqual(self.ints(r.item), [NONE])

    def test_jit_matches_eager(self):
        j, x, t = self.j, self.x, self.t
        moves = j.array([self.THIEF, self.COVET, self.TRICK, self.RECYCLE])
        user_item, target_item = j.array([NONE, NONE, MAIL, NONE]), j.array([BAND, MAIL, LEFTOVERS, NONE])
        ability, hp = j.array([0, 0, 0, 0]), j.array([10, 10, 10, 10])
        last, flags = j.array([NONE, NONE, NONE, HERB]), j.array([True, True, True, True])

        def run(moves, user_item, target_item, ability, hp, last, flags):
            s = x.take(t, moves, user_item, target_item, ability, hp, after_hit=flags)
            r = x.recycle(t, moves, user_item, last, eligible=flags)
            return (*s, x.trick_fails(t, moves, user_item, target_item), *r,
                    x.record_consumption(last, target_item, consumed=flags))

        eager = run(moves, user_item, target_item, ability, hp, last, flags)
        compiled = self.jax.jit(run)(moves, user_item, target_item, ability, hp, last, flags)
        for a, b in zip(eager, compiled):
            self.assertTrue(bool(j.array_equal(a, b)))
        self.assertEqual(self.ints(eager[0]), [BAND, MAIL, MAIL, NONE])  # user items after the take
        self.assertEqual(self.bools(eager[4]), [False, False, True, False])  # trick_fails
        self.assertEqual(self.ints(eager[5]), [NONE, NONE, MAIL, HERB])  # items after Recycle

    def test_works_on_per_side_leaves(self):
        """last_item is a [B,2] per-position leaf (sim/battle-actions.ts:147-150); the functions broadcast over it."""
        j, x = self.j, self.x
        last = j.array([[NONE, HERB], [LUM, NONE]])
        before = j.array([[LUM, NONE], [HERB, LEFTOVERS]])
        consumed = j.array([[True, False], [True, False]])
        self.assertEqual(self.ints(x.record_consumption(last, before, consumed=consumed)),
                         [[LUM, HERB], [HERB, NONE]])
        r = x.recycle(self.t, j.full((2, 2), self.RECYCLE), j.array([[NONE, NONE], [LEFTOVERS, NONE]]), last,
                      eligible=j.ones((2, 2), bool))
        self.assertEqual(self.ints(r.item), [[NONE, HERB], [LEFTOVERS, NONE]])
        self.assertEqual(self.ints(r.last_item), [[NONE, NONE], [LUM, NONE]])


if __name__ == '__main__':
    unittest.main()
