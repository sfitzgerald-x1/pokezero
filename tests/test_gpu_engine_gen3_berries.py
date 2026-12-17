"""Gen 3 batch I1-mod: the status-cure berries and Leppa Berry module gpu_engine/berries.py.

Members (7): Cheri, Chesto, Pecha, Rawst, Aspear (major status), Persim (confusion), Leppa (PP).

Module only: nothing here runs the step (the wire batch W09 connects the module to gpu_engine/transition.py).

Kinds of check:
- identity: with the members named, every BerryTable item column equals the table where their slots hold unknown
  items, except the members' own rows; the move columns do not depend on the item vocabulary;
- table rows against the pinned simulator's handlers, written here as literals with the export file:line;
- the same literals against the export's source text (needs the engine Showdown root, as tests/test_gpu_engine_gen3_r4.py);
- behaviour: every berry against every status, the 0-HP and ineligible refusals, Nightmare on a sleep cure, Persim's
  confusion cure, Leppa's slot choice and cap, and the maxpp of untransformed and transformed slots.
"""
import importlib.util
import re
import unittest

import numpy as np

HAS_JAX = bool(importlib.util.find_spec('jax'))

# Engine status codes (gpu_engine/mechanics.py:16): NONE, PAR, BRN, PSN, TOX, SLP, FRZ = range(7).
NONE, PAR, BRN, PSN, TOX, SLP, FRZ = range(7)
SHOWDOWN_STATUS = {PAR: 'par', BRN: 'brn', PSN: 'psn', TOX: 'tox', SLP: 'slp', FRZ: 'frz'}

# The simulator's Gen 3 view of each status berry: (statuses its onUpdate/onEat test, base entry line).
# No gen3/gen4 entry exists; data/mods/gen5/items.ts only overrides naturalGift (line given), so data/items.ts holds.
SIM_STATUS_BERRIES = {
    'cheriberry': ((PAR,), 848, 55),        # data/items.ts:848-868; data/mods/gen5/items.ts:55-61
    'chestoberry': ((SLP,), 889, 62),       # data/items.ts:889-909; data/mods/gen5/items.ts:62-68
    'pechaberry': ((PSN, TOX), 4523, 337),  # data/items.ts:4523-4543; data/mods/gen5/items.ts:337-343
    'rawstberry': ((BRN,), 5094, 394),      # data/items.ts:5094-5114; data/mods/gen5/items.ts:394-400
    'aspearberry': ((FRZ,), 292, 16),       # data/items.ts:292-312; data/mods/gen5/items.ts:16-22
}
SIM_PERSIM = (4544, 344)   # data/items.ts:4544-4562 (removeVolatile('confusion')); data/mods/gen5/items.ts:344-350
SIM_LEPPA = (3372, 242)    # data/items.ts:3372-3396; data/mods/gen5/items.ts:242-248
LEPPA_PP = 10              # data/items.ts:3390 `pokemon.hasAbility('ripen') ? 20 : 10`
PP_UPS = 3                 # sim/pokemon.ts:382; sim/battle.ts:2409 pp * (5 + ppUps) / 5
NIGHTMARE = 262144         # docs/gen3/g07_volatile_bits.md 1.1 bit 18; sim/pokemon.ts:1700-1702 removes it on a slp cure
BATCH = (*SIM_STATUS_BERRIES, 'persimberry', 'leppaberry')
OTHER_ITEMS = ('leftovers', 'lumberry', 'whiteherb', 'liechiberry', 'sitrusberry')
ITEMS = ['_none', *OTHER_ITEMS, *BATCH]
# Move rows: the module reads only metadata pp. Sketch and Struggle carry pp 1 and noPPBoosts (data/moves.ts:16563-16564,
# :18224-18225); the others are synthetic rows with the Gen 3 base PP values 5..40.
MOVE_PP = {'move5': 5, 'move10': 10, 'move15': 15, 'move20': 20, 'move35': 35, 'move40': 40, 'sketch': 1, 'struggle': 1}
MOVES = ['_none', *MOVE_PP]


def metadata(items=ITEMS, moves=MOVES, pp=MOVE_PP):
    rows = [None] + [{'id': name, 'pp': pp[name]} for name in moves[1:]]
    return {'vocabulary': dict(items=list(items), moves=list(moves), species=['_none'], abilities=['_none']),
            'moves': rows}


def ix(name):
    return ITEMS.index(name)


def mv(name):
    return MOVES.index(name)


class ConstantsTests(unittest.TestCase):
    """The module's literals equal the simulator's literals above (the module imports jax, so this is guarded)."""
    @unittest.skipUnless(HAS_JAX, 'requires JAX')
    def test_constants(self):
        from gpu_engine import berries
        self.assertEqual({k: tuple(v) for k, v in berries.STATUS_CURES.items()},
                         {k: v[0] for k, v in SIM_STATUS_BERRIES.items()})
        self.assertEqual(tuple(berries.CONFUSION_CURES), ('persimberry',))
        self.assertEqual(tuple(berries.LEPPA), ('leppaberry',))
        self.assertEqual((berries.LEPPA_PP, berries.PP_UPS, berries.NIGHTMARE), (LEPPA_PP, PP_UPS, NIGHTMARE))
        self.assertEqual(berries.NO_PP_BOOSTS, frozenset({'sketch', 'struggle'}))
        self.assertEqual(NIGHTMARE, 1 << 18)


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class IdentityTests(unittest.TestCase):
    def test_only_the_batch_rows_change(self):
        from gpu_engine import berries
        named = berries.from_metadata(metadata())
        renamed = [n if n not in BATCH else f'unknown{i}' for i, n in enumerate(ITEMS)]
        other = berries.from_metadata(metadata(renamed))
        batch_rows = {ix(n) for n in BATCH}
        for field in berries.BerryTable._fields:
            a, b = np.asarray(getattr(named, field)), np.asarray(getattr(other, field))
            self.assertEqual((a.shape, a.dtype), (b.shape, b.dtype), field)
            rows = {int(i) for i in np.argwhere(a != b)[:, 0]}
            allowed = batch_rows if field in ('cure_mask', 'confusion', 'leppa') else set()
            self.assertTrue(rows <= allowed, (field, sorted(rows - allowed)))
        for name in OTHER_ITEMS:
            i = ix(name)
            self.assertEqual((int(np.asarray(named.cure_mask)[i]), bool(np.asarray(named.confusion)[i]),
                              bool(np.asarray(named.leppa)[i])), (0, False, False), name)

    def test_existing_item_table_is_untouched(self):
        """The module adds no ItemTable column: Lum stays the only cure in gpu_engine/items.py."""
        from gpu_engine import items
        t = items.from_metadata({'vocabulary': dict(items=ITEMS, species=['_none'], moves=['_none'],
                                                    abilities=['_none'])})
        self.assertEqual(np.flatnonzero(np.asarray(t.lum)).tolist(), [ix('lumberry')])


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class TableRowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from gpu_engine import berries
        cls.t = berries.from_metadata(metadata())

    def test_status_berries(self):
        for name, (statuses, _, _) in SIM_STATUS_BERRIES.items():
            with self.subTest(item=name):
                self.assertEqual(int(np.asarray(self.t.cure_mask)[ix(name)]), sum(1 << s for s in statuses))
                self.assertFalse(bool(np.asarray(self.t.confusion)[ix(name)]))
                self.assertFalse(bool(np.asarray(self.t.leppa)[ix(name)]))

    def test_persim_and_leppa(self):
        self.assertEqual(np.flatnonzero(np.asarray(self.t.confusion)).tolist(), [ix('persimberry')])
        self.assertEqual(np.flatnonzero(np.asarray(self.t.leppa)).tolist(), [ix('leppaberry')])
        self.assertEqual(int(np.asarray(self.t.cure_mask)[ix('persimberry')]), 0)
        self.assertEqual(int(np.asarray(self.t.cure_mask)[ix('leppaberry')]), 0)

    def test_max_pp(self):
        # calculatePP(move, 3) = pp * 8 / 5 (sim/battle.ts:2407-2412); noPPBoosts returns move.pp.
        want = [0] + [pp if name in ('sketch', 'struggle') else pp * 8 // 5 for name, pp in MOVE_PP.items()]
        self.assertEqual(np.asarray(self.t.max_pp).tolist(), want)
        self.assertEqual([int(np.asarray(self.t.max_pp)[mv(n)]) for n in ('move5', 'move10', 'move35', 'move40')],
                         [8, 16, 56, 64])
        self.assertEqual(np.asarray(self.t.base_pp).tolist(), [0, *MOVE_PP.values()])
        self.assertEqual(np.flatnonzero(np.asarray(self.t.no_pp_boosts)).tolist(), [mv('sketch'), mv('struggle')])

    def test_fractional_maxpp_refuses(self):
        from gpu_engine import berries
        with self.assertRaisesRegex(ValueError, 'fractional'):
            berries.from_metadata(metadata(moves=['_none', 'odd'], pp={'odd': 7}))
        with self.assertRaisesRegex(ValueError, 'mismatch'):
            berries.from_metadata({'vocabulary': dict(items=['_none'], moves=['_none', 'a']), 'moves': [None]})

    def test_missing_or_misordered_pp_rows_refuse(self):
        """A populated move id must have its own PP row: the builder never fabricates maxpp 0, which would let Leppa
        eat on a pp-0 slot and restore min(0 + 10, 0) = 0 (data/items.ts:3380-3393)."""
        from gpu_engine import berries
        # No move metadata at all, with populated moves.
        with self.assertRaisesRegex(ValueError, 'missing'):
            berries.from_metadata({'vocabulary': dict(items=ITEMS, moves=MOVES)})
        # A populated move whose row is None.
        md = metadata()
        md['moves'][mv('move20')] = None
        with self.assertRaisesRegex(ValueError, 'missing'):
            berries.from_metadata(md)
        # A row present but without pp, with pp 0, with a non-integer pp.
        for bad in ({'id': 'move20'}, {'id': 'move20', 'pp': 0}, {'id': 'move20', 'pp': None},
                    {'id': 'move20', 'pp': '20'}, {'id': 'move20', 'pp': True}):
            with self.subTest(row=bad):
                md = metadata()
                md['moves'][mv('move20')] = bad
                with self.assertRaisesRegex(ValueError, 'no valid pp'):
                    berries.from_metadata(md)
        # Misordered rows: two swapped rows, and a row with no id.
        md = metadata()
        a, b = mv('move10'), mv('move40')
        md['moves'][a], md['moves'][b] = md['moves'][b], md['moves'][a]
        with self.assertRaisesRegex(ValueError, 'not vocabulary ordered'):
            berries.from_metadata(md)
        md = metadata()
        md['moves'][mv('move15')] = {'pp': 15}
        with self.assertRaisesRegex(ValueError, 'not vocabulary ordered'):
            berries.from_metadata(md)
        # The empty id alone needs no row, with or without a moves list.
        t = berries.from_metadata({'vocabulary': dict(items=ITEMS, moves=['_none'])})
        self.assertEqual(np.asarray(t.max_pp).tolist(), [0])
        t = berries.from_metadata({'vocabulary': dict(items=ITEMS, moves=['_none']), 'moves': [None]})
        self.assertEqual(np.asarray(t.max_pp).tolist(), [0])


# The FROZEN engine item vocabulary shape: 0 no item, 1 the shared no-effect item (a real held item), Mail its own id,
# each effect item its own id (here a subset). '#noeffect' is the name the item-transfer tests use for id 1.
FROZEN_ITEMS = ['_none', '#noeffect', 'cheriberry', 'chestoberry', 'leppaberry', 'lumberry', 'mail', 'persimberry']


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class FrozenVocabularyTests(unittest.TestCase):
    """Item id 1 (the shared no-effect item) and Mail get no berry action, in the table and in both Update functions."""
    @classmethod
    def setUpClass(cls):
        from gpu_engine import berries
        cls.b, cls.t = berries, berries.from_metadata(metadata(items=FROZEN_ITEMS))
        cls.NOEFFECT, cls.MAIL = 1, FROZEN_ITEMS.index('mail')

    def test_table_rows(self):
        self.assertEqual(FROZEN_ITEMS[self.NOEFFECT], '#noeffect')
        for i in (0, self.NOEFFECT, self.MAIL):
            with self.subTest(item=FROZEN_ITEMS[i]):
                self.assertEqual(int(np.asarray(self.t.cure_mask)[i]), 0)
                self.assertFalse(bool(np.asarray(self.t.confusion)[i]))
                self.assertFalse(bool(np.asarray(self.t.leppa)[i]))
        # The members still resolve by name at their frozen ids.
        self.assertEqual(int(np.asarray(self.t.cure_mask)[FROZEN_ITEMS.index('cheriberry')]), 1 << PAR)
        self.assertEqual(np.flatnonzero(np.asarray(self.t.leppa)).tolist(), [FROZEN_ITEMS.index('leppaberry')])
        self.assertEqual(np.flatnonzero(np.asarray(self.t.confusion)).tolist(), [FROZEN_ITEMS.index('persimberry')])

    def test_no_eat_for_id_1_or_mail(self):
        import jax.numpy as j
        for item in (self.NOEFFECT, self.MAIL):
            with self.subTest(item=FROZEN_ITEMS[item]):
                for status in range(7):
                    r = self.b.consume_status_berry(self.t, j.asarray([item]), j.asarray([status]), j.asarray([3]),
                                                    j.asarray([2]), j.asarray([NIGHTMARE], j.uint32), j.asarray([100]))
                    self.assertEqual((bool(r.eaten[0]), int(r.item[0]), int(r.status[0]), int(r.counter[0]),
                                      int(r.confusion[0]), int(r.volatile[0])),
                                     (False, item, status, 3, 2, NIGHTMARE))
                moves = j.asarray([[mv('move20'), mv('move35'), 0, 0]])
                r = self.b.consume_leppa(self.t, j.asarray([item]), moves, j.asarray([[0, 0, 0, 0]]),
                                         self.b.slot_max_pp(self.t, moves), j.asarray([100]))
                self.assertEqual((bool(r.eaten[0]), int(r.item[0]), np.asarray(r.pp[0]).tolist(), int(r.slot[0])),
                                 (False, item, [0, 0, 0, 0], -1))


class SourceTextTests(unittest.TestCase):
    """The literals above against the December export's own text (and its line numbers)."""
    @classmethod
    def setUpClass(cls):
        from _showdown_root import engine_showdown_root
        root = engine_showdown_root()
        cls.base = (root / 'data/items.ts').read_text()
        cls.gen5 = (root / 'data/mods/gen5/items.ts').read_text()
        cls.mods = {g: (root / f'data/mods/{g}/items.ts').read_text() for g in ('gen3', 'gen4', 'gen6', 'gen7', 'gen8')}
        cls.battle = (root / 'sim/battle.ts').read_text()
        cls.moves = (root / 'data/moves.ts').read_text()

    @staticmethod
    def block(text, ident):
        start = re.search(rf'^\t{ident}: \{{$', text, re.M)
        if start is None:
            return None, ''
        end = re.compile(r'^\t\},?$', re.M).search(text, start.end())
        return text.count('\n', 0, start.start()) + 1, text[start.start():end.end()]

    def gen5_only_natural_gift(self, name, line):
        at, body = self.block(self.gen5, name)
        self.assertEqual(at, line)
        self.assertEqual(re.findall(r'^\t\t(\w+):', body, re.M), ['inherit', 'naturalGift'])
        for text in self.mods.values():
            self.assertEqual(self.block(text, name), (None, ''))

    def test_status_berries(self):
        for name, (statuses, line, gen5_line) in SIM_STATUS_BERRIES.items():
            with self.subTest(item=name):
                at, body = self.block(self.base, name)
                self.assertEqual(at, line)
                test = ' || '.join(f"pokemon.status === '{SHOWDOWN_STATUS[s]}'" for s in statuses)
                self.assertEqual(body.count(f'if ({test}) {{'), 2)   # onUpdate and onEat
                self.assertIn('pokemon.eatItem();', body)
                self.assertIn('pokemon.cureStatus();', body)
                self.assertNotIn('onAfterSetStatus', body)
                self.gen5_only_natural_gift(name, gen5_line)

    def test_persim(self):
        at, body = self.block(self.base, 'persimberry')
        self.assertEqual(at, SIM_PERSIM[0])
        self.assertIn("if (pokemon.volatiles['confusion']) {", body)
        self.assertIn("pokemon.removeVolatile('confusion');", body)
        self.assertNotIn('cureStatus', body)
        self.gen5_only_natural_gift('persimberry', SIM_PERSIM[1])

    def test_leppa(self):
        at, body = self.block(self.base, 'leppaberry')
        self.assertEqual(at, SIM_LEPPA[0])
        for text in ('if (!pokemon.hp) return;', 'pokemon.moveSlots.some(move => move.pp === 0)',
                     'pokemon.moveSlots.find(move => move.pp === 0) ||',
                     'pokemon.moveSlots.find(move => move.pp < move.maxpp);',
                     f"const addedPP = pokemon.hasAbility('ripen') ? 20 : {LEPPA_PP};",
                     'moveSlot.pp = Math.min(moveSlot.pp + addedPP, moveSlot.maxpp);'):
            self.assertIn(text, body)
        self.gen5_only_natural_gift('leppaberry', SIM_LEPPA[1])

    def test_calculate_pp_and_no_pp_boosts(self):
        lines = self.battle.splitlines()
        self.assertEqual(lines[2407 - 1].strip(), 'calculatePP(move: Move, ppUps = 3) {')
        self.assertEqual(lines[2408 - 1].strip(), 'if (move.noPPBoosts) return move.pp;')
        self.assertEqual(lines[2409 - 1].strip(), 'let pp = move.pp * (5 + ppUps) / 5;')
        moves = self.moves.splitlines()
        self.assertEqual((moves[16563 - 1].strip(), moves[16564 - 1].strip()), ('pp: 1,', 'noPPBoosts: true,'))
        self.assertEqual((moves[18224 - 1].strip(), moves[18225 - 1].strip()), ('pp: 1,', 'noPPBoosts: true,'))


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class StatusBerryBehaviourTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from gpu_engine import berries
        cls.b, cls.t = berries, berries.from_metadata(metadata())

    def run_lanes(self, items, statuses, confusion=0, hp=100, volatile=0, eligible=True):
        import jax.numpy as j
        n = len(items)
        return self.b.consume_status_berry(
            self.t, j.asarray([ix(x) for x in items]), j.asarray(statuses), j.full((n,), 3),
            j.broadcast_to(j.asarray(confusion), (n,)), j.broadcast_to(j.asarray(volatile, j.uint32), (n,)),
            j.broadcast_to(j.asarray(hp), (n,)), eligible=eligible)

    def test_every_berry_against_every_status(self):
        statuses = list(range(7))
        for name in (*BATCH, *OTHER_ITEMS, '_none'):
            with self.subTest(item=name):
                r = self.run_lanes([name] * 7, statuses)
                cures = SIM_STATUS_BERRIES.get(name, ((),))[0]
                eat = [s in cures for s in statuses]
                self.assertEqual(np.asarray(r.eaten).tolist(), eat)
                self.assertEqual(np.asarray(r.item).tolist(), [0 if e else ix(name) for e in eat])
                self.assertEqual(np.asarray(r.status).tolist(), [NONE if e else s for s, e in zip(statuses, eat)])
                self.assertEqual(np.asarray(r.counter).tolist(), [0 if e else 3 for e in eat])
                self.assertEqual(np.asarray(r.confusion).tolist(), [0] * 7)

    def test_refusals(self):
        for name, (statuses, _, _) in SIM_STATUS_BERRIES.items():
            with self.subTest(item=name):
                # eatItem refuses at 0 HP (sim/pokemon.ts:1793); an ineligible lane (not active / no Update) waits.
                for kwargs in (dict(hp=0), dict(eligible=False)):
                    r = self.run_lanes([name], [statuses[0]], **kwargs)
                    self.assertEqual((bool(r.eaten[0]), int(r.item[0]), int(r.status[0]), int(r.counter[0])),
                                     (False, ix(name), statuses[0], 3))

    def test_status_berries_ignore_confusion_and_persim_ignores_status(self):
        r = self.run_lanes(['cheriberry', 'chestoberry', 'persimberry', 'persimberry', 'persimberry'],
                           [NONE, NONE, PAR, NONE, NONE], confusion=np.array([2, 2, 0, 2, 0]))
        self.assertEqual(np.asarray(r.eaten).tolist(), [False, False, False, True, False])
        self.assertEqual(np.asarray(r.confusion).tolist(), [2, 2, 0, 0, 0])
        self.assertEqual(np.asarray(r.status).tolist(), [NONE, NONE, PAR, NONE, NONE])
        self.assertEqual(np.asarray(r.item).tolist(), [ix('cheriberry'), ix('chestoberry'), ix('persimberry'), 0,
                                                       ix('persimberry')])
        # Persim keeps the status counter; a confused, paralysed Persim holder loses only the confusion.
        r = self.run_lanes(['persimberry'], [PAR], confusion=4)
        self.assertEqual((int(r.status[0]), int(r.counter[0]), int(r.confusion[0]), int(r.item[0])), (PAR, 3, 0, 0))
        r = self.run_lanes(['persimberry'], [NONE], confusion=4, hp=0)
        self.assertEqual((bool(r.eaten[0]), int(r.confusion[0])), (False, 4))

    def test_lum_is_not_this_module(self):
        r = self.run_lanes(['lumberry', 'lumberry'], [PAR, NONE], confusion=np.array([0, 3]))
        self.assertEqual(np.asarray(r.eaten).tolist(), [False, False])
        self.assertEqual(np.asarray(r.item).tolist(), [ix('lumberry')] * 2)

    def test_nightmare_cleared_only_by_a_sleep_cure(self):
        other = 1 | 8   # FLINCH and ROOTED stay (gpu_engine/state.py:15-17)
        v = NIGHTMARE | other
        r = self.run_lanes(['chestoberry', 'chestoberry', 'cheriberry', 'persimberry'], [SLP, SLP, PAR, SLP],
                           confusion=np.array([0, 0, 0, 1]), hp=np.array([100, 0, 100, 100]), volatile=v)
        self.assertEqual(np.asarray(r.volatile).tolist(), [other, v, v, v])
        self.assertEqual(np.asarray(r.status).tolist(), [NONE, SLP, NONE, SLP])


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class LeppaBehaviourTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from gpu_engine import berries
        cls.b, cls.t = berries, berries.from_metadata(metadata())

    def leppa(self, moves, pp, item='leppaberry', hp=100, eligible=True, transformed=None, own=None):
        import jax.numpy as j
        moves = j.asarray([[mv(x) if x else 0 for x in moves]])
        own = None if own is None else j.asarray([[mv(x) if x else 0 for x in own]])
        tr = None if transformed is None else j.asarray([transformed])
        max_pp = self.b.slot_max_pp(self.t, moves, tr, own)
        r = self.b.consume_leppa(self.t, j.asarray([ix(item)]), moves, j.asarray([pp]), max_pp, j.asarray([hp]),
                                 eligible=eligible)
        return bool(r.eaten[0]), int(r.item[0]), np.asarray(r.pp[0]).tolist(), int(r.slot[0])

    def test_first_empty_slot_gets_ten(self):
        self.assertEqual(self.leppa(['move20', 'move35', 'move10', 'move40'], [5, 0, 3, 0]),
                         (True, 0, [5, 10, 3, 0], 1))

    def test_restore_capped_at_maxpp(self):
        # move5's maxpp is 8 (5 * 8 / 5): min(0 + 10, 8).
        self.assertEqual(self.leppa(['move5', 'move20', None, None], [0, 32, 0, 0]), (True, 0, [8, 32, 0, 0], 0))
        # Sketch (noPPBoosts) caps at its pp 1.
        self.assertEqual(self.leppa(['sketch', 'move20', None, None], [0, 1, 0, 0]), (True, 0, [1, 1, 0, 0], 0))

    def test_padded_slots_do_not_trigger(self):
        # The pool pads with id 0 and pp 0; Showdown's moveSlots hold only real moves.
        self.assertEqual(self.leppa(['move20', 'move35', None, None], [1, 2, 0, 0]),
                         (False, ix('leppaberry'), [1, 2, 0, 0], -1))

    def test_refusals(self):
        args = (['move20', 'move35', None, None], [0, 2, 0, 0])
        self.assertEqual(self.leppa(*args, hp=0), (False, ix('leppaberry'), [0, 2, 0, 0], -1))
        self.assertEqual(self.leppa(*args, eligible=False), (False, ix('leppaberry'), [0, 2, 0, 0], -1))
        for other in ('cheriberry', 'persimberry', 'lumberry', '_none'):
            self.assertEqual(self.leppa(*args, item=other), (False, ix(other), [0, 2, 0, 0], -1))

    def test_transformed_maxpp(self):
        import jax.numpy as j
        donor = ['move10', 'move10', 'move10', 'move10']
        own = ['move35', 'sketch', None, 'move20']
        got = self.b.slot_max_pp(self.t, j.asarray([[mv(x) for x in donor]]), j.asarray([True]),
                                 j.asarray([[mv(x) if x else 0 for x in own]]))
        # sim/pokemon.ts:1341: calculatePP(move, this.ppUps[i] || 0): ppUps 3 for own move35 and move20, 0 for own
        # Sketch (noPPBoosts) and for the missing own slot 2.
        self.assertEqual(np.asarray(got).tolist(), [[16, 10, 10, 16]])
        # A copied noPPBoosts move keeps its pp; untransformed lanes use the plain table.
        got = self.b.slot_max_pp(self.t, j.asarray([[mv('sketch'), mv('move10'), 0, 0]] * 2), j.asarray([True, False]),
                                 j.asarray([[mv('move35'), mv('move35'), 0, 0]] * 2))
        self.assertEqual(np.asarray(got).tolist(), [[1, 16, 0, 0], [1, 16, 0, 0]])
        # A transformed slot at pp 0 (copied pp min(5, move.pp)) is restored past 5.
        self.assertEqual(self.leppa(donor, [0, 5, 5, 5], transformed=True, own=own), (True, 0, [10, 5, 5, 5], 0))
        self.assertEqual(self.leppa(['move5', 'move10', None, None], [0, 5, 0, 0], transformed=True,
                                    own=['move35', None, None, None]), (True, 0, [8, 5, 0, 0], 0))
        self.assertEqual(self.leppa(['move5', 'move10', None, None], [5, 0, 0, 0], transformed=True,
                                    own=['move35', None, None, None]), (True, 0, [5, 10, 0, 0], 1))

    def test_batched_lanes(self):
        import jax.numpy as j
        moves = j.asarray([[mv('move20'), mv('move35'), 0, 0]] * 3)
        pp = j.asarray([[0, 4, 0, 0], [7, 0, 0, 0], [7, 4, 0, 0]])
        items = j.asarray([ix('leppaberry')] * 3)
        r = self.b.consume_leppa(self.t, items, moves, pp, self.b.slot_max_pp(self.t, moves), j.asarray([1, 1, 1]))
        self.assertEqual(np.asarray(r.eaten).tolist(), [True, True, False])
        self.assertEqual(np.asarray(r.pp).tolist(), [[10, 4, 0, 0], [7, 10, 0, 0], [7, 4, 0, 0]])
        self.assertEqual(np.asarray(r.slot).tolist(), [0, 1, -1])
        self.assertEqual(np.asarray(r.item).tolist(), [0, 0, ix('leppaberry')])


if __name__ == '__main__':
    unittest.main()
