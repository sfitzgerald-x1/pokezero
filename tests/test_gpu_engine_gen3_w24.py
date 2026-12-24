"""Gen 3 batch W24 (WIRE-RULINGS M10; g09 item state): Thief, Covet, Recycle, Trick with Mail, and the persistent
per-position last_item written at every real eat / use site.

Written ahead on a recorded composition of A2 (3acb1b27c) with the W09 and W19 provisional heads; the wave-10 integration
placed it on wave 1 (W13, W15) and wave 2 (W05). Nothing here reads a BattleState field by position.

Engine changes under test:
- gpu_engine/state.py: BattleState.last_item [B,2] int32 (pokemon.lastItem per active POSITION: a Gen 3 switch-in moves it
  to the incoming active, sim/battle-actions.ts:147-150), appended after item_pick_draws;
- gpu_engine/item_transfer.py: take (Thief / Covet), trick_fails (Mail), recycle, record_consumption / record_at;
- gpu_engine/items.py: ItemTable thief, covet, recycle, mail_allows, mail, consumed (appended);
- gpu_engine/transition.py: the last_item write at every real eat / use site, each in the SAME transition as the item's
  own write, from the pre-write item and that site's own mask (reviewer ruling 3): (1) a W09 status berry / Persim,
  (2) Leppa, (3) the W19 I2 eat-site hook, (4) a pinch berry, (5) Lum in _lum_update, (6) White Herb in _white_herb and
  _white_herb_pair, (7) Mental Herb in the shared infatuation.update, (8) the Lum loop in secondary.after_status_event;
  Recycle; Thief / Covet at AfterHit; Trick's Mail failure;
- gpu_engine/ported/m10.json: thief, covet, recycle, mail; no retirements; the temporary Stick refusal (holder level:
  a Farfetch'd holder, a holder with Trick; pool level: any pool that also holds Transform, review fix 4).

Simulator (Showdown 24c80eef, Gen 3 view): eatItem sim/pokemon.ts:1791-1832 (lastItem :1823), useItem :1834-1866
(lastItem :1864), takeItem :1874-1889 (no lastItem), setItem :1891-1912; Recycle data/moves.ts:14826-14846; Thief
:19318-19333 (Gen 3 power data/mods/gen5/moves.ts:926-930); Covet :3111-3127 (Gen 3 no contact,
data/mods/gen3/moves.ts:184-187); Trick :19876-19913; Mail data/items.ts:3760-3772.

Harness: tests/test_gpu_engine_gen3_w19.py's (320-HP level-100 lanes, every stat 200, side 0 faster at Speed 301 uses
its slot-0 move, side 1 Splash unless stated), with this batch's moves and items.

Nothing in this file has been run by its author (written without a shell). The cross tests owed with W05 (an item consumed
between the hits of a multi-hit move), W09 and W19 are asserted here since the wave-10 integration (MultihitCrossTests,
BerryCrossTests). The one owed with W18 is OwedCrossTests, which fails when W18 lands.
"""
import ast
import importlib.util
import json
from pathlib import Path
import sys
import unittest

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import test_gpu_engine_gen3_w05 as w05  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
HAS_JAX = bool(importlib.util.find_spec('jax'))
TEST = 'tests/test_gpu_engine_gen3_w24.py'
TYPES = ['_none', 'normal', 'fire', 'water', 'electric', 'grass', 'ice', 'fighting', 'poison', 'ground', 'flying',
         'psychic', 'bug', 'rock', 'ghost', 'dragon', 'dark', 'steel']
NORMAL, PSYCHIC, DARK = 1, 11, 16
NATURES = ['_none', 'adamant', 'bashful', 'bold', 'brave', 'calm', 'careful', 'docile', 'gentle', 'hardy', 'hasty',
           'impish', 'jolly', 'lax', 'lonely', 'mild', 'modest', 'naive', 'naughty', 'quiet', 'quirky', 'rash', 'relaxed',
           'sassy', 'serious', 'timid']
HARDY = NATURES.index('hardy')

# Review fix 6 appends Whirlwind (the drag tests) and Intimidate (the White Herb switch-in form); the wave-10 integration
# appends Protect; earlier ids unchanged.
MOVES = ['_none', 'struggle', 'splash', 'tackle', 'batonpass', 'trick', 'knockoff', 'thief', 'covet', 'recycle',
         'whirlwind', 'protect']
STRUGGLE, SPLASH, TACKLE, BATONPASS, TRICK, KNOCKOFF, THIEF, COVET, RECYCLE, WHIRLWIND, PROTECT = range(1, 12)
ABILITIES = ['_none', 'thickfat', 'stickyhold', 'intimidate']
THICKFAT, STICKYHOLD, INTIMIDATE = 1, 2, 3
# Id 1 is the shared no-effect item ('#noeffect', gpu_engine/ported.py SHARED_NOEFFECT_ITEM).
ITEMS = ['_none', '#noeffect', 'leftovers', 'mail', 'choiceband', 'lumberry', 'whiteherb', 'mentalherb', 'salacberry',
         'cheriberry', 'leppaberry', 'oranberry', 'figyberry']
(NOEFFECT, LEFTOVERS, MAIL, CHOICEBAND, LUM, WHITEHERB, MENTALHERB, SALAC, CHERI, LEPPA, ORAN,
 FIGY) = range(1, len(ITEMS))
PAR, SLP = 1, 5                           # gpu_engine/mechanics.py:16
ATTRACT = 128                             # gpu_engine/state.py ATTRACT
ATK = 0                                   # boosts index of Attack (gpu_engine/state.py: Atk, Def, SpA, SpD, Spe, Acc, Eva; no HP)


def fragment_doc():
    return json.loads((ROOT / 'gpu_engine' / 'ported' / 'm10.json').read_text(encoding='utf-8'))


def transition_metadata():
    """Thief Dark 40 (Gen 3), contact; Covet Normal 40, NO contact (data/mods/gen3/moves.ts:184-187); Recycle Normal
    Status, accuracy true, no snatch (data/mods/gen4/moves.ts:1122-1125)."""
    def row(name, power, typ, category, accuracy, flags, priority=0, pp=10):
        return dict(id=name, base_power=power, type=typ, source_type=TYPES[typ].title(), category=category, pp=pp,
                    accuracy=accuracy, priority=priority, flags=flags)
    pm = {'protect': 1, 'mirror': 1}
    rows = [None, row('struggle', 50, NORMAL, 'Physical', True, {'contact': 1}),
            row('splash', 0, NORMAL, 'Status', True, {}),
            row('tackle', 35, NORMAL, 'Physical', 95, dict(pm, contact=1)),
            row('batonpass', 0, NORMAL, 'Status', True, {'metronome': 1}, pp=40),
            row('trick', 0, PSYCHIC, 'Status', 100, dict(pm, metronome=1)),
            row('knockoff', 20, DARK, 'Physical', 100, dict(pm, contact=1, metronome=1), pp=20),
            row('thief', 40, DARK, 'Special', 100, dict(pm, contact=1, metronome=1)),   # Gen 3: Dark is special
            row('covet', 40, NORMAL, 'Physical', 100, dict(pm, metronome=1), pp=40),
            row('recycle', 0, NORMAL, 'Status', True, {'metronome': 1}),
            row('whirlwind', 0, NORMAL, 'Status', 100, {'mirror': 1, 'metronome': 1}, priority=-6, pp=20),
            row('protect', 0, NORMAL, 'Status', True, {}, priority=3)]
    vocab = dict(moves=MOVES, abilities=ABILITIES, items=ITEMS, natures=NATURES,
                 species=['_none', 'a', 'b', 'c', 'd', 'e', 'f'], types=TYPES)
    return {'vocabulary': vocab, 'moves': rows, 'type_chart': np.ones((17, 17)).tolist()}


def merge(*edits):
    out = {}
    for edit in edits:
        for field, writes in edit.items():
            out.setdefault(field, []).extend(writes)
    return out


HP = lambda side, hp, mon=0: {'hp': [((side, mon), hp)]}
ITEM = lambda side, item, mon=0: {'item': [((side, mon), item)]}
LAST = lambda side, item: {'last_item': [((side,), item)]}
STATUS = lambda side, status: {'status': [((side, 0), status)]}
FOE = lambda move: {'moves': [((1, 0, 0), move)]}
ABILITY = lambda side, ability: {'ability': [((side, 0), ability)]}
DROP = lambda side: {'boosts': [((side, 0, ATK), -1)]}
INFATUATED = lambda side: {'volatile': [((side, 0), ATTRACT)], 'attract_source': [((side, 0), 0)]}
ASLEEP = lambda side: {'status': [((side, 0), SLP)], 'status_counter': [((side, 0), 5)]}


class StepHarness:
    """step_with_chance on authored states (tests/test_gpu_engine_gen3_w19.py's harness over this batch's table)."""

    @classmethod
    def setUpClass(cls):
        import jax
        from gpu_engine import transition
        from gpu_engine.state import BattleState, empty_state
        cls.t, cls.State, cls.empty = transition, BattleState, staticmethod(empty_state)
        cls.table = transition.tables_from_metadata(transition_metadata())
        cls.step = staticmethod(jax.jit(transition.step_with_chance))

    def build(self, lanes):
        import jax.numpy as j
        n = len(lanes)
        s = self.empty(n, seed=2424)
        s = s._replace(hp=j.full_like(s.hp, 320), max_hp=j.full_like(s.max_hp, 320),
            stats=j.full_like(s.stats, 200).at[..., 0].set(320).at[:, 0, :, 5].set(301),
            level=j.full_like(s.level, 100), types=s.types.at[..., 0].set(NORMAL), base_types=s.base_types.at[..., 0].set(NORMAL),
            ability=j.full_like(s.ability, THICKFAT), base_ability=j.full_like(s.base_ability, THICKFAT),
            species=j.broadcast_to(j.arange(1, 7, dtype=j.int32), (n, 2, 6)),
            moves=j.full_like(s.moves, SPLASH), pp=j.full_like(s.pp, 10), done=j.zeros(n, bool),
            nature=j.full_like(s.nature, HARDY))
        arrays = {k: np.array(v) for k, v in s._asdict().items()}
        for lane, (move, edits) in enumerate(lanes):
            arrays['moves'][lane, 0, :, 0] = move
            for field, writes in edits.items():
                for index, value in writes:arrays[field][(lane,) + tuple(index)] = value
        arrays['base_types'] = arrays['types'].copy();arrays['base_ability'] = arrays['ability'].copy()
        return self.State(**{k: j.asarray(v, dtype=getattr(s, k).dtype) for k, v in arrays.items()})

    def chance(self, n):
        import jax.numpy as j
        d = np.zeros((n, 2, 12), np.int32);d[:, :, 1:3] = 99;d[:, :, 4] = 15;d[:, :, 5] = 15
        e = np.zeros((n, 2, 5), np.int32);e[:, :, 0] = 15
        z = j.zeros((n, 2), j.int32)
        return self.t.ChanceInputs(draws=j.asarray(d), phazing=z, secondary=j.full((n, 2), 99, j.int32), sleep_talk=z,
                                   entry_ties=z, initial_tie=j.zeros(n, j.int32), effect=j.asarray(e),
                                   shed_skin=z, random_power=z, residual_ties=j.zeros((n, 8), j.int32),
                                   item_pick=z)

    def play(self, s, chance=None, actions=None, step=None):
        import jax.numpy as j
        n = s.hp.shape[0]
        acts = j.zeros((n, 2), j.int32) if actions is None else j.asarray(actions, j.int32)
        out = (self.step if step is None else step)(s, acts, self.table, self.chance(n) if chance is None else chance)
        self.assertFalse(bool(np.asarray(out.invalid_actions).any()), np.asarray(out.invalid_actions))
        return out.state

    @staticmethod
    def at(s, name, side, mon=0):
        return np.asarray(getattr(s, name))[:, side, mon]

    @staticmethod
    def last(s, side):
        return np.asarray(s.last_item)[:, side]


# Source checks (no JAX) -------------------------------------------------------------------------------------------------
def _calls(tree, name):
    return [n for n in ast.walk(tree) if isinstance(n, ast.Call)
            and ((isinstance(n.func, ast.Name) and n.func.id == name)
                 or (isinstance(n.func, ast.Attribute) and n.func.attr == name))]


def _function(tree, name):
    return next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == name)


class SourceTests(unittest.TestCase):
    """Where last_item is written (handoff 7A A4-A6), from the code, no JAX."""

    @classmethod
    def setUpClass(cls):
        read = lambda name: (ROOT / 'gpu_engine' / name).read_text(encoding='utf-8')
        cls.transition = ast.parse(read('transition.py'))
        cls.infatuation = ast.parse(read('infatuation.py'))
        cls.secondary = ast.parse(read('secondary.py'))
        cls.state = ast.parse(read('state.py'))
        cls.entry, cls.baton = read('entry.py'), read('baton.py')

    def test_last_item_is_appended_after_crit_third_draws(self):
        battle = next(n for n in ast.walk(self.state) if isinstance(n, ast.ClassDef) and n.name == 'BattleState')
        names = tuple(s.target.id for s in battle.body if isinstance(s, ast.AnnAssign))
        self.assertEqual(names.count('last_item'), 1)
        at = names.index('crit_third_draws')
        self.assertEqual(names[at:at + 2], ('crit_third_draws', 'last_item'))

    def test_every_site_writes_through_its_own_mask(self):
        """_w24_record's callers: the I2 hook (3), Lum (5), White Herb (6), the status berry (1), Leppa (2), the pinch
        berry (4), and Lansat / Starf (9); each passes that site's own mask, never the W09 [B] union _w09_eaten."""
        masks = sorted(ast.unparse(c.args[3]) for c in _calls(self.transition, '_w24_record'))
        self.assertEqual(masks, sorted(['result.eaten', 'result.item != _w24_lum_before', 'used', 'cure.eaten',
                                        'leppa.eaten', 'item != _w24_pinch_before', '_w20.eaten']))
        for call in _calls(self.transition, '_w24_record') + _calls(self.transition, 'record_consumption'):
            self.assertNotIn('_w09_eaten', ast.unparse(call))

    def test_white_herb_pair_writes_in_the_same_replace(self):
        pair = _function(self.transition, '_white_herb_pair')
        writes = [k for c in _calls(pair, '_replace') for k in c.keywords if k.arg == 'last_item']
        self.assertTrue(any('consumed=used' in ast.unparse(w.value) for w in writes))

    def test_mental_herb_writes_in_the_shared_update(self):
        update = _function(self.infatuation, 'update')
        writes = [k for c in _calls(update, '_replace') for k in c.keywords if k.arg == 'last_item']
        self.assertEqual(len(writes), 1)
        self.assertEqual(ast.unparse(writes[0].value), 'item_transfer.record_at(state.last_item, side, held, consumed=herb)')

    def test_the_nested_lum_loop_writes(self):
        after = _function(self.secondary, 'after_status_event')
        calls = [ast.unparse(c) for c in _calls(after, 'record_at')]
        self.assertEqual(calls, ['record_at(state.last_item, side, old_item, consumed=consumed)'])

    def test_no_write_at_a_removal(self):
        """Knock Off, Thief / Covet, Trick and the knock-strip go through takeItem or a plain item write: no last_item."""
        self.assertNotIn('last_item', self.entry)
        self.assertNotIn('last_item', self.baton)
        lines = ast.unparse(self.transition).splitlines()
        for anchor in ('_knock_strip = ', '_drag_strip = ', '_take = item_transfer.take(', '_trick_own = '):
            found = [line for line in lines if line.strip().startswith(anchor)]
            self.assertEqual(len(found), 1, anchor)
            self.assertNotIn('last_item', found[0], anchor)
        writes = sorted(ast.unparse(k.value) for c in _calls(self.transition, '_replace') for k in c.keywords
                        if k.arg == 'last_item')
        # _w24_record's, _white_herb_pair's (and its device mid-state copy) and Recycle's: no other direct write.
        self.assertEqual(len(writes), 4, writes)
        self.assertTrue(all('record_' in w or '_recycle.last_item' in w or 'before.last_item' in w for w in writes), writes)

    def test_the_i2_hook_keeps_its_name_and_signature(self):
        hook = _function(self.transition, '_w19_i2_eat_site_hook')
        self.assertEqual([a.arg for a in hook.args.args], ['work', 'side', 'result'])


class FragmentTests(unittest.TestCase):
    """gpu_engine/ported/m10.json (reviewer ruling 6: exactly these admissions, no retirement)."""

    def test_members_refusals_and_no_retires(self):
        doc = fragment_doc()
        self.assertEqual((doc['schema'], doc['batch']), ('pokezero.ported.fragment.v1', 'W24'))
        self.assertEqual({e['id'] for e in doc['moves']}, {'thief', 'covet', 'recycle'})
        self.assertEqual({e['id'] for e in doc['items']}, {'mail'})
        self.assertEqual((doc['abilities'], doc['retires']), ([], []))
        self.assertEqual(doc['noop'], {'moves': [], 'abilities': [], 'items': []})

    def test_the_temporary_stick_refusal_is_retired_with_w18(self):
        """W18 (f_crit.json, crit_third) has landed: m10.json carries no temporary Stick/Transform conditional rules."""
        self.assertEqual(fragment_doc()['conditional'], [])

    def test_leppa_transform_refusal_is_preserved(self):
        """Reviewer ruling 6: W09's Leppa / Transform refusal (gpu_engine/ported/i1.json) stays; W24 retires nothing."""
        doc = json.loads((ROOT / 'gpu_engine' / 'ported' / 'i1.json').read_text(encoding='utf-8'))
        self.assertTrue(any('transform' in json.dumps(c) for c in doc.get('conditional', [])))


class StickTransformPoolTests(unittest.TestCase):
    """Now that W18 (f_crit.json, crit_third) has landed, Thief and Covet with Transform, Farfetch'd or Trick are
    admitted unconditionally through mechanics_guard.require_ported_pool."""

    @classmethod
    def setUpClass(cls):
        from gpu_engine import mechanics_guard, ported
        import test_gpu_engine_ported_refusal as refusal
        cls.guard, cls.ported = mechanics_guard, ported
        cls.plist = ported.load()
        cls.pool = refusal.Pool(cls.plist)
        cls.pool.vocabulary = refusal.vocabulary_for(cls.plist, *refusal.EXTRA, ('moves', 'transform'))
        cls.metadata = {'vocabulary': cls.pool.vocabulary}

    def arrays(self, teams):
        return dict(species=[[x.species for x in team] for team in teams],
                    types=[[list(x.types) for x in team] for team in teams],
                    moves=[[list(x.moves) for x in team] for team in teams],
                    item=[[x.item for x in team] for team in teams],
                    ability=[[x.ability for x in team] for team in teams])

    def test_a_thief_or_covet_holder_in_a_pool_with_transform_is_admitted_since_w18(self):
        for move in ('thief', 'covet'):
            with self.subTest(move=move):
                teams = [[self.pool.member(0, 0, moves=(move,))],
                         [self.pool.member(1, 0, species='ditto', moves=('transform',))]]
                self.guard.require_ported_pool(self.arrays(teams), self.metadata, context='unit:w24')

    def test_without_transform_the_holder_is_admitted(self):
        for move in ('thief', 'covet'):
            with self.subTest(move=move):
                teams = [[self.pool.member(0, 0, moves=(move,))], [self.pool.member(1, 0, moves=('tackle',))]]
                self.guard.require_ported_pool(self.arrays(teams), self.metadata, context='unit:w24')


# item_transfer, no step ---------------------------------------------------------------------------------------------------
@unittest.skipUnless(HAS_JAX, 'requires JAX')
class ItemTransferTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import jax.numpy as j
        from gpu_engine import item_transfer, items
        cls.j, cls.x = j, item_transfer
        cls.table = items.from_metadata(transition_metadata())

    def a(self, *values):
        return self.j.asarray(values, self.j.int32)

    def test_take_gates(self):
        x, a = self.x, self.a
        user, target = a(0, LEFTOVERS, 0, 0, 0), a(LEFTOVERS, ORAN, LEFTOVERS, MAIL, NOEFFECT)
        ability = a(THICKFAT, THICKFAT, STICKYHOLD, THICKFAT, THICKFAT)
        out = x.take(self.table, THIEF, user, target, ability, a(1, 1, 1, 1, 1), after_hit=self.j.ones(5, bool))
        self.assertEqual(np.asarray(out.taken).tolist(), [True, False, False, True, True])
        self.assertEqual(np.asarray(out.sticky_blocked).tolist(), [False, False, True, False, False])
        self.assertEqual(np.asarray(out.user_item).tolist(), [LEFTOVERS, LEFTOVERS, 0, MAIL, NOEFFECT])
        self.assertEqual(np.asarray(out.target_item).tolist(), [0, ORAN, LEFTOVERS, 0, 0])

    def test_take_needs_a_living_attacker_and_the_after_hit_gate(self):
        x, a = self.x, self.a
        out = x.take(self.table, COVET, a(0, 0, 0), a(ORAN, ORAN, ORAN), a(1, 1, 1), a(0, 5, 5),
                     after_hit=self.j.asarray([True, False, True]))
        self.assertEqual(np.asarray(out.taken).tolist(), [False, False, True])
        out = x.take(self.table, TACKLE, a(0), a(ORAN), a(1), a(5), after_hit=self.j.ones(1, bool))
        self.assertFalse(bool(np.asarray(out.taken)[0]))

    def test_trick_fails_with_mail_on_either_side_only(self):
        x, a = self.x, self.a
        fails = x.trick_fails(self.table, TRICK, a(MAIL, LEFTOVERS, LEFTOVERS, NOEFFECT), a(LEFTOVERS, MAIL, ORAN, ORAN))
        self.assertEqual(np.asarray(fails).tolist(), [True, True, False, False])
        self.assertFalse(bool(np.asarray(x.trick_fails(self.table, KNOCKOFF, a(MAIL), a(MAIL)))[0]))
        swap = x.trick_swap(self.table, TRICK, a(NOEFFECT, 0), a(ORAN, 0), hits=self.j.ones(2, bool))
        self.assertEqual(np.asarray(swap.user_item).tolist(), [ORAN, 0])
        self.assertEqual(np.asarray(swap.target_item).tolist(), [NOEFFECT, 0])
        self.assertEqual(np.asarray(swap.failed).tolist(), [False, True])

    def test_recycle(self):
        x, a = self.x, self.a
        out = x.recycle(self.table, RECYCLE, a(0, LEFTOVERS, 0, 0), a(ORAN, ORAN, 0, ORAN),
                        eligible=self.j.asarray([True, True, True, False]))
        self.assertEqual(np.asarray(out.item).tolist(), [ORAN, LEFTOVERS, 0, 0])
        self.assertEqual(np.asarray(out.last_item).tolist(), [0, ORAN, 0, ORAN])
        self.assertEqual(np.asarray(out.restored).tolist(), [True, False, False, False])
        self.assertEqual(np.asarray(out.failed).tolist(), [False, True, True, False])

    def test_record_consumption_and_record_at(self):
        x, a = self.x, self.a
        got = x.record_consumption(a(FIGY, FIGY, FIGY), a(ORAN, ORAN, 0), consumed=self.j.asarray([True, False, True]))
        self.assertEqual(np.asarray(got).tolist(), [ORAN, FIGY, FIGY])
        leaf = self.j.asarray([[FIGY, LUM], [0, 0]], self.j.int32)
        got = x.record_at(leaf, 1, a(ORAN, ORAN), consumed=self.j.asarray([True, False]))
        self.assertEqual(np.asarray(got).tolist(), [[FIGY, ORAN], [0, 0]])

    def test_the_consumed_column(self):
        consumed = np.asarray(self.table.consumed)
        self.assertEqual([ITEMS[i] for i in np.flatnonzero(consumed)],
                         ['lumberry', 'whiteherb', 'mentalherb', 'salacberry', 'cheriberry', 'leppaberry', 'oranberry',
                          'figyberry'])
        self.assertFalse(consumed[NOEFFECT])     # id 1 is never eaten or used, so never recyclable


# Through the real step -----------------------------------------------------------------------------------------------------
@unittest.skipUnless(HAS_JAX, 'requires JAX')
class EatSiteTests(StepHarness, unittest.TestCase):
    """Each site writes last_item[side] = the eaten id on that side only; the other position is unchanged."""

    def check(self, lanes, side, item):
        s = self.play(self.build(lanes))
        self.assertEqual(self.at(s, 'item', side).tolist(), [0] * len(lanes))
        self.assertEqual(self.last(s, side).tolist(), [item] * len(lanes))
        self.assertEqual(self.last(s, 1 - side).tolist(), [0] * len(lanes))

    def test_last_item_status_berry_and_persim(self):          # site 1 (Persim: the same mask, cure.eaten)
        self.check([(SPLASH, merge(ITEM(0, CHERI), STATUS(0, PAR)))], 0, CHERI)
        self.check([(SPLASH, merge(ITEM(1, CHERI), STATUS(1, PAR)))], 1, CHERI)

    def test_last_item_leppa(self):                            # site 2
        lane = merge(ITEM(0, LEPPA), {'moves': [((0, 0, 1), TACKLE)], 'pp': [((0, 0, 1), 0)]})
        self.check([(SPLASH, lane)], 0, LEPPA)

    def test_last_item_i2_eat_site_hook(self):                 # site 3 (Oran; Figy at a neutral nature)
        self.check([(SPLASH, merge(ITEM(0, ORAN), HP(0, 160))), (SPLASH, merge(ITEM(0, ORAN), HP(0, 100)))], 0, ORAN)
        self.check([(SPLASH, merge(ITEM(1, FIGY), HP(1, 160)))], 1, FIGY)

    def test_last_item_pinch(self):                            # site 4
        self.check([(SPLASH, merge(ITEM(0, SALAC), HP(0, 80)))], 0, SALAC)

    def test_last_item_lum_aftersetstatus_and_update(self):    # site 5 (the Update path; site 8 is the pod proof's)
        self.check([(SPLASH, merge(ITEM(0, LUM), STATUS(0, PAR)))], 0, LUM)
        self.check([(SPLASH, merge(ITEM(1, LUM), STATUS(1, PAR)))], 1, LUM)

    def test_last_item_white_herb_aftermove_switchin_residual(self):   # site 6 (AfterMove)
        self.check([(SPLASH, merge(ITEM(0, WHITEHERB), DROP(0)))], 0, WHITEHERB)

    def test_last_item_mental_herb(self):                      # site 7, the Update caller
        self.check([(SPLASH, merge(ITEM(0, MENTALHERB), INFATUATED(0)))], 0, MENTALHERB)

    def test_no_eat_leaves_the_leaf(self):
        lanes = [(SPLASH, merge(ITEM(0, ORAN), HP(0, 161), LAST(0, FIGY))), (SPLASH, merge(ITEM(0, LEFTOVERS), HP(0, 100)))]
        s = self.play(self.build(lanes))
        self.assertEqual(self.last(s, 0).tolist(), [FIGY, 0])

    def test_second_eat_overwrites(self):
        """A later eat replaces the earlier id (Lum over an earlier Figy)."""
        s = self.play(self.build([(SPLASH, merge(ITEM(0, LUM), STATUS(0, PAR), LAST(0, FIGY)))]))
        self.assertEqual(self.last(s, 0).tolist(), [LUM])


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class RemovalNegativeTests(StepHarness, unittest.TestCase):
    """Not vacuous: in each lane the item really leaves its holder, and last_item stays 0."""

    def test_knock_off_does_not_write(self):
        s = self.play(self.build([(KNOCKOFF, ITEM(1, ORAN))]))
        self.assertEqual(self.at(s, 'item', 1).tolist(), [0])
        self.assertEqual(np.asarray(s.last_item).tolist(), [[0, 0]])

    def test_thief_covet_do_not_write(self):
        s = self.play(self.build([(THIEF, ITEM(1, LEFTOVERS)), (COVET, ITEM(1, ORAN))]))
        self.assertEqual(self.at(s, 'item', 1).tolist(), [0, 0])
        self.assertEqual(self.at(s, 'item', 0).tolist(), [LEFTOVERS, ORAN])
        self.assertEqual(np.asarray(s.last_item).tolist(), [[0, 0], [0, 0]])

    def test_trick_does_not_write(self):
        s = self.play(self.build([(TRICK, merge(ITEM(0, FIGY), ITEM(1, LEFTOVERS)))]))
        self.assertEqual((self.at(s, 'item', 0).tolist(), self.at(s, 'item', 1).tolist()), ([LEFTOVERS], [FIGY]))
        self.assertEqual(np.asarray(s.last_item).tolist(), [[0, 0]])

    def test_knock_strip_on_switch_in_does_not_write(self):
        lane = merge(ITEM(0, LEFTOVERS, mon=1), {'item_knocked': [((0, 1), True)]})
        s = self.play(self.build([(SPLASH, lane)]), actions=[[4, 0]])
        self.assertEqual(int(np.asarray(s.active)[0, 0]), 1)
        self.assertEqual(self.at(s, 'item', 0, mon=1).tolist(), [0])
        self.assertEqual(np.asarray(s.last_item).tolist(), [[0, 0]])

    def test_union_mask_mutant_fails(self):
        """Side 0 eats its Oran at the residual while knocking off side 1's Leftovers in the same step. The real step
        writes [ORAN, 0]. Mutant A (a step-level item diff: every item that left its holder) gives [ORAN, LEFTOVERS];
        mutant B (a row-union mask: when one side consumes, both positions record their pre-site item), run through the
        real step EAGERLY (jax.disable_jit: a fresh jax.jit of the same function can reuse the real program's cached
        trace), also disagrees. The expectation tells each apart from the engine."""
        import jax
        from gpu_engine import item_transfer
        lanes = [(KNOCKOFF, merge(ITEM(0, ORAN), HP(0, 160), ITEM(1, LEFTOVERS))),
                 (SPLASH, merge(ITEM(0, ORAN), HP(0, 160), ITEM(1, LEFTOVERS)))]
        before = self.build(lanes)
        s = self.play(before)
        want = [[ORAN, 0], [ORAN, 0]]
        self.assertEqual(np.asarray(s.last_item).tolist(), want)
        pre, post = np.asarray(before.item)[:, :, 0], np.asarray(s.item)[:, :, 0]
        mutant_a = np.where((pre > 0) & (post != pre), pre, np.asarray(before.last_item))
        self.assertNotEqual(mutant_a.tolist(), want)
        t = self.t
        real = t._w24_record

        def union(state, side, item_before, consumed):
            rows = np.arange(state.hp.shape[0])
            state = real(state, side, item_before, consumed)
            other = 1 - side
            held = state.item[rows, other, state.active[rows, other]]
            return state._replace(last_item=item_transfer.record_at(state.last_item, other, held, consumed=consumed))
        t._w24_record = union
        try:
            with jax.disable_jit():
                mutant_b = self.play(self.build(lanes), step=t.step_with_chance)
        finally:
            t._w24_record = real
        self.assertNotEqual(np.asarray(mutant_b.last_item).tolist(), want)


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class PositionTests(StepHarness, unittest.TestCase):
    """lastItem belongs to the active POSITION in Gen 3 (sim/battle-actions.ts:147-150): a switch-in inherits it."""

    def test_position_semantics(self):
        lanes = [(SPLASH, LAST(0, ORAN)), (BATONPASS, LAST(0, ORAN))]
        s = self.play(self.build(lanes), actions=[[4, 0], [0, 0]])
        self.assertEqual(self.last(s, 0).tolist(), [ORAN, ORAN])
        self.assertEqual(self.last(s, 1).tolist(), [0, 0])

    def test_faint_replacement_keeps_the_position_value(self):
        s = self.build([(TACKLE, merge(HP(1, 1), LAST(1, LUM)))])
        s = self.play(s)
        self.assertEqual(self.last(s, 1).tolist(), [LUM])


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class RecycleTests(StepHarness, unittest.TestCase):
    def test_recycle_after_consumption(self):
        """Turn 1: Recycle fails (Oran held), Oran eaten at the residual. Turn 2: Recycle restores it, last_item 0."""
        s = self.play(self.build([(RECYCLE, merge(ITEM(0, ORAN), HP(0, 160)))]))
        self.assertEqual((self.at(s, 'item', 0).tolist(), self.last(s, 0).tolist()), ([0], [ORAN]))
        s = self.play(s)
        self.assertEqual((self.at(s, 'item', 0).tolist(), self.last(s, 0).tolist()), ([ORAN], [0]))

    def test_recycle_fails_with_an_item_held_or_no_last_item(self):
        s = self.play(self.build([(RECYCLE, merge(ITEM(0, LEFTOVERS), LAST(0, ORAN))), (RECYCLE, {})]))
        self.assertEqual(self.at(s, 'item', 0).tolist(), [LEFTOVERS, 0])
        self.assertEqual(self.last(s, 0).tolist(), [ORAN, 0])

    def test_recycle_after_theft_or_knock_off(self):
        """Theft and Knock Off never write lastItem: with no earlier history Recycle fails; with an earlier eat it
        restores THAT earlier item (reviewer correction 9)."""
        lanes = [(RECYCLE, merge(ITEM(0, ORAN), FOE(KNOCKOFF))),
                 (RECYCLE, merge(ITEM(0, ORAN), FOE(THIEF))),
                 (RECYCLE, merge(ITEM(0, ORAN), FOE(KNOCKOFF), LAST(0, FIGY))),
                 (RECYCLE, merge(ITEM(0, ORAN), FOE(THIEF), LAST(0, FIGY)))]
        s = self.play(self.build(lanes))
        self.assertEqual(self.at(s, 'item', 0).tolist(), [0, 0, 0, 0])
        self.assertEqual(self.last(s, 0).tolist(), [0, 0, FIGY, FIGY])
        s = self.play(s._replace(moves=s.moves.at[:, 1, 0, 0].set(SPLASH)))   # the foe stands still on turn 2
        self.assertEqual(self.at(s, 'item', 0).tolist(), [0, 0, FIGY, FIGY])
        self.assertEqual(self.last(s, 0).tolist(), [0, 0, 0, 0])

    def test_the_restored_items_start(self):
        """A restored White Herb is used at once on a negative stage (setItem's Start), writing last_item again."""
        s = self.play(self.build([(RECYCLE, merge(LAST(0, WHITEHERB), DROP(0))), (RECYCLE, LAST(0, WHITEHERB))]))
        self.assertEqual(self.at(s, 'item', 0).tolist(), [0, WHITEHERB])
        self.assertEqual(self.last(s, 0).tolist(), [WHITEHERB, 0])
        self.assertEqual(np.asarray(s.boosts)[0, 0, 0, ATK], 0)

    def test_second_eat_same_turn_overwrites(self):
        """Eat, Recycle, eat again: the second eat writes the id again (not 0)."""
        s = self.play(self.build([(RECYCLE, merge(ITEM(0, ORAN), HP(0, 160)))]))
        s = s._replace(hp=s.hp.at[:, 0, 0].set(100))
        s = self.play(s)
        self.assertEqual((self.at(s, 'item', 0).tolist(), self.last(s, 0).tolist()), ([0], [ORAN]))
        self.assertEqual(self.at(s, 'hp', 0).tolist(), [110])

    def test_noeffect_id1_is_never_recyclable(self):
        s = self.play(self.build([(KNOCKOFF, ITEM(1, NOEFFECT))]))
        self.assertEqual((self.at(s, 'item', 1).tolist(), self.last(s, 1).tolist()), ([0], [0]))


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class ThiefCovetTests(StepHarness, unittest.TestCase):
    def test_thief_covet_empty_hand_and_held_item(self):
        lanes = [(THIEF, ITEM(1, ORAN)), (COVET, ITEM(1, ORAN)), (THIEF, merge(ITEM(0, LEFTOVERS), ITEM(1, ORAN))),
                 (THIEF, {})]
        s = self.play(self.build(lanes))
        self.assertEqual(self.at(s, 'item', 0).tolist(), [ORAN, ORAN, LEFTOVERS, 0])
        self.assertEqual(self.at(s, 'item', 1).tolist(), [0, 0, ORAN, 0])

    def test_thief_covet_sticky_hold_and_substitute(self):
        lanes = [(THIEF, merge(ITEM(1, ORAN), ABILITY(1, STICKYHOLD))),
                 (COVET, merge(ITEM(1, ORAN), {'substitute_hp': [((1, 0), 80)]}))]
        s = self.play(self.build(lanes))
        self.assertEqual(self.at(s, 'item', 0).tolist(), [0, 0])
        self.assertEqual(self.at(s, 'item', 1).tolist(), [ORAN, ORAN])

    def test_thief_covet_kod_target_still_loses_its_item(self):
        s = self.play(self.build([(THIEF, merge(ITEM(1, LEFTOVERS), HP(1, 1)))]))
        self.assertEqual(self.at(s, 'hp', 1).tolist(), [0])
        self.assertEqual((self.at(s, 'item', 0).tolist(), self.at(s, 'item', 1).tolist()), ([LEFTOVERS], [0]))

    def test_thief_covet_protect(self):
        """Written at the wave-10 integration (the W24 patch skipped it). Lanes 0-1: the foe Protects, so nothing hits and
        nothing is taken. Lanes 2-3 (controls): the same Thief / Covet against Splash hits and takes the item."""
        lanes = [(move, merge(ITEM(1, ORAN), FOE(foe))) for foe in (PROTECT, SPLASH) for move in (THIEF, COVET)]
        s = self.play(self.build(lanes))
        self.assertEqual((self.at(s, 'hp', 1) == 320).tolist(), [True, True, False, False])
        self.assertEqual(self.at(s, 'item', 0).tolist(), [0, 0, ORAN, ORAN])
        self.assertEqual(self.at(s, 'item', 1).tolist(), [ORAN, ORAN, 0, 0])
        self.assertEqual(np.asarray(s.last_item).tolist(), [[0, 0]] * 4)

    def test_thief_covet_attacker_at_zero_hp(self):
        """AfterHit needs the attacker's HP (sim/battle-actions.ts:1184); the step reaches 0 HP only through recoil or a
        contact ability, so the gate is checked on item_transfer.take (ItemTransferTests) and in the pod proof."""
        from gpu_engine import item_transfer
        import jax.numpy as j
        out = item_transfer.take(self.table.items, THIEF, j.asarray([0]), j.asarray([ORAN]), j.asarray([THICKFAT]),
                                 j.asarray([0]), after_hit=j.asarray([True]))
        self.assertFalse(bool(np.asarray(out.taken)[0]))

    def test_choice_lock_of_the_original_caller(self):
        s = self.play(self.build([(THIEF, ITEM(1, CHOICEBAND)), (COVET, ITEM(1, CHOICEBAND))]))
        self.assertEqual(self.at(s, 'item', 0).tolist(), [CHOICEBAND, CHOICEBAND])
        self.assertEqual(self.at(s, 'choice_move', 0).tolist(), [THIEF, COVET])

    def test_received_white_herb_start(self):
        s = self.play(self.build([(COVET, merge(ITEM(1, WHITEHERB), DROP(0)))]))
        self.assertEqual((self.at(s, 'item', 0).tolist(), self.last(s, 0).tolist()), ([0], [WHITEHERB]))

    def test_covet_is_not_contact_in_gen3(self):
        covet = next(r for r in transition_metadata()['moves'][1:] if r['id'] == 'covet')
        self.assertNotIn('contact', covet['flags'])


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class MailTests(StepHarness, unittest.TestCase):
    def test_mail_trick_fails_either_side(self):
        lanes = [(TRICK, merge(ITEM(0, MAIL), ITEM(1, LEFTOVERS))), (TRICK, merge(ITEM(0, LEFTOVERS), ITEM(1, MAIL))),
                 (TRICK, merge(ITEM(0, LEFTOVERS), ITEM(1, ORAN)))]
        s = self.play(self.build(lanes))
        self.assertEqual(self.at(s, 'item', 0).tolist(), [MAIL, LEFTOVERS, ORAN])
        self.assertEqual(self.at(s, 'item', 1).tolist(), [LEFTOVERS, MAIL, LEFTOVERS])

    def test_mail_thief_covet_knock_off_take_it(self):
        s = self.play(self.build([(THIEF, ITEM(1, MAIL)), (COVET, ITEM(1, MAIL)), (KNOCKOFF, ITEM(1, MAIL))]))
        self.assertEqual(self.at(s, 'item', 0).tolist(), [MAIL, MAIL, 0])
        self.assertEqual(self.at(s, 'item', 1).tolist(), [0, 0, 0])
        self.assertEqual(np.asarray(s.last_item).tolist(), [[0, 0]] * 3)


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class NoEffectTests(StepHarness, unittest.TestCase):
    def test_noeffect_id1_stolen_stays_1_and_trick_swaps_it(self):
        s = self.play(self.build([(THIEF, ITEM(1, NOEFFECT)), (TRICK, merge(ITEM(0, NOEFFECT), ITEM(1, ORAN))),
                                  (THIEF, merge(ITEM(0, NOEFFECT), ITEM(1, ORAN)))]))
        self.assertEqual(self.at(s, 'item', 0).tolist(), [NOEFFECT, ORAN, NOEFFECT])
        self.assertEqual(self.at(s, 'item', 1).tolist(), [0, NOEFFECT, ORAN])   # a held id 1 blocks theft
        self.assertEqual(np.asarray(s.last_item).tolist(), [[0, 0]] * 3)


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class WhiteHerbPairTests(StepHarness, unittest.TestCase):
    """Review fix 6: _white_herb_pair (site 6, the pair form) run dynamically. POD-ONLY (JAX step; not run here).
    The function itself on authored rows (each position's own mask, never a row union), then each caller form through the
    real step: the switch-in (an Intimidate entrant's drop), the residual (no AfterMove or switch-in this turn) and a
    received White Herb at Trick."""

    def test_the_pair_writes_each_position_from_its_own_mask(self):
        import jax.numpy as j
        lanes = [(SPLASH, merge(ITEM(0, WHITEHERB), DROP(0), ITEM(1, WHITEHERB), DROP(1), LAST(0, FIGY))),
                 (SPLASH, merge(ITEM(0, WHITEHERB), ITEM(1, WHITEHERB), DROP(1), LAST(0, FIGY))),
                 (SPLASH, merge(ITEM(0, WHITEHERB), DROP(0), ITEM(1, WHITEHERB), DROP(1)))]
        s, used = self.t._white_herb_pair(self.build(lanes), self.table, 0, j.asarray([True, True, False]))
        self.assertEqual(np.asarray(used).tolist(), [[True, True], [False, True], [False, False]])
        # Lane 1: side 0 holds a White Herb with no drop, so its FIGY history stands (a row union would overwrite it).
        self.assertEqual(np.asarray(s.last_item).tolist(), [[WHITEHERB, WHITEHERB], [FIGY, WHITEHERB], [0, 0]])
        self.assertEqual(np.asarray(s.item)[:, :, 0].tolist(), [[0, 0], [WHITEHERB, 0], [WHITEHERB, WHITEHERB]])

    def test_the_switch_in_form(self):
        """Side 0 switches in bench slot 1; side 1 Tackles the entrant. Lane 0 (control): no Intimidate, no herb. Lane 1:
        an Intimidate entrant and a White Herb holder: the switch-in pair restores the drop BEFORE the Tackle (the same
        damage as the control) and records the herb. Lane 2: Intimidate, no herb: the drop stands (less damage)."""
        intimidate = {'ability': [((0, 1), INTIMIDATE)]}
        lanes = [(SPLASH, FOE(TACKLE)), (SPLASH, merge(FOE(TACKLE), intimidate, ITEM(1, WHITEHERB))),
                 (SPLASH, merge(FOE(TACKLE), intimidate))]
        s = self.play(self.build(lanes), actions=[[4, 0]] * 3)
        self.assertEqual(np.asarray(s.active)[:, 0].tolist(), [1, 1, 1])
        hp = self.at(s, 'hp', 0, mon=1)
        self.assertLess(int(hp[0]), 320)
        self.assertEqual(int(hp[1]), int(hp[0]))
        self.assertGreater(int(hp[2]), int(hp[0]))
        self.assertEqual(np.asarray(s.boosts)[:, 1, 0, ATK].tolist(), [0, 0, -1])
        self.assertEqual(self.at(s, 'item', 1).tolist(), [0, 0, 0])
        self.assertEqual(np.asarray(s.last_item).tolist(), [[0, 0], [0, WHITEHERB], [0, 0]])

    def test_the_residual_form(self):
        """Both actives asleep: no move passes BeforeMove (no AfterMove) and nothing switches in, so the residual pair
        (order 29) is the trigger. Lane 1 (control): no drop, the herb stays held."""
        lanes = [(SPLASH, merge(ITEM(0, WHITEHERB), DROP(0), ASLEEP(0), ASLEEP(1))),
                 (SPLASH, merge(ITEM(0, WHITEHERB), ASLEEP(0), ASLEEP(1)))]
        s = self.play(self.build(lanes))
        self.assertEqual(self.at(s, 'status', 0).tolist(), [SLP, SLP])
        self.assertEqual(np.asarray(s.boosts)[:, 0, 0, ATK].tolist(), [0, 0])
        self.assertEqual(self.at(s, 'item', 0).tolist(), [0, WHITEHERB])
        self.assertEqual(np.asarray(s.last_item).tolist(), [[WHITEHERB, 0], [0, 0]])

    def test_the_trick_received_form(self):
        """Side 0 Tricks its White Herb to side 1, which has a drop and never held a herb: the received item's Start runs at
        once (the pair at Trick's onHit, target first) and side 1's position records it; side 0's does not. The AfterMove
        trigger would give the same end state, so the pair-level test above pins the pair's own write."""
        s = self.play(self.build([(TRICK, merge(ITEM(0, WHITEHERB), ITEM(1, LEFTOVERS), DROP(1)))]))
        self.assertEqual((self.at(s, 'item', 0).tolist(), self.at(s, 'item', 1).tolist()), ([LEFTOVERS], [0]))
        self.assertEqual(np.asarray(s.boosts)[:, 1, 0, ATK].tolist(), [0])
        self.assertEqual(np.asarray(s.last_item).tolist(), [[0, WHITEHERB]])


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class CompletedEntryTests(StepHarness, unittest.TestCase):
    """Review fix 6: the position keeps its value through an entry that actually completes. POD-ONLY (JAX step)."""

    def test_baton_pass_completes_and_the_recipient_keeps_the_position_value(self):
        paused = self.play(self.build([(BATONPASS, LAST(0, ORAN))]))
        self.assertEqual(np.asarray(paused.pending_residual).tolist(), [True])
        s = self.play(paused, actions=[[4, 0]])
        self.assertEqual(np.asarray(s.active)[:, 0].tolist(), [1])
        self.assertEqual(np.asarray(s.pending_residual).tolist(), [False])
        self.assertEqual(np.asarray(s.last_item).tolist(), [[ORAN, 0]])

    def test_a_faint_replacement_enters_and_keeps_the_position_value(self):
        one = self.play(self.build([(TACKLE, merge(HP(1, 1), LAST(1, LUM)))]))
        self.assertEqual(self.at(one, 'hp', 1).tolist(), [0])
        two = self.play(one, actions=[[0, 4]])
        self.assertEqual(np.asarray(two.active)[:, 1].tolist(), [1])
        self.assertEqual(self.at(two, 'hp', 1, mon=1).tolist(), [320])
        self.assertEqual(np.asarray(two.last_item).tolist(), [[0, LUM]])

    def test_drag_in_keeps_the_position_value(self):
        """Side 0's Whirlwind (priority -6, after side 1's Splash) drags side 1's bench slot 1 in (phazing roll 0)."""
        s = self.play(self.build([(WHIRLWIND, LAST(1, LUM))]))
        self.assertEqual(np.asarray(s.active)[:, 1].tolist(), [1])
        self.assertEqual(np.asarray(s.last_item).tolist(), [[0, LUM]])

    def test_drag_strip_is_no_consumption(self):
        """A knocked-off bench Pokemon holding a received Leftovers is dragged in and stripped (the engine's
        stripped_on_switch_in record): the item really leaves, and last_item is not written (the position's FIGY stands)."""
        lanes = [(WHIRLWIND, merge(ITEM(1, LEFTOVERS, mon=1), {'item_knocked': [((1, 1), True)]})),
                 (WHIRLWIND, merge(ITEM(1, LEFTOVERS, mon=1), {'item_knocked': [((1, 1), True)]}, LAST(1, FIGY)))]
        s = self.play(self.build(lanes))
        self.assertEqual(np.asarray(s.active)[:, 1].tolist(), [1, 1])
        self.assertEqual(self.at(s, 'item', 1, mon=1).tolist(), [0, 0])
        self.assertEqual(np.asarray(s.last_item).tolist(), [[0, 0], [0, FIGY]])


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class EngineMaskMutantTests(StepHarness, unittest.TestCase):
    """Review fix 6: ENGINE-level mutants of the eat-site write, through a freshly traced real step. POD-ONLY (JAX step).
    Lane 0: side 0 eats its Oran at the residual while its Knock Off removed side 1's real Leftovers in the SAME step.
    Lane 1: the same without the Knock Off. The engine writes [ORAN, 0] on both. Each mutant patches the site helper
    (transition._w24_record) to write from (C) a step-level item diff (every item that left its holder since the step
    began) or (D) the site's [B] row mask on both positions, each from the step's starting items; both must fail, and
    lane 0 (the two-sided scenario) is where they record the knocked-off Leftovers. Mutant runs are EAGER
    (jax.disable_jit), as in tests/test_gpu_engine_gen3_int_wave1_cross.py: a fresh jax.jit of the same function can
    reuse the real program's cached trace, and a mutant program must never be cached for later tests."""
    LANES = [(KNOCKOFF, merge(ITEM(0, ORAN), HP(0, 160), ITEM(1, LEFTOVERS))),
             (SPLASH, merge(ITEM(0, ORAN), HP(0, 160), ITEM(1, LEFTOVERS)))]
    WANT = [[ORAN, 0], [ORAN, 0]]

    def test_the_real_step(self):
        s = self.play(self.build(self.LANES))
        self.assertEqual(self.at(s, 'item', 1).tolist(), [0, LEFTOVERS])       # lane 0: the Leftovers really left
        self.assertEqual(self.at(s, 'item', 0).tolist(), [0, 0])               # both Orans eaten
        self.assertEqual(np.asarray(s.last_item).tolist(), self.WANT)

    def test_step_level_diff_and_row_union_mutants_fail(self):
        import jax
        import jax.numpy as j
        from gpu_engine import item_transfer
        t = self.t
        real = t._w24_record
        start = j.asarray(np.asarray(self.build(self.LANES).item))

        def diff(state, side, item_before, consumed):
            state = real(state, side, item_before, consumed)
            rows = j.arange(state.hp.shape[0])
            for s in (0, 1):
                act = state.active[rows, s]
                was, now = start[rows, s, act], state.item[rows, s, act]
                gone = j.asarray(consumed) & (was > 0) & (now != was)
                state = state._replace(last_item=state.last_item.at[rows, s].set(
                    j.where(gone, was, state.last_item[rows, s])))
            return state

        def union(state, side, item_before, consumed):
            state = real(state, side, item_before, consumed)
            rows = j.arange(state.hp.shape[0])
            other = 1 - side
            was = start[rows, other, state.active[rows, other]]
            return state._replace(last_item=item_transfer.record_at(state.last_item, other, was, consumed=consumed))

        for name, mutant in (('C step-level item diff', diff), ('D row-union mask', union)):
            with self.subTest(mutant=name):
                t._w24_record = mutant
                try:
                    with jax.disable_jit():
                        out = self.play(self.build(self.LANES), step=t.step_with_chance)
                finally:
                    t._w24_record = real
                got = np.asarray(out.last_item).tolist()
                self.assertEqual(got[0], [ORAN, LEFTOVERS])
                self.assertNotEqual(got, self.WANT)
        self.assertIs(t._w24_record, real)


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class MultihitCrossTests(w05.W05Harness, unittest.TestCase):
    """W05 x W24 (owed by the W24 patch, written at the wave-10 integration): an item consumed at a hit's own Update inside
    a multi-hit move is recorded for its holder's position. Harness, lanes and rolls of tests/test_gpu_engine_gen3_w05.py
    (Arm Thrust, two hits: col0 0; hit 1's contact roll is phazing[0], hit 2's multihit col 12). Not run by its author."""

    def test_mental_herb_between_hits_is_recorded(self):
        """0 both rolls infatuate: the herb is used at hit 1's Update, hit 2 infatuates again; 1 the second only; 2 neither
        (control: herb kept, nothing recorded)."""
        lane = w05.merge(w05.MALE_FEMALE, w05.item(0, w05.MENTALHERB), w05.ability(1, w05.CUTECHARM))
        mh = w05.multihit_rows(3, {0: 0, 12: [0, 0, 59]})
        out = self.play(self.build([(w05.ARMTHRUST, lane)] * 3), self.chance(3, mh=mh, phazing=[0, 59, 59]))
        self.assertEqual(self.at(out, 'item', 0).tolist(), [0, 0, w05.MENTALHERB])
        self.assertEqual(np.asarray(out.last_item).tolist(), [[w05.MENTALHERB, 0], [w05.MENTALHERB, 0], [0, 0]])

    def test_lum_between_hits_is_recorded(self):
        """Static: 0 both rolls paralyse (Lum eaten at hit 1, paralysed again at hit 2); 1 neither (control)."""
        lane = w05.merge(w05.foe_ability(w05.STATIC), w05.item(0, w05.LUM))
        mh = w05.multihit_rows(2, {0: 0, 12: [0, 59]})
        out = self.play(self.build([(w05.ARMTHRUST, lane)] * 2), self.chance(2, mh=mh, phazing=[0, 59]))
        self.assertEqual(self.at(out, 'status', 0).tolist(), [self.m.PAR, self.m.NONE])
        self.assertEqual(self.at(out, 'item', 0).tolist(), [0, w05.LUM])
        self.assertEqual(np.asarray(out.last_item).tolist(), [[w05.LUM, 0], [0, 0]])


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class BerryCrossTests(StepHarness, unittest.TestCase):
    """W09 x W24 and W19 x W24 (owed by the W24 patch, written at the wave-10 integration): each berry batch reads the item
    W24 moved earlier in the SAME turn (WIRE-RULINGS X18), and each eat is recorded for its own position. Not run by its
    author."""

    def test_both_sides_eat_in_one_residual_heal_event(self):
        """Residual 10/4: both actives eat in one event pair, side 0 first (lane 0) or at equal Speed (lane 1). Oran heals
        10, Figy 320 // 8 = 40 (Hardy: no confusion). Lane 2 (control): only side 1 is at half HP."""
        both = merge(ITEM(0, ORAN), HP(0, 160), ITEM(1, FIGY), HP(1, 160))
        lanes = [(SPLASH, both), (SPLASH, merge(both, {'stats': [((0, 0, 5), 200)]})),
                 (SPLASH, merge(ITEM(0, ORAN), HP(0, 161), ITEM(1, FIGY), HP(1, 160)))]
        s = self.play(self.build(lanes))
        self.assertEqual(self.at(s, 'hp', 0).tolist(), [170, 170, 161])
        self.assertEqual(self.at(s, 'hp', 1).tolist(), [200, 200, 200])
        self.assertEqual(self.at(s, 'item', 0).tolist(), [0, 0, ORAN])
        self.assertEqual(self.at(s, 'item', 1).tolist(), [0, 0, 0])
        self.assertEqual(np.asarray(s.last_item).tolist(), [[ORAN, FIGY], [ORAN, FIGY], [0, FIGY]])

    def test_a_stolen_oran_is_eaten_by_the_thief_at_the_same_turns_residual(self):
        """Lanes 0-1: Thief / Covet take the Oran, and the taker (160 HP) eats it at 10/4: recorded for the taker only. Lane
        2 (control): the taker is above half HP and keeps it."""
        lanes = [(THIEF, merge(ITEM(1, ORAN), HP(0, 160))), (COVET, merge(ITEM(1, ORAN), HP(0, 160))),
                 (THIEF, merge(ITEM(1, ORAN), HP(0, 161)))]
        s = self.play(self.build(lanes))
        self.assertEqual(self.at(s, 'hp', 0).tolist(), [170, 170, 161])
        self.assertEqual(self.at(s, 'item', 0).tolist(), [0, 0, ORAN])
        self.assertEqual(self.at(s, 'item', 1).tolist(), [0, 0, 0])
        self.assertEqual(np.asarray(s.last_item).tolist(), [[ORAN, 0], [ORAN, 0], [0, 0]])

    def test_a_tricked_cheri_is_eaten_by_its_receiver(self):
        """Side 0 Tricks its Cheri to the paralysed side 1, which eats it at the action's Update: recorded for side 1 only.
        Lane 1 (control): a healthy receiver keeps it."""
        swap = merge(ITEM(0, CHERI), ITEM(1, LEFTOVERS))
        s = self.play(self.build([(TRICK, merge(swap, STATUS(1, PAR))), (TRICK, swap)]))
        self.assertEqual(self.at(s, 'item', 0).tolist(), [LEFTOVERS, LEFTOVERS])
        self.assertEqual(self.at(s, 'item', 1).tolist(), [0, CHERI])
        self.assertEqual(self.at(s, 'status', 1).tolist(), [0, 0])
        self.assertEqual(np.asarray(s.last_item).tolist(), [[0, CHERI], [0, 0]])


class OwedCrossTests(unittest.TestCase):
    """The cross test W24 still owes. The component runner fails on any skip, so the debt is a check that turns red when the
    owing batch lands, not a skip."""

    def test_w18_stick_delivery_is_admitted_now_that_w18_landed(self):
        """W18 (f_crit.json, crit_third) has landed alongside W24: m10.json's temporary Stick refusal is removed."""
        batches = {json.loads(p.read_text(encoding='utf-8'))['batch'] for p in (ROOT / 'gpu_engine' / 'ported').glob('*.json')}
        self.assertIn('W24', batches)
        self.assertIn('W18', batches)
        self.assertEqual(fragment_doc()['conditional'], [])


if __name__ == '__main__':
    unittest.main()
