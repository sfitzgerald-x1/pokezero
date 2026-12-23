"""Gen 3 batch W20 (I3): Lansat Berry and Starf Berry (docs/gen3/WIRE-RULINGS.md, section W20).

Provisional: this base has none of W18 (the crit reader, Baton Pass copy and faint clear of volatile bit 9), W19 (the
item_pick stream and its saved copy) and W24 (last_item). The fragment therefore refuses every holder of either berry,
and the step passes no pick, so it never eats Starf (ProvisionalTests).

Kinds of check:
- table rows and held_extra.consume_pinch_extra against the simulator's rules, transcribed here as literals;
- whole steps (transition.step_with_chance, eager): the residual threshold for both seats, damage of the same turn, a
  Substitute, a two-hit move, a fainted holder, and the berries inert without their table rows;
- Starf's wiring in the step, through a test-only pick (the step itself has no stream on this base);
- the training public carry of an eaten Lansat;
- the fragment: exact rows, every holder refused, admitted once the provisional rules are removed;
- the pinned simulator under gpu_engine/chance_hooks.cjs (needs node and the built engine Showdown): every eat, line and
  draw this module claims, and the same candidate choice as the engine function.

Not here, because the base cannot run it: a ratio-4 crit after Lansat, Baton Pass of Focus Energy, a resumed turn with a
Starf eat, last_item, and the two planners' item_pick cut.
"""
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import unittest
from unittest import mock

import numpy as np

from gpu_engine import ported

HAS_JAX = bool(importlib.util.find_spec('jax'))
ROOT = Path(__file__).resolve().parents[1]
NODE = os.environ.get('NODE') or shutil.which('node')

TYPES = ['_none', 'normal', 'fighting', 'flying', 'poison', 'ground', 'rock', 'bug', 'ghost', 'steel', 'fire', 'water',
         'grass', 'electric', 'psychic', 'ice', 'dragon', 'dark']
ITEMS = ['_none', 'lansatberry', 'starfberry', 'liechiberry', 'leftovers', 'quickclaw']
LANSAT, STARF, LIECHI, LEFTOVERS = 1, 2, 3, 4
MOVES = ['_none', 'struggle', 'splash', 'hit', 'doublekick']
SPLASH, HIT, DOUBLE_KICK = 2, 3, 4
FOCUS = 512               # volatile bit 9
OTHER_BITS = 4 | 64 | 256   # Leech Seed, Destiny Bond, Truant: bits the berries must not touch
STATS = ('atk', 'def', 'spa', 'spd', 'spe')   # data/items.ts:6029-6042's key order


def metadata():
    def row(name, power, typ, category, flags):
        return dict(id=name, base_power=power, type=typ, source_type=TYPES[typ].capitalize(), category=category, pp=10,
                    accuracy=True, priority=0, flags=flags)
    rows = [None, row('struggle', 50, 1, 'Physical', {'contact': 1}), row('splash', 0, 1, 'Status', {}),
            row('hit', 40, 1, 'Physical', {'protect': 1, 'mirror': 1}),
            row('doublekick', 30, 2, 'Physical', {'contact': 1, 'protect': 1, 'mirror': 1})]
    return {'vocabulary': dict(moves=MOVES, abilities=['_none'], items=ITEMS,
                               species=['_none', 'a', 'b', 'c', 'd', 'e', 'f'], types=TYPES), 'moves': rows,
            'type_chart': np.ones((17, 17)).tolist()}


def starf_model(boosts, pick):
    """The simulator's rule: (new stages, stat index or -1, printed amount, draw consumed)."""
    stages = list(boosts)
    candidates = [k for k in range(5) if stages[k] < 6]
    if not candidates:
        return stages, -1, 0, False
    stat = candidates[pick % len(candidates)]
    amount = min(6, stages[stat] + 2) - stages[stat]
    stages[stat] += amount
    return stages, stat, amount, True


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class ConsumeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import jax.numpy as j
        from gpu_engine import held_extra
        cls.j, cls.h = j, held_extra
        cls.table = held_extra.from_metadata(metadata())

    def eat(self, item, hp, max_hp=100, *, boosts=(0,) * 7, volatile=0, pick=0, eligible=True):
        """One result per lane; every argument is a scalar or one value per lane (boosts: one row or rows)."""
        j = self.j
        lanes = max(np.size(item), np.size(hp), np.size(pick), np.size(volatile), np.size(eligible), np.size(max_hp),
                    len(boosts) if np.ndim(boosts) == 2 else 1)
        wide = lambda value, dtype: j.asarray(np.broadcast_to(np.asarray(value), (lanes,)), dtype)
        return self.h.consume_pinch_extra(
            self.table, wide(item, j.int32), j.asarray(np.broadcast_to(np.asarray(boosts), (lanes, 7)), j.int32),
            wide(volatile, j.uint32), wide(hp, j.int32), wide(max_hp, j.int32),
            None if pick is None else wide(pick, j.int32), eligible=wide(eligible, bool))

    def test_rows_name_exactly_the_two_berries(self):
        self.assertEqual(np.asarray(self.table.lansat).tolist(), [name == 'lansatberry' for name in ITEMS])
        self.assertEqual(np.asarray(self.table.starf).tolist(), [name == 'starfberry' for name in ITEMS])

    def test_threshold_is_a_quarter_of_max_hp_on_a_living_eligible_holder(self):
        # 101 / 4 = 25.25 and 103 / 4 = 25.75: 25 eats, 26 does not. 100 / 4 = 25 exactly.
        for berry in (LANSAT, STARF):
            for max_hp in (100, 101, 103):
                with self.subTest(berry=ITEMS[berry], max_hp=max_hp):
                    out = self.eat(berry, [25, 26, 1, 0], max_hp)
                    self.assertEqual(out.eaten.tolist(), [True, False, True, False])
                    self.assertEqual(out.item.tolist(), [0, berry, 0, berry])
            self.assertEqual(self.eat(berry, 25, eligible=[True, False]).eaten.tolist(), [True, False])

    def test_other_items_are_untouched(self):
        items = [0, LIECHI, LEFTOVERS, ITEMS.index('quickclaw')]
        out = self.eat(items, 1, boosts=(1, 2, 3, -4, 5, -1, 0), volatile=OTHER_BITS, pick=7)
        self.assertEqual(out.item.tolist(), items)
        self.assertEqual(np.asarray(out.boosts).tolist(), [[1, 2, 3, -4, 5, -1, 0]] * 4)
        self.assertEqual(out.volatile.tolist(), [OTHER_BITS] * 4)
        for field in (out.eaten, out.focus_started, out.drawn):
            self.assertEqual(field.tolist(), [False] * 4)
        self.assertEqual((out.stat.tolist(), out.amount.tolist()), ([-1] * 4, [0] * 4))

    def test_lansat_sets_focus_energy_once_and_draws_nothing(self):
        out = self.eat(LANSAT, 25, volatile=[0, OTHER_BITS, FOCUS, FOCUS | OTHER_BITS], boosts=(6, 0, -2, 0, 0, 1, 0))
        self.assertEqual(self.h.FOCUS_ENERGY, FOCUS)
        self.assertEqual(out.eaten.tolist(), [True] * 4)   # eaten also when Focus Energy is already set
        self.assertEqual(out.item.tolist(), [0] * 4)
        self.assertEqual(out.volatile.tolist(), [FOCUS, FOCUS | OTHER_BITS, FOCUS, FOCUS | OTHER_BITS])
        self.assertEqual(out.focus_started.tolist(), [True, True, False, False])
        self.assertEqual(out.drawn.tolist(), [False] * 4)
        self.assertEqual(np.asarray(out.boosts).tolist(), [[6, 0, -2, 0, 0, 1, 0]] * 4)
        # One HP above the threshold nothing is set.
        self.assertEqual(self.eat(LANSAT, 26).volatile.tolist(), [0])
        # Lansat needs no stream.
        self.assertEqual(self.eat(LANSAT, 25, pick=None).volatile.tolist(), [FOCUS])

    def test_starf_follows_the_simulator_rule_for_every_pick(self):
        cases = {
            'five': (0, 0, 0, 0, 0, 0, 0), 'five, mixed': (5, -6, 2, 4, -1, 3, -2), 'four': (0, 6, 0, 0, 0, 0, 0),
            'three': (6, 0, 0, 6, 0, 0, 0), 'two at +5': (6, 5, 6, 6, 5, 0, 0), 'one': (6, 6, 6, 0, 6, 0, 0),
            'one at +5': (6, 6, 5, 6, 6, 0, 0), 'none': (6, 6, 6, 6, 6, 0, 0), 'none, low acc/eva': (6, 6, 6, 6, 6, -6, -6),
        }
        picks = np.arange(self.h.ITEM_PICK_BOUND)
        for label, boosts in cases.items():
            with self.subTest(label):
                out = self.eat(STARF, 25, boosts=boosts, volatile=OTHER_BITS, pick=picks)
                want = [starf_model(boosts, int(p)) for p in picks]
                self.assertEqual(out.eaten.tolist(), [True] * 60)
                self.assertEqual(out.item.tolist(), [0] * 60)
                self.assertEqual(np.asarray(out.boosts).tolist(), [w[0] for w in want])
                self.assertEqual(out.stat.tolist(), [w[1] for w in want])
                self.assertEqual(out.amount.tolist(), [w[2] for w in want])
                self.assertEqual(out.drawn.tolist(), [w[3] for w in want])
                self.assertEqual(out.volatile.tolist(), [OTHER_BITS] * 60)   # no Focus Energy
                self.assertEqual(out.focus_started.tolist(), [False] * 60)
                # Accuracy and evasion are never candidates, and each candidate gets the same share of the 60 picks.
                self.assertEqual(np.asarray(out.boosts)[:, 5:].tolist(), [list(boosts[5:])] * 60)
                candidates = [k for k in range(5) if boosts[k] < 6]
                counts = np.bincount(out.stat[out.stat >= 0], minlength=5)
                self.assertEqual(counts.tolist(), [60 // len(candidates) if k in candidates else 0 for k in range(5)])

    def test_starf_amounts_at_the_cap(self):
        at_five = self.eat(STARF, 25, boosts=(6, 6, 6, 5, 6, 0, 0), pick=59)
        self.assertEqual((at_five.stat.tolist(), at_five.amount.tolist(), at_five.drawn.tolist()), ([3], [1], [True]))
        none = self.eat(STARF, 25, boosts=(6, 6, 6, 6, 6, 0, 0), pick=59)
        self.assertEqual((none.eaten.tolist(), none.drawn.tolist(), none.amount.tolist()), ([True], [False], [0]))

    def test_without_a_stream_starf_is_not_eaten(self):
        out = self.eat(STARF, 1, pick=None)
        self.assertEqual((out.item.tolist(), out.eaten.tolist(), out.drawn.tolist()), ([STARF], [False], [False]))
        self.assertEqual(np.asarray(out.boosts).tolist(), [[0] * 7])

    def test_one_holder_consumes_at_most_one_item_event(self):
        """The basis of item_pick's shared use: Starf reads the coordinate only while it is the holder's current item,
        and the eat empties that item, so no other residual item event of the same holder can follow in the turn."""
        for item in range(len(ITEMS)):
            first = self.eat(item, 1, pick=13)
            again = self.h.consume_pinch_extra(self.table, first.item, first.boosts, first.volatile, self.j.asarray([1]),
                                               self.j.asarray([100]), self.j.asarray([13]))
            self.assertEqual(first.drawn.tolist(), [item == STARF])
            self.assertEqual((again.eaten.tolist(), again.drawn.tolist()), ([False], [False]))


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class StepTests(unittest.TestCase):
    """Whole steps, run eagerly. Lanes are dicts; both sides act with their first move (the holder's is Splash)."""

    @classmethod
    def setUpClass(cls):
        from gpu_engine import transition
        from gpu_engine.state import BattleState, empty_state
        cls.t, cls.State, cls.empty = transition, BattleState, staticmethod(empty_state)
        cls.table = transition.tables_from_metadata(metadata())

    def build(self, lanes, max_hp=1000):
        import jax.numpy as j
        n = len(lanes)
        s = self.empty(n, seed=2020)
        s = s._replace(hp=j.full_like(s.hp, max_hp), max_hp=j.full_like(s.max_hp, max_hp),
            stats=j.full_like(s.stats, 200).at[..., 0].set(max_hp).at[:, 0, :, 5].set(301),
            level=j.full_like(s.level, 100), types=s.types.at[..., 0].set(1), base_types=s.base_types.at[..., 0].set(1),
            species=j.broadcast_to(j.arange(1, 7, dtype=j.int32), (n, 2, 6)),
            moves=j.full_like(s.moves, SPLASH), pp=j.full_like(s.pp, 10), done=j.zeros(n, bool))
        arrays = {k: np.array(v) for k, v in s._asdict().items()}
        for i, lane in enumerate(lanes):
            side = lane.get('side', 0)
            arrays['item'][i, side, 0] = lane['item']
            arrays['hp'][i, side, 0] = lane['hp']
            arrays['volatile'][i, side, 0] = lane.get('volatile', 0)
            arrays['boosts'][i, side, 0] = lane.get('boosts', (0,) * 7)
            arrays['substitute_hp'][i, side, 0] = lane.get('substitute', 0)
            arrays['moves'][i, 1 - side, 0, 0] = lane.get('foe', SPLASH)
        return self.State(**{k: j.asarray(v, dtype=getattr(s, k).dtype) for k, v in arrays.items()})

    def chance(self, n):
        """Hits land, no critical hit, fixed damage rolls, no secondary."""
        import jax.numpy as j
        d = np.zeros((n, 2, 12), np.int32);d[:, :, 1:4] = 99;d[:, :, 4] = 15;d[:, :, 5] = 15
        e = np.zeros((n, 2, 4), np.int32);e[:, :, 0] = 15
        z = j.zeros((n, 2), j.int32)
        return self.t.ChanceInputs(draws=j.asarray(d), phazing=z, secondary=j.full((n, 2), 99, j.int32), sleep_talk=z,
                                   entry_ties=z, initial_tie=j.zeros(n, j.int32), effect=j.asarray(e))

    def play(self, lanes, *, table=None, max_hp=1000):
        import jax
        import jax.numpy as j
        with jax.disable_jit():
            out = self.t.step_with_chance(self.build(lanes, max_hp), j.zeros((len(lanes), 2), j.int32),
                                          table or self.table, self.chance(len(lanes)))
        self.assertFalse(bool(np.asarray(out.invalid_actions).any()))
        return out.state

    def holder(self, state, lanes, i):
        side = lanes[i].get('side', 0)
        return (int(np.asarray(state.item)[i, side, 0]), int(np.asarray(state.hp)[i, side, 0]),
                int(np.asarray(state.volatile)[i, side, 0]) & FOCUS, np.asarray(state.boosts)[i, side, 0].tolist())

    def damage(self, foe):
        """HP the holder loses to `foe` in one turn under this module's fixed rolls."""
        lanes = [dict(item=0, hp=1000, foe=foe, side=side) for side in (0, 1)]
        state = self.play(lanes)
        lost = [1000 - self.holder(state, lanes, i)[1] for i in (0, 1)]
        self.assertEqual(lost[0], lost[1])
        self.assertGreater(lost[0], 0)
        return lost[0]

    def test_lansat_at_the_threshold_for_both_seats(self):
        lanes = [dict(item=LANSAT, hp=hp, side=side, volatile=volatile)
                 for side in (0, 1) for hp in (250, 251) for volatile in (0, FOCUS)]
        state = self.play(lanes)
        for i, lane in enumerate(lanes):
            with self.subTest(**lane):
                eaten = lane['hp'] == 250
                self.assertEqual(self.holder(state, lanes, i),
                                 (0 if eaten else LANSAT, lane['hp'], FOCUS if eaten or lane['volatile'] else 0, [0] * 7))
                foe = 1 - lane['side']   # the opponent gets nothing
                self.assertEqual(int(np.asarray(state.volatile)[i, foe, 0]) & FOCUS, 0)

    def test_the_berries_are_inert_without_their_rows(self):
        import jax.numpy as j
        lanes = [dict(item=LANSAT, hp=250), dict(item=STARF, hp=250)]
        rows = self.table.held_extra
        state = self.play(lanes, table=self.table._replace(held_extra=rows._replace(
            lansat=j.zeros_like(rows.lansat), starf=j.zeros_like(rows.starf))))
        self.assertEqual([self.holder(state, lanes, i) for i in (0, 1)],
                         [(LANSAT, 250, 0, [0] * 7), (STARF, 250, 0, [0] * 7)])

    def test_damage_of_the_same_turn_crosses_the_threshold(self):
        for foe in (HIT, DOUBLE_KICK):   # Double Kick: the residual sees the HP after BOTH hits
            lost = self.damage(foe)
            lanes = [dict(item=LANSAT, hp=250 + lost, foe=foe), dict(item=LANSAT, hp=251 + lost, foe=foe)]
            state = self.play(lanes)
            with self.subTest(foe=MOVES[foe]):
                self.assertEqual(self.holder(state, lanes, 0), (0, 250, FOCUS, [0] * 7))
                self.assertEqual(self.holder(state, lanes, 1), (LANSAT, 251, 0, [0] * 7))

    def test_a_holder_knocked_out_after_the_first_hit_does_not_eat(self):
        """The first hit takes the holder below a quarter; the second knocks it out before the residual."""
        lost = self.damage(DOUBLE_KICK)
        self.assertGreater(lost, 40)
        lanes = [dict(item=berry, hp=30, foe=DOUBLE_KICK) for berry in (LANSAT, STARF)]
        state = self.play(lanes, max_hp=100)
        for i, lane in enumerate(lanes):
            item, hp, focus, boosts = self.holder(state, lanes, i)
            self.assertEqual((item, hp, focus, boosts), (lane['item'], 0, 0, [0] * 7))

    def test_a_substitute_hit_does_not_trigger_the_berry_but_low_hp_behind_one_does(self):
        lanes = [dict(item=LANSAT, hp=251, foe=HIT, substitute=500), dict(item=LANSAT, hp=250, foe=HIT, substitute=500)]
        state = self.play(lanes)
        self.assertEqual(self.holder(state, lanes, 0), (LANSAT, 251, 0, [0] * 7))
        self.assertEqual(self.holder(state, lanes, 1), (0, 250, FOCUS, [0] * 7))
        self.assertTrue((np.asarray(state.substitute_hp)[:, 0, 0] < 500).all())   # the Substitute really was hit

    def test_starf_is_not_eaten_by_the_step_of_this_base(self):
        lanes = [dict(item=STARF, hp=1, side=side) for side in (0, 1)]
        state = self.play(lanes)
        for i in (0, 1):
            self.assertEqual(self.holder(state, lanes, i), (STARF, 1, 0, [0] * 7))

    def test_starf_wiring_with_a_supplied_pick(self):
        """The step's call site writes Starf's result to the holder. The pick is supplied by the test, in place of the
        None the step passes; the production draw is W19's and is not exercised here."""
        import jax.numpy as j
        from gpu_engine import held_extra
        real = held_extra.consume_pinch_extra
        lanes = [dict(item=STARF, hp=hp, side=side, boosts=boosts) for side in (0, 1)
                 for hp, boosts in ((250, (0, 0, 0, 0, 0, 0, 0)), (250, (6, 5, 6, 0, 6, 0, 0)),
                                    (250, (6, 6, 6, 6, 6, 0, 0)), (251, (0, 0, 0, 0, 0, 0, 0)))]
        for pick in (0, 1, 4):
            def supplied(table, item, boosts, volatile, hp, max_hp, item_pick, *, eligible=True):
                self.assertIsNone(item_pick)
                return real(table, item, boosts, volatile, hp, max_hp, j.full_like(item, pick), eligible=eligible)
            with mock.patch.object(held_extra, 'consume_pinch_extra', supplied):
                state = self.play(lanes)
            for i, lane in enumerate(lanes):
                with self.subTest(pick=pick, **lane):
                    eaten = lane['hp'] == 250
                    want = starf_model(lane['boosts'], pick)[0] if eaten else list(lane['boosts'])
                    self.assertEqual(self.holder(state, lanes, i), (0 if eaten else STARF, lane['hp'], 0, want))

    def test_an_eaten_lansat_is_revealed_and_removed_in_the_public_carry(self):
        import jax
        import jax.numpy as j
        lanes = [dict(item=LANSAT, hp=hp, side=side) for side in (0, 1) for hp in (250, 251)]
        with jax.disable_jit():
            init = self.t.initialize_with_public(self.build(lanes), self.table)
            out = self.t.step_with_public(init.state, j.zeros((len(lanes), 2), j.int32), self.table, init.trackers,
                                          chance_inputs=self.chance(len(lanes)))
        self.assertFalse(bool(np.asarray(out.step.invalid_actions).any()))
        for i, lane in enumerate(lanes):
            with self.subTest(**lane):
                side, eaten = lane['side'], lane['hp'] == 250
                slot = int(np.asarray(out.trackers.active_slot)[i, side])
                self.assertEqual(int(np.asarray(out.trackers.shown_item)[i, side, slot]), LANSAT if eaten else 0)
                self.assertEqual(bool(np.asarray(out.trackers.item_removed)[i, side, slot]), eaten)
                self.assertEqual(np.asarray(out.trackers.boosts)[i, side, slot].tolist(), [0] * 7)


FRAGMENT = ROOT / 'gpu_engine' / 'ported' / 'i3.json'


class ProvisionalTests(unittest.TestCase):
    """What this base must refuse, and that the refusal leaves together with the missing predecessors."""

    def setUp(self):
        self.doc = ported.loads_fragment(FRAGMENT.read_text(encoding='utf-8'))
        self.plist = ported.load()
        ids = {key: set(names) for key, names in self.plist.referenced_ids().items()}
        ids['species'].add('snorlax');ids['types'].add('normal');ids['moves'].add('tackle');ids['abilities'].add('thickfat')
        self.vocabulary = {key: ['_none', *sorted(names - {'_none'})] for key, names in ids.items()}

    def findings(self, item, plist):
        at = lambda key, name: self.vocabulary[key].index(name)
        member = ported.Member(0, 0, at('species', 'snorlax'), (at('types', 'normal'), 0), (at('moves', 'tackle'), 0, 0, 0),
                               at('items', item), at('abilities', 'thickfat'))
        return ported.unported([member], self.vocabulary, ported=plist, require_complete=True)

    def test_the_fragment_lists_exactly_the_two_berries_and_retires_nothing(self):
        self.assertEqual(self.doc['batch'], 'W20')
        self.assertEqual([row['id'] for row in self.doc['items']], ['lansatberry', 'starfberry'])
        self.assertEqual((self.doc['moves'], self.doc['abilities'], self.doc['retires']), ([], [], []))
        self.assertEqual(self.doc['noop'], {'moves': [], 'abilities': [], 'items': []})

    def test_every_holder_is_refused_and_only_by_the_provisional_rule(self):
        stripped = ported.build([
            (path.name, {**doc, 'conditional': []} if path == FRAGMENT else doc)
            for path in sorted(FRAGMENT.parent.glob('*.json'), key=lambda p: p.name)
            for doc in [ported.loads_fragment(path.read_text(encoding='utf-8'))]])
        for item in ('lansatberry', 'starfberry'):
            with self.subTest(item):
                self.assertEqual(self.findings(item, self.plist),
                                 (ported.Finding(0, 0, 'item', item, f'W20:{item}:invalid_if_holder[0]'),))
                self.assertEqual(self.findings(item, stripped), ())
        self.assertEqual(self.findings('leftovers', self.plist), ())

    @unittest.skipUnless(HAS_JAX, 'requires JAX')
    def test_the_refusal_lasts_exactly_as_long_as_a_predecessor_is_missing(self):
        """Fails at the rebase onto W18, W19 and W24 until the seam reads the stream and both rules are removed, and
        fails now if either rule is removed early."""
        from gpu_engine import state, transition
        ready = ('item_pick' in transition.ChanceInputs._fields and 'item_pick_draws' in state.BattleState._fields
                 and 'last_item' in state.BattleState._fields and hasattr(state, 'FOCUS_ENERGY'))
        source = (ROOT / 'gpu_engine' / 'transition.py').read_text(encoding='utf-8')
        self.assertEqual([rule['id'] for rule in self.doc['conditional']], [] if ready else ['lansatberry', 'starfberry'])
        self.assertEqual('_w20_item_pick=None' in source, not ready)


SCRIPT = r'''
const path=require('node:path');
const root=process.argv[1],hooks=process.argv[2];
const {Battle}=require(path.join(root,'dist/sim/battle.js'));
const {PRNG}=require(path.join(root,'dist/sim/prng.js'));
let tape=null,events=[],nonce=0;
require(hooks).install(Battle,PRNG,()=>tape,e=>events.push(e),()=>null,path.join(root,'dist/sim/pokemon.js'));
const row=()=>[0,99,99,99,15,0,0,0,0,0,0,0];
const T=pick=>({schema:'pokezero.gpu_chance_tape.v6',nonce:String(++nonce),draws:[row(),row()],secondary:[99,99],
 sleep_talk:[0,0],phazing:[99%60,99%60],effect:[[15,0,0,0,1],[15,0,0,0,1]],entry_ties:[0,0],resuming:false,
 ...(pick===undefined?{}:{item_pick:pick})});
const mon=(species,ability,item,move)=>({species,ability,gender:species==='Snorlax'?'M':'F',moves:[move],level:100,item,
 evs:{hp:0,atk:0,def:0,spa:0,spd:0,spe:0},ivs:{hp:31,atk:31,def:31,spa:31,spd:31,spe:31}});
// The holder is a Snorlax that only uses Splash; c.over is its HP above floor(maxhp / 4).
function run(c){
 tape=null;
 const teams=[[mon('Snorlax','Thick Fat',c.item,'splash')],[mon('Clefable','Cute Charm','',c.foe||'splash')]];
 if(c.side)teams.reverse();
 const b=new Battle({formatid:'gen3customgame@@@sleepclausemod',seed:[1,2,3,4]});
 b.setPlayer('p1',{name:'p1',team:teams[0]});b.setPlayer('p2',{name:'p2',team:teams[1]});
 const holder=b.sides[c.side||0].active[0];
 holder.hp=Math.floor(holder.maxhp/4)+(c.over||0);
 Object.assign(holder.boosts,c.boosts||{});
 if(c.focus)holder.addVolatile('focusenergy');
 if(c.substitute)holder.addVolatile('substitute');
 const first=b.log.length;events=[];let error=null;
 tape=T(c.absent?undefined:[c.pick??0,c.pick??0].map((v,i)=>i===(c.side||0)?v:(v+1)%60));
 try{b.makeChoices('move 1','move 1');}catch(e){error=e.message;}finally{tape=null;}
 return {case:c,error,item:holder.item,hp:holder.hp,maxhp:holder.maxhp,boosts:{...holder.boosts},
  focus:!!holder.volatiles.focusenergy,log:b.log.slice(first),
  picks:events.filter(e=>e.kind==='COUPLED'&&e.role==='item_pick').map(e=>[e.side,e.raw]),
  unresolved:events.filter(e=>e.kind==='UNRESOLVED').map(e=>e.role)};
}
process.stdout.write(JSON.stringify(JSON.parse(process.argv[3]).map(run)));
'''


@unittest.skipUnless(NODE, 'requires node')
class SimulatorTests(unittest.TestCase):
    """The pinned simulator with the chance hooks installed (engine_showdown_root fails, never skips, when unset)."""

    def run_cases(self, cases):
        from _showdown_root import engine_showdown_root
        out = json.loads(subprocess.check_output(
            [NODE, '-e', SCRIPT, str(engine_showdown_root()), str(ROOT / 'gpu_engine' / 'chance_hooks.cjs'),
             json.dumps(cases)], text=True))
        self.assertEqual(len(out), len(cases))
        return out

    @staticmethod
    def ident(r):
        return f"p{r['case'].get('side', 0) + 1}a: Snorlax"

    def berry_lines(self, r):
        """The holder's lines from the berry's -enditem to the end of the residual, blank lines dropped."""
        start = [i for i, line in enumerate(r['log']) if line.startswith('|-enditem|')]
        if not start:
            return []
        self.assertEqual(len(start), 1, r['log'])
        return [line for line in r['log'][start[0]:] if line.startswith(('|-enditem|', '|-start|', '|-boost|'))]

    def test_lansat_threshold_lines_and_no_draw(self):
        cases = [dict(item='Lansat Berry', side=side, over=over, focus=focus)
                 for side in (0, 1) for over in (0, 1) for focus in (False, True)]
        for r in self.run_cases(cases):
            with self.subTest(**r['case']):
                self.assertIsNone(r['error'], r)
                eaten, focus = r['case']['over'] == 0, r['case']['focus']
                self.assertEqual(r['item'], '' if eaten else 'lansatberry')
                self.assertEqual(r['focus'], eaten or focus)
                want = [f'|-enditem|{self.ident(r)}|Lansat Berry|[eat]'] if eaten else []
                if eaten and not focus:   # already set: eaten with no second start
                    want.append(f'|-start|{self.ident(r)}|move: Focus Energy')
                self.assertEqual(self.berry_lines(r), want)
                self.assertEqual(r['picks'], [])

    def test_starf_choice_lines_and_draw_match_the_engine_rule(self):
        boosts = [{}, {'atk': 6, 'spd': 6}, {'atk': 6, 'def': 5, 'spa': 6, 'spd': 6, 'spe': 5},
                  {'atk': 6, 'def': 6, 'spa': 6, 'spe': 6}, {'atk': 6, 'def': 6, 'spa': 5, 'spd': 6, 'spe': 6},
                  {stat: 6 for stat in STATS}]
        cases = [dict(item='Starf Berry', side=side, over=0, pick=pick, boosts=b)
                 for side in (0, 1) for b in boosts for pick in (0, 1, 2, 3, 4, 7, 59)]
        results = self.run_cases(cases)
        for r in results:
            c = r['case']
            with self.subTest(**c):
                self.assertIsNone(r['error'], r)
                start = [c['boosts'].get(stat, 0) for stat in STATS]
                after, stat, amount, drawn = starf_model(start, c['pick'])
                self.assertEqual(r['item'], '')
                self.assertEqual([r['boosts'][k] for k in STATS], after)
                self.assertEqual((r['boosts']['accuracy'], r['boosts']['evasion'], r['focus']), (0, 0, False))
                self.assertEqual(r['picks'], [[c['side'], c['pick']]] if drawn else [])
                want = [f'|-enditem|{self.ident(r)}|Starf Berry|[eat]']
                if drawn:
                    want.append(f'|-boost|{self.ident(r)}|{STATS[stat]}|{amount}|[from] item: Starf Berry')
                self.assertEqual(self.berry_lines(r), want)
        if HAS_JAX:
            self.engine_agrees(results)

    def engine_agrees(self, results):
        import jax.numpy as j
        from gpu_engine import held_extra
        rows = [[r['case']['boosts'].get(stat, 0) for stat in STATS] + [0, 0] for r in results]
        n = len(rows)
        out = held_extra.consume_pinch_extra(
            held_extra.from_metadata(metadata()), j.full((n,), STARF, j.int32), j.asarray(rows, j.int32),
            j.zeros((n,), j.uint32), j.asarray([r['hp'] for r in results], j.int32),
            j.asarray([r['maxhp'] for r in results], j.int32), j.asarray([r['case']['pick'] for r in results], j.int32))
        self.assertEqual(np.asarray(out.boosts)[:, :5].tolist(), [[r['boosts'][k] for k in STATS] for r in results])
        self.assertEqual(out.eaten.tolist(), [r['item'] == '' for r in results])
        self.assertEqual(out.drawn.tolist(), [bool(r['picks']) for r in results])

    def test_starf_above_the_threshold_and_without_the_tape_field(self):
        above, absent, capped = self.run_cases([
            dict(item='Starf Berry', over=1), dict(item='Starf Berry', over=0, absent=True),
            dict(item='Starf Berry', over=0, absent=True, boosts={stat: 6 for stat in STATS})])
        self.assertIsNone(above['error'], above)
        self.assertEqual((above['item'], above['picks'], self.berry_lines(above)), ('starfberry', [], []))
        # A tape without item_pick is refused at the draw, never defaulted; no draw is needed when nothing can rise.
        self.assertIn('SPIKE_UNRESOLVED:ITEM_PICK_STREAM_ABSENT', absent['error'])
        self.assertEqual(absent['unresolved'], ['ITEM_PICK_STREAM_ABSENT'])
        self.assertIsNone(capped['error'], capped)
        self.assertEqual(capped['item'], '')

    def test_the_eat_waits_for_the_residual_after_both_hits_and_ignores_substitute_damage(self):
        for item, name in (('Lansat Berry', 'lansatberry'), ('Starf Berry', 'starfberry')):
            kicked, shielded, behind = self.run_cases([
                dict(item=item, over=1, foe='doublekick'), dict(item=item, over=1, foe='tackle', substitute=True),
                dict(item=item, over=0, foe='tackle', substitute=True)])
            with self.subTest(item):
                for r in (kicked, shielded, behind):
                    self.assertIsNone(r['error'], r)
                # An HP line is logged as '|split|<side>', the owner's line, then the public one: count the owner's.
                log = kicked['log']
                hits = [i for i in range(1, len(log)) if log[i - 1].startswith('|split|')
                        and log[i].startswith(f'|-damage|{self.ident(kicked)}|')]
                eats = [i for i, line in enumerate(kicked['log']) if line.startswith('|-enditem|')]
                self.assertEqual((len(hits), len(eats)), (2, 1), kicked['log'])
                self.assertGreater(kicked['hp'], 0)
                self.assertGreater(eats[0], hits[1])
                self.assertEqual(shielded['item'], name)
                self.assertEqual(shielded['hp'], shielded['maxhp'] // 4 + 1)
                self.assertTrue(any('Substitute' in line for line in shielded['log']), shielded['log'])
                self.assertEqual(behind['item'], '')


if __name__ == '__main__':
    unittest.main()
