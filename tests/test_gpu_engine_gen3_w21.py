"""Gen 3 batch W21 (I4 wire): Bright Powder, Lax Incense, Macho Brace, Quick Claw, Focus Band, King's Rock and Shell Bell
through the real step.

The module gpu_engine/held_extra.py is batch I4-mod's, frozen, and tested in tests/test_gpu_engine_gen3_held_extra.py. This
file tests its wiring (docs/gen3/WIRE-RULINGS.md I4.R1-R5, P8, P9, X18-X20, X22, X24, X28; g13_nature_quick_claw.md):
- the ported fragment's literal delta (X24) and the declared source deltas (tests/gen3_w21_delta.py);
- the appended layout: BattleState.quick_claw_draw (84, -1 at construction) and held_extra_draws (85); ChanceInputs.quick_claw
  (11) and held_extra (12);
- each item in the jitted step, on the W05 harness (tests/test_gpu_engine_gen3_w05.py) over this file's own metadata;
- the suspended turn, the two streams, the planners, the ordinary law's refusal, the mirrors and the public hooks;
- scenarios against the built simulator (SimulatorProofTests: effect_probe.run_scenario, engine and Showdown on one tape).

Simulator (Showdown 24c80eef, Gen 3 view): the item handlers are cited in gpu_engine/held_extra.py's docstring.

Damage literals: 320-HP level-100 Normal types, every stat 200, no crit, maximum roll, so the base is 42 * power // 50 + 2.
Tackle (35, STAB) 46; Quick Attack and False Swipe (40, STAB) 52; Double-Edge (120, STAB) 153; Pursuit (80 on a switch, Dark,
Special) 69; Twister (40) 35; Dragon Breath (60) 52; the confusion self-hit (40, typeless) 35; Arm Thrust 28, Bonemerang 44,
Triple Kick 20 / 36 / 54 (the W05 file).

A flinch is read from its effect: side 1 is slower and uses Tackle, so side 0 loses 46 exactly when side 1 did not flinch.
The draw counts come from recorders around held_extra.focus_band_event and kings_rock_event (production code unchanged). They
are asserted only where the non-acting side's own move cannot reach the holder.

The planner tests go through the real plan_for_state and return CONSUMER_SOURCE_DRIFT / CONSUMER_DOMAIN_DRIFT until the pin
step refreshes the planners' source pins for this batch's edits.

    POKEZERO_ENGINE_SHOWDOWN_ROOT=<built December checkout> JAX_PLATFORMS=cpu PYTHONPATH=src:. \\
        python -m pytest tests/test_gpu_engine_gen3_w21.py
"""
import ast
import copy
from fractions import Fraction
import importlib.util
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import gen3_w21_delta as delta  # noqa: E402
import test_gpu_engine_gen3_w05 as w05  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
HAS_JAX = bool(importlib.util.find_spec('jax'))
NODE = os.environ.get('NODE') or shutil.which('node')

BATCH_ITEMS = ('brightpowder', 'laxincense', 'machobrace', 'quickclaw', 'focusband', 'kingsrock', 'shellbell')
RETIRED = (
    ('W03', 'endeavor'), ('W03', 'eruption'), ('W03', 'falseswipe'), ('W03', 'superfang'), ('W03', 'waterspout'),
    ('W03b', 'psywave'),
    ('W05', 'armthrust'), ('W05', 'barrage'), ('W05', 'bonerush'), ('W05', 'bulletseed'), ('W05', 'cometpunch'),
    ('W05', 'doublekick'), ('W05', 'doubleslap'), ('W05', 'furyattack'), ('W05', 'furyswipes'), ('W05', 'iciclespear'),
    ('W05', 'pinmissile'), ('W05', 'rockblast'), ('W05', 'spikecannon'), ('W05', 'triplekick'), ('W05', 'twineedle'),
    ('W15', 'magnitude'), ('W15', 'present'), ('W15', 'triattack'),
    ('W08', 'doomdesire'), ('W08', 'futuresight'),
    ('W12', 'dreameater'), ('W12', 'fakeout'), ('W12', 'revenge'), ('W12', 'smellingsalts'), ('W12', 'snore'),
    ('W12', 'weatherball'),
    ('W16', 'spitup'),
    ('RL', 'rage'),
    ('W06', 'thrash'), ('W06', 'outrage'), ('W06', 'petaldance'), ('W06', 'rollout'), ('W06', 'iceball'),
    ('W06', 'uproar'), ('W06', 'bide'),
    ('W17', 'lowkick'), ('W17', 'furycutter'), ('W17', 'highjumpkick'), ('W17', 'jumpkick'), ('W17', 'beatup'))

# The allocation rows (g01_multi_hit.md 3.3; WIRE-RULINGS I4.R5).
QUICK_CLAW_SALT, QUICK_CLAW_BOUND = 3464101, 5
HELD_EXTRA_SALT, HELD_EXTRA_BOUNDS = 4242640, (100,) * 6 + (10,) * 9
OTHER_SALTS = (271828, 1618033, 1414213, 314159, 982451653, 1732050, 2236067, 2449489, 2645751, 2828427, 3872983)
HELD_LAYOUT = (('quick_claw', 5),) + tuple((f'held_extra.{s}.{c}', bound) for s in range(2)
                                           for c, bound in enumerate(HELD_EXTRA_BOUNDS))
# held_extra columns: King's Rock hit h is h - 1, Focus Band hit h is 5 + h (the ACTING side's row); 13 the confused holder's.
BAND_1, BAND_2, BAND_3, BAND_4, BAND_5 = 6, 7, 8, 9, 10
CONFUSION = 13

NORMAL, GROUND, DRAGON, DARK = 1, 9, 15, 16
NEW_MOVES = ['falseswipe', 'doubleedge', 'dragonbreath', 'twister', 'focuspunch', 'pursuit', 'quickattack', 'fissure']
NEW_ABILITIES = ['hustle', 'compoundeyes', 'sandveil', 'serenegrace', 'innerfocus', 'liquidooze', 'swiftswim']
MOVES = w05.MOVES + NEW_MOVES
ABILITIES = w05.ABILITIES + NEW_ABILITIES
ITEMS = w05.ITEMS + list(BATCH_ITEMS)
SPLASH, TACKLE, ARMTHRUST, TRIPLEKICK, TWINEEDLE, BONEMERANG = (
    MOVES.index(n) for n in ('splash', 'tackle', 'armthrust', 'triplekick', 'twineedle', 'bonemerang'))
PROTECT, ENDURE, BATONPASS, COUNTER = (MOVES.index(n) for n in ('protect', 'endure', 'batonpass', 'counter'))
FALSESWIPE, DOUBLEEDGE, DRAGONBREATH, TWISTER, FOCUSPUNCH, PURSUIT, QUICKATTACK, FISSURE = (
    MOVES.index(n) for n in NEW_MOVES)
HUSTLE, COMPOUNDEYES, SANDVEIL, SERENEGRACE, INNERFOCUS, LIQUIDOOZE, SWIFTSWIM = (ABILITIES.index(n) for n in NEW_ABILITIES)
SHIELDDUST = ABILITIES.index('shielddust')
BRIGHTPOWDER, LAXINCENSE, MACHOBRACE, QUICKCLAW, FOCUSBAND, KINGSROCK, SHELLBELL = (ITEMS.index(n) for n in BATCH_ITEMS)
RAIN, SAND = 1, 3                       # gpu_engine/weather.py NONE, RAIN, SUN, SAND, HAIL
LEECH_SEED = 4                          # gpu_engine/state.py volatile bit 2

TACKLE_HIT, DOUBLEEDGE_HIT, PURSUIT_HIT, FALSESWIPE_HIT, SELF_HIT = 46, 153, 69, 52, 35
ARM_THRUST, BONEMERANG_HIT, TRIPLE_KICK = w05.ARM_THRUST, w05.BONEMERANG_HIT, w05.TRIPLE_KICK
merge, hp, item, ability, sub, foe_moves, status = (w05.merge, w05.hp, w05.item, w05.ability, w05.sub, w05.foe_moves,
                                                    w05.status)
FOE_TACKLE = foe_moves(TACKLE)


def transition_metadata():
    """The W05 metadata plus this batch's moves, abilities and items (every earlier index unchanged)."""
    meta = w05.transition_metadata()

    def row(name, power, typ, category, accuracy, flags, priority=0, pp=10):
        return dict(id=name, base_power=power, type=typ, source_type=w05.TYPES[typ].title(), category=category, pp=pp,
                    accuracy=accuracy, priority=priority, flags=flags)
    pm = {'protect': 1, 'mirror': 1}
    c = dict(pm, contact=1)
    rows = [row('falseswipe', 40, NORMAL, 'Physical', 100, c, pp=40),
            row('doubleedge', 120, NORMAL, 'Physical', 100, c, pp=15),
            row('dragonbreath', 60, DRAGON, 'Special', 100, pm, pp=20),
            row('twister', 40, DRAGON, 'Special', 100, pm, pp=20),
            row('focuspunch', 150, w05.FIGHTING, 'Physical', 100, dict(contact=1, protect=1), priority=-3, pp=20),
            row('pursuit', 40, DARK, 'Special', 100, c, pp=20),
            row('quickattack', 40, NORMAL, 'Physical', 100, c, priority=1, pp=30),
            row('fissure', 0, GROUND, 'Physical', 30, pm, pp=5)]
    vocabulary = dict(meta['vocabulary'], moves=list(MOVES), abilities=list(ABILITIES), items=list(ITEMS))
    return dict(meta, vocabulary=vocabulary, moves=list(meta['moves']) + rows)


def held_rows(n, cols=None, side=0):
    """ChanceInputs.held_extra [n,2,15]: no King's Rock flinch (99) and no Focus Band save (9) on either side; `cols`
    {column: int or per-lane list} overrides `side`'s row."""
    m = np.full((n, 2, 15), 9, np.int32)
    m[:, :, :6] = 99
    for col, values in (cols or {}).items():
        m[:, side, col] = np.broadcast_to(np.asarray(values, np.int32), (n,))
    return m


class W21Harness(w05.W05Harness):
    """The W05 harness over this file's table, with recorders of the two draw-and-effect events."""
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        import jax
        import jax.numpy as jnp
        from gpu_engine import held_extra
        cls.h = held_extra
        cls.table = cls.t.tables_from_metadata(transition_metadata())
        cls.bands, cls.rocks = [], []

        def recorded(name, sink):
            original = getattr(held_extra, name)

            def event(*args, **kwargs):
                out = original(*args, **kwargs)
                drawn = jnp.asarray(out[0], bool)
                jax.debug.callback(lambda d, e: sink.append((np.asarray(d).copy(), np.asarray(e).copy())), drawn,
                                   jnp.broadcast_to(jnp.asarray(out[1], bool), drawn.shape))
                return out
            return mock.patch.object(held_extra, name, event)
        for patch in (recorded('focus_band_event', cls.bands), recorded('kings_rock_event', cls.rocks)):
            patch.start()
            cls._patches.append(patch)

    def rolls(self, n, held=None, claw=4, **kwargs):
        """W05Harness.chance with the W21 streams: `held` [n,2,15] (default held_rows) and `claw` per lane (4: no roll)."""
        import jax.numpy as j
        return self.chance(n, **kwargs)._replace(
            held_extra=j.asarray(held_rows(n) if held is None else held, j.int32),
            quick_claw=j.asarray(np.broadcast_to(np.asarray(claw, np.int32), (n,)), j.int32))

    def play(self, s, chance, table=None, actions=None):
        del self.bands[:];del self.rocks[:]
        return super().play(s, chance, table=table, actions=actions)

    @staticmethod
    def total(events, which, n):
        """Per lane, how many recorded events drew (which 0) or took effect (which 1) in the last play."""
        out = np.zeros(n, int)
        for event in events:
            out += np.broadcast_to(event[which], (n,)).astype(int)
        return out.tolist()

    def spent(self, s, side):
        """PP the active's slot 0 spent (10 at the start): whether that side's move ran."""
        return (10 - np.asarray(s.pp)[:, side, 0, 0]).tolist()


# ------------------------------------------------------------------------------------------- list, sources and layout
class FragmentDeltaTests(unittest.TestCase):
    """X24: gpu_engine/ported/i4.json's delta of the loaded list, as literals (no JAX)."""
    @classmethod
    def setUpClass(cls):
        from gpu_engine import ported
        cls.ported = ported
        folder = ROOT / 'gpu_engine' / 'ported'
        cls.doc = ported.loads_fragment((folder / 'i4.json').read_text(encoding='utf-8'))
        cls.fragments = [(p.name, ported.loads_fragment(p.read_text(encoding='utf-8')))
                         for p in sorted(folder.glob('*.json')) if p.name != 'i4.json']
        cls.before, cls.after = ported.build(cls.fragments), ported.load()

    def test_exactly_the_seven_items_are_admitted(self):
        a, b = self.before, self.after
        self.assertEqual(b.items - a.items, frozenset(BATCH_ITEMS))
        self.assertEqual(a.items - b.items, frozenset())
        self.assertEqual((a.moves, a.abilities), (b.moves, b.abilities))
        self.assertEqual((a.noop_moves, a.noop_abilities, a.noop_items), (b.noop_moves, b.noop_abilities, b.noop_items))
        self.assertEqual((self.doc['schema'], self.doc['batch']), ('pokezero.ported.fragment.v1', 'W21'))
        self.assertEqual([e['id'] for e in self.doc['items']], list(BATCH_ITEMS))
        self.assertEqual({e['test'] for e in self.doc['items']}, {'tests/test_gpu_engine_gen3_w21.py'})
        self.assertEqual((self.doc['moves'], self.doc['abilities'], self.doc['conditional']), ([], [], []))

    def test_exactly_the_forty_six_conditionals_are_retired(self):
        self.assertEqual(len(RETIRED), 46)
        self.assertEqual(set(self.after.retired) - set(self.before.retired), set(RETIRED))
        self.assertEqual(set(self.before.retired) - set(self.after.retired), set())
        rules = lambda plist: {(r.batch, r.id) for r in plist.rules}
        self.assertEqual(rules(self.before) - rules(self.after), set(RETIRED))
        self.assertEqual(rules(self.after) - rules(self.before), set())
        # Only W07's 7 compound rules (which also refuse Assist / Metronome / Mirror Move until W25) still name focusband / kingsrock.
        remaining = {(r.batch, r.id) for r in self.after.rules for kind, ids in r.invalid_with
                     if kind == 'item' and (set(ids) & set(BATCH_ITEMS))}
        self.assertEqual(remaining, {('W07', m) for m in ('fly', 'dig', 'dive', 'bounce', 'skullbash', 'razorwind', 'skyattack')})

    def test_a_member_next_to_the_items_is_refused_before_and_admitted_after(self):
        vocabulary = dict(moves=['_none', 'armthrust', 'tackle'], abilities=['_none', 'thickfat'],
                          items=['_none', *BATCH_ITEMS], species=['_none', 'a'], types=w05.TYPES)
        member = lambda team, move, held: self.ported.Member(team, 0, 1, (NORMAL, 0), (move, 0, 0, 0), held, 1)
        for name in BATCH_ITEMS:
            with self.subTest(item=name):
                pool = [member(0, 1, 0), member(1, 2, vocabulary['items'].index(name))]
                found = self.ported.unported(pool, vocabulary, ported=self.before)
                self.assertIn(self.ported.Finding(1, 0, 'item', name, 'unported'), found)
                self.assertEqual(self.ported.unported(pool, vocabulary, ported=self.after), ())

    def test_negative_control_a_second_retirement_is_refused(self):
        extra = dict(self.doc, batch='W21x', items=[], retires=['W05:armthrust'])
        with self.assertRaisesRegex(self.ported.PortedFragmentError, 'W05:armthrust is retired twice'):
            self.ported.build(self.fragments + [('i4.json', self.doc), ('zz.json', extra)])


class SourceDeltaTests(unittest.TestCase):
    """The declared transition / state deltas (tests/gen3_w21_delta.py); the W05 identities they must reproduce are pinned in
    test_gpu_engine_runswitch_speed_transition_delta.py and test_gpu_engine_request_law_transition_delta.py (no JAX)."""
    def test_undoing_the_deltas_leaves_no_w21_wire(self):
        for text, names in ((delta.before_w21_transition(), ('held_extra_draws', 'quick_claw', '_w21_', 'focus_band_event')),
                            (delta.before_w21_state(), delta.GEN3_W21_STATE_FIELDS)):
            ast.parse(text)
            for name in names:
                with self.subTest(name=name):
                    self.assertNotIn(name, text)

    def test_negative_control_an_edited_statement_is_refused(self):
        from tests.gpu_engine_gen3_wave9_delta import before_wave9_transition
        live = before_wave9_transition()
        changed = live.replace('_w21_total=jnp.where(_w05_move,_w05_total_damage,_w21_total)',
                               '_w21_total=jnp.where(_w05_move,_w21_total,_w21_total)')
        self.assertNotEqual(live, changed)
        with self.assertRaisesRegex(AssertionError, 'declared W21 edit not found exactly once'):
            delta.before_w21_transition(changed)

    def test_state_fields_follow_w17(self):
        tree = ast.parse((ROOT / 'gpu_engine' / 'state.py').read_text(encoding='utf-8'))
        state = next(n for n in ast.walk(tree) if isinstance(n, ast.ClassDef) and n.name == 'BattleState')
        fields = [s.target.id for s in state.body if isinstance(s, ast.AnnAssign)]
        self.assertEqual((len(fields), fields[111:113], fields[113:]),
                         (127, ['quick_claw_draw', 'held_extra_draws'],
                          ['crit_third_draws', 'last_item', 'mimic_restore', 'pp_ups', 'last_used_move',
                           'last_used_type', 'conversion_type_draws', 'bounce_accuracy_draws',
                           'last_attacked_move', 'last_attacker', 'prev_attacked_move', 'prev_attacker',
                           'caller_pick_draws', 'metronome_draws']))


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class LayoutTests(unittest.TestCase):
    def test_defaults_shapes_and_chance_positions(self):
        from gpu_engine import transition
        from gpu_engine.state import empty_state
        s = empty_state(3)
        self.assertEqual((s.quick_claw_draw.dtype, s.held_extra_draws.dtype), (np.int32, np.int32))
        self.assertEqual(np.asarray(s.quick_claw_draw).tolist(), [-1] * 3)
        self.assertEqual(s.held_extra_draws.shape, (3, 2, 15))
        self.assertFalse(np.asarray(s.held_extra_draws).any())
        fields = transition.ChanceInputs._fields
        self.assertEqual((len(fields), fields[10:]),
                         (21, ('multihit', 'delayed_accuracy', 'lock_fatigue', 'item_pick', 'quick_claw', 'held_extra',
                               'crit_third', 'conversion_type', 'bounce_accuracy', 'caller_pick', 'metronome')))
        for name in ('quick_claw', 'held_extra'):
            self.assertIsNone(transition.ChanceInputs._field_defaults[name])

    def test_salts_are_distinct(self):
        from gpu_engine import held_extra as h
        self.assertEqual((h.QUICK_CLAW_SALT, h.QUICK_CLAW_BOUND), (QUICK_CLAW_SALT, QUICK_CLAW_BOUND))
        self.assertEqual((h.HELD_EXTRA_SALT, h.HELD_EXTRA_BOUNDS), (HELD_EXTRA_SALT, HELD_EXTRA_BOUNDS))
        self.assertEqual(len({QUICK_CLAW_SALT, HELD_EXTRA_SALT, *OTHER_SALTS}), 2 + len(OTHER_SALTS))


# ----------------------------------------------------------------------------------------------- accuracy and Speed
@unittest.skipUnless(HAS_JAX, 'requires JAX')
class AccuracyTests(W21Harness, unittest.TestCase):
    def assert_boundary(self, cases):
        """Each case (label, move, edits, count): the move hits on roll count - 1 and misses on roll count."""
        lanes = [(move, edits) for _, move, edits, _ in cases for _ in range(2)]
        rolls = [roll for *_, count in cases for roll in (count - 1, count)]
        out = self.play(self.build(lanes), self.rolls(len(lanes), accuracy=rolls))
        landed = np.asarray(self.loss(out)) >= 20      # any landed hit here; a miss loses nothing
        for i, (label, *_) in enumerate(cases):
            with self.subTest(case=label):
                self.assertEqual(landed[2 * i:2 * i + 2].tolist(), [True, False])

    def test_integer_and_fractional_thresholds(self):
        """accuracy * 0.9 and * 0.95 in binary64, ceil: 100 -> 90 / 95 (integers), 95 -> 85.5 / 90.25 (86 / 91)."""
        powder, incense = item(1, BRIGHTPOWDER), item(1, LAXINCENSE)
        self.assert_boundary([('Tackle, no item', TACKLE, {}, 95), ('Tackle, Bright Powder', TACKLE, powder, 86),
                              ('Tackle, Lax Incense', TACKLE, incense, 91),
                              ('Quick Attack, Bright Powder', QUICKATTACK, powder, 90),
                              ('Quick Attack, Lax Incense', QUICKATTACK, incense, 95)])

    def test_a_fractional_relay_drops_the_ability_modifier(self):
        """runEvent applies the Q12 modifier only to an integer relay (sim/battle.ts:946-950). Accuracy 100 at evasion +1 is
        75.0: Hustle makes it 60, but with Bright Powder it is 67.5, so 68 with no Hustle. Compound Eyes on Tackle against
        Bright Powder: 85.5, so 86. Sand Veil in a sandstorm: 100 -> 80; 90.0 -> 72 and 95.0 -> 76 stay integers."""
        evades = {'boosts': [((1, 0, 6), 1)]}
        storm = merge(ability(1, SANDVEIL), {'weather': [((), SAND)], 'weather_counter': [((), 5)]})
        powder, incense = item(1, BRIGHTPOWDER), item(1, LAXINCENSE)
        self.assert_boundary([
            ('Hustle at evasion +1', QUICKATTACK, merge(evades, ability(0, HUSTLE)), 60),
            ('Hustle at evasion +1, Bright Powder', QUICKATTACK, merge(evades, ability(0, HUSTLE), powder), 68),
            ('Compound Eyes, Bright Powder', TACKLE, merge(ability(0, COMPOUNDEYES), powder), 86),
            ('Sand Veil', QUICKATTACK, storm, 80), ('Sand Veil, Bright Powder', QUICKATTACK, merge(storm, powder), 72),
            ('Sand Veil, Lax Incense', QUICKATTACK, merge(storm, incense), 76)])

    def test_only_the_targets_item_counts_and_never_on_an_ohko_move(self):
        """The attacker's own Bright Powder changes nothing (95 for Tackle). Fissure at equal levels keeps 30: the Gen 3 OHKO
        branch runs no ModifyAccuracy (data/mods/gen3/scripts.ts:368-378); 0.9 would give 27."""
        self.assert_boundary([('own Bright Powder', TACKLE, item(0, BRIGHTPOWDER), 95),
                              ('Fissure, Bright Powder', FISSURE, item(1, BRIGHTPOWDER), 30)])

    def test_triple_kicks_later_rolls(self):
        """Accuracy 90 re-rolled on kick 2 (multihit column 9): no item 90, Bright Powder 81.0, Lax Incense 85.5 (86)."""
        lanes = [(TRIPLEKICK, e) for e in ({}, item(1, BRIGHTPOWDER), item(1, LAXINCENSE)) for _ in range(2)]
        mh = w05.multihit_rows(6, {9: [89, 90, 80, 81, 85, 86]})
        out = self.play(self.build(lanes), self.rolls(6, mh=mh))
        self.assertEqual(self.loss(out), [sum(TRIPLE_KICK), TRIPLE_KICK[0]] * 3)


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class SpeedTests(W21Harness, unittest.TestCase):
    def speeds(self, lanes, claw):
        import jax.numpy as j
        s = self.build([(SPLASH, e) for e in lanes])._replace(quick_claw_draw=j.asarray(claw, j.int32))
        return np.asarray(self.t._speeds(s, self.table))

    def test_macho_brace_is_one_q12_chain_then_the_cap(self):
        """Side 0's Speed is 301. Brace 150 (150.5 rounds down); with paralysis one factor 512 / 4096 gives 38 (two separate
        roundings would give 37); Swift Swim in rain cancels it (301, not 300). Speed 1500 at +6 is 6000: Swift Swim gives the
        10000 cap; Swift Swim with Brace 6000 (halving a capped 10000 would give 5000)."""
        brace, par = item(0, MACHOBRACE), status(0, self.m.PAR)
        swim = merge(ability(0, SWIFTSWIM), {'weather': [((), RAIN)], 'weather_counter': [((), 5)]})
        fast = {'stats': [((0, 0, 5), 1500)], 'boosts': [((0, 0, 4), 6)]}
        got = self.speeds([{}, brace, par, merge(brace, par), merge(brace, swim), merge(fast, swim),
                           merge(fast, swim, brace)], [-1] * 7)
        self.assertEqual(got[:, 0].tolist(), [301, 150, 75, 38, 301, 10000, 6000])
        self.assertEqual(got[:, 1].tolist(), [200] * 7)

    def test_quick_claw_speed_and_sentinel(self):
        """65535 only at draw 0, for the holder only, fainted or not; -1 (no roll yet) and 1-4 leave the ordinary Speed."""
        claw, dead = item(1, QUICKCLAW), hp(target=0)
        got = self.speeds([claw] * 6 + [merge(claw, dead), merge(claw, dead), {}], [0, 1, 2, 3, 4, -1, 0, 1, 0])
        self.assertEqual(got[:, 1].tolist(), [65535, 200, 200, 200, 200, 200, 65535, 200, 200])
        self.assertEqual(got[:, 0].tolist(), [301] * 9)

    def test_macho_brace_changes_the_turn_order(self):
        """Side 0 at 40 HP. Speed 301 beats 200, so both moves run; at 150 it is knocked out before it moves."""
        lanes = [(TACKLE, merge(FOE_TACKLE, hp(user=40), e)) for e in ({}, item(0, MACHOBRACE))]
        out = self.play(self.build(lanes), self.rolls(2))
        self.assertEqual(self.loss(out), [TACKLE_HIT, 0])
        self.assertEqual(self.spent(out, 0), [1, 0])


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class QuickClawTests(W21Harness, unittest.TestCase):
    def test_a_lucky_holder_moves_first_but_priority_still_wins(self):
        """Side 1 (slower) holds Quick Claw. 0-1: side 0 at 40 HP: draw 0 knocks it out before it moves, draw 1 does not.
        2: Quick Attack against a lucky holder at 40 HP: the holder falls first. 3: draw 0 with no holder changes nothing."""
        claw = item(1, QUICKCLAW)
        low = merge(FOE_TACKLE, hp(user=40))
        lanes = [(TACKLE, merge(low, claw)), (TACKLE, merge(low, claw)),
                 (QUICKATTACK, merge(FOE_TACKLE, hp(user=40, target=40), claw)), (TACKLE, low)]
        out = self.play(self.build(lanes), self.rolls(4, claw=[0, 1, 0, 0]))
        self.assertEqual(self.spent(out, 0), [0, 1, 1, 1])
        self.assertEqual(self.spent(out, 1), [1, 1, 0, 1])
        self.assertEqual(self.at(out, 'hp', 0).tolist(), [0, 0, 40, 0])
        self.assertEqual(np.asarray(out.quick_claw_draw).tolist(), [0, 1, 0, 0])

    def test_two_lucky_holders_use_the_tie_coin(self):
        """Both hold Quick Claw at draw 0, both at 40 HP: draws[0][0] 0 lets side 0 move first, 1 side 1. At draw 1 the
        ordinary Speeds (301 against 200) order them whatever the coin says."""
        both = merge(FOE_TACKLE, hp(user=40, target=40), item(0, QUICKCLAW), item(1, QUICKCLAW))
        chance = self.rolls(4, claw=[0, 0, 1, 1])
        chance = chance._replace(draws=chance.draws.at[:, 0, 0].set(np.asarray([0, 1, 0, 1], np.int32)))
        out = self.play(self.build([(TACKLE, both)] * 4), chance)
        self.assertEqual(self.spent(out, 0), [1, 0, 1, 1])
        self.assertEqual(self.spent(out, 1), [0, 1, 0, 0])

    def test_the_residual_is_sorted_with_the_same_roll(self):
        """Side 0 is poisoned at 40 HP (the tick is 40), side 1 has Leech Seed (its drain heals side 0 by 40). Side 0 first
        dies; side 1 first heals it to 80, so it ends at 40. Speed 301 goes first; a lucky slower holder, or side 0's Macho
        Brace, puts side 1 first."""
        base = merge(hp(user=40), status(0, self.m.PSN), {'volatile': [((1, 0), LEECH_SEED)]})
        lanes = [(SPLASH, merge(base, item(1, QUICKCLAW)))] * 2 + [(SPLASH, merge(base, item(0, MACHOBRACE)))]
        out = self.play(self.build(lanes), self.rolls(3, claw=[1, 0, 1]))
        self.assertEqual(self.at(out, 'hp', 0).tolist(), [0, 40, 40])

    def test_lead_entry_sees_no_roll(self):
        """initialize sorts the leads while the draw is still -1, even inside a step whose fresh roll is 0; the step then
        installs its roll for turn one."""
        import jax.numpy as j
        claw = merge(item(1, QUICKCLAW), {'entry_pending': [((0,), True), ((1,), True)]})
        state = self.build([(SPLASH, claw)] * 2)
        seen, original = [], self.h.action_speed

        def record(*args, **kwargs):
            seen.append(np.asarray(kwargs['quick_claw_draw']).copy())
            return original(*args, **kwargs)
        with mock.patch.object(self.h, 'action_speed', record):
            started = self.t.initialize(state, self.table, tie_coin=j.zeros(2, j.int32))
        self.assertTrue(seen)
        self.assertEqual({int(v) for a in seen for v in a.ravel()}, {-1})
        self.assertEqual(np.asarray(started.quick_claw_draw).tolist(), [-1, -1])
        out = self.play(state, self.rolls(2, claw=[0, 3]))
        self.assertEqual(np.asarray(out.quick_claw_draw).tolist(), [0, 3])

    def test_a_replacement_keeps_the_roll_and_the_next_turn_takes_a_new_one(self):
        """Side 1 is knocked out; its replacement step is given other fresh rolls, which are ignored."""
        state = self.build([(TACKLE, hp(target=40))] * 2)
        fallen = self.play(state, self.rolls(2, claw=[0, 2]))
        self.assertEqual(np.asarray(fallen.forced_switch)[:, 1].tolist(), [True, True])
        entered = self.play(fallen, self.rolls(2, claw=[3, 0]), actions=[[0, 4]] * 2)
        self.assertEqual(np.asarray(entered.active)[:, 1].tolist(), [1, 1])
        self.assertEqual(np.asarray(entered.quick_claw_draw).tolist(), [0, 2])
        turn = self.play(entered, self.rolls(2, claw=[3, 0]))
        self.assertEqual(np.asarray(turn.quick_claw_draw).tolist(), [3, 0])

    def test_an_invalid_request_installs_no_roll(self):
        import jax.numpy as j
        out = self.step(self.build([(SPLASH, {})]), j.asarray([[9, 0]], j.int32), self.table, self.rolls(1, claw=0))
        self.assertEqual(np.asarray(out.invalid_actions).tolist(), [True])
        self.assertEqual(np.asarray(out.state.quick_claw_draw).tolist(), [-1])


# ------------------------------------------------------------------------------------------------------- Focus Band
@unittest.skipUnless(HAS_JAX, 'requires JAX')
class FocusBandTests(W21Harness, unittest.TestCase):
    BAND = item(1, FOCUSBAND)

    def run_band(self, lanes, cols, **kwargs):
        n = len(lanes)
        out = self.play(self.build([(move, merge(self.BAND, e)) for move, e in lanes]),
                        self.rolls(n, held=held_rows(n, cols), **kwargs))
        return out, self.total(self.bands, 0, n), self.total(self.bands, 1, n)

    def test_a_draw_is_not_an_activation(self):
        """Tackle, 46. 0 lethal at 40, roll 0: 1 HP. 1 roll 1: out. 2 not lethal: drawn, no save, full damage. 3 a Substitute
        hit runs no Damage event: no draw. 4 a miss: no draw. 5 Protect: no draw. 6 at 1 HP, roll 0: stays at 1."""
        lanes = [(TACKLE, hp(target=40)), (TACKLE, hp(target=40)), (TACKLE, {}), (TACKLE, merge(hp(target=40), sub(200))),
                 (TACKLE, hp(target=40)), (TACKLE, merge(hp(target=40), w05.PROTECTS)), (TACKLE, hp(target=1))]
        out, drawn, saved = self.run_band(lanes, {BAND_1: [0, 1, 0, 0, 0, 0, 0]}, accuracy=[0, 0, 0, 0, 95, 0, 0])
        self.assertEqual(self.at(out, 'hp', 1).tolist(), [1, 0, 320 - TACKLE_HIT, 40, 40, 40, 1])
        self.assertEqual(drawn, [1, 1, 1, 0, 0, 0, 1])
        self.assertEqual(saved, [1, 0, 0, 0, 0, 0, 1])

    def test_endure_and_false_swipe_run_first(self):
        """Both cap lethal damage at hp - 1, so Focus Band draws and saves nobody; at 1 HP they relay 0, which stops the event
        before its handler: no draw (sim/battle.ts:929-937). False Swipe that is not lethal draws; one that breaks a Substitute
        does not. Roll 0 throughout."""
        lanes = [(TACKLE, merge(hp(target=30), w05.ENDURES)), (TACKLE, merge(hp(target=1), w05.ENDURES)),
                 (FALSESWIPE, hp(target=40)), (FALSESWIPE, hp(target=1)), (FALSESWIPE, {}),
                 (FALSESWIPE, merge(hp(target=40), sub(30)))]
        out, drawn, saved = self.run_band(lanes, {BAND_1: 0})
        self.assertEqual(self.at(out, 'hp', 1).tolist(), [1, 1, 1, 1, 320 - FALSESWIPE_HIT, 40])
        self.assertEqual(self.at(out, 'substitute_hp', 1).tolist()[5], 0)
        self.assertEqual(drawn, [1, 0, 1, 0, 1, 0])
        self.assertEqual(saved, [0] * 6)

    def test_every_hit_has_its_own_column(self):
        """Arm Thrust, five hits of 28 into 60 HP: 32, 4, then lethal. 0 column 8 (hit 3) 0, column 9 (hit 4) 9: saved, then
        out: four draws. 1 columns 8-10 all 0: 1 HP after five hits. 2 only columns 6 and 7 are 0: hits 1 and 2 were not
        lethal, so hit 3 is out: three draws. 3-4 Bonemerang (44) into 60: hit 2 reads column 7."""
        lanes = [(ARMTHRUST, hp(target=60))] * 3 + [(BONEMERANG, hp(target=60))] * 2
        cols = {BAND_1: [9, 9, 0, 0, 0], BAND_2: [9, 9, 0, 0, 9], BAND_3: [0, 0, 9, 9, 9], BAND_4: [9, 0, 9, 9, 9],
                BAND_5: [9, 0, 9, 9, 9]}
        out, drawn, saved = self.run_band(lanes, cols)
        self.assertEqual(self.at(out, 'hp', 1).tolist(), [0, 1, 0, 1, 0])
        self.assertEqual(drawn, [4, 5, 3, 2, 2])
        self.assertEqual(saved, [1, 3, 0, 1, 0])

    def test_the_actors_row_is_read_on_either_seat(self):
        """Side 1 attacks a holder on side 0 at 40 HP: row 1's column 6 decides, row 0's does not."""
        lanes = [(SPLASH, merge(FOE_TACKLE, item(0, FOCUSBAND), hp(user=40)))] * 2
        held = held_rows(2, {BAND_1: [0, 9]}, side=1)
        held[:, 0, BAND_1] = [9, 0]
        out = self.play(self.build(lanes), self.rolls(2, held=held))
        self.assertEqual(self.at(out, 'hp', 0).tolist(), [1, 0])

    def test_counter_sees_the_capped_damage_and_nothing_at_one_hp(self):
        """Counter's -101 handler follows Focus Band's -40: 39 lost at 40 HP gives 78 back; an activation at 1 HP relays 0 and
        stops the event, so Counter has no record and fails."""
        out, _, saved = self.run_band([(TACKLE, merge(foe_moves(COUNTER), hp(target=h))) for h in (40, 1)], {BAND_1: 0})
        self.assertEqual(saved, [1, 1])
        self.assertEqual(self.at(out, 'hp', 1).tolist(), [1, 1])
        self.assertEqual(self.at(out, 'hp', 0).tolist(), [320 - 2 * 39, 320])

    def confused(self, n, held, side=0):
        chance = self.rolls(n, held=held)
        return chance._replace(draws=chance.draws.at[:, side, 3].set(99))

    def test_the_holders_own_confusion_hit(self):
        """The self-hit (35) at 20 HP reads column 13 of the holder's own row. 0 saved at 1 HP, and since nobody fainted the
        foe still moves (WIRE-RULINGS I4.R1). 1 not saved: the queue is cancelled. 2 no item. 3 not lethal: 285."""
        dazed = {'confusion_counter': [((0, 0), 3)]}
        band = item(0, FOCUSBAND)
        lanes = [(TACKLE, merge(dazed, band, hp(user=20))), (TACKLE, merge(dazed, band, hp(user=20))),
                 (TACKLE, merge(dazed, hp(user=20))), (TACKLE, merge(dazed, band))]
        out = self.play(self.build(lanes), self.confused(4, held_rows(4, {CONFUSION: [0, 9, 0, 0]})))
        self.assertEqual(self.at(out, 'hp', 0).tolist(), [1, 0, 0, 320 - SELF_HIT])
        self.assertEqual(self.spent(out, 1), [1, 0, 0, 1])
        self.assertEqual(self.total(self.bands, 1, 4), [1, 0, 0, 0])

    def test_the_confusion_column_is_the_holders_own_row(self):
        lanes = [(SPLASH, merge({'confusion_counter': [((1, 0), 3)]}, self.BAND, hp(target=20)))] * 2
        held = held_rows(2, {CONFUSION: [0, 9]}, side=1)
        held[:, 0, CONFUSION] = [9, 0]
        out = self.play(self.build(lanes), self.confused(2, held, side=1))
        self.assertEqual(self.at(out, 'hp', 1).tolist(), [1, 0])

    def test_pursuit_interception(self):
        """Pursuit doubles to 69 on a switching target (I4.R4), with Shell Bell on the pursuer at 100 HP. 0 saved at 1 HP:
        39 lost, 4 healed. 1 out: 40 lost, 5 healed; the chosen switch still happens. 2 a Substitute takes the hit: no draw
        and no heal. 3 not lethal: 69 lost, 8 healed."""
        bell = merge(item(0, SHELLBELL), hp(user=100))
        lanes = [(PURSUIT, merge(bell, hp(target=40))), (PURSUIT, merge(bell, hp(target=40))),
                 (PURSUIT, merge(bell, hp(target=40), sub(30))), (PURSUIT, bell)]
        state = self.build([(move, merge(self.BAND, e)) for move, e in lanes])
        out = self.play(state, self.rolls(4, held=held_rows(4, {BAND_1: [0, 9, 0, 0]})), actions=[[0, 4]] * 4)
        self.assertEqual(np.asarray(out.active)[:, 1].tolist(), [1] * 4)
        self.assertEqual(self.at(out, 'hp', 1).tolist(), [1, 0, 40, 320 - PURSUIT_HIT])
        self.assertEqual(self.at(out, 'hp', 0).tolist(), [104, 105, 100, 108])
        self.assertEqual(self.total(self.bands, 0, 4), [1, 1, 0, 1])
        self.assertEqual(self.total(self.bands, 1, 4), [1, 0, 0, 0])


# ------------------------------------------------------------------------------------------------------ King's Rock
@unittest.skipUnless(HAS_JAX, 'requires JAX')
class KingsRockTests(W21Harness, unittest.TestCase):
    ROCK = item(0, KINGSROCK)

    def run_rock(self, lanes, cols, foe=FOE_TACKLE, **kwargs):
        n = len(lanes)
        out = self.play(self.build([(move, merge(self.ROCK, foe, e)) for move, e in lanes]),
                        self.rolls(n, held=held_rows(n, cols), **kwargs))
        moved = [lost == TACKLE_HIT for lost in self.loss(out, side=0)]
        return out, moved, self.total(self.rocks, 0, n), self.total(self.rocks, 1, n)

    def test_chance_and_gates(self):
        """0-1 the 10% boundary; 2-3 Serene Grace's 20%; 4 Shield Dust removes the secondary (no draw); 5 Inner Focus and 6-7
        a standing or broken Substitute draw but flinch nobody."""
        lanes = [(TACKLE, {}), (TACKLE, {}), (TACKLE, ability(0, SERENEGRACE)), (TACKLE, ability(0, SERENEGRACE)),
                 (TACKLE, ability(1, SHIELDDUST)), (TACKLE, ability(1, INNERFOCUS)), (TACKLE, sub(200)), (TACKLE, sub(30))]
        _, moved, drawn, flinched = self.run_rock(lanes, {0: [9, 10, 19, 20, 0, 0, 0, 0]})
        self.assertEqual(moved, [False, True, False, True, True, True, True, True])
        self.assertEqual(drawn, [1, 1, 1, 1, 0, 1, 1, 1])
        self.assertEqual(flinched, [1, 0, 1, 0, 0, 0, 0, 0])

    def test_no_item_an_unlisted_move_a_miss_and_twineedle(self):
        """Roll 0 everywhere. No holder, Pursuit (not on the list, no switch), a missed Tackle and Twineedle (its own 20%
        poison only) never draw a King's Rock roll."""
        lanes = [(TACKLE, item(0, 0)), (PURSUIT, {}), (TACKLE, {}), (TWINEEDLE, {})]
        _, moved, drawn, _ = self.run_rock(lanes, {c: 0 for c in range(6)}, accuracy=[0, 0, 95, 0])
        self.assertEqual(moved, [True] * 4)
        self.assertEqual(drawn, [0] * 4)

    def test_it_is_a_second_secondary_with_its_own_roll(self):
        """Twister (20% flinch) and Dragon Breath (30% paralysis), secondary[0] against column 0. 0 Twister's own flinch; 1
        only King's Rock's; 2 neither; 3 Dragon Breath with both: paralysed and flinched; 4 only the paralysis; 5 only the
        flinch."""
        lanes = [(TWISTER, {})] * 3 + [(DRAGONBREATH, {})] * 3
        out, moved, drawn, _ = self.run_rock(lanes, {0: [99, 9, 10, 9, 10, 9]}, secondary=[19, 20, 20, 29, 29, 30])
        self.assertEqual(moved, [False, False, True, False, True, False])
        self.assertEqual(drawn, [1] * 6)
        self.assertEqual((self.at(out, 'status', 1) == self.m.PAR).tolist(), [False, False, False, True, True, False])

    def test_each_hit_reads_its_own_column(self):
        """0 Arm Thrust, five hits, only column 4 lucky: flinch. 1 two hits (count index 0) with column 2 lucky: hit 3 never
        runs, no flinch. 2-3 Bonemerang's hits read columns 0 and 1. 4 Bonemerang stops after a first-hit KO: one draw."""
        lanes = [(ARMTHRUST, {})] * 2 + [(BONEMERANG, {})] * 2 + [(BONEMERANG, hp(target=40))]
        cols = {0: [99, 99, 0, 99, 99], 1: [99, 99, 99, 0, 0], 2: [99, 0, 99, 99, 99], 4: [0, 99, 99, 99, 99]}
        _, moved, drawn, flinched = self.run_rock(lanes, cols, mh=w05.multihit_rows(5, {0: [7, 0, 7, 7, 7]}))
        self.assertEqual(moved[:4], [False, True, False, False])
        self.assertEqual(drawn, [5, 2, 2, 2, 1])
        self.assertEqual(flinched, [1, 0, 1, 1, 0])

    def test_a_focus_punch_user_draws_and_does_not_flinch(self):
        _, _, drawn, flinched = self.run_rock([(TACKLE, {}), (TACKLE, foe_moves(TACKLE))], {0: 0}, foe=foe_moves(FOCUSPUNCH))
        self.assertEqual((drawn, flinched), ([1, 1], [0, 1]))


# ------------------------------------------------------------------------------------------------------- Shell Bell
@unittest.skipUnless(HAS_JAX, 'requires JAX')
class ShellBellTests(W21Harness, unittest.TestCase):
    def healed_to(self, lanes, **kwargs):
        out = self.play(self.build([(move, merge(item(0, SHELLBELL), e)) for move, e in lanes]),
                        self.rolls(len(lanes), **kwargs))
        return self.at(out, 'hp', 0).tolist()

    def test_the_heal_is_an_eighth_of_the_hp_really_lost(self):
        """User at 100 HP, Tackle 46. 0: 5. 1 overkill on 17 HP: 2, not 5. 2 on 7 HP: the minimum 1. 3-4 a standing or broken
        Substitute: nothing. 5 full HP: nothing. 6 at 318: capped at 320. 7 Protect: nothing."""
        low = hp(user=100)
        lanes = [(TACKLE, low), (TACKLE, hp(user=100, target=17)), (TACKLE, hp(user=100, target=7)),
                 (TACKLE, merge(low, sub(200))), (TACKLE, merge(low, sub(30))), (TACKLE, {}), (TACKLE, hp(user=318)),
                 (TACKLE, merge(low, w05.PROTECTS))]
        self.assertEqual(self.healed_to(lanes), [105, 102, 101, 100, 100, 320, 320, 100])

    def test_the_hits_are_summed_and_recoil_comes_first(self):
        """0 five Arm Thrust hits: 140 // 8 = 17 (15 if floored per hit). 1 a 40-HP Substitute takes hits 1 and 2: 84 // 8 =
        10. 2 Bonemerang: 88 // 8 = 11. 3 Double-Edge (153): 51 recoil, then 19. 4 from 52 HP: 1, then 20. 5 from 51 HP: the
        recoil KO is not healed. 6 a miss: nothing. 7 Splash: nothing."""
        self.assertEqual(DOUBLEEDGE_HIT // 3, 51)
        low = hp(user=100)
        lanes = [(ARMTHRUST, low), (ARMTHRUST, merge(low, sub(40))), (BONEMERANG, low), (DOUBLEEDGE, low),
                 (DOUBLEEDGE, hp(user=52)), (DOUBLEEDGE, hp(user=51)), (TACKLE, low), (SPLASH, low)]
        self.assertEqual(self.healed_to(lanes, accuracy=[0, 0, 0, 0, 0, 0, 95, 0]), [117, 110, 111, 68, 20, 0, 100, 100])

    def test_liquid_ooze_does_not_answer_it(self):
        """Shell Bell is a plain heal, not a drain: Liquid Ooze (onSourceTryHeal on drain / leechseed effects) leaves it."""
        self.assertEqual(self.healed_to([(TACKLE, merge(hp(user=100), ability(1, LIQUIDOOZE)))]), [105])


# ----------------------------------------------------------------------------------- the no-item plane and the streams
@unittest.skipUnless(HAS_JAX, 'requires JAX')
class UnchangedTests(W21Harness, unittest.TestCase):
    def test_without_a_holder_the_step_equals_the_table_without_the_items(self):
        """Every field equals the step with MoveTable.held_extra None (and multihit None, which needs it), with every held
        roll lucky, on ordinary, multi-hit, recoil, confused, paralysed, Endure and Pursuit lanes."""
        par = status(0, self.m.PAR)
        lanes = [(TACKLE, FOE_TACKLE), (BONEMERANG, FOE_TACKLE), (DOUBLEEDGE, hp(target=100)),
                 (TACKLE, merge(FOE_TACKLE, {'confusion_counter': [((0, 0), 3)]}, hp(user=20))), (TACKLE, merge(par, FOE_TACKLE)),
                 (TACKLE, merge(w05.ENDURES, hp(target=30))), (FALSESWIPE, hp(target=40)), (PURSUIT, FOE_TACKLE)]
        state = self.build(lanes)
        chance = self.rolls(8, held=np.zeros((8, 2, 15), np.int32), claw=0)
        chance = chance._replace(draws=chance.draws.at[3, 0, 3].set(99))
        bare = self.table._replace(held_extra=None, multihit=None, special_damage=None, future_attack=None)
        for actions in (None, [[0, 4]] * 8):
            a = self.play(state, chance, actions=actions)
            b = self.play(state, chance, table=bare, actions=actions)
            for field in a._fields:
                with self.subTest(field=field, actions=actions):
                    np.testing.assert_array_equal(np.asarray(getattr(a, field)), np.asarray(getattr(b, field)))


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class StreamTests(W21Harness, unittest.TestCase):
    def test_sampled_streams_are_their_own_fold_ins(self):
        """Each stream is the literal fold_in of the split key; a caller that passes None gets those values; the keys advance
        the same way; and the ordinary draws are still the plain draw from the split key."""
        import jax
        import jax.numpy as j
        lanes = [(TACKLE, merge(FOE_TACKLE, item(0, KINGSROCK), item(1, FOCUSBAND), hp(target=40)))] * 64
        state = self.build(lanes)
        keys = jax.vmap(lambda key:jax.random.split(key, 2))(state.keys)[:, 1]
        claw = jax.vmap(lambda key:jax.random.randint(jax.random.fold_in(key, QUICK_CLAW_SALT), (), 0, 5))(keys)
        held = jax.vmap(lambda key:jax.random.randint(jax.random.fold_in(key, HELD_EXTRA_SALT), (2, 15), 0,
                                                      j.asarray(HELD_EXTRA_BOUNDS, j.int32)))(keys)
        full = self.t.sample_chance_inputs(state)
        np.testing.assert_array_equal(np.asarray(full.quick_claw), np.asarray(claw))
        np.testing.assert_array_equal(np.asarray(full.held_extra), np.asarray(held))
        plain = jax.vmap(lambda key:jax.random.randint(key, (2, 12), 0, j.asarray(
            [2, 100, 100, 100, 16, 16, 100, 4, 8, 2, 2, 2], j.int32)))(keys)
        np.testing.assert_array_equal(np.asarray(full.draws), np.asarray(plain))
        explicit = self.play(state, self.rolls(64, held=held, claw=np.asarray(claw)))
        implicit = self.play(state, self.rolls(64)._replace(quick_claw=None, held_extra=None))
        for field in explicit._fields:
            with self.subTest(field=field):
                np.testing.assert_array_equal(np.asarray(getattr(explicit, field)), np.asarray(getattr(implicit, field)))
        self.assertEqual(np.asarray(implicit.quick_claw_draw).tolist(), np.asarray(claw).tolist())

    def test_a_wrong_shape_is_refused(self):
        import jax.numpy as j
        state, chance = self.build([(SPLASH, {})]), self.rolls(1)
        actions = j.zeros((1, 2), j.int32)
        for bad in (chance._replace(quick_claw=j.zeros((1, 2), j.int32)),
                    chance._replace(held_extra=j.zeros((1, 2, 14), j.int32)),
                    chance._replace(quick_claw=j.zeros(1, j.float32))):
            with self.assertRaisesRegex(ValueError, 'chance inputs must have declared integer batch shapes'):
                self.t.step_with_chance(state, actions, self.table, bad)


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class SuspensionTests(W21Harness, unittest.TestCase):
    """P8 / P9 / X28. Side 0 (faster) Baton Passes, side 1's Tackle stays queued, the turn pauses, and the resuming step runs
    it into the entrant, which holds Focus Band at 40 HP. Lane 2 is Splash: no pause."""
    ENTRANT = merge(FOE_TACKLE, {'item': [((0, 1), FOCUSBAND)], 'hp': [((0, 1), 40)]})
    LANES = [(BATONPASS, ENTRANT)] * 2 + [(SPLASH, ENTRANT)]
    PAUSED = np.asarray([True, True, False])
    SAVED, FRESH = [0, 9, 0], [9, 0, 9]           # row 1's column 6 at the pausing and the resuming step
    SAVED_CLAW, FRESH_CLAW = [0, 2, 1], [3, 0, 4]
    ACTIONS = [[4, 0], [4, 0], [0, 0]]

    def pause(self):
        first = held_rows(3, {BAND_1: self.SAVED}, side=1)
        first[:, 0, :6] = 17                      # a value in cells nothing reads: the whole block is saved verbatim
        return first, self.play(self.build(self.LANES), self.rolls(3, held=first, claw=self.SAVED_CLAW))

    def resume(self, paused):
        return self.play(paused, self.rolls(3, held=held_rows(3, {BAND_1: self.FRESH}, side=1), claw=self.FRESH_CLAW),
                         actions=self.ACTIONS)

    def test_both_streams_are_saved(self):
        first, paused = self.pause()
        self.assertEqual(np.asarray(paused.pending_residual).tolist(), self.PAUSED.tolist())
        np.testing.assert_array_equal(np.asarray(paused.held_extra_draws), np.where(self.PAUSED[:, None, None], first, 0))
        self.assertEqual(np.asarray(paused.quick_claw_draw).tolist(), self.SAVED_CLAW)

    def test_the_resumed_hit_reads_the_saved_values(self):
        """Lane 0 is saved (saved 0, fresh 9), lane 1 is not (saved 9, fresh 0). The Quick Claw roll is kept on the resumed
        lanes, even after the turn ends, and fresh on the lane that answered a move request."""
        _, paused = self.pause()
        out = self.resume(paused)
        self.assertEqual(np.asarray(out.active)[:2, 0].tolist(), [1, 1])
        self.assertEqual(np.asarray(out.hp)[:2, 0, 1].tolist(), [1, 0])
        self.assertEqual(np.asarray(out.quick_claw_draw).tolist(), [0, 2, 4])
        self.assertFalse(bool(np.asarray(out.pending_residual)[0]))
        self.assertFalse(np.asarray(out.held_extra_draws)[0].any())

    def test_negative_control_swapping_the_saved_block_swaps_the_result(self):
        _, paused = self.pause()
        swapped = paused._replace(held_extra_draws=paused.held_extra_draws.at[:2, 1, BAND_1].set(np.asarray([9, 0], np.int32)))
        self.assertEqual(np.asarray(self.resume(swapped).hp)[:2, 0, 1].tolist(), [0, 1])


# ------------------------------------------------------------------------------------------------ planners and mirrors
@unittest.skipUnless(HAS_JAX, 'requires JAX')
class HeldReadTests(unittest.TestCase):
    """Both planners' _held_reads on a host table, and the ordinary native step's refusal (no pins)."""
    # Items: 1 Quick Claw, 2 Focus Band, 3 King's Rock. Moves: 1 Tackle, 2 a [2,5] member, 3 a status move (not listed).
    TABLE = {'held_extra': {'quick_claw': [False, True, False, False], 'focus_band': [False, False, True, False],
                            'kings_rock': [False, False, False, True], 'kings_rock_move': [False, True, True, False]},
             'multihit': {'hits': [0, 0, -1, 0], 'contact_per_hit': [False] * 4}, 'damage_moves': {'hits': [1, 1, -1, 1]}}

    def test_reads_and_partitions(self):
        from gpu_engine import chance_consumers, finite_law, phase_d_chance
        self.assertEqual(tuple(finite_law.COORDINATES[-43:-12]), HELD_LAYOUT)
        bounds = dict(HELD_LAYOUT)
        want = {'quick_claw': [Fraction(1, 5), Fraction(4, 5)],
                'held_extra.0.0': [Fraction(1, 10), Fraction(1, 10), Fraction(4, 5)],
                'held_extra.0.6': [Fraction(1, 10), Fraction(9, 10)], 'held_extra.1.13': [Fraction(1, 10), Fraction(9, 10)]}
        for planner in (chance_consumers, phase_d_chance):
            reads = lambda items, selected, confusable=(False, False), replacement=False: planner._held_reads(
                self.TABLE, items, selected, confusable, replacement=replacement)
            with self.subTest(planner=planner.__name__):
                self.assertEqual(tuple(planner.HELD_COORDINATES), HELD_LAYOUT)
                got = reads({0, 1, 2, 3}, [{1}, {3}], (False, True))
                self.assertEqual(set(got), {'quick_claw', 'held_extra.0.0', 'held_extra.0.6', 'held_extra.1.6',
                                            'held_extra.1.13'})
                for name, cells in want.items():
                    self.assertEqual(w05._cells(bounds[name], got[name]), sorted(cells))
                # Five hits: five columns of each kind, never the reserved columns 5, 11, 12 and 14.
                self.assertEqual(set(reads({2, 3}, [set(), {2}])), {f'held_extra.1.{c}' for c in (0, 1, 2, 3, 4, 6, 7, 8, 9, 10)})
                # Controls: no holder, one item only, a replacement request, a table without the group.
                self.assertEqual(reads({0}, [{1}, {2}], (True, True)), {})
                self.assertEqual(set(reads({1}, [{1}, {2}], (True, True))), {'quick_claw'})
                self.assertEqual(reads({1, 2, 3}, [{1}, {2}], (True, True), replacement=True), {})
                self.assertEqual(planner._held_reads({}, {1, 2, 3}, [{1}, {1}], (True, True), replacement=False), {})

    def test_an_active_item_axis_refuses_the_native_ordinary_request(self):
        from gpu_engine import finite_law, ordinary_law as law
        from test_gpu_engine_gen3_w03b_ordinary import _stub, _values
        fields = finite_law.chance_fields(_values())
        self.assertEqual((fields['quick_claw'], fields['held_extra']), (0, [[0] * 15] * 2))
        request = law._native_request(_stub(w05._multihit_plan()), fields)
        self.assertEqual(tuple(request['chance']), law.NATIVE_STEP_CHANCE)
        for active in (('quick_claw',), ('held_extra.0.0', 'held_extra.1.13')):
            with self.subTest(active=active):
                with self.assertRaisesRegex(ValueError, '^ORDINARY_NATIVE_HELD_ITEM_CONSUMER: ' + ','.join(active) + '$'):
                    law._native_request(_stub(w05._multihit_plan(*active)), fields)


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class PlannerTests(unittest.TestCase):
    """The registered axes through the real plan_for_state of both planners, on the W05 planner fixture. The authored table
    gives every item id the three flags, so whatever the fixture holds reaches each reader."""
    @classmethod
    def setUpClass(cls):
        w05.PlannerTests.setUpClass()
        cls.host = w05.PlannerTests('test_controls_still_plan')

    @staticmethod
    def items_on(t):
        width = 4096
        on = [True] * width
        t['held_extra'] = dict(evasion_item=[0] * width, macho_brace=[False] * width, quick_claw=list(on), focus_band=list(on),
                               kings_rock=list(on), shell_bell=[False] * width, kings_rock_move=[p > 0 for p in t['power']])

    def test_axes_and_controls(self):
        names = [name for name, _ in HELD_LAYOUT]
        for planner in self.host.planners:
            for move, hits in (('tackle', 1), ('armthrust', 5)):
                with self.subTest(planner=planner.__name__, move=move):
                    plan = self.host.plan(planner, move, edit=self.items_on, cap=10 ** 30)
                    self.assertIsInstance(plan, planner.ConsumerPlan, plan)
                    self.assertEqual([a.coordinate for a in plan.axes if a.coordinate in names], names)
                    active = {a.coordinate for a in plan.axes if a.coordinate in names and a.observations}
                    self.assertIn('quick_claw', active)
                    wanted = {f'held_extra.0.{c}' for h in range(1, hits + 1) for c in (h - 1, 5 + h)}
                    self.assertEqual({c for c in active if c.startswith('held_extra.0.') and c != 'held_extra.0.13'}, wanted)
            with self.subTest(planner=planner.__name__, control='no item'):
                plan = self.host.plan(planner, 'tackle')
                self.assertIsInstance(plan, planner.ConsumerPlan, plan)
                self.assertFalse([a.coordinate for a in plan.axes if a.coordinate in names and a.observations])


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class MirrorTests(unittest.TestCase):
    def test_future_state_refusals(self):
        from gpu_engine import future_state as f
        from test_gpu_engine_future_state import FAKE, fixture

        def codes(edit):
            data, meta = fixture()
            edit(data)
            return {g.code for g in getattr(f.native_input_from_jax(data, None, meta, module=FAKE), 'gaps', ())}
        names = {'HELD_EXTRA_DRAWS_UNREPRESENTED', 'INVALID_QUICK_CLAW_DRAW'}
        self.assertEqual(codes(lambda d: None) & names, set())
        self.assertEqual(codes(lambda d: d['held_extra_draws'][1].__setitem__(13, 5)) & names, {'HELD_EXTRA_DRAWS_UNREPRESENTED'})
        self.assertEqual(codes(lambda d: d.__setitem__('quick_claw_draw', 5)) & names, {'INVALID_QUICK_CLAW_DRAW'})

    def test_fidelity_tape_samples_and_replays(self):
        import jax.numpy as j
        from gpu_engine import fidelity, transition, v2e_regress
        from gpu_engine.state import empty_state
        for mirror in (fidelity, v2e_regress):
            self.assertEqual((mirror.QUICK_CLAW_SALT, mirror.QUICK_CLAW_BOUND), (QUICK_CLAW_SALT, QUICK_CLAW_BOUND))
            self.assertEqual((mirror.HELD_EXTRA_SALT, mirror.HELD_EXTRA_BOUNDS), (HELD_EXTRA_SALT, HELD_EXTRA_BOUNDS))
        state = empty_state(1, seed=21)
        sampled, tape = transition.sample_chance_inputs(state), fidelity.chance_tape(state, 0, 0)
        self.assertEqual(tape['quick_claw'], int(np.asarray(sampled.quick_claw)[0]))
        self.assertEqual(tape['held_extra'], np.asarray(sampled.held_extra)[0].tolist())
        saved = np.arange(30, dtype=np.int32).reshape(1, 2, 15) % np.asarray(HELD_EXTRA_BOUNDS, np.int32)
        paused = state._replace(pending_residual=j.ones(1, bool), held_extra_draws=j.asarray(saved),
                                quick_claw_draw=j.asarray([3], j.int32))
        tape = fidelity.chance_tape(paused, 0, 1)
        self.assertEqual((tape['quick_claw'], tape['held_extra']), (3, saved[0].tolist()))


# ----------------------------------------------------------------------------------------------------- public hooks
@unittest.skipUnless(HAS_JAX, 'requires JAX')
class PublicTests(unittest.TestCase):
    def test_shell_bell_names_the_item_and_a_focus_band_save_does_not(self):
        """-heal|..|[from] item: Shell Bell reveals the item. -activate|..|item: Focus Band carries no [from] item tag, and
        the B2 reader takes no item from it, so the kernel reveals none. A Shell Bell that heals nothing (full HP) stays
        hidden."""
        import jax.numpy as j
        import test_gpu_engine_gen3_w05_public as w05p

        class Device(w05p.W05Device, unittest.TestCase):   # local, so the loader does not collect it
            pass
        Device.setUpClass()
        self.addCleanup(Device.tearDownClass)
        Device.table = Device.t.tables_from_metadata(transition_metadata())
        host = Device()
        lanes = [(TACKLE, merge(item(0, SHELLBELL), hp(user=100))), (TACKLE, merge(item(1, FOCUSBAND), hp(target=40))),
                 (TACKLE, item(0, SHELLBELL))]
        chance = host.chance(3)._replace(held_extra=j.asarray(held_rows(3, {BAND_1: 0})), quick_claw=j.full(3, 4, j.int32))
        _, out, _ = host.device(lanes, chance)
        self.assertEqual(np.asarray(out.step.state.hp)[:, :, 0].tolist(), [[105, 274], [320, 1], [320, 274]])
        self.assertEqual(np.asarray(out.trackers.shown_item)[:, :, 0].tolist(), [[SHELLBELL, 0], [0, 0], [0, 0]])


# ------------------------------------------------------------------------------------------------ per-hit attribution
class HeldAttributionTests(unittest.TestCase):
    """effect_probe.multihit_attribution on authored rows in chance_hooks.cjs's form (no node, no JAX): the per-hit Focus Band
    and King's Rock roles are known, and every check of the attribution still applies to them."""

    @staticmethod
    def row(hit, role, raw=0, **extra):
        return dict(kind='COUPLED', nonce='n', side=0, move='armthrust', hit=hit,
                    role=role if hit == 1 else f'{role}_hit{hit}', raw=raw, **extra)

    def rows(self, executed):
        out = [self.row(1, 'accuracy'), self.row(1, 'multihit_count', 7, count=5)]
        for hit in range(1, executed + 1):
            out += [self.row(hit, 'critical', 15), self.row(hit, 'damage'), self.row(hit, 'focus_band', substitute=False),
                    self.row(hit, 'kings_rock', 99, substitute=False)]
        return out

    def test_every_hit_is_attributed(self):
        from gpu_engine import effect_probe
        for executed in (3, 5):
            with self.subTest(executed=executed):
                rows = self.rows(executed)
                (use,), problems = effect_probe.multihit_attribution(rows)
                self.assertEqual(problems, [])
                self.assertEqual((use['sampled'], use['executed']), (5, executed))
                self.assertEqual(use['rows'], [[r['hit'], r['role'], r['raw']] for r in rows])

    def test_broken_rows_are_still_refused(self):
        from gpu_engine import effect_probe
        for role in ('focus_band', 'kings_rock'):
            for extra, problem in (
                    (self.row(3, role), f'MULTIHIT_DUPLICATE_ROLE: armthrust seat 0 hit 3 {role}_hit3'),
                    (self.row(2, role), f'MULTIHIT_HIT_ORDER: armthrust seat 0 hit 2 {role}_hit2 after hit 3'),
                    (self.row(4, role), f'MULTIHIT_ROLL_AFTER_STOP: armthrust seat 0 hit 4 {role} after 3 executed hits'),
                    (self.row(6, role), f'MULTIHIT_ROW_UNKNOWN: armthrust seat 0 hit 6 {role}_hit6'),
                    (self.row(3, f'{role}_other'), f'MULTIHIT_ROW_UNKNOWN: armthrust seat 0 hit 3 {role}_other_hit3')):
                with self.subTest(role=role, problem=problem):
                    self.assertIn(problem, effect_probe.multihit_attribution(self.rows(3) + [extra])[1])


# ------------------------------------------------------------------------------------------------ simulator proofs
ZERO =dict(hp=0, atk=0, spa=0, spd=0, spe=0)
ZERO['def'] = 0


def mon(species, ability_name, moves, level=100, item_name='', gender='M'):
    ivs = {k: 31 for k in ZERO}
    return dict(species=species, ability=ability_name, item=item_name, moves=list(moves), level=level, gender=gender,
                nature='Serious', evs=dict(ZERO), ivs=ivs)


BENCH = (mon('Chansey', 'Natural Cure', ['splash'], 50, gender='F'), mon('Blissey', 'Natural Cure', ['splash'], 50, gender='F'),
         mon('Jynx', 'Oblivious', ['splash'], 50, gender='F'), mon('Hitmontop', 'Intimidate', ['splash'], 50),
         mon('Tauros', 'Intimidate', ['splash'], 50))


def team(lead, second=None):
    bench = list(BENCH) if second is None else [second, *BENCH[1:]]
    return [copy.deepcopy(m) for m in (lead, *bench)]


def snorlax(*moves, held=''):
    return mon('Snorlax', 'Immunity', moves, item_name=held)               # Speed 96


def electrode(*moves, held='', level=30):
    return mon('Electrode', 'Soundproof', moves, level, held, gender='N')  # Speed 104 and 85 HP at level 30


@unittest.skipUnless(NODE and HAS_JAX, 'requires node and JAX')
class SimulatorProofTests(unittest.TestCase):
    """effect_probe.run_scenario: the built December simulator and the engine play the same scenario on the same tape, and
    every lane must agree on every compared field. Each test also asserts the simulator's own coupled draws (role, side, raw)
    so that an EXACT lane that never reached the item's roll does not pass. Heavy. Fails (never skips) without
    POKEZERO_ENGINE_SHOWDOWN_ROOT, as the W05 attribution tests do."""
    LANES = 8

    @classmethod
    def setUpClass(cls):
        from _showdown_root import engine_showdown_root
        from gpu_engine import effect_probe, team_pool
        from gpu_engine.mechanics_pin import ENGINE_MECHANICS_REVISION
        cls.ep, cls.root = effect_probe, str(engine_showdown_root())
        with tempfile.TemporaryDirectory(prefix='w21-proof-') as directory:
            path = Path(directory) / 'pool.npz'
            team_pool.generate(path, teams=2, seed_start=650000000, node=NODE, showdown_root=engine_showdown_root(),
                               source_commit_label=ENGINE_MECHANICS_REVISION)
            cls.metadata, _ = effect_probe.load_pool(path, None)
        cls.engine = effect_probe.Engine(cls.metadata, lanes=cls.LANES)

    def prove(self, name, teams, script, axes=(), tape=None, fields=('held_extra',)):
        """{assignment values: per-step coupled draws}; every case EXACT."""
        scenario = dict(schema=self.ep.SCENARIO_SCHEMA, move=name, format=self.ep.SLEEP_CLAUSE_FORMAT, seed=[1, 2, 3, 4],
                        teams=[copy.deepcopy(t) for t in teams], script=[list(s) for s in script], tape=dict(tape or {}),
                        axes=[dict(name=f'a{i}', field=field, values=list(values)) for i, (field, values) in enumerate(axes)],
                        require_fields=list(fields), expect=dict(exact=True))
        showdown = self.ep.Showdown(NODE, self.root)
        try:
            result = self.ep.run_scenario(scenario, self.engine, showdown, self.metadata)
        finally:
            showdown.close()
        bad = [r for r in result['results'] if r['status'] != 'EXACT']
        self.assertEqual(bad, [], json.dumps(bad[:1], default=str)[:4000])
        self.assertEqual({len(r['steps']) for r in result['results']}, {len(script)})
        return {tuple(r['assignment'].values()): [[tuple(c) for c in s['coupled']] for s in r['steps']]
                for r in result['results']}

    @staticmethod
    def roles(step, prefix):
        return [c for c in step if c[0].startswith(prefix)]

    def test_bright_powder_and_lax_incense(self):
        for held, count in (('brightpowder', 86), ('laxincense', 91)):
            with self.subTest(item=held):
                got = self.prove(f'w21_{held}', [team(snorlax('tackle')), team(electrode('splash', held=held, level=100))],
                                 [['move 1', 'move 1']], [('draws.0.6', (count - 1, count))])
                self.assertEqual({k: bool(self.roles(v[0], 'damage')) for k, v in got.items()},
                                 {(count - 1,): True, (count,): False})

    def test_bright_powder_on_a_later_triple_kick_roll(self):
        got = self.prove('w21_triplekick', [team(mon('Hitmonlee', 'Limber', ['triplekick'], 50)),
                                            team(snorlax('splash', held='brightpowder'))],
                         [['move 1', 'move 1']], [('multihit.0.9', (80, 81))], fields=('held_extra', 'multihit'))
        self.assertEqual({k: len(self.roles(v[0], 'damage')) for k, v in got.items()}, {(80,): 3, (81,): 1})

    def test_macho_brace_order(self):
        """Electrode (104, 52 with Macho Brace) against Snorlax (96), whose Tackle knocks it out: it moves only without."""
        for held, attackers in (('', {0, 1}), ('machobrace', {0})):
            with self.subTest(item=held):
                got = self.prove('w21_machobrace', [team(snorlax('tackle')), team(electrode('tackle', held=held))],
                                 [['move 1', 'move 1']])
                self.assertEqual({c[1] for c in self.roles(got[()][0], 'damage')}, attackers)

    def test_quick_claw_order_and_a_kept_roll(self):
        """Snorlax (96) with Quick Claw against Electrode (104): Electrode moves unless the roll is 0. The replacement request
        repeats the turn's roll (chance_hooks.cjs refuses a changed one), and the next turn takes a new one."""
        got = self.prove('w21_quickclaw', [team(snorlax('tackle', 'splash', held='quickclaw')), team(electrode('tackle'))],
                         [['move 1', 'move 1'], ['', 'switch 2'], ['move 2', 'move 1']], [('quick_claw', (0, 1, 2, 3, 4))])
        for (roll,), steps in got.items():
            with self.subTest(roll=roll):
                self.assertEqual({c[1] for c in self.roles(steps[0], 'damage')}, {0} if roll == 0 else {0, 1})
                self.assertIn(('quick_claw', None, roll), steps[0])
                self.assertIn(('quick_claw', None, roll), steps[2])

    def test_quick_claw_first_decision_in_both_comparators(self):
        from types import SimpleNamespace
        import jax.numpy as j
        from gpu_engine import fidelity, finite_gameplay_comparison as finite

        teams = [team(snorlax('splash', held='quickclaw')), team(electrode('splash'))]
        showdown = self.ep.Showdown(NODE, self.root)
        try:
            prepared = showdown.ask(cmd='prepare', teams=teams)
        finally:
            showdown.close()
        packed = finite.original.pack_sets(prepared['sets'], showdown_root=self.root, node=NODE)
        engine = self.ep.Engine(self.metadata, lanes=1)
        engine.explicit_genders = prepared['genders']
        state = engine.start(prepared['rows'])
        sampled = engine.transition.sample_chance_inputs(state)
        layout = {k: dict(dtype=str(v.dtype), shape=list(v.shape[1:])) for k, v in state._asdict().items()}
        config = finite.original.LocalShowdownConfig(showdown_root=Path(self.root), node_binary=NODE)

        def check_turn(initial, events, log, roll):
            self.assertIn('DEFERRED_QUICK_CLAW_ROLL', [e['kind'] for e in initial])
            self.assertFalse(any(e['kind'] in ('INITIAL_RANDOM', 'UNRESOLVED') for e in initial + events))
            self.assertEqual([e['raw'] for e in events if e.get('role') == 'quick_claw'], [roll])
            order = [line.split('|')[2][:2] for line in log if line.startswith('|move|')]
            self.assertEqual(order, ['p1', 'p2'] if roll == 0 else ['p2', 'p1'])

        for roll in (0, 4, None):
            with self.subTest(path='fidelity', roll=roll):
                current = state
                tape = fidelity.chance_tape(state, 0, 0)
                if roll is None:
                    current = SimpleNamespace(**{k: v for k, v in state._asdict().items()
                                                 if k not in finite.HELD_EXTRA_FIELDS})
                    del tape['quick_claw'], tape['held_extra']
                    advance = mock.Mock(side_effect=AssertionError('historical initialization must stop'))
                else:
                    tape['quick_claw'] = roll
                    chance = sampled._replace(quick_claw=j.asarray([roll], j.int32))
                    advance = lambda s, a: engine.step(s, a, chance)
                # Select the sole move on each side, leaving legal-action and state comparison intact.
                with mock.patch.object(fidelity.random.Random, 'choice', side_effect=min), \
                     mock.patch.object(fidelity, 'chance_tape', return_value=tape), \
                     mock.patch.object(fidelity.reference_actions, 'table', engine.table, create=True):
                    row = fidelity.run_one_game(current, *packed, self.metadata, Path(self.root), NODE,
                        fidelity.SLEEP_CLAUSE_FORMAT, advance,
                        game=0, seed_offset=0, request_cap=1)
                if roll is None:
                    self.assertEqual(row['status'], 'UNRESOLVED_INITIAL_CHANCE', row)
                    self.assertIn('INITIAL_RANDOM', [e['kind'] for e in row['initial_chance_audit']])
                    self.assertEqual(row['steps'], [])
                else:
                    self.assertEqual(row['status'], 'REQUEST_CAP', row)
                    check_turn(row['initial_chance_audit'], row['steps'][0]['chance_audit'], row['native_log_tail'], roll)

            with self.subTest(path='finite', roll=roll), tempfile.TemporaryDirectory() as folder:
                raw = {k: v.tolist() for k, v in sampled._asdict().items() if v is not None}
                if roll is None:
                    del raw['quick_claw'], raw['held_extra']
                else:
                    raw['quick_claw'] = [roll]
                captured = dict(stream_id=1, request=0, before=dict(state=finite.trace.state_packet(state, 0)), chance=raw)
                control = finite.ChanceControl(Path(folder) / 'native', config, first_chance=raw)
                env = finite.original.OwningShowdownEnv(control.config)
                try:
                    env.reset_pool_sets(packed, seed=670000000)
                    initial = control.initialized()
                    if roll is None:
                        self.assertIn('INITIAL_RANDOM', [e['kind'] for e in initial])
                        continue
                    selected = [dict(requested=True, kind='move', move='splash')] * 2
                    actions = finite.native_actions(env, env.snapshot(), selected, teams)
                    control.begin(captured, layout, installations=finite.FRESH_CONSTRUCTION)
                    env.step(actions)
                    check_turn(initial, control.end(), env.snapshot().bridge_snapshot['battle']['log'], roll)
                finally:
                    env.close()

    def test_focus_band_at_one_hp_preserves_fire_thaw(self):
        # Ice Beam leaves the slower target frozen at 1 HP. Its thaw roll is 99.
        # Flamethrower then triggers a second save, this time dealing zero.
        with mock.patch.object(self.ep, 'compare_lane', wraps=self.ep.compare_lane) as compared:
            got = self.prove('w21_focusband_thaw', [team(snorlax('icebeam', 'flamethrower')),
                             team(electrode('splash', held='focusband', level=20))],
                             [['move 1', 'move 1'], ['move 2', 'move 1']],
                             tape={'held_extra.0.6': 0, 'secondary.0': 0})
        self.assertEqual([self.roles(s, 'focus_band') for s in got[()]], [[('focus_band', 0, 0)]] * 2)
        self.assertEqual(compared.call_count, 3)  # constructor and two turns
        for call, status, native in zip(compared.call_args_list[1:], (6, 0), ('frz', '')):
            view, snapshot = call.args[:2]
            target = snapshot['sides'][1]['mons'][0]
            self.assertEqual((target['hp'], target['status']), (1, native))
            self.assertEqual((view['hp'][1, 0], view['status'][1, 0]), (1, status))

    def test_focus_band_single_and_multi_hit(self):
        got = self.prove('w21_focusband', [team(snorlax('tackle')), team(electrode('splash', held='focusband'))],
                         [['move 1', 'move 1']], [('held_extra.0.6', (0, 1, 9))])
        self.assertEqual({k: self.roles(v[0], 'focus_band') for k, v in got.items()},
                         {(v,): [('focus_band', 0, v)] for v in (0, 1, 9)})
        # Arm Thrust, every hit lethal: hit 3's own column decides between a KO on hit 3 and five hits.
        saves = {f'held_extra.0.{c}': 0 for c in (6, 7, 9, 10)}
        got = self.prove('w21_focusband_multihit', [team(mon('Machamp', 'Guts', ['armthrust'], 70)),
                                                    team(electrode('splash', held='focusband', level=5))],
                         [['move 1', 'move 1']], [('held_extra.0.8', (0, 9))], tape={'multihit.0.0': 7, **saves},
                         fields=('held_extra', 'multihit'))
        self.assertEqual({k: len(self.roles(v[0], 'focus_band')) for k, v in got.items()}, {(0,): 5, (9,): 3})

    def test_focus_band_after_endure_and_false_swipe(self):
        """Turn one: a lethal hit capped at 1 HP still rolls. Turn two at 1 HP: the relay is 0 and the simulator rolls
        nothing."""
        for name, attack, defence in (('falseswipe', 'falseswipe', 'splash'), ('endure', 'tackle', 'endure')):
            with self.subTest(case=name):
                got = self.prove(f'w21_focusband_{name}', [team(snorlax(attack)), team(electrode(defence, held='focusband'))],
                                 [['move 1', 'move 1']] * 2, tape={'held_extra.0.6': 0})
                self.assertEqual([self.roles(s, 'focus_band') for s in got[()]], [[('focus_band', 0, 0)], []])

    def test_focus_band_on_the_confusion_self_hit(self):
        """Shedinja (1 HP) hits itself: the holder's own row, column 13."""
        got = self.prove('w21_focusband_confusion',
                         [team(mon('Crobat', 'Inner Focus', ['confuseray'], 50)),
                          team(mon('Shedinja', 'Wonder Guard', ['splash'], 50, 'focusband', gender='N'))],
                         [['move 1', 'move 1']], [('held_extra.1.13', (0, 9))], tape={'draws.1.3': 99})
        self.assertEqual({k: self.roles(v[0], 'focus_band') for k, v in got.items()},
                         {(v,): [('focus_band_confusion', 1, v)] for v in (0, 9)})

    def test_kings_rock(self):
        """The flincher (slower) deals no damage. Tackle 10%, Serene Grace 20%, and Twister's own 20% rolled separately."""
        foe = team(snorlax('tackle'))
        cases = (('tackle', electrode('tackle', held='kingsrock', level=50), 9),
                 ('serenegrace', mon('Togetic', 'Serene Grace', ['tackle'], item_name='kingsrock'), 19))
        for name, user, last in cases:
            with self.subTest(case=name):
                got = self.prove(f'w21_kingsrock_{name}', [team(user), foe], [['move 1', 'move 1']],
                                 [('held_extra.0.0', (last, last + 1))])
                self.assertEqual({k: {c[1] for c in self.roles(v[0], 'damage')} for k, v in got.items()},
                                 {(last,): {0}, (last + 1,): {0, 1}})
        got = self.prove('w21_kingsrock_twister', [team(electrode('twister', held='kingsrock', level=50)), foe],
                         [['move 1', 'move 1']], [('secondary.0', (19, 20)), ('held_extra.0.0', (9, 10))])
        for (own, rock), steps in got.items():
            with self.subTest(own=own, rock=rock):
                self.assertEqual(self.roles(steps[0], 'kings_rock'), [('kings_rock', 0, rock)])
                self.assertEqual({c[1] for c in self.roles(steps[0], 'damage')}, {0, 1} if (own, rock) == (20, 10) else {0})

    def test_evasion_items_with_accuracy_abilities(self):
        """AccuracyTests' ability thresholds on turn two: Hustle at evasion +1 (67.5, the modifier dropped), Compound Eyes
        (85.5) and Sand Veil in a sandstorm (72), each against Bright Powder."""
        cases = (('hustle', mon('Togetic', 'Hustle', ['splash', 'quickattack']),
                  snorlax('doubleteam', 'splash', held='brightpowder'), 'move 2', 68),
                 ('compoundeyes', mon('Butterfree', 'Compound Eyes', ['splash', 'tackle']),
                  snorlax('splash', held='brightpowder'), 'move 1', 86),
                 ('sandveil', electrode('sandstorm', 'quickattack', level=50),
                  mon('Sandslash', 'Sand Veil', ['splash'], item_name='brightpowder'), 'move 1', 72))
        for name, user, holder, second, count in cases:
            with self.subTest(case=name):
                got = self.prove(f'w21_evasion_{name}', [team(user), team(holder)], [['move 1', 'move 1'], ['move 2', second]],
                                 [('draws.0.6', (count - 1, count))])
                self.assertEqual({k: bool(self.roles(v[1], 'damage')) for k, v in got.items()},
                                 {(count - 1,): True, (count,): False})

    def test_kings_rock_gates(self):
        """King's Rock roll 0 from a faster Tackle. Shield Dust removes the roll; Inner Focus, a Focus Punch user and a
        standing or broken Substitute leave the roll and no flinch. The Focus Punch user deals no damage because the hit
        broke its focus."""
        rolled = [('kings_rock', 0, 0)]
        cases = (('shielddust', mon('Dustox', 'Shield Dust', ['tackle'], 50), False, [], {0, 1}),
                 ('innerfocus', mon('Dragonite', 'Inner Focus', ['tackle'], 50), False, rolled, {0, 1}),
                 ('focuspunch', snorlax('focuspunch'), False, rolled, {0}),
                 ('substitute', snorlax('substitute', 'tackle'), True, rolled, {0, 1}),
                 ('broken_substitute', mon('Snorlax', 'Immunity', ['substitute', 'tackle'], 5), True, rolled, {0, 1}))
        for name, foe, setup, drawn, attackers in cases:
            with self.subTest(case=name):
                script = [['move 2', 'move 1'], ['move 1', 'move 2']] if setup else [['move 1', 'move 1']]
                got = self.prove(f'w21_kingsrock_{name}', [team(electrode('tackle', 'splash', held='kingsrock', level=50)),
                                                           team(foe)], script, tape={'held_extra.0.0': 0})
                last = got[()][-1]
                self.assertEqual(self.roles(last, 'kings_rock'), drawn)
                self.assertEqual({c[1] for c in self.roles(last, 'damage')}, attackers)

    def test_shell_bell_overkill_and_a_recoil_ko(self):
        """Overkill: Double-Edge knocks out the 85-HP Electrode, so recoil and heal use 85, not the calculated damage. Recoil
        KO: Shedinja (1 HP) dies to its own recoil and is not healed. The final HP is compared by the EXACT status."""
        for name, user, foe in (('overkill', snorlax('doubleedge', held='shellbell'), electrode('splash')),
                                ('recoil_ko', mon('Shedinja', 'Wonder Guard', ['doubleedge'], 50, 'shellbell', gender='N'),
                                 snorlax('splash'))):
            with self.subTest(case=name):
                got = self.prove(f'w21_shellbell_{name}', [team(user), team(foe)], [['move 1', 'move 1']])
                self.assertEqual({c[1] for c in self.roles(got[()][0], 'damage')}, {0})

    def test_shell_bell_and_recoil(self):
        """Snorlax is hit first, then heals after Tackle and, on turn two, after Double-Edge's recoil."""
        got = self.prove('w21_shellbell', [team(snorlax('tackle', 'doubleedge', held='shellbell')),
                                           team(electrode('tackle', level=100))],
                         [['move 1', 'move 1'], ['move 2', 'move 1']], [('draws.0.5', (0, 7, 15))])
        self.assertEqual({c[1] for steps in got.values() for s in steps for c in self.roles(s, 'damage')}, {0, 1})

    def test_pursuit_interception(self):
        """Turn one hurts Snorlax; on turn two its Pursuit hits the switching Focus Band holder, then Shell Bell heals."""
        got = self.prove('w21_pursuit', [team(snorlax('pursuit', 'splash', held='shellbell')),
                                         team(electrode('tackle', held='focusband'))],
                         [['move 2', 'move 1'], ['move 1', 'switch 2']], [('held_extra.0.6', (0, 9))])
        self.assertEqual({k: self.roles(v[1], 'focus_band') for k, v in got.items()},
                         {(v,): [('focus_band', 0, v)] for v in (0, 9)})

    def test_a_suspended_turn_replays_both_streams(self):
        """Electrode passes to a level-1 Focus Band holder. With roll 3 Snorlax's Tackle is still queued and lands on the
        entrant; with roll 0 Quick Claw already moved it before the pass."""
        entrant = mon('Magikarp', 'Swift Swim', ['splash'], 1, 'focusband')
        got = self.prove('w21_suspension', [team(electrode('batonpass', level=100), entrant),
                                            team(snorlax('tackle', held='quickclaw'))],
                         [['move 1', 'move 1'], ['switch 2', '']], [('held_extra.1.6', (0, 9)), ('quick_claw', (0, 3))])
        for (band, roll), steps in got.items():
            with self.subTest(band=band, roll=roll):
                self.assertEqual(self.roles(steps[1], 'focus_band'), [] if roll == 0 else [('focus_band', 1, band)])


if __name__ == '__main__':
    unittest.main()
