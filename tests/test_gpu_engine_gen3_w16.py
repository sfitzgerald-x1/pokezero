"""Gen 3 batch W16 (M09d wire, PROVISIONAL write-ahead): Stockpile, Spit Up and Swallow through the real step.

Engine changes under test (the module gpu_engine/stockpile.py is batch M09d-mod's, frozen, tested by
tests/test_gpu_engine_gen3_stockpile.py):
- gpu_engine/state.py: BattleState.stockpile_layers ([B,2,6] int32, 0 in empty_state), index 84 (the last leaf, after
  W05's multihit_draws) at the wave-4 integration, and read by NAME only;
- gpu_engine/transition.py: MoveTable.stockpile (appended last), Spit Up's basePowerCallback before the BasePower event,
  the three Try gates where W27's Snatch PrepareHit will precede them (`_w16_user`), the Stockpile / Swallow effects on
  the effective user, Spit Up's AfterMove removal on the EXECUTED move (`_w16_executed`), and the faint clear;
- gpu_engine/entry.py: depart zeroes the departing mon's layers (Baton Pass copies nothing: baton.copy_to_recipient
  names its leaves);
- gpu_engine/chance_consumers.py / phase_d_chance.py: Spit Up declares the crit and damage-roll draws
  (_stockpile_damage);
- gpu_engine/ported/m09d.json: the three moves admitted (X24 literal delta).

WIRE-RULINGS M09d Proof (docs/gen3/WIRE-RULINGS.md:66), one test class each: layers 1 to 3 and a failing fourth
Stockpile with no stat boosts; Spit Up at zero layers and at 100, 200 and 300 BP; Spit Up into miss, Protect and Ghost;
Spit Up aborted, called by a successful Sleep Talk and selected by a failed Sleep Talk; Swallow at odd maximum HP, at
full HP and with layer removal; Switch and Baton Pass. "Both snatched moves" cannot execute before W27 (M15 Snatch is not
written): SnatchBoundaryTests checks the insertion boundary and runs the admission refusal that stands until then.

Simulator (Showdown 24c80eef, Gen 3 view): Stockpile data/moves.ts:17967 (onTry :17976-17978) with the Gen 3 condition
data/mods/gen3/moves.ts:591-610 (no boosts, noCopy :595, -start stockpileN :598/:603, -end :607); Spit Up
data/moves.ts:17669-17691 (basePowerCallback :17673-17676, onTry :17682-17684, onAfterMove :17685-17687); Swallow
data/moves.ts:18580-18605 with data/mods/gen4/moves.ts:1353-1358 (onTry) and data/mods/gen7/moves.ts:941-951 (onHit);
runMove's AfterMove sim/battle-actions.ts:365-369.

Harness: tests/test_gpu_engine_gen3_w13.py's (320-HP level-100 lanes, every stat 200, side 0 faster at Speed 301 uses
its slot-0 move, side 1 Splash unless stated; no crit, maximum damage roll), with this batch's metadata. Damage literals
follow mechanics.gen3_damage at level 100, Atk = Def = 200, STAB (Normal user, Normal move), roll 100:
floor(floor(42 * P * 200 / 200) / 50) + 2, times 1.5: P = 100 -> 86 -> 129; 200 -> 170 -> 255; 300 -> 254 -> 381.
"""
import importlib.util
import inspect
import json
from pathlib import Path
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
HAS_JAX = bool(importlib.util.find_spec('jax'))
TYPES = ['_none', 'normal', 'fire', 'water', 'electric', 'grass', 'ice', 'fighting', 'poison', 'ground', 'flying',
         'psychic', 'bug', 'rock', 'ghost', 'dragon', 'dark', 'steel']
NORMAL, GHOST = 1, 14
SLP = 5

MOVES = ['_none', 'struggle', 'splash', 'tackle', 'stockpile', 'spitup', 'swallow', 'sleeptalk', 'protect', 'batonpass',
         'ref100', 'ref200', 'ref300']
(STRUGGLE, SPLASH, TACKLE, STOCKPILE, SPITUP, SWALLOW, SLEEPTALK, PROTECT, BATONPASS, REF100, REF200, REF300) = range(1, 13)
ABILITIES = ['_none', 'thickfat']
THICKFAT = 1
ITEMS = ['_none', 'leftovers']

# Spit Up's damage at 1, 2 and 3 layers on this harness (module docstring).
SPIT_UP_DAMAGE = {1: 129, 2: 255, 3: 381}


def metadata():
    def row(name, power, typ, category, accuracy, flags, priority=0, pp=10):
        return dict(id=name, base_power=power, type=typ, source_type=TYPES[typ].title(), category=category, pp=pp,
                    accuracy=accuracy, priority=priority, flags=flags)
    pm = {'protect': 1, 'mirror': 1}
    rows = [None, row('struggle', 50, NORMAL, 'Physical', True, {'contact': 1}),
            row('splash', 0, NORMAL, 'Status', True, {}),
            row('tackle', 35, NORMAL, 'Physical', 95, dict(pm, contact=1)),
            row('stockpile', 0, NORMAL, 'Status', True, {'snatch': 1, 'metronome': 1}),          # gen3 :591-593 pp 10
            # data/moves.ts:17669-17691: basePower 0, accuracy 100, flags protect, metronome; Gen 3 category by type.
            row('spitup', 0, NORMAL, 'Physical', 100, {'protect': 1, 'metronome': 1}),
            row('swallow', 0, NORMAL, 'Status', True, {'snatch': 1, 'heal': 1, 'metronome': 1}),  # :18580-18588
            row('sleeptalk', 0, NORMAL, 'Status', True, {}),
            row('protect', 0, NORMAL, 'Status', True, {}, priority=3),
            row('batonpass', 0, NORMAL, 'Status', True, {'metronome': 1}, pp=40),
            # Static-power references with Spit Up's every other field: the same damage at the same power.
            row('ref100', 100, NORMAL, 'Physical', 100, {'protect': 1, 'metronome': 1}),
            row('ref200', 200, NORMAL, 'Physical', 100, {'protect': 1, 'metronome': 1}),
            row('ref300', 300, NORMAL, 'Physical', 100, {'protect': 1, 'metronome': 1})]
    chart = np.ones((17, 17))
    chart[NORMAL - 1, GHOST - 1] = 0
    return {'vocabulary': dict(moves=MOVES, abilities=ABILITIES, items=ITEMS,
                               species=['_none', 'a', 'b', 'c', 'd', 'e', 'f'], types=TYPES), 'moves': rows,
            'type_chart': chart.tolist()}


def merge(*edits):
    out = {}
    for edit in edits:
        for field, writes in edit.items():
            out.setdefault(field, []).extend(writes)
    return out


LAYERS = lambda side, n, mon=0: {'stockpile_layers': [((side, mon), n)]}
FOE = lambda move: {'moves': [((1, 0, 0), move)]}
HP = lambda side, hp, max_hp=None: merge({'hp': [((side, 0), hp)]}, {} if max_hp is None else {'max_hp': [((side, 0), max_hp)]})
BIG_FOE = HP(1, 999, 999)
ASLEEP = lambda side, counter=5: {'status': [((side, 0), SLP)], 'status_counter': [((side, 0), counter)]}
EVASIVE_FOE = {'boosts': [((1, 0, 6), 6)]}
GHOST_FOE = {'types': [((1, 0, 0), GHOST)]}
CALLS_SPIT_UP = {'moves': [((0, 0, k), SPITUP) for k in (1, 2, 3)]}
NO_PP_CALLS = {'pp': [((0, 0, k), 0) for k in (1, 2, 3)]}


class StepHarness:
    @classmethod
    def setUpClass(cls):
        import jax
        from gpu_engine import transition
        from gpu_engine.state import BattleState, empty_state
        cls.t, cls.State, cls.empty = transition, BattleState, staticmethod(empty_state)
        cls.table = transition.tables_from_metadata(metadata())
        cls.step = staticmethod(jax.jit(transition.step_with_chance))

    def build(self, lanes):
        import jax.numpy as j
        n = len(lanes)
        s = self.empty(n, seed=1616)
        s = s._replace(hp=j.full_like(s.hp, 320), max_hp=j.full_like(s.max_hp, 320),
            stats=j.full_like(s.stats, 200).at[..., 0].set(320).at[:, 0, :, 5].set(301),
            level=j.full_like(s.level, 100), types=s.types.at[..., 0].set(NORMAL), base_types=s.base_types.at[..., 0].set(NORMAL),
            ability=j.full_like(s.ability, THICKFAT), base_ability=j.full_like(s.base_ability, THICKFAT),
            species=j.broadcast_to(j.arange(1, 7, dtype=j.int32), (n, 2, 6)),
            moves=j.full_like(s.moves, SPLASH), pp=j.full_like(s.pp, 10), done=j.zeros(n, bool))
        arrays = {k: np.array(v) for k, v in s._asdict().items()}
        for lane, (move, edits) in enumerate(lanes):
            arrays['moves'][lane, 0, :, 0] = move
            for field, writes in edits.items():
                for index, value in writes:
                    arrays[field][(lane,) + tuple(index)] = value
        arrays['base_types'] = arrays['types'].copy();arrays['base_ability'] = arrays['ability'].copy()
        return self.State(**{k: j.asarray(v, dtype=getattr(s, k).dtype) for k, v in arrays.items()})

    def chance(self, n, accuracy=0, crit=15, roll=15):
        import jax.numpy as j
        d = np.zeros((n, 2, 12), np.int32);d[:, :, 1:3] = 99;d[:, :, 4] = crit;d[:, :, 5] = roll
        d[:, 0, 6] = accuracy
        e = np.zeros((n, 2, 4), np.int32);e[:, :, 0] = 15
        z = j.zeros((n, 2), j.int32)
        return self.t.ChanceInputs(draws=j.asarray(d), phazing=z, secondary=j.full((n, 2), 99, j.int32), sleep_talk=z,
                                   entry_ties=z, initial_tie=j.zeros(n, j.int32), effect=j.asarray(e),
                                   shed_skin=z, random_power=z, residual_ties=j.zeros((n, 8), j.int32))

    def play(self, s, chance, table=None, actions=None):
        import jax.numpy as j
        n = s.hp.shape[0]
        acts = j.zeros((n, 2), j.int32) if actions is None else j.asarray(actions, j.int32)
        out = self.step(s, acts, self.table if table is None else table, chance)
        self.assertFalse(bool(np.asarray(out.invalid_actions).any()), np.asarray(out.invalid_actions))
        return out.state

    @staticmethod
    def at(s, name, side, mon=0):
        return np.asarray(getattr(s, name))[:, side, mon]


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class LayoutTests(unittest.TestCase):
    """The appends: read by name, after every earlier field; the table field appended last."""

    def test_state_leaf_is_appended_after_w05s_saved_copy(self):
        from gpu_engine.state import BattleState
        fields = BattleState._fields
        self.assertEqual(fields.count('stockpile_layers'), 1)
        self.assertEqual((len(fields), fields[82:91]), (111, ('residual_tie_draws', 'multihit_draws', 'future_counter',
                                                             'future_move', 'future_damage', 'future_source',
                                                             'delayed_accuracy_draws', 'active_move_actions',
                                                             'stockpile_layers')))
        self.assertEqual(fields[91:], ('locked_move', 'locked_counter', 'locked_aux', 'bide_damage', 'bide_source',
                                       'locked_stamp', 'lock_clock', 'charge_stamp', 'recharge_stamp',
                                       'lock_fatigue_draws', 'nature', 'item_pick_draws',
                                       'taunt_counter', 'disable_counter', 'disable_move',
                                       'lock_on_counter', 'lock_on_target',
                                       'fury_cutter_mult', 'fury_cutter_turns', 'party_order'))

    def test_empty_state_and_table(self):
        from gpu_engine import transition
        from gpu_engine.state import empty_state
        layers = np.asarray(empty_state(3).stockpile_layers)
        self.assertEqual((layers.shape, layers.dtype, int(layers.sum())), ((3, 2, 6), np.dtype('int32'), 0))
        self.assertEqual((len(transition.MoveTable._fields), transition.MoveTable._fields[45:]),
                         (53, ('stockpile', 'locked_moves', 'two_turn', 'move_targets', 'restrictions', 'markers',
                               'special_damage', 'copy')))
        self.assertIsNone(transition.MoveTable._field_defaults['stockpile'])
        table = transition.tables_from_metadata(metadata())
        self.assertEqual(np.flatnonzero(np.asarray(table.stockpile.stockpile)).tolist(), [STOCKPILE])
        self.assertEqual(np.flatnonzero(np.asarray(table.stockpile.spit_up)).tolist(), [SPITUP])
        self.assertEqual(np.flatnonzero(np.asarray(table.stockpile.swallow)).tolist(), [SWALLOW])
        # Gen 3 category by type: Spit Up (Normal) is Physical in the metadata this harness authors, as the generator
        # writes it (gpu_engine/generate_teams.cjs:79).
        self.assertTrue(bool(np.asarray(table.physical)[SPITUP]))


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class StockpileLayerTests(StepHarness, unittest.TestCase):
    def test_layers_one_to_three_and_a_failing_fourth_without_boosts(self):
        """Lanes start at 0, 1, 2, 3 layers: 1, 2, 3 and a failed fourth (3 stays). No stat stage moves; PP is spent in
        every lane (the Try failure comes after the PP deduction). Control lane 4: Splash keeps 2."""
        lanes = [(STOCKPILE, LAYERS(0, n)) for n in range(4)] + [(SPLASH, LAYERS(0, 2))]
        s = self.play(self.build(lanes), self.chance(len(lanes)))
        self.assertEqual(self.at(s, 'stockpile_layers', 0).tolist(), [1, 2, 3, 3, 2])
        self.assertFalse(np.asarray(s.boosts).any())
        self.assertEqual(np.asarray(s.pp)[:4, 0, 0, 0].tolist(), [9] * 4)
        self.assertEqual(self.at(s, 'stockpile_layers', 1).tolist(), [0] * 5)   # the foe is untouched

    def test_four_consecutive_uses(self):
        """One mon, four turns of Stockpile: 1, 2, 3, then the fourth fails at 3; no boost at any point."""
        s = self.build([(STOCKPILE, {})])
        seen = []
        for _ in range(4):
            s = self.play(s, self.chance(1))
            seen.append(int(self.at(s, 'stockpile_layers', 0)[0]))
            self.assertFalse(np.asarray(s.boosts).any())
        self.assertEqual(seen, [1, 2, 3, 3])
        self.assertEqual(int(np.asarray(s.pp)[0, 0, 0, 0]), 6)


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class SpitUpPowerTests(StepHarness, unittest.TestCase):
    def test_zero_layers_and_100_200_300_bp(self):
        """Foe at 999/999. 0 layers: the Try fails (no damage, PP spent). 1, 2, 3 layers: 129, 255, 381 and the layers go.
        Lanes 4-6: static references of 100, 200, 300 BP deal the same. Lane 7: a Tackle keeps its user's 2 layers."""
        lanes = ([(SPITUP, merge(BIG_FOE, LAYERS(0, n))) for n in range(4)]
                 + [(ref, BIG_FOE) for ref in (REF100, REF200, REF300)] + [(TACKLE, merge(BIG_FOE, LAYERS(0, 2)))])
        s = self.play(self.build(lanes), self.chance(len(lanes)))
        foe = self.at(s, 'hp', 1).tolist()
        self.assertEqual(foe[:7], [999] + [999 - SPIT_UP_DAMAGE[n] for n in (1, 2, 3)] * 2)
        self.assertEqual(foe[1:4], foe[4:7])
        self.assertEqual(self.at(s, 'stockpile_layers', 0).tolist(), [0] * 7 + [2])
        self.assertEqual(np.asarray(s.pp)[:4, 0, 0, 0].tolist(), [9] * 4)


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class SpitUpNoDamageTests(StepHarness, unittest.TestCase):
    def test_miss_protect_and_ghost_still_remove_the_layers(self):
        """Every lane holds 2 layers; foe at 999. Accuracy draw 99 for the whole call. 0 an evasion +6 foe: the miss
        (100 * 3/9 accuracy). 1 the foe's Protect (priority +3, first). 2 a Ghost foe: immune. Each deals nothing and the
        executed Spit Up still reaches AfterMove: 0 layers. Lane 3 control: the same draw 99 hits a plain foe (accuracy
        100), 255 damage, 0 layers."""
        lanes = [(SPITUP, merge(BIG_FOE, LAYERS(0, 2), EVASIVE_FOE)), (SPITUP, merge(BIG_FOE, LAYERS(0, 2), FOE(PROTECT))),
                 (SPITUP, merge(BIG_FOE, LAYERS(0, 2), GHOST_FOE)), (SPITUP, merge(BIG_FOE, LAYERS(0, 2)))]
        s = self.play(self.build(lanes), self.chance(len(lanes), accuracy=99))
        self.assertEqual(self.at(s, 'hp', 1).tolist(), [999, 999, 999, 999 - SPIT_UP_DAMAGE[2]])
        self.assertEqual(self.at(s, 'stockpile_layers', 0).tolist(), [0, 0, 0, 0])


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class SpitUpExecutedVersusSelectedTests(StepHarness, unittest.TestCase):
    def test_aborted_called_and_selected(self):
        """2 layers each, foe at 999. 0 Spit Up while asleep (aborted at BeforeMove): layers kept, no PP. 1 Sleep Talk calls
        Spit Up (slots 1-3 all Spit Up, the rank draw 0): it executes, 255 damage, layers 0. 2 the same Sleep Talk with
        slots 1-3 at 0 PP: the selected Spit Up never executes (Sleep Talk fails), layers kept. 3 control awake Spit Up."""
        lanes = [(SPITUP, merge(BIG_FOE, LAYERS(0, 2), ASLEEP(0))),
                 (SLEEPTALK, merge(BIG_FOE, LAYERS(0, 2), ASLEEP(0), CALLS_SPIT_UP)),
                 (SLEEPTALK, merge(BIG_FOE, LAYERS(0, 2), ASLEEP(0), CALLS_SPIT_UP, NO_PP_CALLS)),
                 (SPITUP, merge(BIG_FOE, LAYERS(0, 2)))]
        s = self.play(self.build(lanes), self.chance(len(lanes)))
        self.assertEqual(self.at(s, 'stockpile_layers', 0).tolist(), [2, 0, 2, 0])
        self.assertEqual(self.at(s, 'hp', 1).tolist(), [999, 999 - SPIT_UP_DAMAGE[2], 999, 999 - SPIT_UP_DAMAGE[2]])
        self.assertEqual(int(np.asarray(s.pp)[0, 0, 0, 0]), 10)

    def test_called_spit_up_at_zero_layers_fails_its_try(self):
        """A successful Sleep Talk calling Spit Up with no layers: Spit Up's Try fails (no damage), layers stay 0."""
        lanes = [(SLEEPTALK, merge(BIG_FOE, ASLEEP(0), CALLS_SPIT_UP))]
        s = self.play(self.build(lanes), self.chance(1))
        self.assertEqual((int(self.at(s, 'hp', 1)[0]), int(self.at(s, 'stockpile_layers', 0)[0])), (999, 0))


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class SwallowTests(StepHarness, unittest.TestCase):
    def test_odd_max_hp_full_hp_and_layer_removal(self):
        """Max HP 303 at 1 HP: 1 layer heals (303 * 1024 + 2047) // 4096 = 76 (half-down, not floor 75.75 -> 75 nor
        round-half-up), 2 layers 151, 3 layers to full. 3 at full HP (320/320) with 2 layers: no heal, the layers still go.
        4 no layers: the Try fails, HP and layers unchanged. 5 control Splash keeps 2 layers."""
        lanes = [(SWALLOW, merge(HP(0, 1, 303), LAYERS(0, n))) for n in (1, 2, 3)] + [
            (SWALLOW, LAYERS(0, 2)), (SWALLOW, HP(0, 100)), (SPLASH, merge(HP(0, 100), LAYERS(0, 2)))]
        s = self.play(self.build(lanes), self.chance(len(lanes)))
        self.assertEqual(self.at(s, 'hp', 0).tolist(), [77, 152, 303, 320, 100, 100])
        self.assertEqual(self.at(s, 'stockpile_layers', 0).tolist(), [0, 0, 0, 0, 0, 2])
        self.assertEqual(np.asarray(s.pp)[:5, 0, 0, 0].tolist(), [9] * 5)

    def test_the_heal_amount_literal(self):
        from gpu_engine import stockpile
        self.assertEqual([int(stockpile.swallow_amount(303, n)) for n in (1, 2, 3)], [76, 151, 303])


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class DepartureTests(StepHarness, unittest.TestCase):
    def test_switch_zeroes_the_departing_mon(self):
        """0 side 0 at 3 layers switches to bench slot 1 (action 4): the departed mon is at 0, the entrant at 0. 1 control:
        Splash keeps 3."""
        lanes = [(SPLASH, LAYERS(0, 3)), (SPLASH, LAYERS(0, 3))]
        s = self.play(self.build(lanes), self.chance(2), actions=[[4, 0], [0, 0]])
        self.assertEqual(np.asarray(s.active)[:, 0].tolist(), [1, 0])
        self.assertEqual(np.asarray(s.stockpile_layers)[:, 0, :2].tolist(), [[0, 0], [3, 0]])

    def test_baton_pass_copies_nothing(self):
        """Side 0 at 3 layers Baton Passes (pauses), then passes to bench slot 1: the passer is zeroed by departure and the
        recipient arrives with its own 0 (noCopy, data/mods/gen3/moves.ts:595)."""
        chance = self.chance(1)
        paused = self.play(self.build([(BATONPASS, LAYERS(0, 3))]), chance)
        self.assertTrue(bool(np.asarray(paused.pending_residual)[0]))
        self.assertEqual(int(np.asarray(paused.stockpile_layers)[0, 0, 0]), 3)
        resumed = self.play(paused, chance, actions=[[4, 0]])
        self.assertEqual(int(np.asarray(resumed.active)[0, 0]), 1)
        self.assertEqual(np.asarray(resumed.stockpile_layers)[0, 0].tolist(), [0] * 6)

    def test_the_faint_clears_the_layers(self):
        """0 side 1 at 2 layers and 1 HP is KO'd by Tackle: its layers are cleared (clearVolatile at the faint). 1 control:
        the same holder at full HP behind side 0's Splash keeps 2."""
        lanes = [(TACKLE, merge(LAYERS(1, 2), HP(1, 1))), (SPLASH, LAYERS(1, 2))]
        s = self.play(self.build(lanes), self.chance(2))
        self.assertEqual(self.at(s, 'hp', 1).tolist()[0], 0)
        self.assertEqual(self.at(s, 'stockpile_layers', 1).tolist(), [0, 2])


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class TableAbsentTests(StepHarness, unittest.TestCase):
    def test_a_table_without_the_family_never_touches_the_leaf(self):
        """MoveTable.stockpile None (every pre-W16 table): Stockpile is a plain Status move and the authored layers stay
        (only departure and faint clear them, and neither happens here)."""
        table = self.table._replace(stockpile=None)
        lanes = [(STOCKPILE, LAYERS(0, 1)), (SWALLOW, merge(HP(0, 100), LAYERS(0, 2)))]
        s = self.play(self.build(lanes), self.chance(2), table=table)
        self.assertEqual(self.at(s, 'stockpile_layers', 0).tolist(), [1, 2])
        self.assertEqual(self.at(s, 'hp', 0).tolist(), [320, 100])


class SnatchBoundaryTests(unittest.TestCase):
    """M09d.R2 / X1: Spit Up's and Swallow's Try gates sit where W27's Snatch PrepareHit will precede them. W27 is not
    written, so no stolen move can execute; what W16 owns is the boundary and the standing refusal."""

    @unittest.skipUnless(HAS_JAX, 'requires JAX')
    def test_the_try_gate_reads_the_effective_user_binding(self):
        from gpu_engine import transition
        source = inspect.getsource(transition)
        bind = source.index('_w16_user=side')
        gate = source.index('stockpiling.try_fails(table.stockpile,move,_active(work.stockpile_layers,work,_w16_user))')
        effect = source.index('_w16_layers=_active(work.stockpile_layers,work,_w16_user)')
        protect = source.index('hit &= ~(protected[rows,foe] & table.effects.protectable[move])')
        self.assertLess(source.index('hit &= ~_endeavor_try.failed'), bind)
        self.assertLess(bind, gate)
        self.assertLess(gate, protect)       # Try precedes TryHit / Protect (X7 position 5.2)
        self.assertLess(gate, effect)
        # The AfterMove removal reads the executed mask taken after the Sleep Talk dispatch, never the Try gate.
        executed = source.index('_w16_executed=acts')
        self.assertLess(source.index('acts &= ~sleep_usable | executes'), executed)
        self.assertIn('reached=_w16_executed', source)

    def test_snatch_and_metronome_are_refused_with_the_self_moves(self):
        doc = json.loads((ROOT / 'gpu_engine' / 'ported' / 'm09d.json').read_text(encoding='utf-8'))
        rules = {r['id']: r['invalid_with'] for r in doc['conditional']}
        self.assertEqual(rules['stockpile'], {'moves': ['metronome', 'snatch']})
        self.assertEqual(rules['swallow'], {'moves': ['metronome', 'snatch']})
        self.assertNotIn('moves', rules['spitup'])       # Spit Up has no snatch flag

    def test_both_snatched_moves_are_refused_at_admission(self):
        """The loaded list refuses Snatch and Metronome themselves, and refuses Stockpile and Swallow beside either one,
        on the same member or on another team of the pool. The three W16 moves without them are admitted."""
        # W27 adds the stolen-move execution proofs when Snatch lands: a stolen Stockpile adds a layer to the snatcher,
        # and a stolen Swallow checks and spends the snatcher's layers (WIRE-RULINGS M09d.R2).
        from gpu_engine import ported
        plist = ported.load()
        names = {key: ['_none', *sorted(set(ids) | {'normal', 'a'} if key in ('types', 'species') else ids)]
                 for key, ids in plist.referenced_ids().items()}

        def member(team, *moves):
            ids = [names['moves'].index(m) for m in moves]
            return ported.Member(team, 0, names['species'].index('a'), (names['types'].index('normal'), 0),
                                 tuple(ids + [0] * (4 - len(ids))), 0, names['abilities'].index('thickfat'))

        def refusals(*members):
            return ported.unported(members, names, ported=plist, require_complete=True)
        self.assertEqual(refusals(member(0, 'stockpile', 'spitup', 'swallow', 'tackle')), ())
        for thief in ('snatch', 'metronome'):
            self.assertNotIn(thief, plist.moves)
            for move in ('stockpile', 'swallow'):
                with self.subTest(move=move, thief=thief):
                    rule = ported.Finding(0, 0, 'move', move, f'W16:{move}:invalid_with:move:{thief}')
                    self.assertEqual(set(refusals(member(0, move, thief))),
                                     {rule, ported.Finding(0, 0, 'move', thief, 'unported')})
                    self.assertEqual(set(refusals(member(0, move), member(1, thief))),
                                     {rule, ported.Finding(1, 0, 'move', thief, 'unported')})


class FragmentTests(unittest.TestCase):
    """gpu_engine/ported/m09d.json: X24 literal delta, batch W16, no retirement."""

    def setUp(self):
        self.doc = json.loads((ROOT / 'gpu_engine' / 'ported' / 'm09d.json').read_text(encoding='utf-8'))

    def test_literal_delta(self):
        from gpu_engine import ported
        d = self.doc
        self.assertEqual((d['schema'], d['batch']), (ported.SCHEMA, 'W16'))
        self.assertEqual([row['id'] for row in d['moves']], ['stockpile', 'spitup', 'swallow'])
        self.assertEqual({row['id']: row['source'] for row in d['moves']},
                         {'stockpile': 'data/mods/gen3/moves.ts:591', 'spitup': 'data/moves.ts:17669',
                          'swallow': 'data/moves.ts:18580'})
        self.assertEqual((d['abilities'], d['items'], d.get('retires', [])), ([], [], []))
        self.assertEqual(d['noop'], {'moves': [], 'abilities': [], 'items': []})
        self.assertEqual({r['id']: (r['kind'], r['invalid_with']) for r in d['conditional']},
                         {'spitup': ('move', {'items': ['focusband', 'kingsrock']}),
                          'stockpile': ('move', {'moves': ['metronome', 'snatch']}),
                          'swallow': ('move', {'moves': ['metronome', 'snatch']})})
        plist = ported.load()
        self.assertIn('W16', plist.batches)
        self.assertTrue({'stockpile', 'spitup', 'swallow'} <= set(plist.moves))

    def test_king_rock_cites_the_gen3_list(self):
        reason = {r['id']: (r['source'], r['reason']) for r in self.doc['conditional']}['spitup']
        self.assertEqual(reason[0], 'data/mods/gen3/items.ts:142')
        self.assertIn('names spitup', reason[1])


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class PlannerDeclarationTests(unittest.TestCase):
    """Spit Up's static power is 0 but it reads the crit and damage-roll draws whenever it has layers: both planners
    declare them (_stockpile_damage), exactly as Magnitude and Present (_random_power_damage)."""

    def test_both_planners(self):
        from gpu_engine import chance_consumers, phase_d_chance
        table = {'stockpile': {'stockpile': [False, False, True], 'spit_up': [False, True, False],
                               'swallow': [False, False, False]}}
        for module in (chance_consumers, phase_d_chance):
            with self.subTest(module=module.__name__):
                self.assertEqual([module._stockpile_damage(table, k) for k in range(3)], [False, True, False])
                self.assertFalse(module._stockpile_damage({}, 1))   # a host table without the family has no row

    def test_the_two_copies_agree(self):
        from gpu_engine import chance_consumers, phase_d_chance
        self.assertEqual(inspect.getsource(chance_consumers._stockpile_damage),
                         inspect.getsource(phase_d_chance._stockpile_damage))


if __name__ == '__main__':
    unittest.main()
