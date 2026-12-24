"""Gen 3 batch W04b: Safeguard, Mist and Light Screen outside the central step, and the m05.json replacement rules.

Engine changes under test:
- gpu_engine/secondary.py: side_counters (the four W04 leaves BY NAME; all four or none), safeguard_blocks, mist_boosts,
  mist_blocks; Safeguard on secondary status (apply) and secondary confusion (apply_chance_effects) before the writes,
  the Synchronize reflection and the Lum event; Safeguard on the RECEIVING side of the contact abilities (apply_contact,
  Pursuit's interception included) and of Synchronize's reflection (after_status_event, synchronize_reflects); Mist on
  the SpD, Speed and target_drops paths after the ability guards and getCappedBoost, self boosts untouched;
- gpu_engine/entry.py: mist_blocks_intimidate and its gate in run_switch_intimidate (after Clear Body / White Smoke /
  Hyper Cutter and Substitute; Intimidate's own activation unchanged);
- gpu_engine/pursuit.py: side_conditions.screen_flag(counters, foe, physical=False) passed to the interception damage;
- gpu_engine/ported/m05.json: the W04 secondary / contact / Synchronize / Intimidate / Pursuit operands dropped, each
  setter keeping the explicit caller restriction (Sleep Talk, Metronome, Snatch, Magic Coat) that W25 / W27 retire.

Simulator (Showdown 24c80eef): Safeguard onSetStatus / onTryAddVolatile data/moves.ts:15598-15617 (target !== source;
message only for a move without secondaries or Synchronize, :15604); Mist onTryBoost data/moves.ts:12093-12107 after
getCappedBoost sim/battle.ts:2066-2068; Synchronize data/mods/gen4/abilities.ts:510-519; contact abilities
data/mods/gen3/abilities.ts:44-62,173-182,222-231; Intimidate data/mods/gen3/abilities.ts:98-124; Light Screen
data/mods/gen4/moves.ts:750-757; Dark is Special in Gen 3, data/mods/gen3/scripts.ts:5-13.

Every case runs with the condition on the protected side, on the other side (the negative control: a side's own
condition never protects the foe) and absent, with each side as the actor.
"""
import collections
import copy
import importlib.util
from pathlib import Path
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
HAS_JAX = bool(importlib.util.find_spec('jax'))

TYPES = ['_none', 'normal', 'fighting', 'flying', 'poison', 'ground', 'rock', 'bug', 'ghost', 'steel', 'fire', 'water',
         'grass', 'electric', 'psychic', 'ice', 'dragon', 'dark']
NORMAL, FIGHTING, FLYING, POISON, GROUND, ROCK, BUG, GHOST, STEEL, FIRE, WATER, GRASS, ELECTRIC, PSYCHIC, ICE, DRAGON, \
    DARK = range(1, 18)
MOVES = ['_none', 'struggle', 'splash', 'tackle', 'thunderbolt', 'flamethrower', 'shadowball', 'mudshot', 'irontail',
         'signalbeam', 'steelwing', 'silverwind']
(STRUGGLE, SPLASH, TACKLE, THUNDERBOLT, FLAMETHROWER, SHADOWBALL, MUDSHOT, IRONTAIL, SIGNALBEAM, STEELWING,
 SILVERWIND) = range(1, 12)
ABILITIES = ['_none', 'static', 'poisonpoint', 'flamebody', 'effectspore', 'synchronize', 'clearbody', 'owntempo',
             'roughskin', 'intimidate', 'hypercutter']
(STATIC, POISONPOINT, FLAMEBODY, EFFECTSPORE, SYNCHRONIZE, CLEARBODY, OWNTEMPO, ROUGHSKIN, INTIMIDATE,
 HYPERCUTTER) = range(1, 11)
ITEMS = ['_none', 'leftovers', 'lumberry']
LUM = 2
LEAVES = ('reflect_counter', 'light_screen_counter', 'safeguard_counter', 'mist_counter')
CALLERS = ['magiccoat', 'metronome', 'sleeptalk', 'snatch']
SETTERS = ('reflect', 'lightscreen', 'mist', 'safeguard')


def metadata():
    def row(name, power, typ, category, flags=None):
        return dict(id=name, base_power=power, type=typ, source_type=TYPES[typ].title(), category=category, pp=10,
                    accuracy=100, priority=0, flags=flags or {'protect': 1})
    contact = {'contact': 1, 'protect': 1}
    rows = [None, row('struggle', 50, NORMAL, 'Physical', contact), row('splash', 0, NORMAL, 'Status', {}),
            row('tackle', 35, NORMAL, 'Physical', contact), row('thunderbolt', 95, ELECTRIC, 'Special'),
            row('flamethrower', 95, FIRE, 'Special'), row('shadowball', 80, GHOST, 'Physical'),
            row('mudshot', 55, GROUND, 'Physical'), row('irontail', 100, STEEL, 'Physical', contact),
            row('signalbeam', 75, BUG, 'Physical'), row('steelwing', 70, STEEL, 'Physical', contact),
            row('silverwind', 60, BUG, 'Physical')]
    return {'vocabulary': dict(moves=MOVES, abilities=ABILITIES, items=ITEMS, species=['_none', 'a'], types=TYPES),
            'moves': rows, 'type_chart': np.ones((17, 17)).tolist()}


def where(conditions, lane, actor):
    """Counter writes for one lane: {leaf: 'foe' | 'own'} relative to the actor side."""
    out = []
    for leaf, who in conditions.items():
        if who is not None:
            out.append((leaf, (lane, actor if who == 'own' else 1 - actor)))
    return out


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class _Lanes(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import jax.numpy as j
        from gpu_engine import items, secondary
        cls.j = j
        cls.meta = metadata()
        cls.table = secondary.from_metadata(cls.meta)
        cls.items = items.from_metadata(cls.meta)

    def lanes(self, n, edit):
        """n lanes of empty_state, both actives slot 0, HP 160, Normal; edit(arrays, lane) authors each lane."""
        from gpu_engine.state import empty_state
        s = empty_state(n, seed=13)
        a = {k: np.array(v) for k, v in s._asdict().items()}
        a['hp'][:] = 160;a['max_hp'][:] = 160;a['done'][:] = False;a['types'][:, :, :, 0] = NORMAL
        for lane in range(n):
            edit(a, lane)
        return type(s)(**{k: self.j.asarray(v) for k, v in a.items()})


class SideCounterLayoutTests(_Lanes):
    def test_counters_are_read_by_name(self):
        from gpu_engine import secondary
        def edit(a, lane):
            a['safeguard_counter'][lane] = [3, 0];a['mist_counter'][lane] = [0, 4]
            a['reflect_counter'][lane] = [1, 0];a['light_screen_counter'][lane] = [0, 2]
        c = secondary.side_counters(self.lanes(2, edit))
        self.assertEqual(np.asarray(c.safeguard).tolist(), [[3, 0]] * 2)
        self.assertEqual(np.asarray(c.mist).tolist(), [[0, 4]] * 2)
        self.assertEqual(np.asarray(c.reflect).tolist(), [[1, 0]] * 2)
        self.assertEqual(np.asarray(c.light_screen).tolist(), [[0, 2]] * 2)
        self.assertEqual(set(secondary.SIDE_LEAVES), set(LEAVES))

    def legacy(self, drop):
        from gpu_engine.state import BattleState
        s = self.lanes(2, lambda a, lane: None)
        kept = [f for f in BattleState._fields if f not in drop]
        Legacy = collections.namedtuple('Legacy', kept)
        return Legacy(**{f: getattr(s, f) for f in kept}), s

    def test_legacy_layout_gates_nothing_and_matches_zero_counters(self):
        from gpu_engine import secondary
        legacy, full = self.legacy(LEAVES)
        self.assertIsNone(secondary.side_counters(legacy))
        self.assertEqual(np.asarray(secondary.safeguard_blocks(legacy, 1, 1)).tolist(), [False, False])
        move = self.j.full(2, THUNDERBOLT)
        a = secondary.apply(legacy, 0, move, self.j.zeros(2, self.j.int32), self.table, eligible=True)
        b = secondary.apply(full, 0, move, self.j.zeros(2, self.j.int32), self.table, eligible=True)
        self.assertEqual(np.asarray(a.status).tolist(), np.asarray(b.status).tolist())

    def test_partial_layout_is_refused_everywhere(self):
        from gpu_engine import entry, secondary
        for leaf in LEAVES:
            with self.subTest(missing=leaf):
                partial, _ = self.legacy((leaf,))
                with self.assertRaises(ValueError):
                    secondary.side_counters(partial)
                with self.assertRaises(ValueError):
                    secondary.apply(partial, 0, self.j.full(2, THUNDERBOLT), self.j.zeros(2, self.j.int32), self.table,
                                    eligible=True)
                with self.assertRaises(ValueError):
                    entry.mist_blocks_intimidate(partial, 1, partial.boosts[:, 1, 0], self.j.ones(2, bool))


class SafeguardSecondaryStatusTests(_Lanes):
    """secondary.apply: the attacker's 10% status secondary at roll 0, with Synchronize and Lum Berry downstream."""
    # (move, Safeguard relative to the attacker, foe ability, foe item, foe status, attacker status, foe item after)
    CASES = [
        (THUNDERBOLT, None, 0, 0, 1, 0, 0),                 # 0 PAR applied
        (THUNDERBOLT, 'foe', 0, 0, 0, 0, 0),                # 1 blocked on the target's side
        (THUNDERBOLT, 'own', 0, 0, 1, 0, 0),                # 2 control: the attacker's own Safeguard
        (FLAMETHROWER, 'foe', 0, 0, 0, 0, 0),               # 3 BRN blocked
        (FLAMETHROWER, None, 0, 0, 2, 0, 0),                # 4 BRN applied
        (THUNDERBOLT, None, SYNCHRONIZE, 0, 1, 1, 0),       # 5 Synchronize reflects PAR
        (THUNDERBOLT, 'foe', SYNCHRONIZE, 0, 0, 0, 0),      # 6 blocked before the reflection
        (THUNDERBOLT, 'own', SYNCHRONIZE, 0, 1, 0, 0),      # 7 reflection blocked on the RECEIVING (attacker's) side
        (THUNDERBOLT, None, 0, LUM, 0, 0, 0),               # 8 Lum consumed after the fresh status
        (THUNDERBOLT, 'foe', 0, LUM, 0, 0, LUM),            # 9 blocked: no Lum event
    ]

    def test_both_sides(self):
        from gpu_engine import mechanics as m, secondary
        self.assertEqual((m.PAR, m.BRN), (1, 2))
        n = len(self.CASES)
        for actor in (0, 1):
            with self.subTest(actor=actor):
                def edit(a, lane, actor=actor):
                    move, guard, ability, item, *_ = self.CASES[lane]
                    a['ability'][lane, 1 - actor, 0] = ability;a['item'][lane, 1 - actor, 0] = item
                    for leaf, at in where({'safeguard_counter': guard}, lane, actor):
                        a[leaf][at] = 5
                s = self.lanes(n, edit)
                out = secondary.apply(s, actor, self.j.asarray([c[0] for c in self.CASES]), self.j.zeros(n, self.j.int32),
                                      self.table, eligible=True, item_table=self.items)
                status = np.asarray(out.status)
                self.assertEqual(status[:, 1 - actor, 0].tolist(), [c[4] for c in self.CASES])
                self.assertEqual(status[:, actor, 0].tolist(), [c[5] for c in self.CASES])
                self.assertEqual(np.asarray(out.item)[:, 1 - actor, 0].tolist(), [c[6] for c in self.CASES])
                self.assertEqual(np.asarray(out.safeguard_counter).tolist(), np.asarray(s.safeguard_counter).tolist())


class MistSecondaryDropTests(_Lanes):
    """secondary.apply: Shadow Ball's SpD -1 (20%), Mud Shot's Speed -1 (100%), Silver Wind's self boosts."""
    # (move, Mist relative to the attacker, foe ability, foe stage edits {column: value}, column, expected foe stage)
    CASES = [
        (SHADOWBALL, None, 0, {}, 3, -1),        # 0
        (SHADOWBALL, 'foe', 0, {}, 3, 0),        # 1 Mist deletes it
        (SHADOWBALL, 'own', 0, {}, 3, -1),       # 2 control: the attacker's own Mist
        (SHADOWBALL, 'foe', 0, {3: -6}, 3, -6),  # 3 capped: nothing to delete
        (SHADOWBALL, 'foe', 0, {3: 2}, 3, 2),    # 4 deleted at a positive stage
        (MUDSHOT, None, 0, {}, 4, -1),           # 5
        (MUDSHOT, 'foe', 0, {}, 4, 0),           # 6
        (MUDSHOT, 'own', 0, {}, 4, -1),          # 7 control
        (MUDSHOT, 'foe', CLEARBODY, {}, 4, 0),   # 8 the ability first; same final stage
        (MUDSHOT, None, CLEARBODY, {}, 4, 0),    # 9
        (MUDSHOT, 'foe', 0, {4: -6}, 4, -6),     # 10
        (SILVERWIND, 'own', 0, {}, 0, 0),        # 11 self boosts below
        (SILVERWIND, 'foe', 0, {}, 0, 0),        # 12
    ]

    def test_both_sides(self):
        from gpu_engine import secondary
        n = len(self.CASES)
        for actor in (0, 1):
            with self.subTest(actor=actor):
                def edit(a, lane, actor=actor):
                    move, mist, ability, stages, *_ = self.CASES[lane]
                    a['ability'][lane, 1 - actor, 0] = ability
                    for column, value in stages.items():
                        a['boosts'][lane, 1 - actor, 0, column] = value
                    for leaf, at in where({'mist_counter': mist}, lane, actor):
                        a[leaf][at] = 5
                s = self.lanes(n, edit)
                out = secondary.apply(s, actor, self.j.asarray([c[0] for c in self.CASES]), self.j.zeros(n, self.j.int32),
                                      self.table, eligible=True)
                boosts = np.asarray(out.boosts)
                self.assertEqual([int(boosts[i, 1 - actor, 0, c[4]]) for i, c in enumerate(self.CASES)],
                                 [c[5] for c in self.CASES])
                # Self boosts are preserved under either side's Mist (source === target).
                for lane in (11, 12):
                    self.assertEqual(boosts[lane, actor, 0].tolist(), [1, 1, 1, 1, 1, 0, 0])


class ChanceEffectTests(_Lanes):
    """secondary.apply_chance_effects: Iron Tail's Def -1 (target_drops), Signal Beam's confusion, Steel Wing's Def +1."""
    # (move, {leaf: where}, foe ability, foe stage edits, expected foe Def, expected foe confusion, expected own Def)
    CASES = [
        (IRONTAIL, {}, 0, {}, -1, 0, 0),                                  # 0
        (IRONTAIL, {'mist_counter': 'foe'}, 0, {}, 0, 0, 0),              # 1 Mist deletes it
        (IRONTAIL, {'mist_counter': 'own'}, 0, {}, -1, 0, 0),             # 2 control
        (IRONTAIL, {'mist_counter': 'foe'}, 0, {1: -6}, -6, 0, 0),        # 3 capped
        (IRONTAIL, {'mist_counter': 'foe'}, CLEARBODY, {}, 0, 0, 0),      # 4 the ability first
        (IRONTAIL, {'mist_counter': 'foe'}, 0, {1: 2}, 2, 0, 0),          # 5 positive stage kept
        (IRONTAIL, {'safeguard_counter': 'foe'}, 0, {}, -1, 0, 0),        # 6 Safeguard does not stop drops
        (SIGNALBEAM, {}, 0, {}, 0, 5, 0),                                 # 7 2 + duration 3
        (SIGNALBEAM, {'safeguard_counter': 'foe'}, 0, {}, 0, 0, 0),       # 8 blocked
        (SIGNALBEAM, {'safeguard_counter': 'own'}, 0, {}, 0, 5, 0),       # 9 control
        (SIGNALBEAM, {'safeguard_counter': 'foe'}, OWNTEMPO, {}, 0, 0, 0),  # 10
        (SIGNALBEAM, {'mist_counter': 'foe'}, 0, {}, 0, 5, 0),            # 11 Mist does not stop confusion
        (STEELWING, {'mist_counter': 'own'}, 0, {}, 0, 0, 1),             # 12 self boost preserved
        (STEELWING, {'mist_counter': 'foe'}, 0, {}, 0, 0, 1),             # 13
        (STEELWING, {'safeguard_counter': 'own'}, 0, {}, 0, 0, 1),        # 14
    ]

    def test_both_sides(self):
        from gpu_engine import secondary
        n = len(self.CASES)
        j = self.j
        for actor in (0, 1):
            with self.subTest(actor=actor):
                def edit(a, lane, actor=actor):
                    move, conditions, ability, stages, *_ = self.CASES[lane]
                    a['ability'][lane, 1 - actor, 0] = ability
                    for column, value in stages.items():
                        a['boosts'][lane, 1 - actor, 0, column] = value
                    for leaf, at in where(conditions, lane, actor):
                        a[leaf][at] = 5
                s = self.lanes(n, edit)
                out, attempted = secondary.apply_chance_effects(s, actor, j.asarray([c[0] for c in self.CASES]),
                    j.zeros(n, j.int32), j.full(n, 3, j.int32), self.table, eligible=True)
                self.assertEqual(np.asarray(out.boosts)[:, 1 - actor, 0, 1].tolist(), [c[4] for c in self.CASES])
                self.assertEqual(np.asarray(out.confusion_counter)[:, 1 - actor, 0].tolist(), [c[5] for c in self.CASES])
                self.assertEqual(np.asarray(out.boosts)[:, actor, 0, 1].tolist(), [c[6] for c in self.CASES])
                # The gates remove writes only: every lane still reports its attempt (the lifecycle refusal stays).
                self.assertTrue(bool(np.asarray(attempted).all()))


class SafeguardContactTests(_Lanes):
    """secondary.apply_contact: the holder (foe of the attacker) makes the attacker's contact roll; Safeguard gates the
    receiving side: the attacker for the holder's status, the holder for Synchronize's reflection."""
    # (holder ability, attacker ability, Safeguard ('attacker' | 'holder' | None), roll, attacker item,
    #  attacker status, attacker counter, attacker item after, holder status, attacker HP, holder reveal, attacker reveal)
    CASES = [
        (STATIC, 0, None, 0, 0, 1, 0, 0, 0, 160, True, False),                   # 0
        (STATIC, 0, 'attacker', 0, 0, 0, 0, 0, 0, 160, False, False),            # 1 blocked: no line, no reveal
        (STATIC, 0, 'holder', 0, 0, 1, 0, 0, 0, 160, True, False),               # 2 control: the holder's Safeguard
        (POISONPOINT, 0, 'attacker', 0, 0, 0, 0, 0, 0, 160, False, False),       # 3
        (FLAMEBODY, 0, 'attacker', 0, 0, 0, 0, 0, 0, 160, False, False),         # 4
        (EFFECTSPORE, 0, 'attacker', 0, 0, 0, 0, 0, 0, 160, False, False),       # 5 sleep blocked, no counter
        (EFFECTSPORE, 0, None, 0, 0, 5, 5, 0, 0, 160, False, False),             # 6 slp 2+3 (plain line)
        (ROUGHSKIN, 0, 'attacker', 0, 0, 0, 0, 0, 0, 150, True, False),          # 7 damage is not a status
        (STATIC, SYNCHRONIZE, None, 0, 0, 1, 0, 0, 1, 160, True, True),          # 8 reflected onto the holder
        (STATIC, SYNCHRONIZE, 'holder', 0, 0, 1, 0, 0, 0, 160, True, False),     # 9 reflection blocked (holder receives)
        (STATIC, SYNCHRONIZE, 'attacker', 0, 0, 0, 0, 0, 0, 160, False, False),  # 10 nothing to reflect
        (STATIC, 0, 'attacker', 0, LUM, 0, 0, LUM, 0, 160, False, False),        # 11 no Lum event
        (STATIC, 0, None, 0, LUM, 0, 0, 0, 0, 160, True, False),                 # 12 Lum cures the fresh status
    ]

    def test_both_sides(self):
        from gpu_engine import mechanics as m, secondary
        self.assertEqual(m.SLP, 5)
        n = len(self.CASES)
        j = self.j
        for actor in (0, 1):
            with self.subTest(actor=actor):
                def edit(a, lane, actor=actor):
                    holder, attacker, guard, _, item, *_ = self.CASES[lane]
                    a['ability'][lane, 1 - actor, 0] = holder;a['ability'][lane, actor, 0] = attacker
                    a['item'][lane, actor, 0] = item
                    if guard is not None:
                        a['safeguard_counter'][lane, actor if guard == 'attacker' else 1 - actor] = 5
                s = self.lanes(n, edit)
                out, holder_reveal, attacker_reveal = secondary.apply_contact(
                    s, actor, j.full(n, TACKLE), j.asarray([c[3] for c in self.CASES]), self.table, eligible=True,
                    item_table=self.items, sleep_roll=j.full(n, 3, j.int32), _reveal_masks=True)
                self.assertEqual(np.asarray(out.status)[:, actor, 0].tolist(), [c[5] for c in self.CASES])
                self.assertEqual(np.asarray(out.status_counter)[:, actor, 0].tolist(), [c[6] for c in self.CASES])
                self.assertEqual(np.asarray(out.item)[:, actor, 0].tolist(), [c[7] for c in self.CASES])
                self.assertEqual(np.asarray(out.status)[:, 1 - actor, 0].tolist(), [c[8] for c in self.CASES])
                self.assertEqual(np.asarray(out.hp)[:, actor, 0].tolist(), [c[9] for c in self.CASES])
                self.assertEqual(np.asarray(holder_reveal).tolist(), [c[10] for c in self.CASES])
                self.assertEqual(np.asarray(attacker_reveal).tolist(), [c[11] for c in self.CASES])


class SynchronizeTests(_Lanes):
    """secondary.after_status_event as the step calls it after a primary status: the afflicted Synchronize holder already
    has PAR from `source`; Safeguard on the SOURCE's side blocks the reflection."""
    # (Safeguard relative to the source, source item, source status after, source item after)
    CASES = [(None, 0, 1, 0), ('source', 0, 0, 0), ('afflicted', 0, 1, 0), ('source', LUM, 0, LUM), (None, LUM, 0, 0)]

    def test_both_sides(self):
        from gpu_engine import mechanics as m, secondary
        n = len(self.CASES)
        j = self.j
        for source in (0, 1):
            with self.subTest(source=source):
                def edit(a, lane, source=source):
                    guard, item, *_ = self.CASES[lane]
                    a['ability'][lane, 1 - source, 0] = SYNCHRONIZE;a['status'][lane, 1 - source, 0] = m.PAR
                    a['item'][lane, source, 0] = item
                    if guard is not None:
                        a['safeguard_counter'][lane, source if guard == 'source' else 1 - source] = 5
                s = self.lanes(n, edit)
                out = secondary.after_status_event(s, source, 1 - source, j.full(n, m.PAR), self.table,
                                                   applied=j.ones(n, bool), item_table=self.items)
                self.assertEqual(np.asarray(out.status)[:, source, 0].tolist(), [c[2] for c in self.CASES])
                self.assertEqual(np.asarray(out.item)[:, source, 0].tolist(), [c[3] for c in self.CASES])
                self.assertEqual(np.asarray(out.status)[:, 1 - source, 0].tolist(), [m.PAR] * n)


class IntimidateMistTests(_Lanes):
    """entry.run_switch_intimidate: Mist on the target's side after the ability guard and Substitute."""
    # (target ability, {leaf: where relative to the Intimidate side}, target Atk stage, target Substitute HP,
    #  entrant ability, expected target Atk)
    CASES = [
        (0, {}, 0, 0, INTIMIDATE, -1),                                    # 0
        (0, {'mist_counter': 'foe'}, 0, 0, INTIMIDATE, 0),                # 1 Mist
        (0, {'mist_counter': 'own'}, 0, 0, INTIMIDATE, -1),               # 2 control: the entrant's own Mist
        (CLEARBODY, {'mist_counter': 'foe'}, 0, 0, INTIMIDATE, 0),        # 3 Clear Body first
        (CLEARBODY, {}, 0, 0, INTIMIDATE, 0),                             # 4
        (HYPERCUTTER, {'mist_counter': 'foe'}, 0, 0, INTIMIDATE, 0),      # 5 Hyper Cutter first
        (0, {'mist_counter': 'foe'}, -6, 0, INTIMIDATE, -6),              # 6 capped
        (0, {'mist_counter': 'foe'}, 2, 0, INTIMIDATE, 2),                # 7 deleted at a positive stage
        (0, {'mist_counter': 'foe'}, 0, 10, INTIMIDATE, 0),               # 8 Substitute
        (0, {'mist_counter': 'foe'}, 0, 0, 0, 0),                         # 9 no Intimidate
        (0, {'safeguard_counter': 'foe'}, 0, 0, INTIMIDATE, -1),          # 10 Safeguard does not stop it
    ]

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        from gpu_engine import entry
        cls.entry = entry.from_metadata(cls.meta)

    def build(self, actor):
        def edit(a, lane):
            ability, conditions, stage, sub, entrant, _ = self.CASES[lane]
            a['ability'][lane, 1 - actor, 0] = ability;a['ability'][lane, actor, 0] = entrant
            a['base_ability'][lane, actor, 0] = entrant
            a['boosts'][lane, 1 - actor, 0, 0] = stage;a['substitute_hp'][lane, 1 - actor, 0] = sub
            for leaf, at in where(conditions, lane, actor):
                a[leaf][at] = 5
        return self.lanes(len(self.CASES), edit)

    def test_both_sides(self):
        from gpu_engine import entry
        n = len(self.CASES)
        for actor in (0, 1):
            with self.subTest(actor=actor):
                s = self.build(actor)
                out = entry.run_switch_intimidate(s, actor, self.entry, eligible=self.j.ones(n, bool))
                self.assertEqual(np.asarray(out.boosts)[:, 1 - actor, 0, 0].tolist(), [c[5] for c in self.CASES])
                # Nothing but the target's stages moves (Intimidate's own activation writes no other leaf).
                for name in out._fields:
                    if name != 'boosts':
                        self.assertTrue(np.array_equal(np.asarray(getattr(out, name)), np.asarray(getattr(s, name))), name)
                changed = np.asarray(out.boosts) != np.asarray(s.boosts)
                changed[:, 1 - actor, 0, 0] = False
                self.assertFalse(changed.any())

    def test_ability_precedence_mist_sees_what_the_ability_left(self):
        """M05.R1 / M09b.R2: the guard consumes the drop first, so Mist activates (and would print) only where a capped
        negative delta remains: requested = Intimidate past the ability guard."""
        from gpu_engine import entry
        j = self.j
        def edit(a, lane):
            a['mist_counter'][lane, 1] = 5
            a['boosts'][lane, 1, 0, 0] = [0, 0, -6, 3][lane]
        s = self.lanes(4, edit)
        # lane 0 plain target; lane 1 the ability (Clear Body / Hyper Cutter) left nothing; lane 2 capped; lane 3 positive.
        requested = j.asarray([True, False, True, True])
        out = entry.mist_blocks_intimidate(s, 1, s.boosts[:, 1, 0], requested)
        self.assertEqual(np.asarray(out).tolist(), [True, False, False, True])
        # Control: Mist on the other side never activates for this target.
        other = s._replace(mist_counter=s.mist_counter[:, ::-1])
        self.assertEqual(np.asarray(entry.mist_blocks_intimidate(other, 1, s.boosts[:, 1, 0], requested)).tolist(),
                         [False] * 4)


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class PursuitScreenTests(unittest.TestCase):
    """pursuit.intercept: the interception is Special (Dark, Gen 3), so Light Screen on the outgoing target's side halves
    it and Reflect alone does not; a crit ignores the screen.

    Hand arithmetic (mechanics.gen3_damage, roll 100, level 73, power 80, SpA 333 vs SpD 200, STAB, Dark vs Psychic x2):
    base (31*80*333)//200//50 = 82. Unscreened 82+2 = 84, STAB modify(84,3,2) = 126, x2 = 252. Light Screen:
    modify(82,2048,4096) = 41, +2 = 43, STAB 64, x2 = 128. Crit: 84 -> 168, STAB 252, x2 = 504, with or without it."""
    # (Light Screen relative to the pursuer, Reflect relative to the pursuer, crit, expected damage)
    CASES = [(None, None, False, 252), ('foe', None, False, 128), (None, 'foe', False, 252), ('own', None, False, 252),
             ('foe', None, True, 504), ('foe', 'foe', False, 128), (None, None, True, 504), ('own', 'foe', False, 252)]

    @classmethod
    def setUpClass(cls):
        import jax.numpy as j
        from gpu_engine import entry, items, pressure, pursuit, secondary, sustain, transition
        cls.j, cls.p = j, pursuit
        names = ['_none', 'pursuit', 'splash', 'struggle']
        meta = {'vocabulary': {'moves': names, 'types': TYPES, 'abilities': ['_none', 'pressure', 'drizzle', 'static'],
                               'items': ['_none', 'choiceband', 'lightball'], 'species': ['_none', 'pikachu']}}
        num = j.ones((18, 18), j.int32).at[17, 14].set(2)
        cls.table = transition.MoveTable(j.array([0, 40, 0, 50]), j.array([0, 17, 1, 0]),
            j.array([False, False, False, True]), j.full(4, 100), j.ones(4, bool), j.zeros(4, j.int32),
            num, j.ones_like(num), j.array(3), items=items.from_metadata(meta),
            pressure=pressure.from_metadata(meta), entry=entry.from_metadata(meta),
            sustain=sustain.from_metadata(meta), pursuit=pursuit.from_metadata(meta))
        def row(name, power, typ, category, flags):
            return dict(id=name, base_power=power, type=typ, source_type=TYPES[typ].title(), category=category, pp=10,
                        accuracy=100, priority=0, flags=flags)
        rows = [None, row('pursuit', 40, DARK, 'Special', {'contact': 1, 'protect': 1}),
                row('splash', 0, NORMAL, 'Status', {}), row('struggle', 50, NORMAL, 'Physical', {'contact': 1})]
        cls.contact_table = cls.table._replace(secondary=secondary.from_metadata(dict(meta, moves=rows)))

    def live(self, n, pursuer, edit):
        from gpu_engine.state import empty_state
        j = self.j
        s = empty_state(n, seed=71)
        a = {k: np.array(v) for k, v in s._asdict().items()}
        a['stats'][:] = 200;a['stats'][..., 3] = 333;a['level'][:] = 73;a['hp'][:] = 10000;a['max_hp'][:] = 10000
        a['pp'][:] = 10;a['moves'][:] = 2;a['moves'][:, pursuer, 0, 0] = 1;a['done'][:] = False
        a['types'][:, pursuer, :, 0] = DARK;a['types'][:, 1 - pursuer, 0, 0] = PSYCHIC
        for lane in range(n):
            edit(a, lane)
        return type(s)(**{k: j.asarray(v) for k, v in a.items()})

    def test_light_screen_halves_the_interception_and_reflect_does_not(self):
        j = self.j
        n = len(self.CASES)
        for pursuer in (0, 1):
            with self.subTest(pursuer=pursuer):
                def edit(a, lane, pursuer=pursuer):
                    screen, reflect, *_ = self.CASES[lane]
                    for leaf, at in where({'light_screen_counter': screen, 'reflect_counter': reflect}, lane, pursuer):
                        a[leaf][at] = 5
                s = self.live(n, pursuer, edit)
                chance = j.zeros((n, 12), j.int32).at[:, 4].set(j.asarray([0 if c[2] else 1 for c in self.CASES]))
                chance = chance.at[:, 5].set(15)
                r, used, fainted = self.p.intercept(s, pursuer, j.zeros(n, j.int32), j.ones(n, j.int32), chance,
                                                    self.table, eligible=True, contact_roll=j.zeros(n, j.int32),
                                                    crit_third=j.ones(n, j.int32))
                self.assertEqual((10000 - np.asarray(r.hp)[:, 1 - pursuer, 0]).tolist(), [c[3] for c in self.CASES])
                self.assertTrue(bool(np.asarray(used).all()));self.assertFalse(bool(np.asarray(fainted).any()))

    def test_safeguard_gates_the_interception_contact_status(self):
        """Pursuit makes contact (secondary.apply_contact, shared with the step): the outgoing Static holder's 1/3 PAR on
        the pursuer is blocked by the PURSUER's Safeguard, not by the holder's."""
        j = self.j
        cases = [(None, 1, True), ('pursuer', 0, False), ('holder', 1, True)]
        n = len(cases)
        for pursuer in (0, 1):
            with self.subTest(pursuer=pursuer):
                def edit(a, lane, pursuer=pursuer):
                    a['ability'][lane, 1 - pursuer, 0] = 3
                    guard = cases[lane][0]
                    if guard is not None:
                        a['safeguard_counter'][lane, pursuer if guard == 'pursuer' else 1 - pursuer] = 5
                s = self.live(n, pursuer, edit)
                chance = j.zeros((n, 12), j.int32).at[:, 4].set(1).at[:, 5].set(15)
                r, used, _, (holder, _attacker) = self.p.intercept(s, pursuer, j.zeros(n, j.int32), j.ones(n, j.int32),
                    chance, self.contact_table, eligible=True, contact_roll=j.zeros(n, j.int32),
                    sleep_roll=j.zeros(n, j.int32), crit_third=j.ones(n, j.int32), _reveal_masks=True)
                self.assertTrue(bool(np.asarray(used).all()))
                self.assertEqual(np.asarray(r.status)[:, pursuer, 0].tolist(), [c[1] for c in cases])
                self.assertEqual(np.asarray(holder).tolist(), [c[2] for c in cases])


HISTORICAL_W04_OPERANDS = {
    # The W04 operands as committed at ddb2d55d6 (gpu_engine/ported/m05.json:19-28), for the refused-before control.
    'reflect': {'moves': list(CALLERS)},
    'lightscreen': {'moves': ['magiccoat', 'metronome', 'pursuit', 'sleeptalk', 'snatch']},
    'mist': {'moves': ['acid', 'aurorabeam', 'bubble', 'bubblebeam', 'constrict', 'crunch', 'crushclaw', 'icywind',
                       'irontail', 'lusterpurge', 'magiccoat', 'metronome', 'mistball', 'mudshot', 'mudslap', 'muddywater',
                       'octazooka', 'psychic', 'rocksmash', 'rocktomb', 'shadowball', 'sleeptalk', 'snatch'],
             'abilities': ['intimidate']},
    'safeguard': {'moves': ['blazekick', 'blizzard', 'bodyslam', 'confusion', 'dizzypunch', 'dragonbreath', 'dynamicpunch',
                            'ember', 'fireblast', 'firepunch', 'flamethrower', 'flamewheel', 'heatwave', 'icebeam',
                            'icepunch', 'lick', 'magiccoat', 'metronome', 'poisonfang', 'poisonsting', 'poisontail',
                            'powdersnow', 'psybeam', 'sacredfire', 'secretpower', 'signalbeam', 'sleeptalk', 'sludge',
                            'sludgebomb', 'smog', 'snatch', 'spark', 'thunder', 'thunderbolt', 'thunderpunch',
                            'thundershock', 'waterpulse', 'zapcannon'],
                  'abilities': ['effectspore', 'flamebody', 'poisonpoint', 'static', 'synchronize']},
}
# (setter, operand kind, operand) pools W04 refused and W04b admits.
NOW_ADMITTED = [('lightscreen', 'move', 'pursuit'), ('mist', 'move', 'acid'), ('mist', 'move', 'shadowball'),
                ('mist', 'move', 'mudshot'), ('mist', 'move', 'irontail'), ('mist', 'ability', 'intimidate'),
                ('safeguard', 'move', 'thunderbolt'), ('safeguard', 'move', 'signalbeam'),
                ('safeguard', 'ability', 'static'), ('safeguard', 'ability', 'synchronize'),
                ('safeguard', 'ability', 'effectspore')]


class PortedReplacementTests(unittest.TestCase):
    """gpu_engine/ported/m05.json (no JAX): the W04 out-of-step operands are gone, each setter keeps the explicit caller
    rule (a later retirement of the whole W04 conditional, ported.py:305-317, would also drop it)."""

    @classmethod
    def setUpClass(cls):
        from gpu_engine import ported
        cls.ported = ported
        folder = ROOT / 'gpu_engine' / 'ported'
        cls.fragments = [(p.name, ported.loads_fragment(p.read_text(encoding='utf-8')))
                         for p in sorted(folder.glob('*.json'))]
        cls.doc = dict(cls.fragments)['m05.json']
        cls.plist = ported.build(cls.fragments)
        historical = copy.deepcopy(cls.fragments)
        for name, doc in historical:
            if name == 'm05.json':
                for rule in doc['conditional']:
                    rule['invalid_with'] = copy.deepcopy(HISTORICAL_W04_OPERANDS[rule['id']])
        cls.historical = ported.build(historical)
        moves = ['_none', *SETTERS, *CALLERS, 'tackle', *sorted({o for _, k, o in NOW_ADMITTED if k == 'move'})]
        abilities = ['_none', *sorted({o for _, k, o in NOW_ADMITTED if k == 'ability'})]
        cls.vocabulary = {'moves': moves, 'abilities': abilities, 'items': ['_none'], 'species': ['_none', 'a'],
                          'types': ['_none', 'normal']}

    def member(self, team, moves=('tackle',), ability='_none'):
        v = self.vocabulary
        return self.ported.Member(team, 0, 1, (1,), tuple(v['moves'].index(x) for x in moves), 0,
                                  v['abilities'].index(ability))

    def w04(self, pool, plist):
        return [f for f in self.ported.unported(pool, self.vocabulary, ported=plist) if f.rule.startswith('W04:')]

    def test_each_setter_keeps_exactly_the_caller_rule(self):
        self.assertEqual(self.doc['batch'], 'W04')
        self.assertEqual(self.doc['retires'], ['B00:brickbreak'])
        self.assertEqual({r['id']: (r['kind'], r['invalid_with']) for r in self.doc['conditional']},
                         {s: ('move', {'moves': CALLERS}) for s in SETTERS})
        active = {(r.batch, r.id): r for r in self.plist.rules}
        for setter in SETTERS:
            self.assertEqual(active[('W04', setter)].invalid_with, (('move', frozenset(CALLERS)),))
            self.assertNotIn(('W04', setter), self.plist.retired)
        self.assertEqual(self.plist.moves, self.historical.moves)

    def test_pools_refused_before_are_admitted_now(self):
        for setter, kind, operand in NOW_ADMITTED:
            with self.subTest(setter=setter, operand=operand):
                other = self.member(1, moves=(operand,)) if kind == 'move' else self.member(1, ability=operand)
                pool = [self.member(0, moves=(setter,)), other]
                rule = f'W04:{setter}:invalid_with:{kind}:{operand}'
                self.assertIn(rule, [f.rule for f in self.w04(pool, self.historical)])
                self.assertEqual(self.w04(pool, self.plist), [])

    def test_caller_pools_are_still_refused(self):
        for setter in SETTERS:
            for caller in CALLERS:
                with self.subTest(setter=setter, caller=caller):
                    for pool in ([self.member(0, moves=(setter,)), self.member(1, moves=(caller,))],
                                 [self.member(0, moves=(setter, caller))]):
                        rule = f'W04:{setter}:invalid_with:move:{caller}'
                        self.assertIn(rule, [f.rule for f in self.w04(pool, self.plist)])
                        self.assertIn(rule, [f.rule for f in self.w04(pool, self.historical)])

    def test_a_setter_alone_is_admitted(self):
        for setter in SETTERS:
            with self.subTest(setter=setter):
                self.assertEqual(self.w04([self.member(0, moves=(setter, 'tackle')), self.member(1)], self.plist), [])


if __name__ == '__main__':
    unittest.main()
