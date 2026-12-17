"""Gen 3 batch M15-mod: the Snatch / Magic Coat module gpu_engine/reflect_steal.py.

Module only: nothing here runs the step (the wire batch W27 connects the module to gpu_engine/transition.py).

Four kinds of check:
- rows: the snatch / reflectable eligibility cells read from each move's Gen 3 flags (written here as literals with
  their source lines), the setter bits and the Snatch slot id;
- identity: with the members named, the table equals the one where their slots hold unknown names, except the
  members' own cells;
- simulator data (needs node and a built Showdown): the literals against gpu_engine/move_proof.load_facts, the
  eligibility rows over the whole Gen 3 move list, and the two structural assumptions the module relies on;
- behaviour: setting the turn-local bits, the steal at PrepareHit (with Pressure on the holder's Snatch), the bounce
  at TryHit (once only), and the end-of-turn clear.
"""
import importlib.util
import os
from pathlib import Path
import shutil
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
HAS_JAX = bool(importlib.util.find_spec('jax'))
BATCH_MOVES = ('snatch', 'magiccoat')
# Reflectable moves with target allAdjacentFoes: they reach TryHit once per target (data/mods/gen3/scripts.ts:232-252).
SPREAD_REFLECTABLE = ('growl', 'leer', 'stringshot', 'sweetscent', 'tailwhip')
# Snatchable moves that are not self buffs: team / side moves and Psych Up (target normal).
TEAM_SIDE_SNATCHABLE = ('aromatherapy', 'healbell', 'lightscreen', 'mist', 'reflect', 'safeguard')
OTHER_MOVES = ('swordsdance', 'toxic', 'tickle', 'taunt', 'disable', 'spikes', *SPREAD_REFLECTABLE,
               *TEAM_SIDE_SNATCHABLE, 'psychup')
MOVES = ['_none', *OTHER_MOVES, *BATCH_MOVES]

# Gen 3 flags of each move (Dex.forGen(3): the nearest entry that sets `flags` wins).
FLAGS = {
    # data/moves.ts:18706 (data/mods/gen5/moves.ts:909-912 changes pp only; no other mod entry).
    'swordsdance': {'snatch': 1, 'dance': 1, 'metronome': 1},
    # data/moves.ts:19748 (gen4 :1440-1443 accuracy, gen5 :939-942 and gen7 :1031-1035 handlers; no flags override).
    'toxic': {'protect': 1, 'reflectable': 1, 'mirror': 1, 'metronome': 1},
    # data/mods/gen3/moves.ts:641.
    'tickle': {'protect': 1, 'reflectable': 1, 'mirror': 1, 'bypasssub': 1, 'metronome': 1},
    # data/mods/gen3/moves.ts:624: Gen 3 Taunt is NOT reflectable (the base data/moves.ts:18989 is overridden).
    'taunt': {'protect': 1, 'bypasssub': 1, 'metronome': 1},
    # data/mods/gen3/moves.ts:204: Gen 3 Disable is NOT reflectable (the base data/moves.ts:3659 is overridden).
    'disable': {'protect': 1, 'mirror': 1, 'bypasssub': 1, 'metronome': 1},
    # data/mods/gen4/moves.ts:1265: Gen 3 Spikes is NOT reflectable (the base data/moves.ts:17515 is overridden).
    'spikes': {'metronome': 1, 'mustpressure': 1},
    # data/mods/gen4/moves.ts:1235 (over data/moves.ts:17117; mustpressure dropped).
    'snatch': {'bypasssub': 1, 'noassist': 1, 'failcopycat': 1},
    # data/moves.ts:10707 (gen4 :810-826, gen5 :521-536, gen8 :398-401 set no flags).
    'magiccoat': {'metronome': 1},
    # data/mods/gen5/moves.ts:330 (over data/moves.ts:7857; Gen 3-5 Growl has no bypasssub).
    'growl': {'protect': 1, 'reflectable': 1, 'mirror': 1, 'sound': 1, 'metronome': 1},
    # data/moves.ts:10252 (no mod entry in gen3-gen8 sets flags).
    'leer': {'protect': 1, 'reflectable': 1, 'mirror': 1, 'metronome': 1},
    # data/moves.ts:18209 (data/mods/gen5/moves.ts:836-841 changes boosts only).
    'stringshot': {'protect': 1, 'reflectable': 1, 'mirror': 1, 'metronome': 1},
    # data/moves.ts:18629 (data/mods/gen5/moves.ts:903-908 changes boosts only).
    'sweetscent': {'protect': 1, 'reflectable': 1, 'mirror': 1, 'metronome': 1},
    # data/moves.ts:18873 (no mod entry in gen3-gen8 sets flags).
    'tailwhip': {'protect': 1, 'reflectable': 1, 'mirror': 1, 'metronome': 1},
    # data/moves.ts:565 (gen4 :26-35, gen5 :18-, gen8 :11-14 set no flags).
    'aromatherapy': {'snatch': 1, 'distance': 1, 'metronome': 1},
    # data/mods/gen5/moves.ts:351 (over data/moves.ts:8254; gen4 :622-635 and gen7 :303- set no flags).
    'healbell': {'snatch': 1, 'sound': 1, 'metronome': 1},
    # data/moves.ts:10330, :12089, :14855, :15587 (the gen4 / gen5 entries change only the condition).
    'lightscreen': {'snatch': 1, 'metronome': 1},
    'mist': {'snatch': 1, 'metronome': 1},
    'reflect': {'snatch': 1, 'metronome': 1},
    'safeguard': {'snatch': 1, 'metronome': 1},
    # data/mods/gen4/moves.ts:1061: Gen 3-4 Psych Up IS snatchable (the base data/moves.ts:14224 is not).
    'psychup': {'snatch': 1, 'bypasssub': 1, 'metronome': 1},
}
# Each move's target kind (base data/moves.ts target line). The module must not read it; the rows carry it anyway so a
# target filter would show up as a wrong cell or a wrong lane.
TARGETS = {
    'growl': 'allAdjacentFoes',        # data/moves.ts:7861
    'leer': 'allAdjacentFoes',         # :10256
    'stringshot': 'allAdjacentFoes',   # :18213
    'sweetscent': 'allAdjacentFoes',   # :18633
    'tailwhip': 'allAdjacentFoes',     # :18877
    'aromatherapy': 'allyTeam',        # :586
    'healbell': 'allyTeam',            # :8274
    'lightscreen': 'allySide',         # :10358
    'mist': 'allySide',                # :12118
    'reflect': 'allySide',             # :14883
    'safeguard': 'allySide',           # :15631
    'psychup': 'normal',               # :14244
    'snatch': 'self',                  # :17137
    'magiccoat': 'self',               # :10740
}  # the other fixture moves' rows carry no target key
# Expected eligibility per move, read off FLAGS above.
SNATCHABLE = {'swordsdance', *TEAM_SIDE_SNATCHABLE, 'psychup'}
REFLECTABLE = {'toxic', 'tickle', *SPREAD_REFLECTABLE}

# The simulator's Gen 3 view of each member.
SIMULATOR = {
    # data/moves.ts:17108-17141: accuracy true :17110, basePower 0 :17111, Status :17112, pp 10 :17115, priority 4
    # :17116, volatileStatus :17118, target self :17137, type Dark :17138; flags data/mods/gen4/moves.ts:1235.
    'snatch': dict(accuracy=True, basePower=0, category='Status', pp=10, priority=4, target='self', type='Dark',
                   volatileStatus='snatch', flags=FLAGS['snatch']),
    # data/moves.ts:10698-10744: accuracy true :10700, basePower 0 :10701, Status :10702, pp 15 :10705, priority 4
    # :10706, flags :10707, volatileStatus :10708, target self :10740, type Psychic :10741.
    'magiccoat': dict(accuracy=True, basePower=0, category='Status', pp=15, priority=4, target='self', type='Psychic',
                      volatileStatus='magiccoat', flags=FLAGS['magiccoat']),
}
# docs/gen3/g07_volatile_bits.md section 1.1: bit 23 SNATCH, bit 24 MAGIC_COAT.
SNATCH_BIT = 8388608
MAGIC_COAT_BIT = 16777216
# Bits 0-22 as allocated in g07 1.1 (0-8 existing, 9-22 other batches): these must never be touched.
OTHER_BITS = (1 << 23) - 1
# condition.duration 1: data/moves.ts:17120 (snatch), :10710 (magiccoat).
DURATION = 1
# data/mods/gen4/abilities.ts:377-380 Pressure onDeductPP returns 1.
PRESSURE_EXTRA_PP = 1
# Targets that never reach TryHit (data/mods/gen3/scripts.ts:228, :306-320).
SIDE_OR_FIELD_TARGETS = {'all', 'foeSide', 'allySide', 'allyTeam'}


def metadata(moves, flags=FLAGS, targets=TARGETS):
    rows = [None] + [dict(id=name, base_power=0, type=1, source_type='Normal', category='Status', pp=10, accuracy=True,
                          priority=0, flags=dict(flags.get(name) or {}),
                          **({'target': targets[name]} if name in targets else {})) for name in moves[1:]]
    return {'vocabulary': dict(moves=list(moves), abilities=['_none'], items=['_none'], species=['_none', 'a'],
                               types=['_none', 'normal']), 'moves': rows}


def showdown_root():
    root = os.environ.get('POKEZERO_SHOWDOWN_ROOT')
    return Path(root) if root and (Path(root) / 'dist/sim/index.js').exists() else None


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class RowTests(unittest.TestCase):
    """Each move's cells against the simulator literals above."""
    @classmethod
    def setUpClass(cls):
        from gpu_engine import reflect_steal
        cls.rs = reflect_steal
        cls.t = reflect_steal.from_metadata(metadata(MOVES))

    def test_eligibility_rows(self):
        snatchable, reflectable = np.asarray(self.t.snatchable), np.asarray(self.t.reflectable)
        for i, move in enumerate(MOVES):
            with self.subTest(move=move):
                self.assertEqual(bool(snatchable[i]), move in SNATCHABLE)
                self.assertEqual(bool(reflectable[i]), move in REFLECTABLE)
        self.assertEqual((snatchable.dtype, reflectable.dtype), (np.bool_, np.bool_))
        self.assertEqual(snatchable.shape, (len(MOVES),))

    def test_setter_bits_and_snatch_slot(self):
        bits = np.asarray(self.t.sets_bit)
        self.assertEqual(bits.dtype, np.uint32)
        for i, move in enumerate(MOVES):
            with self.subTest(move=move):
                want = {'snatch': SNATCH_BIT, 'magiccoat': MAGIC_COAT_BIT}.get(move, 0)
                self.assertEqual(int(bits[i]), want)
        self.assertEqual(int(self.t.snatch_move), MOVES.index('snatch'))
        absent = self.rs.from_metadata(metadata(['_none', 'swordsdance']))
        self.assertEqual(int(absent.snatch_move), -1)

    def test_gen3_overrides_remove_reflectable(self):
        """Taunt, Disable and Spikes are reflectable in base data but not in the Gen 3 view (rows above)."""
        reflectable = np.asarray(self.t.reflectable)
        for move in ('taunt', 'disable', 'spikes'):
            self.assertFalse(bool(reflectable[MOVES.index(move)]), move)

    def test_module_constants_equal_the_allocation_and_simulator(self):
        self.assertEqual(self.rs.SNATCH, SNATCH_BIT)
        self.assertEqual(self.rs.MAGIC_COAT, MAGIC_COAT_BIT)
        self.assertEqual(self.rs.TURN_LOCAL, SNATCH_BIT | MAGIC_COAT_BIT)
        self.assertEqual(self.rs.TURN_LOCAL & OTHER_BITS, 0)
        self.assertLess(self.rs.TURN_LOCAL, 2 ** 31)                  # bit 31 reserved (g07 1.1)
        self.assertEqual(self.rs.SETTER_BITS, {'snatch': SNATCH_BIT, 'magiccoat': MAGIC_COAT_BIT})
        self.assertEqual(self.rs.DURATION, DURATION)
        self.assertEqual(self.rs.PRESSURE_EXTRA_PP, PRESSURE_EXTRA_PP)

    def test_bits_do_not_collide_with_state_bits(self):
        from gpu_engine import state
        for name in ('FLINCH', 'LEECH_SEED', 'ROOTED', 'FOCUS_PUNCH', 'FOCUS_LOST', 'DESTINY_BOND', 'ATTRACT', 'TRUANT'):
            self.assertEqual(getattr(state, name) & self.rs.TURN_LOCAL, 0, name)

    def test_misordered_metadata_is_refused(self):
        bad = metadata(MOVES)
        bad['moves'][1]['id'] = 'other'
        with self.assertRaises(ValueError):
            self.rs.from_metadata(bad)
        short = metadata(MOVES)
        short['moves'] = short['moves'][:-1]
        with self.assertRaises(ValueError):
            self.rs.from_metadata(short)


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class IdentityTests(unittest.TestCase):
    def test_only_the_batch_cells_change(self):
        from gpu_engine import reflect_steal
        named = reflect_steal.from_metadata(metadata(MOVES))
        renamed = [mv if mv not in BATCH_MOVES else f'unknown{i}' for i, mv in enumerate(MOVES)]
        flags = {(f'unknown{MOVES.index(k)}' if k in BATCH_MOVES else k): v for k, v in FLAGS.items()}
        other = reflect_steal.from_metadata(metadata(renamed, flags))
        members = {MOVES.index(mv) for mv in BATCH_MOVES}
        allowed = {'snatchable': set(), 'reflectable': set(), 'sets_bit': members}
        self.assertEqual(set(named._fields), set(allowed) | {'snatch_move'})
        for field in allowed:
            a, b = np.asarray(getattr(named, field)), np.asarray(getattr(other, field))
            self.assertEqual((a.shape, a.dtype), (b.shape, b.dtype), field)
            self.assertEqual({int(i) for i in np.argwhere(a != b)[:, 0]}, allowed[field], field)
        self.assertFalse(np.asarray(other.sets_bit).any())            # unknown names set no bit
        self.assertEqual(int(other.snatch_move), -1)                   # and no Snatch slot exists
        self.assertEqual(int(named.snatch_move), MOVES.index('snatch'))


@unittest.skipUnless(HAS_JAX and shutil.which('node') and showdown_root(), 'requires JAX, node and a built Showdown')
class SimulatorDataTests(unittest.TestCase):
    """The literals against the pinned simulator's Gen 3 data (the oracle), not against constants in the code."""
    @classmethod
    def setUpClass(cls):
        from gpu_engine import reflect_steal, move_proof
        cls.facts = move_proof.load_facts(shutil.which('node'), showdown_root())['moves']
        cls.moves = ['_none'] + sorted(cls.facts)
        cls.flags = {mv: dict(f['flags'] or {}) for mv, f in cls.facts.items()}
        cls.all = reflect_steal.from_metadata(metadata(cls.moves, cls.flags))

    def test_member_literals_equal_the_simulator(self):
        for move, want in SIMULATOR.items():
            with self.subTest(move=move):
                f = self.facts[move]
                for key, value in want.items():
                    self.assertEqual(f[key], value, key)
                self.assertEqual(f['fns']['move'], [])               # the whole mechanism lives in the condition
                self.assertEqual(f['secondaries'], [])

    def test_member_handlers(self):
        """Snatch hooks onAnyPrepareHit (gen4 :1238); Magic Coat hooks onTryHit (gen4 :814) and has no side handler
        in Gen 3 (gen4 :824 `onAllyTryHitSide: undefined`)."""
        self.assertIn('onAnyPrepareHit', self.facts['snatch']['fns']['condition'])
        self.assertIn('onTryHit', self.facts['magiccoat']['fns']['condition'])
        self.assertNotIn('onAllyTryHitSide', self.facts['magiccoat']['fns']['condition'])

    def test_other_literals_equal_the_simulator(self):
        for move in OTHER_MOVES:
            with self.subTest(move=move):
                self.assertEqual(self.flags[move], FLAGS[move])

    def test_every_row_matches_the_gen3_flags(self):
        """Over the whole Gen 3 move list the eligibility rows are set exactly for flags.snatch / flags.reflectable."""
        snatchable, reflectable = np.asarray(self.all.snatchable), np.asarray(self.all.reflectable)
        for i, move in enumerate(self.moves[1:], start=1):
            with self.subTest(move=move):
                self.assertEqual(bool(snatchable[i]), bool(self.flags[move].get('snatch')))
                self.assertEqual(bool(reflectable[i]), bool(self.flags[move].get('reflectable')))

    def test_no_reflectable_move_targets_a_side_or_the_field(self):
        """Assumption of bounce(): every Gen 3 reflectable move reaches TryHit. Side and field moves run TryHitSide /
        TryHitField instead (data/mods/gen3/scripts.ts:306-320), which Gen 3 Magic Coat ignores; every other target
        kind reaches TryHit per target, `normal` (:254-267) AND `allAdjacentFoes` (:232-252). The reflectable set is
        NOT single-target only: it includes the five allAdjacentFoes moves below."""
        for move, f in self.facts.items():
            if self.flags[move].get('reflectable'):
                with self.subTest(move=move):
                    self.assertNotIn(f['target'], SIDE_OR_FIELD_TARGETS)
        for move in SPREAD_REFLECTABLE:
            with self.subTest(move=move):
                self.assertEqual(self.facts[move]['target'], 'allAdjacentFoes')
                self.assertTrue(self.flags[move].get('reflectable'))

    def test_team_side_and_psych_up_snatch_rows(self):
        """The non-self snatchable moves the module must steal (data/mods/gen3/scripts.ts:228-229 sends side / team
        moves through tryMoveHit, so they reach PrepareHit at :292-293)."""
        for move in (*TEAM_SIDE_SNATCHABLE, 'psychup'):
            with self.subTest(move=move):
                self.assertEqual(self.facts[move]['target'], TARGETS[move])
                self.assertTrue(self.flags[move].get('snatch'))

    def test_no_move_is_both_snatchable_and_reflectable(self):
        """Assumption of the one-level dispatch (g10 section 3.3): a stolen move is never also bounced."""
        both = {mv for mv, fl in self.flags.items() if fl.get('snatch') and fl.get('reflectable')}
        self.assertEqual(both, set())

    def test_setters_are_neither_snatchable_nor_reflectable(self):
        for move in BATCH_MOVES:
            self.assertFalse(self.flags[move].get('snatch'), move)
            self.assertFalse(self.flags[move].get('reflectable'), move)


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class BehaviourTests(unittest.TestCase):
    """The module's lane functions, one lane per case."""
    @classmethod
    def setUpClass(cls):
        import jax.numpy as j
        from gpu_engine import reflect_steal
        cls.j, cls.rs = j, reflect_steal
        cls.t = reflect_steal.from_metadata(metadata(MOVES))

    def mv(self, *names):
        return self.j.asarray([MOVES.index(n) for n in names], self.j.int32)

    def u32(self, *values):
        return self.j.asarray(values, self.j.uint32)

    def tf(self, *values):
        return self.j.asarray(values, bool)

    def lst(self, x):
        return np.asarray(x).tolist()

    # ------------------------------------------------------------------ use

    def test_use_sets_only_its_own_bit(self):
        """volatileStatus 'snatch' / 'magiccoat' (data/moves.ts:17118, :10708) on the user; other bits kept (4 is
        LEECH_SEED); other moves and lanes that do not execute change nothing."""
        out = self.rs.use(self.t, self.mv('snatch', 'magiccoat', 'snatch', 'swordsdance', 'toxic'),
                          self.u32(0, 4, 4, 0, 0), acts=self.tf(True, True, False, True, True))
        self.assertEqual(self.lst(out.volatile), [SNATCH_BIT, 4 | MAGIC_COAT_BIT, 4, 0, 0])
        self.assertEqual(self.lst(out.started), [True, True, False, False, False])
        self.assertEqual(self.lst(out.failed), [False] * 5)
        self.assertEqual(np.asarray(out.volatile).dtype, np.uint32)

    def test_use_with_the_volatile_present_fails(self):
        """addVolatile returns false when the volatile exists and has no onRestart (sim/pokemon.ts:2006-2007)."""
        out = self.rs.use(self.t, self.mv('snatch', 'magiccoat'), self.u32(SNATCH_BIT, SNATCH_BIT),
                          acts=self.tf(True, True))
        self.assertEqual(self.lst(out.started), [False, True])
        self.assertEqual(self.lst(out.failed), [True, False])
        self.assertEqual(self.lst(out.volatile), [SNATCH_BIT, SNATCH_BIT | MAGIC_COAT_BIT])

    # ------------------------------------------------------------------ steal (PrepareHit)

    def test_steal_takes_a_snatch_flag_move_and_consumes_the_volatile(self):
        """gen4/moves.ts:1241-1255: only flags.snatch moves; the holder's volatile is removed on the steal (:1244).
        Lane 0 steals Swords Dance; lane 1 Toxic (reflectable, not snatchable) is not stolen; lane 2 the holder has
        no Snatch; lane 3 the move never reached PrepareHit (the user was asleep); lane 4 the holder has fainted.
        MAGIC_COAT and LEECH_SEED on the holder are untouched."""
        held = SNATCH_BIT | 4
        out = self.rs.steal(self.t, self.mv('swordsdance', 'toxic', 'swordsdance', 'swordsdance', 'swordsdance'),
                            self.u32(held, held, MAGIC_COAT_BIT, held, held),
                            reaches_prepare_hit=self.tf(True, True, True, False, True),
                            holder_alive=self.tf(True, True, True, True, False))
        self.assertEqual(self.lst(out.stolen), [True, False, False, False, False])
        self.assertEqual(self.lst(out.holder_volatile), [4, held, MAGIC_COAT_BIT, held, held])

    def test_steal_happens_once(self):
        """After the steal the holder's volatile is gone, so a second snatchable move in the same turn (any later
        PrepareHit) is not stolen."""
        first = self.rs.steal(self.t, self.mv('swordsdance'), self.u32(SNATCH_BIT), reaches_prepare_hit=self.tf(True))
        second = self.rs.steal(self.t, self.mv('swordsdance'), first.holder_volatile, reaches_prepare_hit=self.tf(True))
        self.assertEqual((bool(first.stolen[0]), bool(second.stolen[0])), (True, False))

    def test_steal_ignores_the_setters_and_non_snatch_moves(self):
        out = self.rs.steal(self.t, self.mv('snatch', 'magiccoat', 'tickle', 'spikes', '_none'),
                            self.u32(*[SNATCH_BIT] * 5), reaches_prepare_hit=self.tf(*[True] * 5))
        self.assertFalse(np.asarray(out.stolen).any())
        self.assertEqual(self.lst(out.holder_volatile), [SNATCH_BIT] * 5)

    def test_pressure_charges_the_holders_snatch_slot(self):
        """gen4/moves.ts:1247-1252 + gen4/abilities.ts:377-380: the ORIGINAL user's Pressure takes one more PP from
        the holder's Snatch slot (sim/pokemon.ts:909-922: clamped at 0, no-op at 0 PP or without the slot).
        Lane 0: Snatch in slot 2 at 9 PP -> 8. Lane 1: no Pressure. Lane 2: at 0 stays 0. Lane 3: no Snatch slot
        (a called Snatch). Lane 4: not stolen."""
        s, sd = MOVES.index('snatch'), MOVES.index('swordsdance')
        moves = self.j.asarray([[sd, 1, s, 2], [s, 1, 2, 3], [1, s, 2, 3], [1, 2, 3, sd], [s, 1, 2, 3]], self.j.int32)
        pp = self.j.asarray([[30, 5, 9, 5], [10, 5, 5, 5], [5, 0, 5, 5], [5, 5, 5, 5], [10, 5, 5, 5]], self.j.int32)
        out = self.rs.steal_pressure_pp(self.t, moves, pp, stolen=self.tf(True, True, True, True, False),
                                        user_pressure=self.tf(True, False, True, True, True))
        self.assertEqual(self.lst(out), [[30, 5, 8, 5], [10, 5, 5, 5], [5, 0, 5, 5], [5, 5, 5, 5], [10, 5, 5, 5]])

    def test_pressure_without_snatch_in_the_vocabulary_is_a_no_op(self):
        t = self.rs.from_metadata(metadata(['_none', 'swordsdance']))
        out = self.rs.steal_pressure_pp(t, self.j.asarray([[0, 0, 0, 0]], self.j.int32),
                                        self.j.asarray([[0, 0, 0, 0]], self.j.int32),
                                        stolen=self.tf(True), user_pressure=self.tf(True))
        self.assertEqual(self.lst(out), [[0, 0, 0, 0]])

    # ------------------------------------------------------------------ bounce (TryHit)

    def test_bounce_reflects_a_reflectable_move_and_consumes_the_volatile(self):
        """gen4/moves.ts:815-822: flags.reflectable, not already bounced. Lane 0 Toxic and lane 1 Tickle bounce;
        lane 2 Gen 3 Taunt is not reflectable (gen3/moves.ts:624); lane 3 Swords Dance; lane 4 Toxic missed
        (TryHit follows the accuracy roll, gen3/scripts.ts:386-391); lane 5 the holder has no Magic Coat."""
        held = MAGIC_COAT_BIT | SNATCH_BIT
        out = self.rs.bounce(self.t, self.mv('toxic', 'tickle', 'taunt', 'swordsdance', 'toxic', 'toxic'),
                             self.u32(held, held, held, held, held, SNATCH_BIT),
                             reaches_try_hit=self.tf(True, True, True, True, False, True))
        self.assertEqual(self.lst(out.bounced), [True, True, False, False, False, False])
        self.assertEqual(self.lst(out.holder_volatile), [SNATCH_BIT, SNATCH_BIT, held, held, held, SNATCH_BIT])

    def test_a_bounced_move_cannot_bounce_again(self):
        """move.hasBounced (gen4/moves.ts:815): the copy used back at the original user is never reflected again,
        even into a Magic Coat holder."""
        out = self.rs.bounce(self.t, self.mv('toxic', 'toxic'), self.u32(MAGIC_COAT_BIT, MAGIC_COAT_BIT),
                             reaches_try_hit=self.tf(True, True), already_bounced=self.tf(True, False))
        self.assertEqual(self.lst(out.bounced), [False, True])
        self.assertEqual(self.lst(out.holder_volatile), [MAGIC_COAT_BIT, 0])

    def test_bounce_reflects_each_allAdjacentFoes_reflectable_move(self):
        """Growl, Leer, String Shot, Sweet Scent and Tail Whip are reflectable allAdjacentFoes moves: the spread branch
        calls tryMoveHit per target (data/mods/gen3/scripts.ts:232-252), so each reaches TryHit and Magic Coat's
        onTryHit (data/mods/gen4/moves.ts:814-823) bounces it. Their rows carry target 'allAdjacentFoes'; a helper that
        filtered on target 'normal' would leave these lanes unbounced. Each lane is one move into its own holder."""
        held = MAGIC_COAT_BIT | 4
        n = len(SPREAD_REFLECTABLE)
        reflectable = np.asarray(self.t.reflectable)
        for move in SPREAD_REFLECTABLE:
            self.assertTrue(bool(reflectable[MOVES.index(move)]), move)
        out = self.rs.bounce(self.t, self.mv(*SPREAD_REFLECTABLE), self.u32(*[held] * n),
                             reaches_try_hit=self.tf(*[True] * n))
        self.assertEqual(self.lst(out.bounced), [True] * n)
        self.assertEqual(self.lst(out.holder_volatile), [4] * n)
        # The bounced copies (hasBounced) do not bounce again.
        again = self.rs.bounce(self.t, self.mv(*SPREAD_REFLECTABLE), self.u32(*[MAGIC_COAT_BIT] * n),
                               reaches_try_hit=self.tf(*[True] * n), already_bounced=self.tf(*[True] * n))
        self.assertEqual(self.lst(again.bounced), [False] * n)

    def test_spread_reflectable_moves_are_not_stolen(self):
        """None of the five is snatchable, so an opposing Snatch holder leaves them for TryHit."""
        n = len(SPREAD_REFLECTABLE)
        out = self.rs.steal(self.t, self.mv(*SPREAD_REFLECTABLE), self.u32(*[SNATCH_BIT] * n),
                            reaches_prepare_hit=self.tf(*[True] * n))
        self.assertEqual(self.lst(out.stolen), [False] * n)

    def test_steal_takes_team_side_moves_and_psych_up(self):
        """Snatch steals any flags.snatch move at PrepareHit, not only self buffs (data/mods/gen4/moves.ts:1241-1255):
        Aromatherapy and Heal Bell (allyTeam), Light Screen, Mist, Reflect and Safeguard (allySide), Psych Up (normal,
        snatchable by gen4 :1061). Their rows carry those target kinds; the helper ignores them. The re-dispatch as the
        holder with fresh target selection (gen4 :1254 passes no target; data/mods/gen3/scripts.ts:151-154) is the
        wire batch's: this module has no target-selection helper."""
        names = (*TEAM_SIDE_SNATCHABLE, 'psychup')
        n = len(names)
        snatchable = np.asarray(self.t.snatchable)
        for move in names:
            self.assertTrue(bool(snatchable[MOVES.index(move)]), move)
        held = SNATCH_BIT | MAGIC_COAT_BIT
        out = self.rs.steal(self.t, self.mv(*names), self.u32(*[held] * n), reaches_prepare_hit=self.tf(*[True] * n))
        self.assertEqual(self.lst(out.stolen), [True] * n)
        self.assertEqual(self.lst(out.holder_volatile), [MAGIC_COAT_BIT] * n)
        # Not reflectable either: Magic Coat never bounces them.
        bo = self.rs.bounce(self.t, self.mv(*names), self.u32(*[MAGIC_COAT_BIT] * n),
                            reaches_try_hit=self.tf(*[True] * n))
        self.assertEqual(self.lst(bo.bounced), [False] * n)

    def test_table_ignores_the_target_kind(self):
        """from_metadata reads only flags: dropping every row's target, or setting every target to 'normal', yields
        the same table."""
        base = self.rs.from_metadata(metadata(MOVES))
        for targets in ({}, {mv: 'normal' for mv in MOVES[1:]}):
            other = self.rs.from_metadata(metadata(MOVES, targets=targets))
            for field in base._fields:
                self.assertTrue(np.array_equal(np.asarray(getattr(base, field)), np.asarray(getattr(other, field))),
                                field)

    def test_bounce_takes_no_immunity_input(self):
        """TryHit (Magic Coat) precedes the natural-immunity return (gen3/scripts.ts:391-401): the function has no
        immunity argument, so the wire batch cannot gate the bounce on it."""
        import inspect
        params = set(inspect.signature(self.rs.bounce).parameters)
        self.assertEqual(params, {'table', 'move', 'holder_volatile', 'reaches_try_hit', 'already_bounced'})

    # ------------------------------------------------------------------ turn end

    def test_clear_turn_end_clears_only_the_two_bits_on_ordinary_turns(self):
        """duration 1 ends at the turn's residual (sim/battle.ts:530-537); every other bit is kept."""
        v = np.zeros((2, 2, 6), np.uint32)
        v[:, 0, 0] = SNATCH_BIT | 1 | 4
        v[:, 1, 3] = MAGIC_COAT_BIT | (1 << 22)
        out = np.asarray(self.rs.clear_turn_end(self.j.asarray(v), ordinary=self.tf(True, False)))
        self.assertEqual(out.dtype, np.uint32)
        self.assertEqual(int(out[0, 0, 0]), 1 | 4)
        self.assertEqual(int(out[0, 1, 3]), 1 << 22)
        self.assertTrue((out[1] == v[1]).all())
        self.assertEqual(int((out[0] & np.uint32(SNATCH_BIT | MAGIC_COAT_BIT)).sum()), 0)

    def test_clear_turn_end_on_a_lane_vector(self):
        out = self.rs.clear_turn_end(self.u32(SNATCH_BIT | MAGIC_COAT_BIT, SNATCH_BIT), ordinary=self.tf(True, False))
        self.assertEqual(self.lst(out), [0, SNATCH_BIT])

    # ------------------------------------------------------------------ one turn, end to end

    def test_turn_sequence(self):
        """Lane 0: A uses Snatch (priority 4), then B's Swords Dance is stolen. Lane 1: A uses Magic Coat, then B's
        Toxic is bounced. Lane 2: A uses Snatch, B uses Toxic (not snatchable): nothing happens and A keeps the bit
        until the end of the turn clears it."""
        a = self.rs.use(self.t, self.mv('snatch', 'magiccoat', 'snatch'), self.u32(0, 0, 0),
                        acts=self.tf(True, True, True))
        b_moves = self.mv('swordsdance', 'toxic', 'toxic')
        st = self.rs.steal(self.t, b_moves, a.volatile, reaches_prepare_hit=self.tf(True, True, True))
        bo = self.rs.bounce(self.t, b_moves, st.holder_volatile, reaches_try_hit=~st.stolen)
        self.assertEqual(self.lst(st.stolen), [True, False, False])
        self.assertEqual(self.lst(bo.bounced), [False, True, False])
        self.assertEqual(self.lst(bo.holder_volatile), [0, 0, SNATCH_BIT])
        end = self.rs.clear_turn_end(bo.holder_volatile, ordinary=self.tf(True, True, True))
        self.assertEqual(self.lst(end), [0, 0, 0])

    def test_jit_and_batched_shapes(self):
        import jax
        fn = jax.jit(lambda mv, v, r: self.rs.steal(self.t, mv, v, reaches_prepare_hit=r))
        out = fn(self.mv('swordsdance', 'toxic'), self.u32(SNATCH_BIT, SNATCH_BIT), self.tf(True, True))
        self.assertEqual(self.lst(out.stolen), [True, False])
        self.assertEqual(out.holder_volatile.shape, (2,))
        fb = jax.jit(lambda mv, v, r: self.rs.bounce(self.t, mv, v, reaches_try_hit=r))
        out = fb(self.mv('tickle', 'taunt'), self.u32(MAGIC_COAT_BIT, MAGIC_COAT_BIT), self.tf(True, True))
        self.assertEqual(self.lst(out.bounced), [True, False])


if __name__ == '__main__':
    unittest.main()
