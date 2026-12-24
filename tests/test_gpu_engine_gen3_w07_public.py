"""Gen 3 batch W07 (M04, task item 6): the 'defender-semi-invulnerable' refusal in the device set-posterior producers.

The host refuses a damage strike on a defender holding a semi-invulnerable charge (src/pokezero/set_posterior.py
SEMI_INVULNERABLE = fly, dig, dive, bounce, on a 'prepare:<move>' effect of the defender, cleared by its next non-[still]
move line): a hit that reaches it (Gust / Twister through Fly or Bounce, Earthquake / Magnitude through Dig, Surf /
Whirlpool through Dive) is doubled, which the strike law does not model.

Producers: device_set_posterior.in_tree (Narrowing A, its own `pre` bits) and engine_device_law.strike (law 3: `common`,
shared by D7's pre_in and D8's pre_out). device_set_posterior_out.strike_out is a kernel, not a producer: it reads no
state and takes D8's precondition from engine_device_law.strike (its only caller). Both producers read the defender's
REAL charge_move leaf (device_set_posterior.defender_semi_invulnerable, PosteriorTables.semi_invulnerable_charge from
assemble), the code CODE['defender-semi-invulnerable'] = 13, after ability-overridden (12) and before unvalidated:screen
(16).

Harness: tests/test_gpu_engine_gen3_w04_posterior.py (authored source species, two variants; real BattleState lanes from
the W04 step harness) with Fly, Bounce, Dig, Dive and Skull Bash appended to its vocabulary.
"""
import sys
import unittest
from pathlib import Path
from typing import NamedTuple

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import test_gpu_engine_gen3_w04 as w04  # noqa: E402
import test_gpu_engine_gen3_w04_posterior as w04p  # noqa: E402
import test_gpu_engine_gen3_w06_public as w06p  # noqa: E402
import test_gpu_engine_gen3_w07 as w07  # noqa: E402
from test_gpu_engine_gen3_w04 import HAS_JAX, NORMAL, SPLASH, TACKLE, SURF, counters, merge  # noqa: E402

SEMI = 'defender-semi-invulnerable'
SCREEN = 'unvalidated:screen'
BASE = len(w04p.metadata()['vocabulary']['moves'])
APPENDED = ('fly', 'bounce', 'dig', 'dive', 'skullbash')
FLY, BOUNCE, DIG, DIVE, SKULLBASH = range(BASE, BASE + len(APPENDED))
FLYING, GROUND, WATER = (w04.TYPES.index(t) for t in ('flying', 'ground', 'water'))


def metadata():
    """tests/test_gpu_engine_gen3_w04_posterior.py's metadata with the five charge moves appended (no row target: the
    table build reads the committed census)."""
    meta = w04p.metadata()
    rows = [('fly', 70, FLYING, 'Physical'), ('bounce', 85, FLYING, 'Physical'), ('dig', 60, GROUND, 'Physical'),
            ('dive', 60, WATER, 'Special'), ('skullbash', 100, NORMAL, 'Physical')]
    meta['vocabulary'] = dict(meta['vocabulary'], moves=list(meta['vocabulary']['moves']) + [r[0] for r in rows])
    meta['moves'] = list(meta['moves']) + [dict(id=n, base_power=p, type=t, source_type=w04.TYPES[t].title(),
        category=c, pp=10, accuracy=100, priority=0, flags={'charge': 1, 'protect': 1, 'mirror': 1}) for n, p, t, c in rows]
    return meta


def holding(move, side):
    return {'charge_move': [((side, 0), move)], 'charge_counter': [((side, 0), 1)]}


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class Harness(w04p.Harness):

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        from gpu_engine import transition
        cls.meta = metadata()
        cls.table = transition.tables_from_metadata(cls.meta)
        cls.posterior = w04p.posterior_tables(cls.meta)
        cls.belief = w04p.belief(cls.posterior)
        cls.law = w04p.law_tables(cls.posterior)


# (attacking side, move, edits on ABSOLUTE sides, expected reason in both producers and both law directions)
DIRECT = [
    (0, TACKLE, holding(FLY, 1), SEMI),             # 0 the defender holds Fly
    (0, TACKLE, holding(BOUNCE, 1), SEMI),          # 1 Bounce
    (0, SURF, holding(DIG, 1), SEMI),               # 2 Dig
    (0, SURF, holding(DIVE, 1), SEMI),              # 3 Dive
    (1, TACKLE, holding(FLY, 0), SEMI),             # 4 the other observer direction
    (0, TACKLE, holding(SKULLBASH, 1), ''),         # 5 control: a charge that is not semi-invulnerable
    (0, TACKLE, holding(FLY, 0), ''),               # 6 control: the ATTACKER holds the charge
    (0, TACKLE, {}, ''),                            # 7 control: no charge
    (1, SURF, holding(DIG, 1), ''),                 # 8 control: side 1 attacks holding its own Dig
    (0, TACKLE, merge(holding(FLY, 1), counters(reflect=(1, 3))), SEMI),   # 9 before the screen code
]


class DirectRefusalTests(Harness, unittest.TestCase):

    def batch(self):
        state = self.build([(SPLASH, edits) for _, _, edits, _ in DIRECT])
        sides = [side for side, _, _, _ in DIRECT]
        moves = [move for _, move, _, _ in DIRECT]
        crit = [False] * len(DIRECT)
        dealt = [self.dealt(move, screened=bool(edits.get('reflect_counter'))) for _, move, edits, _ in DIRECT]
        return state, sides, moves, crit, dealt, [want for *_, want in DIRECT]

    def test_the_table_row_and_the_code(self):
        from gpu_engine import device_set_posterior as dsp
        row = np.asarray(self.posterior.semi_invulnerable_charge).tolist()
        names = self.meta['vocabulary']['moves']
        self.assertEqual(row, [n in ('fly', 'bounce', 'dig', 'dive') for n in names])
        self.assertEqual(dsp.SEMI_INVULNERABLE_CHARGES, frozenset({'fly', 'bounce', 'dig', 'dive'}))
        self.assertEqual(dsp.CODE[SEMI], 13)
        self.assertLess(dsp.CODE['ability-overridden'], dsp.CODE[SEMI])
        self.assertLess(dsp.CODE[SEMI], dsp.CODE[SCREEN])
        # Parity with the host's class (importable without JAX-side state).
        from pokezero import set_posterior
        self.assertEqual(set(set_posterior.SEMI_INVULNERABLE), set(dsp.SEMI_INVULNERABLE_CHARGES))

    def test_the_binding_covers_the_new_row(self):
        """assemble binds semi_invulnerable_charge: renaming the four semi-invulnerable charges (every other array keeps
        its value: power, type, category, class and move key are positional) changes only that row, and the binding."""
        meta = metadata()
        renamed = {'fly': 'zzfly', 'bounce': 'zzbounce', 'dig': 'zzdig', 'dive': 'zzdive'}
        meta['vocabulary'] = dict(meta['vocabulary'], moves=[renamed.get(n, n) for n in meta['vocabulary']['moves']])
        meta['moves'] = [row if row is None else dict(row, id=renamed.get(row['id'], row['id'])) for row in meta['moves']]
        other = w04p.posterior_tables(meta)
        self.assertFalse(np.asarray(other.semi_invulnerable_charge).any())
        for field in ('power', 'type', 'physical', 'damaging', 'move_class', 'move_key'):
            np.testing.assert_array_equal(np.asarray(getattr(other, field)), np.asarray(getattr(self.posterior, field)))
        self.assertNotEqual(np.asarray(other.binding).tolist(), np.asarray(self.posterior.binding).tolist())

    def test_narrowing_a_refuses_a_semi_invulnerable_defender(self):
        state, sides, moves, crit, dealt, expected = self.batch()
        trackers, reduced = self.narrowing(state, sides, moves, crit=crit, dealt=dealt)
        self.assertEqual(self.names(reduced.reason), expected)
        fit = np.asarray(reduced.fit)
        for lane, want in enumerate(expected):
            with self.subTest(lane=lane):
                if want == SEMI:
                    self.assertEqual(w04p.variants(fit[lane]), [])
                else:
                    self.assertEqual(w04p.variants(fit[lane]), [0])

    def test_law3_d7_and_d8_refuse_in_both_observer_directions(self):
        state, sides, moves, crit, dealt, expected = self.batch()
        _, _, verdict = self.law3(state, sides, moves, crit=crit, dealt=dealt)
        self.assertEqual(self.names(verdict.incoming.reason), expected)
        self.assertEqual(self.names(verdict.outgoing.reason), expected)
        for direction in (verdict.incoming, verdict.outgoing):
            admitted = np.asarray(direction.admitted)
            for lane, want in enumerate(expected):
                with self.subTest(lane=lane):
                    self.assertEqual(bool(admitted[lane]), want == '')

    def test_precedence_after_ability_overridden(self):
        """A Trace-style override (ability != base_ability) on the defender names ability-overridden first, as the
        existing order does; the semi-invulnerable code then precedes the screen."""
        edits = merge(holding(FLY, 1), {'ability': [((1, 0), 1)]})
        state = self.build([(SPLASH, edits)])
        dealt = [self.dealt(TACKLE)]
        _, reduced = self.narrowing(state, [0], [TACKLE], crit=[False], dealt=dealt)
        self.assertEqual(self.names(reduced.reason), ['ability-overridden'])
        _, _, verdict = self.law3(state, [0], [TACKLE], crit=[False], dealt=dealt)
        self.assertEqual(self.names(verdict.incoming.reason), ['ability-overridden'])


class LayoutTests(Harness, unittest.TestCase):

    def test_layouts(self):
        import jax.numpy as j
        from gpu_engine import device_set_posterior as dsp
        r = j.arange(2)
        state = self.build([(SPLASH, holding(DIG, 1)), (SPLASH, {})])
        self.assertEqual(np.asarray(dsp.defender_semi_invulnerable(self.posterior, state, r, j.asarray([1, 1]))).tolist(),
                         [True, False])

        class Legacy(NamedTuple):      # the authored narrowing fixtures' minimal state: no screen, no charge leaf
            active: object
        legacy = Legacy(j.zeros((2, 2), j.int32))
        self.assertEqual(np.asarray(dsp.defender_semi_invulnerable(self.posterior, legacy, r, j.asarray([1, 1]))).tolist(),
                         [False, False])

        class Partial(NamedTuple):     # screen leaves without the charge leaf: not the declared legacy layout
            active: object
            reflect_counter: object
            light_screen_counter: object
        partial = Partial(j.zeros((2, 2), j.int32), j.zeros((2, 2), j.int32), j.zeros((2, 2), j.int32))
        with self.assertRaisesRegex(ValueError, 'not the declared legacy layout'):
            dsp.defender_semi_invulnerable(self.posterior, partial, r, j.asarray([1, 1]))
        with self.assertRaisesRegex(ValueError, 'semi_invulnerable_charge is absent'):
            dsp.defender_semi_invulnerable(self.posterior._replace(semi_invulnerable_charge=None), state, r,
                                           j.asarray([1, 1]))


def _hook_state(b):
    """tests/test_gpu_engine_device_public_hooks.py's fixture state (level 80, 200/200 HP, species 1-12)."""
    import jax.numpy as j
    from gpu_engine.state import empty_state
    s = empty_state(b);shape = (b, 2, 6)
    return s._replace(species=j.broadcast_to(j.arange(1, 13, dtype=j.int32).reshape(1, 2, 6), shape),
                      level=j.full(shape, 80, j.int32), gender=j.ones(shape, j.int32), hp=j.full(shape, 200, j.int32),
                      max_hp=j.full(shape, 200, j.int32), done=j.zeros(b, bool))


def _hook_tables():
    """The same file's belief-table fixture (10 engine moves), as tests/test_gpu_engine_gen3_w13_public.py copies it."""
    import jax.numpy as j
    from types import SimpleNamespace as NS
    pool = j.full((20, 2), j.uint32(15));m = j.broadcast_to(pool[:, None], (20, 10, 2));a = m;i = m
    m = m.at[:, 2].set(j.uint32(3));a = a.at[:, 3].set(j.uint32(5));i = i.at[:, 4].set(j.uint32(9))
    return NS(species_initial_mask=pool, move_mask=m, ability_mask=a, item_mask=i,
              species_types=j.tile(j.array([[1, 2]], j.int32), (20, 1)),
              public_move=j.arange(10, dtype=j.int32).at[8].set(2),
              source_move_evidence=j.ones(10, bool).at[0].set(False).at[9].set(False))


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class PublicChargeVolatileTests(unittest.TestCase):
    """engine_device_public_hooks.public_move_state's 'solarbeam' public volatile (B2's prepare record of Solar Beam's
    -prepare; the host records none for the seven W07 members, src/pokezero/showdown.py _CHARGE_MOVE_VOLATILES) is set
    only by a charge that is not a W07 member when the step passes TwoTurnTable.charge (`w07_charge`). Without the mask
    the earlier reading stands (any charge_move > 0). Fixture ids: 7 stands for Solar Beam (not a member), 5 for a
    member."""
    SOLAR, MEMBER = 7, 5

    def charged(self, s, ids):
        import jax.numpy as j
        return s._replace(charge_move=s.charge_move.at[:, 0, 0].set(j.asarray(ids, j.int32)),
                          charge_counter=s.charge_counter.at[:, 0, 0].set(j.asarray([1 if i else 0 for i in ids], j.int32)))

    def bag(self, c, s):
        from gpu_engine import engine_device_public_hooks as h
        slot = np.asarray(c.trackers.physical_to_public)[:, 0, 0]
        return np.asarray(c.trackers.public_volatiles)[np.arange(len(slot)), 0, slot, h.VOLATILE_NAMES.index('solarbeam')]

    def test_a_member_charge_is_not_the_solarbeam_volatile(self):
        import jax.numpy as j
        from gpu_engine import engine_device_public_hooks as h
        s = _hook_state(3);yes = j.ones(3, bool)
        mask = j.zeros(10, bool).at[self.MEMBER].set(True)
        after = self.charged(s, [self.SOLAR, self.MEMBER, 0])
        gated = h.public_move_state(h.initialize(s, _hook_tables()), s, after, 0, j.zeros(3, j.int32), yes,
                                    w07_charge=mask)
        self.assertEqual(self.bag(gated, after).tolist(), [True, False, False])
        # Control: no mask (a table without W07 members) keeps the earlier reading, where any charge counts.
        plain = h.public_move_state(h.initialize(s, _hook_tables()), s, after, 0, j.zeros(3, j.int32), yes)
        self.assertEqual(self.bag(plain, after).tolist(), [True, True, False])

    def test_a_member_release_leaves_a_solar_beam_entry_alone_and_solar_beam_release_clears(self):
        import jax.numpy as j
        from gpu_engine import engine_device_public_hooks as h
        s = _hook_state(2);yes = j.ones(2, bool)
        mask = j.zeros(10, bool).at[self.MEMBER].set(True)
        c = h.initialize(s, _hook_tables())
        c = h.volatile(c, s, 0, 'solarbeam', yes, yes)       # a public Solar Beam entry already present
        before = self.charged(s, [self.SOLAR, self.MEMBER])
        released = self.charged(s, [0, 0])
        c = h.public_move_state(c, before, released, 0, j.zeros(2, j.int32), yes, w07_charge=mask)
        # Lane 0: Solar Beam's release ends the entry. Lane 1: a member's release is no change of the entry.
        self.assertEqual(self.bag(c, released).tolist(), [False, True])

    def test_the_step_passes_the_two_turn_charge_column(self):
        import ast
        source = (HERE.parent / 'gpu_engine' / 'transition.py').read_text(encoding='utf-8')
        calls = [n for n in ast.walk(ast.parse(source)) if isinstance(n, ast.Call)
                 and getattr(n.func, 'attr', None) == 'public_move_state']
        self.assertEqual(len(calls), 1)
        kw = {k.arg: ast.unparse(k.value) for k in calls[0].keywords}
        self.assertEqual(kw.get('w07_charge'), 'None if table.two_turn is None else table.two_turn.charge')


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class ChargeRequestTests(unittest.TestCase):
    """The device encoder's request for a held charge ALONE (no M03 lock): one row in action 0 naming the charge's move,
    dispatched to its physical slot, equal to the original writer's. The harness is W06's LockedRequestTests (its fixture's
    active knows Surf 1 and Body Slam 2; either stands in for the charge: the encoder reads the leaf, not the name)."""
    state, encode, check = (w06p.LockedRequestTests.state, w06p.LockedRequestTests.encode, w06p.LockedRequestTests.check)
    setUpClass = classmethod(w06p.LockedRequestTests.setUpClass.__func__)

    def test_a_charge_in_a_nonzero_physical_slot(self):
        self.check(self.state(charge=(2, 1)), 'bodyslam', 'Body Slam', 1)

    def test_a_charge_without_pp_is_not_struggle(self):
        """The charge turn may have spent the last PP; the release is still offered."""
        for pp in ([12, 0, 0, 0], [0, 0, 0, 0]):
            with self.subTest(pp=pp):
                self.check(self.state(charge=(2, 1), pp=pp), 'bodyslam', 'Body Slam', 1)

    def test_a_transferred_charge_is_named_and_never_the_slot_0_move(self):
        for pp in ([12, 0, 0, 0], [0, 0, 0, 0]):
            with self.subTest(pp=pp):
                self.check(self.state(charge=(2, 1), moves=[1, 0, 0, 0], pp=pp), 'bodyslam', 'Body Slam', 0)


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class ReleaseContinuationStepTests(w07.Harness, unittest.TestCase):
    """A two-turn release is |move|...|[from] lockedmove: hooks.move(locked_continuation=charge_locked | ..) through the
    real step, for the seven W07 members and Solar Beam."""

    def test_a_release_publishes_no_selection(self):
        """Lanes 0-7: a transferred charge its holder (all Splash) does not know: the release hits, and reveals no move,
        charges no public PP and writes no last move. Lanes 8-15 (controls): the holder selects the move itself; the charge
        turn reveals it once and charges one PP, and the release a turn later changes neither."""
        import jax
        import jax.numpy as j
        ids = [w07.MOVES.index(name) for name in (*w07.MEMBERS, 'solarbeam')]
        n = len(ids)
        held = lambda move: merge(w07.charging(move), {'charge_stamp': [((0, 0), 1)], 'lock_clock': [((0, 0), 1)]})
        state = self.build([(w07.SPLASH, held(move)) for move in ids] + [(move, {}) for move in ids])
        chance, actions = self.chances(2 * n), j.zeros((2 * n, 2), j.int32)
        with jax.disable_jit():
            init = self.t.initialize_with_public(state, self.table)
            one = self.t.step_with_public(init.state, actions, self.table, init.trackers, chance_inputs=chance)
            two = self.t.step_with_public(one.step.state, actions, self.table, one.trackers, chance_inputs=chance)
        for out in (one, two):
            self.assertFalse(bool(np.asarray(out.step.invalid_actions).any()))
        shown = lambda out: np.asarray(out.trackers.observed_moves)[:, 0, 0].tolist()
        paid = lambda out: np.asarray(out.trackers.pp_used)[:, 0, 0].tolist()
        last = lambda trackers: np.asarray(trackers.last_moves)[:, 0, 0].tolist()
        # Step 1: lanes 0-7 release, lanes 8-15 charge.
        self.assertEqual(self.at(one.step.state, 'charge_move', 0).tolist(), [0] * n + ids)
        foe = self.at(one.step.state, 'hp', 1)
        self.assertTrue((foe[:n] < 320).all());self.assertEqual(foe[n:].tolist(), [320] * n)
        self.assertEqual(shown(one), [[0] * 4] * n + [[move, 0, 0, 0] for move in ids])
        self.assertEqual(paid(one), [[0] * 4] * n + [[1, 0, 0, 0]] * n)
        self.assertEqual(last(one.trackers), last(init.trackers)[:n] + ids)
        # Step 2: lanes 8-15 release their own charge.
        self.assertEqual(self.at(two.step.state, 'charge_move', 0)[n:].tolist(), [0] * n)
        self.assertTrue((self.at(two.step.state, 'hp', 1)[n:] < 320).all())
        self.assertEqual(shown(two)[n:], shown(one)[n:])
        self.assertEqual(paid(two)[n:], paid(one)[n:])
        self.assertEqual(last(two.trackers)[n:], ids)


class HypotheticalWorldRefusalTests(unittest.TestCase):
    """The hypothetical-world mappers never invent wave 6's hidden state: a two-turn charge on a non-initial root, or an
    unknown nature in a battle holding an I2 berry (W19), refuses by name."""

    def test_the_two_mappers_name_the_same_moves_and_berries(self):
        from gpu_engine import v5_hypothetical_state as hyp
        self.assertEqual(hyp.TWO_TURN_MOVES, frozenset(w07.MEMBERS))
        source = (HERE.parent / 'gpu_engine' / 'device_public_world_state.py').read_text(encoding='utf-8')
        for message in ('public two-turn charge state not materialized', 'public I2 berry nature not materialized'):
            self.assertIn(message, source)
        for name in sorted(hyp.TWO_TURN_MOVES | hyp.I2_BERRIES):
            self.assertIn(f"'{name}'", source)

    @staticmethod
    def spec(moves, *, item='none', natures=('', '')):
        """Side one's bench member holds `moves` and `item`; `natures` are side one's two members', side two's is Hardy."""
        from pokezero.engine_world import BattleSpec, MoveSpec, PokemonSpec, SideSpec

        def mon(species, names, item, nature):
            return PokemonSpec(id=species, level=100, types=('normal',), hp=320, maxhp=320, attack=200, defense=200,
                               special_attack=200, special_defense=200, speed=200,
                               moves=tuple(MoveSpec(id=m, pp=10, disabled=False) for m in names), status='none',
                               ability='none', item=item, gender='M', base_types=('normal',), nature=nature)
        return BattleSpec(side_one=SideSpec(active_index=0, pokemon=(mon('a', ('tackle',), 'none', natures[0]),
                                                                     mon('b', moves, item, natures[1]))),
                          side_two=SideSpec(active_index=0, pokemon=(mon('a', ('splash',), 'none', 'hardy'),)))

    @unittest.skipUnless(HAS_JAX, 'requires JAX')
    def test_a_noninitial_root_with_a_two_turn_move_refuses(self):
        from gpu_engine.v5_hypothetical_state import map_spec
        kw = dict(metadata=w07.metadata(), seed=1, happiness=((255, 255), (255,)))
        for name in (*w07.MEMBERS, 'tackle'):
            with self.subTest(move=name):
                initial = map_spec(self.spec((name,)), turn=1, active_turns=(0, 0), **kw)
                self.assertNotIn('two-turn-charge-state-unavailable', initial.refusals)
                later = map_spec(self.spec((name,)), turn=2, active_turns=(1, 1), **kw)
                self.assertEqual('two-turn-charge-state-unavailable' in later.refusals, name != 'tackle')
                if name != 'tackle':
                    self.assertIsNone(later.state)

    @unittest.skipUnless(HAS_JAX, 'requires JAX')
    def test_an_i2_berry_needs_every_members_known_nature(self):
        """Any member can receive the berry (Trick), so one unknown nature anywhere refuses, on an initial root too."""
        from gpu_engine.v5_hypothetical_state import map_spec
        meta = w07.metadata()
        meta['vocabulary'] = dict(meta['vocabulary'], items=['_none', 'leftovers', 'sitrusberry'],
                                  natures=['_none', 'hardy', 'modest'])
        run = lambda spec, metadata=meta: map_spec(spec, metadata=metadata, seed=1, turn=1, active_turns=(0, 0),
                                                   happiness=((255, 255), (255,)))
        no_vocabulary = dict(meta, vocabulary={k: v for k, v in meta['vocabulary'].items() if k != 'natures'})
        for label, out, refused in (
                ('known', run(self.spec(('tackle',), item='sitrusberry', natures=('hardy', 'modest'))), False),
                ('holder unknown', run(self.spec(('tackle',), item='sitrusberry', natures=('hardy', ''))), True),
                ('other member unknown', run(self.spec(('tackle',), item='sitrusberry', natures=('', 'modest'))), True),
                ('no nature vocabulary', run(self.spec(('tackle',), item='sitrusberry', natures=('hardy', 'modest')),
                                             no_vocabulary), True),
                ('no I2 berry', run(self.spec(('tackle',), item='leftovers')), False)):
            with self.subTest(label):
                self.assertEqual('i2-nature-unavailable' in out.refusals, refused)
                if refused:
                    self.assertIsNone(out.state)


if __name__ == '__main__':
    unittest.main()
