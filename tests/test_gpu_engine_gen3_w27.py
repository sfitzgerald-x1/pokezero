"""Gen 3 batch W27 (M15: Snatch and Magic Coat; G9: the bounced copy's accuracy) through the real step and both planners.

Stolen moves exercise W16 Try gates, W26 setters, W14 Charge, W18 Focus Energy and W12 action counts.
Metronome and Assist remain W25 controls.

Binding rulings: docs/gen3/WIRE-RULINGS.md "M15" (R1-R6), X1, X7 (5.1 Snatch at PrepareHit, 5.2 the original's Try gates,
8.2 Magic Coat at TryHit priority 2), X11 (the accuracy pipeline), X12 / X13 (an appended stream and its saved copy).

Engine changes under test:
- gpu_engine/transition.py: MoveTable.reflect_steal (reflect_steal.ReflectStealTable, appended, default None);
  ChanceInputs.bounce_accuracy [B,2] int32 (bound 100, salt 4582575) after conversion_type; the Snatch block at X7 5.1 (after
  TryMove, before the Focus Punch / Counter gates and the marked X7 5.2 Try-gate position); the Magic Coat block right after
  the original's accuracy and Protect, before Wonder Guard / Soundproof / the absorbers / the immunity report / Substitute;
  the bounced copy's complete accuracy pipeline (_accuracy_hit) reading bounce_accuracy[holder]; the setter bits; the
  turn-end / faint clear; the saved copy (state.bounce_accuracy_draws).
- gpu_engine/chance_consumers.py, gpu_engine/phase_d_chance.py: the redirected-move closure and bounce_accuracy.{h}.

Simulator (Showdown 24c80eef): data/moves.ts magiccoat :10698 (priority 4, volatileStatus magiccoat, condition onTryHit
priority 2), snatch :17108 (priority 4, volatileStatus snatch, condition onAnyPrepareHit); the Gen 3 / Gen 4 views
data/mods/gen4/moves.ts magiccoat :814-823 (useMove of a hasBounced copy at the original user).
"""
import json
import os
import subprocess
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import test_gpu_engine_gen3_w13 as w13  # noqa: E402
from test_gpu_engine_gen3_w13 import (  # noqa: E402
    HAS_JAX, NORMAL, PSYCHIC, DARK, TYPES, merge, FOE, ABILITY, has)

POISON, ELECTRIC, GROUND = (TYPES.index(t) for t in ('poison', 'electric', 'ground'))
BATCH_MOVES = ('snatch', 'magiccoat')
SIDE_SETTERS = {'reflect': 'reflect_counter', 'lightscreen': 'light_screen_counter',
                'mist': 'mist_counter', 'safeguard': 'safeguard_counter'}
MOVES = [*w13.TRANSITION_MOVES, 'snatch', 'magiccoat', 'swordsdance', 'toxic', 'thunderwave']
SNATCH, MAGICCOAT, SWORDSDANCE, TOXIC, THUNDERWAVE = (MOVES.index(m) for m in MOVES[-5:])
SPLASH, TACKLE = w13.SPLASH, w13.TACKLE
ABILITIES = [*w13.T_ABILITIES, 'pressure']
PRESSURE = ABILITIES.index('pressure')
# reflect_steal.SNATCH / MAGIC_COAT (gpu_engine/reflect_steal.py:101-102), restated.
SNATCH_BIT, MAGIC_COAT_BIT = 1 << 23, 1 << 24
FASTER_FOE = {'stats': [((1, 0, 5), 400)]}          # side 1 (Speed 400) faster than side 0 (Speed 301)


def transition_metadata():
    """W13's metadata plus the two members, Swords Dance (snatchable), Toxic and Thunder Wave (reflectable, numeric
    accuracy) and the Pressure ability, appended so every earlier id is unchanged. Flags are the Gen 3 view's
    (tests/test_gpu_engine_gen3_reflect_steal.py FLAGS)."""
    meta = w13.transition_metadata()
    meta['vocabulary'] = dict(meta['vocabulary'], moves=MOVES, abilities=ABILITIES)

    def row(name, typ, accuracy, flags, priority=0, pp=10):
        return dict(id=name, base_power=0, type=typ, source_type=TYPES[typ].title(), category='Status', pp=pp,
                    accuracy=accuracy, priority=priority, flags=flags)
    meta['moves'] = [*meta['moves'],
                     row('snatch', DARK, True, {'bypasssub': 1, 'noassist': 1, 'failcopycat': 1}, priority=4),
                     row('magiccoat', PSYCHIC, True, {'metronome': 1}, priority=4, pp=15),
                     row('swordsdance', NORMAL, True, {'snatch': 1, 'dance': 1, 'metronome': 1}, pp=30),
                     row('toxic', POISON, 85, {'protect': 1, 'reflectable': 1, 'mirror': 1, 'metronome': 1}),
                     row('thunderwave', ELECTRIC, 100, {'protect': 1, 'reflectable': 1, 'mirror': 1, 'metronome': 1},
                         pp=20)]
    return meta


def fragment_doc():
    return json.loads((ROOT / 'gpu_engine' / 'ported' / 'm15.json').read_text(encoding='utf-8'))


class FragmentTests(unittest.TestCase):
    """gpu_engine/ported/m15.json (batch W27; X24 literal delta), no JAX."""
    def test_members_sources_and_no_retires(self):
        doc = fragment_doc()
        self.assertEqual(doc['schema'], 'pokezero.ported.fragment.v1')
        self.assertEqual(doc['batch'], 'W27')
        self.assertEqual({e['id']: (e['family'], e['source'], e['test']) for e in doc['moves']},
                         {'snatch': ('single', 'data/moves.ts:17108', 'tests/test_gpu_engine_gen3_w27.py'),
                          'magiccoat': ('single', 'data/moves.ts:10698', 'tests/test_gpu_engine_gen3_w27.py')})
        self.assertEqual((doc['abilities'], doc['items'], doc['conditional'], doc['retires']), ([], [], [], []))
        for caller in ('metronome', 'mirrormove', 'assist', 'sleeptalk'):
            self.assertNotIn(caller, {e['id'] for e in doc['moves']})

    def test_w04_keeps_only_the_caller_operands(self):
        m05 = json.loads((ROOT / 'gpu_engine' / 'ported' / 'm05.json').read_text(encoding='utf-8'))
        self.assertEqual({c['id']: c['invalid_with'] for c in m05['conditional']},
                         {move: {'moves': ['metronome', 'sleeptalk']} for move in SIDE_SETTERS})

    def test_side_setter_pools_admit_both_interceptors(self):
        from gpu_engine import ported
        from test_gpu_engine_ported_refusal import Pool
        plist = ported.load()
        pool = Pool(plist)
        for setter in SIDE_SETTERS:
            for interceptor in BATCH_MOVES:
                with self.subTest(setter=setter, interceptor=interceptor):
                    members = [pool.member(0, 0, moves=(setter,)), pool.member(1, 0, moves=(interceptor,))]
                    self.assertEqual(ported.unported(members, pool.vocabulary, ported=plist, require_complete=True), ())


class ShowdownDurationTests(unittest.TestCase):
    def test_reflected_primary_durations_use_the_original_actor(self):
        from _showdown_root import engine_showdown_root
        script = r"""
const path = require('node:path');
const {Battle} = require(path.join(process.argv[1], 'dist/sim/battle.js'));
const {PRNG} = require(path.join(process.argv[1], 'dist/sim/prng.js'));
const hooks = require('./gpu_engine/chance_hooks.cjs');
let tape = null, events = [];
hooks.install(Battle, PRNG, () => tape, e => events.push(e), () => null,
              path.join(process.argv[1], 'dist/sim/pokemon.js'));
const results = [];
for (const move of ['sleeppowder', 'confuseray']) for (const actor of [0, 1]) {
  const b = new Battle({formatid: 'gen3customgame', seed: [1, 2, 3, 4]});
  for (const seat of [0, 1]) {
    const name = 'p' + (seat + 1);
    b.setPlayer(name, {name, team: [{species: seat ? 'Snorlax' : 'Hariyama', ability: 'Thick Fat',
                                    gender: 'M', moves: [seat === actor ? move : 'magiccoat']}]});
  }
  events = [];
  const draws = [Array(12).fill(0), Array(12).fill(0)];
  draws[1][7] = 3;
  tape = {schema: hooks.TAPE_V1, nonce: move + actor, draws, secondary: [99, 99],
          sleep_talk: [0, 0], bounce_accuracy: [0, 0]};
  try { b.makeChoices('move 1', 'move 1'); } finally { tape = null; }
  const times = b.sides.map(({active: [p]}) => move === 'sleeppowder' ?
    (p.status === 'slp' ? p.statusState.time : 0) : (p.volatiles.confusion?.time ?? 0));
  const reads = events.filter(e => e.kind === 'COUPLED' && e.role.endsWith('_duration'))
                      .map(e => [e.role, e.side, e.raw]);
  results.push({move, actor, times, reads});
}
console.log(JSON.stringify(results));
"""
        results = json.loads(subprocess.check_output(
            [os.environ.get('NODE') or 'node', '-e', script, str(engine_showdown_root())], cwd=ROOT))
        self.assertEqual(len(results), 4)
        for case in results:
            actor = case['actor']
            with self.subTest(move=case['move'], actor=actor):
                role = 'sleep_duration' if case['move'] == 'sleeppowder' else 'confusion_duration'
                self.assertEqual(case['reads'], [[role, actor, (0, 3)[actor]]])
                self.assertEqual(case['times'], ([2, 0], [0, 5])[actor])


class SourceOrderTests(unittest.TestCase):
    """The insertion points in gpu_engine/transition.py, as source order (no JAX)."""
    @classmethod
    def setUpClass(cls):
        cls.src = (ROOT / 'gpu_engine' / 'transition.py').read_text(encoding='utf-8')

    def at(self, text):
        index = self.src.find(text)
        self.assertGreaterEqual(index, 0, text)
        return index

    def test_snatch_sits_at_x7_5_1_before_the_try_gate_position(self):
        snatch = self.at('SNATCH PREPAREHIT: X7 POSITION 5.1')
        gates = self.at('X7 POSITION 5.2, THE ORIGINAL MOVE\'S TRY GATES')
        coat = self.at('MAGIC COAT TRYHIT: X7 POSITION 8.2')
        self.assertLess(snatch, gates)
        self.assertLess(gates, coat)
        self.assertEqual(self.src.count('X7 POSITION 5.2, THE ORIGINAL MOVE\'S TRY GATES'), 1)

    def test_magic_coat_after_accuracy_and_protect_before_the_ability_tryhits(self):
        accuracy = self.at('hit = _accuracy_hit(side, foe, attack_boosts[:, 5], defense_boosts[:, 6], chance[:,6])')
        protect = self.at('hit &= ~(protected[rows,foe] & table.effects.protectable[move])')
        coat = self.at('MAGIC COAT TRYHIT: X7 POSITION 8.2')
        wonder = self.at('device_public.reveal_ability(_device_public,work,foe,acts & hit & _wonder)')
        sound = self.at('table.effects.sound_tryhit is not None')
        self.assertLess(accuracy, protect)
        self.assertLess(protect, coat)
        self.assertLess(coat, wonder)
        self.assertLess(coat, sound)

    def test_one_sampler_one_column_one_save(self):
        self.assertEqual(self.src.count('def bounce_accuracy_chance('), 1)
        self.assertEqual(self.src.count('BOUNCE_ACCURACY_SALT = 4582575'), 1)
        self.assertIn('bounce_accuracy_draws[rows,_w27_holder]', self.src)
        self.assertIn('jnp.where(defer_residual[:,None],bounce_accuracy_draws,0)', self.src)
        self.assertNotIn("getattr(chance_inputs,'bounce_accuracy'", self.src)
        self.assertNotIn('getattr(chance_inputs, "bounce_accuracy"', self.src)

    def test_the_holder_index_never_reads_the_holders_own_accuracy_draw(self):
        coat = self.src[self.at('MAGIC COAT TRYHIT: X7 POSITION 8.2'):
                        self.at('device_public.reveal_ability(_device_public,work,foe,acts & hit & _wonder)')]
        self.assertIn('bounce_accuracy_draws[rows,_w27_holder]', coat)
        self.assertNotIn('draws[rows,_w27_holder', coat.replace('bounce_accuracy_draws[rows,_w27_holder]', ''))
        self.assertNotIn('chance[:,6]', coat.split('_w27_bounce_hit=')[1].split('\n')[0])


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class DomainTests(unittest.TestCase):
    """transition.W27_INTERCEPT_DOMAIN: the facts the one-level redirect relies on, refused by name."""
    def test_named_refusals(self):
        from gpu_engine import transition
        good = transition_metadata()
        transition._w27_intercept_domain(good)
        for index, change, word in ((TOXIC, dict(flags={'snatch': 1, 'reflectable': 1}), 'both snatchable and reflectable'),
                                    (TOXIC, dict(base_power=40), 'nonzero base power'),
                                    (SWORDSDANCE, dict(accuracy=90), 'numeric accuracy')):
            with self.subTest(word=word):
                meta = transition_metadata()
                meta['moves'][index] = dict(meta['moves'][index], **change)
                with self.assertRaisesRegex(ValueError, transition.W27_INTERCEPT_DOMAIN + '.*' + word):
                    transition._w27_intercept_domain(meta)


class W27Harness(w13.StepHarness):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.meta = transition_metadata()
        cls.table = cls.t.tables_from_metadata(cls.meta)

    def chance(self, n, accuracy=0, bounce=(0, 0), holder_accuracy=0, **kw):
        """W13's chance plus side 1's own accuracy draw (draws[1][6]) and the bounce_accuracy pair (one [2] row for every
        lane, or an [n,2] array)."""
        import jax.numpy as j
        base = super().chance(n, accuracy=accuracy, **kw)
        d = np.asarray(base.draws).copy()
        d[:, 1, 6] = np.broadcast_to(np.asarray(holder_accuracy, np.int32), (n,))
        b = np.broadcast_to(np.asarray(bounce, np.int32), (n, 2)).copy()
        return base._replace(draws=j.asarray(d), bounce_accuracy=j.asarray(b))

    def count(self, accuracy, a=0, e=0):
        return int(self.m.accuracy_count(accuracy, a, e, hustle=False, compound_eyes=False, sand_veil=False))

    def status(self, s, side):
        return self.at(s, 'status', side).tolist()


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class MagicCoatTests(W27Harness, unittest.TestCase):
    """Side 0 (Speed 301) uses the reflectable move; side 1 Magic Coat (+4 priority, so it acts first at any Speed)."""

    def test_bounced_toxic_lands_on_the_original_user(self):
        s = self.play(self.build([(TOXIC, FOE(MAGICCOAT)), (TOXIC, {})]), self.chance(2))
        self.assertEqual(self.status(s, 0), [self.m.TOX, 0])
        self.assertEqual(self.status(s, 1), [0, self.m.TOX])

    def test_the_copy_reads_bounce_accuracy_of_the_holder(self):
        """G9: the copy's roll is bounce_accuracy[holder] < its threshold. Holder = side 1. Lane 2 puts the miss value on
        the NON-holder column only (index by the reflecting holder): the copy still hits."""
        t = self.count(85)
        lanes = [(TOXIC, FOE(MAGICCOAT))] * 4
        bounce = np.asarray([[0, t - 1], [0, t], [99, 0], [0, 99]], np.int32)
        s = self.play(self.build(lanes), self.chance(4, bounce=bounce))
        self.assertEqual(self.status(s, 0), [self.m.TOX, 0, self.m.TOX, 0])
        self.assertEqual(self.status(s, 1), [0, 0, 0, 0])

    def test_neither_accuracy_column_of_draws_feeds_the_copy(self):
        """Proposal H rejected: the holder's own draws[1][6] is not the copy's roll (99 and 0 give the same state)."""
        lanes = [(TOXIC, FOE(MAGICCOAT))] * 2
        a = self.play(self.build(lanes), self.chance(2, holder_accuracy=0, bounce=(0, 0)))
        b = self.play(self.build(lanes), self.chance(2, holder_accuracy=99, bounce=(0, 0)))
        self.assertEqual(self.status(a, 0), self.status(b, 0))
        self.assertEqual(self.status(a, 0), [self.m.TOX, self.m.TOX])

    def test_an_original_miss_is_never_bounced(self):
        """Earlier-failure control: the original's own roll (draws[0][6] = 99 > 85) misses, so Magic Coat's TryHit is never
        reached: nobody is statused, whatever bounce_accuracy holds."""
        lanes = [(TOXIC, FOE(MAGICCOAT))] * 2
        s = self.play(self.build(lanes), self.chance(2, accuracy=99, bounce=np.asarray([[0, 0], [99, 99]])))
        self.assertEqual(self.status(s, 0), [0, 0])
        self.assertEqual(self.status(s, 1), [0, 0])

    def test_a_guaranteed_hit_copy_reads_no_roll(self):
        """Guaranteed-hit control: with Toxic always-hit (the role of Mean Look / Block / Spider Web / Yawn) a bounce value
        that would miss still lands the copy."""
        table = self.table._replace(always_hit=self.table.always_hit.at[TOXIC].set(True))
        s = self.play(self.build([(TOXIC, FOE(MAGICCOAT))]), self.chance(1, bounce=(99, 99)), table=table)
        self.assertEqual(self.status(s, 0), [self.m.TOX])

    def test_the_copy_uses_holder_accuracy_and_user_evasion_stages(self):
        """X11 with reversed source / target: holder accuracy -1 (boosts[...,5]) and original-user evasion +1
        (boosts[...,6]) each lower the copy's threshold; roll threshold - 1 hits, threshold misses."""
        acc, eva = self.count(85, a=-1), self.count(85, e=1)
        holder_minus = merge(FOE(MAGICCOAT), {'boosts': [((1, 0, 5), -1)]})
        user_plus = merge(FOE(MAGICCOAT), {'boosts': [((0, 0, 6), 1)]})
        lanes = [(TOXIC, holder_minus), (TOXIC, holder_minus), (TOXIC, user_plus), (TOXIC, user_plus)]
        bounce = np.asarray([[0, acc - 1], [0, acc], [0, eva - 1], [0, eva]], np.int32)
        # The ORIGINAL roll (side 0's accuracy against side 1's evasion) is 0: it always passes here.
        s = self.play(self.build(lanes), self.chance(4, bounce=bounce))
        self.assertEqual(self.status(s, 0), [self.m.TOX, 0, self.m.TOX, 0])

    def test_thunder_wave_bounces_before_the_ground_immunity(self):
        """X7: Magic Coat (TryHit priority 2) runs before the natural immunity report, so a Ground holder still bounces;
        the copy then checks the ORIGINAL user's immunity (a Ground user is immune)."""
        ground = lambda side: {'types': [((side, 0, 0), GROUND)]}
        lanes = [(THUNDERWAVE, merge(FOE(MAGICCOAT), ground(1))), (THUNDERWAVE, merge(FOE(MAGICCOAT), ground(0))),
                 (THUNDERWAVE, ground(1))]
        s = self.play(self.build(lanes), self.chance(3))
        self.assertEqual(self.status(s, 0), [self.m.PAR, 0, 0])
        self.assertEqual(self.status(s, 1), [0, 0, 0])

    def test_both_speed_orders(self):
        for faster in (False, True):
            with self.subTest(holder_faster=faster):
                edits = merge(FOE(MAGICCOAT), FASTER_FOE) if faster else FOE(MAGICCOAT)
                s = self.play(self.build([(TOXIC, edits)]), self.chance(1))
                self.assertEqual(self.status(s, 0), [self.m.TOX])
                self.assertEqual(self.status(s, 1), [0])

    def test_non_reflectable_moves_pass_and_the_bit_clears_at_turn_end(self):
        s = self.play(self.build([(TACKLE, FOE(MAGICCOAT)), (SPLASH, FOE(MAGICCOAT))]), self.chance(2))
        self.assertLess(int(self.at(s, 'hp', 1)[0]), 320)
        for side in (0, 1):
            self.assertEqual(has(self.at(s, 'volatile', side), MAGIC_COAT_BIT), [False, False])

    def test_original_user_pays_its_pp_and_the_holder_its_own(self):
        s = self.play(self.build([(TOXIC, FOE(MAGICCOAT))]), self.chance(1))
        pp = np.asarray(s.pp)
        self.assertEqual(int(pp[0, 0, 0, 0]), 9)       # Toxic: one PP (the copy is a useMove: no PP from the holder)
        self.assertEqual(int(pp[0, 1, 0, 0]), 9)       # Magic Coat's own use


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class SnatchTests(W27Harness, unittest.TestCase):
    """Side 0 uses the snatchable move; side 1 Snatch (+4 priority)."""

    def test_stolen_swords_dance_boosts_the_snatcher(self):
        s = self.play(self.build([(SWORDSDANCE, FOE(SNATCH)), (SWORDSDANCE, {})]), self.chance(2))
        b = np.asarray(s.boosts)
        self.assertEqual(b[:, 1, 0, 0].tolist(), [2, 0])
        self.assertEqual(b[:, 0, 0, 0].tolist(), [0, 2])

    def test_original_pays_pp_and_pressure_charges_the_snatch_slot(self):
        """The original user pays its own PP; with Pressure on the ORIGINAL user the holder's Snatch slot loses one more
        (reflect_steal.steal_pressure_pp). The control lane differs only in that ability."""
        lanes = [(SWORDSDANCE, FOE(SNATCH)), (SWORDSDANCE, merge(FOE(SNATCH), ABILITY(0, PRESSURE)))]
        s = self.play(self.build(lanes), self.chance(2))
        pp = np.asarray(s.pp)
        self.assertEqual(pp[:, 0, 0, 0].tolist(), [9, 9])
        self.assertEqual(int(pp[1, 1, 0, 0]), int(pp[0, 1, 0, 0]) - 1)

    def test_nothing_is_stolen_from_a_non_snatchable_move(self):
        s = self.play(self.build([(TACKLE, FOE(SNATCH))]), self.chance(1))
        self.assertLess(int(self.at(s, 'hp', 1)[0]), 320)
        self.assertEqual(np.asarray(s.boosts)[0, 1, 0].tolist(), [0] * 7)

    def test_the_stolen_move_reads_no_accuracy_draw(self):
        lanes = [(SWORDSDANCE, FOE(SNATCH))]
        a = self.play(self.build(lanes), self.chance(1, accuracy=0, holder_accuracy=0, bounce=(0, 0)))
        b = self.play(self.build(lanes), self.chance(1, accuracy=99, holder_accuracy=99, bounce=(99, 99)))
        np.testing.assert_array_equal(np.asarray(a.boosts), np.asarray(b.boosts))

    def test_the_bit_clears_at_turn_end_both_speed_orders(self):
        for faster in (False, True):
            with self.subTest(holder_faster=faster):
                edits = merge(FOE(SNATCH), FASTER_FOE) if faster else FOE(SNATCH)
                s = self.play(self.build([(SPLASH, edits), (SWORDSDANCE, edits)]), self.chance(2))
                self.assertEqual(has(self.at(s, 'volatile', 1), SNATCH_BIT), [False, False])
                self.assertEqual(np.asarray(s.boosts)[1, 1, 0, 0], 2)


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class UnchangedTests(W27Harness, unittest.TestCase):
    def test_lanes_without_members_are_unchanged_by_the_table(self):
        """MoveTable.reflect_steal=None keeps every old trajectory; with the rows, lanes without a member are identical."""
        lanes = [(TACKLE, {}), (SPLASH, {}), (TOXIC, {}), (SWORDSDANCE, {}), (THUNDERWAVE, {})]
        state, chance = self.build(lanes), self.chance(5)
        a, b = self.play(state, chance), self.play(state, chance, self.table._replace(reflect_steal=None))
        for field in a._fields:
            with self.subTest(field=field):
                np.testing.assert_array_equal(np.asarray(getattr(a, field)), np.asarray(getattr(b, field)))


# ---------------------------------------------------------------------------------------------------------- planners
PLANNER_CAP = 100_000_000
SNATCHABLE = frozenset(('swordsdance',))
REFLECTABLE = frozenset(('toxic', 'thunderwave'))


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class PlannerTests(unittest.TestCase):
    """Both planners' plan_for_state (the W15 TriAttackClosurePlannerTests construction). Like every earlier batch's planner
    tests these return CONSUMER_SOURCE_DRIFT / CONSUMER_DOMAIN_DRIFT until scripts/refresh_source_pins.py has refreshed the
    planners' pins for this batch's edits; after the refresh they must plan."""
    @classmethod
    def setUpClass(cls):
        from functools import partial
        from gpu_engine import chance_consumers, future_state, mechanics, phase_d_chance
        from gpu_engine.finite_law import Observation
        from test_gpu_engine_chance_consumers import fixture, table
        from test_gpu_engine_future_state import FAKE
        cls.planners = (chance_consumers, phase_d_chance)
        cls.mapping, cls.O, cls.m = future_state, Observation, mechanics
        cls.fixture, cls.table = staticmethod(fixture), staticmethod(table)
        cls.construct = staticmethod(partial(future_state.native_input_from_jax, module=FAKE))

    def plan(self, planner, moves, *, faster, always=False):
        """moves = (seat 0's move, seat 1's move), each written into its active's slot 0 (actions (0, 0)). faster: the seat
        that is faster (asserted). always: Toxic always-hit (the guaranteed-hit control)."""
        from unittest.mock import patch
        data, meta = self.fixture()
        names = meta['vocabulary']['moves']
        for extra in ('snatch', 'magiccoat', 'swordsdance', 'toxic', 'thunderwave'):
            if extra not in names:
                names += [extra]
        active = data['active']
        for seat, move in enumerate(moves):
            held = data['moves'][seat][active[seat]]
            move_id = names.index(move)
            if move_id in held:
                slot = held.index(move_id)
                held[slot] = held[0]
            held[0] = move_id
            self.assertEqual(held.count(move_id), 1, (seat, held))
        for p in range(6):
            data['stats'][faster][p][5] = 400
            data['stats'][1 - faster][p][5] = 100
        t = self.table(meta)
        for name, accuracy in (('toxic', 85), ('thunderwave', 100)):
            i = names.index(name)
            t['power'][i], t['accuracy'][i], t['always_hit'][i] = 0, accuracy, False
        if always:
            t['always_hit'][names.index('toxic')] = True
        for name in ('snatch', 'magiccoat', 'swordsdance'):
            t['always_hit'][names.index(name)] = True
        t['reflect_steal'] = dict(
            snatchable=[n in SNATCHABLE for n in names], reflectable=[n in REFLECTABLE for n in names],
            sets_bit=[{'snatch': SNATCH_BIT, 'magiccoat': MAGIC_COAT_BIT}.get(n, 0) for n in names],
            snatch_move=names.index('snatch'))
        with patch.object(self.mapping, 'native_input_from_jax', side_effect=self.construct):
            plan = planner.plan_for_state(data, None, (0, 0), t, meta, cap=PLANNER_CAP)
        self.assertIsInstance(plan, planner.ConsumerPlan, getattr(plan, 'gaps', plan))
        return plan, names

    @staticmethod
    def axis(plan, name):
        return next(a for a in plan.law.axes if a.coordinate == name)

    def test_bounce_axis_declared_for_the_holder_in_both_speed_orders(self):
        threshold = int(self.m.accuracy_count(85, 0, 0, hustle=False, compound_eyes=False, sand_veil=False))
        for planner in self.planners:
            for holder in (0, 1):
                for faster in (0, 1):
                    with self.subTest(planner=planner.__name__, holder=holder, faster=faster):
                        moves = ('magiccoat', 'toxic') if holder == 0 else ('toxic', 'magiccoat')
                        plan, names = self.plan(planner, moves, faster=faster)
                        self.assertIn(self.O('less_than', threshold), self.axis(plan, f'bounce_accuracy.{holder}').observations)
                        self.assertEqual(self.axis(plan, f'bounce_accuracy.{1 - holder}').observations, ())
                        # The reflected copy joins the holder's closed set (its status lands on the original user).
                        self.assertIn(names.index('toxic'), plan.reachable_moves[holder])

    def test_guaranteed_hit_and_earlier_failure_controls(self):
        for planner in self.planners:
            with self.subTest(planner=planner.__name__):
                for moves, always in ((('toxic', 'magiccoat'), True), (('toxic', 'splash'), False),
                                      (('tackle', 'magiccoat'), False)):
                    plan, _ = self.plan(planner, moves, faster=0, always=always)
                    for h in (0, 1):
                        axis = self.axis(plan, f'bounce_accuracy.{h}')
                        self.assertEqual(axis.observations, (), (moves, always))
                        self.assertIn('No Magic Coat', axis.inactive_reason)

    def test_snatch_redirects_the_stolen_move_and_declares_no_bounce(self):
        for planner in self.planners:
            for faster in (0, 1):
                with self.subTest(planner=planner.__name__, faster=faster):
                    plan, names = self.plan(planner, ('swordsdance', 'snatch'), faster=faster)
                    self.assertIn(names.index('swordsdance'), plan.reachable_moves[1])
                    for h in (0, 1):
                        self.assertEqual(self.axis(plan, f'bounce_accuracy.{h}').observations, ())

    def test_consumer_text(self):
        for planner in self.planners:
            for h in (0, 1):
                self.assertIn('Magic Coat', planner.CONSUMERS[f'bounce_accuracy.{h}'][0])


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class OrdinaryLawRefusalTests(unittest.TestCase):
    """The six-field native ordinary wire is kept: an active bounce_accuracy axis refuses the whole slot by name."""
    def test_named_refusal_and_inactive_pass(self):
        from gpu_engine import ordinary_law
        self.assertEqual(ordinary_law.NATIVE_STEP_CHANCE, ('draws', 'phazing', 'secondary', 'sleep_talk', 'entry_ties',
                                                           'initial_tie'))
        self.assertIn('bounce_accuracy', ordinary_law.JAX_ONLY_CHANCE)
        active = SimpleNamespace(axes=(SimpleNamespace(coordinate='bounce_accuracy.1', observations=('x',)),))
        quiet = SimpleNamespace(axes=(SimpleNamespace(coordinate='bounce_accuracy.1', observations=()),))
        self.assertEqual(ordinary_law._bounce_accuracy_consumers(active), ('bounce_accuracy.1',))
        self.assertEqual(ordinary_law._bounce_accuracy_consumers(quiet), ())
        plan = SimpleNamespace(law=active, native_actions=SimpleNamespace(raw_actions=(0, 0)), address=())
        with self.assertRaisesRegex(ValueError, ordinary_law.BOUNCE_ACCURACY_REFUSAL):
            ordinary_law._native_request(plan, {})
        self.assertEqual(ordinary_law.BOUNCE_ACCURACY_REFUSAL, 'ORDINARY_NATIVE_BOUNCE_ACCURACY_CONSUMER')


class ConditionalLawTests(unittest.TestCase):
    """conditional_law: the fresh coordinate is inactive on a resumed root; a queued reader is refused by name."""
    def data(self, *, actor=1, move='toxic', bit=MAGIC_COAT_BIT, names=('_none', 'tackle', 'toxic')):
        moves = [[[0, 0, 0, 0] for _ in range(6)] for _ in range(2)]
        if actor in (0, 1):
            moves[actor][0][0] = names.index(move)
        volatile = [[0] * 6 for _ in range(2)]
        if actor in (0, 1):
            volatile[1 - actor][0] = bit
        return dict(queued_actor=actor, active=[0, 0], moves=moves, volatile=volatile)

    def test_queued_reflectable_move_against_a_holder(self):
        from gpu_engine import conditional_law as cl
        table = {'reflect_steal': {'reflectable': [False, False, True]}}
        self.assertTrue(cl._queued_bounce_accuracy_reachable(table, self.data()))
        self.assertFalse(cl._queued_bounce_accuracy_reachable(table, self.data(move='tackle')))
        self.assertFalse(cl._queued_bounce_accuracy_reachable(table, self.data(bit=0)))
        self.assertFalse(cl._queued_bounce_accuracy_reachable(table, self.data(actor=-1)))
        self.assertFalse(cl._queued_bounce_accuracy_reachable({}, self.data()))
        self.assertEqual(cl.SAVED_BOUNCE_ACCURACY_QUEUED_MOVE, 'SAVED_BOUNCE_ACCURACY_QUEUED_MOVE')

    def test_resumed_law_marks_the_fresh_coordinate_inactive(self):
        from gpu_engine import conditional_law as cl
        law = cl._law()
        for h in (0, 1):
            axis = next(a for a in law.axes if a.coordinate == f'bounce_accuracy.{h}')
            self.assertEqual(axis.observations, ())
            self.assertIn('state.bounce_accuracy_draws', axis.inactive_reason)


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class StolenMoveTests(W27Harness, unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        extra = {'stockpile': NORMAL, 'swallow': NORMAL, 'camouflage': NORMAL,
                 'psychup': NORMAL, 'focusenergy': NORMAL, 'charge': ELECTRIC,
                 'reflect': PSYCHIC, 'lightscreen': PSYCHIC, 'mist': TYPES.index('ice'), 'safeguard': NORMAL}
        cls.meta['vocabulary']['moves'] = [*MOVES, *extra]
        cls.indices = {name: len(MOVES) + i for i, name in enumerate(extra)}
        for name, typ in extra.items():
            flags = {'snatch': 1, 'metronome': 1}
            if name == 'swallow':
                flags['heal'] = 1
            cls.meta['moves'].append(dict(id=name, type=typ, source_type=TYPES[typ].title(), category='Status',
                                           accuracy=True, base_power=0, priority=0, flags=flags, pp=10))
        cls.table = cls.t.tables_from_metadata(cls.meta)

    def stolen(self, name, **edits):
        return self.play(self.build([(self.indices[name], merge(FOE(SNATCH), edits))]), self.chance(1))

    def test_stolen_side_conditions_only_start_on_the_snatcher(self):
        lanes = []
        for move in SIDE_SETTERS:
            setter = self.indices[move]
            lanes.extend([(setter, FOE(SNATCH)), (SNATCH, FOE(setter)), (setter, FOE(MAGICCOAT))])
        state = self.play(self.build(lanes), self.chance(len(lanes)))
        for i, (move, field) in enumerate(SIDE_SETTERS.items()):
            with self.subTest(move=move):
                # Five turns at installation, four after the first residual. Magic Coat leaves the setter in place.
                self.assertEqual(np.asarray(getattr(state, field))[3*i:3*i+3].tolist(), [[0, 4], [4, 0], [4, 0]])

    def test_snatch_vs_capped_stockpile(self):
        s = self.stolen('stockpile', stockpile_layers=[((0, 0), 3)])
        self.assertEqual(np.asarray(s.stockpile_layers)[0, :, 0].tolist(), [3, 1])

    def test_snatch_vs_zero_layer_swallow(self):
        s = self.stolen('swallow', stockpile_layers=[((1, 0), 2)], hp=[((0, 0), 80), ((1, 0), 80)])
        self.assertEqual(np.asarray(s.hp)[0, :, 0].tolist(), [80, 240])
        self.assertEqual(np.asarray(s.stockpile_layers)[0, :, 0].tolist(), [0, 0])

    def test_stolen_camouflage(self):
        s = self.stolen('camouflage', types=[((0, 0, 0), DARK), ((1, 0, 0), ELECTRIC)])
        self.assertEqual(np.asarray(s.types)[0, :, 0].tolist(), [[DARK, 0], [NORMAL, 0]])

    def test_stolen_psych_up(self):
        stages = [2, -1, 3, 0, 1, -2, 4]
        s = self.stolen('psychup', boosts=[((0, 0), stages)])
        self.assertEqual(np.asarray(s.boosts)[0, :, 0].tolist(), [stages, stages])

    def test_stolen_focus_energy_and_charge(self):
        for move, bit in (('focusenergy', 512), ('charge', 1 << 14)):
            with self.subTest(move=move):
                s = self.stolen(move)
                self.assertEqual(has(np.asarray(s.volatile)[0, :, 0], bit), [False, True])

    def test_unchanged_active_move_actions(self):
        s = self.play(self.build([(SWORDSDANCE, FOE(SNATCH)), (TOXIC, FOE(MAGICCOAT))]), self.chance(2))
        self.assertEqual(np.asarray(s.active_move_actions).tolist(), [[1, 1], [1, 1]])


class CallerBoundaryTests(unittest.TestCase):
    def test_wave_13_callers_admitted_separately_from_w27(self):
        from gpu_engine import ported
        moves = ported.load().moves
        for name in ('snatch', 'magiccoat'):
            self.assertIn(name, moves)
        callers = json.loads((ROOT / 'gpu_engine' / 'ported' / 'm12.json').read_text())
        for name in ('metronome', 'assist', 'mirrormove'):
            self.assertIn(name, moves)
            self.assertIn(name, {entry['id'] for entry in callers['moves']})
            self.assertNotIn(name, {entry['id'] for entry in fragment_doc()['moves']})


if __name__ == '__main__':
    unittest.main()
