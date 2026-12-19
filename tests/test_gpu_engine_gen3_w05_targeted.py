"""Gen 3 wave 2 (W05 on K): three targeted witnesses for the multi-hit batch.

A. Bone Rush in the set-posterior REDUCERS (host and device). The accepted table change gives Bone Rush the static
   'multi-hit' class (device move_class 0 -> 64). These tests drive the reducer functions themselves, not the table row:
   - host: pokezero.set_posterior.parse_strikes / _refusal on protocol lines (the form of
     tests/test_depthn_set_posterior_admits.py ParserTests), and pokezero.set_posterior.posterior on the real r5a fixture
     (the form of tests/test_depthn_set_posterior.py Edits.test_refused_moves);
   - device: gpu_engine.device_set_posterior.strike + reduce (Narrowing A) and strike + law_reduce (the shared law's
     D7), on authored two-variant tables built by the production assemble (the form of
     tests/test_gpu_engine_gen3_w05_public.py SetPosteriorRefusalTests and tests/test_gpu_engine_gen3_w04_posterior.py).
   Each has an ordinary single-hit control that IS used as evidence, a control showing the observation would otherwise
   be eligible, and higher-priority refusals that still win (and lower-priority ones that lose to 'multi-hit').

B. Triple Kick later-hit accuracy: an explicit reachable-domain agreement between the planner's host law
   (gpu_engine.held_extra.accuracy_count, the call at gpu_engine/chance_consumers.py:865-868) and the device reader
   (gpu_engine.multihit.later_hit_accuracy -> held_extra.accuracy_hit), plus hand-worked literal counts.

C. Color Change: a narrow public witness that a per-hit W05 Color Change reaches both observers' read-out views (shown
   types, revealed ability, own shown types) and the published HP percent. This is not a claim of retained FULL encoder
   or compiled actual-frame parity.

Damage literals used in A (gpu_engine/mechanics.py gen3_damage, the Gen 3 formula of tests/test_gpu_engine_gen3_w05.py's
docstring): level 100, attacker Atk 200 (variant 0) or 400 (variant 1), defender Def 200, Normal attacker species.
- Tackle (35, Normal, STAB): variant 0: floor(floor(42*35*200/200)/50) = 29, +2 = 31, STAB Q12 3/2 -> 46 (46.5 rounds
  half down in modify), rolls floor(46*r/100), r = 85..100: only r = 100 gives 46, so an observed 46 fits 1 roll.
  Variant 1: 58, +2 = 60, STAB 90, rolls 76..90: 46 fits none.
- Bone Rush (25, Ground, no STAB, neutral on Normal): variant 0: floor(42*25/50) = 21, +2 = 23, rolls floor(23*r/100):
  r = 92, 93, 94, 95 give 21 (2116, 2139, 2162, 2185), r = 91 gives 20, r = 96 gives 22, so an observed 21 fits 4 rolls.
  Variant 1: 42, +2 = 44, rolls 37..44: 21 fits none.

Accuracy literals used in B: worked by hand in binary64 below (TripleKickAccuracyAgreementTests.LITERALS).
"""
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import test_depthn_set_posterior as host_fixtures  # noqa: E402
import test_gpu_engine_gen3_w05 as w05  # noqa: E402
import test_gpu_engine_gen3_w05_public as w05p  # noqa: E402
from test_gpu_engine_gen3_w05 import (  # noqa: E402
    HAS_JAX, NORMAL, FIGHTING, SPLASH, TACKLE, ARMTHRUST, BONERUSH, TRIPLEKICK, COLORCHANGE, ARM_THRUST, merge,
    multihit_rows, foe_ability, sub)

MULTI_HIT = 'multi-hit'
TACKLE_OBSERVED = 46      # module docstring: Tackle, variant 0, roll 100
BONE_RUSH_OBSERVED = 21   # module docstring: Bone Rush, variant 0, rolls 92-95
BONE_RUSH_FITS = 4
TACKLE_FITS = 1


def variants(words):
    """Source-order variant indices of a [2] uint32 survivor word pair."""
    w = np.asarray(words)
    return [v for v in range(64) if int(w[v // 32]) >> (v % 32) & 1]


# ============================================================================ A. Bone Rush: host reducer

def host_lines(*middle, owner='p1', boundary=True):
    """A minimal owning prefix (tests/test_depthn_set_posterior_admits.py prefix): our Snorlax (400/400) faces their
    Rhydon; `middle` follows turn 1; a final request closes the decision prefix unless boundary=False."""
    foe = 'p2' if owner == 'p1' else 'p1'
    lines = [f'|switch|{owner}a: Snorlax|Snorlax, L80|400/400', f'|switch|{foe}a: Rhydon|Rhydon, L80|100/100',
             '|turn|1', *middle]
    return lines + ['|request|{"wait":true}'] if boundary else lines


def host_hit(move, *, owner='p1', flags='', window=None):
    """Their `move` on our Snorlax, then `window` (default: one -damage line, 400 -> 300)."""
    foe = 'p2' if owner == 'p1' else 'p1'
    damage = f'|-damage|{owner}a: Snorlax|300/400'
    return [f'|move|{foe}a: Rhydon|{move}|{owner}a: Snorlax' + flags, *([damage] if window is None else window)]


class BoneRushHostReducerTests(unittest.TestCase):
    """pokezero.set_posterior.parse_strikes (which calls _refusal, src/pokezero/set_posterior.py:507-508, :513-566) on
    protocol lines. Bone Rush (data/moves.ts:1677-1692, multihit [2,5]) is in MULTI_HIT_MOVES (:101-103), so an
    otherwise identical single-damage-line observation is refused as 'multi-hit' (:531-532), after the higher-priority
    window / called / static-class reasons (:515-530) and before the Substitute / Endure reasons (:533-536). Pure Python
    (no JAX, no Showdown)."""

    def strike(self, lines, owner):
        from pokezero import set_posterior as SP
        strike, = SP.parse_strikes(lines, owner)
        return strike

    def test_single_hit_control_is_admitted_and_bone_rush_is_refused(self):
        for owner in ('p1', 'p2'):
            with self.subTest(owner=owner):
                control = self.strike(host_lines(*host_hit('Earthquake', owner=owner), owner=owner), owner)
                bone = self.strike(host_lines(*host_hit('Bone Rush', owner=owner), owner=owner), owner)
                # The same observation: one damage line, exact 100 HP lost, no KO, no hitcount.
                self.assertEqual((control['observed'], control['ko']), (100, False))
                self.assertEqual((bone['observed'], bone['ko']), (100, False))
                self.assertEqual((control['move'], bone['move']), ('earthquake', 'bonerush'))
                self.assertIsNone(control['reason'])          # the control reaches the likelihood (_counts)
                self.assertEqual(bone['reason'], MULTI_HIT)

    def test_bone_rush_is_otherwise_eligible(self):
        """Counterfactual: with only 'bonerush' removed from the host list the same lines reach the likelihood; a
        printed second damage line and -hitcount stay 'multi-hit' (the line rule, :531, independent of the list)."""
        from pokezero import set_posterior as SP
        self.assertIn('bonerush', SP.MULTI_HIT_MOVES)
        owner = 'p1'
        single = host_lines(*host_hit('Bone Rush', owner=owner), owner=owner)
        twice = host_lines(*host_hit('Bone Rush', owner=owner, window=[
            f'|-damage|{owner}a: Snorlax|300/400', f'|-damage|{owner}a: Snorlax|200/400',
            f'|-hitcount|{owner}a: Snorlax|2']), owner=owner)
        with mock.patch.object(SP, 'MULTI_HIT_MOVES', SP.MULTI_HIT_MOVES - {'bonerush'}):
            self.assertIsNone(self.strike(single, owner)['reason'])
            self.assertEqual(self.strike(twice, owner)['reason'], MULTI_HIT)
        self.assertEqual(self.strike(single, owner)['reason'], MULTI_HIT)
        self.assertEqual(self.strike(twice, owner)['reason'], MULTI_HIT)

    def test_higher_priority_reasons_still_win(self):
        for owner in ('p1', 'p2'):
            with self.subTest(owner=owner):
                # A called Bone Rush (Metronome is not Sleep Talk): 'called' (:517-518).
                called = host_lines(*host_hit('Bone Rush', owner=owner, flags='|[from] Metronome'), owner=owner)
                self.assertEqual(self.strike(called, owner)['reason'], 'called')
                # An open window (no closing boundary): 'window-open' (:515-516).
                opened = host_lines(*host_hit('Bone Rush', owner=owner), owner=owner, boundary=False)
                self.assertEqual(self.strike(opened, owner)['reason'], 'window-open')
                # Triple Kick is both conditional-power and multi-hit: the earlier static class names it (:525-526).
                kick = host_lines(*host_hit('Triple Kick', owner=owner), owner=owner)
                self.assertEqual(self.strike(kick, owner)['reason'], 'conditional-power:triplekick')

    def test_lower_priority_reasons_lose_to_multi_hit(self):
        for owner in ('p1', 'p2'):
            endure = [f'|-activate|{owner}a: Snorlax|move: Endure', f'|-damage|{owner}a: Snorlax|300/400']
            activation = f'|-activate|{owner}a: Snorlax|Substitute|[damage]'
            for move, want_endure, want_sub in (('Earthquake', 'endure-or-focusband', 'hit-substitute'),
                                                ('Bone Rush', MULTI_HIT, MULTI_HIT)):
                with self.subTest(owner=owner, move=move):
                    lines = host_lines(*host_hit(move, owner=owner, window=endure), owner=owner)
                    self.assertEqual(self.strike(lines, owner)['reason'], want_endure)
                    # A Substitute that was not freshly made by our own move: no exact capacity (the admits module's
                    # 'passed-in' case).
                    lines = host_lines(f'|-start|{owner}a: Snorlax|Substitute',
                                       *host_hit(move, owner=owner, window=[activation]), owner=owner)
                    self.assertEqual(self.strike(lines, owner)['reason'], want_sub)


class BoneRushHostPosteriorTests(host_fixtures.Edits):
    """pokezero.set_posterior.posterior on the real r5a root cb_excluded (its one admitted Snorlax Body Slam), the
    line edited to Bone Rush (tests/test_depthn_set_posterior.py Edits). Needs the pinned dex and Gen 3 randbats source
    (requires_showdown on Base)."""

    def test_single_hit_control_narrows_and_bone_rush_does_not(self):
        control, post = self.reason(self.lines)
        self.assertTrue(control.admitted)
        self.assertEqual(control.reason, '')
        self.assertIsNotNone(control.counts)
        self.assertLess(len(self.alive(post)), len(self.hard(post)))   # used as evidence: the support narrows
        strike, post = self.reason(self.moved('Bone Rush'))
        self.assertEqual(strike.reason, MULTI_HIT)
        self.assertFalse(strike.admitted)
        self.assertIsNone(strike.counts)
        self.assertEqual(strike.observed, control.observed)              # the same single-hit observation
        self.assertEqual(self.alive(post), self.hard(post))               # no evidence taken

    def test_priority_against_called_substitute_and_endure(self):
        damage = self.lines[self.damage]
        # Higher priority: a called Bone Rush.
        strike, _ = self.reason(self.moved('Bone Rush', '|[from]lockedmove'))
        self.assertEqual(strike.reason, 'called')
        # Lower priority: the Substitute and Endure windows of test_window_refusals, under Body Slam and Bone Rush.
        windows = (((f'|-activate|{self.me_ident}|Substitute|[damage]',), 'hit-substitute'),
                   ((f'|-activate|{self.me_ident}|move: Endure', damage), 'endure-or-focusband'))
        for window, reason in windows:
            for move, want in (('Body Slam', reason), ('Bone Rush', MULTI_HIT)):
                with self.subTest(window=window, move=move):
                    lines = self.moved(move)
                    lines = lines[:self.damage] + list(window) + lines[self.damage + 1:]
                    strike, post = self.reason(lines)
                    self.assertEqual(strike.reason, want)
                    self.assertFalse(strike.admitted)
                    self.assertEqual(self.alive(post), self.hard(post))


# ============================================================================ A. Bone Rush: device reducers

def posterior_tables():
    """device_set_posterior.assemble over tests/test_gpu_engine_gen3_w05.py's metadata: one source species (engine
    species 1, Normal) with two level-100 variants knowing Tackle, Bone Rush, Triple Kick and Splash; variant 0 has
    HP 320 and every other stat 200, variant 1 Atk / Def / SpA / SpD 400 (tests/test_gpu_engine_gen3_w04_posterior.py
    posterior_tables, with this batch's moves)."""
    from gpu_engine import device_set_posterior as dsp
    n = 2
    arrays = dict(count=np.zeros(n, np.int32), species_types=np.zeros((n, 2), np.int32),
                  engine_species=np.zeros(n, np.int32), valid=np.zeros((n, 64), bool),
                  participant=np.zeros((n, 64), bool), level=np.zeros((n, 64), np.int32),
                  stats=np.zeros((n, 64, 6), np.int32), ability=np.zeros((n, 64), np.int32),
                  item=np.zeros((n, 64), np.int32), moves=np.full((n, 64, 4), -1, np.int32),
                  hp_type=np.zeros((n, 64), np.int32), hp_power=np.zeros((n, 64), np.int32))
    arrays['count'][1] = 2;arrays['species_types'][1] = [NORMAL, 0];arrays['engine_species'][1] = 1
    for v, stats in enumerate(([320, 200, 200, 200, 200, 200], [320, 400, 400, 400, 400, 200])):
        arrays['valid'][1, v] = arrays['participant'][1, v] = True
        arrays['level'][1, v] = 100;arrays['stats'][1, v] = stats
        arrays['moves'][1, v] = [TACKLE, BONERUSH, TRIPLEKICK, SPLASH]
    return dsp.assemble(arrays, w05.transition_metadata(), flail=SimpleNamespace(id='flail', base_power=0),
                        source_hash='authored-w05-bone-rush-reducer')


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class BoneRushDeviceReducerTests(unittest.TestCase):
    """device_set_posterior.strike + reduce (:413-512; Narrowing A, in_tree :661) and strike + law_reduce (:524-549; the
    shared law's D7) on one batch. The caller bits are device_set_posterior.bit(name); the static classes come from the
    assembled move_class (:360-366). Hard support / law support: both variants."""
    # (label, move, observed HP loss, caller refusal names, expected reason, expected reason without Bone Rush's class)
    ROWS = (
        ('tackle: single-hit control', TACKLE, TACKLE_OBSERVED, (), '', ''),
        ('bone rush', BONERUSH, BONE_RUSH_OBSERVED, (), MULTI_HIT, ''),
        ('bone rush, called', BONERUSH, BONE_RUSH_OBSERVED, ('called',), 'called', 'called'),
        ('bone rush, hit-substitute', BONERUSH, BONE_RUSH_OBSERVED, ('hit-substitute',), MULTI_HIT, 'hit-substitute'),
        ('bone rush, endure', BONERUSH, BONE_RUSH_OBSERVED, ('endure-or-focusband',), MULTI_HIT,
         'endure-or-focusband'),
        ('triple kick: conditional-power before multi-hit', TRIPLEKICK, 20, (), 'conditional-power',
         'conditional-power'),
        ('tackle, called', TACKLE, TACKLE_OBSERVED, ('called',), 'called', 'called'),
    )

    @classmethod
    def setUpClass(cls):
        from gpu_engine import device_set_posterior as dsp
        cls.dsp = dsp
        cls.tables = posterior_tables()
        with mock.patch.object(dsp, 'MULTI_HIT_MOVES', dsp.MULTI_HIT_MOVES - {'bonerush'}):
            cls.without = posterior_tables()

    def inputs(self):
        import jax.numpy as j
        dsp = self.dsp
        b = len(self.ROWS)
        z = lambda dtype=j.int32: j.zeros(b, dtype)
        pre = [sum(dsp.bit(name) for name in names) for _, _, _, names, _, _ in self.ROWS]
        return dsp.StrikeInputs(
            species=j.ones(b, j.int32), move=j.asarray([row[1] for row in self.ROWS], j.int32), crit=z(bool),
            weather=z(), pursuit=z(bool), attacker_status=z(), attacker_boosts=j.zeros((b, 7), j.int32),
            attacker_percent=j.full(b, 100, j.int32), attacker_flash_fire=z(bool),
            defender_stats=j.asarray([[320, 200, 200, 200, 200, 200]] * b, j.int32),
            defender_boosts=j.zeros((b, 7), j.int32), defender_types=j.asarray([[NORMAL, 0]] * b, j.int32),
            defender_ability=z(), defender_item=z(), defender_species=j.ones(b, j.int32), defender_status=z(),
            hp_before=j.full(b, 320, j.int32), observed=j.asarray([row[2] for row in self.ROWS], j.int32),
            ko=z(bool), effectiveness=z(), precondition=j.asarray(pre, j.int32))

    def names(self, codes):
        return [self.dsp.REASONS[int(c)] for c in np.asarray(codes)]

    def run_reducers(self, tables):
        import jax.numpy as j
        x = self.inputs()
        b = len(self.ROWS)
        hard = j.asarray([[3, 0]] * b, j.uint32)
        result = self.dsp.strike(tables, x)
        reduced = self.dsp.reduce(result, hard, x.precondition, guard=True)
        verdict = self.dsp.law_reduce(result, hard, x.precondition, normal=j.ones(b, bool))
        return result, reduced, verdict

    def test_codes_and_move_classes(self):
        dsp = self.dsp
        self.assertEqual([dsp.CODE[n] for n in ('called', 'conditional-power', MULTI_HIT, 'hit-substitute',
                                                'endure-or-focusband')], [1, 5, 6, 7, 8])
        cls_ = np.asarray(self.tables.move_class)
        self.assertEqual(int(cls_[BONERUSH]), 64)              # the accepted row: Bone Rush 0 -> 64 ('multi-hit' only)
        self.assertEqual(int(cls_[TRIPLEKICK]), 32 | 64)       # conditional-power and multi-hit
        self.assertEqual(int(cls_[TACKLE]), 0)
        self.assertEqual(int(np.asarray(self.without.move_class)[BONERUSH]), 0)

    def test_bone_rush_rolls_fit_yet_the_strike_is_refused(self):
        """The kernel evaluates Bone Rush cleanly (no core stop) and variant 0 fits 4 rolls: only the static class
        refuses it. The Tackle control fits 1 roll on variant 0 and is admitted by both reducers."""
        result, reduced, verdict = self.run_reducers(self.tables)
        counts = np.asarray(result.counts)
        self.assertEqual(counts[0, :2].tolist(), [TACKLE_FITS, 0])
        self.assertEqual(counts[1, :2].tolist(), [BONE_RUSH_FITS, 0])
        for flag in ('unsupported', 'ambiguous', 'effdis', 'typeboost'):
            with self.subTest(flag=flag):
                self.assertFalse(np.asarray(getattr(result, flag))[:2, :2].any())
        self.assertEqual(np.asarray(result.move_bits)[:2].tolist(), [0, 64])
        want = [row[4] for row in self.ROWS]
        self.assertEqual(self.names(reduced.reason), want)
        self.assertEqual(self.names(verdict.reason), want)
        fit = np.asarray(reduced.fit)
        admitted = np.asarray(verdict.admitted)
        law_counts = np.asarray(verdict.counts)
        for lane, row in enumerate(self.ROWS):
            with self.subTest(row=row[0]):
                self.assertFalse(bool(np.asarray(verdict.conflict)[lane]))
                if row[4] == '':
                    self.assertEqual(variants(fit[lane]), [0])          # used as evidence
                    self.assertTrue(bool(admitted[lane]))
                    self.assertEqual(law_counts[lane, :2].tolist(), [TACKLE_FITS, 0])
                else:
                    self.assertEqual(variants(fit[lane]), [])
                    self.assertFalse(bool(admitted[lane]))
                    self.assertEqual(int(law_counts[lane].sum()), 0)

    def test_without_the_class_the_same_rows_follow_the_next_reason(self):
        """The same inputs on tables assembled with Bone Rush removed from MULTI_HIT_MOVES: the plain Bone Rush strike
        is admitted (variant 0, 4 rolls), and the Substitute / Endure rows show the reasons 'multi-hit' was outranking."""
        result, reduced, verdict = self.run_reducers(self.without)
        want = [row[5] for row in self.ROWS]
        self.assertEqual(self.names(reduced.reason), want)
        self.assertEqual(self.names(verdict.reason), want)
        self.assertEqual(variants(np.asarray(reduced.fit)[1]), [0])
        self.assertTrue(bool(np.asarray(verdict.admitted)[1]))
        self.assertEqual(np.asarray(verdict.counts)[1, :2].tolist(), [BONE_RUSH_FITS, 0])


# ============================================================================ B. Triple Kick accuracy agreement

@unittest.skipUnless(HAS_JAX, 'requires JAX')
class TripleKickAccuracyAgreementTests(unittest.TestCase):
    """The planner's host law and the device reader agree on every point of Triple Kick's reachable later-hit domain.

    Planner: gpu_engine/chance_consumers.py:849-869 declares, for multihit columns 9 / 10, the cuts
    held_extra.accuracy_count(accuracy, a, e, evasion_item, hustle, compound_eyes, sand_veil) over the seat's accuracy
    stages, the target's evasion stages plus 0 (Foresight), Hustle off / on, the attacker's Compound Eyes, Sand Veil in
    sand, and every evasion item code (0, 1, 2). Device: transition.py:2064-2068 calls multihit.later_hit_accuracy
    (multihit.py:336-362), which turns a positive evasion into 0 under Foresight and calls held_extra.accuracy_hit
    (held_extra.py:369-385): hit iff roll < the table count.

    Reachable domain enumerated here: accuracy 90 (Triple Kick, data/moves.ts:20044-20060; the metadata row), hits 2 and
    3, target item none / a non-evasion item (Leftovers) / Bright Powder / Lax Incense, the six reachable
    (Hustle, Compound Eyes, Sand Veil) combinations (one attacker ability is Hustle or Compound Eyes, never both; Sand
    Veil is the target's), accuracy stage -6..6, evasion stage -6..6, Foresight off / on, roll 0..99 (bound 100)."""
    ACCURACY = 90
    TARGET_ITEMS = ('_none', 'leftovers', 'brightpowder', 'laxincense')
    ITEM_CODES = (0, 0, 1, 2)
    # (Hustle, Compound Eyes, Sand Veil): mechanics._ACCURACY_MODIFIERS' six, the reachable set.
    MODIFIERS = ((False, False, False), (True, False, False), (True, False, True), (False, True, False),
                 (False, True, True), (False, False, True))
    STAGES = tuple(range(-6, 7))
    # Hand-worked counts at accuracy 90 (data/mods/gen3/scripts.ts:342-386 as mechanics.accuracy_count states it):
    # stages in binary64, the item's product, then the Q12 modifier only on an integer value, ceil, clamp to 0..100.
    # Q12 factors: Hustle 3277, Compound Eyes 5324, Sand Veil (4096*3276+2048)>>12 = 3276, Hustle+Sand
    # (3277*3276+2048)>>12 = 2621, Compound Eyes+Sand (5324*3276+2048)>>12 = 4258; value v -> (v*f + 2047)//4096.
    # (accuracy stage, evasion stage, foresight, target item, hustle, compound eyes, sand veil, count)
    LITERALS = (
        (0, 0, False, '_none', False, False, False, 90),        # 90.0 integer, factor 4096
        (0, 0, False, 'leftovers', False, False, False, 90),    # not an evasion item: the existing law
        (0, 0, False, 'brightpowder', False, False, False, 81),  # 90*0.9 = 81.0 (error under half an ulp)
        (0, 0, False, 'laxincense', False, False, False, 86),   # 90*0.95 = 85.5 (rounds to 85.5), ceil 86
        (0, 0, False, '_none', True, False, False, 72),         # (90*3277+2047)//4096 = 72
        (0, 0, False, 'brightpowder', True, False, False, 65),  # 81.0 integer: (81*3277+2047)//4096 = 65
        (0, 0, False, '_none', False, True, False, 100),        # (90*5324+2047)//4096 = 117, clamped
        (0, 0, False, '_none', False, False, True, 72),         # (90*3276+2047)//4096 = 72
        (0, 0, False, '_none', True, False, True, 58),          # (90*2621+2047)//4096 = 58
        (0, 0, False, '_none', False, True, True, 94),          # (90*4258+2047)//4096 = 94
        (0, 1, False, '_none', False, False, False, 68),        # 90/(4/3) = 67.5, not an integer, ceil 68
        (0, 1, True, '_none', False, False, False, 90),         # Foresight: evasion +1 read as 0
        (0, -1, True, '_none', False, False, False, 100),       # Foresight leaves a negative stage: 90*4/3 = 120
        (0, 2, False, '_none', False, False, False, 54),        # 90/(5/3) = 54.0 integer
        (0, 6, False, '_none', False, False, False, 30),        # 90/3 = 30.0
        (0, 6, False, 'brightpowder', False, False, False, 27),  # 30*0.9 = 27.0
        (0, 6, False, 'laxincense', False, False, False, 29),   # 30*0.95 = 28.5, ceil 29
        (0, 6, False, 'brightpowder', True, False, False, 22),  # 27.0 integer: (27*3277+2047)//4096 = 22
        (-6, 0, False, '_none', True, False, False, 24),        # 90/3 = 30.0: (30*3277+2047)//4096 = 24
    )
    DOMAIN_POINTS = 4 * 6 * 13 * 13 * 2 * 2 * 100   # items x modifiers x a x e x foresight x hits x rolls

    @classmethod
    def setUpClass(cls):
        import jax.numpy as j
        from gpu_engine import held_extra, multihit
        cls.j, cls.h, cls.mh = j, held_extra, multihit
        meta = w05.transition_metadata()
        meta['vocabulary'] = dict(meta['vocabulary'], items=list(cls.TARGET_ITEMS))
        cls.meta = meta
        cls.multihit_table = multihit.from_metadata(meta)
        cls.held_table = held_extra.from_metadata(meta)

    def device(self, hit, a, e, roll, item, *, move=TRIPLEKICK, foresight=False, sure_hit=False, hustle=False,
               compound_eyes=False, sand_veil=False):
        """multihit.later_hit_accuracy on one lane per (a, e, roll) entry; the roll sits in hit `hit`'s column."""
        j = self.j
        a = np.asarray(a, np.int32).reshape(-1)
        n = len(a)
        e = np.broadcast_to(np.asarray(e, np.int32), (n,))
        rows = np.zeros((n, 20), np.int32)
        if hit in (2, 3):   # hit 1 is left to the production function's own refusal
            rows[:, {2: 9, 3: 10}[hit]] = np.broadcast_to(np.asarray(roll, np.int32), (n,))
        lane = lambda v, dtype: j.asarray(np.broadcast_to(np.asarray(v, dtype), (n,)))
        got = self.mh.later_hit_accuracy(
            self.multihit_table, lane(move, np.int32), hit, lane(self.ACCURACY, np.int32), j.asarray(a), j.asarray(e),
            j.asarray(rows), held_table=self.held_table, target_item=lane(self.TARGET_ITEMS.index(item), np.int32),
            foresight=lane(foresight, bool), sure_hit=lane(sure_hit, bool), hustle=lane(hustle, bool),
            compound_eyes=lane(compound_eyes, bool), sand_veil=lane(sand_veil, bool))
        return np.asarray(got)

    @staticmethod
    def effective_evasion(e, foresight):
        """Foresight's onModifyBoost (data/moves.ts:6120-6124): a positive evasion stage reads as 0."""
        return 0 if foresight and e > 0 else e

    def test_row_columns_and_planner_item_codes(self):
        from gpu_engine import chance_consumers as planner
        row = self.meta['moves'][TRIPLEKICK]
        self.assertEqual((row['id'], row['accuracy']), ('triplekick', self.ACCURACY))
        self.assertEqual(np.asarray(self.multihit_table.multiaccuracy).tolist(),
                         [name == 'triplekick' for name in w05.MOVES])
        self.assertEqual(int(np.asarray(self.multihit_table.hits)[TRIPLEKICK]), 3)
        self.assertEqual(self.mh.ACCURACY_COLUMNS, {2: 9, 3: 10})
        self.assertEqual(planner.MULTIHIT_ACCURACY_COLUMNS, {2: 9, 3: 10})
        self.assertEqual((self.mh.MULTIHIT_BOUNDS[9:11], planner.MULTIHIT_BOUNDS[9:11]), ((100, 100), (100, 100)))
        # Every code the device table can hold for a target item is a code the planner declares.
        self.assertEqual(np.asarray(self.held_table.evasion_item).tolist(), list(self.ITEM_CODES))
        self.assertEqual(planner.MULTIHIT_EVASION_ITEMS, (0, 1, 2))
        self.assertEqual(set(self.h.EVASION_ITEMS.values()) | {0}, set(planner.MULTIHIT_EVASION_ITEMS))

    def test_hand_worked_counts_and_roll_boundaries(self):
        for a, e, foresight, item, hustle, ce, sand, count in self.LITERALS:
            code = self.ITEM_CODES[self.TARGET_ITEMS.index(item)]
            with self.subTest(a=a, e=e, foresight=foresight, item=item, hustle=hustle, ce=ce, sand=sand):
                self.assertEqual(self.h.accuracy_count(self.ACCURACY, a, self.effective_evasion(e, foresight),
                                                       evasion_item=code, hustle=hustle, compound_eyes=ce,
                                                       sand_veil=sand), count)
                rolls = [count - 1, count] if count < 100 else [99]
                want = [True, False] if count < 100 else [True]
                for hit in (2, 3):
                    got = self.device(hit, [a] * len(rolls), e, rolls, item, foresight=foresight, hustle=hustle,
                                      compound_eyes=ce, sand_veil=sand)
                    self.assertEqual(got.tolist(), want, hit)

    def test_reachable_domain_agreement(self):
        """Every (item, modifier, a, e, foresight, hit, roll) point: device hit == (roll < planner host count)."""
        grid_a, grid_e, grid_r = np.meshgrid(np.asarray(self.STAGES), np.asarray(self.STAGES), np.arange(100),
                                             indexing='ij')
        grid_a, grid_e, grid_r = grid_a.reshape(-1), grid_e.reshape(-1), grid_r.reshape(-1)
        checked = 0
        problems = []
        seen_counts = set()
        for item, code in zip(self.TARGET_ITEMS, self.ITEM_CODES):
            for hustle, ce, sand in self.MODIFIERS:
                for foresight in (False, True):
                    table = {(a, e): self.h.accuracy_count(self.ACCURACY, a, self.effective_evasion(e, foresight),
                                                           evasion_item=code, hustle=hustle, compound_eyes=ce,
                                                           sand_veil=sand)
                             for a in self.STAGES for e in self.STAGES}
                    seen_counts.update(table.values())
                    count = np.asarray([table[(int(a), int(e))] for a, e in zip(grid_a, grid_e)])
                    want = grid_r < count
                    for hit in (2, 3):
                        got = self.device(hit, grid_a, grid_e, grid_r, item, foresight=foresight, hustle=hustle,
                                          compound_eyes=ce, sand_veil=sand)
                        checked += got.size
                        bad = np.flatnonzero(got != want)
                        if bad.size:
                            k = int(bad[0])
                            problems.append((item, hustle, ce, sand, foresight, hit, int(grid_a[k]), int(grid_e[k]),
                                             int(grid_r[k]), int(count[k]), bool(got[k]), int(bad.size)))
        self.assertEqual(problems, [])
        self.assertEqual(checked, self.DOMAIN_POINTS)
        self.assertTrue(all(0 <= c <= 100 for c in seen_counts))
        self.assertIn(100, seen_counts)                  # the clamp boundary is inside the domain

    def test_excluded_points_and_controls(self):
        """Outside the planner's later-hit cut domain, each for a stated reason: a sure hit draws no roll
        (multihit.accuracy_roll_read False) and always passes; a row without multiaccuracy (Arm Thrust) never reads
        the column; hit 1 is the step's ordinary accuracy; a stage beyond +-6 cannot be stored (the device clips, the
        host law refuses it)."""
        got = self.device(2, [0, 0], 6, [99, 99], 'brightpowder', sure_hit=[True, False])
        self.assertEqual(got.tolist(), [True, False])
        read = self.mh.accuracy_roll_read(self.multihit_table, self.j.asarray([TRIPLEKICK, TRIPLEKICK, ARMTHRUST]), 2,
                                          self.j.asarray([True, True, True]),
                                          sure_hit=self.j.asarray([True, False, False]))
        self.assertEqual(np.asarray(read).tolist(), [False, True, False])
        self.assertEqual(self.device(3, [0], 6, [99], 'brightpowder', move=ARMTHRUST).tolist(), [True])
        with self.assertRaises(ValueError):
            self.device(1, [0], 0, [0], '_none')
        self.assertEqual(self.device(2, [7, 6], 0, [99, 99], '_none').tolist(),
                         self.device(2, [6, 6], 0, [99, 99], '_none').tolist())
        with self.assertRaises(ValueError):
            self.h.accuracy_count(self.ACCURACY, 7, 0, evasion_item=1)


# ============================================================================ C. Color Change, observer-visible

class ColorChangePublicWitnessTests(w05p.W05Device, unittest.TestCase):
    """A per-hit W05 Color Change through transition.step_with_public (eager) and both observers' read-outs
    (engine_device_trackers.readout). Arm Thrust (Fighting) into a Normal target, two hits (col0 0), maximum rolls:
    0 Color Change: hit 1 (28, 2x) makes it Fighting, hit 2 then deals 14 (tests/test_gpu_engine_gen3_w05.py
    docstring: 14 on a Fighting target); 1 Color Change behind a 200-HP Substitute (both hits absorbed: no change);
    2 no ability (28 + 28); 3 Color Change hit by Tackle (Normal, already its type: no change; 46).
    Not a claim of retained FULL encoder or compiled actual-frame parity."""

    def test_both_observers_see_the_change_only_where_it_happened(self):
        import jax.numpy as j
        from gpu_engine import engine_device_trackers as tr
        n = 4
        change = foe_ability(COLORCHANGE)
        lanes = [(ARMTHRUST, change), (ARMTHRUST, merge(change, sub(200))), (ARMTHRUST, {}), (TACKLE, change)]
        init, out, views = self.device(lanes, self.chance(n, mh=multihit_rows(n, {0: [0, 0, 0, 0]})))
        before = tuple(tr.readout(init.trackers, j.full((n,), o, j.int32)) for o in range(2))
        fight, normal = [FIGHTING, 0], [NORMAL, 0]
        state = out.step.state
        # The physics this view must follow.
        self.assertEqual(self.a(state.hp)[:, 1, 0].tolist(),
                         [320 - ARM_THRUST - ARM_THRUST // 2, 320, 320 - 2 * ARM_THRUST, 320 - 46])
        self.assertEqual(self.a(state.substitute_hp)[:, 1, 0].tolist(), [0, 200 - 2 * ARM_THRUST, 0, 0])
        self.assertEqual(self.a(state.types)[:, 1, 0].tolist(), [fight, normal, normal, normal])
        # Published HP percent: hit 2 read the changed type. A stale Normal hit 2 would publish lane 2's 83, not 87.
        self.assertEqual(self.a(out.trackers.hp_percent)[:, 1, 0].tolist(), [87, 100, 83, 86])
        # The public type-event history: the target's side, lane 0 only; nothing on the attacker's side.
        self.assertEqual(self.a(out.trackers.type_changed)[:, 1].tolist(), [True, False, False, False])
        self.assertEqual(self.a(out.trackers.type_changed)[:, 0].tolist(), [False] * n)
        self.assertEqual(self.a(out.trackers.shown_ability)[:, 1, 0].tolist(), [COLORCHANGE, 0, 0, 0])
        # Observer 0 (the attacker's owner) reads the target as its foe, public slot 0.
        seen, seen_before = self.a(views[0].types)[:, 0].tolist(), self.a(before[0].types)[:, 0].tolist()
        ability, ability_before = self.a(views[0].ability)[:, 0].tolist(), self.a(before[0].ability)[:, 0].tolist()
        # Observer 1 (the target's owner) reads its own active's shown types (own request order, the lead first).
        self.assertIsNotNone(views[1].own_shown_types)
        own, own_before = (self.a(views[1].own_shown_types)[:, 0].tolist(),
                           self.a(before[1].own_shown_types)[:, 0].tolist())
        for lane in range(n):
            with self.subTest(lane=lane):
                self.assertNotEqual(seen_before[lane], fight)
                self.assertNotEqual(own_before[lane], fight)
                if lane == 0:
                    self.assertEqual(seen[lane], fight)
                    self.assertEqual(ability[lane], COLORCHANGE)
                    self.assertEqual(own[lane], fight)
                else:
                    self.assertEqual(seen[lane], seen_before[lane])
                    self.assertEqual(ability[lane], ability_before[lane])
                    self.assertEqual(own[lane], own_before[lane])
        # Observer 1's view of the attacker (side 0) is unchanged on every lane: the change is not mis-sided.
        np.testing.assert_array_equal(self.a(views[1].types), self.a(before[1].types))


if __name__ == '__main__':
    unittest.main()
