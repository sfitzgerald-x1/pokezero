"""Gen 3 wave 9 (W18 critical stages, W22 Metal Powder) against the built pinned December simulator.

Every case runs the same authored teams, choices and chance tape through the engine and the real simulator
(effect_probe.run_scenario) and requires the compared state to be equal after every step. State equality alone would also
hold if neither side landed a critical hit, so each case additionally reads, from the simulator's own replies:
- which critical row its getDamage drew (role and raw value: 'critical' in [0, 16), or 'critical_third' in [0, 3)), and
- its public |-crit| lines and the defender's HP.

Expected thresholds are literals from the Gen 3 table critMult [0, 16, 8, 4, 3, 2]: ratios 1, 2, 3, 5 crit on a [0, 16)
raw below 1, 2, 4, 8; ratio 4 crits exactly on a [0, 3) raw of 0.

Covered: each source alone and in combination, Focus Energy through Baton Pass, W18 x W05 (Arm Thrust, all five hits at
ratio 4 and at ratio 3) and W18 x W22 (a critical hit against a Metal Powder Ditto behind Harden, and the transformed
Ditto that loses the item's effect). Not covered here: the public device path (step_with_public).

    POKEZERO_ENGINE_SHOWDOWN_ROOT=<built December checkout> JAX_PLATFORMS=cpu PYTHONPATH=src:.:tests \
        python -B -m unittest tests.test_gpu_engine_gen3_wave9_showdown
"""
from __future__ import annotations

import copy
import tempfile
import unittest

import test_gpu_engine_gen3_w05_attribution_real as w05
from _showdown_root import engine_showdown_root
from gpu_engine import effect_probe as ep

FOCUS_THEN_ATTACK = [['move 1', 'move 1'], ['move 2', 'move 1']]
ATTACK = [['move 2', 'move 1']]


def attacker(species, ability, gender, move, item='', level=50):
    return w05.mon(species, ability, ['focusenergy', move], level, gender, item)


def farfetchd(move, item=''):
    return attacker("Farfetch'd", 'Keen Eye', 'M', move, item)


def chansey(move, item=''):
    return attacker('Chansey', 'Natural Cure', 'F', move, item)


def ditto(item, move='harden'):
    return w05.mon('Ditto', 'Limber', [move, 'splash'], 100, 'N', item)


class Recorder:
    """The probe's simulator client, keeping each step's replies (run_scenario drops the snapshots of exact steps)."""

    def __init__(self, showdown):
        self.showdown, self.steps = showdown, []

    def ask(self, **command):
        reply = self.showdown.ask(**command)
        if command['cmd'] == 'step':self.steps.append(reply['results'])
        return reply


# (name, lead, Focus Energy first, crit ratio)
STAGES = (
    ('base', farfetchd('scratch'), False, 1),
    ('high_crit_move', farfetchd('slash'), False, 2),
    ('scope_lens', farfetchd('scratch', 'Scope Lens'), False, 2),
    ('focus_energy', farfetchd('scratch'), True, 3),
    ('stick', farfetchd('scratch', 'Stick'), False, 3),
    ('lucky_punch', chansey('scratch', 'Lucky Punch'), False, 3),
    ('stick_wrong_holder', chansey('scratch', 'Stick'), False, 1),
    ('lucky_punch_wrong_holder', farfetchd('scratch', 'Lucky Punch'), False, 1),
    ('focus_energy_scope_lens', farfetchd('scratch', 'Scope Lens'), True, 4),
    ('focus_energy_high_crit_move', farfetchd('slash'), True, 4),
    ('stick_high_crit_move', farfetchd('slash', 'Stick'), False, 4),
    ('lucky_punch_high_crit_move', chansey('slash', 'Lucky Punch'), False, 4),
    ('focus_energy_stick', farfetchd('scratch', 'Stick'), True, 5),
    ('focus_energy_lucky_punch', chansey('scratch', 'Lucky Punch'), True, 5),
    ('clamped_above_five', farfetchd('slash', 'Stick'), True, 5),
)
THRESHOLD = {1: 1, 2: 2, 3: 4, 5: 8}


@unittest.skipUnless(w05.NODE and w05.HAS_JAX, 'requires node and JAX')
class Wave9SimulatorTests(unittest.TestCase):
    LANES = 4

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory(prefix='wave9-showdown-')
        cls.addClassCleanup(cls.tmp.cleanup)
        cls.metadata = w05.december_pool(cls.tmp.name)
        cls.engine = ep.Engine(cls.metadata, lanes=cls.LANES)
        cls.showdown = ep.Showdown(w05.NODE, str(engine_showdown_root()))
        cls.addClassCleanup(cls.showdown.close)

    def play(self, name, lead, foe, script, *, tape=None, axes=(), require=(), bench=None):
        """One scenario, required exact on every lane and step. Per lane: the attacker's critical rows of the last step
        as (role, raw), the number of |-crit| lines on the defender, the defender's HP lost, and the probe record."""
        teams = [w05.six(lead), w05.six(foe)]
        if bench is not None:teams[0][1] = copy.deepcopy(bench)
        scenario = dict(schema=ep.SCENARIO_SCHEMA, move=name, format=ep.SLEEP_CLAUSE_FORMAT, seed=[1, 2, 3, 4],
                        teams=teams, script=script, tape=dict(tape or {}),
                        axes=[dict(name=field, field=field, values=list(values)) for field, values in axes],
                        require_fields=list(require), expect=dict(exact=True))
        recorder = Recorder(self.showdown)
        result = ep.run_scenario(scenario, self.engine, recorder, self.metadata)
        self.assertEqual([r['status'] for r in result['results']], ['EXACT'] * result['cases'],
                         [(r['case_id'], r['diff_fields'], r['steps'][-1:]) for r in result['results']])
        lanes = []
        for lane, record in enumerate(result['results']):
            self.assertEqual(len(record['steps']), len(script), 'the battle ended before the attack')
            snapshot = recorder.steps[-1][lane]['snapshot']
            target = snapshot['sides'][1]['mons'][0]
            self.assertGreater(target['hp'], 0, 'a knockout hides the damage')
            crit_line = f"|-crit|p2a: {foe['species']}"
            lanes.append(dict(
                rows=[(role, raw) for role, side, raw in record['steps'][-1]['coupled']
                      if side == 0 and role.startswith('critical')],
                crits=sum(line == crit_line for line in snapshot['log_tail']),
                damage=target['maxhp'] - target['hp'], record=record))
        return lanes

    def test_every_critical_stage(self):
        for name, lead, focus, ratio in STAGES:
            with self.subTest(stage=name):
                script = FOCUS_THEN_ATTACK if focus else ATTACK
                if ratio == 4:
                    # draws.0.4 = 0 would be a critical hit at every [0, 16) ratio: ratio 4 must not read it.
                    lanes = self.play(f'w18_{name}', lead, w05.SNORLAX, script, tape={'draws.0.4': 0},
                                      axes=[('crit_third.0.0', (0, 1, 2))])
                    self.assertEqual([x['rows'] for x in lanes], [[('critical_third', raw)] for raw in (0, 1, 2)])
                    self.assertEqual([x['crits'] for x in lanes], [1, 0, 0])
                    self.assertGreater(lanes[0]['damage'], lanes[1]['damage'])
                    self.assertEqual(lanes[1]['damage'], lanes[2]['damage'])
                else:
                    last, first = THRESHOLD[ratio] - 1, THRESHOLD[ratio]
                    # crit_third = 0 would be a ratio-4 critical hit: the other ratios must not read it.
                    lanes = self.play(f'w18_{name}', lead, w05.SNORLAX, script, tape={'crit_third.0.0': 0},
                                      axes=[('draws.0.4', (last, first))])
                    self.assertEqual([x['rows'] for x in lanes], [[('critical', last)], [('critical', first)]])
                    self.assertEqual([x['crits'] for x in lanes], [1, 0])
                    self.assertGreater(lanes[0]['damage'], lanes[1]['damage'])

    def test_baton_pass_carries_focus_energy(self):
        """The recipient's own Scope Lens (+1) reaches ratio 4 only with the passed Focus Energy (+2)."""
        passer = w05.mon("Farfetch'd", 'Keen Eye', ['focusenergy', 'batonpass'], 50, 'M')
        recipient = w05.mon('Machamp', 'Guts', ['scratch'], 50, 'M', 'Scope Lens')
        script = [['move 1', 'move 1'], ['move 2', 'move 1'], ['switch 2', ''], ['move 1', 'move 1']]
        lanes = self.play('w18_baton_pass', passer, w05.SNORLAX, script, bench=recipient,
                          axes=[('crit_third.0.0', (0, 1))])
        self.assertEqual([x['rows'] for x in lanes], [[('critical_third', 0)], [('critical_third', 1)]])
        self.assertEqual([x['crits'] for x in lanes], [1, 0])

    def test_an_ordinary_switch_clears_focus_energy(self):
        """The control: the same recipient after an ordinary switch is at ratio 2."""
        lead = w05.mon("Farfetch'd", 'Keen Eye', ['focusenergy', 'splash'], 50, 'M')
        recipient = w05.mon('Machamp', 'Guts', ['scratch'], 50, 'M', 'Scope Lens')
        script = [['move 1', 'move 1'], ['switch 2', 'move 1'], ['move 1', 'move 1']]
        lanes = self.play('w18_switch_clears', lead, w05.SNORLAX, script, bench=recipient,
                          tape={'crit_third.0.0': 0}, axes=[('draws.0.4', (1, 2))])
        self.assertEqual([x['rows'] for x in lanes], [[('critical', 1)], [('critical', 2)]])
        self.assertEqual([x['crits'] for x in lanes], [1, 0])

    # W18 x W05

    def arm_thrust(self, name, item, tape, axes):
        lead = attacker('Hariyama', 'Thick Fat', 'M', 'armthrust', item)
        # multihit column 0 = 7: five hits.
        lanes = self.play(name, lead, w05.SNORLAX, FOCUS_THEN_ATTACK, tape={'multihit.0.0': 7, **tape}, axes=axes,
                          require=['multihit'])
        for lane in lanes:
            uses = lane['record']['steps'][-1].get('multihit') or []
            self.assertEqual(len(uses), 1, 'a zero-length attribution is not evidence')
            self.assertEqual((uses[0]['side'], uses[0]['move'], uses[0]['executed']), (0, 'armthrust', 5))
            lane['by_hit'] = [tuple(row) for row in uses[0]['rows'] if row[1].startswith('critical')]
        return lanes

    def test_every_hit_reads_its_own_crit_third_column(self):
        # Every [0, 16) critical roll is 0: a hit that wrongly read one would crit.
        never_read = {'draws.0.4': 0, 'effect.0.0': 0, 'multihit.0.1': 0, 'multihit.0.3': 0, 'multihit.0.5': 0}
        damages = {}
        for first, second in ((1, 2), (3, 4), (5, 1)):
            with self.subTest(hits=(first, second)):
                lanes = self.arm_thrust(f'w18_w05_ratio4_{first}_{second}', 'Scope Lens', never_read,
                                        [(f'crit_third.0.{first - 1}', (0, 1)), (f'crit_third.0.{second - 1}', (0, 1))])
                for lane, (a, b) in zip(lanes, ((0, 0), (0, 1), (1, 0), (1, 1))):
                    raws = {hit: 1 for hit in range(1, 6)}
                    raws.update({first: a, second: b})
                    self.assertEqual(lane['by_hit'], [(hit, 'critical_third', raws[hit]) for hit in range(1, 6)])
                    self.assertEqual(lane['crits'], (a == 0) + (b == 0))
                    damages.setdefault(lane['crits'], set()).add(lane['damage'])
        # Every hit has the same damage roll here, so the total depends only on how many hits crit.
        self.assertEqual({k: len(v) for k, v in damages.items()}, {0: 1, 1: 1, 2: 1})
        self.assertLess(max(damages[0]), min(damages[1]))
        self.assertLess(max(damages[1]), min(damages[2]))

    def test_ratio_three_applies_to_every_hit(self):
        """Focus Energy alone: threshold 4 on hit 1 (draws), hit 2 (effect) and hits 3-5 (the multihit bank)."""
        lanes = self.arm_thrust('w18_w05_ratio3', '',
                                {'draws.0.4': 4, 'multihit.0.3': 3, 'multihit.0.5': 4,
                                 **{f'crit_third.0.{hit}': 0 for hit in range(5)}},
                                [('effect.0.0', (3, 4)), ('multihit.0.1', (3, 4))])
        for lane, (second, third) in zip(lanes, ((3, 3), (3, 4), (4, 3), (4, 4))):
            raws = [4, second, third, 3, 4]
            roles = ['critical', 'critical_hit2', 'critical_hit3', 'critical_hit4', 'critical_hit5']
            self.assertEqual(lane['by_hit'], [(k + 1, roles[k], raws[k]) for k in range(5)])
            self.assertEqual(lane['crits'], sum(raw < 4 for raw in raws))

    # W18 x W22

    def crit_pair(self, name, foe, script, require=()):
        """(critical damage, ordinary damage) of a ratio-4 Scratch into `foe`, at one damage roll."""
        lanes = self.play(name, farfetchd('scratch', 'Scope Lens'), foe, script, axes=[('crit_third.0.0', (0, 1))],
                          require=require)
        self.assertEqual([x['rows'] for x in lanes], [[('critical_third', 0)], [('critical_third', 1)]])
        self.assertEqual([x['crits'] for x in lanes], [1, 0])
        self.assertGreater(lanes[0]['damage'], lanes[1]['damage'])
        return lanes[0]['damage'], lanes[1]['damage']

    def test_a_crit_ignores_harden_but_not_metal_powder(self):
        harden = [['move 1', 'move 1'], ['move 2', 'move 2']]
        plain = [['move 1', 'move 2'], ['move 2', 'move 2']]
        powder_boosted = self.crit_pair('w22_powder_harden', ditto('Metal Powder'), harden)
        powder = self.crit_pair('w22_powder', ditto('Metal Powder'), plain)
        bare = self.crit_pair('w22_bare', ditto(''), plain)
        self.assertEqual(powder_boosted[0], powder[0], 'the critical hit must ignore the Defense stage')
        self.assertLess(powder_boosted[1], powder[1], 'the ordinary hit must read the Defense stage')
        self.assertLess(powder[0], bare[0], 'Metal Powder must survive the critical hit')
        self.assertLess(powder[1], bare[1])

    def test_a_transformed_ditto_loses_metal_powder(self):
        script = [['move 1', 'move 1'], ['move 2', 'move 1']]
        powder = self.crit_pair('w22_transformed_powder', ditto('Metal Powder', 'transform'), script, ['transform'])
        bare = self.crit_pair('w22_transformed_bare', ditto('', 'transform'), script, ['transform'])
        self.assertEqual(powder, bare)


if __name__ == '__main__':
    unittest.main()
