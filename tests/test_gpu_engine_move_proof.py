"""The differential move-proof harness (gpu_engine/move_proof.py): its pure parts, on synthetic Showdown facts.

Light by design: no simulator, no engine step. The two-engine runs themselves (a correct table row proves, a wrong one
fails) are measured on the cluster and quoted in the records under gpu_engine/move_proofs.
"""
import copy
import json
from pathlib import Path
import unittest

from gpu_engine import move_proof as mp

ROOT = Path(__file__).resolve().parents[1]


def facts():
    def move(id, type, category, power, accuracy=100, secondaries=(), target='normal', flags=None, **kw):
        out = dict(id=id, name=id.title(), type=type, category=category, basePower=power, accuracy=accuracy,
                   priority=0, pp=10, target=target, flags=flags or {'protect': 1}, status=None, volatileStatus=None,
                   boosts=None, self=None, secondaries=list(secondaries), critRatio=1, multihit=None, recoil=None,
                   drain=None, ohko=False, damage=None, weather=None, selfSwitch=None, forceSwitch=False, heal=None)
        out.update(kw)
        return out
    moves = {m['id']: m for m in [
        move('mudslap', 'Ground', 'Special', 20, secondaries=[dict(chance=100, status=None, volatileStatus=None,
             boosts={'accuracy': -1}, self=None)]),
        move('waterpulse', 'Water', 'Special', 60, secondaries=[dict(chance=20, status=None,
             volatileStatus='confusion', boosts=None, self=None)]),
        move('leer', 'Normal', 'Status', 0, boosts={'def': -1}),
        move('swagger', 'Normal', 'Status', 0, accuracy=90, volatileStatus='confusion', boosts={'atk': 2}),
        move('tackle', 'Normal', 'Physical', 35, flags={'contact': 1, 'protect': 1}),
        move('surf', 'Water', 'Special', 95), move('earthquake', 'Ground', 'Physical', 100),
        move('substitute', 'Normal', 'Status', 0, target='self'), move('protect', 'Normal', 'Status', 0, target='self'),
        move('roar', 'Normal', 'Status', 0), move('thunderbolt', 'Electric', 'Special', 95),
    ]}
    chart = {t: {} for t in ('normal', 'water', 'ground', 'electric', 'ghost', 'flying', 'grass', 'fire')}
    chart['ghost'] = {'Normal': 3}; chart['flying'] = {'Ground': 3}; chart['grass'] = {'Water': 2, 'Ground': 2}
    chart['fire'] = {'Water': 1, 'Ground': 1}; chart['water'] = {'Water': 2}
    names = [('z', ['Normal'], 'Run Away'), ('y', ['Electric'], 'Static'), ('a', ['Normal'], 'Serene Grace'), ('b', ['Water'], 'Torrent'), ('c', ['Ground'], 'Clear Body'),
             ('d', ['Ghost'], 'Levitate'), ('e', ['Flying'], 'Keen Eye'), ('f', ['Grass'], 'Own Tempo'),
             ('g', ['Fire'], 'Shield Dust'), ('h', ['Electric'], 'Compound Eyes'), ('i', ['Water', 'Ground'], 'Water Absorb'),
             ('j', ['Normal'], 'Hyper Cutter'), ('k', ['Fire'], 'White Smoke'), ('l', ['Grass'], 'Inner Focus'),
             ('m', ['Normal'], 'Clear Body'), ('n', ['Normal'], 'Keen Eye'), ('o', ['Normal'], 'Shield Dust'),
             ('p', ['Normal'], 'Levitate'), ('q', ['Normal'], 'Own Tempo'), ('x', ['Normal'], 'Pressure')]
    speeds = {'z': 1, 'x': 999}
    species = {sid: dict(id=sid, name=sid.upper(), types=types, level=80, spe=speeds.get(sid, 10 + n), gender=None, abilities=[ability],
                         legal_abilities=[ability], movepool=['earthquake', 'protect', 'roar', 'surf', 'tackle', 'thunderbolt'])
               for n, (sid, types, ability) in enumerate(names)}
    return dict(moves=moves, species=species, typeChart=chart)


class ScenarioTests(unittest.TestCase):
    def test_deterministic_and_six_member_teams(self):
        a = mp.build_scenarios('waterpulse', facts())
        b = mp.build_scenarios('waterpulse', facts())
        self.assertEqual(json.dumps(a, sort_keys=True), json.dumps(b, sort_keys=True))
        for scenario in a:
            self.assertEqual([len(t) for t in scenario['teams']], [6, 6], scenario['name'])
            for team in scenario['teams']:
                self.assertEqual(len({m['species'] for m in team}), 6, scenario['name'])
                for m in team:
                    self.assertLessEqual(len(m['moves']), 4)
                    self.assertTrue(set(m['moves']) <= set(facts()['moves']))
                    self.assertNotIn('roar', m['moves'])      # excluded filler

    def test_every_member_has_an_explicit_gender(self):
        """Showdown samples an unset gender at battle start (an uncoupled draw when Attract or Cute Charm is present)."""
        for scenario in mp.build_scenarios('mudslap', facts()):
            for team in scenario['teams']:
                self.assertTrue(all(m['gender'] in ('M', 'F', 'N') for m in team), scenario['name'])

    def test_member_drops_a_repeated_move(self):
        f = facts()
        self.assertEqual(mp.member(f, 'a', ['tackle', 'surf', 'tackle'])['moves'], ['tackle', 'surf'])

    def test_move_under_proof_on_the_lead_and_both_seats_in_the_mirror(self):
        scenarios = {s['name']: s for s in mp.build_scenarios('mudslap', facts())}
        self.assertEqual(scenarios['matchups']['teams'][0][0]['moves'][0], 'mudslap')
        mirror = scenarios['mirror_substitute']
        self.assertTrue(all(m['moves'][:2] == ['substitute', 'mudslap'] for m in mirror['teams'][1]))
        self.assertEqual(mirror['opening'], [['', 'move 1']])

    def test_matchups_cover_immunity_and_effectiveness(self):
        labels = {s['name']: s for s in mp.build_scenarios('mudslap', facts())}['matchups']['covers']['defenders']
        self.assertTrue(any(x.startswith('x0 ') for x in labels), labels)      # Flying: immune to Ground
        self.assertTrue(any(x.startswith('x2 ') for x in labels), labels)
        self.assertTrue(any(x.startswith('x0.5 ') for x in labels), labels)

    def test_ability_holders_follow_the_effect(self):
        scenario = {s['name']: s for s in mp.build_scenarios('mudslap', facts())}['abilities']
        drop = scenario['covers']['defenders']
        for ability in ('Shield Dust', 'Clear Body', 'Keen Eye', 'Levitate'):
            self.assertTrue(any(x.startswith(ability) for x in drop), (ability, drop))
        self.assertTrue(any(x.startswith(a) for a in ('White Smoke', 'Hyper Cutter') for x in drop), drop)
        self.assertEqual(len(drop), 6)
        self.assertFalse(any(x.startswith(('Sturdy', 'Wonder Guard')) for x in drop[:5]), drop)   # effect holders first
        confusion = {s['name']: s for s in mp.build_scenarios('waterpulse', facts())}['abilities']['covers']['defenders']
        self.assertTrue(any(x.startswith('Own Tempo') for x in confusion), confusion)

    def test_thresholds_force_both_sides_of_each(self):
        scenarios = {s['name']: s for s in mp.build_scenarios('waterpulse', facts())}
        forced = [c['force'] for c in scenarios['thresholds']['lane_cases']]
        self.assertIn({'secondary.0': 19}, forced)
        self.assertIn({'secondary.0': 20}, forced)
        self.assertIn({'secondary.0': 39}, forced)                       # Serene Grace doubles 20 to 40
        self.assertIn({'secondary.0': 40}, forced)
        self.assertIn({'draws.0.4': 0, 'draws.0.6': 0}, forced)           # critical roll either side of 1/16
        self.assertIn({'draws.0.4': 1, 'draws.0.6': 0}, forced)
        swagger = {s['name']: s for s in mp.build_scenarios('swagger', facts())}['thresholds']['lane_cases']
        self.assertEqual([c['force'] for c in swagger], [{'draws.0.6': 89}, {'draws.0.6': 90}])

    def test_status_move_without_thresholds_has_no_threshold_scenario(self):
        self.assertNotIn('thresholds', [s['name'] for s in mp.build_scenarios('leer', facts())])

    def test_threshold_lane_teams_lead_with_the_case_attacker(self):
        scenario = {s['name']: s for s in mp.build_scenarios('waterpulse', facts())}['thresholds']
        cases = scenario['lane_cases']
        grace = next(i for i, c in enumerate(cases) if c['lead'] != 0)
        teams = mp.lane_teams(scenario, grace)
        self.assertEqual(teams[0][0]['ability'], 'Serene Grace')
        self.assertEqual(sorted(json.dumps(m) for m in teams[0]), sorted(json.dumps(m) for m in scenario['teams'][0]))


class PolicyTests(unittest.TestCase):
    def scenario(self, **kw):
        s = dict(move='mudslap', name='t', policy=dict(prefer=['mudslap', None], p_move=[1.0, 0.0], p_switch=[0.0, 0.0]))
        s.update(kw)
        return s

    def side(self, mask, active=0):
        return dict(mask=mask, active=active)

    def test_prefers_the_move_when_legal(self):
        moves = ['tackle', 'mudslap', 'surf', 'protect']
        self.assertEqual(mp.policy_choice(self.scenario(), 0, 0, 0, self.side([True] * 4 + [True] * 5), moves), 'move 2')

    def test_disabled_move_falls_back_to_a_legal_choice(self):
        moves = ['tackle', 'mudslap', 'surf', 'protect']
        mask = [True, False, False, False] + [False] * 5
        self.assertEqual(mp.policy_choice(self.scenario(), 0, 0, 0, self.side(mask), moves), 'move 1')

    def test_forced_switch_names_the_authored_position(self):
        mask = [False] * 4 + [False, False, True, False, False]       # bench order 0,1,3,4,5 around active 2
        self.assertEqual(mp.policy_choice(self.scenario(), 0, 0, 0, self.side(mask, active=2), ['a'] * 4), 'switch 4')

    def test_not_asked_is_empty_and_choices_are_seeded(self):
        self.assertEqual(mp.policy_choice(self.scenario(), 0, 0, 1, self.side([False] * 9), ['a'] * 4), '')
        s = self.scenario(policy=dict(prefer=[None, None], p_move=[0, 0], p_switch=[0.5, 0.5]))
        mask = [True] * 9
        picks = [mp.policy_choice(s, lane, 3, 0, self.side(mask), ['a', 'b', 'c', 'd']) for lane in range(40)]
        self.assertEqual(picks, [mp.policy_choice(s, lane, 3, 0, self.side(mask), ['a', 'b', 'c', 'd']) for lane in range(40)])
        self.assertGreater(len(set(picks)), 3)

    def test_opening_is_used_when_legal(self):
        s = self.scenario(opening=[['', 'move 1']])
        self.assertEqual(mp.policy_choice(s, 0, 0, 1, self.side([True] * 9), ['substitute', 'b', 'c', 'd']), 'move 1')


class OutcomeTests(unittest.TestCase):
    def test_new_lines_from_sliding_tails(self):
        prev = [f'|l{i}' for i in range(40)]
        cur = prev[5:] + ['|n1', '|n2', '|n3', '|n4', '|n5']
        self.assertEqual(mp.new_lines(prev, cur), (['|n1', '|n2', '|n3', '|n4', '|n5'], False))
        self.assertEqual(mp.new_lines(prev[:10], prev[:12]), (['|l10', '|l11'], False))
        self.assertEqual(mp.new_lines(prev, prev), ([], False))
        self.assertEqual(mp.new_lines(prev, [f'|x{i}' for i in range(40)])[1], True)

    def test_outcomes_attributes_lines_to_the_move(self):
        lines = ['|move|p1a: A|Mud-Slap|p2a: B', '|-damage|p2a: B|80/100', '|-unboost|p2a: B|accuracy|1',
                 '|move|p2a: B|Tackle|p1a: A', '|-damage|p1a: A|90/100', '|move|p1a: A|Mud-Slap|p2a: B', '|-miss|p1a: A|p2a: B',
                 '|move|p1a: A|Mud-Slap|p2a: C', '|-fail|p2a: C|unboost|[from] ability: Keen Eye', '|upkeep', '|-damage|p2a: B|1/100']
        uses, counts = mp.outcomes(lines, 'Mud-Slap')
        self.assertEqual(uses, 3)
        self.assertEqual(counts['-damage'], 1)
        self.assertEqual(counts['-unboost:accuracy'], 1)
        self.assertEqual(counts['-miss'], 1)
        self.assertEqual(counts['-fail:ability'], 1)


class VerdictTests(unittest.TestCase):
    def result(self, name='matchups', counts=None, uses=100, outcomes=None, not_exact=()):
        return dict(name=name, status_counts=counts or {'EXACT': 64}, uses=uses,
                    outcomes={'-miss': 3} if outcomes is None else outcomes,
                    not_exact=list(not_exact), lanes=64, steps=12, requests_compared=700, covers={}, unmapped_volatiles={})

    def test_proven_failed_gap_thin(self):
        move = facts()['moves']['swagger']
        both = [self.result(), self.result('thresholds')]
        self.assertEqual(mp.verdict(move, both)[0], 'PROVEN')
        bad = dict(lane=3, status='MISMATCH', first_divergence=dict(step=2, diffs=[dict(field='1:0:boosts')]))
        value, detail = mp.verdict(move, [self.result(counts={'EXACT': 63, 'MISMATCH': 1}, not_exact=[bad]), self.result('thresholds')])
        self.assertEqual(value, 'FAILED')
        self.assertEqual(detail['first']['first_divergence']['step'], 2)
        self.assertEqual(mp.verdict(move, [self.result(counts={'EXACT': 63, 'UNRESOLVED': 1},
            not_exact=[dict(lane=1, status='UNRESOLVED')]), self.result('thresholds')])[0], 'HARNESS_GAP')
        self.assertEqual(mp.verdict(move, [self.result(uses=10), self.result('thresholds', uses=10)])[0], 'THIN')
        self.assertEqual(mp.verdict(move, [self.result(outcomes={}), self.result('thresholds', outcomes={})])[0], 'THIN')
        self.assertEqual(mp.verdict(move, [self.result()])[0], 'THIN')        # no threshold scenario

    def test_mismatch_outranks_harness_statuses(self):
        move = facts()['moves']['leer']
        bad = dict(lane=0, status='MISMATCH', first_divergence=dict(step=0, diffs=[]))
        value, _ = mp.verdict(move, [self.result(counts={'UNRESOLVED': 1, 'MISMATCH': 1, 'EXACT': 62},
                                                 not_exact=[dict(lane=1, status='UNRESOLVED'), bad])])
        self.assertEqual(value, 'FAILED')


class PatchTests(unittest.TestCase):
    def test_patch_sets_a_table_source_and_restores(self):
        try:
            import jax  # noqa: F401  (gpu_engine.secondary imports jax)
        except ImportError:
            self.skipTest('requires JAX')
        from gpu_engine import secondary
        saved = dict(secondary.EXTRA_CHANCES), secondary.CONFUSION_MOVES
        try:
            mp.apply_patches(['secondary.EXTRA_CHANCES.psybeam=20', 'secondary.CONFUSION_MOVES=["signalbeam"]'])
            self.assertEqual(secondary.EXTRA_CHANCES['psybeam'], 20)
            self.assertEqual(secondary.CONFUSION_MOVES, ('signalbeam',))
        finally:
            secondary.EXTRA_CHANCES.clear();secondary.EXTRA_CHANCES.update(saved[0]);secondary.CONFUSION_MOVES = saved[1]


class RecordTests(unittest.TestCase):
    def test_committed_records_are_proven_and_name_what_they_compared(self):
        for path in sorted((ROOT / 'gpu_engine/move_proofs').glob('*.json')):
            rec = json.loads(path.read_text())
            self.assertEqual(rec['schema'], mp.RECORD_SCHEMA, path.name)
            self.assertEqual(rec['move'], path.stem)
            self.assertIn(rec['verdict'], ('PROVEN',), path.name)
            self.assertEqual(rec['provenance']['patched'], [], path.name)
            self.assertIn(rec['provenance']['backend'], ('cpu', 'gpu'), path.name)
            self.assertTrue(rec['scope'].startswith(f"proven on {rec['provenance']['backend']}"), path.name)
            self.assertGreaterEqual(rec['compared']['uses'], mp.MIN_USES, path.name)
            self.assertTrue(rec['compared']['scenarios'] and rec['not_compared'], path.name)


if __name__ == '__main__':
    unittest.main()
