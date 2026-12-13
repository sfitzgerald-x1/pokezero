"""The differential move-proof harness (gpu_engine/move_proof.py, move_proof_contract.py): its pure parts, on synthetic
simulator facts and protocol lines.

Light by design: no simulator, no engine step. The two-engine runs (exact lanes, coverage counted from the simulator's
protocol, the self-mutation leg) are measured on the cluster and quoted in the records under gpu_engine/move_proofs;
the last test reads those records and checks that every verdict is the one its own requirements earn.
"""
from collections import Counter
import json
from pathlib import Path
import unittest

from gpu_engine import move_proof as mp
from gpu_engine import move_proof_contract as mc

ROOT = Path(__file__).resolve().parents[1]


def facts():
    def move(id, type, category, power, accuracy=100, secondaries=(), target='normal', flags=None, **kw):
        out = dict(id=id, name=id.title(), type=type, category=category, basePower=power, accuracy=accuracy,
                   priority=0, pp=10, target=target, flags=flags or {'protect': 1}, status=None, volatileStatus=None,
                   boosts=None, self=None, secondaries=list(secondaries), critRatio=1, multihit=None, recoil=None,
                   drain=None, ohko=False, damage=None, weather=None, sideCondition=None, slotCondition=None,
                   pseudoWeather=None, ignoreImmunity=None, selfSwitch=None, forceSwitch=False, heal=None)
        out.update(kw)
        return out
    sec = lambda chance, **kw: dict(dict(chance=chance, status=None, volatileStatus=None, boosts=None, self=None), **kw)
    moves = {m['id']: m for m in [
        move('mudslap', 'Ground', 'Special', 20, secondaries=[sec(100, boosts={'accuracy': -1})]),
        move('waterpulse', 'Water', 'Special', 60, secondaries=[sec(20, volatileStatus='confusion')]),
        move('blizzard', 'Ice', 'Special', 120, accuracy=70, secondaries=[sec(10, status='frz')]),
        move('leer', 'Normal', 'Status', 0, boosts={'def': -1}),
        move('swagger', 'Normal', 'Status', 0, accuracy=90, volatileStatus='confusion', boosts={'atk': 2}),
        move('tackle', 'Normal', 'Physical', 35, flags={'contact': 1, 'protect': 1}),
        move('surf', 'Water', 'Special', 95), move('earthquake', 'Ground', 'Physical', 100),
        move('substitute', 'Normal', 'Status', 0, target='self'), move('protect', 'Normal', 'Status', 0, target='self'),
        move('psybeam', 'Psychic', 'Special', 65, secondaries=[sec(10, volatileStatus='confusion')]),
        move('reflect', 'Psychic', 'Status', 0, target='allySide', sideCondition='reflect'),
        move('thunderbolt', 'Electric', 'Special', 95), move('flash', 'Normal', 'Status', 0, accuracy=70, boosts={'accuracy': -1}),
    ]}
    chart = {t.lower(): {} for t in mc.GEN3_TYPES}
    chart['ghost'] = {'Normal': 3}; chart['flying'] = {'Ground': 3}; chart['grass'] = {'Water': 2, 'Ground': 2}
    chart['fire'] = {'Water': 1, 'Ground': 1, 'brn': 3}; chart['water'] = {'Water': 2}; chart['ice'] = {'frz': 3}
    names = [('z', ['Normal'], 'Run Away'), ('a', ['Normal'], 'Serene Grace'), ('b', ['Water'], 'Torrent'),
             ('c', ['Ground'], 'Clear Body'), ('d', ['Ghost'], 'Levitate'), ('e', ['Flying'], 'Keen Eye'),
             ('f', ['Grass'], 'Own Tempo'), ('g', ['Fire'], 'Shield Dust'), ('h', ['Electric'], 'Compound Eyes'),
             ('i', ['Water', 'Ground'], 'Water Absorb'), ('j', ['Normal'], 'Hyper Cutter'), ('k', ['Ice'], 'Magma Armor'),
             ('m', ['Normal'], 'Inner Focus'), ('n', ['Psychic'], 'Synchronize'), ('o', ['Normal'], 'Thick Fat'),
             ('p', ['Normal'], 'Pressure'), ('q', ['Normal'], 'Early Bird'), ('r', ['Normal'], 'Sturdy')]
    species = {sid: dict(id=sid, name=sid.upper(), base=sid.upper(), types=types, level=80, spe=10 + n, bulk=300 + n,
                         gender=None, abilities=[ability], legal_abilities=[ability],
                         movepool=['earthquake', 'protect', 'substitute', 'surf', 'tackle', 'thunderbolt', 'psybeam'])
               for n, (sid, types, ability) in enumerate(names)}
    abilities = {a.lower().replace(' ', ''): dict(id=a.lower().replace(' ', ''), name=a, handlers={}, immune_to=[])
                 for _, _, a in names}
    abilities['owntempo']['handlers'] = {'onHit': "onHit(t,s,m){ this.add('-immune', t, 'confusion') }",
                                         'onTryAddVolatile': 'x'}
    interactions = {
        'swagger': [dict(kind='ability', id='owntempo', name='Own Tempo', side='defender',
                         why=['onHit', 'onTryAddVolatile(confusion)']),
                    dict(kind='ability', id='compoundeyes', name='Compound Eyes', side='attacker', why=['onSourceModifyAccuracy']),
                    dict(kind='ability', id='notinformat', name='Not In Format', side='defender', why=['onTryHit']),
                    dict(kind='item', id='brightpowder', name='BrightPowder', side='defender', why=['onModifyAccuracy'])],
        'blizzard': [dict(kind='ability', id='magmaarmor', name='Magma Armor', side='defender', why=['onUpdate', 'onImmunity(frz)']),
                     dict(kind='ability', id='serenegrace', name='Serene Grace', side='attacker', why=['onModifyMove']),
                     dict(kind='ability', id='shielddust', name='Shield Dust', side='defender', why=['onModifySecondaries'])],
        'leer': [dict(kind='ability', id='clearbody', name='Clear Body', side='defender', why=['onTryBoost[def]']),
                 dict(kind='ability', id='hypercutter', name='Hyper Cutter', side='defender', why=['onTryBoost'])],
    }
    for m in moves:interactions.setdefault(m, [])
    return dict(moves=moves, species=species, typeChart=chart, abilities=abilities, items={},
                interactions=interactions, formatAbilities=sorted(abilities), formatItems=['lumberry'])


VOCAB_ABILITIES = {a for a in facts()['abilities']}


def contract(move, f=None):
    f = f or facts()
    c = mc.interaction_contract(f['moves'][move], f, abilities=VOCAB_ABILITIES, items={'lumberry'},
                                holders=lambda a: mp.holders_of(f, a, move))
    for e in c:e['move_type'] = f['moves'][move]['type']
    return c


class ContractTests(unittest.TestCase):
    def test_simulator_interactions_enter_only_inside_the_format(self):
        ids = {e['id'] for e in contract('swagger')}
        self.assertIn('ability:owntempo:defender', ids)
        self.assertIn('ability:compoundeyes:attacker', ids)
        self.assertNotIn('ability:notinformat:defender', ids)
        self.assertNotIn('item:brightpowder:defender', ids)
        f = facts()
        self.assertEqual(mc.out_of_format(f['moves']['swagger'], f, abilities=VOCAB_ABILITIES, items={'lumberry'}),
                         ['ability Not In Format (defender)', 'item BrightPowder (defender)'])

    def test_types_volatiles_and_states_from_the_move_data(self):
        ids = {e['id'] for e in contract('blizzard')}
        self.assertIn('type:ice:frz', ids)                       # the type chart: Ice cannot be frozen
        self.assertIn('volatile:substitute', ids)
        self.assertIn('volatile:protect', ids)
        self.assertIn('state:has-status:frz', ids)
        ids = {e['id'] for e in contract('tackle')}
        self.assertIn('type:ghost:immune', ids)
        self.assertNotIn('state:has-status:frz', ids)
        self.assertIn('state:stage-limit:def', {e['id'] for e in contract('leer')})
        self.assertEqual([e['id'] for e in contract('substitute')], [])   # a self move meets no defender

    def test_blockers_read_the_handlers(self):
        b = mc.blockers_from_contract(contract('blizzard'))
        self.assertIn('magmaarmor', b['frz'])
        self.assertIn('shielddust', b['frz'])
        self.assertIn('Ice', b['type:frz'])
        b = mc.blockers_from_contract(contract('leer'))
        self.assertEqual(b['drop:def'], {'clearbody'})           # Hyper Cutter deleted nothing for Leer

    def test_defining_state(self):
        f = facts()
        self.assertEqual(mc.defining_state(f['moves']['swagger']), [('volatile confusion', True)])
        self.assertEqual(mc.defining_state(f['moves']['reflect']), [('side condition reflect', False)])
        self.assertFalse(mc.filler_allowed(f['moves']['reflect']))
        self.assertEqual(mc.defining_state(dict(f['moves']['protect'], volatileStatus='protect')),
                         [('volatile protect', True), ('stall counter', True)])


class ScenarioTests(unittest.TestCase):
    def scenarios(self, move):
        return mp.build_scenarios(move, facts(), contract(move))

    def test_deterministic_and_six_member_sides_without_a_repeated_base_species(self):
        a, b = self.scenarios('blizzard'), self.scenarios('blizzard')
        self.assertEqual(json.dumps(a, sort_keys=True), json.dumps(b, sort_keys=True))
        for s in a:
            for lane in range(s['lanes']):
                teams = mp.lane_teams(s, lane)
                for team in teams:
                    self.assertTrue(1 <= len(team) <= 6, s['name'])
                    self.assertEqual(len({m['species'] for m in team}), len(team), s['name'])
                    self.assertTrue(all(m['gender'] in ('M', 'F', 'N') for m in team))

    def test_every_placeable_contract_entry_has_its_own_lanes(self):
        c = contract('blizzard')
        cases = [x for s in self.scenarios('blizzard') if s['name'].startswith('contract_') for x in s['lane_cases']]
        covered = {e for x in cases for e in x['entries']}
        for e in c:
            if e['placeable']:self.assertIn(e['id'], covered)

    def test_defender_holder_leads_side_one_with_the_roll_forced(self):
        cases = {x['label']: x for s in self.scenarios('blizzard') for x in s.get('lane_cases', [])}
        magma = cases['ability:magmaarmor:defender']
        self.assertEqual(magma['teams'][1][0]['ability'], 'Magma Armor')
        self.assertEqual(magma['force']['secondary.0'], 0)
        self.assertEqual(magma['force']['draws.0.6'], 0)
        ice = cases['type:ice:frz']
        self.assertIn('Ice', facts()['species'][ice['teams'][1][0]['species'].lower()]['types'])
        grace = [k for k in cases if k.startswith('ability:serenegrace:attacker')]
        self.assertTrue(grace)
        self.assertEqual(cases[grace[0]]['teams'][0][0]['ability'], 'Serene Grace')

    def test_no_scenario_exceeds_the_lane_batch(self):
        for lanes in (2, 4, 16, 64):
            for s in mp.build_scenarios('blizzard', facts(), contract('blizzard'), lanes=lanes):
                self.assertLessEqual(s['lanes'], lanes, (lanes, s['name']))

    def test_threshold_defender_is_eligible(self):
        th = next(s for s in self.scenarios('blizzard') if s['name'] == 'thresholds')
        labels = [x['label'] for x in th['lane_cases']]
        for want in ('status:frz<10', 'status:frz>=10', 'accuracy<70', 'accuracy>=70', 'crit<1', 'crit>=1'):
            self.assertIn(want, labels)
        self.assertTrue(any('(Serene Grace)' in x for x in labels))
        f = facts()
        for x in th['lane_cases']:
            d = x['teams'][1][0]
            sid = d['species'].lower()
            self.assertEqual(mp.effectiveness(f, 'Ice', f['species'][sid]['types']), 1.0)
            self.assertNotIn(d['ability'], ('Magma Armor', 'Shield Dust'))
            self.assertNotIn('Ice', f['species'][sid]['types'])

    def test_negative_controls_for_a_revealing_ability(self):
        labels = {x['label'] for s in self.scenarios('swagger') for x in s.get('lane_cases', [])}
        for tag in ('protect', 'substitute', 'miss', 'secondary-control'):
            self.assertIn(f'ability:owntempo:defender+{tag}', labels)
        self.assertEqual(mp.secondary_control(facts()['moves']['swagger'], facts()), 'psybeam')

    def test_matchup_lead_rotates(self):
        m = next(s for s in self.scenarios('tackle') if s['name'] == 'matchups')
        leads = {x['teams'][1][0]['species'] for x in m['lane_cases']}
        self.assertEqual(len(leads), len(m['lane_cases']))


class PolicyTests(unittest.TestCase):
    scenario = dict(move='tackle', name='t', policy=dict(prefer=['tackle', None], p_move=[1.0, 0.0], p_switch=[0.0, 0.0]),
                    lane_cases=[dict(label='c', entries=[], teams=[], force={}, script={0: ['', 'move:protect']})])
    side = dict(active=0, mask=[True, True, True, True, True, True, False, False, False])

    def test_prefers_the_move_and_resolves_scripts_by_move_id(self):
        self.assertEqual(mp.policy_choice(self.scenario, 0, 1, 0, self.side, ['surf', 'tackle', 'protect', 'roar']), 'move 2')
        self.assertEqual(mp.policy_choice(self.scenario, 0, 0, 1, self.side, ['surf', 'tackle', 'protect', 'roar']), 'move 3')

    def test_not_asked_is_empty(self):
        self.assertEqual(mp.policy_choice(self.scenario, 0, 0, 0, dict(self.side, mask=[False] * 9), ['tackle']), '')


def use_lines(*lines, after=()):
    return dict(user='p1a: A', target='p2a: B', lines=list(lines), after=list(after))


def mon(status='', boosts=None, ability='runaway', types=('normal',), volatiles=None):
    return dict(status=status, boosts=boosts or [0] * 7, volatiles=volatiles or {}, item='',
                transform=dict(ability=ability, types=list(types)))


class ProtocolTests(unittest.TestCase):
    def test_new_lines_from_sliding_tails(self):
        self.assertEqual(mp.new_lines(['a', 'b'], ['b', 'c']), (['c'], False))
        self.assertEqual(mp.new_lines(None, ['a']), (['a'], False))

    def test_parse_uses_splits_at_the_next_move_and_keeps_the_turn(self):
        lines = ['|move|p1a: A|Waterpulse|p2a: B', '|-damage|p2a: B|50/100', '|move|p2a: B|Surf|p1a: A',
                 '|-damage|p1a: A|10/100', '|turn|3']
        uses = mc.parse_uses(lines, 'Waterpulse')
        self.assertEqual(len(uses), 1)
        self.assertEqual(uses[0]['lines'], ['|-damage|p2a: B|50/100'])
        self.assertIn('|move|p2a: B|Surf|p1a: A', uses[0]['after'])

    def test_status_applied_and_eligible_non_application(self):
        m = facts()['moves']['blizzard']
        hit = mc.classify_use(use_lines('|-damage|p2a: B|50/100', '|-status|p2a: B|frz'), m, mon(), mon(), {})
        self.assertTrue(hit['hit'] and hit['applied']['status:frz'] and hit['eligible']['status:frz'])
        no = mc.classify_use(use_lines('|-damage|p2a: B|50/100'), m, mon(), mon(), {})
        self.assertTrue(no['eligible']['status:frz'] and not no['applied']['status:frz'])
        already = mc.classify_use(use_lines('|-damage|p2a: B|50/100'), m, mon(status='par'), mon(), {})
        self.assertFalse(already['eligible']['status:frz'])
        b = mc.blockers_from_contract(contract('blizzard'))
        self.assertFalse(mc.classify_use(use_lines('|-damage|p2a: B|50/100'), m, mon(ability='magmaarmor'), mon(), b)['eligible']['status:frz'])
        self.assertFalse(mc.classify_use(use_lines('|-damage|p2a: B|50/100'), m, mon(types=['ice']), mon(), b)['eligible']['status:frz'])

    def test_miss_protect_substitute_and_immunity_are_not_hits(self):
        m = facts()['moves']['tackle']
        self.assertTrue(mc.classify_use(use_lines('|-miss|p1a: A|p2a: B'), m, mon(), mon(), {})['missed'])
        self.assertTrue(mc.classify_use(use_lines('|-activate|p2a: B|move: Protect'), m, mon(), mon(), {})['protected'])
        self.assertTrue(mc.classify_use(use_lines('|-activate|p2a: B|Substitute|[damage]'), m, mon(), mon(), {})['substitute'])
        self.assertTrue(mc.classify_use(use_lines('|-immune|p2a: B'), m, mon(), mon(), {})['immune'])
        for out in (mc.classify_use(use_lines(x), m, mon(), mon(), {}) for x in
                    ('|-miss|p1a: A|p2a: B', '|-activate|p2a: B|move: Protect', '|-immune|p2a: B')):
            self.assertFalse(out['hit'])

    def test_own_tempo_reveal_and_a_blocked_drop(self):
        m = facts()['moves']['swagger']
        out = mc.classify_use(use_lines('|-boost|p2a: B|atk|2', '|-immune|p2a: B|confusion|[from] ability: Own Tempo'),
                              m, mon(ability='owntempo'), mon(), mc.blockers_from_contract(contract('swagger')))
        self.assertEqual(out['revealed'], ['Own Tempo'])
        self.assertTrue(out['applied']['boost:atk+2'])
        self.assertFalse(out['eligible']['volatile:confusion'])
        leer = facts()['moves']['leer']
        out = mc.classify_use(use_lines('|-fail|p2a: B|unboost|Defense|[from] ability: Clear Body'), leer,
                              mon(ability='clearbody'), mon(), mc.blockers_from_contract(contract('leer')))
        self.assertTrue(out['hit'])
        self.assertFalse(out['eligible']['boost:def-1'])
        self.assertFalse(mc.classify_use(use_lines(), leer, mon(boosts=[0, -6, 0, 0, 0, 0, 0]), mon(), {})['eligible']['boost:def-1'])

    def test_flinch_counts_only_when_the_target_could_move(self):
        m = dict(facts()['moves']['tackle'], secondaries=[dict(chance=30, status=None, volatileStatus='flinch', boosts=None, self=None)])
        got = mc.classify_use(use_lines('|-damage|p2a: B|5/100', after=['|cant|p2a: B|flinch']), m, mon(), mon(), {})
        self.assertTrue(got['applied']['volatile:flinch'] and got['eligible']['volatile:flinch'])
        moved = mc.classify_use(use_lines('|-damage|p2a: B|5/100', after=['|move|p2a: B|Surf|p1a: A']), m, mon(), mon(), {})
        self.assertTrue(moved['eligible']['volatile:flinch'] and not moved['applied']['volatile:flinch'])
        slower = mc.classify_use(use_lines('|-damage|p2a: B|5/100'), m, mon(), mon(), {})
        self.assertFalse(slower['eligible']['volatile:flinch'])

    def test_encounters(self):
        c = contract('swagger')
        out = dict(protected=True, substitute=False, missed=False)
        met = mp.encounters(c, None, out, mon(ability='owntempo'), mon())
        self.assertIn('ability:owntempo:defender', met)
        self.assertIn('ability:owntempo:defender+protect', met)
        self.assertIn('volatile:protect', met)
        self.assertIn('ability:owntempo:defender+secondary-control',
                      mp.encounters(c, None, out, mon(ability='owntempo'), mon(), control=True))


class VerdictTests(unittest.TestCase):
    def coverage(self, **kw):
        cov = mc.new_coverage()
        cov.update(uses=200, hits=150)
        for k, v in kw.items():cov[k] = v
        return cov

    def test_a_threshold_side_never_consumed_is_thin(self):
        m = facts()['moves']['waterpulse']
        cases = mc.threshold_cases(m, 1)
        cov = self.coverage(applied=Counter({'volatile:confusion': 10}), eligible_not_applied=Counter({'volatile:confusion': 10}))
        reqs = mc.requirements(m, [], cov, {'matchups': 10}, cases=cases, mutations=[])
        state, why = mc.state_verdict({'EXACT': 64}, reqs, Counter(), [])
        self.assertEqual(state, 'THIN')
        self.assertTrue(any('threshold volatile:confusion<20' in w for w in why))

    def test_a_surviving_self_mutation_blocks_proven(self):
        m = facts()['moves']['tackle']
        reqs = mc.requirements(m, [], self.coverage(), {'matchups': 10}, cases=[],
                               mutations=[dict(entry='ability:x', detected=False, detail='SURVIVED'),
                                          dict(entry='ability:y', detected=None),
                                          dict(entry='row .encore.allowed_last', detected=False, blocking=False)])
        self.assertEqual([n for n, ok, _ in reqs if not ok], ['self-test ability:x'])
        self.assertEqual(mc.state_verdict({'EXACT': 64}, reqs, Counter(), [])[0], 'THIN')
        reqs = mc.requirements(m, [], self.coverage(), {'matchups': 10}, cases=[], mutations=[dict(entry='a', detected=True)])
        self.assertEqual(mc.state_verdict({'EXACT': 64}, reqs, Counter(), []), ('PROVEN', []))

    def test_failed_outranks_gaps_and_gaps_outrank_thin(self):
        reqs = [('uses', False, '1 use')]
        self.assertEqual(mc.state_verdict({'EXACT': 1, 'MISMATCH': 1, 'UNRESOLVED': 1}, reqs, Counter(), [])[0], 'FAILED')
        self.assertEqual(mc.state_verdict({'EXACT': 1}, reqs, Counter({'lockedmove': 3}), [])[0], 'HARNESS_GAP')
        self.assertEqual(mc.state_verdict({'EXACT': 1}, reqs, Counter(), [('side condition reflect', False)])[0], 'HARNESS_GAP')
        self.assertEqual(mc.state_verdict({'EXACT': 1}, reqs, Counter(), [])[0], 'THIN')

    def test_a_documented_difference_class_neither_proves_nor_fails(self):
        reqs = [('uses', True, '200 uses')]
        self.assertEqual(mc.state_verdict({'EXACT': 60, 'DEFERRED:CC-FAINT': 4}, reqs, Counter(), [])[0], 'PROVEN')
        self.assertEqual(mc.state_verdict({'EXACT': 60, 'DEFERRED:CC-FAINT': 3, 'MISMATCH': 1}, reqs, Counter(), [])[0], 'FAILED')
        self.assertIn('CC-FAINT', mp.DEFERRED_CLASSES)

    def test_public_verdict(self):
        self.assertEqual(mc.public_verdict({}), 'NOT_RUN')
        self.assertEqual(mc.public_verdict({'EXACT': 4}), 'DEVICE_CONFIRMED')
        self.assertEqual(mc.public_verdict({'EXACT': 3, 'MISMATCH': 1}), 'FAILED')
        self.assertEqual(mc.public_verdict({'EXACT': 3, 'B2_LIMIT': 1}), 'OPEN')
        self.assertEqual(mc.public_verdict({'EXACT': 4}, mixed_order_steps=0), 'OPEN')   # one actor order only

    def test_a_hundred_percent_effect_has_no_not_applied_side(self):
        cases = mc.threshold_cases(facts()['moves']['mudslap'], 1)
        self.assertFalse([c for c in cases if c['expect'] == 'not_applied'])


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
    def test_committed_records_earn_their_verdicts(self):
        paths = sorted((ROOT / 'gpu_engine/move_proofs').glob('*.json'))
        self.assertTrue(paths)
        for path in paths:
            rec = json.loads(path.read_text())
            self.assertEqual(rec['schema'], mp.RECORD_SCHEMA, path.name)
            self.assertEqual(rec['move'], path.stem)
            self.assertTrue(rec['provenance']['simulator']['certified'], path.name)
            self.assertEqual(rec['provenance']['patched'], [], path.name)
            state, public = rec['verdict']['state'], rec['verdict']['public']
            self.assertIn(state, ('PROVEN', 'THIN', 'HARNESS_GAP', 'FAILED'), path.name)
            self.assertIn(public, ('DEVICE_CONFIRMED', 'OPEN', 'FAILED', 'NOT_RUN'), path.name)
            self.assertEqual(rec['registry_eligible'], state == 'PROVEN' and public == 'DEVICE_CONFIRMED', path.name)
            unmet = [r for r in rec['requirements'] if not r['met']]
            lanes = Counter()
            for sc in rec['compared']['scenarios']:lanes.update(sc['status_counts'])
            earned = (not unmet and not rec['unmapped_volatiles']
                      and all(d['compared'] for d in rec['comparison']['defining_state'])
                      and all(k == 'EXACT' or k.startswith('DEFERRED:') for k in lanes))
            self.assertEqual(state == 'PROVEN', earned, path.name)
            if state != 'PROVEN':self.assertTrue(rec['reasons']['state'], path.name)
            if state == 'PROVEN':
                self.assertTrue(all(x['detected'] is not False for x in rec['self_test'] if x['blocking']), path.name)
                self.assertTrue(any(x['detected'] for x in rec['self_test']) or not rec['contract'], path.name)
            self.assertTrue(rec['comparison']['compared'] and rec['comparison']['not_compared'], path.name)


if __name__ == '__main__':
    unittest.main()
