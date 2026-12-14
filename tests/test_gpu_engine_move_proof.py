"""The differential move-proof harness (gpu_engine/move_proof.py, move_proof_contract.py): its pure parts, on synthetic
simulator facts and protocol lines.

Light by design: no simulator, no engine step. The two-engine runs (exact lanes, coverage counted from the simulator's
protocol, the self-mutation leg) are measured on the cluster and quoted in the records under gpu_engine/move_proofs;
the last test reads those records and checks that every verdict is the one its own requirements earn.
"""
from collections import Counter, UserString
import json
from pathlib import Path
from types import MappingProxyType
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
        out = dict(protected=True, substitute=False, missed=False, hit=False, fainted=False, failed=False, immune=False)
        use = dict(lines=[], after=[])
        met, unmet = mp.encounters(c, use, out, mon(ability='owntempo'), mon())
        self.assertIn('ability:owntempo:defender', met)
        self.assertIn('ability:owntempo:defender+protect', met)
        self.assertIn('volatile:protect', met)
        self.assertEqual(unmet, [])
        self.assertIn('ability:owntempo:defender+secondary-control',
                      mp.encounters(c, use, out, mon(ability='owntempo'), mon(), control=True)[0])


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
        reqs = mc.requirements(m, [], self.coverage(), {'matchups': 10}, cases=[],
                               mutations=[dict(entry='a', detected=True, attributed=True)])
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

    def test_a_hundred_percent_effect_has_no_not_applied_side(self):
        cases = mc.threshold_cases(facts()['moves']['mudslap'], 1)
        self.assertFalse([c for c in cases if c['expect'] == 'not_applied'])


class FailClosedTests(unittest.TestCase):
    """The fail-closed rules (move_proof.py, move_proof_contract.py, move_proof_policy.json)."""

    def coverage(self, **kw):
        cov = mc.new_coverage()
        cov.update(uses=200, hits=150)
        for k, v in kw.items():cov[k] = v
        return cov

    def test_an_errored_mutation_is_not_a_detection(self):
        m = facts()['moves']['tackle']
        x = dict(entry='ability:x', leaf='.a[1]', detected='errored', attributed=False, blocking=True)
        self.assertEqual(mc.mutation_class(x), 'ERRORED')
        reqs = mc.requirements(m, [], self.coverage(), {'matchups': 10}, cases=[], mutations=[x])
        self.assertEqual([(n, ok) for n, ok, _ in reqs if n.startswith('self-test')], [('self-test ability:x .a[1]', False)])
        self.assertIn('ERRORED', [d for n, ok, d in reqs if n.startswith('self-test')][0])
        self.assertEqual(mc.state_verdict({'EXACT': 64}, reqs, Counter(), [])[0], 'THIN')
        # nonblocking, exempt or excluded: an ERRORED mutation is still never evidence
        for extra in (dict(blocking=False), dict(blocking=False, exempt='a committed exclusion')):
            y = dict(x, **extra)
            reqs = mc.requirements(m, [], self.coverage(), {'matchups': 10}, cases=[], mutations=[y])
            self.assertEqual(mc.state_verdict({'EXACT': 64}, reqs, Counter(), [])[0], 'THIN', extra)
        # a truthy non-True requirement value never earns PROVEN
        self.assertEqual(mc.state_verdict({'EXACT': 64}, [('x', 'errored', '')], Counter(), [])[0], 'THIN')
        # need() itself keeps only a literal True: a truthy value passed straight through (a boundary) is unmet
        for value in ('errored', 1, ['x']):
            reqs = mc.requirements(m, [], self.coverage(), {'matchups': 10}, cases=[], mutations=[],
                                   boundaries=[('boundary x', value, '')])
            self.assertEqual([ok for n, ok, _ in reqs if n == 'boundary x'], [False], value)

    def test_an_unattributed_detection_is_not_credited(self):
        m = facts()['moves']['tackle']
        x = dict(entry='ability:x', leaf='.a[1]', detected=True, attributed=False, blocking=True)
        self.assertEqual(mc.mutation_class(x), 'UNATTRIBUTED')
        reqs = mc.requirements(m, [], self.coverage(), {'matchups': 10}, cases=[], mutations=[x])
        self.assertEqual(mc.state_verdict({'EXACT': 64}, reqs, Counter(), [])[0], 'THIN')

    def test_no_inferred_exemption_remains(self):
        self.assertFalse(hasattr(mp, 'counterfactual_inert'))
        c = [dict(id='ability:wonderguard:defender', kind='ability', name='Wonder Guard', ref='wonderguard',
                  side='defender', why=['onTryHit'], placeable=True, reachable=False)]
        m = facts()['moves']['tackle']
        reqs = mc.requirements(m, c, self.coverage(), {'matchups': 10}, cases=[], mutations=[])
        self.assertIn(('contract ability:wonderguard:defender', False), [(n, ok) for n, ok, _ in reqs])

    def test_exemptions_are_exact_committed_pairs(self):
        c = [dict(id='ability:wonderguard:defender', kind='ability', name='Wonder Guard', ref='wonderguard',
                  side='defender', why=['onTryHit'], placeable=True)]
        ex = [dict(move='tackle', entry='ability:wonderguard:defender', leaf='*', reason='rule')]
        tackle, surf = facts()['moves']['tackle'], facts()['moves']['surf']
        met = lambda move: dict((n, ok) for n, ok, _ in mc.requirements(move, c, self.coverage(), {'matchups': 10},
                                cases=[], mutations=[], exemptions=ex))['contract ability:wonderguard:defender']
        self.assertTrue(met(tackle))
        self.assertFalse(met(surf))         # another move: the pair does not apply
        for x in mp.load_policy().exemptions:
            self.assertTrue(x.move and x.entry and len(x.reason) > 80, x)

    def test_preconditions_are_read_from_the_simulator_state(self):
        c = [dict(id='ability:marvelscale:defender', kind='ability', name='Marvel Scale', ref='marvelscale', side='defender'),
             dict(id='ability:battlearmor:defender', kind='ability', name='Battle Armor', ref='battlearmor', side='defender'),
             dict(id='ability:rockhead:attacker', kind='ability', name='Rock Head', ref='rockhead', side='attacker')]
        out = dict(protected=False, substitute=False, missed=False, hit=True, fainted=False, failed=False, immune=False)
        use = dict(lines=['|-damage|p2a: B|50/100'], after=[])
        tackle = facts()['moves']['tackle']
        met, unmet = mp.encounters(c, use, out, mon(ability='marvelscale'), mon(), move=tackle)
        self.assertEqual((met, unmet), ([], ['ability:marvelscale:defender']))
        met, unmet = mp.encounters(c, use, out, mon(ability='marvelscale', status='brn'), mon(), move=tackle)
        self.assertEqual(met, ['ability:marvelscale:defender'])
        met, unmet = mp.encounters(c, use, out, mon(ability='battlearmor'), mon(), move=tackle, rolls={'critical': (5, 1)})
        self.assertEqual(unmet, ['ability:battlearmor:defender'])
        met, unmet = mp.encounters(c, use, out, mon(ability='battlearmor'), mon(), move=tackle, rolls={'critical': (0, 1)})
        self.assertEqual(met, ['ability:battlearmor:defender'])
        met, _ = mp.encounters(c, use, out, mon(), mon(ability='rockhead'), move=tackle)
        self.assertEqual(met, ['ability:rockhead:attacker'])
        self.assertEqual(mp.encounters(c, use, dict(out, hit=False), mon(), mon(ability='rockhead'), move=tackle)[0], [])
        self.assertFalse(mc.precondition_held('shielddust', dict(secondary_would_apply=False))[0])
        cc = dict(holder={}, hit=True, damaged=True, fainted=False, move_type='Water', holder_types=['Water'])
        self.assertFalse(mc.precondition_held('colorchange', cc)[0])
        self.assertTrue(mc.precondition_held('colorchange', dict(cc, holder_types=['Normal']))[0])

    def test_attribution_needs_the_holder_in_its_role(self):
        c = [dict(id='ability:rockhead:attacker', kind='ability', name='Rock Head', ref='rockhead', side='attacker')]
        m = facts()['moves']['tackle']
        u = lambda ua, ta: dict(user=[0, 0], target=[1, 0], user_mon=dict(ability=ua, item='', types=['Normal']),
                                target_mon=dict(ability=ta, item='', types=['Rock']))
        t = dict(entry='ability:rockhead:attacker')
        # the opposing Aggron carries Rock Head: the user does not, so the difference is not the entry's
        self.assertFalse(mp.attributed(t, c, m, dict(step=3, uses=[u('guts', 'rockhead')], diffs=[dict(field='1:0:hp')])))
        self.assertTrue(mp.attributed(t, c, m, dict(step=3, uses=[u('rockhead', 'sturdy')], diffs=[dict(field='0:0:hp')])))
        # a difference on a Pokemon that is neither the user nor the target is not the entry's
        self.assertFalse(mp.attributed(t, c, m, dict(step=3, uses=[u('rockhead', 'sturdy')], diffs=[dict(field='1:3:hp')])))
        self.assertFalse(mp.attributed(t, c, m, dict(step='initial', uses=[], diffs=[dict(field='0:0:hp')])))
        self.assertTrue(mp.attributed(dict(entry='row .power'), c, m, dict(step=1, uses=[u('a', 'b')], diffs=[dict(field='1:0:hp')])))

    def test_one_mutation_per_table_leaf(self):
        try:
            import jax  # noqa: F401
        except ImportError:
            self.skipTest('requires JAX')
        import numpy as np
        vocab = dict(abilities=['', 'x', 'y'], moves=['', 'tackle', 'surf', 'leer'], types=['', 'normal', 'ghost', 'rock', 'fire'])
        table = dict(a=np.array([0, 0, 1]), b=np.array([0, 0, 2]), c=np.array([0, 1, 0]),
                     power=np.array([0, 35, 95, 0]), chart=np.ones((5, 5), np.int32))
        table['chart'][1, 2] = 0
        c = [dict(id='ability:y:defender', kind='ability', ref='y', side='defender'),
             dict(id='type:ghost:immune', kind='type', ref='Ghost', side='defender', move_type='Normal')]
        tackle = facts()['moves']['tackle']
        out = mp.mutation_targets(table, dict(vocabulary=vocab), 'tackle', c, mp.load_policy(), tackle)
        ys = [t for t in out if t['entry'] == 'ability:y:defender']
        self.assertEqual(sorted(t['leaf'] for t in ys), ["['a'][2]", "['b'][2]"])
        self.assertTrue(all(len(t['leaves']) == 1 for t in out))
        ghost = [t for t in out if t['entry'] == 'type:ghost:immune']
        self.assertEqual([t['leaves'][0][1] for t in ghost], [(1, 2)])     # the one chart cell, Normal attacking Ghost
        power = [t for t in out if t['entry'] == "row ['power']"]
        self.assertTrue(power and power[0]['blocking'])
        # Rule 5: mutation_targets refuses a caller-supplied tampered policy
        pol = mp.load_policy()
        with self.assertRaises(ValueError):
            mp.mutation_targets(table, dict(vocabulary=vocab), 'tackle', c, mp.plain_policy(pol), tackle)
        with self.assertRaises(ValueError):
            mp.mutation_targets(table, dict(vocabulary=vocab), 'tackle', c, tuple.__new__(mp.MoveProofPolicy, (*pol, 'extra')), tackle)

    def test_move_rows_block_unless_a_committed_rule_excludes_them(self):
        f = facts();policy = mp.load_policy()
        tackle, protect = f['moves']['tackle'], f['moves']['protect']
        ex = mp.row_exclusions(policy, tackle, [])
        self.assertIn('.sleep_talk.callable', ex)
        for row in ('.type', '.accuracy', '.power', '.physical', '.secondary.chance'):self.assertNotIn(row, ex)
        self.assertIn('.type', mp.row_exclusions(policy, protect, []))           # a self move: its type is never read
        self.assertIn('.combat.status_move', ex)
        self.assertNotIn('.combat.status_move', mp.row_exclusions(policy, tackle, [dict(id='ability:wonderguard:defender')]))
        for x in policy.row_exclusions:
            self.assertIn(x.when, mp.ROW_CONDITIONS);self.assertGreater(len(x.reason), 60)

    def test_modified_thresholds_need_the_simulator_boundary_pair(self):
        flash = facts()['moves']['flash']
        sc = [dict(name='contract_1', lane_cases=[dict(label='ability:compoundeyes:attacker@acc69', force={})])]
        rolls = lambda *xs: self.coverage(rolls=Counter({f'ability:compoundeyes:attacker@acc69|accuracy|{r}|{t}|{o}': 1
                                                          for r, t, o in xs}))
        got = mp.boundary_requirements(flash, [], sc, rolls((69, 91, 'hit')))
        self.assertEqual([ok for _, ok, _ in got], [False])
        got = mp.boundary_requirements(flash, [], sc, rolls((69, 91, 'hit'), (90, 91, 'hit')))
        self.assertEqual([ok for _, ok, _ in got], [False])                 # one side of the pair only
        got = mp.boundary_requirements(flash, [], sc, rolls((69, 91, 'hit'), (90, 91, 'hit'), (91, 91, 'miss')))
        self.assertEqual([ok for _, ok, _ in got], [True])
        got = mp.boundary_requirements(flash, [], sc, rolls((69, 70, 'hit'), (70, 70, 'miss')))
        self.assertEqual([ok for _, ok, d in got], [False])                 # threshold 70 is the plain one: modifier idle
        sc[0]['move'] = 'flash'
        extra = mp.boundary_scenarios(flash, sc, rolls((69, 91, 'hit')), 64, 12)
        self.assertEqual(sorted(c['force']['draws.0.6'] for c in extra[0]['lane_cases']), [90, 91])

    def test_a_fractional_threshold_is_read_as_the_simulator_gives_it(self):
        flash = facts()['moves']['flash']
        sc = [dict(name='contract_1', move='flash', lane_cases=[dict(label='ability:compoundeyes:attacker@acc69', force={})])]
        rolls = lambda *xs: mc.merge_coverage([dict(mc.new_coverage(), rolls=Counter(
            {f'ability:compoundeyes:attacker@acc69|accuracy|{r}|{t}|{o}': 1 for r, t, o in xs}))])
        try:   # Sweet Scent's evasion -1: the simulator's threshold 100 * 4/3
            got = mp.boundary_requirements(flash, [], sc, rolls((69, '133.33333333333331', 'hit')))
            extra = mp.boundary_scenarios(flash, sc, rolls((69, '133.33333333333331', 'hit')), 64, 12)
        except ValueError:
            got, extra = None, None
        self.assertIsNotNone(got)
        self.assertEqual([ok for _, ok, _ in got], [False])      # 100 or more: no miss side; draw 69 is not discriminating
        self.assertIn('no miss side', got[0][2])
        self.assertEqual(sorted(c['force']['draws.0.6'] for c in extra[0]['lane_cases']), [70, 99])
        try:   # a fractional threshold under 100 (93.33): the pair is 93 (hit) and 94 (miss)
            got = mp.boundary_requirements(flash, [], sc, rolls((93, '93.33333333333333', 'hit'), (94, '93.33333333333333', 'miss')))
            extra = mp.boundary_scenarios(flash, sc, rolls((69, '93.33333333333333', 'hit')), 64, 12)
        except ValueError:
            got, extra = None, None
        self.assertIsNotNone(got)
        self.assertEqual([ok for _, ok, _ in got], [True])
        self.assertEqual(sorted(c['force']['draws.0.6'] for c in extra[0]['lane_cases']), [93, 94])

    def test_compound_eyes_at_100_or_more_needs_a_discriminating_hit(self):
        """Reviewer ruling: at a modified threshold of 100 or more there is no miss side; the modifier is shown only by a
        draw at or above the plain threshold (a miss without it) that the simulator hits."""
        flash = facts()['moves']['flash']          # plain accuracy 70
        sc = [dict(name='contract_1', move='flash', lane_cases=[dict(label='ability:compoundeyes:attacker@acc69', force={})])]
        rolls = lambda *xs: self.coverage(rolls=Counter({f'ability:compoundeyes:attacker@acc69|accuracy|{r}|{t}|{o}': 1
                                                          for r, t, o in xs}))
        self.assertEqual([ok for _, ok, _ in mp.boundary_requirements(flash, [], sc, rolls((69, 110, 'hit')))], [False])
        self.assertEqual([ok for _, ok, _ in mp.boundary_requirements(flash, [], sc, rolls((70, 110, 'hit')))], [True])
        self.assertEqual([ok for _, ok, _ in mp.boundary_requirements(flash, [], sc, rolls((99, 110, 'hit')))], [True])
        self.assertEqual([ok for _, ok, _ in mp.boundary_requirements(flash, [], sc, rolls((70, 70, 'hit')))], [False])
        # the ruling covers Compound Eyes only: another modifier at 100 or more (Serene Grace doubling a 50% chance)
        # stays unmet, a discriminating draw notwithstanding
        rs = dict(facts()['moves']['mudslap'], id='rocksmash', secondaries=[dict(chance=50, status=None, volatileStatus=None,
                                                                                boosts={'def': -1}, self=None)])
        sg = [dict(name='contract_1', move='rocksmash', lane_cases=[dict(label='ability:serenegrace:attacker@sec49', force={})])]
        sgr = self.coverage(rolls=Counter({'ability:serenegrace:attacker@sec49|secondary|60|100|applied': 1}))
        self.assertEqual([ok for _, ok, _ in mp.boundary_requirements(rs, [], sg, sgr)], [False])
        self.assertEqual(mp.boundary_scenarios(rs, sg, sgr, 64, 12), [])

    def test_the_hits_row_exclusion_covers_ordinary_status_moves_only(self):
        f = facts()
        cond = mp.ROW_CONDITIONS['status_no_damage']
        leer = f['moves']['leer']
        self.assertTrue(cond(leer, []))
        self.assertFalse(cond(f['moves']['tackle'], []))
        self.assertFalse(cond(dict(leer, damage=40), []))
        self.assertFalse(cond(dict(leer, ohko=True), []))
        self.assertFalse(cond(dict(f['moves']['tackle'], basePower=0), []))   # not a Status move
        self.assertFalse(cond(dict(leer, basePower=60), []))
        self.assertFalse(cond(dict(leer, fns=dict(move=['damageCallback'])), []))
        self.assertFalse(cond(dict(leer, fns=dict(move=['basePowerCallback'])), []))
        rows = mp.row_exclusions(mp.load_policy(), leer, [])
        self.assertIn('.damage_moves.hits', rows)
        self.assertNotIn('.damage_moves.hits', mp.row_exclusions(mp.load_policy(), f['moves']['tackle'], []))

    def test_pressures_entry_leaf_exclusion_needs_the_pp_table_blocking(self):
        pol = mp.load_policy()
        x = mp.leaf_exclusion_of(pol, 'ability:pressure:defender', '.entry.pressure')
        self.assertIsNotNone(x)
        self.assertEqual(x.covered_by,
                         'tests.test_gpu_engine_pressure_entry_owning.PressureEntryOwningTests.'
                         'test_actual_entry_component_pretrace_noop_dead_inactive_and_numeric_identity')
        self.assertIn('gpu_engine/engine_trace_callbacks.py:32-38', x.reason)
        self.assertIsNone(mp.leaf_exclusion_of(pol, 'ability:pressure:defender', '.pressure.pressure'))
        self.assertIsNone(mp.leaf_exclusion_of(pol, 'ability:clearbody:defender', '.entry.pressure'))
        why = mp.leaf_excluded(pol, 'ability:pressure:defender', '.entry.pressure')
        t = lambda leaf, blocking, exempt=None: dict(entry='ability:pressure:defender', leaf=leaf, blocking=blocking, exempt=exempt)
        ok = mp.void_unbacked_leaf_exclusions([t('.entry.pressure[47]', False, why), t('.pressure.pressure[47]', True)], pol)
        self.assertFalse(ok[0]['blocking'])
        void = mp.void_unbacked_leaf_exclusions([t('.entry.pressure[47]', False, why)], pol)
        self.assertTrue(void[0]['blocking'])                    # no blocking PP-table mutation: the exclusion is void
        void = mp.void_unbacked_leaf_exclusions([t('.entry.pressure[47]', False, why), t('.pressure.pressure[47]', False, 'x')], pol)
        self.assertTrue(void[0]['blocking'])

    def test_pressures_entry_leaf_exclusion_needs_named_test_in_running_tier(self):
        import tempfile
        pol_plain = mp.plain_policy(mp.load_policy())
        def with_cov(sel, *, root=ROOT):
            bad = dict(pol_plain, leaf_exclusions=[dict(pol_plain['leaf_exclusions'][0], covered_by=sel)])
            with tempfile.NamedTemporaryFile('w', suffix='.json', delete=False) as fh:
                json.dump(bad, fh);path = Path(fh.name)
            try:return mp.load_policy(path, root=root)
            finally:path.unlink(missing_ok=True)
        # filenames and :: selectors are refused
        for bad_sel in (
            'tests/test_gpu_engine_pressure_entry_owning.py',
            'tests/test_gpu_engine_pressure_entry_owning.py::PressureEntryOwningTests::'
            'test_actual_entry_component_pretrace_noop_dead_inactive_and_numeric_identity',
            'tests.test_gpu_engine_pressure_entry_owning',
            'tests.test_gpu_engine_pressure_entry_owning.PressureEntryOwningTests',
            'tests.no_such_module.NoSuchClass.test_missing',
            # file present, named test absent
            'tests.test_gpu_engine_pressure_entry_owning.PressureEntryOwningTests.test_no_such_method',
            'tests.test_gpu_engine_pressure_entry_owning.NoSuchClass.test_actual_entry_component_pretrace_noop_dead_inactive_and_numeric_identity',
            # file present and test present, but excluded from nightly light tier (gpu_component_nightly_exclusions.json)
            'tests.test_gpu_engine_report.ReportTests.test_report',
        ):
            with self.subTest(covered_by=bad_sel), self.assertRaises(ValueError):
                with_cov(bad_sel)
        # emptied file present, test absent -> refused; present test outside any running tier -> refused
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            (tmp / 'tests').mkdir()
            (tmp / '.github/workflows').mkdir(parents=True)
            (tmp / '.github/workflows/ci-nightly.yml').write_text((ROOT / '.github/workflows/ci-nightly.yml').read_text())
            (tmp / '.github/workflows/premerge.yml').write_text((ROOT / '.github/workflows/premerge.yml').read_text())
            # 1. emptied file in tests/
            (tmp / 'tests/test_empty_cov.py').write_text('')
            with self.assertRaises(ValueError):
                with_cov('tests.test_empty_cov.EmptyTests.test_one', root=tmp)
            # 2. real class and test method present, but module is NOT in premerge.yml or ci-nightly.yml
            (tmp / 'tests/test_unlisted_cov.py').write_text(
                'import unittest\nclass UnlistedTests(unittest.TestCase):\n    def test_one(self): pass\n')
            with self.assertRaises(ValueError):
                with_cov('tests.test_unlisted_cov.UnlistedTests.test_one', root=tmp)
            # 3. real class and test method present and listed in premerge.yml, but decorated @unittest.skip
            (tmp / 'tests/test_skipped_cov.py').write_text(
                'import unittest\nclass SkippedTests(unittest.TestCase):\n    @unittest.skip("no")\n    def test_one(self): pass\n')
            (tmp / '.github/workflows/premerge.yml').write_text('selectors: |\n  tests.test_skipped_cov\n')
            with self.assertRaises(ValueError):
                with_cov('tests.test_skipped_cov.SkippedTests.test_one', root=tmp)
            # 4. unskipped and listed in premerge.yml -> admitted
            (tmp / 'tests/test_listed_cov.py').write_text(
                'import unittest\nclass ListedTests(unittest.TestCase):\n    def test_one(self): pass\n')
            (tmp / '.github/workflows/premerge.yml').write_text('selectors: |\n  tests.test_listed_cov\n')
            loaded = with_cov('tests.test_listed_cov.ListedTests.test_one', root=tmp)
            self.assertEqual(loaded.leaf_exclusions[0].covered_by, 'tests.test_listed_cov.ListedTests.test_one')

    def test_color_change_is_exempt_only_when_every_hit_was_of_its_current_type(self):
        f = facts();tackle = f['moves']['tackle']
        c = [dict(id='ability:colorchange:defender', kind='ability', name='Color Change', ref='colorchange', side='defender',
                  placeable=True)]
        out = dict(protected=False, substitute=False, missed=False, hit=True, fainted=False, failed=False, immune=False)
        use = dict(target='p2a: B', lines=['|-damage|p2a: B|50/100'], after=[], before=[])
        met, unmet = mp.encounters(c, use, out, mon(ability='colorchange', types=('normal',)), mon(), move=tackle)
        self.assertEqual((met, unmet), (['ability:colorchange:defender' + mc.SAME_TYPE], ['ability:colorchange:defender']))
        met, unmet = mp.encounters(c, use, out, mon(ability='colorchange', types=('water',)), mon(), move=tackle)
        self.assertEqual(met, ['ability:colorchange:defender'])       # a retyped Kecleon: Color Change can act
        # misses, KOs, Protect and Substitute are encounters that do NOT earn SAME_TYPE
        for label, bad_out in (
            ('miss', dict(out, hit=False, missed=True)),
            ('ko', dict(out, fainted=True)),
            ('protect', dict(out, hit=False, protected=True)),
            ('substitute', dict(out, hit=False, substitute=True)),
        ):
            m_, u_ = mp.encounters(c, use, bad_out, mon(ability='colorchange', types=('normal',)), mon(), move=tackle)
            self.assertNotIn('ability:colorchange:defender' + mc.SAME_TYPE, m_, label)
            self.assertIn('ability:colorchange:defender', u_, label)
        # unknown / unresolvable encounters fail closed (missing snapshot, empty types, mid-step typechange/ability)
        for label, bad_use, bad_target in (
            ('unresolvable target', use, None),
            ('empty holder types', use, mon(ability='colorchange', types=())),
            ('mid-step typechange', dict(use, before=['|-start|p2a: B|typechange|Water']), mon(ability='colorchange', types=('normal',))),
            ('mid-step ability gain', dict(use, before=['|-ability|p2a: B|Color Change']), mon(ability='trace', types=('normal',))),
        ):
            m_, u_ = mp.encounters(c, bad_use, out, bad_target, mon(), move=tackle)
            self.assertIn('ability:colorchange:defender' + mc.UNKNOWN_ENCOUNTER, m_, label)
            self.assertNotIn('ability:colorchange:defender' + mc.SAME_TYPE, m_, label)
            self.assertIn('ability:colorchange:defender', u_, label)
        cond = [mp.plain_policy(x) for x in mp.load_policy().conditional_exemptions]
        eid = 'ability:colorchange:defender'
        survived = [dict(entry=eid, leaf='.x[1]', detected=False, attributed=False, blocking=True)]
        def eval_reqs(move_, cov_, muts=survived):
            return {n: ok for n, ok, _ in mc.requirements(move_, c, cov_, {'matchups': 10}, cases=[], mutations=muts,
                                                          conditional=cond)}
        # pure history: ALL 20 of 20 exact-lane encounters were surviving same-type damaging hits -> exempt
        cov = self.coverage()
        cov['entries'][eid + mc.SAME_TYPE] = Counter(encountered=20)
        cov['unmet_precondition'][eid] = 20
        r = eval_reqs(tackle, cov)
        self.assertTrue(r[f'contract {eid}'])
        self.assertNotIn(f'self-test {eid} .x[1]', r)                # its survival is the rule, not a gap
        # mixed-history negative test (Egg Bomb pattern: 28 qualifying hits, 18 misses/KOs/other ignored -> 46 total)
        mixed = self.coverage()
        mixed['entries'][eid + mc.SAME_TYPE] = Counter(encountered=28)
        mixed['unmet_precondition'][eid] = 46
        r = eval_reqs(tackle, mixed)
        self.assertFalse(r[f'contract {eid}'])
        self.assertIs(r.get(f'self-test {eid} .x[1]'), False)
        # missing total count (same=20, unmet=0) fails closed
        no_total = self.coverage()
        no_total['entries'][eid + mc.SAME_TYPE] = Counter(encountered=20)
        r = eval_reqs(tackle, no_total)
        self.assertFalse(r[f'contract {eid}'])
        self.assertIs(r.get(f'self-test {eid} .x[1]'), False)
        # unknown/unresolvable encounter fails closed even if same == total
        unk = self.coverage()
        unk['entries'][eid + mc.SAME_TYPE] = Counter(encountered=20)
        unk['entries'][eid + mc.UNKNOWN_ENCOUNTER] = Counter(encountered=1)
        unk['unmet_precondition'][eid] = 20
        r = eval_reqs(tackle, unk)
        self.assertFalse(r[f'contract {eid}'])
        self.assertIs(r.get(f'self-test {eid} .x[1]'), False)
        # one hit of another type: evidence needed again
        cov['entries'][eid] = Counter(encountered=1)
        r = eval_reqs(tackle, cov)
        self.assertFalse(r[f'contract {eid}'])
        self.assertIs(r.get(f'self-test {eid} .x[1]'), False)        # and its surviving mutation blocks again
        # dynamic-type and type-changing moves are refused outright even when every encounter matches static type
        pure = self.coverage()
        pure['entries'][eid + mc.SAME_TYPE] = Counter(encountered=20)
        pure['unmet_precondition'][eid] = 20
        for bad_move in (
            dict(tackle, id='hiddenpower'),
            dict(tackle, id='hiddenpowerfire', type='Fire'),
            dict(tackle, id='weatherball'),
            dict(tackle, id='customtype', fns=dict(move=['onModifyType'], condition=[], self=[])),
            dict(tackle, id='custommod', fns=dict(move=['onModifyMove'], condition=[], self=[])),
            dict(tackle, id='typeless', type='???'),
        ):
            self.assertTrue(mc.dynamic_type_move(bad_move), bad_move['id'])
            r = eval_reqs(bad_move, pure)
            self.assertFalse(r[f'contract {eid}'], bad_move['id'])
            self.assertIs(r.get(f'self-test {eid} .x[1]'), False, bad_move['id'])
        # errored is never evidence
        errored = [dict(survived[0], detected='errored')]
        r = eval_reqs(tackle, pure, muts=errored)
        self.assertFalse(r[f'self-test {eid} .x[1]'])

    def test_policy_and_rule_registries_are_immutable(self):
        # Independent expected key sets (never compared against the registered object under another name)
        self.assertEqual(set(mp.ROW_CONDITIONS.keys()),
                         {'always', 'not_foe_targeting', 'always_hits', 'fixed_damage', 'no_wonder_guard_entry', 'status_no_damage'})
        self.assertEqual(set(mc.MINIMUMS.keys()),
                         {'uses', 'hits', 'applied', 'eligible_not_applied', 'threshold_side', 'entry'})
        self.assertEqual(set(mc.PRECONDITIONS.keys()),
                         {'marvelscale', 'battlearmor', 'shellarmor', 'shielddust', 'colorchange', 'rockhead'})
        self.assertEqual(set(mc.WITNESSES.keys()),
                         {'ability', 'item', 'type:immune', 'volatile:substitute', 'volatile:protect',
                          'state:has-status', 'state:has-volatile', 'state:stage-limit', 'state:gender'})
        # 1. Exact types and four mutation attempts on every registry before loading policy
        mappings = [
            ('ROW_CONDITIONS', mp.ROW_CONDITIONS, 'always'),
            ('MINIMUMS', mc.MINIMUMS, 'uses'),
            ('PRECONDITIONS', mc.PRECONDITIONS, 'colorchange'),
            ('WITNESSES', mc.WITNESSES, 'ability'),
        ]
        for label, reg, key in mappings:
            self.assertIs(type(reg), MappingProxyType, label)
            snap = dict(reg)
            with self.assertRaises(TypeError):vars(reg).update(extra=1)
            with self.assertRaises(AttributeError):object.__setattr__(reg, 'extra', 1)
            with self.assertRaises(AttributeError):reg.extra = 1
            with self.assertRaises(TypeError):reg[key] = 'tampered'
            try:reg.__init__({'tampered': 1})
            except TypeError:pass
            self.assertEqual(dict(reg), snap)
        pol = mp.load_policy()
        records = [
            ('MoveProofPolicy', pol, 'schema', mp.check_policy),
            ('ExemptionEntry', pol.exemptions[0], 'move', mp.check_exemption),
            ('RowExclusionEntry', pol.row_exclusions[0], 'row', mp.check_row_exclusion),
            ('HandledEntry', pol.handled[0], 'move', mp.check_handled),
            ('LeafExclusionEntry', pol.leaf_exclusions[0], 'leaf', mp.check_leaf_exclusion),
            ('ConditionalExemptionEntry', pol.conditional_exemptions[0], 'rule', mp.check_conditional_exemption),
            ('MinimumRule', mc.MINIMUMS['uses'], 'value', mc.check_minimum_rule),
            ('PreconditionRule', mc.PRECONDITIONS['colorchange'], 'description', mc.check_precondition_rule),
        ]
        for label, rec, attr, validator in records:
            with self.subTest(record=label):
                cls = type(rec)
                snap = tuple(rec)
                # Four mutation attempts + item assignment
                with self.assertRaises(TypeError):vars(rec).update({attr: 'tampered'})
                with self.assertRaises(AttributeError):object.__setattr__(rec, attr, 'tampered')
                with self.assertRaises(AttributeError):setattr(rec, attr, 'tampered')
                with self.assertRaises(TypeError):rec[0] = 'tampered'
                try:rec.__init__(*(['tampered'] * len(snap)))
                except TypeError:pass
                self.assertEqual(tuple(rec), snap)
                # Full validator checklist: subclass, plain tuple, over-long, shortened, UserString, _replace invalid
                class Sub(cls):pass
                with self.assertRaises(ValueError):validator(Sub(*snap))
                with self.assertRaises(ValueError):validator(tuple(snap))
                with self.assertRaises(ValueError):validator(tuple.__new__(cls, (*snap, 'extra')))
                try:
                    with self.assertRaises(ValueError):validator(tuple.__new__(cls, snap[:-1]))
                except IndexError as err:
                    self.fail(f'shortened {label} raised IndexError instead of ValueError: {err}')
                if type(getattr(rec, attr)) is str:
                    with self.assertRaises(ValueError):validator(rec._replace(**{attr: UserString(getattr(rec, attr))}))
                    with self.assertRaises(ValueError):validator(rec._replace(**{attr: ''}))
                else:
                    # MinimumRule.value: bool is not an int, 0 is not positive
                    with self.assertRaises(ValueError):validator(rec._replace(**{attr: True}))
                    with self.assertRaises(ValueError):validator(rec._replace(**{attr: 0}))
                    with self.assertRaises(ValueError):validator(rec._replace(basis=UserString(rec.basis)))
        # Tuple sections inside loaded policy are also immutable tuples
        for field in ('exemptions', 'row_exclusions', 'handled', 'leaf_exclusions', 'conditional_exemptions'):
            seq = getattr(pol, field)
            self.assertIs(type(seq), tuple, field)
            with self.assertRaises(TypeError):seq[0] = None
        self.assertIs(type(pol.handled[0].requires), tuple)
        with self.assertRaises(TypeError):pol.handled[0].requires[0] = 'bad'
        # Registry validators refuse plain dict, UserString key, and tampered entries
        with self.assertRaises(ValueError):mc.check_minimums(dict(mc.MINIMUMS))
        with self.assertRaises(ValueError):mc.check_preconditions(dict(mc.PRECONDITIONS))
        with self.assertRaises(ValueError):mc.check_witnesses(dict(mc.WITNESSES))
        with self.assertRaises(ValueError):mp.check_row_conditions(dict(mp.ROW_CONDITIONS))
        with self.assertRaises(ValueError):
            mc.build_witnesses({UserString(k) if k == 'ability' else k: v for k, v in mc.WITNESSES.items()})
        with self.assertRaises(ValueError):
            mc.build_witnesses({k: UserString(v) if k == 'ability' else v for k, v in mc.WITNESSES.items()})
        # Mutating raw dict passed to build_policy after construction has zero effect
        raw = mp.plain_policy(pol)
        built = mp.build_policy(raw)
        raw['exemptions'].clear();raw['row_exclusions'][0]['row'] = 'tampered'
        self.assertEqual(built, pol)
        # Rule 5: every public entry point taking a caller-supplied policy re-validates it before use/emission
        f = facts();leer = f['moves']['leer']
        prov = dict(backend='cpu', device_leg='not run', engine_source='x', simulator={})
        sc = [dict(name='a', lanes=4, steps=1, requests_compared=4, uses=4, status_counts={'EXACT': 4},
                   cases=[], unmapped_volatiles={}, not_exact=[])]
        tampered_policies = [
            ('plain dict', mp.plain_policy(pol)),
            ('plain tuple', tuple(pol)),
            ('over-long', tuple.__new__(mp.MoveProofPolicy, (*pol, 'extra'))),
            ('shortened', tuple.__new__(mp.MoveProofPolicy, pol[:-1])),
            ('UserString schema', pol._replace(schema=UserString(pol.schema))),
            ('bad leaf covered_by via _replace', pol._replace(leaf_exclusions=(
                pol.leaf_exclusions[0]._replace(covered_by='tests/test_gpu_engine_pressure_entry_owning.py'),))),
            ('bad row when via _replace', pol._replace(row_exclusions=(
                pol.row_exclusions[0]._replace(when='no_such_condition'),))),
        ]
        for label, bad_pol in tampered_policies:
            with self.subTest(entry_point_tamper=label):
                for call in (
                    lambda p=bad_pol: mp.leaf_exclusion_of(p, 'ability:pressure:defender', '.entry.pressure'),
                    lambda p=bad_pol: mp.leaf_excluded(p, 'ability:pressure:defender', '.entry.pressure'),
                    lambda p=bad_pol: mp.void_unbacked_leaf_exclusions([], p),
                    lambda p=bad_pol: mp.row_exclusions(p, leer, []),
                    lambda p=bad_pol: mp.effective_policy(leer, [], p),
                    lambda p=bad_pol: mp.policy_digest(leer, [], p),
                    lambda p=bad_pol: mp.record('leer', f, [], sc, self.coverage(), [], 'PROVEN', [],
                                                mp.PUBLIC_VERDICT, [], prov, [], policy=p),
                ):
                    try:
                        with self.assertRaises(ValueError):call()
                    except IndexError as err:
                        self.fail(f'{label}: raised IndexError instead of ValueError: {err}')

    def test_policy_requires_exact_keys_and_refuses_omissions(self):
        import tempfile
        pol_plain = mp.plain_policy(mp.load_policy())
        # Omitting leaf_exclusions, conditional_exemptions, or any top-level key must refuse
        for key in ('schema', 'note', 'exemptions', 'row_exclusions', 'handled', 'leaf_exclusions', 'conditional_exemptions'):
            omitted = {k: v for k, v in pol_plain.items() if k != key}
            with self.subTest(omitted_top_level=key), self.assertRaises(ValueError):
                mp.build_policy(omitted)
        # File missing leaf_exclusions or conditional_exemptions refuses through load_policy
        for key in ('leaf_exclusions', 'conditional_exemptions'):
            omitted = {k: v for k, v in pol_plain.items() if k != key}
            with tempfile.NamedTemporaryFile('w', suffix='.json', delete=False) as fh:
                json.dump(omitted, fh);path = Path(fh.name)
            try:
                with self.subTest(file_omitted=key), self.assertRaises(ValueError):
                    mp.load_policy(path)
            finally:path.unlink(missing_ok=True)
        # Extra top-level key refused
        with self.assertRaises(ValueError):
            mp.build_policy(dict(pol_plain, unexpected=[]))
        # Omitted or extra entry keys refused for every section
        for section in ('exemptions', 'row_exclusions', 'handled', 'leaf_exclusions', 'conditional_exemptions'):
            entry = dict(pol_plain[section][0])
            first_key = next(iter(entry))
            bad_omit = dict(pol_plain, **{section: [{k: v for k, v in entry.items() if k != first_key}]})
            bad_extra = dict(pol_plain, **{section: [dict(entry, extra='x')]})
            with self.subTest(section=section, kind='omit'), self.assertRaises(ValueError):mp.build_policy(bad_omit)
            with self.subTest(section=section, kind='extra'), self.assertRaises(ValueError):mp.build_policy(bad_extra)
        # Duplicate JSON key refused
        with tempfile.NamedTemporaryFile('w', suffix='.json', delete=False) as fh:
            fh.write('{"schema": "pokezero.move_proof.policy.v1", "schema": "pokezero.move_proof.policy.v1"}')
            path = Path(fh.name)
        try:
            with self.assertRaises(ValueError):mp.load_policy(path)
        finally:path.unlink(missing_ok=True)
        # Validating constructors for MINIMUMS, PRECONDITIONS, WITNESSES, ROW_CONDITIONS refuse omitted/extra keys
        for name, fn, base in (
            ('MINIMUMS', mc.build_minimums, dict(mc.MINIMUMS)),
            ('PRECONDITIONS', mc.build_preconditions, dict(mc.PRECONDITIONS)),
            ('WITNESSES', mc.build_witnesses, dict(mc.WITNESSES)),
            ('ROW_CONDITIONS', mp.build_row_conditions, dict(mp.ROW_CONDITIONS)),
        ):
            k0 = next(iter(base))
            with self.subTest(builder=name, kind='omit'), self.assertRaises(ValueError):
                fn({k: v for k, v in base.items() if k != k0})
            with self.subTest(builder=name, kind='extra'), self.assertRaises(ValueError):
                fn(dict(base, extra_key=base[k0]))

    def test_record_policy_digest_binds_effective_policy_without_changing_contract_digest(self):
        f = facts();leer = f['moves']['leer'];tackle = f['moves']['tackle']
        pol = mp.load_policy()
        c_tackle = [dict(id='ability:pressure:defender', kind='ability', name='Pressure', ref='pressure', side='defender',
                         why=['onDeductPP'], placeable=True),
                    dict(id='ability:colorchange:defender', kind='ability', name='Color Change', ref='colorchange', side='defender',
                         why=['onDamagingHit'], placeable=True)]
        prov = dict(backend='cpu', device_leg='not run', engine_source='x', simulator={})
        sc = [dict(name='a', lanes=4, steps=1, requests_compared=4, uses=4, status_counts={'EXACT': 4},
                   cases=[], unmapped_volatiles={}, not_exact=[])]
        rec = mp.record('tackle', f, c_tackle, sc, self.coverage(), [], 'PROVEN', [], mp.PUBLIC_VERDICT, [], prov, [], policy=pol)
        self.assertEqual(len(rec['policy_digest']), 64)
        self.assertEqual(rec['policy_digest'], mp.policy_digest(tackle, c_tackle, pol))
        contract_before = mp.digest(c_tackle)
        # Changing an exemption for tackle changes tackle's policy_digest, leaving contract_digest unchanged
        raw = mp.plain_policy(pol)
        raw['exemptions'] = [dict(x, reason=x['reason'] + ' (revised)') if x['move'] == 'tackle' else x for x in raw['exemptions']]
        pol_alt = mp.build_policy(raw)
        rec_alt = mp.record('tackle', f, c_tackle, sc, self.coverage(), [], 'PROVEN', [], mp.PUBLIC_VERDICT, [], prov, [], policy=pol_alt)
        self.assertNotEqual(rec_alt['policy_digest'], rec['policy_digest'])
        self.assertEqual(mp.digest(c_tackle), contract_before)
        # Changing an exemption for tackle does NOT change leer's policy_digest
        self.assertEqual(mp.policy_digest(leer, [], pol), mp.policy_digest(leer, [], pol_alt))
        # Changing the .hits row exclusion reason changes leer's policy_digest
        raw2 = mp.plain_policy(pol)
        raw2['row_exclusions'] = [dict(x, reason=x['reason'] + ' (revised)') if x['row'] == '.damage_moves.hits' else x
                                  for x in raw2['row_exclusions']]
        pol_hits = mp.build_policy(raw2)
        self.assertNotEqual(mp.policy_digest(leer, [], pol), mp.policy_digest(leer, [], pol_hits))

    def test_mismatch_and_unresolved_reasons_name_first_divergence_details(self):
        f = facts()
        prov = dict(backend='cpu', device_leg='not run', engine_source='x', simulator={})
        sc_mis = [dict(name='contract_1', lanes=4, steps=2, requests_compared=4, uses=4,
                       status_counts={'MISMATCH': 4}, cases=[], unmapped_volatiles={},
                       not_exact=[dict(lane=0, case='ability:soundproof:defender', status='MISMATCH',
                                       first_divergence=dict(step=0, diffs=[dict(field='1:0:status'), dict(field='1:0:sleep_turns')]))])]
        details = mp.lane_details(sc_mis)
        self.assertIn('1:0:status', details['MISMATCH'])
        self.assertIn('ability:soundproof:defender', details['MISMATCH'])
        st, reasons = mc.state_verdict({'MISMATCH': 4}, [('uses', True, '')], Counter(), [], lane_details=details)
        self.assertEqual(st, 'FAILED')
        self.assertEqual(len(reasons), 1)
        self.assertIn('1:0:status', reasons[0])
        self.assertIn('1:0:sleep_turns', reasons[0])
        # Even if a bare 'MISMATCH: 4 lanes' is passed to record(), it enriches it with the first divergence fields
        rec = mp.record('leer', f, [], sc_mis, self.coverage(), [], 'FAILED', ['MISMATCH: 4 lanes'], mp.PUBLIC_VERDICT, [], prov, [])
        self.assertIn('1:0:status', rec['reasons']['state'][0])
        # UNRESOLVED lanes also carry their first unresolved detail
        sc_unres = [dict(name='contract_1', lanes=4, steps=2, requests_compared=4, uses=4,
                         status_counts={'UNRESOLVED': 4}, cases=[], unmapped_volatiles={},
                         not_exact=[dict(lane=0, case='item:stick:attacker@crit0', status='UNRESOLVED',
                                         detail=dict(step=1, unresolved=[dict(role='critical', reason='uncoupled crit draw')]))])]
        st, reasons = mc.state_verdict({'UNRESOLVED': 4}, [('uses', True, '')], Counter(), [], lane_details=mp.lane_details(sc_unres))
        self.assertEqual(st, 'HARNESS_GAP')
        self.assertIn('uncoupled crit draw', reasons[0])

    def test_caller_moves_are_not_authorised_by_hits_exclusion(self):
        pol = mp.load_policy()
        # Focus Punch's guard in the .hits exclusion reason names the damaging-move classification, not dealt > 0
        hits_rule = next(x for x in pol.row_exclusions if x.row == '.damage_moves.hits')
        self.assertIn('focus_punch.py', hits_rule.reason)
        self.assertIn('damaging-move classification', hits_rule.reason)
        self.assertNotIn('(Color Change, Focus Punch) require dealt > 0', hits_rule.reason)
        leer = facts()['moves']['leer']
        callers = [
            dict(leer, id='sleeptalk', name='Sleep Talk', target='self', boosts=None,
                 fns=dict(move=['onHit', 'onTry', 'onTryHit'], condition=[], self=[])),
            dict(leer, id='metronome', name='Metronome', target='self', boosts=None,
                 fns=dict(move=['onHit'], condition=[], self=[])),
            dict(leer, id='naturepower', name='Nature Power', target='normal', boosts=None,
                 fns=dict(move=['onHit'], condition=[], self=[])),
            dict(leer, id='assist', name='Assist', target='self', boosts=None,
                 fns=dict(move=['onHit'], condition=[], self=[])),
            dict(leer, id='mirrormove', name='Mirror Move', type='Flying', target='normal', boosts=None,
                 fns=dict(move=['onHit'], condition=[], self=[])),
        ]
        handled_plain = [mp.plain_policy(x) for x in pol.handled]
        for m in callers:
            with self.subTest(caller=m['id']):
                # 1. Explicit caller rule: status_no_damage refuses all five caller moves
                self.assertFalse(mp.ROW_CONDITIONS['status_no_damage'](m, []))
                self.assertNotIn('.damage_moves.hits', mp.row_exclusions(pol, m, []))
                # 2. While their handlers are unhandled, handler_gaps forces HARNESS_GAP (never PROVEN)
                gaps, _ = mc.handler_gaps(m, handled_plain)
                self.assertTrue(gaps)
                st, _ = mc.state_verdict({'EXACT': 64}, [('uses', True, '')], Counter(), [], handler_gaps=gaps)
                self.assertEqual(st, 'HARNESS_GAP')
                # 3. Authorising a caller handler while a .hits row exclusion still matches it is refused by build_policy
                raw = mp.plain_policy(pol)
                raw['handled'] = list(raw['handled']) + [dict(move=m['id'], scope='move', handler='onHit',
                                                              requires=['outcome:hit'], reason='hypothetical caller handler')]
                # With status_no_damage (which excludes CALLER_MOVES), .hits is still NOT excluded for the caller
                pol_with_caller = mp.build_policy(raw)
                self.assertNotIn('.damage_moves.hits', mp.row_exclusions(pol_with_caller, m, []))
                # If a .hits row exclusion DOES match the caller (e.g. 'always'), build_policy refuses
                raw_bad = dict(raw, row_exclusions=[dict(x, when='always') if x['row'] == '.damage_moves.hits' else x
                                                    for x in raw['row_exclusions']])
                with self.assertRaises(ValueError):
                    mp.build_policy(raw_bad)

    def test_unhandled_simulator_handlers_make_a_harness_gap(self):
        m = dict(facts()['moves']['tackle'], fns=dict(move=['basePowerCallback'], condition=[], self=[]))
        gaps, req = mc.handler_gaps(m, [])
        self.assertEqual(len(gaps), 1)
        self.assertEqual(mc.state_verdict({'EXACT': 64}, [('uses', True, '')], Counter(), [], handler_gaps=gaps)[0], 'HARNESS_GAP')
        gaps, req = mc.handler_gaps(m, [dict(move='tackle', scope='move', handler='basePowerCallback', requires=['outcome:failed'])])
        self.assertEqual((gaps, req), ([], [('move.basePowerCallback', 'outcome:failed')]))
        reqs = mc.requirements(m, [], self.coverage(), {'matchups': 10}, cases=[], mutations=[], requires=req)
        self.assertIn(('handler move.basePowerCallback (outcome:failed)', False), [(n, ok) for n, ok, _ in reqs])

    def test_missing_contracts_are_added(self):
        f = facts()
        f['abilities']['rockhead'] = dict(id='rockhead', name='Rock Head', immune_to=[],
                                          handlers={'onDamage': "onDamage(d,t,s,effect){if(effect.id==='recoil')return null}"})
        f['species']['r']['abilities'] = ['Rock Head'];f['species']['r']['legal_abilities'] = ['Rock Head']
        tk = dict(f['moves']['tackle'], recoil=[1, 4])
        c = mc.interaction_contract(tk, f, abilities=set(f['abilities']), items=set(), holders=lambda a: ['r'])
        self.assertIn('ability:rockhead:attacker', [e['id'] for e in c])
        beam = dict(f['moves']['surf'], id='hyperbeam', self=dict(boosts=None, volatileStatus='mustrecharge'))
        self.assertIn('volatile:mustrecharge:self', [e['id'] for e in mc.effects(beam)])
        f['interactions'].update(flamethrower=[], attract=[])
        fire = dict(f['moves']['surf'], id='flamethrower', type='Fire')
        e = [x for x in mc.interaction_contract(fire, f, abilities=set(), items=set(), holders=lambda a: []) if x['id'] == 'state:target-frozen']
        self.assertTrue(e and e[0]['placeable'] is False)
        att = dict(f['moves']['leer'], id='attract', volatileStatus='attract', boosts=None)
        ids = [x['id'] for x in mc.interaction_contract(att, f, abilities=set(), items=set(), holders=lambda a: [])]
        self.assertTrue({'state:same-gender', 'state:genderless'} <= set(ids))

    def test_only_exact_lanes_count_toward_requirements(self):
        a, b, d = mc.new_coverage(), mc.new_coverage(), mc.new_coverage()
        for c, n in ((a, 3), (b, 5), (d, 7)):c['uses'] = n
        cov = mp.exact_lane_coverage([a, b, d], ['EXACT', 'DEFERRED:CC-FAINT', 'UNRESOLVED'])
        self.assertEqual(cov['uses'], 3)

    def test_public_is_never_certified_here(self):
        """Scope cut: no code path in this harness writes a public verdict other than NOT_RUN."""
        self.assertEqual(mp.PUBLIC_VERDICT, 'NOT_RUN')
        for name in ('merge_public', 'merge_refusal'):self.assertFalse(hasattr(mp, name), name)
        self.assertFalse(hasattr(mc, 'public_verdict'))
        for path in ('gpu_engine/move_proof.py', 'gpu_engine/move_proof_contract.py'):
            src = (ROOT / path).read_text()
            self.assertNotIn("'DEVICE_CONFIRMED'", src, path)
            self.assertNotIn('"DEVICE_CONFIRMED"', src, path)
        f = facts();m = f['moves']['leer']
        prov = dict(backend='cpu', device_leg='transition.step_with_public on gpu', engine_source='x', simulator={})
        sc = [dict(name='a', lanes=4, steps=1, requests_compared=4, uses=4, status_counts={'EXACT': 4},
                   device={'EXACT': 4}, device_mixed_order_steps=3, cases=[], unmapped_volatiles={})]
        rec = mp.record('leer', f, [], sc, self.coverage(), [], 'PROVEN', [], mp.PUBLIC_VERDICT, [], prov, [])
        self.assertEqual(rec['verdict']['public'], 'NOT_RUN')
        self.assertIs(rec['registry_eligible'], False)
        import contextlib, io
        for token in ('public', 'state,public'):
            refused = False
            try:
                with contextlib.redirect_stderr(io.StringIO()):
                    mp.main(['leer', '--team-pool', 'p', '--showdown-root', 'r', '--out', '/nonexistent/x', '--require', token])
            except SystemExit:
                refused = True
            except Exception:
                refused = False
            self.assertTrue(refused, token)

    def test_every_entry_needs_a_detection_or_a_witness(self):
        m = facts()['moves']['swagger']
        c = [dict(id='volatile:substitute', kind='volatile', ref='substitute', side='defender', placeable=True),
             dict(id='state:target-frozen', kind='state', ref='frz', side='defender', placeable=True),
             dict(id='ability:owntempo:defender', kind='ability', name='Own Tempo', ref='owntempo', side='defender', placeable=True)]
        cov = self.coverage()
        for e in c:cov['entries'][e['id']] = Counter(encountered=50)
        met = lambda reqs: {n: ok for n, ok, _ in reqs}
        reqs = met(mc.requirements(m, c, cov, {'matchups': 10}, cases=[], mutations=[]))
        self.assertFalse(any(reqs[f'contract {e["id"]}'] for e in c))           # encountered is not evidence
        for e in c:cov['entries'][e['id']]['witness'] = 3
        reqs = met(mc.requirements(m, c, cov, {'matchups': 10}, cases=[], mutations=[]))
        self.assertTrue(reqs['contract volatile:substitute'] and reqs['contract ability:owntempo:defender'])
        self.assertFalse(reqs['contract state:target-frozen'])                 # no witness definition: detection only
        d = [dict(entry='state:target-frozen', leaf='.a[1]', detected=True, attributed=True, blocking=True)]
        self.assertTrue(met(mc.requirements(m, c, cov, {'matchups': 10}, cases=[], mutations=d))['contract state:target-frozen'])

    def test_witnesses_need_the_effect_at_the_instant(self):
        f = facts()
        flash, swagger = f['moves']['flash'], f['moves']['swagger']
        base = dict(missed=False, protected=False, substitute=False, immune=False, failed=False, hit=True, crit=False,
                    fainted=False, applied={}, eligible={})
        use = lambda lines=(), before=(): dict(user='p1a: A', target='p2a: B', lines=list(lines), after=[], before=list(before))
        sub = [dict(id='volatile:substitute', kind='volatile', ref='substitute', side='defender')]
        self.assertEqual(mp.witnessed(sub, use(), dict(base, substitute=True), mon(volatiles={'substitute': 50}), mon(), swagger), ['volatile:substitute'])
        self.assertEqual(mp.witnessed(sub, use(), base, mon(volatiles={'substitute': 50}), mon(), swagger), [])   # present only
        self.assertEqual(mp.witnessed(sub, use(), dict(base, missed=True, substitute=True), mon(), mon(), swagger), [])
        # stage limit in the move's own direction (Flash lowers accuracy: -6), nothing moved it first, no nonzero line
        lim = [dict(id='state:stage-limit:accuracy', kind='state', ref='accuracy', side='defender')]
        at = lambda stage: mon(boosts=[0, 0, 0, 0, 0, stage, 0])
        self.assertEqual(mp.witnessed(lim, use(['|-unboost|p2a: B|accuracy|0']), base, at(-6), mon(), flash), ['state:stage-limit:accuracy'])
        self.assertEqual(mp.witnessed(lim, use(), base, at(6), mon(), flash), [])            # wrong direction
        self.assertEqual(mp.witnessed(lim, use(), dict(base, missed=True), at(-6), mon(), flash), [])
        self.assertEqual(mp.witnessed(lim, use([], ['|-clearallboost']), base, at(-6), mon(), flash), [])   # Haze first
        self.assertEqual(mp.witnessed(lim, use([], ['|-boost|p2a: B|accuracy|1']), base, at(-6), mon(), flash), [])
        # already confused: not if it snapped out earlier in the step
        conf = [dict(id='state:has-volatile:confusion', kind='state', ref='confusion', side='defender')]
        out = dict(base, applied={'volatile:confusion': False})
        held = mon(volatiles={'confusion': 2})
        self.assertEqual(mp.witnessed(conf, use(), out, held, mon(), swagger), ['state:has-volatile:confusion'])
        self.assertEqual(mp.witnessed(conf, use([], ['|-end|p2a: B|confusion']), out, held, mon(), swagger), [])
        self.assertEqual(mp.witnessed(conf, use(), dict(out, applied={'volatile:confusion': True}), held, mon(), swagger), [])
        # a probabilistic secondary whose roll failed was never attempted: none of the three state witnesses holds
        # (the reviewer's cases: Rock Smash-like 50% drop at the limit, Blizzard's 10% freeze on a sleeping target,
        # Water Pulse's and Psybeam's confusion chance on a confused target)
        hit = dict(base, applied={'boost:def-1': False, 'status:frz': False, 'volatile:confusion': False})
        rocksmash = dict(f['moves']['mudslap'], id='rocksmash', secondaries=[dict(chance=50, status=None, volatileStatus=None,
                                                                                  boosts={'def': -1}, self=None)])
        dlim = [dict(id='state:stage-limit:def', kind='state', ref='def', side='defender')]
        self.assertEqual(mp.witnessed(dlim, use(), hit, mon(boosts=[0, -6, 0, 0, 0, 0, 0]), mon(), rocksmash), [])
        frz = [dict(id='state:has-status:frz', kind='state', ref='frz', side='defender')]
        self.assertEqual(mp.witnessed(frz, use(), hit, mon(status='slp'), mon(), f['moves']['blizzard']), [])
        for m in ('waterpulse', 'psybeam'):
            self.assertEqual(mp.witnessed(conf, use(), hit, held, mon(), f['moves'][m]), [], m)
        # a 100% secondary is still a secondary (Shield Dust stops it silently): Mud-Slap at -6 accuracy is no witness
        alim = [dict(id='state:stage-limit:accuracy', kind='state', ref='accuracy', side='defender')]
        self.assertEqual(mp.witnessed(alim, use(), base, at(-6), mon(), f['moves']['mudslap']), [])
        # a deterministic primary effect still witnesses, but not on a use where the target fainted
        self.assertEqual(mp.witnessed(conf, use(), out, held, mon(), swagger), ['state:has-volatile:confusion'])
        self.assertEqual(mp.witnessed(conf, use(), dict(out, fainted=True), held, mon(), swagger), [])
        self.assertEqual(mp.witnessed(lim, use(), dict(base, fainted=True), at(-6), mon(), flash), [])
        # a zero-amount boost line is not an application
        got = mc.classify_use(dict(user='p1a: A', target='p2a: B', lines=['|-unboost|p2a: B|accuracy|0'], after=[]),
                              flash, mon(), mon(), {})
        self.assertFalse(got['applied']['boost:accuracy-1'])

    def test_exact_lanes_only_for_execution_and_detection(self):
        results = [dict(name='a', lanes=4, status_counts={'EXACT': 3, 'DEFERRED:CC-FAINT': 1}, uses=40,
                        coverage=dict(mc.new_coverage(), uses=30), not_exact=[dict(lane=2, status='DEFERRED:CC-FAINT')]),
                   dict(name='b', lanes=4, status_counts={'HARNESS_ERROR': 4}, uses=0, coverage=mc.new_coverage(), not_exact=[])]
        self.assertEqual(mp.scenario_uses(results), {'a': 30, 'b': 0})
        self.assertEqual(mp.exact_lanes(results), {'a': {0, 1, 3}, 'b': set()})

    def test_require_rejects_unknown_tokens(self):
        import contextlib, io
        refused = False
        try:
            with contextlib.redirect_stderr(io.StringIO()):
                mp.main(['leer', '--team-pool', 'p', '--showdown-root', 'r', '--out', '/nonexistent/x', '--require', 'stat'])
        except SystemExit:
            refused = True
        except Exception:
            refused = False
        self.assertTrue(refused)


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
            self.assertEqual(public, 'NOT_RUN', path.name)                  # public certification is not done here
            self.assertIs(rec['registry_eligible'], False, path.name)
            unmet = [r for r in rec['requirements'] if not r['met']]
            lanes = Counter()
            for sc in rec['compared']['scenarios']:lanes.update(sc['status_counts'])
            earned = (not unmet and not rec['unmapped_volatiles'] and not rec['policy']['handler_gaps']
                      and all(d['compared'] for d in rec['comparison']['defining_state'])
                      and all(k == 'EXACT' or k.startswith('DEFERRED:') for k in lanes))
            self.assertEqual(state == 'PROVEN', earned, path.name)
            if state != 'PROVEN':self.assertTrue(rec['reasons']['state'], path.name)
            for x in rec['self_test']:
                self.assertIn(x['result'], mc.MUTATION_CLASSES, path.name)
                self.assertEqual(x['result'], mc.mutation_class(x), path.name)
                self.assertTrue(x['leaf'] is None or len(x['leaves']) == 1, path.name)      # one leaf per mutation
            self.assertFalse([x for x in rec['self_test'] if x['result'] == 'ERRORED'], path.name)   # none errored anywhere
            if state == 'PROVEN':
                # literal True only: every blocking mutation DETECTED (attributed); none errored anywhere
                self.assertTrue(all(x['result'] == 'DETECTED' for x in rec['self_test'] if x['blocking']), path.name)
                self.assertFalse([x for x in rec['self_test'] if x['result'] == 'ERRORED'], path.name)
                self.assertTrue(any(x['result'] == 'DETECTED' for x in rec['self_test']) or not rec['contract'], path.name)
            self.assertEqual(rec['policy']['exemptions'],
                             [mp.plain_policy(x) for x in mp.load_policy().exemptions if x.move == rec['move']], path.name)
            if 'policy_digest' in rec:
                self.assertEqual(len(rec['policy_digest']), 64, path.name)
            self.assertTrue(rec['comparison']['compared'] and rec['comparison']['not_compared'], path.name)


if __name__ == '__main__':
    unittest.main()
