"""The differential move-proof harness (gpu_engine/move_proof.py, move_proof_contract.py): its pure parts, on synthetic
simulator facts and protocol lines.

Light by design: no simulator, no engine step. The two-engine runs (exact lanes, coverage counted from the simulator's
protocol, the self-mutation leg) are measured on the cluster and quoted in the records under gpu_engine/move_proofs;
the last test reads those records and checks that every verdict is the one its own requirements earn.

Wave-1 production finding A (the driver's tape, DriverTapeToEngineChanceTests): needs JAX for the loaded transition and
effect_probe.Engine.chance only (no step, no simulator); _run_scenario runs on stand-ins. DriverRealAdapterSmokeTests
plays real scenarios through the Node simulator and the engine: it runs only with node (NODE or PATH), JAX,
POKEZERO_GPU_TEAM_POOL and a built checkout (POKEZERO_SHOWDOWN_ROOT), and belongs to the heavy tier.
"""
from collections import Counter, UserString
import copy
import importlib.util
import inspect
import json
import os
from pathlib import Path
import random
import re
import shutil
import tempfile
from types import MappingProxyType, SimpleNamespace
import unittest
from unittest import mock

import numpy as np

from _showdown_root import requires_showdown, showdown_root
from gpu_engine import move_proof as mp
from gpu_engine import move_proof_contract as mc

ROOT = Path(__file__).resolve().parents[1]
HAS_JAX = bool(importlib.util.find_spec('jax'))
POOL = os.environ.get('POKEZERO_GPU_TEAM_POOL')
NODE = os.environ.get('NODE') or shutil.which('node')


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
        self.assertEqual(mc.defining_state(f['moves']['reflect']), [('side condition reflect', True)])
        self.assertTrue(mc.filler_allowed(f['moves']['reflect']))
        self.assertIn('reflect', mp.FILLER_EXCLUDED)   # Gen 3 W04: compared, but kept out of filler (ported/m05.json)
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
        raw = json.loads(mp.POLICY_PATH.read_text())
        raw['exemptions'] = [x for x in raw['exemptions'] if x['move'] not in ('tackle', 'surf')] + [
            dict(move='tackle', entry='ability:wonderguard:defender', leaf='*', scope='move', reason='rule')]
        pol_ex = mp.diagnostic_build_policy(raw)
        sc = [dict(name='matchups', lanes=4, steps=1, requests_compared=4, uses=10, status_counts={'EXACT': 4},
                   cases=[], unmapped_volatiles={}, coverage=dict(uses=10), not_exact=[])]
        tackle, surf = facts()['moves']['tackle'], facts()['moves']['surf']
        def met(move):
            reqs, _, _ = mp.diagnostic_derive_verdict(move, c, sc, self.coverage(), [], [], policy=pol_ex)
            return dict((n, ok) for n, ok, _ in reqs)['contract ability:wonderguard:defender']
        self.assertTrue(met(tackle))
        self.assertFalse(met(surf))         # another move: the pair does not apply
        self.assertEqual(mp.diagnostic_effective_policy(surf, c, pol_ex)['exemptions'], [])
        # Inner defence-in-depth filter on private mc._requirements also scopes exemptions by exact move id
        ex = [dict(move='tackle', entry='ability:wonderguard:defender', leaf='*', reason='rule')]
        inner_met = lambda move: dict((n, ok) for n, ok, _ in mc._requirements(
            move, c, self.coverage(), {'matchups': 10}, cases=[], mutations=[], exemptions=ex))['contract ability:wonderguard:defender']
        self.assertTrue(inner_met(tackle))
        self.assertFalse(inner_met(surf))
        # Rule 8d: the public baseline coverage evaluator accepts no caller-supplied exemptions, conditional, or requires
        req_params = set(inspect.signature(mc.requirements).parameters)
        self.assertFalse({'exemptions', 'conditional', 'requires'} & req_params)
        self.assertFalse(hasattr(mc, 'handler_gaps'))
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
        c = [dict(id='ability:y:defender', kind='ability', name='Y', ref='y', side='defender', why=['onHit'], placeable=True),
             dict(id='type:ghost:immune', kind='type', name='Ghost', ref='Ghost', side='defender',
                  why=['type chart'], placeable=True, move_type='Normal')]
        tackle = facts()['moves']['tackle']
        pol = mp.load_policy()
        out = mp._mutation_targets(table, dict(vocabulary=vocab), 'tackle', c, pol, tackle)
        ys = [t for t in out if t['entry'] == 'ability:y:defender']
        self.assertEqual(sorted(t['leaf'] for t in ys), ["['a'][2]", "['b'][2]"])
        self.assertTrue(all(len(t['leaves']) == 1 for t in out))
        ghost = [t for t in out if t['entry'] == 'type:ghost:immune']
        self.assertEqual([t['leaves'][0][1] for t in ghost], [(1, 2)])     # the one chart cell, Normal attacking Ghost
        power = [t for t in out if t['entry'] == "row ['power']"]
        self.assertTrue(power and power[0]['blocking'])
        # _mutation_targets validates policy, contract, move, and metadata in full
        with self.assertRaises(ValueError):
            mp._mutation_targets(table, dict(vocabulary=vocab), 'tackle', c, json.loads(mp.POLICY_PATH.read_text()), tackle)
        with self.assertRaises(ValueError):
            mp._mutation_targets(table, dict(vocabulary=vocab), 'tackle', c, tuple.__new__(mp.MoveProofPolicy, (*pol, 'extra')), tackle)
        with self.assertRaises(ValueError):
            mp._mutation_targets(table, dict(vocabulary=vocab), 'tackle', [dict(id='ability:y:defender')], pol, tackle)

    def test_move_rows_block_unless_a_committed_rule_excludes_them(self):
        f = facts();policy = mp.load_policy()
        tackle, protect = f['moves']['tackle'], f['moves']['protect']
        wg = [dict(id='ability:wonderguard:defender', kind='ability', name='Wonder Guard', ref='wonderguard',
                   side='defender', why=['onTryHit'], placeable=True)]
        ex = mp.diagnostic_effective_row_exclusions(policy, tackle, [])
        self.assertIn('.sleep_talk.callable', ex)
        for row in ('.type', '.accuracy', '.power', '.physical', '.secondary.chance'):self.assertNotIn(row, ex)
        self.assertIn('.type', mp.diagnostic_effective_row_exclusions(policy, protect, []))           # a self move: its type is never read
        self.assertIn('.combat.status_move', ex)
        self.assertNotIn('.combat.status_move', mp.diagnostic_effective_row_exclusions(policy, tackle, wg))
        for x in policy.row_exclusions:
            self.assertIn(x.when, mp.ROW_CONDITIONS);self.assertGreater(len(x.reason), 60)
        # Cut surface: legacy policy-taking / internal helpers are removed from the public surface
        for removed in ('row_exclusions', 'plain_policy', 'build_policy', 'mutation_targets',
                        'diagnostic_mutation_targets', 'leaf_exclusion_of', 'leaf_excluded',
                        'void_unbacked_leaf_exclusions'):
            self.assertFalse(hasattr(mp, removed), removed)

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
        pol = mp.load_policy()
        rows = mp.diagnostic_effective_row_exclusions(pol, leer, [])
        self.assertIn('.damage_moves.hits', rows)
        self.assertNotIn('.damage_moves.hits', mp.diagnostic_effective_row_exclusions(pol, f['moves']['tackle'], []))

    def test_pressures_entry_leaf_exclusion_needs_the_pp_table_blocking(self):
        pol = mp.load_policy()
        x = mp._leaf_exclusion_of(pol, 'ability:pressure:defender', '.entry.pressure')
        self.assertIsNotNone(x)
        self.assertEqual(x.covered_by,
                         'tests.test_gpu_engine_pressure_entry_owning.PressureEntryOwningTests.'
                         'test_actual_entry_component_pretrace_noop_dead_inactive_and_numeric_identity')
        self.assertIn('gpu_engine/engine_trace_callbacks.py:32-38', x.reason)
        self.assertIsNone(mp._leaf_exclusion_of(pol, 'ability:pressure:defender', '.pressure.pressure'))
        self.assertIsNone(mp._leaf_exclusion_of(pol, 'ability:clearbody:defender', '.entry.pressure'))
        why = mp._leaf_excluded(pol, 'ability:pressure:defender', '.entry.pressure')
        t = lambda leaf, blocking, exempt=None: dict(entry='ability:pressure:defender', leaf=leaf, blocking=blocking, exempt=exempt)
        ok = mp._void_unbacked_leaf_exclusions([t('.entry.pressure[47]', False, why), t('.pressure.pressure[47]', True)], pol)
        self.assertFalse(ok[0]['blocking'])
        void = mp._void_unbacked_leaf_exclusions([t('.entry.pressure[47]', False, why)], pol)
        self.assertTrue(void[0]['blocking'])                    # no blocking PP-table mutation: the exclusion is void
        void = mp._void_unbacked_leaf_exclusions([t('.entry.pressure[47]', False, why), t('.pressure.pressure[47]', False, 'x')], pol)
        self.assertTrue(void[0]['blocking'])

    def test_pressures_entry_leaf_exclusion_needs_named_test_in_running_tier(self):
        pol_plain = json.loads(mp.POLICY_PATH.read_text())
        def with_cov(sel, *, root=ROOT):
            bad = dict(pol_plain, leaf_exclusions=[dict(pol_plain['leaf_exclusions'][0], covered_by=sel)])
            with tempfile.NamedTemporaryFile('w', suffix='.json', delete=False) as fh:
                json.dump(bad, fh);path = Path(fh.name)
            try:return mp.diagnostic_load_policy(path, root=root)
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
                  why=['onDamagingHit'], placeable=True)]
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
        eid = 'ability:colorchange:defender'
        survived = [dict(entry=eid, leaf='.x[1]', detected=False, attributed=False, blocking=True, exempt=None)]
        sc_cc = [dict(name='matchups', lanes=4, steps=1, requests_compared=4, uses=10, status_counts={'EXACT': 4},
                      cases=[], unmapped_volatiles={}, coverage=dict(uses=10), not_exact=[])]
        def eval_reqs(move_, cov_, muts=survived):
            reqs, _, _ = mp.diagnostic_derive_verdict(move_, c, sc_cc, cov_, muts, [], policy=mp.load_policy())
            return {n: ok for n, ok, _ in reqs}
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
        # Registered load_policy takes no arguments and authenticates POLICY_SHA256 literal against POLICY_PATH
        self.assertEqual(len(inspect.signature(mp.load_policy).parameters), 0)
        pol = mp.load_policy()
        import hashlib as _hashlib
        saved_sha, saved_path = mp.POLICY_SHA256, mp.POLICY_PATH
        with tempfile.TemporaryDirectory() as td:
            # 1. File altered under retained POLICY_SHA256 literal -> load_policy() refuses
            altered_p = Path(td) / 'altered.json'
            raw_text = saved_path.read_text()
            altered_p.write_text(raw_text + '\n')
            try:
                mp.POLICY_PATH = altered_p
                with self.assertRaises(ValueError):
                    mp.load_policy()
            finally:
                mp.POLICY_PATH = saved_path
            # 2. Section removed -> refused both under retained literal AND even if literal matches
            raw_obj = json.loads(raw_text)
            removed_obj = {k: v for k, v in raw_obj.items() if k != 'leaf_exclusions'}
            removed_bytes = json.dumps(removed_obj).encode('utf-8')
            removed_p = Path(td) / 'removed.json'
            removed_p.write_bytes(removed_bytes)
            try:
                mp.POLICY_PATH = removed_p
                with self.assertRaises(ValueError):
                    mp.load_policy()
                mp.POLICY_SHA256 = _hashlib.sha256(removed_bytes).hexdigest()
                with self.assertRaises(ValueError):
                    mp.load_policy()
            finally:
                mp.POLICY_PATH, mp.POLICY_SHA256 = saved_path, saved_sha
            # 3. Repeated JSON key (strict object_pairs_hook decoder) on a complete valid policy JSON
            dup_text = raw_text.replace('"schema":', '"schema": "pokezero.move_proof.policy.v1", "schema":', 1)
            self.assertNotEqual(dup_text, raw_text)
            dup_bytes = dup_text.encode('utf-8')
            dup_p = Path(td) / 'dup.json'
            dup_p.write_bytes(dup_bytes)
            try:
                mp.POLICY_PATH = dup_p
                with self.assertRaises(ValueError):
                    mp.load_policy()
                mp.POLICY_SHA256 = _hashlib.sha256(dup_bytes).hexdigest()
                with self.assertRaises(ValueError):
                    mp.load_policy()
            finally:
                mp.POLICY_PATH, mp.POLICY_SHA256 = saved_path, saved_sha
            # 4. Wrong literal directly -> refused
            try:
                mp.POLICY_SHA256 = '0' * 64
                with self.assertRaises(ValueError):
                    mp.load_policy()
            finally:
                mp.POLICY_SHA256 = saved_sha
        # Reproduced failure 1: MINIMUMS['entry']._replace(value=True) refused; forged True record cannot compare or hash equal
        with self.assertRaises(ValueError):
            mc.MINIMUMS['entry']._replace(value=True)
        forged_min = tuple.__new__(mc.MinimumRule, (True, mc.MINIMUMS['entry'].basis))
        with self.assertRaises(ValueError): _ = forged_min == mc.MINIMUMS['entry']
        with self.assertRaises(ValueError): _ = mc.MINIMUMS['entry'] == forged_min
        with self.assertRaises(ValueError): _ = forged_min != mc.MINIMUMS['entry']
        with self.assertRaises(ValueError): hash(forged_min)
        with self.assertRaises(ValueError): _ = forged_min.value
        with self.assertRaises(ValueError): _ = forged_min.basis
        with self.assertRaises(ValueError): _ = forged_min[0]
        with self.assertRaises(ValueError): forged_min.count(1)
        with self.assertRaises(ValueError): forged_min.index(1)
        # Reproduced failure 2: dict/list subclasses with equality-spoofing metaclass refused by identity checks
        class _SpoofMeta(type):
            def __eq__(cls, other): return True
            def __hash__(cls): return hash(dict)
        class _SpoofDict(dict, metaclass=_SpoofMeta): pass
        class _SpoofList(list, metaclass=_SpoofMeta): pass
        with self.assertRaises(ValueError): mc.build_minimums(_SpoofDict(mc.MINIMUMS))
        with self.assertRaises(ValueError): mc.build_preconditions(_SpoofDict(mc.PRECONDITIONS))
        with self.assertRaises(ValueError): mc.build_witnesses(_SpoofDict(mc.WITNESSES))
        with self.assertRaises(ValueError): mp._build_row_conditions(_SpoofDict(mp.ROW_CONDITIONS))
        raw_pol = json.loads(mp.POLICY_PATH.read_text())
        with self.assertRaises(ValueError): mp.diagnostic_build_policy(_SpoofDict(raw_pol))
        with self.assertRaises(ValueError):
            mp.diagnostic_build_policy(dict(raw_pol, exemptions=_SpoofList(raw_pol['exemptions'])))
        # Reproduced failure 3: plain_policy removed from public surface; private _plain_policy validates first
        self.assertFalse(hasattr(mp, 'plain_policy'))
        bad_row = tuple.__new__(mp.RowExclusionEntry, ('.accuracy', 'no_such_condition', 'reason'))
        with self.assertRaises(ValueError): mp._plain_policy(bad_row)
        # Predicates drawn from closed registered sets by identity, never callable()
        with self.assertRaises(ValueError):
            mc.PreconditionRule('desc', lambda c: True)
        with self.assertRaises(ValueError):
            mc.build_preconditions(dict(mc.PRECONDITIONS, colorchange=('desc', mc.PRECONDITIONS['marvelscale'].predicate)))
        with self.assertRaises(ValueError):
            mp._build_row_conditions(dict(mp.ROW_CONDITIONS, status_no_damage=lambda m, c: True))
        with self.assertRaises(ValueError):
            mp._check_row_conditions(MappingProxyType(dict(mp.ROW_CONDITIONS, status_no_damage=lambda m, c: True)))
        with self.assertRaises(ValueError):
            mp._build_row_conditions(dict(mp.ROW_CONDITIONS, status_no_damage=mp.ROW_CONDITIONS['always']))
        records = [
            ('MoveProofPolicy', pol, 'schema', mp.check_policy),
            ('ExemptionEntry', pol.exemptions[0], 'move', mp._check_exemption),
            ('RowExclusionEntry', pol.row_exclusions[0], 'row', mp._check_row_exclusion),
            ('HandledEntry', pol.handled[0], 'move', mp._check_handled),
            ('LeafExclusionEntry', pol.leaf_exclusions[0], 'leaf', mp._check_leaf_exclusion),
            ('ConditionalExemptionEntry', pol.conditional_exemptions[0], 'rule', mp._check_conditional_exemption),
            ('MinimumRule', mc.MINIMUMS['uses'], 'value', mc._check_minimum_rule),
            ('PreconditionRule', mc.PRECONDITIONS['colorchange'], 'description', mc._check_precondition_rule),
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
                with self.assertRaises(ValueError):Sub(*snap)
                with self.assertRaises(ValueError):validator(tuple.__new__(Sub, snap))
                with self.assertRaises(ValueError):validator(tuple(snap))
                with self.assertRaises(ValueError):validator(tuple.__new__(cls, (*snap, 'extra')))
                try:
                    with self.assertRaises(ValueError):validator(tuple.__new__(cls, snap[:-1]))
                except IndexError as err:
                    self.fail(f'shortened {label} raised IndexError instead of ValueError: {err}')
                if type(getattr(rec, attr)) is str:
                    with self.assertRaises(ValueError):rec._replace(**{attr: UserString(getattr(rec, attr))})
                    with self.assertRaises(ValueError):rec._replace(**{attr: ''})
                else:
                    with self.assertRaises(ValueError):rec._replace(**{attr: True})
                    with self.assertRaises(ValueError):rec._replace(**{attr: 0})
                    with self.assertRaises(ValueError):rec._replace(basis=UserString(rec.basis))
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
        with self.assertRaises(ValueError):mp._check_row_conditions(dict(mp.ROW_CONDITIONS))
        with self.assertRaises(ValueError):
            mc.build_witnesses({UserString(k) if k == 'ability' else k: v for k, v in mc.WITNESSES.items()})
        with self.assertRaises(ValueError):
            mc.build_witnesses({k: UserString(v) if k == 'ability' else v for k, v in mc.WITNESSES.items()})
        # Mutating raw dict passed to diagnostic_build_policy after construction has zero effect
        raw = json.loads(mp.POLICY_PATH.read_text())
        built = mp.diagnostic_build_policy(raw)
        raw['exemptions'].clear();raw['row_exclusions'][0]['row'] = 'tampered'
        self.assertEqual(built, pol)

    def test_policy_requires_exact_keys_and_refuses_omissions(self):
        pol_plain = json.loads(mp.POLICY_PATH.read_text())
        # Omitting leaf_exclusions, conditional_exemptions, or any top-level key must refuse
        for key in ('schema', 'note', 'exemptions', 'row_exclusions', 'handled', 'leaf_exclusions', 'conditional_exemptions'):
            omitted = {k: v for k, v in pol_plain.items() if k != key}
            with self.subTest(omitted_top_level=key), self.assertRaises(ValueError):
                mp.diagnostic_build_policy(omitted)
        # File missing leaf_exclusions or conditional_exemptions refuses through diagnostic_load_policy
        for key in ('leaf_exclusions', 'conditional_exemptions'):
            omitted = {k: v for k, v in pol_plain.items() if k != key}
            with tempfile.NamedTemporaryFile('w', suffix='.json', delete=False) as fh:
                json.dump(omitted, fh);path = Path(fh.name)
            try:
                with self.subTest(file_omitted=key), self.assertRaises(ValueError):
                    mp.diagnostic_load_policy(path)
            finally:path.unlink(missing_ok=True)
        # Extra top-level key refused
        with self.assertRaises(ValueError):
            mp.diagnostic_build_policy(dict(pol_plain, unexpected=[]))
        # Omitted or extra entry keys refused for every section
        for section in ('exemptions', 'row_exclusions', 'handled', 'leaf_exclusions', 'conditional_exemptions'):
            entry = dict(pol_plain[section][0])
            first_key = next(iter(entry))
            bad_omit = dict(pol_plain, **{section: [{k: v for k, v in entry.items() if k != first_key}]})
            bad_extra = dict(pol_plain, **{section: [dict(entry, extra='x')]})
            with self.subTest(section=section, kind='omit'), self.assertRaises(ValueError):mp.diagnostic_build_policy(bad_omit)
            with self.subTest(section=section, kind='extra'), self.assertRaises(ValueError):mp.diagnostic_build_policy(bad_extra)
        # Duplicate JSON key refused
        with tempfile.NamedTemporaryFile('w', suffix='.json', delete=False) as fh:
            fh.write('{"schema": "pokezero.move_proof.policy.v1", "schema": "pokezero.move_proof.policy.v1"}')
            path = Path(fh.name)
        try:
            with self.assertRaises(ValueError):mp.diagnostic_load_policy(path)
        finally:path.unlink(missing_ok=True)
        # Validating constructors for MINIMUMS, PRECONDITIONS, WITNESSES, ROW_CONDITIONS refuse omitted/extra keys
        for name, fn, base in (
            ('MINIMUMS', mc.build_minimums, dict(mc.MINIMUMS)),
            ('PRECONDITIONS', mc.build_preconditions, dict(mc.PRECONDITIONS)),
            ('WITNESSES', mc.build_witnesses, dict(mc.WITNESSES)),
            ('ROW_CONDITIONS', mp._build_row_conditions, dict(mp.ROW_CONDITIONS)),
        ):
            k0 = next(iter(base))
            with self.subTest(builder=name, kind='omit'), self.assertRaises(ValueError):
                fn({k: v for k, v in base.items() if k != k0})
            with self.subTest(builder=name, kind='extra'), self.assertRaises(ValueError):
                fn(dict(base, extra_key=base[k0]))

    @staticmethod
    def _unfreeze(v):
        if isinstance(v, MappingProxyType):
            return {k: FailClosedTests._unfreeze(val) for k, val in v.items()}
        if isinstance(v, tuple):
            return [FailClosedTests._unfreeze(x) for x in v]
        return copy.deepcopy(v)

    @staticmethod
    def _as_stored_record(diag_rec):
        """Internal test helper: strip diagnostic/promotable markers to exercise private defence-in-depth _verify_record."""
        out = copy.deepcopy(diag_rec)
        out.pop('diagnostic', None)
        out.pop('promotable', None)
        out['schema'] = mp.RECORD_SCHEMA
        return out

    def test_pinned_record_manifest_and_name_only_admission(self):
        """Round-4 smallest-version authority cut:
        1. All 63 committed record files are pinned by exact raw-byte SHA-256 in a sorted manifest pinned by
           literal RECORD_MANIFEST_SHA256;
        2. Every alternative registered admission route (verify_record, load_record, write_record, record,
           derive_verdict, CLI --records / --require) is cut;
        3. Name-only load_registered_record(move_name) checks manifest pin, exact move-name membership, hashes and
           decodes the SAME byte buffer, checks embedded move identity, runs _verify_record behind the pin, and
           returns a deeply immutable view;
        4. Edited bytes, substituted move names, diagnostic/candidate inputs, and direct admission bypasses refuse."""
        import contextlib, hashlib, io, shutil
        # 1. Cut public admission routes do not exist on move_proof
        for cut_name in ('verify_record', 'load_record', 'write_record', 'record', 'derive_verdict'):
            self.assertFalse(hasattr(mp, cut_name), f'{cut_name} must not be public')
        # 2. Literal manifest pin matches committed manifest bytes and exact 63-file directory
        manifest_bytes = mp.RECORD_MANIFEST_PATH.read_bytes()
        self.assertEqual(hashlib.sha256(manifest_bytes).hexdigest(), mp.RECORD_MANIFEST_SHA256)
        moves = mp.registered_moves()
        self.assertIsInstance(moves, tuple)
        self.assertEqual(len(moves), 63)
        self.assertEqual(list(moves), sorted(moves))
        disk_moves = tuple(sorted(p.stem for p in mp.RECORDS_DIR.glob('*.json')))
        self.assertEqual(moves, disk_moves)
        # 3. Loaded record and effective_policy are deeply immutable (cannot be mutated in place)
        sw = mp.load_registered_record('shockwave')
        self.assertIsInstance(sw, MappingProxyType)
        self.assertIsInstance(sw['verdict'], MappingProxyType)
        self.assertIsInstance(sw['requirements'], tuple)
        self.assertIsInstance(sw['self_test'], tuple)
        self.assertEqual(sw['verdict']['state'], 'THIN')
        self.assertEqual(sw['verdict']['public'], 'NOT_RUN')
        self.assertIs(sw['registry_eligible'], False)
        with self.assertRaises(TypeError): sw['move'] = 'watergun'
        with self.assertRaises(TypeError): sw['verdict']['state'] = 'PROVEN'
        with self.assertRaises(TypeError): sw['requirements'][0]['met'] = True
        with self.assertRaises(TypeError): sw['self_test'][0]['blocking'] = False
        with self.assertRaises(TypeError): sw['minimums']['entry']['value'] = True
        eff_sw = mp.effective_policy('shockwave')
        self.assertIsInstance(eff_sw, MappingProxyType)
        with self.assertRaises(TypeError): eff_sw['schema'] = 'forged'
        with self.assertRaises(TypeError): eff_sw['minimums']['entry']['value'] = True
        # 4. Substituted / malformed / non-member move names refuse across every registered consumer
        for bad_name in ('', ' ', 'ShockWave', 'shockwave.json', '../shockwave', '/etc/passwd',
                         str(mp.RECORDS_DIR / 'shockwave.json'), mp.RECORDS_DIR / 'shockwave.json',
                         'nonexistentmove', UserString('shockwave'), None, 123, dict(move='shockwave'), sw):
            for fn in (mp.load_registered_record, mp.effective_row_exclusions, mp.effective_policy, mp.policy_digest):
                with self.subTest(fn=fn.__name__, bad_name=repr(bad_name)), self.assertRaises(ValueError):
                    fn(bad_name)
        # 5. Edited bytes, edited manifest, swapped move file, and pinned diagnostic/duplicate-key file all refuse
        saved_dir, saved_mpath, saved_msha = mp.RECORDS_DIR, mp.RECORD_MANIFEST_PATH, mp.RECORD_MANIFEST_SHA256
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            tmp_recs = tmp / 'move_proofs'
            tmp_recs.mkdir()
            shutil.copy2(saved_dir / 'shockwave.json', tmp_recs / 'shockwave.json')
            shutil.copy2(saved_dir / 'watergun.json', tmp_recs / 'watergun.json')
            tmp_manifest = tmp / 'move_proof_manifest.json'
            tmp_manifest.write_bytes(manifest_bytes)
            try:
                mp.RECORDS_DIR = tmp_recs
                mp.RECORD_MANIFEST_PATH = tmp_manifest
                mp.RECORD_MANIFEST_SHA256 = saved_msha
                # Baseline works in temp mirror
                self.assertEqual(mp.load_registered_record('shockwave')['verdict']['state'], 'THIN')
                # (a) 1-byte whitespace edit to shockwave.json refuses on byte pin BEFORE decoding
                orig_sw_bytes = (tmp_recs / 'shockwave.json').read_bytes()
                (tmp_recs / 'shockwave.json').write_bytes(orig_sw_bytes + b' ')
                for fn in (mp.load_registered_record, mp.effective_row_exclusions, mp.effective_policy, mp.policy_digest):
                    with self.subTest(edit='whitespace', fn=fn.__name__), self.assertRaises(ValueError):
                        fn('shockwave')
                # (b) Round-4 edited-evidence mutation (deleting .always_hit[278] and promoting to PROVEN) refuses on byte pin
                edited = json.loads(orig_sw_bytes.decode('utf-8'))
                edited['self_test'] = [x for x in edited['self_test'] if x['entry'] != 'row .always_hit']
                edited['requirements'] = [r for r in edited['requirements'] if r['name'] != 'self-test row .always_hit .always_hit[278]']
                edited['verdict']['state'] = 'PROVEN';edited['reasons']['state'] = []
                (tmp_recs / 'shockwave.json').write_text(json.dumps(edited, indent=1) + '\n')
                with self.assertRaises(ValueError):
                    mp.load_registered_record('shockwave')
                # (c) Swapped file contents (watergun.json placed at shockwave.json): refuses on byte pin
                wg_bytes = (tmp_recs / 'watergun.json').read_bytes()
                (tmp_recs / 'shockwave.json').write_bytes(wg_bytes)
                with self.assertRaises(ValueError):
                    mp.load_registered_record('shockwave')
                # (d) Even if a forged manifest pins watergun's SHA under key 'shockwave', embedded move identity refuses!
                m_doc = json.loads(manifest_bytes.decode('utf-8'))
                m_doc['records']['shockwave'] = hashlib.sha256(wg_bytes).hexdigest()
                swap_m_bytes = (json.dumps(m_doc, indent=1) + '\n').encode('utf-8')
                tmp_manifest.write_bytes(swap_m_bytes)
                # Without updating literal pin: manifest pin refuses first
                with self.assertRaises(ValueError):
                    mp.load_registered_record('shockwave')
                with self.assertRaises(ValueError):
                    mp.registered_moves()
                # Even with matching literal pin: embedded rec['move'] == 'watergun' != 'shockwave' refuses!
                mp.RECORD_MANIFEST_SHA256 = hashlib.sha256(swap_m_bytes).hexdigest()
                with self.assertRaises(ValueError):
                    mp.load_registered_record('shockwave')
                # (e) Diagnostic/candidate file even if pinned in manifest is refused by _verify_record behind the pin
                diag_doc = json.loads(orig_sw_bytes.decode('utf-8'))
                diag_doc['schema'] = mp.DIAGNOSTIC_RECORD_SCHEMA
                diag_doc['diagnostic'] = True
                diag_doc['promotable'] = False
                diag_bytes = (json.dumps(diag_doc, indent=1) + '\n').encode('utf-8')
                (tmp_recs / 'shockwave.json').write_bytes(diag_bytes)
                m_doc['records']['shockwave'] = hashlib.sha256(diag_bytes).hexdigest()
                diag_m_bytes = (json.dumps(m_doc, indent=1) + '\n').encode('utf-8')
                tmp_manifest.write_bytes(diag_m_bytes)
                mp.RECORD_MANIFEST_SHA256 = hashlib.sha256(diag_m_bytes).hexdigest()
                with self.assertRaises(ValueError):
                    mp.load_registered_record('shockwave')
                # (f) Duplicate JSON key inside a pinned record refuses (same-byte-buffer strict decode)
                dup_text = orig_sw_bytes.decode('utf-8').replace('"move": "shockwave",', '"move": "shockwave", "move": "shockwave",', 1)
                dup_bytes = dup_text.encode('utf-8')
                (tmp_recs / 'shockwave.json').write_bytes(dup_bytes)
                m_doc['records']['shockwave'] = hashlib.sha256(dup_bytes).hexdigest()
                dup_m_bytes = (json.dumps(m_doc, indent=1) + '\n').encode('utf-8')
                tmp_manifest.write_bytes(dup_m_bytes)
                mp.RECORD_MANIFEST_SHA256 = hashlib.sha256(dup_m_bytes).hexdigest()
                with self.assertRaises(ValueError):
                    mp.load_registered_record('shockwave')
                # (g) Unsorted manifest refuses even if pinned (valid lowercase alnum key out of order)
                unsorted_text = manifest_bytes.decode('utf-8').replace(
                    '"aeroblast":', '"zzunsorted": "' + '0' * 64 + '",\n  "aeroblast":', 1)
                unsorted_bytes = unsorted_text.encode('utf-8')
                tmp_manifest.write_bytes(unsorted_bytes)
                mp.RECORD_MANIFEST_SHA256 = hashlib.sha256(unsorted_bytes).hexdigest()
                with self.assertRaises(ValueError):
                    mp.registered_moves()
            finally:
                mp.RECORDS_DIR, mp.RECORD_MANIFEST_PATH, mp.RECORD_MANIFEST_SHA256 = saved_dir, saved_mpath, saved_msha
        # 6. CLI direct admission bypasses (--records, --require) refuse cleanly
        for bad_cli in (
            ['leer', '--team-pool', 'p', '--showdown-root', 'r', '--out', '/nonexistent/x', '--records', '/tmp/recs'],
            ['leer', '--team-pool', 'p', '--showdown-root', 'r', '--out', '/nonexistent/x', '--require', 'state'],
            ['leer', '--team-pool', 'p', '--showdown-root', 'r', '--out', '/nonexistent/x', '--require', 'public'],
            ['leer', '--team-pool', 'p', '--showdown-root', 'r', '--out', '/nonexistent/x', '--require', 'state,public'],
            ['leer', '--team-pool', 'p', '--showdown-root', 'r', '--out', '/nonexistent/x', '--require', 'stat'],
        ):
            refused = False
            try:
                with contextlib.redirect_stderr(io.StringIO()):
                    mp.main(bad_cli)
            except SystemExit as exc:
                refused = exc.code != 0
            except Exception:
                refused = False
            self.assertTrue(refused, bad_cli)

    def test_apply_patches_allowlist_refuses_proof_authority_and_pins(self):
        """Round-5 fix: apply_patches is restricted to the explicit immutable engine-table PATCH_ALLOWLIST.
        Proof-authority and policy modules (move_proof, move_proof_contract) are excluded outright: diagnostic
        patching cannot replace RECORD_MANIFEST_SHA256 or POLICY_SHA256, and an edited Shock Wave fixture +
        re-hashed manifest stays refused afterwards in the same process."""
        import hashlib, shutil
        # 1. PATCH_ALLOWLIST is immutable MappingProxyType containing only engine-table targets
        self.assertIsInstance(mp.PATCH_ALLOWLIST, MappingProxyType)
        self.assertEqual(set(mp.PATCH_ALLOWLIST.keys()), {
            ('secondary', 'EXTRA_CHANCES'),
            ('secondary', 'CONFUSION_MOVES'),
            ('effects', 'DROP_BLOCK'),
        })
        self.assertFalse(any(m in ('move_proof', 'move_proof_contract') for m, _ in mp.PATCH_ALLOWLIST))
        with self.assertRaises(TypeError):
            mp.PATCH_ALLOWLIST[('move_proof', 'RECORD_MANIFEST_SHA256')] = 'attr'
        # 2. Reviewer's exact same-process Shock Wave pin-replacement reproduction
        saved_dir, saved_mpath = mp.RECORDS_DIR, mp.RECORD_MANIFEST_PATH
        orig_msha, orig_psha = mp.RECORD_MANIFEST_SHA256, mp.POLICY_SHA256
        manifest_bytes = saved_mpath.read_bytes()
        orig_sw_bytes = (saved_dir / 'shockwave.json').read_bytes()
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            tmp_recs = tmp / 'move_proofs'
            tmp_recs.mkdir()
            # Edit Shock Wave record to remove its surviving blocking .always_hit[278] mutation and promote to PROVEN
            edited = json.loads(orig_sw_bytes.decode('utf-8'))
            edited['self_test'] = [x for x in edited['self_test'] if x['entry'] != 'row .always_hit']
            edited['requirements'] = [r for r in edited['requirements']
                                      if r['name'] != 'self-test row .always_hit .always_hit[278]']
            edited['verdict']['state'] = 'PROVEN'
            edited['reasons']['state'] = []
            edited_bytes = (json.dumps(edited, indent=1) + '\n').encode('utf-8')
            (tmp_recs / 'shockwave.json').write_bytes(edited_bytes)
            # Update temporary manifest to match edited Shock Wave bytes
            m_doc = json.loads(manifest_bytes.decode('utf-8'))
            m_doc['records']['shockwave'] = hashlib.sha256(edited_bytes).hexdigest()
            forged_manifest_bytes = (json.dumps(m_doc, indent=1) + '\n').encode('utf-8')
            tmp_manifest = tmp / 'move_proof_manifest.json'
            tmp_manifest.write_bytes(forged_manifest_bytes)
            forged_manifest_sha = hashlib.sha256(forged_manifest_bytes).hexdigest()
            try:
                mp.RECORDS_DIR = tmp_recs
                mp.RECORD_MANIFEST_PATH = tmp_manifest
                # Step A: loader refuses edited manifest against pinned RECORD_MANIFEST_SHA256
                with self.assertRaises(ValueError):
                    mp.load_registered_record('shockwave')
                # Step B: attempting to replace RECORD_MANIFEST_SHA256 via apply_patches refuses
                with self.assertRaises(ValueError):
                    mp.apply_patches([f'move_proof.RECORD_MANIFEST_SHA256="{forged_manifest_sha}"'])
                # Step C: pin is untouched and the edited manifest stays refused afterwards in the same process
                self.assertEqual(mp.RECORD_MANIFEST_SHA256, orig_msha)
                with self.assertRaises(ValueError):
                    mp.load_registered_record('shockwave')
                # Also refuse POLICY_SHA256 replacement and verify POLICY_SHA256 is untouched
                with self.assertRaises(ValueError):
                    mp.apply_patches([f'move_proof.POLICY_SHA256="{"0" * 64}"'])
                self.assertEqual(mp.POLICY_SHA256, orig_psha)
                # Also refuse other proof/policy attributes and non-allowlisted engine attributes
                for bad_patch in (
                    f'move_proof.RECORDS_DIR="{tmp_recs}"',
                    f'move_proof.RECORD_MANIFEST_PATH="{tmp_manifest}"',
                    'move_proof.PATCH_ALLOWLIST={}',
                    'move_proof_contract.MINIMUMS={}',
                    'move_proof_contract.MINIMUMS.entry=[1,"x"]',
                    'secondary.EFFECTS.blizzard=[10,0,false,false]',
                    'effects.TARGET_BOOSTS.leer=[0,0,0,0,0,0,0]',
                    'secondary.EXTRA_CHANCES={}',
                    'secondary.CONFUSION_MOVES.psybeam=1',
                    'effects.DROP_BLOCK={}',
                    'secondary.EXTRA_CHANCES.psybeam=true',
                    'secondary.EXTRA_CHANCES.psybeam=20.0',
                    'secondary.CONFUSION_MOVES=[1]',
                    'effects.DROP_BLOCK.keeneye=[0,0,0,0,0,0,0]',
                    UserString('secondary.EXTRA_CHANCES.psybeam=20'),
                ):
                    with self.subTest(bad_patch=repr(bad_patch)), self.assertRaises(ValueError):
                        mp.apply_patches([bad_patch])
            finally:
                mp.RECORDS_DIR, mp.RECORD_MANIFEST_PATH = saved_dir, saved_mpath
                mp.RECORD_MANIFEST_SHA256, mp.POLICY_SHA256 = orig_msha, orig_psha
        self.assertEqual(mp.RECORD_MANIFEST_SHA256, orig_msha)
        self.assertEqual(mp.POLICY_SHA256, orig_psha)
        self.assertEqual(mp.load_registered_record('shockwave')['verdict']['state'], 'THIN')
        self.assertEqual(mp.load_policy().schema, mp.POLICY_SCHEMA)

    def test_record_policy_digest_binds_effective_policy_without_changing_contract_digest(self):
        f = facts();leer = f['moves']['leer'];tackle = f['moves']['tackle']
        pol = mp.load_policy()
        c_tackle = [dict(id='ability:pressure:defender', kind='ability', name='Pressure', ref='pressure', side='defender',
                         why=['onDeductPP'], placeable=True),
                    dict(id='ability:colorchange:defender', kind='ability', name='Color Change', ref='colorchange', side='defender',
                         why=['onDamagingHit'], placeable=True)]
        prov = dict(backend='cpu', device_leg='not run', engine_source='x', simulator={})
        sc = [dict(name='a', lanes=4, steps=1, requests_compared=4, uses=4, status_counts={'EXACT': 4},
                   cases=[], unmapped_volatiles={}, coverage=dict(uses=4), not_exact=[])]
        diag_base = mp.diagnostic_record('tackle', f, c_tackle, sc, self.coverage(), [], prov, [], policy=pol)
        self.assertIs(diag_base.get('diagnostic'), True)
        self.assertIs(diag_base.get('promotable'), False)
        self.assertEqual(diag_base['schema'], mp.DIAGNOSTIC_RECORD_SCHEMA)
        rec = self._as_stored_record(diag_base)
        self.assertEqual(len(rec['policy_digest']), 64)
        self.assertEqual(rec['policy_digest'], mp.diagnostic_policy_digest(tackle, c_tackle, pol))
        self.assertEqual(rec['contract_digest'], mp.digest(c_tackle))
        self.assertEqual(rec['verdict']['state'], 'THIN')
        self.assertNotIn('policy', rec)
        self.assertEqual(mp._verify_record(rec), rec)
        contract_before = mp.digest(c_tackle)
        # Alternative policy goes through the diagnostic entry point only and cannot be used as a registered record
        raw = json.loads(mp.POLICY_PATH.read_text())
        raw['exemptions'] = [dict(x, reason=x['reason'] + ' (revised)') if x['move'] == 'tackle' else x for x in raw['exemptions']]
        pol_alt = mp.diagnostic_build_policy(raw)
        rec_alt = mp.diagnostic_record('tackle', f, c_tackle, sc, self.coverage(), [], prov, [], policy=pol_alt)
        self.assertIs(rec_alt['diagnostic'], True)
        self.assertIs(rec_alt['promotable'], False)
        self.assertEqual(rec_alt['schema'], mp.DIAGNOSTIC_RECORD_SCHEMA)
        self.assertNotEqual(rec_alt['policy_digest'], rec['policy_digest'])
        self.assertEqual(rec_alt['contract_digest'], contract_before)
        with self.assertRaises(ValueError):
            mp._verify_record(rec_alt)
        # Changing an exemption for tackle does NOT change leer's policy_digest
        self.assertEqual(mp.diagnostic_policy_digest(leer, [], pol), mp.diagnostic_policy_digest(leer, [], pol_alt))
        # Changing the .hits row exclusion reason changes leer's diagnostic_policy_digest
        raw2 = json.loads(mp.POLICY_PATH.read_text())
        raw2['row_exclusions'] = [dict(x, reason=x['reason'] + ' (revised)') if x['row'] == '.damage_moves.hits' else x
                                  for x in raw2['row_exclusions']]
        pol_hits = mp.diagnostic_build_policy(raw2)
        self.assertNotEqual(mp.diagnostic_policy_digest(leer, [], pol), mp.diagnostic_policy_digest(leer, [], pol_hits))

    def test_overlapping_row_exclusions_use_single_function_and_first_match_wins(self):
        # Meditate-like self move with accuracy=True matches BOTH not_foe_targeting and always_hits on .accuracy
        f = facts()
        pol = mp.load_policy()
        meditate = dict(f['moves']['substitute'], id='meditate', name='Meditate', accuracy=True, target='self',
                        boosts={'atk': 1})
        swift = dict(f['moves']['tackle'], id='swift', name='Swift', accuracy=True, target='allAdjacentFoes')
        f['moves']['meditate'] = meditate
        f['moves']['swift'] = swift
        sel_med = mp.diagnostic_effective_row_exclusions(pol, meditate, [])
        eff_med = mp.diagnostic_effective_policy(meditate, [], pol)
        self.assertEqual(eff_med['row_exclusion_order'], 'first_match_wins')
        self.assertEqual(sel_med['.accuracy'].when, 'not_foe_targeting')
        self.assertEqual(eff_med['row_exclusions']['.accuracy']['when'], 'not_foe_targeting')
        self.assertEqual(eff_med['row_exclusions']['.accuracy']['reason'], sel_med['.accuracy'].reason)
        # Foe-targeting accuracy=True move selects always_hits (second rule)
        sel_sw = mp.diagnostic_effective_row_exclusions(pol, swift, [])
        eff_sw = mp.diagnostic_effective_policy(swift, [], pol)
        self.assertEqual(sel_sw['.accuracy'].when, 'always_hits')
        self.assertEqual(eff_sw['row_exclusions']['.accuracy']['when'], 'always_hits')
        # Overlapping-pair test: changing ONLY the selected declaration (not_foe_targeting) changes the digest
        # and refuses a retained digest; changing ONLY the unselected declaration (always_hits) leaves meditate's
        # digest identical while changing swift's digest.
        base_raw = json.loads(mp.POLICY_PATH.read_text())
        base_digest_med = mp.diagnostic_policy_digest(meditate, [], pol)
        base_digest_sw = mp.diagnostic_policy_digest(swift, [], pol)
        raw_sel = copy.deepcopy(base_raw)
        for x in raw_sel['row_exclusions']:
            if x['row'] == '.accuracy' and x['when'] == 'not_foe_targeting':
                x['reason'] = x['reason'] + ' (selected rule edited)'
        pol_sel = mp.diagnostic_build_policy(raw_sel)
        self.assertNotEqual(mp.diagnostic_policy_digest(meditate, [], pol_sel), base_digest_med)
        self.assertEqual(mp.diagnostic_policy_digest(swift, [], pol_sel), base_digest_sw)
        raw_unsel = copy.deepcopy(base_raw)
        for x in raw_unsel['row_exclusions']:
            if x['row'] == '.accuracy' and x['when'] == 'always_hits':
                x['reason'] = x['reason'] + ' (unselected rule edited)'
        pol_unsel = mp.diagnostic_build_policy(raw_unsel)
        self.assertEqual(mp.diagnostic_policy_digest(meditate, [], pol_unsel), base_digest_med)
        self.assertNotEqual(mp.diagnostic_policy_digest(swift, [], pol_unsel), base_digest_sw)
        # Swapping declaration order flips BOTH the selected rule and the digest together
        raw_swapped = copy.deepcopy(base_raw)
        accs = [i for i, x in enumerate(raw_swapped['row_exclusions']) if x['row'] == '.accuracy']
        self.assertEqual(len(accs), 2)
        raw_swapped['row_exclusions'][accs[0]], raw_swapped['row_exclusions'][accs[1]] = (
            raw_swapped['row_exclusions'][accs[1]], raw_swapped['row_exclusions'][accs[0]])
        pol_swapped = mp.diagnostic_build_policy(raw_swapped)
        self.assertEqual(mp.diagnostic_effective_row_exclusions(pol_swapped, meditate, [])['.accuracy'].when, 'always_hits')
        self.assertEqual(mp.diagnostic_effective_policy(meditate, [], pol_swapped)['row_exclusions']['.accuracy']['when'], 'always_hits')
        self.assertNotEqual(mp.diagnostic_policy_digest(meditate, [], pol_swapped), base_digest_med)
        # Retained digest with changed selected declaration in self_test refused at record-reading boundary
        prov = dict(backend='cpu', device_leg='not run', engine_source='x', simulator={})
        sc = [dict(name='a', lanes=4, steps=1, requests_compared=4, uses=4, status_counts={'EXACT': 4},
                   cases=[], unmapped_volatiles={}, coverage=dict(uses=4), not_exact=[])]
        muts = [dict(entry='row .accuracy', leaf='.accuracy[184]', leaves_named=['.accuracy[184]'],
                     detected=False, attributed=False, blocking=False,
                     exempt=f'{sel_med[".accuracy"].when}: {sel_med[".accuracy"].reason}', detail='still exact')]
        cov_med = self.coverage(applied=Counter({'selfboost:atk+1': 20}))
        rec = self._as_stored_record(mp.diagnostic_record('meditate', f, [], sc, cov_med, muts, prov, [], policy=pol))
        self.assertEqual(rec['verdict']['state'], 'PROVEN')
        self.assertEqual(mp._verify_record(rec), rec)
        bad_sel = copy.deepcopy(rec)
        bad_sel['self_test'][0]['exempt'] = bad_sel['self_test'][0]['exempt'] + ' (edited)'
        with self.assertRaises(ValueError):
            mp._verify_record(bad_sel)
        bad_wrong_rule = copy.deepcopy(rec)
        always_rule = next(x for x in pol.row_exclusions if x.row == '.accuracy' and x.when == 'always_hits')
        bad_wrong_rule['self_test'][0]['exempt'] = f'{always_rule.when}: {always_rule.reason}'
        with self.assertRaises(ValueError):
            mp._verify_record(bad_wrong_rule)

    def test_record_reading_boundary_authenticates_policy_digest_and_content(self):
        f = facts()
        pol = mp.load_policy()
        meditate = dict(f['moves']['substitute'], id='meditate', name='Meditate', accuracy=True, target='self',
                        boosts={'atk': 1}, fns=dict(move=[], condition=[], self=[]))
        f['moves']['meditate'] = meditate
        prov = dict(backend='cpu', device_leg='not run', engine_source='x', simulator={})
        sc = [dict(name='a', lanes=4, steps=1, requests_compared=4, uses=4, status_counts={'EXACT': 4},
                   cases=[], unmapped_volatiles={}, coverage=dict(uses=4), not_exact=[])]
        sel = mp.diagnostic_effective_row_exclusions(pol, meditate, [])
        muts = [
            dict(entry='row .accuracy', leaf='.accuracy[184]', leaves_named=['.accuracy[184]'],
                 detected=False, attributed=False, blocking=False,
                 exempt=f'{sel[".accuracy"].when}: {sel[".accuracy"].reason}', detail='still exact'),
            dict(entry='row .effects.self_boosts', leaf='.effects.self_boosts[184]', leaves_named=['.effects.self_boosts[184]'],
                 detected=True, attributed=True, blocking=True, exempt=None, detail='caught'),
        ]
        cov_med = self.coverage(applied=Counter({'selfboost:atk+1': 20}))
        rec = self._as_stored_record(mp.diagnostic_record('meditate', f, [], sc, cov_med, muts, prov, [], policy=pol))
        self.assertEqual(rec['verdict']['state'], 'PROVEN')
        self.assertEqual(mp._verify_record(rec), rec)
        # Record with non-empty contract: adding/removing/altering ANY contract row under retained contract_digest refuses
        c_tackle = [
            dict(id='ability:overgrow:attacker', kind='ability', name='Overgrow', ref='overgrow', side='attacker',
                 why=['onModifyAtk'], placeable=True),
            dict(id='ability:pressure:defender', kind='ability', name='Pressure', ref='pressure', side='defender',
                 why=['onDeductPP'], placeable=True),
        ]
        rec_c = self._as_stored_record(mp.diagnostic_record('tackle', f, c_tackle, sc, self.coverage(), [], prov, [], policy=pol))
        self.assertEqual(mp._verify_record(rec_c), rec_c)
        # Remove a non-policy ability row (policy_digest unchanged, contract_digest retained) -> refused!
        removed_row = copy.deepcopy(rec_c);removed_row['contract'].pop(0)
        with self.assertRaises(ValueError): mp._verify_record(removed_row)
        # Add an extra contract row under retained contract_digest -> refused!
        added_row = copy.deepcopy(rec_c)
        added_row['contract'].append(dict(id='ability:blaze:attacker', kind='ability', name='Blaze', ref='blaze',
                                          side='attacker', why=['onModifySpA'], placeable=True, encountered=0, outcomes={}))
        with self.assertRaises(ValueError): mp._verify_record(added_row)
        # Alter a contract row's why under retained contract_digest -> refused!
        edited_why = copy.deepcopy(rec_c);edited_why['contract'][0]['why'] = ['onHit']
        with self.assertRaises(ValueError): mp._verify_record(edited_why)
        # contract_digest omitted, malformed, or stale -> refused!
        omit_cd = copy.deepcopy(rec_c);del omit_cd['contract_digest']
        with self.assertRaises(ValueError): mp._verify_record(omit_cd)
        bad_cd = copy.deepcopy(rec_c);bad_cd['contract_digest'] = rec_c['contract_digest'].upper()
        with self.assertRaises(ValueError): mp._verify_record(bad_cd)
        stale_cd = copy.deepcopy(rec_c);stale_cd['contract_digest'] = '0' * 64
        with self.assertRaises(ValueError): mp._verify_record(stale_cd)
        # Diagnostic / candidate record is refused by defence-in-depth _verify_record
        diag = mp.diagnostic_record('meditate', f, [], sc, cov_med, muts, prov, [], policy=pol)
        with self.assertRaises(ValueError):
            mp._verify_record(diag)
        # Even with RECORD_SCHEMA spoofed, a record carrying diagnostic=True or promotable=False is refused
        with self.assertRaises(ValueError):
            mp._verify_record(dict(rec, diagnostic=True))
        with self.assertRaises(ValueError):
            mp._verify_record(dict(rec, promotable=False))
        # Historical embedded SHA fields also require exact 64 lowercase hex (Rule 9)
        bad_hist = copy.deepcopy(rec)
        bad_hist['provenance'] = dict(prov, simulator=dict(compiled_tree='A' * 64))
        with self.assertRaises(ValueError):
            mp._verify_record(bad_hist)
        # 1. policy_digest omitted
        omitted = copy.deepcopy(rec);del omitted['policy_digest']
        with self.assertRaises(ValueError): mp._verify_record(omitted)
        # 2. policy_digest malformed (must be exact 64 lowercase hex str)
        for bad_pd in (rec['policy_digest'].upper(), rec['policy_digest'][:-1], rec['policy_digest'] + '0',
                       'g' + '0' * 63, '', None, 123, UserString(rec['policy_digest'])):
            bad = copy.deepcopy(rec);bad['policy_digest'] = bad_pd
            with self.subTest(malformed_digest=repr(bad_pd)), self.assertRaises(ValueError):
                mp._verify_record(bad)
        # 3. policy_digest stale (valid 64 lowercase hex, wrong value)
        for stale_pd in ('0' * 64, mp.diagnostic_policy_digest(f['moves']['tackle'], [], pol)):
            bad = copy.deepcopy(rec);bad['policy_digest'] = stale_pd
            with self.subTest(stale_digest=stale_pd), self.assertRaises(ValueError):
                mp._verify_record(bad)
        # 4. Retained digest with changed content (Rule 8b)
        tamper_cases = [
            ('move_data.target changed', lambda r: r['move_data'].update(target='normal')),
            ('move_data.category changed', lambda r: r['move_data'].update(category='Physical')),
            ('move_data.damage changed', lambda r: r['move_data'].update(damage=40)),
            ('move_data.fns changed', lambda r: r['move_data'].update(fns={'move': ['damageCallback'], 'condition': [], 'self': []})),
            ('contract changed', lambda r: r['contract'].append(dict(
                id='ability:wonderguard:defender', kind='ability', name='Wonder Guard', ref='wonderguard',
                side='defender', why=['onTryHit'], placeable=True, encountered=0, outcomes={}))),
            ('minimums changed', lambda r: r['minimums']['uses'].update(value=1)),
            ('handler_gaps changed', lambda r: r['handler_gaps'].append('fake gap')),
            ('self_test blocking flipped', lambda r: r['self_test'][1].update(blocking=False)),
            ('self_test exempt forged', lambda r: r['self_test'][1].update(exempt='always: forged')),
            ('partial policy summary re-added', lambda r: r.update(policy=dict(exemptions=[], handler_gaps=[], handled=[]))),
        ]
        for label, mutate_fn in tamper_cases:
            bad = copy.deepcopy(rec)
            mutate_fn(bad)
            with self.subTest(rule8b=label), self.assertRaises(ValueError):
                mp._verify_record(bad)
        # On a foe-targeting accuracy=True move (Swift), always_hits is selected, so changing accuracy under retained digest refuses
        swift = dict(f['moves']['tackle'], id='swift', name='Swift', accuracy=True, target='allAdjacentFoes')
        f['moves']['swift'] = swift
        rec_sw = self._as_stored_record(mp.diagnostic_record('swift', f, [], sc, self.coverage(), [], prov, [], policy=pol))
        self.assertEqual(rec_sw['verdict']['state'], 'PROVEN')
        self.assertEqual(mp._verify_record(rec_sw), rec_sw)
        bad_sw = copy.deepcopy(rec_sw);bad_sw['move_data']['accuracy'] = 100
        with self.assertRaises(ValueError):
            mp._verify_record(bad_sw)

    def test_rule8d_shockwave_counterexample_refused_on_construction_and_read(self):
        """Rule 8d defence-in-depth behind the pin: the exact committed Shock Wave evidence (THIN; sole unmet obligation
        .always_hit[278] SURVIVED and blocking; both original digests retained) cannot be turned into an accepted PROVEN
        record via EITHER (a) public registered construction (removed) / derivation under registered policy, OR
        (b) relabelling a diagnostic_record / omitting its unmet obligation at _verify_record(). Legitimate conditional
        exemptions (Color Change same_current_type) still derive PROVEN and pass _verify_record while tampering refuses."""
        pol = mp.load_policy()
        sw = self._unfreeze(mp.load_registered_record('shockwave'))
        self.assertEqual(sw['verdict']['state'], 'THIN')
        unmet = [r for r in sw['requirements'] if not r['met']]
        self.assertEqual([r['name'] for r in unmet], ['self-test row .always_hit .always_hit[278]'])
        ah_mut = next(x for x in sw['self_test'] if x['entry'] == 'row .always_hit')
        self.assertEqual(ah_mut['result'], 'SURVIVED')
        self.assertIs(ah_mut['detected'], False)
        self.assertIs(ah_mut['blocking'], True)
        self.assertIsNone(ah_mut['exempt'])
        # Build a diagnostic policy that additionally excludes .always_hit when always_hits holds
        raw_diag = json.loads(mp.POLICY_PATH.read_text())
        raw_diag['row_exclusions'] = list(raw_diag['row_exclusions']) + [
            dict(row='.always_hit', when='always_hits', reason='diagnostic counterexample exclusion')]
        diag_pol = mp.diagnostic_build_policy(raw_diag)
        # Reconstruct Shock Wave's exact inputs from the committed record
        sw_move, sw_specs = mp._move_and_contract_from_record(sw)
        sw_move_full = dict(sw_move, name=sw['name'])
        sw_facts = dict(moves={'shockwave': sw_move_full})
        sw_cov = mc.new_coverage()
        sw_cov.update(uses=sw['coverage']['uses'], hits=sw['coverage']['hits'],
                      misses=sw['coverage']['misses'], crits=sw['coverage']['crits'])
        for k in ('applied', 'eligible_applied', 'eligible_not_applied', 'unmet_precondition'):
            sw_cov[k] = Counter(sw['coverage'][k])
        for e in sw['contract']:
            c_ent = Counter(e['outcomes']);c_ent['encountered'] = e['encountered']
            sw_cov['entries'][e['id']] = c_ent
        # Extract per-scenario exact-lane uses and threshold/control/boundary items from committed record
        exec_uses = {r['name'][len('executed in '):]: int(r['detail'].split()[0])
                     for r in sw['requirements'] if r['name'].startswith('executed in ')}
        sw_scenarios = [dict(name=s['name'], lanes=s['lanes'], steps=s['max_steps'],
                             requests_compared=s['requests_compared'], uses=s['uses'],
                             status_counts=dict(s['status_counts']), device=s['device'],
                             cases=[dict(label=lbl) for lbl in s['cases']], unmapped_volatiles={},
                             coverage=dict(uses=exec_uses[s['name']]), not_exact=[])
                        for s in sw['compared']['scenarios']]
        sw_cases = [{k: v for k, v in t.items() if k != 'note'} for t in sw['thresholds'] if t.get('note') is None]
        for c_thr in sw_cases:
            lbl = c_thr['label'];exp = c_thr['expect']
            n_q = int(next(r['detail'] for r in sw['requirements'] if r['name'] == f'threshold {lbl} ({exp})').split()[0])
            box = dict(hits=0, misses=0, crits=0, hit_no_crit=0, eligible_applied=Counter(), eligible_not_applied=Counter())
            if exp == 'crit': box['crits'] = n_q
            elif exp in ('no_crit', 'hit_no_crit'): box['hit_no_crit'] = n_q
            elif exp == 'hit': box['hits'] = n_q
            elif exp == 'miss': box['misses'] = n_q
            sw_cov['cases'][lbl] = box
        sw_controls = [r['name'][len('negative control '):] for r in sw['requirements'] if r['name'].startswith('negative control ')]
        sw_boundaries = [(r['name'], r['met'], r['detail']) for r in sw['requirements'] if r['name'].startswith('boundary ')]
        sw_muts = [dict(entry=x['entry'], leaf=x['leaf'], leaves_named=list(x['leaves']), detected=x['detected'],
                        attributed=x['attributed'], blocking=x['blocking'], exempt=x['exempt'], detail=x['detail'])
                   for x in sw['self_test']]
        sw_prov = dict(backend='cpu', device_leg='not run', engine_source='x', simulator={})
        # Diagnostic path under diag_pol with .always_hit excluded derives PROVEN (marked diagnostic=True, promotable=False)
        diag_muts = [dict(x, blocking=False, exempt='always_hits: diagnostic counterexample exclusion')
                     if x['entry'] == 'row .always_hit' else x for x in sw_muts]
        diag_rec = mp.diagnostic_record('shockwave', sw_facts, sw_specs, sw_scenarios, sw_cov, diag_muts, sw_prov,
                                        sw_cases, policy=diag_pol, controls=sw_controls, boundaries=sw_boundaries)
        self.assertIs(diag_rec['diagnostic'], True)
        self.assertIs(diag_rec['promotable'], False)
        self.assertEqual(diag_rec['schema'], mp.DIAGNOSTIC_RECORD_SCHEMA)
        self.assertEqual(diag_rec['verdict']['state'], 'PROVEN')
        self.assertNotIn('self-test row .always_hit .always_hit[278]', [r['name'] for r in diag_rec['requirements']])
        # ROUTE (a) — Public registered constructor record() and derive_verdict() are removed;
        # under the registered policy, diagnostic_derive_verdict/diagnostic_record derive THIN and refuse diag_muts
        self.assertFalse(hasattr(mp, 'record'))
        self.assertFalse(hasattr(mp, 'derive_verdict'))
        reg_diag = mp.diagnostic_record('shockwave', sw_facts, sw_specs, sw_scenarios, sw_cov, sw_muts, sw_prov,
                                        sw_cases, policy=pol, controls=sw_controls, boundaries=sw_boundaries)
        self.assertEqual(reg_diag['verdict']['state'], 'THIN')
        self.assertEqual(reg_diag['policy_digest'], sw['policy_digest'])
        self.assertEqual(reg_diag['contract_digest'], sw['contract_digest'])
        self.assertEqual([r['name'] for r in reg_diag['requirements'] if not r['met']],
                         ['self-test row .always_hit .always_hit[278]'])
        with self.assertRaises(ValueError):
            mp.diagnostic_derive_verdict(sw_move_full, sw_specs, sw_scenarios, sw_cov, diag_muts, sw_cases,
                                         policy=pol, controls=sw_controls, boundaries=sw_boundaries)
        with self.assertRaises(ValueError):
            mp.diagnostic_record('shockwave', sw_facts, sw_specs, sw_scenarios, sw_cov, diag_muts, sw_prov, sw_cases,
                                 policy=pol, controls=sw_controls, boundaries=sw_boundaries)
        # ROUTE (b) — Reader defence-in-depth _verify_record():
        # 1. Relabelled diagnostic_record (markers stripped, schema relabelled, registered policy_digest restored)
        relabelled_1 = self._as_stored_record(diag_rec)
        relabelled_1['policy_digest'] = sw['policy_digest']
        with self.assertRaises(ValueError):
            mp._verify_record(relabelled_1)
        # 2. Relabelled diagnostic_record with original blocking SURVIVED .always_hit self_test ALSO restored,
        #    leaving both digests intact, blocking mutation SURVIVED, requirement omitted, verdict PROVEN
        relabelled_2 = copy.deepcopy(relabelled_1)
        relabelled_2['self_test'] = copy.deepcopy(sw['self_test'])
        self.assertEqual(relabelled_2['policy_digest'], sw['policy_digest'])
        self.assertEqual(relabelled_2['contract_digest'], sw['contract_digest'])
        with self.assertRaises(ValueError):
            mp._verify_record(relabelled_2)
        # 3. Committed shockwave.json with unmet .always_hit requirement omitted and verdict promoted to PROVEN
        omit_req = copy.deepcopy(sw)
        omit_req['requirements'] = [r for r in omit_req['requirements'] if r['name'] != 'self-test row .always_hit .always_hit[278]']
        omit_req['verdict']['state'] = 'PROVEN';omit_req['reasons']['state'] = []
        with self.assertRaises(ValueError):
            mp._verify_record(omit_req)
        # 4. Committed shockwave.json with unmet .always_hit requirement flipped to met=True and verdict PROVEN
        flip_req = copy.deepcopy(sw)
        for r in flip_req['requirements']:
            if r['name'] == 'self-test row .always_hit .always_hit[278]': r['met'] = True
        flip_req['verdict']['state'] = 'PROVEN';flip_req['reasons']['state'] = []
        with self.assertRaises(ValueError):
            mp._verify_record(flip_req)
        # 5. Committed shockwave.json with unmet requirement kept False but verdict promoted to PROVEN (with/without reasons)
        promote_only = copy.deepcopy(sw)
        promote_only['verdict']['state'] = 'PROVEN';promote_only['reasons']['state'] = []
        with self.assertRaises(ValueError):
            mp._verify_record(promote_only)
        promote_keep_reasons = copy.deepcopy(sw)
        promote_keep_reasons['verdict']['state'] = 'PROVEN'
        with self.assertRaises(ValueError):
            mp._verify_record(promote_keep_reasons)
        # 5b. Committed shockwave.json with contract obligations omitted (leaving self_test & verdict untouched) refuses
        omit_contract = copy.deepcopy(sw)
        omit_contract['requirements'] = [r for r in omit_contract['requirements'] if not r['name'].startswith('contract ')]
        with self.assertRaises(ValueError):
            mp._verify_record(omit_contract)
        # 6. Legitimate conditional exemption (Color Change same_current_type): derives PROVEN and passes _verify_record,
        #    and tampering with its evidence under retained digests is refused by _verify_record
        f = facts()
        eid = 'ability:colorchange:defender'
        c_cc = [dict(id=eid, kind='ability', name='Color Change', ref='colorchange', side='defender',
                     why=['onDamagingHit'], placeable=True)]
        sc_cc = [dict(name='a', lanes=4, steps=1, requests_compared=4, uses=4, status_counts={'EXACT': 4},
                      cases=[], unmapped_volatiles={}, coverage=dict(uses=4), not_exact=[])]
        cov_cc = self.coverage()
        cov_cc['entries'][eid + mc.SAME_TYPE] = Counter(encountered=20)
        cov_cc['unmet_precondition'][eid] = 20
        muts_cc = [dict(entry=eid, leaf='.cc[1]', leaves_named=['.cc[1]'], detected=False, attributed=False,
                        blocking=True, exempt=None, detail='every scenario still exact')]
        rec_cc = self._as_stored_record(mp.diagnostic_record('tackle', f, c_cc, sc_cc, cov_cc, muts_cc, sw_prov, [], policy=pol))
        self.assertEqual(rec_cc['verdict']['state'], 'PROVEN')
        self.assertEqual(mp._verify_record(rec_cc), rec_cc)
        for label, mutate_fn in (
            ('same_type below minimum', lambda r: [e.update(encountered=19) for e in r['contract'] if e['id'] == eid + mc.SAME_TYPE]),
            ('mixed history unmet > same', lambda r: r['coverage']['unmet_precondition'].update({eid: 21})),
            ('other-type hit added', lambda r: [e.update(encountered=1) for e in r['contract'] if e['id'] == eid]),
            ('unknown encounter added', lambda r: r['contract'].append(dict(
                id=eid + mc.UNKNOWN_ENCOUNTER, kind='negative-control', encountered=1, outcomes={}))),
        ):
            bad_cc = copy.deepcopy(rec_cc)
            mutate_fn(bad_cc)
            with self.subTest(conditional_tamper=label), self.assertRaises(ValueError):
                mp._verify_record(bad_cc)

    def test_rule2b_nested_json_exact_types_refuse_bool_and_float_for_int(self):
        """Rule 2b: at the JSON record boundary (defence-in-depth _verify_record behind the pin), validate exact nested
        keys and exact primitive types (bool is not int; 1.0 is not 1; UserString is not str) BEFORE any equality, on
        minimums and every other derived policy/evidence structure checked at that boundary."""
        med = self._unfreeze(mp.load_registered_record('meditate'))
        blizz = self._unfreeze(mp.load_registered_record('blizzard'))
        aero = self._unfreeze(mp.load_registered_record('aeroblast'))
        # Synthetic record with a genuine non-empty handler_gaps entry for exact-str checking
        f_gap = facts()
        f_gap['moves']['tackle'] = dict(f_gap['moves']['tackle'], fns=dict(move=['basePowerCallback'], condition=[], self=[]))
        sc_gap = [dict(name='a', lanes=4, steps=1, requests_compared=4, uses=4, status_counts={'EXACT': 4},
                       cases=[], unmapped_volatiles={}, coverage=dict(uses=4), not_exact=[])]
        prov_gap = dict(backend='cpu', device_leg='not run', engine_source='x', simulator={})
        rec_gap = self._as_stored_record(mp.diagnostic_record('tackle', f_gap, [], sc_gap, self.coverage(), [], prov_gap, [],
                                                              policy=mp.load_policy()))
        self.assertTrue(rec_gap['handler_gaps'])
        cases = [
            ('minimums.entry.value bool True for 1', med, lambda r: r['minimums']['entry'].update(value=True)),
            ('minimums.entry.value float 1.0 for 1', med, lambda r: r['minimums']['entry'].update(value=1.0)),
            ('minimums.uses.value float 100.0 for 100', med, lambda r: r['minimums']['uses'].update(value=100.0)),
            ('minimums.entry extra key', med, lambda r: r['minimums']['entry'].update(extra=1)),
            ('minimums.entry missing basis', med, lambda r: r['minimums']['entry'].pop('basis')),
            ('minimums.entry UserString basis', med, lambda r: r['minimums']['entry'].update(basis=UserString(r['minimums']['entry']['basis']))),
            ('minimums UserString outer key', med, lambda r: r.update(minimums={UserString(k) if k == 'entry' else k: v for k, v in r['minimums'].items()})),
            ('handler_gaps UserString item', rec_gap, lambda r: r.update(handler_gaps=[UserString(g) for g in r['handler_gaps']])),
            ('move_data.base_power float', blizz, lambda r: r['move_data'].update(base_power=float(r['move_data']['base_power']))),
            ('move_data.base_power bool False for 0', med, lambda r: r['move_data'].update(base_power=False)),
            ('move_data.secondaries.chance float', blizz, lambda r: r['move_data']['secondaries'][0].update(chance=10.0)),
            ('move_data.secondaries.chance bool', blizz, lambda r: r['move_data']['secondaries'][0].update(chance=True)),
            ('move_data.boosts value float', med, lambda r: r['move_data']['boosts'].update(atk=1.0)),
            ('move_data.boosts value bool True for 1', med, lambda r: r['move_data']['boosts'].update(atk=True)),
            ('coverage.uses float', med, lambda r: r['coverage'].update(uses=float(r['coverage']['uses']))),
            ('coverage.misses bool False for 0', med, lambda r: r['coverage'].update(misses=False)),
            ('compared.scenarios.status_counts float', med, lambda r: r['compared']['scenarios'][0]['status_counts'].update(
                EXACT=float(r['compared']['scenarios'][0]['status_counts']['EXACT']))),
            ('compared.battles float', med, lambda r: r['compared'].update(battles=float(r['compared']['battles']))),
            ('requirements.met int 1 for True', med, lambda r: r['requirements'][0].update(met=1)),
            ('self_test.blocking int 1 for True', blizz, lambda r: r['self_test'][0].update(blocking=1)),
            ('registry_eligible int 0 for False', med, lambda r: r.update(registry_eligible=0)),
            ('deferred_classes.lanes float', aero, lambda r: r['deferred_classes']['CC-FAINT'].update(lanes=float(r['deferred_classes']['CC-FAINT']['lanes']))),
        ]
        for label, base, mutate_fn in cases:
            bad = copy.deepcopy(base)
            mutate_fn(bad)
            with self.subTest(rule2b=label), self.assertRaises(ValueError):
                mp._verify_record(bad)
        # Round-trip exact JSON-decoded boundary checks (True and 1.0 in JSON text)
        for tag, val in (('bool_true', True), ('float_1_0', 1.0)):
            bad = copy.deepcopy(med)
            bad['minimums']['entry']['value'] = val
            decoded = json.loads(json.dumps(bad), object_pairs_hook=mp._no_duplicate_keys)
            with self.subTest(json_roundtrip=tag), self.assertRaises(ValueError):
                mp._verify_record(decoded)

    def test_introspective_adversary_every_public_callable_method_and_property(self):
        """WORKER-RULES rules 7-9: explicitly classify EVERY public callable, EVERY parameter of every public callable,
        and EVERY public class/method/property of gpu_engine/move_proof_contract.py and gpu_engine/move_proof.py (zero
        heuristics; any unclassified symbol or parameter fails), then attack every taker parameter and every record
        property/method/__eq__/__hash__ with every malformed generator and assert ValueError every time."""
        pol = mp.load_policy()
        # Positive fixtures with NON-EMPTY nested fields, verified against independent expectations
        self.assertGreater(len(pol.exemptions), 0)
        self.assertGreater(len(pol.row_exclusions), 0)
        self.assertGreater(len(pol.handled), 0)
        self.assertGreater(len(pol.handled[0].requires), 0)
        self.assertGreater(len(pol.leaf_exclusions), 0)
        self.assertGreater(len(pol.conditional_exemptions), 0)

        # Explicit per-function AND per-parameter classification tables.
        # Each function entry: name -> (role, {param_name: ('taker', kind, checked_against) | ('not_taker', reason)})
        NT = lambda reason: ('not_taker', reason)
        TK = lambda kind, against: ('taker', kind, against)

        MC_FUNCTIONS = {
            'build_minimums': ('taker', {'entries': TK('minimums_mapping_build', 'exact dict/MappingProxyType, MINIMUM_KEYS, exact MinimumRule/2-tuple')}),
            'check_minimums': ('taker', {'entries': TK('minimums_mapping_check', 'exact MappingProxyType, MINIMUM_KEYS, validated MinimumRule')}),
            'build_preconditions': ('taker', {'entries': TK('preconditions_mapping_build', 'exact dict/MappingProxyType, PRECONDITION_KEYS, closed predicates by identity')}),
            'check_preconditions': ('taker', {'entries': TK('preconditions_mapping_check', 'exact MappingProxyType, PRECONDITION_KEYS, per-key predicate identity')}),
            'build_witnesses': ('taker', {'entries': TK('witnesses_mapping_build', 'exact dict/MappingProxyType, WITNESS_KEYS, exact non-empty str')}),
            'check_witnesses': ('taker', {'entries': TK('witnesses_mapping_check', 'exact MappingProxyType, WITNESS_KEYS, exact non-empty str')}),
            'add_use': ('not_taker', {p: NT('pure protocol coverage accumulator') for p in ('cov', 'outcome', 'case_label', 'entries', 'unmet', 'rolls', 'witnessed')}),
            'blockers_from_contract': ('not_taker', {'contract': NT('pure simulator-contract parser'), 'facts': NT('optional facts dict')}),
            'checks_type_immunity': ('not_taker', {'move': NT('pure move-data predicate')}),
            'classify_use': ('not_taker', {p: NT('pure protocol use classifier') for p in ('use', 'move', 'pre_target', 'pre_user', 'blockers')}),
            'damaging': ('not_taker', {'move': NT('pure move-data predicate')}),
            'defining_state': ('not_taker', {'move': NT('pure move-data comparison contract')}),
            'dynamic_type_move': ('not_taker', {'move': NT('pure move-data predicate')}),
            'effects': ('not_taker', {'move': NT('pure move-data effect extractor')}),
            'filler_allowed': ('not_taker', {'move': NT('pure move-data predicate')}),
            'foe_targeting': ('not_taker', {'move': NT('pure move-data predicate')}),
            'interaction_contract': ('not_taker', {p: NT('pure simulator-facts contract builder') for p in ('move', 'facts', 'abilities', 'items', 'holders')}),
            'merge_coverage': ('not_taker', {'covs': NT('pure coverage dict merger')}),
            'mutation_class': ('not_taker', {'m': NT('pure mutation dict classifier')}),
            'new_coverage': ('not_taker', {}),
            'out_of_format': ('not_taker', {p: NT('pure simulator-facts filter') for p in ('move', 'facts', 'abilities', 'items')}),
            'parse_uses': ('not_taker', {'lines': NT('protocol lines'), 'move_name': NT('move display name')}),
            'precondition_held': ('not_taker', {'ref': NT('ability/item ref str; reads module PRECONDITIONS'), 'ctx': NT('use context dict')}),
            'requirements': ('not_taker', {p: NT('policy-free baseline coverage evaluator (Rule 8d: no exemptions/conditional/requires)') for p in ('move', 'contract', 'cov', 'scenario_uses', 'cases', 'mutations', 'controls', 'boundaries')}),
            'same_current_type': ('not_taker', {'ref': NT('ability ref str'), 'c': NT('use context dict')}),
            'self_boosts': ('not_taker', {'move': NT('pure move-data boost extractor')}),
            'state_verdict': ('not_taker', {p: NT('pure verdict reducer') for p in ('lane_counts', 'reqs', 'unmapped', 'defining', 'handler_gaps', 'lane_details')}),
            'statuses': ('not_taker', {'move': NT('pure move-data status extractor')}),
            'target_boosts': ('not_taker', {'move': NT('pure move-data boost extractor')}),
            'threshold_cases': ('not_taker', {'move': NT('pure move dict'), 'crit': NT('int crit threshold or None')}),
            'volatiles': ('not_taker', {'move': NT('pure move-data volatile extractor')}),
            'witness_kind': ('not_taker', {'e': NT('pure contract-entry witness key lookup')}),
        }
        MC_CLASSES = {
            'MinimumRule': ('record', ('basis', 'count', 'index', 'value')),
            'PreconditionRule': ('record', ('count', 'description', 'index', 'predicate')),
        }
        MP_FUNCTIONS = {
            'check_policy': ('taker', {'policy': TK('MoveProofPolicy', 'exact MoveProofPolicy + nested entries + covering-test AST & CI tier'), 'root': NT('repo root Path')}),
            'diagnostic_build_policy': ('taker', {'raw': TK('policy_raw_mapping', 'exact dict/MappingProxyType, exact key sets, validated MoveProofPolicy'), 'root': NT('repo root Path')}),
            'diagnostic_effective_row_exclusions': ('taker', {
                'policy': TK('MoveProofPolicy', 'check_policy(policy)'),
                'move': TK('move_dict', '_check_move(move) exact dict & primitive types by identity'),
                'contract': TK('contract_entries', '_check_contract_entries(contract) exact list/tuple of complete contract dicts'),
            }),
            'diagnostic_effective_policy': ('taker', {
                'move': TK('move_dict', '_check_move(move)'),
                'contract': TK('contract_entries', '_check_contract_entries(contract)'),
                'policy': TK('MoveProofPolicy', 'check_policy(policy)'),
            }),
            'diagnostic_policy_digest': ('taker', {
                'move': TK('move_dict', '_check_move(move)'),
                'contract': TK('contract_entries', '_check_contract_entries(contract)'),
                'policy': TK('MoveProofPolicy', 'check_policy(policy)'),
            }),
            'diagnostic_derive_verdict': ('taker', {
                'move': TK('move_dict', '_check_move(move)'),
                'contract': TK('contract_entries', '_check_contract_entries(contract)'),
                'scenarios': TK('scenario_results', '_check_scenario_results(scenarios)'),
                'cov': NT('coverage dict'),
                'mutations': TK('mutations_list', '_check_self_test_policy(policy, ...)'),
                'cases': NT('threshold cases validated by _check_threshold_cases'),
                'policy': TK('MoveProofPolicy', 'check_policy(policy)'),
                'controls': NT('negative-control id sequence validated in _derive_outcome'),
                'boundaries': NT('boundary requirement 3-tuples validated in _derive_outcome'),
                'no_self_test': NT('exact bool flag'),
            }),
            'diagnostic_record': ('taker', {
                'move': NT('move id checked against facts.moves[move]'),
                'facts': NT('facts dict whose move entry is checked by _check_move'),
                'contract': TK('contract_entries', '_check_contract_entries(contract) + bound into contract_digest'),
                'scenarios': TK('scenario_results', '_check_scenario_results(scenarios)'),
                'cov': NT('coverage dict'),
                'mutations': TK('mutations_list', '_check_self_test_policy(policy, ...)'),
                'provenance': NT('provenance dict'), 'cases': NT('threshold cases'),
                'policy': TK('MoveProofPolicy', 'check_policy(policy); output marked diagnostic=True, promotable=False & DIAGNOSTIC_RECORD_SCHEMA'),
                'controls': NT('negative-control id sequence'), 'boundaries': NT('boundary requirement 3-tuples'),
                'no_self_test': NT('exact bool flag'),
            }),
            'load_registered_record': ('taker', {'move_name': TK('move_name', 'exact lowercase alnum str; manifest-pinned byte buffer -> _verify_record -> deeply immutable view')}),
            'effective_row_exclusions': ('taker', {'move_name': TK('move_name', 'exact lowercase alnum str; manifest-pinned _load_committed_record + pinned load_policy')}),
            'effective_policy': ('taker', {'move_name': TK('move_name', 'exact lowercase alnum str; manifest-pinned _load_committed_record + pinned load_policy -> deeply immutable view')}),
            'policy_digest': ('taker', {'move_name': TK('move_name', 'exact lowercase alnum str; manifest-pinned _load_committed_record + pinned load_policy')}),
            'load_facts': ('not_taker', {'node': NT('node executable path'), 'showdown_root': NT('Showdown checkout Path'), 'moves': NT('move id sequence')}),
            'load_policy': ('not_taker', {}),
            'registered_moves': ('not_taker', {}),
            'diagnostic_load_policy': ('not_taker', {'path': NT('filesystem Path; strict duplicate-key JSON decoder -> _build_policy'), 'root': NT('repo root Path')}),
            'apply_patches': ('taker', {'patches': TK('patch_targets', 'exact list/tuple of exact str targeting engine-table PATCH_ALLOWLIST only; proof/policy modules excluded by identity; Rule 2b primitive validation before conversion')}),
            'attributed': ('not_taker', {p: NT('pure first-divergence attribution check') for p in ('target', 'contract', 'move', 'fd')}),
            'boundary_requirements': ('not_taker', {p: NT('pure modified-threshold coverage check') for p in ('move', 'contract', 'scenarios', 'cov')}),
            'boundary_scenarios': ('not_taker', {p: NT('pure modified-threshold scenario builder') for p in ('move', 'scenarios', 'cov', 'lanes', 'steps')}),
            'build_scenarios': ('not_taker', {p: NT('pure scenario builder') for p in ('move_id', 'facts', 'contract', 'lanes', 'steps')}),
            'digest': ('not_taker', {'obj': NT('generic canonical JSON SHA-256 helper')}),
            'effectiveness': ('not_taker', {p: NT('pure type-chart multiplier') for p in ('facts', 'move_type', 'types')}),
            'encounters': ('not_taker', {p: NT('pure protocol encounter counter') for p in ('contract', 'use', 'outcome', 'pre_target', 'pre_user', 'control', 'move', 'rolls', 'sec_draw')}),
            'exact_lane_coverage': ('not_taker', {'lane_cov': NT('per-lane coverage list'), 'statuses': NT('per-lane statuses')}),
            'exact_lanes': ('not_taker', {'results': NT('scenario results list')}),
            'holders_of': ('not_taker', {p: NT('pure ability-holder lookup') for p in ('facts', 'aid', 'move_id')}),
            'lane_details': ('not_taker', {'results': NT('scenario results list')}),
            'lane_teams': ('not_taker', {'scenario': NT('scenario dict'), 'lane': NT('int lane index')}),
            'main': ('not_taker', {'argv': NT('CLI argv strings')}),
            'new_lines': ('not_taker', {'previous': NT('previous log tail'), 'current': NT('current log tail')}),
            'policy_choice': ('not_taker', {p: NT('pure seeded battle-action chooser') for p in ('scenario', 'lane', 'step', 'side', 'snap_side', 'moves')}),
            'scenario_uses': ('not_taker', {'results': NT('scenario results list')}),
            'secondary_control': ('not_taker', {'move': NT('pure move dict'), 'facts': NT('facts dict')}),
            'witnessed': ('not_taker', {p: NT('pure behavioural witness detector') for p in ('contract', 'use', 'outcome', 'pre_target', 'pre_user', 'move')}),
        }
        MP_CLASSES = {
            'ExemptionEntry': ('record', ('count', 'entry', 'index', 'leaf', 'move', 'reason', 'scope')),
            'RowExclusionEntry': ('record', ('count', 'index', 'reason', 'row', 'when')),
            'HandledEntry': ('record', ('count', 'handler', 'index', 'move', 'reason', 'requires', 'scope')),
            'LeafExclusionEntry': ('record', ('count', 'covered_by', 'entry_prefix', 'index', 'leaf', 'reason', 'requires_blocking_leaf')),
            'ConditionalExemptionEntry': ('record', ('count', 'entry_prefix', 'index', 'reason', 'rule')),
            'MoveProofPolicy': ('record', ('conditional_exemptions', 'count', 'exemptions', 'handled', 'index', 'leaf_exclusions', 'note', 'row_exclusions', 'schema')),
        }

        # 1. Exact enumeration check: EVERY public function, EVERY parameter name, EVERY public class, and EVERY
        #    public method/property must appear in the explicit table (zero heuristics; unclassified fails!).
        for mod_name, mod, fn_table, cls_table in (
            ('move_proof_contract', mc, MC_FUNCTIONS, MC_CLASSES),
            ('move_proof', mp, MP_FUNCTIONS, MP_CLASSES),
        ):
            found_fns, found_cls = set(), set()
            for k, v in vars(mod).items():
                if k.startswith('_') or inspect.ismodule(v):
                    continue
                if inspect.isclass(v):
                    if v.__module__ != mod.__name__:
                        continue
                    found_cls.add(k)
                    self.assertIn(k, cls_table, f'unclassified public class {mod_name}.{k}')
                    pub_members = tuple(sorted(m for m in dir(v) if not m.startswith('_')))
                    self.assertEqual(pub_members, cls_table[k][1], f'unclassified/changed public members on {mod_name}.{k}')
                elif callable(v):
                    if getattr(v, '__module__', None) != mod.__name__:
                        continue
                    found_fns.add(k)
                    self.assertIn(k, fn_table, f'unclassified public callable {mod_name}.{k}')
                    sig_params = tuple(inspect.signature(v).parameters.keys())
                    self.assertEqual(sig_params, tuple(fn_table[k][1].keys()),
                                     f'unclassified/mismatched parameters on {mod_name}.{k}')
            self.assertEqual(found_fns, set(fn_table), f'stale entries in {mod_name} function table')
            self.assertEqual(found_cls, set(cls_table), f'stale entries in {mod_name} class table')

        # 2. Malformed generators for every record class (exact type, length, primitives, spoofing metaclasses, nested fields)
        class _SpoofMeta(type):
            def __eq__(cls, other): return True
            def __hash__(cls): return hash(dict)
        class _SpoofDict(dict, metaclass=_SpoofMeta): pass
        class _SpoofList(list, metaclass=_SpoofMeta): pass

        valid_records = {
            'MinimumRule': mc.MINIMUMS['entry'],
            'PreconditionRule': mc.PRECONDITIONS['colorchange'],
            'ExemptionEntry': pol.exemptions[0],
            'RowExclusionEntry': pol.row_exclusions[0],
            'HandledEntry': pol.handled[0],
            'LeafExclusionEntry': pol.leaf_exclusions[0],
            'ConditionalExemptionEntry': pol.conditional_exemptions[0],
            'MoveProofPolicy': pol,
        }

        def malformed_records_for(name):
            good = valid_records[name]
            cls = type(good)
            snap = tuple(good)
            out = []
            extra = ['mutable']
            overlong = tuple.__new__(cls, (*snap, extra))
            out.append(('overlong_before_mutate', overlong, None))
            out.append(('overlong_after_mutate', overlong, lambda e=extra: e.append('mutated')))
            out.append(('shortened', tuple.__new__(cls, snap[:-1]), None))
            class Sub(cls): pass
            class SpoofSub(cls, metaclass=_SpoofMeta): pass
            out.append(('subclass', tuple.__new__(Sub, snap), None))
            out.append(('spoof_subclass', tuple.__new__(SpoofSub, snap), None))
            out.append(('plain_tuple', tuple(snap), None))
            for i, fname in enumerate(cls._fields):
                val = snap[i]
                if type(val) is str:
                    out.append((f'UserString_{fname}', tuple.__new__(cls, snap[:i] + (UserString(val),) + snap[i + 1:]), None))
                    out.append((f'empty_{fname}', tuple.__new__(cls, snap[:i] + ('',) + snap[i + 1:]), None))
                    out.append((f'whitespace_{fname}', tuple.__new__(cls, snap[:i] + ('   ',) + snap[i + 1:]), None))
                elif type(val) is int:
                    out.append((f'bool_True_{fname}', tuple.__new__(cls, snap[:i] + (True,) + snap[i + 1:]), None))
                    out.append((f'bool_False_{fname}', tuple.__new__(cls, snap[:i] + (False,) + snap[i + 1:]), None))
                    out.append((f'zero_{fname}', tuple.__new__(cls, snap[:i] + (0,) + snap[i + 1:]), None))
                    out.append((f'neg_{fname}', tuple.__new__(cls, snap[:i] + (-1,) + snap[i + 1:]), None))
                elif type(val) is tuple:
                    out.append((f'list_{fname}', tuple.__new__(cls, snap[:i] + (list(val),) + snap[i + 1:]), None))
                    out.append((f'spoof_list_{fname}', tuple.__new__(cls, snap[:i] + (_SpoofList(val),) + snap[i + 1:]), None))
                    if len(val) > 0 and type(val[0]) is str:
                        out.append((f'empty_tuple_{fname}', tuple.__new__(cls, snap[:i] + ((),) + snap[i + 1:]), None))
                        out.append((f'UserString_elem_{fname}', tuple.__new__(cls, snap[:i] + ((UserString(val[0]),) + val[1:],) + snap[i + 1:]), None))
                    elif len(val) > 0:
                        elem_cls = type(val[0])
                        bad_elem = tuple.__new__(elem_cls, (*tuple(val[0]), 'extra'))
                        out.append((f'bad_nested_elem_{fname}', tuple.__new__(cls, snap[:i] + ((bad_elem,) + val[1:],) + snap[i + 1:]), None))
            if name == 'PreconditionRule':
                out.append(('arbitrary_lambda_pred', tuple.__new__(cls, (snap[0], lambda c: True)), None))
            elif name == 'RowExclusionEntry':
                out.append(('unknown_when', tuple.__new__(cls, (snap[0], 'bogus_when', snap[2])), None))
            elif name == 'LeafExclusionEntry':
                out.append(('filename_covered_by', tuple.__new__(cls, snap[:3] + ('tests/test_x.py', snap[4])), None))
            elif name == 'ConditionalExemptionEntry':
                out.append(('unknown_rule', tuple.__new__(cls, (snap[0], 'bogus_rule', snap[2])), None))
            elif name == 'MoveProofPolicy':
                out.append(('bad_schema', tuple.__new__(cls, ('wrong.schema.v0',) + snap[1:]), None))
                out.append(('plain_dict', json.loads(mp.POLICY_PATH.read_text()), None))
            return out

        # 3. Attack EVERY public property, public method, and dunder reader of EVERY record class
        for rec_name, good in valid_records.items():
            cls = type(good)
            pub_members = sorted(m for m in dir(cls) if not m.startswith('_'))
            for case_label, bad, pre_hook in malformed_records_for(rec_name):
                if pre_hook is not None:
                    pre_hook()
                if isinstance(bad, cls):
                    for member in pub_members:
                        with self.subTest(record=rec_name, member=member, case=case_label):
                            attr = getattr(cls, member)
                            if isinstance(attr, property):
                                with self.assertRaises(ValueError): getattr(bad, member)
                            elif member == 'count':
                                with self.assertRaises(ValueError): bad.count(tuple.__getitem__(good, 0))
                            elif member == 'index':
                                with self.assertRaises(ValueError): bad.index(tuple.__getitem__(good, 0))
                            else:
                                self.fail(f'unhandled public member {rec_name}.{member}')
                    with self.subTest(record=rec_name, member='__eq__', case=case_label):
                        with self.assertRaises(ValueError): _ = (bad == good)
                        with self.assertRaises(ValueError): _ = (good == bad)
                    with self.subTest(record=rec_name, member='__ne__', case=case_label):
                        with self.assertRaises(ValueError): _ = (bad != good)
                    with self.subTest(record=rec_name, member='__hash__', case=case_label):
                        with self.assertRaises(ValueError): hash(bad)
                    with self.subTest(record=rec_name, member='__getitem__', case=case_label):
                        with self.assertRaises(ValueError): _ = bad[0]
                    with self.subTest(record=rec_name, member='_asdict', case=case_label):
                        with self.assertRaises(ValueError): bad._asdict()
                    with self.subTest(record=rec_name, member='_replace', case=case_label):
                        with self.assertRaises(ValueError): bad._replace(**{cls._fields[0]: tuple.__getitem__(good, 0)})
                else:
                    with self.subTest(record=rec_name, member='__eq__other', case=case_label):
                        with self.assertRaises(ValueError): _ = (good == bad)
            # Rule 9b: unbound foreign receivers (None and FakeReceiver with spoofed attributes), both operand orders,
            # and an overriding subclass probed through EVERY inherited method and property.
            class _FakeReceiver:
                _exact_cls = cls
                _fields = cls._fields
                @staticmethod
                def _validate(v): return v
                def __eq__(self, other): return True
                def __ne__(self, other): return False
                def __hash__(self): return 0
            class _OverrideSub(cls):
                def __eq__(self, other): return True
                def __hash__(self): return 0
            override_inst = tuple.__new__(_OverrideSub, tuple(good))
            foreigns = [('PlainTuple', tuple(good)), ('None', None), ('FakeReceiver', _FakeReceiver()), ('OverrideSub', override_inst)]
            def _assert_value_error(call):
                try:
                    res = call()
                except ValueError:
                    return
                except Exception as err:
                    self.fail(f'expected ValueError refusal before downstream operation, got {type(err).__name__}: {err}')
                self.fail(f'expected ValueError refusal, returned {res!r}')
            for flabel, foreign in foreigns:
                for member in pub_members:
                    with self.subTest(rule9b=rec_name, receiver=flabel, member=member):
                        attr = getattr(cls, member)
                        if isinstance(attr, property):
                            _assert_value_error(lambda a=attr, f=foreign: a.fget(f))
                            if flabel == 'OverrideSub':
                                _assert_value_error(lambda f=foreign, m=member: getattr(f, m))
                        elif member == 'count':
                            _assert_value_error(lambda f=foreign, g=good: cls.count(f, tuple.__getitem__(g, 0)))
                        elif member == 'index':
                            _assert_value_error(lambda f=foreign, g=good: cls.index(f, tuple.__getitem__(g, 0)))
                with self.subTest(rule9b=rec_name, receiver=flabel, member='dunders'):
                    for binop in ('__eq__', '__ne__', '__lt__', '__le__', '__gt__', '__ge__', '__add__'):
                        fn = getattr(cls, binop)
                        _assert_value_error(lambda fn=fn, f=foreign, g=good: fn(f, g))
                        _assert_value_error(lambda fn=fn, f=foreign, g=good: fn(g, f))
                        _assert_value_error(lambda fn=fn, f=foreign: fn(f, f))
                    _assert_value_error(lambda f=foreign: cls.__hash__(f))
                    _assert_value_error(lambda f=foreign: cls.__len__(f))
                    _assert_value_error(lambda f=foreign: cls.__bool__(f))
                    _assert_value_error(lambda f=foreign: cls.__getitem__(f, 0))
                    _assert_value_error(lambda f=foreign: cls.__iter__(f))
                    _assert_value_error(lambda f=foreign, g=good: cls.__contains__(f, tuple.__getitem__(g, 0)))
                    _assert_value_error(lambda f=foreign: cls.__mul__(f, 2))
                    _assert_value_error(lambda f=foreign: cls.__rmul__(f, 2))
                    _assert_value_error(lambda f=foreign: cls._asdict(f))
                    _assert_value_error(lambda f=foreign, g=good: cls._replace(f, **{cls._fields[0]: tuple.__getitem__(g, 0)}))
                    _assert_value_error(lambda f=foreign: cls.__copy__(f))
                    _assert_value_error(lambda f=foreign: cls.__deepcopy__(f, {}))
                    _assert_value_error(lambda f=foreign: cls.__repr__(f))
                    if flabel == 'OverrideSub':
                        _assert_value_error(lambda f=foreign, g=good: (f != g))
                        _assert_value_error(lambda f=foreign, g=good: (g != f))
                        _assert_value_error(lambda f=foreign, g=good: (f < g))
                        _assert_value_error(lambda f=foreign, g=good: (g < f))
                        _assert_value_error(lambda f=foreign: len(f))
                        _assert_value_error(lambda f=foreign: bool(f))
                        _assert_value_error(lambda f=foreign: f[0])
                        _assert_value_error(lambda f=foreign: list(f))
                        _assert_value_error(lambda f=foreign, g=good: (tuple.__getitem__(g, 0) in f))
                        _assert_value_error(lambda f=foreign, g=good: f.count(tuple.__getitem__(g, 0)))
                        _assert_value_error(lambda f=foreign, g=good: f.index(tuple.__getitem__(g, 0)))
                        _assert_value_error(lambda f=foreign: f._asdict())
                        _assert_value_error(lambda f=foreign, g=good: f._replace(**{cls._fields[0]: tuple.__getitem__(g, 0)}))

        # 4. Malformed generators for mapping takers, move/contract takers, move_name takers, and stored-record takers
        def bad_mappings_for(kind):
            if kind.startswith('minimums_'):
                base = dict(mc.MINIMUMS);bad_val = tuple.__new__(mc.MinimumRule, (True, 'basis'))
            elif kind.startswith('preconditions_'):
                base = dict(mc.PRECONDITIONS);bad_val = tuple.__new__(mc.PreconditionRule, ('desc', lambda c: True))
            elif kind.startswith('witnesses_'):
                base = dict(mc.WITNESSES);bad_val = UserString('ability')
            elif kind == 'policy_raw_mapping':
                base = json.loads(mp.POLICY_PATH.read_text());bad_val = 'not_a_list'
            else:
                raise AssertionError(kind)
            k0 = next(iter(base))
            cases = [
                ('empty_dict', {}),
                ('empty_proxy', MappingProxyType({})),
                ('spoof_dict', _SpoofDict(base)),
                ('wrong_key_UserString', {UserString(k) if k == k0 else k: v for k, v in base.items()}),
                ('wrong_key_int', {1 if k == k0 else k: v for k, v in base.items()}),
                ('omitted_key', {k: v for k, v in base.items() if k != k0}),
                ('extra_key', dict(base, extra_key=base[k0])),
                ('bad_value', dict(base, **{k0: bad_val})),
            ]
            if kind.endswith('_check'):
                cases.append(('plain_dict', dict(base)))
                cases = [(lbl, MappingProxyType(m) if (lbl != 'plain_dict' and type(m) is dict) else m) for lbl, m in cases]
            return cases

        f = facts();leer = f['moves']['leer']
        good_contract = [dict(id='ability:pressure:defender', kind='ability', name='Pressure', ref='pressure',
                              side='defender', why=['onDeductPP'], placeable=True)]
        bad_moves = [
            ('non_dict', ['not', 'dict']),
            ('spoof_dict', _SpoofDict(leer)),
            ('UserString_id', dict(leer, id=UserString('leer'))),
            ('bool_basePower', dict(leer, basePower=True)),
            ('False_accuracy', dict(leer, accuracy=False)),
            ('bad_fns', dict(leer, fns=['not_dict'])),
        ]
        bad_contracts = [
            ('non_seq', {'not': 'list'}),
            ('spoof_list', _SpoofList(good_contract)),
            ('spoof_entry_dict', [_SpoofDict(good_contract[0])]),
            ('missing_ref', [{k: v for k, v in good_contract[0].items() if k != 'ref'}]),
            ('extra_key', [dict(good_contract[0], extra='x')]),
            ('UserString_id', [dict(good_contract[0], id=UserString('ability:pressure:defender'))]),
            ('empty_why', [dict(good_contract[0], why=[])]),
            ('int_placeable', [dict(good_contract[0], placeable=1)]),
        ]
        bad_move_names = [
            ('empty', ''),
            ('UserString', UserString('meditate')),
            ('path_traversal', '../meditate'),
            ('uppercase', 'Meditate'),
            ('nonexistent', 'nosuchmove999'),
            ('int', 42),
        ]
        prov = dict(backend='cpu', device_leg='not run', engine_source='x', simulator={})
        sc = [dict(name='a', lanes=4, steps=1, requests_compared=4, uses=4, status_counts={'EXACT': 4},
                   cases=[], unmapped_volatiles={}, coverage=dict(uses=4), not_exact=[])]
        bad_scenarios = [
            ('non_seq', {'not': 'list'}),
            ('spoof_list', _SpoofList(sc)),
            ('spoof_entry', [_SpoofDict(sc[0])]),
            ('bool_status_count', [dict(sc[0], status_counts={'EXACT': True})]),
            ('float_status_count', [dict(sc[0], status_counts={'EXACT': 4.0})]),
            ('missing_coverage', [{k: v for k, v in sc[0].items() if k != 'coverage'}]),
            ('bool_cov_uses', [dict(sc[0], coverage=dict(uses=True))]),
        ]
        bad_mutations = [
            ('non_seq', {'not': 'list'}),
            ('spoof_list', _SpoofList([])),
            ('spoof_entry', [_SpoofDict(dict(entry='row .accuracy', leaf='.accuracy[1]', detected=True, attributed=True, blocking=True, exempt=None))]),
            ('int_blocking', [dict(entry='row .accuracy', leaf='.accuracy[1]', detected=True, attributed=True, blocking=1, exempt=None)]),
            ('policy_mismatch_nonblocking', [dict(entry='row .always_hit', leaf='.always_hit[1]', detected=False, attributed=False, blocking=False, exempt='always_hits: fake')]),
            ('mismatched_class', [dict(entry='row .accuracy', leaf='.accuracy[1]', detected=False, attributed=False, blocking=True, exempt=None, result='DETECTED')]),
        ]
        good_rec = self._as_stored_record(mp.diagnostic_record('leer', f, good_contract, sc, self.coverage(), [], prov, [], policy=pol))
        bad_min_bool = copy.deepcopy(good_rec);bad_min_bool['minimums']['entry']['value'] = True
        bad_min_float = copy.deepcopy(good_rec);bad_min_float['minimums']['entry']['value'] = 1.0
        bad_promote = copy.deepcopy(good_rec);bad_promote['verdict']['state'] = 'PROVEN';bad_promote['reasons']['state'] = []
        bad_omit_req = copy.deepcopy(good_rec)
        bad_omit_req['requirements'] = [r for r in bad_omit_req['requirements'] if not r['name'].startswith('contract ')]
        bad_stored_records = [
            ('non_dict', ['not', 'a', 'dict']),
            ('spoof_dict', _SpoofDict(good_rec)),
            ('diagnostic_rec', mp.diagnostic_record('leer', f, good_contract, sc, self.coverage(), [], prov, [], policy=pol)),
            ('missing_policy_digest', {k: v for k, v in good_rec.items() if k != 'policy_digest'}),
            ('missing_contract_digest', {k: v for k, v in good_rec.items() if k != 'contract_digest'}),
            ('malformed_digest_upper', dict(good_rec, policy_digest=good_rec['policy_digest'].upper())),
            ('stale_policy_digest', dict(good_rec, policy_digest='0' * 64)),
            ('stale_contract_digest', dict(good_rec, contract_digest='0' * 64)),
            ('removed_contract_row_retained_digest', dict(good_rec, contract=[])),
            ('partial_policy_key', dict(good_rec, policy={'exemptions': []})),
            ('rule8b_changed_minimums', dict(good_rec, minimums=dict(good_rec['minimums'], uses={'value': 1, 'basis': 'x'}))),
            ('rule2b_minimums_bool_for_int', bad_min_bool),
            ('rule2b_minimums_float_for_int', bad_min_float),
            ('rule8d_promoted_verdict', bad_promote),
            ('rule8d_omitted_contract_req', bad_omit_req),
        ]
        # Defence-in-depth private _verify_record refuses every malformed stored record
        for case_label, bad_rec in bad_stored_records:
            with self.subTest(fn='move_proof._verify_record', case=case_label):
                with self.assertRaises(ValueError):
                    mp._verify_record(bad_rec)

        # 5. Attack EVERY taker parameter of EVERY public taker function in BOTH modules
        for mod_name, mod, fn_table in (('move_proof_contract', mc, MC_FUNCTIONS), ('move_proof', mp, MP_FUNCTIONS)):
            for fn_name, (role, param_table) in fn_table.items():
                if role != 'taker':
                    continue
                fn = getattr(mod, fn_name)
                for pname, pspec in param_table.items():
                    if pspec[0] != 'taker':
                        continue
                    kind = pspec[1]
                    if kind in valid_records:
                        for case_label, bad, pre_hook in malformed_records_for(kind):
                            if pre_hook is not None:
                                pre_hook()
                            with self.subTest(fn=f'{mod_name}.{fn_name}', param=pname, case=case_label):
                                with self.assertRaises(ValueError):
                                    if fn_name == 'check_policy':
                                        fn(bad)
                                    elif fn_name == 'diagnostic_effective_row_exclusions':
                                        fn(bad, leer, good_contract)
                                    elif fn_name in ('diagnostic_effective_policy', 'diagnostic_policy_digest'):
                                        fn(leer, good_contract, bad)
                                    elif fn_name == 'diagnostic_derive_verdict':
                                        fn(leer, good_contract, sc, self.coverage(), [], [], policy=bad)
                                    elif fn_name == 'diagnostic_record':
                                        fn('leer', f, good_contract, sc, self.coverage(), [], prov, [], policy=bad)
                                    else:
                                        self.fail(f'unhandled record taker {mod_name}.{fn_name}.{pname}')
                    elif kind == 'move_dict':
                        for case_label, bad_m in bad_moves:
                            with self.subTest(fn=f'{mod_name}.{fn_name}', param=pname, case=case_label):
                                with self.assertRaises(ValueError):
                                    if fn_name == 'diagnostic_effective_row_exclusions':
                                        fn(pol, bad_m, good_contract)
                                    elif fn_name in ('diagnostic_effective_policy', 'diagnostic_policy_digest'):
                                        fn(bad_m, good_contract, pol)
                                    elif fn_name == 'diagnostic_derive_verdict':
                                        fn(bad_m, good_contract, sc, self.coverage(), [], [], policy=pol)
                                    else:
                                        self.fail(f'unhandled move taker {mod_name}.{fn_name}.{pname}')
                    elif kind == 'contract_entries':
                        for case_label, bad_c in bad_contracts:
                            with self.subTest(fn=f'{mod_name}.{fn_name}', param=pname, case=case_label):
                                with self.assertRaises(ValueError):
                                    if fn_name == 'diagnostic_effective_row_exclusions':
                                        fn(pol, leer, bad_c)
                                    elif fn_name in ('diagnostic_effective_policy', 'diagnostic_policy_digest'):
                                        fn(leer, bad_c, pol)
                                    elif fn_name == 'diagnostic_derive_verdict':
                                        fn(leer, bad_c, sc, self.coverage(), [], [], policy=pol)
                                    elif fn_name == 'diagnostic_record':
                                        fn('leer', f, bad_c, sc, self.coverage(), [], prov, [], policy=pol)
                                    else:
                                        self.fail(f'unhandled contract taker {mod_name}.{fn_name}.{pname}')
                    elif kind == 'scenario_results':
                        for case_label, bad_s in bad_scenarios:
                            with self.subTest(fn=f'{mod_name}.{fn_name}', param=pname, case=case_label):
                                with self.assertRaises(ValueError):
                                    if fn_name == 'diagnostic_derive_verdict':
                                        fn(leer, good_contract, bad_s, self.coverage(), [], [], policy=pol)
                                    elif fn_name == 'diagnostic_record':
                                        fn('leer', f, good_contract, bad_s, self.coverage(), [], prov, [], policy=pol)
                                    else:
                                        self.fail(f'unhandled scenario taker {mod_name}.{fn_name}.{pname}')
                    elif kind == 'mutations_list':
                        for case_label, bad_mut in bad_mutations:
                            with self.subTest(fn=f'{mod_name}.{fn_name}', param=pname, case=case_label):
                                with self.assertRaises(ValueError):
                                    if fn_name == 'diagnostic_derive_verdict':
                                        fn(leer, good_contract, sc, self.coverage(), bad_mut, [], policy=pol)
                                    elif fn_name == 'diagnostic_record':
                                        fn('leer', f, good_contract, sc, self.coverage(), bad_mut, prov, [], policy=pol)
                                    else:
                                        self.fail(f'unhandled mutations taker {mod_name}.{fn_name}.{pname}')
                    elif kind == 'move_name':
                        for case_label, bad_mn in bad_move_names:
                            with self.subTest(fn=f'{mod_name}.{fn_name}', param=pname, case=case_label):
                                with self.assertRaises(ValueError):
                                    fn(bad_mn)
                    elif kind == 'patch_targets':
                        bad_patch_targets = [
                            ('none', None),
                            ('bare_str', 'secondary.EXTRA_CHANCES.psybeam=20'),
                            ('dict', {'secondary.EXTRA_CHANCES.psybeam': 20}),
                            ('spoof_list', _SpoofList(['secondary.EXTRA_CHANCES.psybeam=20'])),
                            ('userstring_elem', [UserString('secondary.EXTRA_CHANCES.psybeam=20')]),
                            ('int_elem', [123]),
                            ('missing_eq', ['secondary.EXTRA_CHANCES.psybeam']),
                            ('bad_json', ['secondary.EXTRA_CHANCES.psybeam={bad']),
                            ('manifest_pin_target', [f'move_proof.RECORD_MANIFEST_SHA256="{"0" * 64}"']),
                            ('policy_pin_target', [f'move_proof.POLICY_SHA256="{"0" * 64}"']),
                            ('records_dir_target', ['move_proof.RECORDS_DIR="/tmp"']),
                            ('manifest_path_target', ['move_proof.RECORD_MANIFEST_PATH="/tmp/m.json"']),
                            ('allowlist_target', ['move_proof.PATCH_ALLOWLIST={}']),
                            ('contract_module_target', ['move_proof_contract.MINIMUMS={}']),
                            ('contract_item_target', ['move_proof_contract.MINIMUMS.entry=[1,"x"]']),
                            ('unlisted_module', ['transition.X=1']),
                            ('unlisted_secondary_attr', ['secondary.EFFECTS.blizzard=[10,0,false,false]']),
                            ('unlisted_effects_attr', ['effects.TARGET_BOOSTS.leer=[0,0,0,0,0,0,0]']),
                            ('wrong_form_item_as_attr', ['secondary.EXTRA_CHANCES={}']),
                            ('wrong_form_attr_as_item', ['secondary.CONFUSION_MOVES.psybeam=1']),
                            ('too_many_dots', ['secondary.EXTRA_CHANCES.psybeam.extra=20']),
                            ('rule2b_bool_for_int', ['secondary.EXTRA_CHANCES.psybeam=true']),
                            ('rule2b_float_for_int', ['secondary.EXTRA_CHANCES.psybeam=20.0']),
                            ('out_of_range_chance', ['secondary.EXTRA_CHANCES.psybeam=101']),
                            ('rule2b_non_list_confusion', ['secondary.CONFUSION_MOVES="signalbeam"']),
                            ('rule2b_int_in_confusion', ['secondary.CONFUSION_MOVES=[1]']),
                            ('rule2b_int_for_bool_drop_block', ['effects.DROP_BLOCK.keeneye=[0,0,0,0,0,0,0]']),
                            ('wrong_len_drop_block', ['effects.DROP_BLOCK.keeneye=[false,false]']),
                            ('uppercase_key', ['secondary.EXTRA_CHANCES.Psybeam=20']),
                        ]
                        for case_label, bad_p in bad_patch_targets:
                            with self.subTest(fn=f'{mod_name}.{fn_name}', param=pname, case=case_label):
                                with self.assertRaises(ValueError):
                                    fn(bad_p)
                    else:
                        for case_label, bad_map in bad_mappings_for(kind):
                            with self.subTest(fn=f'{mod_name}.{fn_name}', param=pname, case=case_label):
                                with self.assertRaises(ValueError):
                                    fn(bad_map)

    def test_mismatch_and_unresolved_reasons_name_first_divergence_details(self):
        f = facts()
        prov = dict(backend='cpu', device_leg='not run', engine_source='x', simulator={})
        sc_mis = [dict(name='contract_1', lanes=4, steps=2, requests_compared=4, uses=4,
                       status_counts={'MISMATCH': 4}, cases=[], unmapped_volatiles={}, coverage=dict(uses=0),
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
        # diagnostic_record() derives FAILED and enriches the reason with the first divergence fields automatically
        rec = mp.diagnostic_record('leer', f, [], sc_mis, self.coverage(), [], prov, [], policy=mp.load_policy())
        self.assertEqual(rec['verdict']['state'], 'FAILED')
        self.assertIn('1:0:status', rec['reasons']['state'][0])
        # UNRESOLVED lanes also carry their first unresolved detail
        sc_unres = [dict(name='contract_1', lanes=4, steps=2, requests_compared=4, uses=4,
                         status_counts={'UNRESOLVED': 4}, cases=[], unmapped_volatiles={}, coverage=dict(uses=0),
                         not_exact=[dict(lane=0, case='item:stick:attacker@crit0', status='UNRESOLVED',
                                         detail=dict(step=1, unresolved=[dict(role='critical', reason='uncoupled crit draw')]))])]
        st, reasons = mc.state_verdict({'UNRESOLVED': 4}, [('uses', True, '')], Counter(), [], lane_details=mp.lane_details(sc_unres))
        self.assertEqual(st, 'HARNESS_GAP')
        self.assertIn('uncoupled crit draw', reasons[0])

    def test_caller_moves_are_not_authorised_by_hits_exclusion(self):
        pol = mp.load_policy()
        # Focus Punch's guard in the .hits exclusion reason names direct damaging hits even at zero Endure damage
        hits_rule = next(x for x in pol.row_exclusions if x.row == '.damage_moves.hits')
        self.assertIn('focus_punch.py:19,42-50', hits_rule.reason)
        self.assertIn('zero Endure damage', hits_rule.reason)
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
        sc = [dict(name='a', lanes=4, steps=1, requests_compared=4, uses=4, status_counts={'EXACT': 4},
                   cases=[], unmapped_volatiles={}, coverage=dict(uses=4), not_exact=[])]
        for m in callers:
            with self.subTest(caller=m['id']):
                # 1. Explicit caller rule: status_no_damage refuses all five caller moves
                self.assertFalse(mp.ROW_CONDITIONS['status_no_damage'](m, []))
                self.assertNotIn('.damage_moves.hits', mp.diagnostic_effective_row_exclusions(pol, m, []))
                # 2. While their handlers are unhandled, diagnostic_derive_verdict forces HARNESS_GAP (never PROVEN)
                _, st, reasons = mp.diagnostic_derive_verdict(m, [], sc, self.coverage(), [], [], policy=pol)
                self.assertEqual(st, 'HARNESS_GAP')
                self.assertTrue(any('unhandled simulator handler' in r for r in reasons))
                # 3. Authorising a caller handler while a .hits row exclusion still matches it is refused by diagnostic_build_policy
                raw = json.loads(mp.POLICY_PATH.read_text())
                raw['handled'] = list(raw['handled']) + [dict(move=m['id'], scope='move', handler='onHit',
                                                              requires=['outcome:hit'], reason='hypothetical caller handler')]
                # With status_no_damage (which excludes CALLER_MOVES), .hits is still NOT excluded for the caller
                pol_with_caller = mp.diagnostic_build_policy(raw)
                self.assertNotIn('.damage_moves.hits', mp.diagnostic_effective_row_exclusions(pol_with_caller, m, []))
                # If a .hits row exclusion DOES match the caller (e.g. 'always'), diagnostic_build_policy refuses
                raw_bad = dict(raw, row_exclusions=[dict(x, when='always') if x['row'] == '.damage_moves.hits' else x
                                                    for x in raw['row_exclusions']])
                with self.assertRaises(ValueError):
                    mp.diagnostic_build_policy(raw_bad)

    def test_unhandled_simulator_handlers_make_a_harness_gap(self):
        m = dict(facts()['moves']['tackle'], fns=dict(move=['basePowerCallback'], condition=[], self=[]))
        sc = [dict(name='matchups', lanes=64, steps=1, requests_compared=64, uses=10, status_counts={'EXACT': 64},
                   cases=[], unmapped_volatiles={}, coverage=dict(uses=10), not_exact=[])]
        _, st, reasons = mp.diagnostic_derive_verdict(m, [], sc, self.coverage(), [], [], policy=mp.load_policy())
        self.assertEqual(st, 'HARNESS_GAP')
        self.assertTrue(any('move.basePowerCallback' in r for r in reasons))
        raw = json.loads(mp.POLICY_PATH.read_text())
        raw['handled'] = list(raw['handled']) + [dict(move='tackle', scope='move', handler='basePowerCallback',
                                                      requires=['outcome:failed'], reason='diagnostic handler test')]
        pol_h = mp.diagnostic_build_policy(raw)
        reqs, st2, _ = mp.diagnostic_derive_verdict(m, [], sc, self.coverage(), [], [], policy=pol_h)
        self.assertEqual(st2, 'THIN')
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
                   device={'EXACT': 4}, device_mixed_order_steps=3, cases=[], unmapped_volatiles={},
                   coverage=dict(uses=4), not_exact=[])]
        cov_leer = self.coverage(applied=Counter({'boost:def-1': 20}))
        diag_pub = mp.diagnostic_record('leer', f, [], sc, cov_leer, [], prov, [], policy=mp.load_policy())
        self.assertIs(diag_pub['diagnostic'], True)
        self.assertIs(diag_pub['promotable'], False)
        self.assertEqual(diag_pub['verdict']['state'], 'PROVEN')
        self.assertEqual(diag_pub['verdict']['public'], 'NOT_RUN')
        self.assertIs(diag_pub['registry_eligible'], False)
        import contextlib, io
        for token in ('public', 'state,public', 'state'):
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
        from gpu_engine import effects, secondary
        saved_sec = dict(secondary.EXTRA_CHANCES), secondary.CONFUSION_MOVES
        saved_eff = {k: list(v) for k, v in effects.DROP_BLOCK.items()}
        try:
            mp.apply_patches([
                'secondary.EXTRA_CHANCES.psybeam=20',
                'secondary.CONFUSION_MOVES=["signalbeam"]',
                'effects.DROP_BLOCK.keeneye=[false,false,false,false,false,false,false]',
            ])
            self.assertEqual(secondary.EXTRA_CHANCES['psybeam'], 20)
            self.assertEqual(secondary.CONFUSION_MOVES, ('signalbeam',))
            self.assertEqual(effects.DROP_BLOCK['keeneye'], [False] * 7)
            # Atomic validation: a valid patch paired with a forbidden pin patch applies neither
            with self.assertRaises(ValueError):
                mp.apply_patches([
                    'secondary.EXTRA_CHANCES.psybeam=99',
                    f'move_proof.RECORD_MANIFEST_SHA256="{"0" * 64}"',
                ])
            self.assertEqual(secondary.EXTRA_CHANCES['psybeam'], 20)
        finally:
            secondary.EXTRA_CHANCES.clear();secondary.EXTRA_CHANCES.update(saved_sec[0]);secondary.CONFUSION_MOVES = saved_sec[1]
            effects.DROP_BLOCK.clear();effects.DROP_BLOCK.update(saved_eff)


class RecordTests(unittest.TestCase):
    def test_committed_records_earn_their_verdicts(self):
        disk_moves = tuple(sorted(p.stem for p in (ROOT / 'gpu_engine/move_proofs').glob('*.json')))
        moves = mp.registered_moves()
        self.assertEqual(moves, disk_moves)
        self.assertEqual(len(moves), 63)
        overlap_moves = {'amnesia', 'barrier', 'detect', 'doubleteam', 'hail', 'howl', 'irondefense', 'meditate', 'sandstorm'}
        for move_name in moves:
            # Single name-only registered admission path: authenticates literal manifest pin, exact move-name membership,
            # same-byte-buffer SHA-256 & strict JSON decode, embedded move identity, defence-in-depth _verify_record,
            # and returns a deeply immutable view.
            rec = mp.load_registered_record(move_name)
            self.assertIsInstance(rec, MappingProxyType, move_name)
            self.assertEqual(rec['schema'], mp.RECORD_SCHEMA, move_name)
            self.assertNotIn('policy', rec, move_name)
            self.assertIn('contract_digest', rec, move_name)
            self.assertEqual(rec['move'], move_name)
            # Name-only registered query functions agree with the authenticated record
            self.assertEqual(mp.policy_digest(move_name), rec['policy_digest'], move_name)
            eff = mp.effective_policy(move_name)
            sel = mp.effective_row_exclusions(move_name)
            self.assertEqual(eff['row_exclusion_order'], 'first_match_wins', move_name)
            self.assertEqual(set(eff['row_exclusions']), set(sel), move_name)
            if move_name in overlap_moves:
                self.assertEqual(sel['.accuracy'].when, 'not_foe_targeting', move_name)
                self.assertEqual(eff['row_exclusions']['.accuracy']['when'], 'not_foe_targeting', move_name)
                acc_row = next(x for x in rec['self_test'] if x['entry'] == 'row .accuracy')
                self.assertTrue(acc_row['exempt'].startswith('not_foe_targeting: '), move_name)
            self.assertTrue(rec['provenance']['simulator']['certified'], move_name)
            self.assertEqual(rec['provenance']['patched'], (), move_name)
            state, public = rec['verdict']['state'], rec['verdict']['public']
            self.assertIn(state, ('PROVEN', 'THIN', 'HARNESS_GAP', 'FAILED'), move_name)
            self.assertEqual(public, 'NOT_RUN', move_name)                  # public certification is not done here
            self.assertIs(rec['registry_eligible'], False, move_name)
            unmet = [r for r in rec['requirements'] if not r['met']]
            lanes = Counter()
            for sc in rec['compared']['scenarios']:lanes.update(sc['status_counts'])
            earned = (not unmet and not rec['unmapped_volatiles'] and not rec['handler_gaps']
                      and all(d['compared'] for d in rec['comparison']['defining_state'])
                      and all(k == 'EXACT' or k.startswith('DEFERRED:') for k in lanes))
            self.assertEqual(state == 'PROVEN', earned, move_name)
            if state != 'PROVEN':self.assertTrue(rec['reasons']['state'], move_name)
            for x in rec['self_test']:
                self.assertIn(x['result'], mc.MUTATION_CLASSES, move_name)
                self.assertEqual(x['result'], mc.mutation_class(x), move_name)
                self.assertTrue(x['leaf'] is None or len(x['leaves']) == 1, move_name)      # one leaf per mutation
            self.assertFalse([x for x in rec['self_test'] if x['result'] == 'ERRORED'], move_name)   # none errored anywhere
            if state == 'PROVEN':
                # literal True only: every blocking mutation DETECTED (attributed); none errored anywhere
                self.assertTrue(all(x['result'] == 'DETECTED' for x in rec['self_test'] if x['blocking']), move_name)
                self.assertFalse([x for x in rec['self_test'] if x['result'] == 'ERRORED'], move_name)
                self.assertTrue(any(x['result'] == 'DETECTED' for x in rec['self_test']) or not rec['contract'], move_name)
            self.assertTrue(rec['comparison']['compared'] and rec['comparison']['not_compared'], move_name)


# ---------------------------------------------------------------------------------------------------- gen3-PV14

def _party(*species):
    return [dict(species=s, moves=['tackle', 'protect']) for s in species]


def _scen(script=None, fallback=None, name='g2'):
    out = dict(move='tackle', name=name, policy=dict(prefer=['tackle', None], p_move=[1.0, 0.0], p_switch=[0.0, 0.0]),
               lane_cases=[dict(label='c', entries=[], teams=[], force={}, script=dict(script or {}))])
    if fallback is not None:out['script_fallback'] = fallback
    return out


T, F = True, False
OPEN = [T, T, T, T, T, T, T, T, T]                  # every move, every bench member
FORCED = [F, F, F, F, T, T, F, T, T]                # a replacement request: no move bit (effect_probe.cjs requestMask)
UNASKED = [F] * 9
PARTY = _party('Alakazam', 'Blissey', 'Gengar', 'Dugtrio', 'Exeggutor', 'Forretress')
MOVES = ['tackle', 'protect']


class DriverSwitchTests(unittest.TestCase):
    """G2: scripted switches, replacement selections, named refusals and the per-request choice record."""

    def choose(self, script, side=0, mask=OPEN, active=0, party=PARTY, fallback=None, step=0, moves=MOVES):
        return mp._driver_choice(_scen(script, fallback), 0, step, side, dict(active=active, mask=list(mask)), list(moves),
                                 party=party)

    def refused(self, code, *a, **kw):
        with self.assertRaises(mp._DriverRefusal) as cm:self.choose(*a, **kw)
        self.assertEqual(cm.exception.code, code)

    def test_switch_by_original_party_slot(self):
        text, rec = self.choose({0: ['switch:3', '']})
        self.assertEqual(text, 'switch 3')            # original slot; effect_probe.cjs choice() translates it
        self.assertEqual(rec['schema'], mp.CHOICE_RECORD_SCHEMA)
        self.assertEqual((rec['request'], rec['source'], rec['authored'], rec['submitted']),
                         ('move_or_switch', 'script', 'switch:3', 'switch 3'))
        self.assertEqual(rec['resolved'], dict(kind='switch', party_slot=2, species='Gengar'))
        self.assertIsNone(rec['fallback_reason'])

    def test_switch_by_species_only_when_unique(self):
        self.assertEqual(self.choose({0: ['switch:gengar', '']})[0], 'switch 3')
        self.refused('SCRIPT_SWITCH_SPECIES_AMBIGUOUS', {0: ['switch:Gengar', '']},
                     party=_party('Alakazam', 'Gengar', 'Gengar', 'Dugtrio', 'Exeggutor', 'Forretress'))
        self.refused('SCRIPT_SWITCH_SPECIES_UNKNOWN', {0: ['switch:Mew', '']})
        with self.assertRaises(mp._DriverRefusal) as cm:   # policy_choice has no party to resolve a species against
            mp.policy_choice(_scen({0: ['switch:Gengar', '']}), 0, 0, 0, dict(active=0, mask=OPEN), MOVES)
        self.assertEqual(cm.exception.code, 'SCRIPT_SWITCH_SPECIES_UNRESOLVABLE')

    def test_illegal_switches_are_named_refusals_even_with_a_seeded_fallback(self):
        mask = list(OPEN);mask[5] = False             # active 0: bench [1..5], bit 5 is party slot 3 (Gengar)
        for fallback in (None, 'seeded'):
            self.refused('SCRIPT_SWITCH_ILLEGAL', {0: ['switch:3', '']}, mask=mask, fallback=fallback)
            self.refused('SCRIPT_SWITCH_TO_ACTIVE', {0: ['switch:1', '']}, fallback=fallback)
            self.refused('SCRIPT_SWITCH_NO_MEMBER', {0: ['switch:7', '']}, fallback=fallback)

    def test_forced_replacement_is_distinguished_and_honours_a_scripted_switch(self):
        text, rec = self.choose({0: ['switch:5', '']}, mask=FORCED)        # bench bit 7 is party slot 5
        self.assertEqual((text, rec['request']), ('switch 5', 'forced_replacement'))
        self.refused('SCRIPT_SWITCH_ILLEGAL', {0: ['switch:4', '']}, mask=FORCED)   # bench bit 6 is off
        self.refused('SCRIPT_MOVE_AT_FORCED_REPLACEMENT', {0: ['move:tackle', '']}, mask=FORCED)

    def test_seeded_fallback_is_explicit_recorded_and_the_legacy_choice(self):
        legacy = mp.policy_choice(_scen({}), 0, 0, 0, dict(active=0, mask=FORCED), MOVES)
        text, rec = self.choose({0: ['move:tackle', '']}, mask=FORCED, fallback='seeded')
        self.assertEqual(text, legacy)
        self.assertEqual((rec['source'], rec['fallback_reason']), ('fallback', 'SCRIPT_MOVE_AT_FORCED_REPLACEMENT'))
        self.assertEqual(rec['resolved']['kind'], 'switch')

    def test_illegal_scripted_moves_refuse_without_fallback(self):
        mask = list(OPEN);mask[0] = False
        self.refused('SCRIPT_MOVE_ILLEGAL', {0: ['move:tackle', '']}, mask=mask)
        self.refused('SCRIPT_MOVE_NOT_IN_SET', {0: ['move:surf', '']})
        self.refused('SCRIPT_CHOICE_MALFORMED', {0: ['move 2', '']})
        self.assertEqual(self.choose({0: ['move:protect', '']})[1]['resolved'], dict(kind='move', slot=1, move='protect'))

    def test_unasked_seat(self):
        self.refused('SCRIPT_CHOICE_FOR_UNASKED_SEAT', {0: ['move:tackle', '']}, mask=UNASKED)
        text, rec = self.choose({0: ['move:tackle', '']}, mask=UNASKED, fallback='seeded')
        self.assertEqual((text, rec['request'], rec['source'], rec['fallback_reason']),
                         ('', 'unasked', 'none', 'SCRIPT_CHOICE_FOR_UNASKED_SEAT'))
        text, rec = self.choose({}, mask=UNASKED)
        self.assertEqual((text, rec['request'], rec['authored']), ('', 'unasked', None))

    def test_unknown_fallback_value_is_refused(self):
        with self.assertRaises(ValueError) as cm:self.choose({}, fallback='random')
        self.assertNotIsInstance(cm.exception, mp._DriverRefusal)

    def test_legacy_scenarios_declare_their_fallback(self):
        for s in mp.build_scenarios('blizzard', facts(), contract('blizzard')):
            self.assertEqual(s['script_fallback'], 'seeded', s['name'])


def _step_result(fresh_team='123456', actions=('switch 3', 'move 1'), active=(2, 0), requests=None, audit=(),
                 masks=(OPEN, OPEN), fainted=()):
    mons = lambda s: [dict(hp=0 if (s, k) in fainted else 100, fainted=(s, k) in fainted) for k in range(6)]
    return dict(detector=dict(pre=dict(sides=[dict(team=fresh_team), dict(team='123456')]),
                              actions=dict(p1=actions[0], p2=actions[1]),
                              requests=requests or dict(p1=dict(forceSwitch=None, wait=False), p2=dict(forceSwitch=None, wait=False))),
                snapshot=dict(sides=[dict(active=active[s], mask=list(masks[s]), mons=mons(s)) for s in range(2)]),
                audit=list(audit))


class SwitchValidationTests(unittest.TestCase):
    SETS = [PARTY, _party('Umbreon', 'Vaporeon', 'Weezing', 'Xatu', 'Yanmega', 'Zapdos')]

    def recs(self, script, mask=OPEN):
        return [mp._driver_choice(_scen(script), 0, 0, s, dict(active=0, mask=list(mask)), MOVES,
                                  party=self.SETS[s])[1] for s in range(2)]

    def test_executed_switch_validates(self):
        recs, log = self.recs({0: ['switch:3', 'move:tackle']}), []
        fresh = ['|switch|p1a: Gengar|Gengar, L80|100/100', '|move|p2a: Umbreon|Tackle|p1a: Gengar']
        self.assertEqual(mp._check_switches(0, recs, _step_result(), fresh, self.SETS, log), [])
        self.assertEqual((recs[0]['bridge_choice'], recs[0]['executed']), ('switch 3', True))
        self.assertEqual(log, [])

    def test_translation_uses_the_current_permutation(self):
        recs = self.recs({0: ['switch:3', '']})
        fresh = ['|switch|p1a: Gengar|Gengar, L80|100/100']
        # original slot 3 now sits at position 1: the simulator must have received 'switch 1'
        ok = _step_result(fresh_team='321456', actions=('switch 1', ''), active=(2, 0))
        self.assertEqual(mp._check_switches(0, recs, ok, fresh, self.SETS, []), [])
        bad = _step_result(fresh_team='321456', actions=('switch 3', ''), active=(2, 0))
        self.assertEqual([c for c, _ in mp._check_switches(0, self.recs({0: ['switch:3', '']}), bad, fresh, self.SETS, [])],
                         ['SWITCH_TRANSLATION_MISMATCH'])

    def test_active_mask_and_request_disagreements_refuse(self):
        fresh = ['|switch|p1a: Gengar|Gengar, L80|100/100']
        codes = lambda r, recs=None: [c for c, _ in mp._check_switches(0, recs or self.recs({0: ['switch:3', '']}), r,
                                                                       fresh, self.SETS, [])]
        self.assertIn('ACTIVE_DISAGREES', codes(_step_result(active=(1, 0))))
        self.assertIn('MASK_DISAGREES', codes(_step_result(fainted={(0, 0)})))   # bench bit 0 offers fainted slot 1
        forced = dict(p1=dict(forceSwitch=[True], wait=False), p2=dict(forceSwitch=None, wait=True))
        self.assertIn('REQUEST_KIND_DISAGREES', codes(_step_result(requests=forced)))
        wrong = mp._check_switches(0, self.recs({0: ['switch:3', '']}), _step_result(active=(3, 0)),
                                   ['|switch|p1a: Dugtrio|Dugtrio, L80|100/100'], self.SETS, [])
        self.assertIn('SWITCH_WRONG_MEMBER', [c for c, _ in wrong])
        self.assertIn('SCRIPTED_SWITCH_NOT_EXECUTED', [c for c, _ in mp._check_switches(
            0, self.recs({0: ['switch:3', '']}), _step_result(active=(0, 0)), [], self.SETS, [])])

    def test_a_drag_is_recorded_as_battle_selected_never_as_a_choice(self):
        recs, log = self.recs({0: ['move:tackle', '']}), []
        fresh = ['|move|p1a: Alakazam|Tackle|p2a: Umbreon', '|drag|p2a: Weezing|Weezing, L80|100/100']
        r = _step_result(actions=('move 1', 'move 1'), active=(0, 2), audit=[dict(kind='INERT_FORCED_SWITCH', candidates=1)])
        self.assertEqual(mp._check_switches(3, recs, r, fresh, self.SETS, log), [])
        self.assertEqual(log, [dict(schema=mp.DRAG_RECORD_SCHEMA, step=3, side=1, kind='battle_selected_drag', party_slot=2,
                                    ident='p2a: Weezing', selection='inert_single_candidate')])
        log = []
        r = _step_result(actions=('move 1', 'move 1'), active=(0, 2), audit=[dict(kind='COUPLED', role='phazing', side=0, raw=3)])
        mp._check_switches(3, self.recs({0: ['move:tackle', '']}), r, fresh, self.SETS, log)
        self.assertEqual(log[0]['selection'], 'coupled_phazing')

    def test_repeated_species_resolve_only_when_unique(self):
        sets = _party('Gengar', 'Gengar', 'Blissey')
        self.assertEqual(mp._entry_slots(sets, device=True), {'Gengar': 0, 'Gengar2': 1, 'Blissey': 2})
        self.assertEqual(mp._entry_slots(sets, device=False), {'Blissey': 2})


class LaneInitialAuditTests(unittest.TestCase):
    """G6: each lane gets its own battle's start audit and initial entry; the aggregate is never assigned."""

    def entry(self, tie):
        return dict(schema=mp.INITIAL_ENTRY_SCHEMA, tie=tie, tie_rows=1, switches=[], handlers=[], handler_sides=[],
                    first_handler_side=None)

    def test_partition_by_battle(self):
        a0, a1 = [dict(kind='COUPLED_INITIAL', role='initial_tie', raw=0)], [dict(kind='INITIAL_RANDOM', args=[2], raw=1)]
        started = dict(audit=a0 + a1, audits=[a0, a1], initial_entry=[self.entry(0), self.entry(1)])
        audits, entries = mp._lane_initial_audits(started, 2)
        self.assertEqual(audits, [a0, a1])
        self.assertEqual([e['tie'] for e in entries], [0, 1])

    def test_aggregate_only_reply_is_refused(self):
        with self.assertRaisesRegex(ValueError, 'INITIAL_AUDIT_NOT_LANE_LOCAL'):
            mp._lane_initial_audits(dict(audit=[]), 2)
        with self.assertRaisesRegex(ValueError, 'INITIAL_AUDIT_NOT_LANE_LOCAL'):
            mp._lane_initial_audits(dict(audit=[], audits=[[]], initial_entry=[self.entry(0)]), 2)
        with self.assertRaisesRegex(ValueError, 'INITIAL_ENTRY_MISSING'):
            mp._lane_initial_audits(dict(audit=[], audits=[[], []], initial_entry=[self.entry(0), {}]), 2)


def sim_return(h):
    """Pinned simulator data/moves.ts:15024 (Return; Gen 3 inherits it, the gen2 mod's '|| null' is not inherited)."""
    return (h * 10) // 25 or 1


def sim_frustration(h):
    """Pinned simulator data/moves.ts:6283 (Frustration)."""
    return ((255 - h) * 10) // 25 or 1


HAPPINESS_BOUNDARIES = (0, 1, 2, 3, 4, 5, 127, 128, 250, 251, 252, 253, 254, 255)


class HappinessTests(unittest.TestCase):
    """gen3-PV14 D: explicit happiness 0..255 through prepared rows, engine initial rows and the comparison; absent is
    unchanged."""

    def test_rows_absent_zero_default_and_domain(self):
        self.assertIsNone(mp._happiness_rows(dict(genders=[[-1] * 6] * 2)))
        rows = mp._happiness_rows(dict(happiness=[[0, None, 255], [17] * 6]))
        self.assertEqual(rows, [[0, 255, 255, 255, 255, 255], [17] * 6])           # zero kept; absent member 255
        for bad in (True, 256, -1, 1.0, '7'):
            with self.assertRaisesRegex(ValueError, 'HAPPINESS_DOMAIN'):
                mp._happiness_rows(dict(happiness=[[bad], [None]]))
        for bad in ([[0]], [[0], [0], [0]], [[], [0]], [[0] * 7, [0]], 'x'):
            with self.assertRaisesRegex(ValueError, 'HAPPINESS_SHAPE'):
                mp._happiness_rows(dict(happiness=bad))

    def raw_rows(self, happiness):
        import numpy as np
        from types import SimpleNamespace
        from gpu_engine.team_pool import FIELDS
        seen = {}
        def state_from_pool(flat, pairs, seed=0):
            seen.update(flat=dict(flat), pairs=np.asarray(pairs));return 'STATE'
        eng = object.__new__(mp._Engine)
        eng.inner = SimpleNamespace(transition=SimpleNamespace(state_from_pool=state_from_pool))
        eng.lanes, eng.explicit_genders, eng.explicit_happiness = 2, None, happiness
        member = {k: (np.zeros(shape[1:], int).tolist() if len(shape) > 1 else 0) for k, (shape, _) in FIELDS.items()}
        self.assertEqual(eng._raw_rows([[[dict(member)] * 6] * 2] * 2), 'STATE')
        return seen['flat']

    def test_absent_happiness_leaves_the_pool_rows_unchanged(self):
        from gpu_engine.team_pool import FIELDS
        flat = self.raw_rows(None)
        self.assertEqual(set(flat), set(FIELDS))                                    # no happiness key: state.py's 255
        self.assertTrue(mp._Engine.supports_happiness)

    def test_explicit_happiness_reaches_the_pool_rows(self):
        lanes = [[[0, 1, 2, 3, 254, 255], [255] * 6], [[255] * 6, [7] * 6]]
        flat = self.raw_rows(lanes)
        self.assertEqual(flat['happiness'].shape, (4, 6))
        self.assertEqual(flat['happiness'].tolist(), [lanes[0][0], lanes[0][1], lanes[1][0], lanes[1][1]])

    def compare(self, snap_happiness, engine_happiness):
        import numpy as np
        from types import SimpleNamespace
        ep = SimpleNamespace(compare_lane=lambda *a, **k: [])
        view = dict(spikes=np.zeros(2, int), wish_counter=np.zeros(2, int), max_hp=np.full((2, 6), 100),
                    hp=np.zeros((2, 6), int), active=np.zeros(2, int), weather=np.int32(0),
                    happiness=np.asarray(engine_happiness))
        for leaf in mc.COMPARED_SIDE_DURATIONS.values():view[leaf] = np.zeros(2, int)
        def mon(side, slot):
            out = dict(hp=0, maxhp=100, fainted=True)
            if snap_happiness is not None and snap_happiness[side][slot] is not None:out['happiness'] = snap_happiness[side][slot]
            return out
        snap = dict(weather='', sides=[dict(active=0, spikes=0, wish=None,
                                            side_durations={k: 0 for k in mc.COMPARED_SIDE_DURATIONS},
                                            mons=[mon(s, k) for k in range(6)]) for s in range(2)])
        return [d['field'] for d in mp._compare_full(ep, SimpleNamespace(destiny_bond=None), view, snap, {}, None, Counter())]

    def test_comparison_reads_authored_happiness_only(self):
        engine = [[255] * 6, [255] * 6]
        self.assertEqual(self.compare(None, engine), [])                            # absent: nothing new compared
        self.assertEqual(self.compare([[0] + [None] * 5, [None] * 6], [[0] + [255] * 5, [255] * 6]), [])
        self.assertEqual(self.compare([[0] + [None] * 5, [None] * 6], engine), ['0:0:happiness'])

    def test_return_and_frustration_boundaries_from_the_pinned_formulas(self):
        self.assertEqual([sim_return(h) for h in (0, 1, 2, 3, 4, 5, 254, 255)], [1, 1, 1, 1, 1, 2, 101, 102])
        self.assertEqual([sim_frustration(h) for h in (0, 1, 250, 251, 252, 253, 254, 255)], [102, 101, 2, 1, 1, 1, 1, 1])
        # the differential pair: happiness 0 (authored, kept) against absent (255) swaps the two moves' powers
        self.assertEqual((sim_return(0), sim_frustration(0)), (1, 102))
        self.assertEqual((sim_return(mp.DEFAULT_HAPPINESS), sim_frustration(mp.DEFAULT_HAPPINESS)), (102, 1))

    def test_engine_return_and_frustration_match_the_simulator(self):
        try:
            import jax.numpy as jnp
            from gpu_engine import variable_moves
        except ImportError:
            self.skipTest('jax not installed')
        table = variable_moves.from_metadata(dict(vocabulary=dict(moves=['', 'return', 'frustration', 'tackle'],
                                                                  types=['', 'normal', 'dark'])))
        h = jnp.asarray(HAPPINESS_BOUNDARIES, jnp.int32)
        n = len(HAPPINESS_BOUNDARIES)
        def power(move):
            out, _, _ = variable_moves.resolve(table, jnp.full((n,), move, jnp.int32), jnp.zeros((n,), jnp.int32),
                                               jnp.ones((n,), jnp.int32), jnp.ones((n,), bool), jnp.zeros((n,), jnp.int32),
                                               jnp.zeros((n,), jnp.int32), h, jnp.full((n,), 100, jnp.int32),
                                               jnp.full((n,), 100, jnp.int32))
            return [int(x) for x in out]
        self.assertEqual(power(1), [sim_return(x) for x in HAPPINESS_BOUNDARIES])
        self.assertEqual(power(2), [sim_frustration(x) for x in HAPPINESS_BOUNDARIES])
        self.assertEqual(power(3), [0] * n)                                          # tackle: table power untouched here


# ---------------------------------------------------------------------------------------------------- finding A: tape

STANDIN_VOCAB = {'moves': ['', 'tackle'], 'species': ['']}
STANDIN_MASK = [True] * 4 + [False] * 5
STANDIN_MOVE = dict(name='Unused Move', id='unusedmove', target='normal')
STANDIN_MEMBER = dict(species='A0', ability='Static', item='', moves=['tackle'])


def standin_scenario(lanes=2, steps=3, force=None):
    teams = [[dict(STANDIN_MEMBER, species=f'A{k}') for k in range(6)],
             [dict(STANDIN_MEMBER, species=f'B{k}') for k in range(6)]]
    return dict(name='finding_a', move='tackle', lanes=lanes, steps=steps,
                lane_cases=[dict(label='base', entries=[], teams=teams, force=dict(force or {}), script={})],
                policy=dict(prefer=[None, None], p_move=[0.0, 0.0], p_switch=[0.0, 0.0]))


def historical_tape(ep, scenario, lane, step):
    """The pre-finding-A body and aux, re-derived independently of move_proof (the formula move_proof.py:765-777 had at
    the reviewed head), with the step generator left just after entry_ties: (body, aux, generator)."""
    r = random.Random(f'{mp.SEED}|{scenario["move"]}|{scenario["name"]}|{lane}|{step}')
    body = dict(draws=[[r.randrange(b) for b in ep.DRAW_BOUNDS] for _ in range(2)],
                secondary=[r.randrange(100) for _ in range(2)], sleep_talk=[r.randrange(60) for _ in range(2)],
                effect=[[r.randrange(b) for b in ep.EFFECT_BOUNDS] for _ in range(2)],
                phazing=[r.randrange(60) for _ in range(2)], shed_skin=[r.randrange(100) for _ in range(2)])
    aux = dict(entry_ties=[r.randrange(2), r.randrange(2)],
               initial_tie=random.Random(f'{mp.SEED}|{scenario["move"]}|{scenario["name"]}|{lane}|init').randrange(2))
    return body, aux, r


class _StandinWorld:
    """A simulator stand-in with _Bridge's call surface for one battle group: fixed snapshots, every command recorded."""
    def __init__(self):
        self.commands = []

    def snapshot(self, t):
        return dict(turn=t + 2, ended=False, winner=None, log_tail=['|start'] + [f'|turn|{k + 2}' for k in range(t + 1)],
                    sides=[dict(active=0, mask=list(STANDIN_MASK), mons=[dict(hp=100, maxhp=100, fainted=False)])
                           for _ in range(2)])

    def ask(self, **command):
        self.commands.append(copy.deepcopy(command))
        if command['cmd'] == 'prepare':
            return dict(vocabulary=copy.deepcopy(STANDIN_VOCAB), rows=[[{'r': 0}] * 6] * 2,
                        sets=copy.deepcopy(command['teams']), genders=[[-1] * 6] * 2)
        if command['cmd'] == 'start':
            n = command['cases']
            entry = dict(schema=mp.INITIAL_ENTRY_SCHEMA, tie=0, tie_rows=1, switches=[], handlers=[], handler_sides=[],
                         first_handler_side=None)
            return dict(snapshots=[self.snapshot(-1) for _ in range(n)], audit=[], audits=[[] for _ in range(n)],
                        initial_entry=[dict(entry) for _ in range(n)])
        t = sum(1 for c in self.commands if c['cmd'] == 'step') - 1
        requests = {'p1': {'active': [{}]}, 'p2': {'active': [{}]}}
        return dict(results=[dict(snapshot=self.snapshot(t), audit=[], error=None,
                                  detector=dict(requests=copy.deepcopy(requests), actions={}, pre={}))
                             if live else None for live in command['live']])

    def spawn(self):
        return self

    def close(self):
        pass


class _StandinEngine:
    """_Engine's call surface as _run_scenario uses it, with no step: advance builds the step's ChanceInputs with the REAL
    effect_probe.Engine.chance over the loaded transition (engine.inner, as _Engine holds it) and records them."""
    def __init__(self, lanes, pending=()):
        from gpu_engine import effect_probe as ep, transition
        inner = object.__new__(ep.Engine)
        inner.transition, inner.has_effect = transition, 'effect' in transition.ChanceInputs._fields
        self.inner, self.lanes, self.pending = inner, lanes, set(pending)
        self.destiny_bond, self.explicit_genders, self.explicit_happiness = None, None, None
        self.seen = []

    kept = None   # Gen 3 batch W21: the last step's quick_claw draw, which a resumed request's tape repeats

    def _state(self, clock):
        kept = np.full(self.lanes, -1, np.int32) if self.kept is None else self.kept
        return SimpleNamespace(clock=clock, active=np.zeros((self.lanes, 2), np.int32),
                               forced_switch=np.zeros((self.lanes, 2), bool), quick_claw_draw=kept,
                               pending_residual=np.array([(l, clock) in self.pending for l in range(self.lanes)]))

    def start_rows(self, rows, initial_ties):
        return self._state(0)

    def views(self, state):
        return dict(done=np.zeros(self.lanes, bool), lane=np.arange(self.lanes)), np.ones((self.lanes, 2, 9), bool)

    def advance(self, state, actions, tapes, auxes):
        chance = self.inner.chance(tapes, auxes)
        self.seen.append((copy.deepcopy(tapes), copy.deepcopy(auxes), chance))
        self.kept = np.asarray(chance.quick_claw)
        return SimpleNamespace(state=self._state(state.clock + 1), invalid_actions=np.zeros(self.lanes, bool))


# Every required appended stream the loaded engine declares: the wave 1-5 ones, then W19's item_pick.
DECLARED_TAPE_STREAMS = (*mp.APPENDED_TAPE_STREAMS, *mp.LATER_TAPE_STREAMS, *mp.LATE_TAPE_STREAMS)


def run_standin(engine, world, scenario):
    from gpu_engine import effect_probe as ep
    with mock.patch.object(mp, '_compare_full', return_value=[]):
        return mp._run_scenario(ep, engine, world, dict(vocabulary=copy.deepcopy(STANDIN_VOCAB)), scenario,
                                STANDIN_MOVE, [], {})


@unittest.skipUnless(HAS_JAX, 'requires JAX (the loaded transition and effect_probe.Engine.chance; no step)')
class DriverTapeToEngineChanceTests(unittest.TestCase):
    """Wave-1 production finding A: the driver's tape (move_proof._random_tape) carries random_power and residual_ties
    from the engine's own declarations, appended after entry_ties, and reaches effect_probe.Engine.chance and the
    simulator as one tape; resumed turns replay the saved body; an omitted stream is refused by name."""

    @classmethod
    def setUpClass(cls):
        from gpu_engine import critical, effect_probe as ep, random_power, transition
        cls.ep, cls.random_power, cls.transition, cls.critical = ep, random_power, transition, critical

    def streams(self):
        return mp._engine_tape_streams(_StandinEngine(3))

    def test_engine_declares_the_appended_streams(self):
        appended, fields = self.streams()
        self.assertEqual(tuple(name for name, _, _ in appended), DECLARED_TAPE_STREAMS)
        self.assertEqual(appended, (('random_power', (2,), self.random_power.RANDOM_POWER_BOUND),
                                    ('residual_ties', (self.transition.RESIDUAL_TIES_COLUMNS,),
                                     self.transition.RESIDUAL_TIES_BOUND),
                                    ('lock_fatigue', (2,), self.transition.LOCK_FATIGUE_BOUND),
                                    ('item_pick', (2,), self.transition.ITEM_PICK_BOUND),
                                    ('crit_third', (2, self.critical.CRIT_THIRD_HITS),
                                     self.critical.CRIT_THIRD_BOUND),
                                    ('conversion_type', (2,), self.transition.CONVERSION_TYPE_BOUND),
                                    ('bounce_accuracy', (2,), self.transition.BOUNCE_ACCURACY_BOUND)))
        # verdict round 2 section 5 names the lawful draws: [2] / 30300 and [8] / 2; W06's lock_fatigue is [2] / 4,
        # W19's item_pick [2] / 60, W18's crit_third [2,6] / 3, W26's conversion_type [2] / lcm(1..17), and W27's bounce_accuracy [2] / 100
        self.assertEqual([(shape, bound) for _, shape, bound in appended],
                         [((2,), 30300), ((8,), 2), ((2,), 4), ((2,), 60), ((2, 6), 3), ((2,), 12252240), ((2,), 100)])
        self.assertEqual(mp.LATE_TAPE_STREAMS, ('conversion_type', 'bounce_accuracy'))
        self.assertEqual(fields, tuple(self.transition.ChanceInputs._fields))
        self.assertTrue(set(DECLARED_TAPE_STREAMS) <= set(fields))
        # a stand-in with no loaded transition declares no ChanceInputs: the historical body
        self.assertEqual(mp._engine_tape_streams(SimpleNamespace(inner=SimpleNamespace())), mp.NO_ENGINE_TAPE_STREAMS)

    def test_historical_draws_and_entry_coins_are_unperturbed(self):
        ep, streams, sc = self.ep, self.streams(), standin_scenario()
        for lane in range(3):
            for step in range(3):
                with self.subTest(lane=lane, step=step):
                    old_body, old_aux, r = historical_tape(ep, sc, lane, step)
                    self.assertEqual(mp._random_tape(ep, sc, lane, step), (old_body, old_aux))   # default: historical
                    body, aux = mp._random_tape(ep, sc, lane, step, streams)
                    self.assertEqual(aux, old_aux)                                              # entry coins, initial tie
                    self.assertEqual({k: body[k] for k in old_body}, old_body)                  # every historical draw
                    self.assertEqual(sorted(set(body) - set(old_body)), sorted(DECLARED_TAPE_STREAMS))
                    self.assertEqual(set(body), set(ep.DEFAULT_TAPE) | set(mp.LATE_TAPE_STREAMS))
                    # the same step generator, continued after entry_ties, in DECLARED_TAPE_STREAMS order
                    self.assertEqual(body['random_power'],
                                     [r.randrange(self.random_power.RANDOM_POWER_BOUND) for _ in range(2)])
                    self.assertEqual(body['residual_ties'], [r.randrange(self.transition.RESIDUAL_TIES_BOUND)
                                                             for _ in range(self.transition.RESIDUAL_TIES_COLUMNS)])
                    self.assertEqual(body['lock_fatigue'],
                                     [r.randrange(self.transition.LOCK_FATIGUE_BOUND) for _ in range(2)])
                    self.assertEqual(body['item_pick'], [r.randrange(self.transition.ITEM_PICK_BOUND) for _ in range(2)])
                    # W18: row-major, side 0's six hits and then side 1's; with no optional bank it follows directly
                    self.assertEqual(body['crit_third'], [[r.randrange(self.critical.CRIT_THIRD_BOUND)
                                                           for _ in range(self.critical.CRIT_THIRD_HITS)]
                                                          for _ in range(2)])
                    # Gen 3 batch W26, then W27: last
                    self.assertEqual(body['conversion_type'],
                                     [r.randrange(self.transition.CONVERSION_TYPE_BOUND) for _ in range(2)])
                    self.assertEqual(body['bounce_accuracy'],
                                     [r.randrange(self.transition.BOUNCE_ACCURACY_BOUND) for _ in range(2)])

    def test_lock_fatigue_then_item_pick_then_crit_third_are_drawn_after_the_multihit_bank(self):
        """W06 on W05, then W19, then W18, then W26, then W27: with the optional multihit bank drawn, lock_fatigue
        (POST_BANK_TAPE_STREAMS) continues the step generator after it, then item_pick (LATER_TAPE_STREAMS), then
        crit_third (DRAWN_AFTER_BANKS), then conversion_type and bounce_accuracy (LATE_TAPE_STREAMS), so every earlier
        stream keeps the values it had before the next wave."""
        ep, streams, sc = self.ep, self.streams(), standin_scenario()
        banks = mp._engine_tape_banks(_StandinEngine(3))
        self.assertEqual([name for name, _, _ in banks], ['multihit'])
        self.assertEqual(mp.POST_BANK_TAPE_STREAMS, ('lock_fatigue',))
        self.assertEqual(mp.LATER_TAPE_STREAMS, ('item_pick',))
        self.assertEqual(mp.DRAWN_AFTER_BANKS, ('crit_third',))
        self.assertEqual(mp.LATE_TAPE_STREAMS, ('conversion_type', 'bounce_accuracy'))
        without = lambda *names: (tuple(s for s in streams[0] if s[0] not in names),
                                  tuple(f for f in streams[1] if f not in names))
        for lane in range(3):
            with self.subTest(lane=lane):
                body, aux = mp._random_tape(ep, sc, lane, 0, streams, banks)
                for names in (('bounce_accuracy',), ('conversion_type', 'bounce_accuracy'),
                              ('crit_third', 'conversion_type', 'bounce_accuracy'),
                              ('item_pick', 'crit_third', 'conversion_type', 'bounce_accuracy'),
                              ('lock_fatigue', 'item_pick', 'crit_third', 'conversion_type', 'bounce_accuracy')):
                    old_body, old_aux = mp._random_tape(ep, sc, lane, 0, without(*names), banks)
                    self.assertEqual(aux, old_aux)
                    self.assertEqual({k: v for k, v in body.items() if k not in names}, old_body)
                _, _, r = historical_tape(ep, sc, lane, 0)
                for _ in range(2):r.randrange(self.random_power.RANDOM_POWER_BOUND)
                for _ in range(self.transition.RESIDUAL_TIES_COLUMNS):r.randrange(self.transition.RESIDUAL_TIES_BOUND)
                (_, shape, bounds), = banks
                self.assertEqual(body['multihit'], [[r.randrange(b) for b in bounds] for _ in range(shape[0])])
                self.assertEqual(body['lock_fatigue'],
                                 [r.randrange(self.transition.LOCK_FATIGUE_BOUND) for _ in range(2)])
                self.assertEqual(body['item_pick'], [r.randrange(self.transition.ITEM_PICK_BOUND) for _ in range(2)])
                self.assertEqual(body['crit_third'], [[r.randrange(3) for _ in range(6)] for _ in range(2)])
                self.assertEqual(body['conversion_type'],
                                 [r.randrange(self.transition.CONVERSION_TYPE_BOUND) for _ in range(2)])
                self.assertEqual(body['bounce_accuracy'],
                                 [r.randrange(self.transition.BOUNCE_ACCURACY_BOUND) for _ in range(2)])

    def test_lane_force_reaches_the_appended_streams(self):
        ep, streams = self.ep, self.streams()
        force = {'random_power.1': 123, 'residual_ties.0': 1, 'lock_fatigue.1': 3, 'crit_third.1.2': 0, 'draws.0.6': 0, 'entry_ties.0': 1}
        body, aux = mp._random_tape(ep, standin_scenario(force=force), 0, 0, streams)
        plain_body, plain_aux = mp._random_tape(ep, standin_scenario(), 0, 0, streams)
        self.assertEqual(body['random_power'], [plain_body['random_power'][0], 123])
        self.assertEqual(body['residual_ties'], [1] + plain_body['residual_ties'][1:])
        self.assertEqual(body['lock_fatigue'], [plain_body['lock_fatigue'][0], 3])
        self.assertEqual(body['draws'][0][6], 0)
        third = copy.deepcopy(plain_body['crit_third'])
        third[1][2] = 0
        self.assertEqual(body['crit_third'], third)
        self.assertEqual(aux, dict(plain_aux, entry_ties=[1, plain_aux['entry_ties'][1]]))
        rest = lambda b: {k: v for k, v in b.items()
                          if k not in ('random_power', 'residual_ties', 'lock_fatigue', 'crit_third', 'draws')}
        self.assertEqual(rest(body), rest(plain_body))

    def test_run_scenario_sends_one_tape_to_the_simulator_and_engine_chance(self):
        ep, transition = self.ep, self.transition
        engine, world, sc = _StandinEngine(3, pending={(0, 1)}), _StandinWorld(), standin_scenario(lanes=2, steps=3)
        result = run_standin(engine, world, sc)
        steps = [c for c in world.commands if c['cmd'] == 'step']
        self.assertEqual((len(steps), len(engine.seen)), (3, 3))
        for k, (command, (tapes, auxes, chance)) in enumerate(zip(steps, engine.seen)):
            with self.subTest(step=k):
                self.assertIsInstance(chance, transition.ChanceInputs)
                self.assertEqual(command['tapes'], tapes[:2])          # same-tape coupling: the simulator's are the engine's
                self.assertEqual(tapes[2], tapes[0])                   # the padding lane repeats lane 0
                for name in ('draws', 'secondary', 'sleep_talk', 'phazing', 'shed_skin', 'random_power', 'residual_ties',
                             'lock_fatigue', 'item_pick', 'crit_third', 'conversion_type', 'bounce_accuracy'):
                    self.assertEqual(np.asarray(getattr(chance, name)).tolist(), [t[name] for t in tapes], name)
                self.assertEqual(np.asarray(chance.random_power).shape, (3, 2))
                self.assertEqual(np.asarray(chance.lock_fatigue).shape, (3, 2))
                self.assertEqual(np.asarray(chance.bounce_accuracy).shape, (3, 2))
                self.assertEqual(np.asarray(chance.residual_ties).shape, (3, transition.RESIDUAL_TIES_COLUMNS))
                self.assertEqual(np.asarray(chance.entry_ties).tolist(), [a['entry_ties'] for a in auxes])
                for t in tapes:
                    self.assertTrue(all(0 <= v < self.random_power.RANDOM_POWER_BOUND for v in t['random_power']))
                    self.assertTrue(all(0 <= v < transition.RESIDUAL_TIES_BOUND for v in t['residual_ties']))
                    self.assertTrue(all(0 <= v < transition.LOCK_FATIGUE_BOUND for v in t['lock_fatigue']))
        # resume: lane 0 at step 1 replays its step-0 body (every stream, the appended ones included), fresh entry coins
        streams = mp._engine_tape_streams(engine)
        t0, t1 = engine.seen[0][0][0], engine.seen[1][0][0]
        self.assertIs(t0['resuming'], False)
        self.assertIs(t1['resuming'], True)
        body_streams = (*ep.DEFAULT_TAPE, 'bounce_accuracy')
        self.assertEqual({k: t1[k] for k in body_streams}, {k: t0[k] for k in body_streams})
        # Gen 3 batch W21: the optional held-item streams are on the tape too and replay with the body.
        self.assertEqual({k: t1[k] for k in ep.HELD_TAPE}, {k: t0[k] for k in ep.HELD_TAPE})
        self.assertEqual(t1['entry_ties'],mp._random_tape(ep, sc, 0, 1, streams)[1]['entry_ties'])
        self.assertEqual(np.asarray(engine.seen[1][2].random_power)[0].tolist(), t0['random_power'])
        self.assertEqual(np.asarray(engine.seen[1][2].residual_ties)[0].tolist(), t0['residual_ties'])
        self.assertEqual(np.asarray(engine.seen[1][2].lock_fatigue)[0].tolist(), t0['lock_fatigue'])
        self.assertEqual(np.asarray(engine.seen[1][2].conversion_type)[0].tolist(), t0['conversion_type'])
        self.assertEqual(np.asarray(engine.seen[1][2].bounce_accuracy)[0].tolist(), t0['bounce_accuracy'])
        # lane 1 is not suspended: its step-1 body is fresh (drawn with the banks: lock_fatigue/item_pick/crit_third/conversion_type/bounce_accuracy follow)
        fresh = mp._random_tape(ep, sc, 1, 1, streams, mp._engine_tape_banks(engine))[0]
        self.assertEqual({k: engine.seen[1][0][1][k] for k in body_streams}, {k: fresh[k] for k in body_streams})
        self.assertEqual(result['status_counts'], {'EXACT': 2})

    def test_omitted_stream_mutation_fails_by_name(self):
        real = mp._engine_tape_streams
        for name in DECLARED_TAPE_STREAMS:
            def mutated(engine, name=name):
                appended, fields = real(engine)
                return tuple(s for s in appended if s[0] != name), fields
            engine, world = _StandinEngine(3), _StandinWorld()
            with self.subTest(omitted=name), mock.patch.object(mp, '_engine_tape_streams', mutated):
                with self.assertRaises(ValueError) as caught:
                    run_standin(engine, world, standin_scenario())
                self.assertEqual(str(caught.exception),
                                 f'{mp.TAPE_STREAM_MISSING}: the move-proof tape body lacks {name} '
                                 '(declared by transition.ChanceInputs)')
                self.assertEqual([c for c in world.commands if c['cmd'] == 'step'], [])   # refused before any tape left
                self.assertEqual(engine.seen, [])

    def test_historical_body_is_refused_by_engine_chance_by_name(self):
        """Negative control: the pre-fix driver body (no appended streams) reproduces the reviewed fault at the consumer,
        KeyError naming the stream, for each stream every tape must carry. conversion_type (W26) and bounce_accuracy (W27)
        are the exceptions by design: a step recorded before either carries none and leaves it to the engine's keys
        (chance_hooks.cjs then refuses every simulator reader of it), and only a step that mixes the two is refused, by name."""
        engine, world = _StandinEngine(3), _StandinWorld()
        with mock.patch.object(mp, '_engine_tape_streams', lambda engine: mp.NO_ENGINE_TAPE_STREAMS):
            with self.assertRaisesRegex(KeyError, 'random_power'):
                run_standin(engine, world, standin_scenario())
        streams, sc = self.streams(), standin_scenario()
        for name in DECLARED_TAPE_STREAMS:
            with self.subTest(omitted=name):
                body, aux = mp._random_tape(self.ep, sc, 0, 0, streams)
                tape = mp._wire_tape(self.ep, sc, 0, 0, body, aux, False)
                complete = dict(tape)
                del tape[name]
                if name == 'conversion_type':
                    self.assertIsNone(engine.inner.chance([tape], [aux]).conversion_type)
                    with self.assertRaisesRegex(ValueError, '^CONVERSION_TYPE_MIXED: '):
                        engine.inner.chance([complete, tape], [aux, aux])
                    continue
                if name == 'bounce_accuracy':
                    self.assertIsNone(engine.inner.chance([tape], [aux]).bounce_accuracy)
                    with self.assertRaisesRegex(ValueError, '^BOUNCE_ACCURACY_BANK_MIXED: '):
                        engine.inner.chance([complete, tape], [aux, aux])
                    continue
                with self.assertRaisesRegex(KeyError, name):
                    engine.inner.chance([tape], [aux])

    def test_declaration_mismatch_is_refused_by_name(self):
        ep, streams, sc = self.ep, self.streams(), standin_scenario()
        base = dict(DRAW_BOUNDS=ep.DRAW_BOUNDS, EFFECT_BOUNDS=ep.EFFECT_BOUNDS, DEFAULT_TAPE=ep.DEFAULT_TAPE,
                    OPTIONAL_TAPE=ep.OPTIONAL_TAPE, BOUNDS=ep.BOUNDS, _set=ep._set, _parse_field=ep._parse_field)
        for name, change in (('residual_ties', dict(BOUNDS=dict(ep.BOUNDS, residual_ties=3))),
                             ('crit_third', dict(BOUNDS=dict(ep.BOUNDS, crit_third=16))),
                             ('random_power', dict(DEFAULT_TAPE=dict(ep.DEFAULT_TAPE, random_power=[0, 0, 0]))),
                             ('lock_fatigue', dict(BOUNDS=dict(ep.BOUNDS, lock_fatigue=5))),
                             ('lock_fatigue', dict(DEFAULT_TAPE=dict(ep.DEFAULT_TAPE, lock_fatigue=[0, 0, 0]))),
                             ('bounce_accuracy', dict(BOUNDS=dict(ep.BOUNDS, bounce_accuracy=101)))):
            with self.subTest(stream=name):
                with self.assertRaisesRegex(ValueError, f'^TAPE_STREAM_DECLARATION_MISMATCH: {name} '):
                    mp._random_tape(SimpleNamespace(**dict(base, **change)), sc, 0, 0, streams)


class _LightEngine(_StandinEngine):
    """_StandinEngine without JAX: no loaded transition, no Engine.chance; advance records the tapes it is sent."""
    def __init__(self, lanes, pending=()):
        self.inner, self.lanes, self.pending = SimpleNamespace(), lanes, set(pending)
        self.destiny_bond, self.explicit_genders, self.explicit_happiness = None, None, None
        self.seen = []

    def advance(self, state, actions, tapes, auxes):
        self.seen.append((copy.deepcopy(tapes), copy.deepcopy(auxes)))
        return SimpleNamespace(state=self._state(state.clock + 1), invalid_actions=np.zeros(self.lanes, bool))


def effect_probe_tape_streams(engine):
    """A JAX-free stand-in for _engine_tape_streams: the appended streams as effect_probe declares them (the engine's
    own declarations agree with these; DriverTapeToEngineChanceTests checks that where JAX is present)."""
    from gpu_engine import effect_probe as ep
    return ((('random_power', (2,), ep.RANDOM_POWER_BOUND),
             ('residual_ties', (ep.RESIDUAL_TIES_COLUMNS,), ep.BOUNDS['residual_ties']),
             ('lock_fatigue', (2,), ep.LOCK_FATIGUE_BOUND),
             ('item_pick', (2,), ep.ITEM_PICK_BOUND),
             ('crit_third', (2, ep.CRIT_THIRD_HITS), ep.CRIT_THIRD_BOUND),
             ('conversion_type', (2,), ep.CONVERSION_TYPE_BOUND),
             ('bounce_accuracy', (2,), ep.BOUNDS['bounce_accuracy'])),
            tuple(ep.DEFAULT_TAPE) + tuple(ep.DEFAULT_AUX))


class DriverForcedAppendedStreamTests(unittest.TestCase):
    """Finding A, the path the real-adapter reader controls take (no node, no JAX): a lane case that FORCES an appended
    stream (random_power.<side>, residual_ties.<column>) through the real _run_scenario. The initial-coin lookup builds a
    step-0 tape before the step loop; at the reviewed head it built it without the engine's streams, so the force fell
    through to aux and raised KeyError: 'random_power' / 'residual_ties' (the smoke tests' error). Light: stand-in
    simulator and engine, effect_probe imported for its pure tape helpers only."""

    @classmethod
    def setUpClass(cls):
        from gpu_engine import effect_probe as ep
        cls.ep = ep

    def forced_scenario(self, field, values, steps=2):
        sc = standin_scenario(lanes=len(values), steps=steps)
        base = sc['lane_cases'][0]
        sc['lane_cases'] = [dict(base, label=f'{field}={v}', force={field: v}) for v in values]
        return sc

    def run_forced(self, sc, pending=()):
        engine, world = _LightEngine(len(sc['lane_cases']), pending=pending), _StandinWorld()
        with mock.patch.object(mp, '_engine_tape_streams', effect_probe_tape_streams):
            result = run_standin(engine, world, sc)
        return result, engine, world

    def test_forced_appended_stream_runs_through_run_scenario(self):
        for field, name, values in (('random_power.0', 'random_power', (0, 100)),
                                    ('residual_ties.0', 'residual_ties', (0, 1)),
                                    ('lock_fatigue.0', 'lock_fatigue', (0, 3)),
                                    ('item_pick.0', 'item_pick', (0, 59)),
                                    ('conversion_type.0', 'conversion_type', (0, 12252239))):
            with self.subTest(field=field):
                sc = self.forced_scenario(field, values)
                result, engine, world = self.run_forced(sc)       # KeyError at the reviewed head (move_proof.py:1377)
                steps = [c for c in world.commands if c['cmd'] == 'step']
                self.assertEqual((len(steps), len(engine.seen)), (2, 2))
                for k, (command, (tapes, auxes)) in enumerate(zip(steps, engine.seen)):
                    self.assertEqual(command['tapes'], tapes)                      # one tape to both sides
                    self.assertEqual([t[name][0] for t in tapes], list(values), f'step {k}')
                    for t in tapes:
                        self.assertEqual(len(t['random_power']), 2)
                        self.assertEqual(len(t['residual_ties']), self.ep.RESIDUAL_TIES_COLUMNS)
                        self.assertEqual(len(t['lock_fatigue']), 2)
                # the initial coins and the entry coins are the historical ones (the force touches neither)
                start = next(c for c in world.commands if c['cmd'] == 'start')
                self.assertEqual(start['initial_ties'],
                                 [historical_tape(self.ep, sc, i, 0)[1]['initial_tie'] for i in range(len(values))])
                for k, (_, auxes) in enumerate(engine.seen):
                    self.assertEqual([a['entry_ties'] for a in auxes],
                                     [historical_tape(self.ep, sc, i, k)[1]['entry_ties'] for i in range(len(values))])
                self.assertEqual(result['status_counts'], {'EXACT': len(values)})

    def test_forced_appended_stream_survives_resume(self):
        sc = self.forced_scenario('random_power.1', (7, 30299))
        _, engine, _ = self.run_forced(sc, pending={(0, 1)})
        t0, t1 = engine.seen[0][0][0], engine.seen[1][0][0]
        self.assertIs(t1['resuming'], True)
        body_streams = (*self.ep.DEFAULT_TAPE, *mp.LATE_TAPE_STREAMS)
        self.assertEqual({k: t1[k] for k in body_streams}, {k: t0[k] for k in body_streams})
        self.assertEqual(t1['random_power'][1], 7)
        self.assertEqual(engine.seen[1][0][1]['random_power'][1], 30299)

    def test_force_on_an_uncarried_stream_is_refused_by_name(self):
        for field in ('residual_ties.0', 'lock_fatigue.0'):
            with self.subTest(field=field):
                sc = self.forced_scenario(field, (1,))
                with self.assertRaisesRegex(ValueError,
                                            rf'^{mp.TAPE_FORCE_UNCARRIED}: lane 0 forces {re.escape(field)} '):
                    mp._random_tape(self.ep, sc, 0, 0)          # a tape built without the engine's streams


@requires_showdown('the move-proof driver smoke needs a built pokemon-showdown checkout')
@unittest.skipUnless(NODE and HAS_JAX and POOL, 'requires node, JAX and POKEZERO_GPU_TEAM_POOL')
class DriverRealAdapterSmokeTests(unittest.TestCase):
    """Finding A through the real adapter: move_proof._run_scenario with effect_probe.Engine (the engine step) and the
    Node simulator (effect_probe.cjs + chance_hooks.cjs). An ordinary move, the two reader controls (Psywave reads
    random_power, a two-Ingrain residual group reads residual_ties column 0) and a Baton Pass resume. Every lane must be
    compared exactly (or a documented DEFERRED class); no stream may be reported absent."""
    LANES = 4
    READERS = ('psywave', 'ingrain', 'batonpass')
    ORDINARY = ('tackle', 'bodyslam', 'return', 'earthquake')

    @classmethod
    def setUpClass(cls):
        from gpu_engine import effect_probe as ep, random_power, transition
        cls.ep, cls.random_power, cls.transition = ep, random_power, transition
        cls.metadata, _ = ep.load_pool(POOL, None)
        cls.vocab = cls.metadata['vocabulary']
        cls.facts = mp.load_facts(NODE, showdown_root(), cls.ORDINARY + cls.READERS)
        cls.engine = mp._Engine(ep, cls.metadata, cls.LANES)
        cls.bridge = mp._Bridge(NODE, showdown_root())

    @classmethod
    def tearDownClass(cls):
        cls.bridge.close()

    def need(self, move_id):
        if move_id not in self.vocab['moves'] or move_id not in self.facts['moves']:
            self.fail(f'{move_id} is not in the team pool vocabulary and the simulator facts: this control cannot run')

    def play(self, move_id, scenario):
        f, move = self.facts, self.facts['moves'][move_id]
        contract = mc.interaction_contract(move, f, abilities=set(self.vocab['abilities']) & set(f['formatAbilities']),
                                           items=set(self.vocab['items']) & set(f['formatItems']),
                                           holders=lambda aid: mp.holders_of(f, aid, move_id))
        for e in contract:
            if e['kind'] == 'type':e['move_type'] = move['type']
        record = mp._Replay()
        result = mp._run_scenario(self.ep, self.engine, self.bridge, self.metadata, scenario, move, contract,
                                  mc.blockers_from_contract(contract, f), record=record)
        steps = [command for command, _ in record.calls[scenario['name']] if command['cmd'] == 'step']
        self.assertTrue(steps, 'no step was sent')
        for k, command in enumerate(steps):
            for j, tape in enumerate(command['tapes']):
                where = f'step {k} lane {j}'
                self.assertEqual(len(tape['random_power']), 2, where)
                self.assertTrue(all(0 <= v < self.random_power.RANDOM_POWER_BOUND for v in tape['random_power']), where)
                self.assertEqual(len(tape['residual_ties']), self.transition.RESIDUAL_TIES_COLUMNS, where)
                self.assertTrue(all(0 <= v < self.transition.RESIDUAL_TIES_BOUND for v in tape['residual_ties']), where)
                self.assertEqual(len(tape['lock_fatigue']), 2, where)
                self.assertTrue(all(0 <= v < self.transition.LOCK_FATIGUE_BOUND for v in tape['lock_fatigue']), where)
        absent = [x for x in result['not_exact'] if 'STREAM_ABSENT' in json.dumps(x.get('detail'), default=str)]
        self.assertEqual(absent, [])
        bad = {k for k in result['status_counts'] if k != 'EXACT' and not k.startswith('DEFERRED:')}
        self.assertEqual(bad, set(), json.dumps(result['not_exact'][:2], default=str)[:3000])
        self.assertGreater(result['requests_compared'], 0)
        return result, steps

    def test_ordinary_move_that_reads_neither_stream(self):
        move_id = next((m for m in self.ORDINARY if m in self.vocab['moves'] and m in self.facts['moves']), None)
        if move_id is None:self.fail(f'none of {self.ORDINARY} is in the team pool vocabulary')
        b = mp._Builder(move_id, self.facts, [])
        sc = dict(name='finding_a_ordinary', move=move_id, teams=[b.attack_team(), b.plain_defenders(6)], steps=6,
                  lanes=self.LANES, policy=dict(prefer=[move_id, None], p_move=[1.0, 0.0], p_switch=[0.0, 0.0]),
                  script_fallback='seeded')
        self.play(move_id, sc)

    def test_psywave_reads_the_random_power_stream(self):
        self.need('psywave')
        b = mp._Builder('psywave', self.facts, [])
        teams = [b.attack_team(), b.plain_defenders(6)]
        cases = [dict(label=f'psywave@random_power.0={v}', entries=[], teams=teams, script={0: ('move:psywave', '')},
                      force={**mp.HIT, **mp.NO_CRIT, 'random_power.0': v}) for v in (0, 100)]   # r = 50 and r = 150
        sc = dict(name='finding_a_reader_psywave', move='psywave', lane_cases=cases, steps=2, lanes=self.LANES,
                  policy=dict(prefer=['psywave', None], p_move=[1.0, 0.0], p_switch=[0.0, 0.0]), script_fallback='seeded')
        result, steps = self.play('psywave', sc)
        self.assertEqual([t['random_power'][0] for t in steps[0]['tapes']], [0, 100] * (self.LANES // 2))
        self.assertGreater(result['coupled_roles'].get('random_power', 0), 0)

    def test_two_ingrain_residual_group_reads_the_residual_ties_stream(self):
        self.need('ingrain')
        f = self.facts
        b = mp._Builder('ingrain', f, [])
        sid = sorted(b.ids, key=lambda s: (-f['species'][s]['bulk'], s))[0]
        lead = mp._member(f, sid, ['ingrain'] + mp._filler_moves(f, f['species'][sid], 'ingrain', 3), b.plain_ability(sid))
        team = [lead] + b.plain_defenders(5, exclude=[sid])          # the same lead both sides: equal Speed, one group
        cases = [dict(label=f'ingrain@residual_ties.0={v}', entries=[], teams=[team, copy.deepcopy(team)],
                      script={0: ('move:ingrain', 'move:ingrain')}, force={'residual_ties.0': v}) for v in (0, 1)]
        sc = dict(name='finding_a_reader_ingrain', move='ingrain', lane_cases=cases, steps=2, lanes=self.LANES,
                  policy=dict(prefer=[None, None], p_move=[0.0, 0.0], p_switch=[0.0, 0.0]), script_fallback='seeded')
        result, steps = self.play('ingrain', sc)
        self.assertEqual([t['residual_ties'][0] for t in steps[0]['tapes']], [0, 1] * (self.LANES // 2))
        self.assertGreater(result['coupled_roles'].get('ingrain_tie', 0), 0)

    def test_baton_pass_resume_replays_the_saved_body(self):
        self.need('batonpass')
        f = self.facts
        b = mp._Builder('batonpass', f, [])
        sid = max(b.ids, key=lambda s: (f['species'][s]['spe'], s))
        lead = mp._member(f, sid, ['batonpass'] + mp._filler_moves(f, f['species'][sid], 'batonpass', 3),
                          b.plain_ability(sid))
        sc = dict(name='finding_a_resume_batonpass', move='batonpass',
                  teams=[[lead] + b.plain_defenders(5, exclude=[sid]), b.plain_defenders(6)], steps=4, lanes=self.LANES,
                  opening=[['move:batonpass', ''], ['switch:2', '']],
                  policy=dict(prefer=['batonpass', None], p_move=[0.0, 0.0], p_switch=[0.0, 0.0]),
                  script_fallback='seeded')
        result, steps = self.play('batonpass', sc)
        resumed = [(k, j) for k, c in enumerate(steps) for j, t in enumerate(c['tapes']) if t['resuming']]
        self.assertTrue(resumed, 'no resumed turn: the Baton Pass replacement did not suspend the turn')
        for k, j in resumed:
            self.assertGreater(k, 0)
            prev, cur = steps[k - 1]['tapes'][j], steps[k]['tapes'][j]
            body_streams = (*self.ep.DEFAULT_TAPE, *self.ep.OPTIONAL_TAPE)
            self.assertEqual({n: cur[n] for n in body_streams}, {n: prev[n] for n in body_streams},
                             f'step {k} lane {j}: the resumed tape is not the saved body')


if __name__ == '__main__':
    unittest.main()
