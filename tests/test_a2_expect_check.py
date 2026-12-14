"""Nightly: the hand-authored December witness expectations and their checker (scripts/a2_expect_check.py).

Citations are resolved against the 24c80eef simulator checkout when POKEZERO_ENGINE_SHOWDOWN_ROOT names one (the
nightly job checks it out); otherwise only their syntax is checked.
"""
import copy
import importlib.util
import json
import os
from pathlib import Path
import shutil
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location('a2_expect_check', ROOT / 'scripts/a2_expect_check.py')
check = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(check)

SOURCE = os.environ.get('POKEZERO_ENGINE_SHOWDOWN_ROOT')
SOURCE = Path(SOURCE) if SOURCE and (Path(SOURCE) / 'sim/battle.ts').exists() else None
SAMPLE = ROOT / 'gpu_engine/a2_expect/effect_probes/pin_n1_wh_drag_intimidate.a2_expect.json'
SAMPLE_SCENARIO = ROOT / 'gpu_engine/effect_probes/pin_n1_wh_drag_intimidate.json'


def fact(**kw):
    base = dict(step=1, seat_observer=0, side=1, physical=0, family='field', field='present', value=True,
                citation='sim/battle-actions.ts:186-192')
    base.update(kw)
    return base


class AuthoredFiles(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fields = check.registry_fields()
        cls.scopes = dict(cls.fields)
        cls.files = check.discover()
        cls.docs = []
        cache = {}
        for path in cls.files:
            cls.docs.append((str(path.relative_to(ROOT)), check.validate_file(path, cls.scopes, SOURCE, cache)))

    def test_files_exist_for_every_directed_family(self):
        families = {f['family'] for _, d in self.docs for f in d['facts']}
        for family in ('herb', 'encore', 'weather', 'forecast', 'spikes', 'order', 'pursuit', 'truant', 'attract',
                       'transform'):
            self.assertIn(family, families)

    def test_every_control_is_detected(self):
        results = check.run_controls(dict(self.docs))
        self.assertEqual(len(results), 3 * len(check.CONTROLS))
        for family, kind, detected, detail in results:
            self.assertTrue(detected, f'{family} {kind}: {detail}')

    def test_every_uncovered_registry_field_has_a_registered_reason(self):
        table, gaps = check.coverage(self.docs, self.fields)
        self.assertEqual(len(table), len(self.fields))
        for name in gaps['no_independent_expectation']:
            self.assertIn(name, check.GAP_REASONS, name)

    def test_no_expectation_sits_in_the_effect_probe_scenario_directory(self):
        # effect_probe.py loads every JSON file in gpu_engine/effect_probes as a scenario
        stray = [p.name for d in ('effect_probes', 'pin_gate_scenarios', 'a2_witnesses')
                 for p in (ROOT / 'gpu_engine' / d).glob('*.a2_*.json')]
        self.assertEqual(stray, [])
        self.assertTrue(all(json.loads(p.read_text()).get('schema') == 'pokezero.effect_probe.scenario.v1'
                            for p in (ROOT / 'gpu_engine/effect_probes').glob('*.json')))

    def test_registry_is_read_without_importing_readers(self):
        names = [n for n, _ in self.fields]
        self.assertIn('encore_turns', names)
        self.assertEqual(len(names), len(set(names)))
        self.assertNotIn('effect_probe_device', __import__('sys').modules)


class Validation(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp)
        shutil.copy(SAMPLE_SCENARIO, self.tmp)
        self.doc = json.loads(SAMPLE.read_text())
        self.scopes = dict(check.registry_fields())

    def run_doc(self, doc):
        path = self.tmp / SAMPLE.name
        path.write_text(json.dumps(doc))
        return check.validate_file(path, self.scopes)

    def test_sample_passes(self):
        self.run_doc(self.doc)

    def refuses(self, mutate, needle):
        doc = copy.deepcopy(self.doc)
        mutate(doc)
        with self.assertRaises(check.CheckError) as ctx:
            self.run_doc(doc)
        self.assertIn(needle, str(ctx.exception))

    def test_refuses_a_citation_without_lines(self):
        self.refuses(lambda d: d['facts'][0].update(citation='sim/battle.ts'), 'citation reference')

    def test_refuses_a_species_that_contradicts_the_authored_team(self):
        self.refuses(lambda d: d['facts'].append(fact(field='species', value='snorlax', side=1, physical=1)),
                     'authored team')

    def test_refuses_conflicting_facts(self):
        def mutate(d):
            d['facts'].append(fact(field='present', value=False, side=1, physical=1))
            d['facts'].append(fact(field='present', value=True, side=1, physical=1))
        self.refuses(mutate, 'conflicting')

    def test_refuses_a_side_on_a_battle_field(self):
        self.refuses(lambda d: d['facts'].append(fact(field='turn', value=2, side=0, physical=None)), 'battle-scoped')

    def test_refuses_a_step_past_the_script(self):
        self.refuses(lambda d: d['facts'].append(fact(step=9)), 'outside')

    def test_refuses_a_value_off_convention(self):
        self.refuses(lambda d: d['facts'].append(fact(field='boosts', value={'atk': 0})), 'convention')

    def test_refuses_a_case_the_scenario_does_not_have(self):
        self.refuses(lambda d: d.update(case_id='dmg=0'), 'not a case')

    @unittest.skipUnless(SOURCE, 'no 24c80eef checkout')
    def test_refuses_a_citation_past_the_end_of_the_file(self):
        doc = copy.deepcopy(self.doc)
        doc['facts'][0]['citation'] = 'sim/battle.ts:999999'
        path = self.tmp / SAMPLE.name
        path.write_text(json.dumps(doc))
        with self.assertRaises(check.CheckError):
            check.validate_file(path, self.scopes, SOURCE, {})


class Controls(unittest.TestCase):
    def setUp(self):
        self.facts = [fact(seat_observer=obs, **kw) for kw in (
            dict(side=1, physical=0, field='species', value='blissey'),
            dict(side=1, physical=1, field='species', value='gyarados'),
            dict(side=0, physical=0, field='species', value='snorlax'),
            dict(side=None, physical=None, field='turn', value=2)) for obs in (0, 1)]

    def test_clean_stream_matches(self):
        self.assertTrue(all(v[0] == 'MATCH' for v in check.compare(self.facts, self.facts)))

    def test_physical_swap_is_a_value_disagreement(self):
        observed = check.corrupt(self.facts, dict(kind='physical', side=1, a=0, b=1))
        self.assertEqual([v[0] for v in check.compare(self.facts, observed)], ['DIFF'] * 4 + ['MATCH'] * 4)

    def test_seat_swap_moves_values_across_sides(self):
        observed = check.corrupt(self.facts, dict(kind='seat'))
        verdicts = check.compare(self.facts, observed)
        self.assertEqual(verdicts[0][0], 'DIFF')       # side 1 slot 0 now carries side 0's Snorlax
        self.assertEqual(verdicts[2][0], 'MISSING')    # side 1 slot 1 has no side 0 counterpart
        self.assertEqual(verdicts[6][0], 'MATCH')      # battle facts agree for both seats

    def test_anchor_corruptions(self):
        boosts = [fact(field='boosts', value=dict.fromkeys(check.BOOST_KEYS, 0))]
        out = check.corrupt(boosts, dict(kind='anchor', field='boosts', op='add', key='atk', by=-1))
        self.assertEqual(out[0]['value']['atk'], -1)
        spikes = [fact(side=None, physical=None, field='spikes', value=[0, 3])]
        out = check.corrupt(spikes, dict(kind='anchor', field='spikes', op='add', key=1, by=-1))
        self.assertEqual(out[0]['value'], [0, 2])
        vol = [fact(field='volatiles', value=[])]
        out = check.corrupt(vol, dict(kind='anchor', field='volatiles', op='map', table={(): ('attract',)}))
        self.assertEqual(out[0]['value'], ['attract'])


class Coverage(unittest.TestCase):
    def test_a_field_without_any_source_fails(self):
        docs = [('x', dict(scenario='s', case_id='base', facts=[fact(field='present')]))]
        table, gaps = check.coverage(docs, (('present', 'mon'), ('matchup', 'side'), ('moves', 'mon')))
        self.assertEqual(gaps['no_independent_expectation'], ['matchup'])
        self.assertEqual(gaps['anchor_only_no_authored_fact'], ['moves'])
        self.assertTrue(table['present']['independent'])


if __name__ == '__main__':
    unittest.main()
