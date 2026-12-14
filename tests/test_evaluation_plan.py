"""The evaluation-plan reader (pokezero.evaluation_plan) on plan instances built here from public test values.

The instance below is small and made up for the tests (its run, panels and clusters are not any real plan's). Its
in-engine roster is written out row by row here, not derived by the module under test. The rule-set values are the
public records of pokezero.rulesets; December is made usable by a stand-in registration of its mechanics revision
(mechanics_revision.DECLARABLE patched), as in the rule-set tests.
"""
import copy
import hashlib
import json
import tempfile
import unittest
from collections import UserString
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from pokezero import evaluation_plan as ep, mechanics_revision
from pokezero.evaluation_plan import EvaluationPlanError, FoulPlayCadence, InEnginePanel

APRIL, DEC = 'gen3rb-2026-04', 'gen3rb-2026-12'
DEC_SETS, DEC_REV = 'sets-24c80eef', '24c80eefdadc02bbcac1d3a3e69c9f89dad244f7'
APRIL_TREE = 'd22c0cc51aa32b983c2946108834418e824b0056a727e121e19dc56919350a01'
DEC_TREE = '291c46c77cf9b43193ee5888861bdc7193f2b58e91fb4b65cf07a14ef9e1c059'

# The expected in-engine roster of the instance, written out: [panel, milestone, opponent milestone, games].
ROSTER = ([['P-FIXED', g, None, 10] for g in (1000, 2000, 3000, 4000, 5000, 6000)]
          + [['P-ANCHOR', g, 1000, 6] for g in (2000, 4000, 6000)])


def plan_instance(world=None):
    """A complete, consistent instance of the schema with made-up values."""
    return {
        'schema': 'pokezero.v5.evaluation_plan.v1', 'plan_revision': 1,
        'run': {'run_id': 'unit-run', 'first_declared_games': 1000, 'interval_games': 1000, 'last_declared_games': 6000,
                'final_is_last_milestone': True},
        'world': world or {'ruleset': APRIL, 'set_source': None, 'mechanics_revision': None,
                           'simulator_compiled_tree_sha256': APRIL_TREE, 'note': 'unit'},
        'in_engine': {'panels': [
            {'id': 'P-FIXED', 'opponent_kind': 'fixed_policy', 'opponent_declared_games': None, 'first_declared_games': 1000,
             'last_declared_games': 6000, 'step': 1000, 'cluster_start': 100, 'cluster_stop': 105},
            {'id': 'P-ANCHOR', 'opponent_kind': 'run_milestone', 'opponent_declared_games': 1000, 'first_declared_games': 2000,
             'last_declared_games': 6000, 'step': 2000, 'cluster_start': 200, 'cluster_stop': 203}],
            'scorer': {'win': 1.0}},
        'foulplay': {'cadence': 'unit_cadence', 'candidate_rule': None, 'cluster_start': 300, 'cluster_stop': 304},
        'roster': {'in_engine': copy.deepcopy(ROSTER), 'foulplay': [['milestone', 3000, 8], ['milestone', 6000, 8]],
                   'totals': {'in_engine_matches': 9, 'in_engine_games': 78, 'foulplay_points': 2, 'foulplay_games': 16}},
        'analysis': {}, 'authority': {}, 'bank_e': {}, 'model_bindings': {}, 'preflight': {}, 'receipts': {},
        'unresolved': [],
    }


def december_world(**changes):
    return dict({'ruleset': DEC, 'set_source': DEC_SETS, 'mechanics_revision': DEC_REV,
                 'simulator_compiled_tree_sha256': DEC_TREE}, **changes)


def _bytes(plan):
    return json.dumps(plan, sort_keys=True).encode()


def _registered(*revisions):
    return mock.patch.object(mechanics_revision, 'DECLARABLE', tuple(revisions))


class Refusals(unittest.TestCase):
    def assert_refused(self, label, call, text=None):
        with self.subTest(case=label):
            try:
                value = call()
            except EvaluationPlanError as caught:
                if text is not None:
                    self.assertIn(text, str(caught))
                return
            except Exception as other:   # noqa: BLE001 - the point of the test
                self.fail(f'{label}: raised {type(other).__name__}, not EvaluationPlanError: {other}')
            self.fail(f'{label}: returned a {type(value).__name__} instead of refusing')

    def assert_plan_refused(self, label, plan, text=None):
        """Every reader refuses the in-memory plan."""
        for name, call in (('panels', lambda: ep.panels(plan)), ('roster_member', lambda: ep.roster_member(plan, 'P-FIXED', 1000)),
                           ('ruleset', lambda: ep.ruleset(plan))):
            self.assert_refused(f'{label}: {name}', call, text)


class LoadTests(Refusals):
    def write(self, data):
        folder = self.enterContext(tempfile.TemporaryDirectory())
        path = Path(folder) / 'plan.json'
        path.write_bytes(data)
        return path

    def test_a_consistent_instance_loads(self):
        data = _bytes(plan_instance())
        path = self.write(data)
        for given in (path, str(path)):
            self.assertEqual(ep.load(given, hashlib.sha256(data).hexdigest()), plan_instance())

    def test_bytes_with_another_digest_are_refused(self):
        data = _bytes(plan_instance())
        path = self.write(data)
        for label, expected in (('another digest', '0' * 64), ('upper case', hashlib.sha256(data).hexdigest().upper()),
                                ('short', hashlib.sha256(data).hexdigest()[:63]),
                                ('str-like', UserString(hashlib.sha256(data).hexdigest())), ('None', None)):
            self.assert_refused(label, lambda: ep.load(path, expected))
        self.assert_refused('a path of another type', lambda: ep.load(path.as_posix().encode(), hashlib.sha256(data).hexdigest()))

    def test_non_strict_json_is_refused(self):
        good = _bytes(plan_instance())
        cases = {'a duplicate top-level key': good[:-1] + b',"schema":"pokezero.v5.evaluation_plan.v1"}',
                 'a duplicate nested key': good.replace(b'"run_id": "unit-run"', b'"run_id": "unit-run", "run_id": "x"'),
                 'NaN': good.replace(b'"win": 1.0', b'"win": NaN'),
                 'Infinity': good.replace(b'"win": 1.0', b'"win": Infinity'),
                 '-Infinity': good.replace(b'"win": 1.0', b'"win": -Infinity'),
                 'an overflowing float': good.replace(b'"win": 1.0', b'"win": 1e999'),
                 'not UTF-8': good.replace(b'unit-run', b'unit-\xff'),
                 'not JSON': b'{"schema": ',
                 'a list at the top': b'[]'}
        for label, data in cases.items():
            self.assertNotEqual(data, good, label)
            path = self.write(data)
            self.assert_refused(label, lambda: ep.load(path, hashlib.sha256(data).hexdigest()))

    def test_unknown_or_missing_top_level_keys_and_another_schema_are_refused(self):
        for label, change in (('an unknown key', lambda p: p.update(extra={})), ('a missing key', lambda p: p.pop('analysis')),
                              ('another schema', lambda p: p.update(schema='pokezero.v5.evaluation_plan.v2')),
                              ('a bool revision', lambda p: p.update(plan_revision=True)),
                              ('revision 0', lambda p: p.update(plan_revision=0))):
            plan = plan_instance()
            change(plan)
            data = _bytes(plan)
            path = self.write(data)
            self.assert_refused(label, lambda: ep.load(path, hashlib.sha256(data).hexdigest()))
            self.assert_plan_refused(label, plan)


class VerifyTests(Refusals):
    def request(self, declaration, protocol):
        from pokezero import v5_run as run
        return run.EvaluationRequest(declared_games=1000, declaration_sha256=run._sha(declaration), protocol_sha256=protocol,
                                     snapshot=None, run_directory=Path('/data/run'), checkpoint_path=Path('/data/run/c.pt'),
                                     archive_path=Path('/data/run/a.npz'))

    def setUp(self):
        self.data = _bytes(plan_instance())
        self.digest = hashlib.sha256(self.data).hexdigest()
        self.declaration = {'evaluation': {'protocol_sha256': self.digest, 'interval_games': 1000}, 'run': 'unit'}

    def test_the_plan_bound_by_both_is_verified(self):
        self.assertEqual(ep.verify(self.data, self.request(self.declaration, self.digest), self.declaration), plan_instance())

    def test_any_binding_that_differs_is_refused(self):
        from dataclasses import replace
        good = self.request(self.declaration, self.digest)
        other = {'evaluation': {'protocol_sha256': '0' * 64, 'interval_games': 1000}, 'run': 'unit'}
        cases = {
            "the request's protocol": (self.data, replace(good, protocol_sha256='0' * 64), self.declaration,
                                       "not the request's protocol_sha256"),
            "the declaration's protocol": (self.data, self.request(other, self.digest), other,
                                           "not the declaration's evaluation.protocol_sha256"),
            'another declaration than the request names': (self.data, replace(good, declaration_sha256='0' * 64),
                                                           self.declaration, 'does not name this declaration'),
            'other plan bytes': (self.data + b' ', good, self.declaration, "not the request's protocol_sha256"),
            'a str-like request protocol': (self.data, replace(good, protocol_sha256=UserString(self.digest)), self.declaration, None),
            'a str-like declared protocol': (self.data, good, {'evaluation': {'protocol_sha256': UserString(self.digest)}}, None),
            'no evaluation block': (self.data, good, {'run': 'unit'}, None),
            'a request of another type': (self.data, SimpleNamespace(**vars(good)), self.declaration, None),
            'the plan as text': (self.data.decode(), good, self.declaration, None),
            'a declaration that is not a dict': (self.data, good, [self.declaration], None)}
        for label, (data, request, declaration, text) in cases.items():
            self.assert_refused(label, lambda: ep.verify(data, request, declaration), text)


class RuleSetTests(Refusals):
    def test_the_april_world_is_its_rule_set(self):
        record = ep.ruleset(plan_instance())
        self.assertEqual((record.name, record.set_source, record.mechanics_revision), (APRIL, None, None))

    def test_the_december_world_is_its_rule_set_once_its_revision_is_declarable(self):
        with _registered(DEC_REV):
            record = ep.ruleset(plan_instance(december_world()))
            self.assertEqual(record.sha256, '7bcd4519f40ff51e5f33ddc066e51526c146bdd8d9aecb791e933cd6d6c26d28')
        with _registered():
            self.assert_refused('December, not declarable', lambda: ep.ruleset(plan_instance(december_world())),
                                f"rule set '{DEC}'")

    def test_a_world_that_differs_from_its_rule_set_is_refused(self):
        cases = {'an open mechanics revision': december_world(mechanics_revision=None),
                 'another set source': december_world(set_source=None),
                 'another simulator tree': december_world(simulator_compiled_tree_sha256=APRIL_TREE),
                 "April's name on December's pair": december_world(ruleset=APRIL),
                 'an unknown rule set': december_world(ruleset='gen3rb-2027-01')}
        with _registered(DEC_REV):
            for label, world in cases.items():
                self.assert_refused(label, lambda: ep.ruleset(plan_instance(world)))
            self.assert_refused('the open revision, by field',
                                lambda: ep.ruleset(plan_instance(december_world(mechanics_revision=None))),
                                'world.mechanics_revision')
        self.assert_plan_refused('a world without a pair', plan_instance({'ruleset': APRIL}))


class PanelTests(Refusals):
    def test_the_panels_and_the_cadence_are_typed(self):
        in_engine, cadence = ep.panels(plan_instance())
        self.assertEqual(in_engine, (InEnginePanel('P-FIXED', 'fixed_policy', None, 1000, 6000, 1000, 100, 105),
                                     InEnginePanel('P-ANCHOR', 'run_milestone', 1000, 2000, 6000, 2000, 200, 203)))
        self.assertEqual(cadence, FoulPlayCadence('unit_cadence', None, 300, 304, None))
        plan = plan_instance()
        plan['foulplay'].update(candidate_rule={'count': 2, 'panel': 'P-ANCHOR'}, quarter_cluster_stop=302)
        self.assertEqual(ep.panels(plan)[1], FoulPlayCadence('unit_cadence', '{"count":2,"panel":"P-ANCHOR"}', 300, 304, 302))

    def test_a_malformed_panel_is_refused(self):
        def edit(index, **changes):
            plan = plan_instance()
            plan['in_engine']['panels'][index].update(changes)
            return plan
        cases = {'a bool step': edit(0, step=True), 'step 0': edit(0, step=0), 'a float cluster': edit(0, cluster_start=100.0),
                 'an empty cluster range': edit(0, cluster_stop=100), 'last before first': edit(0, last_declared_games=500),
                 'a schedule off its step': edit(0, last_declared_games=5500),
                 'a schedule off the run': edit(0, first_declared_games=1500, last_declared_games=5500),
                 'beyond the run': edit(0, last_declared_games=7000), 'a step off the interval': edit(1, step=1500),
                 'an opponent not before the panel': edit(1, opponent_declared_games=2000),
                 'an empty id': edit(0, id=''), 'an extra key': edit(0, extra=1)}
        duplicate = plan_instance()
        duplicate['in_engine']['panels'][1]['id'] = 'P-FIXED'
        cases['two panels with one id'] = duplicate
        missing = plan_instance()
        missing['in_engine']['panels'][0].pop('step')
        cases['a missing key'] = missing
        no_panels = plan_instance()
        no_panels['in_engine']['panels'] = []
        cases['no panels'] = no_panels
        for label, plan in cases.items():
            self.assert_plan_refused(label, plan)

    def test_a_malformed_cadence_block_is_refused(self):
        for label, changes in (('no cadence', {'cadence': ''}), ('a list rule', {'candidate_rule': []}),
                               ('a quarter stop beyond the range', {'quarter_cluster_stop': 305}),
                               ('a bool cluster', {'cluster_start': True})):
            plan = plan_instance()
            plan['foulplay'].update(changes)
            self.assert_plan_refused(label, plan)
        plan = plan_instance()
        plan['foulplay'].pop('candidate_rule')
        self.assert_plan_refused('no candidate rule key', plan)


class RosterTests(Refusals):
    def test_every_rostered_match_is_a_member(self):
        plan = plan_instance()
        for panel, games, _, _ in ROSTER:
            with self.subTest(panel=panel, games=games):
                self.assertIs(ep.roster_member(plan, panel, games), True)

    def test_a_match_off_the_roster_is_not_a_member(self):
        plan = plan_instance()
        for label, (panel, games) in {'a milestone off the anchor step': ('P-ANCHOR', 3000),
                                      'before the anchor panel starts': ('P-ANCHOR', 1000),
                                      'beyond the run': ('P-FIXED', 7000), 'between milestones': ('P-FIXED', 1500),
                                      'an unknown panel': ('P-OTHER', 1000), 'the Foul Play roster': ('milestone', 3000)}.items():
            with self.subTest(case=label):
                self.assertIs(ep.roster_member(plan, panel, games), False)

    def test_a_malformed_query_is_refused(self):
        plan = plan_instance()
        for label, (panel, games) in {'a bool milestone': ('P-FIXED', True), 'a float milestone': ('P-FIXED', 1000.0),
                                      'a str-like panel': (UserString('P-FIXED'), 1000), 'a str milestone': ('P-FIXED', '1000')}.items():
            self.assert_refused(label, lambda: ep.roster_member(plan, panel, games))

    def test_an_embedded_roster_that_is_not_the_derived_one_is_refused(self):
        def edit(change):
            plan = plan_instance()
            change(plan['roster'])
            return plan
        cases = {'a row removed': edit(lambda r: r['in_engine'].pop()),
                 'a row added': edit(lambda r: r['in_engine'].append(['P-ANCHOR', 3000, 1000, 6])),
                 'games changed': edit(lambda r: r['in_engine'][0].__setitem__(3, 12)),
                 'an opponent changed': edit(lambda r: r['in_engine'][6].__setitem__(2, None)),
                 'two rows swapped': edit(lambda r: r['in_engine'].insert(0, r['in_engine'].pop(1))),
                 'a bool in a row': edit(lambda r: r['in_engine'][0].__setitem__(3, True)),
                 'a float in a row': edit(lambda r: r['in_engine'][0].__setitem__(1, 1000.0)),
                 'a short row': edit(lambda r: r['in_engine'][0].pop()),
                 'in-engine totals': edit(lambda r: r['totals'].update(in_engine_games=80)),
                 'Foul Play totals': edit(lambda r: r['totals'].update(foulplay_points=3)),
                 'a bool total': edit(lambda r: r['totals'].update(foulplay_points=True)),
                 'a malformed Foul Play row': edit(lambda r: r['foulplay'].append(['milestone', 0, 8])),
                 'an extra roster key': edit(lambda r: r.update(extra=[]))}
        for label, plan in cases.items():
            self.assert_plan_refused(label, plan)
        self.assert_refused('membership of a removed row', lambda: ep.roster_member(cases['a row removed'], 'P-ANCHOR', 6000),
                            'not the one its panel schedules derive')


class CarrierTests(Refusals):
    def test_a_plan_that_is_not_plain_json_data_is_refused(self):
        def edit(change):
            plan = plan_instance()
            change(plan)
            return plan
        cases = {'a tuple row': edit(lambda p: p['roster']['in_engine'].__setitem__(0, tuple(p['roster']['in_engine'][0]))),
                 'a str-like key': edit(lambda p: p['analysis'].update({UserString('k'): 1})),
                 'a str-like value': edit(lambda p: p['run'].update(run_id=UserString('unit-run'))),
                 'a NaN': edit(lambda p: p['analysis'].update(x=float('nan'))),
                 'a set': edit(lambda p: p['analysis'].update(x={1})),
                 'a non-str key': edit(lambda p: p['analysis'].update({1: 1}))}
        for label, plan in cases.items():
            self.assert_plan_refused(label, plan)
        self.assert_plan_refused('a list', [plan_instance()])

    def test_the_callers_object_is_not_read_after_the_check(self):
        plan = plan_instance()
        in_engine, _ = ep.panels(plan)
        plan['in_engine']['panels'][0]['step'] = 7
        self.assertEqual(in_engine[0].step, 1000)


class BoundTests(Refusals):
    def test_out_of_range_integers_are_refused_before_use(self):
        huge = 10 ** 5000
        for label, change in (('a huge int in an opaque block', lambda p: p['analysis'].update(x=huge)),
                              ('a huge negative int', lambda p: p['analysis'].update(x=-huge)),
                              ('MAX_INT + 1 as a milestone', lambda p: p['run'].update(last_declared_games=ep.MAX_INT + 1)),
                              ('a huge cluster stop', lambda p: p['in_engine']['panels'][0].update(cluster_stop=huge))):
            plan = plan_instance()
            change(plan)
            self.assert_plan_refused(label, plan)
        for label, games in (('10**5000', huge), ('-10**5000', -huge), ('MAX_INT + 1', ep.MAX_INT + 1)):
            self.assert_refused(f'a {label} query', lambda: ep.roster_member(plan_instance(), 'P-FIXED', games))
        self.assertIs(ep.roster_member(plan_instance(), 'P-FIXED', ep.MAX_INT), False)

    def test_an_integer_beyond_the_digit_limit_in_the_file_is_refused(self):
        data = _bytes(plan_instance()).replace(b'"win": 1.0', b'"win": 1' + b'0' * 5000)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'plan.json'
            path.write_bytes(data)
            self.assert_refused('a 5001-digit int', lambda: ep.load(path, hashlib.sha256(data).hexdigest()))

    def test_a_schedule_deriving_too_many_matches_is_refused_before_deriving(self):
        plan = plan_instance()
        plan['run'].update(interval_games=1, last_declared_games=ep.MAX_INT)
        plan['in_engine']['panels'][0].update(step=1, last_declared_games=ep.MAX_INT)
        self.assert_plan_refused('a schedule of about 2**53 matches', plan, f'more than {ep.MAX_ROSTER_ROWS} matches')


class ReaderBoundaryTests(unittest.TestCase):
    def test_the_reader_imports_only_the_rule_sets_and_the_run_types(self):
        import ast
        tree = ast.parse(Path(ep.__file__).read_text())
        imported = set()
        for node in ast.walk(tree):
            if type(node) is ast.Import:
                imported.update(alias.name for alias in node.names)
            elif type(node) is ast.ImportFrom:
                imported.update(f'{"." * node.level}{node.module or ""}:{alias.name}' for alias in node.names)
        self.assertEqual(imported, {'hashlib', 'json', 'math', '__future__:annotations', 'pathlib:Path', 'pathlib:PosixPath',
                                    'pathlib:WindowsPath', 'typing:Any', 'typing:NamedTuple', '.:rulesets', '.:v5_run'})


if __name__ == '__main__':
    unittest.main()
