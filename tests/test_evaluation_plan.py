"""The evaluation-plan reader (pokezero.evaluation_plan) on plan instances built here from public test values.

The instance below is small and made up for the tests (its run, panels and clusters are not any real plan's). Its
in-engine roster is written out row by row here, not derived by the module under test. The rule-set values are the
public records of pokezero.rulesets; December is made usable by a stand-in registration of its mechanics revision
(mechanics_revision.DECLARABLE patched), as in the rule-set tests.
"""
import copy
import hashlib
import json
import pickle
import tempfile
import unittest
from collections import UserString
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from pokezero import checked_record, evaluation_plan as ep, mechanics_revision
from pokezero.evaluation_plan import EvaluationPlan, EvaluationPlanError, FoulPlayCadence, InEnginePanel

APRIL, DEC = 'gen3rb-2026-04', 'gen3rb-2026-12'
DEC_SETS, DEC_REV = 'sets-24c80eef', '24c80eefdadc02bbcac1d3a3e69c9f89dad244f7'
APRIL_TREE = 'd22c0cc51aa32b983c2946108834418e824b0056a727e121e19dc56919350a01'
DEC_TREE = '291c46c77cf9b43193ee5888861bdc7193f2b58e91fb4b65cf07a14ef9e1c059'
BUILDER = 'gpu_engine/regenerate_packed.cjs'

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
        'analysis': {}, 'authority': {}, 'bank_e': {'builder': BUILDER}, 'model_bindings': {}, 'preflight': {}, 'receipts': {},
        'unresolved': [],
    }


def december_world(**changes):
    return dict({'ruleset': DEC, 'set_source': DEC_SETS, 'mechanics_revision': DEC_REV,
                 'simulator_compiled_tree_sha256': DEC_TREE}, **changes)


def consistent(plan):
    """``plan`` with its embedded roster and totals rewritten to agree with its own panels (computed here, the test's
    own way), so that only the schedule rules can refuse it."""
    rows = []
    for panel in plan['in_engine']['panels']:
        games = panel['first_declared_games']
        while games <= panel['last_declared_games']:
            rows.append([panel['id'], games, panel['opponent_declared_games'], 2 * (panel['cluster_stop'] - panel['cluster_start'])])
            games += panel['step']
    plan['roster']['in_engine'] = rows
    plan['roster']['totals'].update(in_engine_matches=len(rows), in_engine_games=sum(row[3] for row in rows))
    return plan


def _bytes(plan):
    return json.dumps(plan, sort_keys=True).encode()


def _registered(*revisions):
    return mock.patch.object(mechanics_revision, 'DECLARABLE', tuple(revisions))


class Refusals(unittest.TestCase):
    def write(self, data):
        folder = self.enterContext(tempfile.TemporaryDirectory())
        path = Path(folder) / 'plan.json'
        path.write_bytes(data)
        return path

    def handle(self, plan):
        data = plan if type(plan) is bytes else _bytes(plan)
        return ep.load(self.write(data), hashlib.sha256(data).hexdigest())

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
        """The plan's bytes, under their own digest, are refused by load."""
        self.assert_refused(label, lambda: self.handle(plan), text)


class LoadTests(Refusals):
    def test_a_consistent_instance_loads_into_a_handle(self):
        data = _bytes(plan_instance())
        path = self.write(data)
        for given in (path, str(path)):
            handle = ep.load(given, hashlib.sha256(data).hexdigest())
            self.assertIs(type(handle), EvaluationPlan)
            self.assertEqual(handle.sha256, hashlib.sha256(data).hexdigest())
            self.assertEqual(ep.document(handle), plan_instance())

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
            self.assert_plan_refused(label, data)

    def test_unknown_or_missing_top_level_keys_and_another_schema_are_refused(self):
        for label, change in (('an unknown key', lambda p: p.update(extra={})), ('a missing key', lambda p: p.pop('analysis')),
                              ('another schema', lambda p: p.update(schema='pokezero.v5.evaluation_plan.v2')),
                              ('a bool revision', lambda p: p.update(plan_revision=True)),
                              ('revision 0', lambda p: p.update(plan_revision=0))):
            plan = plan_instance()
            change(plan)
            self.assert_plan_refused(label, plan)


class HandleTests(Refusals):
    """Every reader takes only a handle issued by load or verify and parses the plan again from its verified bytes, so
    a plan cannot be edited after it was verified."""
    def test_editing_a_copy_after_verification_changes_nothing_and_a_dict_is_never_admitted(self):
        handle = self.handle(plan_instance())
        before = (ep.panels(handle), ep.ruleset(handle).name, ep.roster_member(handle, 'P-FIXED', 1000))
        edited = ep.document(handle)
        # An equal-width shifted seed interval, coordinated with its roster; and the opponent rows and totals x4.
        edited['in_engine']['panels'][0]['cluster_start'] += 399
        edited['in_engine']['panels'][0]['cluster_stop'] += 399
        consistent(edited)
        edited['roster']['foulplay'] *= 4
        for key in ('foulplay_games', 'foulplay_points'):
            edited['roster']['totals'][key] *= 4
        self.assertEqual((ep.panels(handle), ep.ruleset(handle).name, ep.roster_member(handle, 'P-FIXED', 1000)), before)
        self.assertEqual(ep.document(handle), plan_instance())
        for name, call in (('panels', lambda p: ep.panels(p)), ('ruleset', lambda p: ep.ruleset(p)),
                           ('roster_member', lambda p: ep.roster_member(p, 'P-FIXED', 1000)), ('document', lambda p: ep.document(p))):
            for label, value in (('the edited dict', edited), ('the original dict', plan_instance()), ('None', None),
                                 ('the bytes', _bytes(plan_instance())), ('a stand-in', SimpleNamespace(sha256=handle.sha256))):
                self.assert_refused(f'{name} <- {label}', lambda: call(value), 'a verified plan handle')

    def test_the_edited_bytes_do_not_load_under_the_original_digest(self):
        original = _bytes(plan_instance())
        edited = plan_instance()
        edited['in_engine']['panels'][0].update(cluster_start=499, cluster_stop=504)
        data = _bytes(consistent(edited))
        self.assert_refused('the shifted plan under the original digest',
                            lambda: ep.load(self.write(data), hashlib.sha256(original).hexdigest()), 'does not hash')

    def test_a_handle_cannot_be_made_copied_or_pickled(self):
        handle = self.handle(plan_instance())
        self.assert_refused('the constructor', lambda: EvaluationPlan())
        self.assert_refused('an unregistered instance', lambda: ep.panels(object.__new__(EvaluationPlan)), 'not issued')
        for label, call in (('copy', lambda: copy.copy(handle)), ('deepcopy', lambda: copy.deepcopy(handle)),
                            ('pickle', lambda: pickle.dumps(handle))):
            self.assert_refused(label, call)
        with self.assertRaises(AttributeError):
            handle.extra = 1

    def test_changed_bytes_or_digest_in_the_store_are_refused(self):
        handle = self.handle(plan_instance())
        ref, data, digest = ep._STORE[id(handle)]
        try:
            for label, entry in (('other bytes', (ref, data + b' ', digest)), ('another digest', (ref, data, '0' * 64)),
                                 ('a bytearray', (ref, bytearray(data), digest)), ('a str digest-like', (ref, data, UserString(digest)))):
                ep._STORE[id(handle)] = entry
                self.assert_refused(label, lambda: ep.panels(handle))
        finally:
            ep._STORE[id(handle)] = (ref, data, digest)
        self.assertEqual(ep.panels(handle)[0][0].id, 'P-FIXED')

    def test_a_changed_handle_class_is_refused(self):
        handle = self.handle(plan_instance())
        for label, patch in (('sha256 shadowed', mock.patch.object(EvaluationPlan, 'sha256', 'x')),
                             ('an attribute added', mock.patch.object(EvaluationPlan, 'extra', 1, create=True))):
            with patch:
                self.assert_refused(label, lambda: ep.panels(handle))

    def test_handles_of_the_same_bytes_are_equal(self):
        first, second = self.handle(plan_instance()), self.handle(plan_instance())
        self.assertIsNot(first, second)
        self.assertEqual(first, second)
        self.assertEqual(hash(first), hash(second))
        self.assertNotEqual(first, self.handle(plan_instance(december_world())))
        self.assertNotEqual(first, first.sha256)


class VerifyTests(Refusals):
    def request(self, declaration, protocol, declaration_sha256=None):
        from pokezero import v5_run as run
        snapshot = run.Snapshot(iteration=0, checkpoint='train-0001.pt', checkpoint_sha256='1' * 64, archive='actor-0001.npz',
                                archive_sha256='2' * 64, model_sha256='3' * 64)
        return run.EvaluationRequest(declared_games=1000, protocol_sha256=protocol, snapshot=snapshot,
                                     declaration_sha256=declaration_sha256 or run._sha(declaration),
                                     run_directory=Path('/data/run'), checkpoint_path=Path('/data/run/train-0001.pt'),
                                     archive_path=Path('/data/run/actor-0001.npz'))

    def declaration(self, digest, **changes):
        return dict({'schema': 'unit', 'run_id': 'unit-run', 'evaluation': {'protocol_sha256': digest, 'interval_games': 1000}},
                    **changes)

    def setUp(self):
        self.data = _bytes(plan_instance())
        self.digest = hashlib.sha256(self.data).hexdigest()

    def test_the_plan_bound_by_both_is_verified(self):
        declaration = self.declaration(self.digest)
        handle = ep.verify(self.data, self.request(declaration, self.digest), declaration)
        self.assertEqual((type(handle), handle.sha256), (EvaluationPlan, self.digest))
        self.assertEqual(ep.document(handle), plan_instance())

    def test_any_binding_that_differs_is_refused(self):
        from dataclasses import replace
        declaration = self.declaration(self.digest)
        good = self.request(declaration, self.digest)
        other = self.declaration('0' * 64)
        cases = {
            "the request's protocol": (self.data, replace(good, protocol_sha256='0' * 64), declaration,
                                       "not the request's protocol_sha256"),
            "the declaration's protocol": (self.data, self.request(other, self.digest), other,
                                           "not the declaration's evaluation.protocol_sha256"),
            'another declaration than the request names': (self.data, replace(good, declaration_sha256='0' * 64),
                                                           declaration, 'does not name this declaration'),
            'other plan bytes': (self.data + b' ', good, declaration, "not the request's protocol_sha256"),
            'a str-like request protocol': (self.data, replace(good, protocol_sha256=UserString(self.digest)), declaration, None),
            'a str-like declared protocol': (self.data, good, self.declaration(UserString(self.digest)), None),
            'no evaluation block': (self.data, good, {'run_id': 'unit-run'}, None),
            'a request of another type': (self.data, SimpleNamespace(**vars(good)), declaration, None),
            'the plan as text': (self.data.decode(), good, declaration, None),
            'a declaration that is not a dict': (self.data, good, [declaration], None)}
        for label, (data, request, declaration_, text) in cases.items():
            self.assert_refused(label, lambda: ep.verify(data, request, declaration_), text)

    def test_a_declaration_contradicting_the_plans_run_identity_is_refused(self):
        from pokezero import set_source
        def contradicting(**changes):
            declaration = self.declaration(self.digest, **changes)
            return declaration
        december_pair = set_source.write_declaration({}, DEC_SETS)
        cases = {'another run': (contradicting(run_id='other-run'), 'run_id'),
                 'no run id': ({k: v for k, v in self.declaration(self.digest).items() if k != 'run_id'}, 'run_id'),
                 'another interval': (contradicting(evaluation={'protocol_sha256': self.digest, 'interval_games': 2000}),
                                      'interval_games'),
                 'a bool interval': (contradicting(evaluation={'protocol_sha256': self.digest, 'interval_games': True}),
                                     'interval_games'),
                 "December's set source for an April plan": (contradicting(**december_pair), 'set_source')}
        for label, (declaration, text) in cases.items():
            # The request names this contradicting declaration by its own correct digest.
            self.assert_refused(label, lambda: ep.verify(self.data, self.request(declaration, self.digest), declaration), text)
        with _registered(DEC_REV):
            declaration = contradicting(**december_pair, mechanics_revision=DEC_REV)
            self.assert_refused("December's pair for an April plan",
                                lambda: ep.verify(self.data, self.request(declaration, self.digest), declaration), 'set_source')
            data = _bytes(plan_instance(december_world()))
            digest = hashlib.sha256(data).hexdigest()
            matching = self.declaration(digest, **december_pair, mechanics_revision=DEC_REV)
            self.assertEqual(ep.verify(data, self.request(matching, digest), matching).sha256, digest)
            april = self.declaration(digest)
            self.assert_refused("an April declaration for a December plan",
                                lambda: ep.verify(data, self.request(april, digest), april), 'set_source')

    def test_a_declaration_holding_surrogates_or_aliasing_keys_is_refused(self):
        for label, extra in (('a lone surrogate value', {'note': '\ud800'}), ('a lone surrogate key', {'\udfff': 1}),
                             ('a nested surrogate', {'nested': {'k': ['\ud83d']}}),
                             ('alias keys', {'nested': {'\ud83d\ude00': 1, '\U0001f600': 2}})):
            declaration = self.declaration(self.digest, **extra)
            self.assert_refused(label, lambda: ep.verify(self.data, self.request(declaration, self.digest,
                                                                                   declaration_sha256='0' * 64), declaration),
                                'plain JSON data')

    def test_a_half_declared_pair_is_not_admitted_even_when_it_matches(self):
        from pokezero import set_source
        source_only = set_source.write_declaration({}, DEC_SETS)
        # The unfinished template's shape: December's set source, the mechanics revision still open.
        data = _bytes(plan_instance(december_world(mechanics_revision=None)))
        digest = hashlib.sha256(data).hexdigest()
        declaration = self.declaration(digest, **source_only)
        self.assert_refused('set source only', lambda: ep.verify(data, self.request(declaration, digest), declaration),
                            'not launchable')
        self.assertEqual(self.handle(data).sha256, digest)   # load still opens it for inspection
        with _registered(DEC_REV):
            data = _bytes(plan_instance(december_world(set_source=None)))
            digest = hashlib.sha256(data).hexdigest()
            declaration = self.declaration(digest, mechanics_revision=DEC_REV)
            self.assert_refused('mechanics revision only', lambda: ep.verify(data, self.request(declaration, digest), declaration),
                                'not launchable')


class SurrogateTests(Refusals):
    def test_lone_surrogates_in_plan_keys_and_strings_are_refused(self):
        good = _bytes(plan_instance())
        for label, data in (('a value', good.replace(b'"note": "unit"', b'"note": "\\ud800"')),
                            ('a key', good.replace(b'"note": "unit"', b'"\\udfff": "unit"')),
                            ('a nested list value', good.replace(b'"unresolved": []', b'"unresolved": ["\\ud83d"]')),
                            ('a reversed pair', good.replace(b'"note": "unit"', b'"note": "\\ude00\\ud83d"'))):
            self.assertNotEqual(data, good, label)
            self.assert_plan_refused(label, data)

    def test_a_correctly_escaped_pair_decoding_to_one_character_is_accepted(self):
        data = _bytes(plan_instance()).replace(b'"note": "unit"', b'"note": "\\ud83d\\ude00"')
        self.assertEqual(ep.document(self.handle(data))['world']['note'], '\U0001f600')


class RuleSetTests(Refusals):
    def test_the_april_world_is_its_rule_set(self):
        record = ep.ruleset(self.handle(plan_instance()))
        self.assertEqual((record.name, record.set_source, record.mechanics_revision), (APRIL, None, None))

    def test_the_december_world_is_its_rule_set_once_its_revision_is_declarable(self):
        with _registered(DEC_REV):
            record = ep.ruleset(self.handle(plan_instance(december_world())))
            self.assertEqual(record.sha256, '7bcd4519f40ff51e5f33ddc066e51526c146bdd8d9aecb791e933cd6d6c26d28')
        with _registered():
            self.assert_refused('December, not declarable', lambda: ep.ruleset(self.handle(plan_instance(december_world()))),
                                f"rule set '{DEC}' is registered but not usable")

    def test_an_open_revision_is_named_beside_the_live_registrys_refusal(self):
        handle = self.handle(plan_instance(december_world(mechanics_revision=None)))
        with _registered():
            self.assert_refused('live registry, open revision', lambda: ep.ruleset(handle), "registered but not usable")
            self.assert_refused('the open field named', lambda: ep.ruleset(handle), 'world.mechanics_revision open (null)')
        with _registered(DEC_REV):
            self.assert_refused('registered, open revision', lambda: ep.ruleset(handle), 'world.mechanics_revision is not')

    def test_a_world_or_bank_that_differs_from_its_rule_set_is_refused(self):
        def bank(builder):
            plan = plan_instance(december_world())
            plan['bank_e']['builder'] = builder
            return plan
        cases = {'another set source': plan_instance(december_world(set_source=None)),
                 'another simulator tree': plan_instance(december_world(simulator_compiled_tree_sha256=APRIL_TREE)),
                 "April's name on December's pair": plan_instance(december_world(ruleset=APRIL)),
                 'an unknown rule set': plan_instance(december_world(ruleset='gen3rb-2027-01')),
                 'another format': plan_instance(december_world(format='gen3ou')),
                 'another world team builder': plan_instance(december_world(team_builder='gpu_engine/other.cjs')),
                 'another bank builder': bank('gpu_engine/other.cjs'), 'a non-str bank builder': bank(1)}
        with _registered(DEC_REV):
            for label, plan in cases.items():
                self.assert_refused(label, lambda: ep.ruleset(self.handle(plan)))
            agreeing = plan_instance(december_world(format='gen3randombattle', team_builder=BUILDER))
            self.assertEqual(ep.ruleset(self.handle(agreeing)).name, DEC)
            no_builder = plan_instance(december_world())
            no_builder['bank_e'] = {}
            self.assertEqual(ep.ruleset(self.handle(no_builder)).name, DEC)
        self.assert_plan_refused('a world without a pair', plan_instance({'ruleset': APRIL}))


class PanelTests(Refusals):
    def test_the_panels_and_the_cadence_are_typed(self):
        in_engine, cadence = ep.panels(self.handle(plan_instance()))
        self.assertEqual(in_engine, (InEnginePanel('P-FIXED', 'fixed_policy', None, 1000, 6000, 1000, 100, 105),
                                     InEnginePanel('P-ANCHOR', 'run_milestone', 1000, 2000, 6000, 2000, 200, 203)))
        self.assertEqual(cadence, FoulPlayCadence('unit_cadence', None, 300, 304, None))
        plan = plan_instance()
        plan['foulplay'].update(candidate_rule={'count': 2, 'panel': 'P-ANCHOR'}, quarter_cluster_stop=302)
        self.assertEqual(ep.panels(self.handle(plan))[1], FoulPlayCadence('unit_cadence', '{"count":2,"panel":"P-ANCHOR"}', 300, 304, 302))

    def test_a_malformed_panel_is_refused(self):
        def edit(index, **changes):
            plan = plan_instance()
            plan['in_engine']['panels'][index].update(changes)
            return plan
        cases = {'a bool step': edit(0, step=True), 'step 0': edit(0, step=0), 'a float cluster': edit(0, cluster_start=100.0),
                 'an empty cluster range': edit(0, cluster_stop=100), 'last before first': edit(0, last_declared_games=500),
                 'a schedule off its step': edit(0, last_declared_games=5500),
                 'beyond the run': edit(0, last_declared_games=7000), 'an empty id': edit(0, id=''), 'an extra key': edit(0, extra=1)}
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

    def test_schedules_off_the_trainers_milestone_grid_are_refused_with_consistent_rows(self):
        def run_offset():
            plan = plan_instance()
            plan['run'].update(first_declared_games=1500, last_declared_games=6500)
            for panel in plan['in_engine']['panels']:
                panel.update(first_declared_games=panel['first_declared_games'] + 500,
                             last_declared_games=panel['last_declared_games'] + 500)
            plan['in_engine']['panels'][1]['opponent_declared_games'] = 1500
            return consistent(plan)

        def panel(index, **changes):
            plan = plan_instance()
            plan['in_engine']['panels'][index].update(changes)
            return consistent(plan)
        cases = {'a run grid offset from the interval': (run_offset(), "trainer's milestone grid"),
                 'a panel off the grid': (panel(0, first_declared_games=1500, last_declared_games=5500), "schedule is not on"),
                 'a step off the interval': (panel(1, step=1500, last_declared_games=5000), None)}
        for label, (plan, text) in cases.items():
            self.assert_plan_refused(label, plan, text)
        anchors = {'an anchor off the grid': 1500, 'no anchor': None, 'the panel start': 2000, 'after the panel start': 4000,
                   'zero': 0, 'negative': -1000, 'before the run': 500}
        for label, anchor in anchors.items():
            self.assert_plan_refused(label, panel(1, opponent_declared_games=anchor), 'not an earlier milestone of the run')
        self.assert_plan_refused('a fixed opponent naming an off-grid milestone', panel(0, opponent_declared_games=500),
                                 'not an earlier milestone of the run')
        self.assertEqual(ep.panels(self.handle(panel(1, opponent_declared_games=1000)))[0][1].opponent_declared_games, 1000)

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
        handle = self.handle(plan_instance())
        for panel, games, _, _ in ROSTER:
            with self.subTest(panel=panel, games=games):
                self.assertIs(ep.roster_member(handle, panel, games), True)

    def test_a_match_off_the_roster_is_not_a_member(self):
        handle = self.handle(plan_instance())
        for label, (panel, games) in {'a milestone off the anchor step': ('P-ANCHOR', 3000),
                                      'before the anchor panel starts': ('P-ANCHOR', 1000),
                                      'beyond the run': ('P-FIXED', 7000), 'between milestones': ('P-FIXED', 1500),
                                      'an unknown panel': ('P-OTHER', 1000), 'the Foul Play roster': ('milestone', 3000)}.items():
            with self.subTest(case=label):
                self.assertIs(ep.roster_member(handle, panel, games), False)

    def test_a_malformed_query_is_refused(self):
        handle = self.handle(plan_instance())
        for label, (panel, games) in {'a bool milestone': ('P-FIXED', True), 'a float milestone': ('P-FIXED', 1000.0),
                                      'a str-like panel': (UserString('P-FIXED'), 1000), 'a str milestone': ('P-FIXED', '1000')}.items():
            self.assert_refused(label, lambda: ep.roster_member(handle, panel, games))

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
        self.assert_plan_refused('a row removed, by reason', cases['a row removed'], 'not the one its panel schedules derive')


class BoundTests(Refusals):
    def test_out_of_range_integers_are_refused_before_use(self):
        huge = 10 ** 5000
        for label, change in (('MAX_INT + 1 in an opaque block', lambda p: p['analysis'].update(x=ep.MAX_INT + 1)),
                              ('-MAX_INT - 1', lambda p: p['analysis'].update(x=-ep.MAX_INT - 1)),
                              ('MAX_INT + 1 as a milestone', lambda p: p['run'].update(last_declared_games=ep.MAX_INT + 1))):
            plan = plan_instance()
            change(plan)
            self.assert_plan_refused(label, plan)
        handle = self.handle(plan_instance())
        for label, games in (('10**5000', huge), ('-10**5000', -huge), ('MAX_INT + 1', ep.MAX_INT + 1)):
            self.assert_refused(f'a {label} query', lambda: ep.roster_member(handle, 'P-FIXED', games))
        self.assertIs(ep.roster_member(handle, 'P-FIXED', ep.MAX_INT), False)

    def test_an_integer_beyond_the_digit_limit_in_the_file_is_refused(self):
        data = _bytes(plan_instance()).replace(b'"win": 1.0', b'"win": 1' + b'0' * 5000)
        self.assert_plan_refused('a 5001-digit int', data)

    def test_a_schedule_deriving_too_many_matches_is_refused_before_deriving(self):
        plan = plan_instance()
        plan['run'].update(interval_games=1, first_declared_games=1, last_declared_games=ep.MAX_INT)
        plan['in_engine']['panels'][0].update(step=1, last_declared_games=ep.MAX_INT)
        plan['in_engine']['panels'][1].update(step=1)
        self.assert_plan_refused('a schedule of about 2**53 matches', plan, f'more than {ep.MAX_ROSTER_ROWS} matches')


def _substitute(value):
    """A different value of another kind, for shadowing a field on its class."""
    return 'shadow' if type(value) is not str else 1


class OutputRecordTests(Refusals):
    """Both output record classes are checked records: a field shadowed on its class (generated from each class's
    own field list, which must equal the module's literal order), or a field that does not read back as its value,
    makes every reader refuse."""
    def readers(self, handle):
        return {'panels': lambda: ep.panels(handle), 'roster_member': lambda: ep.roster_member(handle, 'P-FIXED', 1000),
                'ruleset': lambda: ep.ruleset(handle), 'document': lambda: ep.document(handle)}

    def test_every_field_of_both_output_classes_shadowed_is_refused(self):
        handle = self.handle(plan_instance())
        panel, cadence = ep.panels(handle)[0][0], ep.panels(handle)[1]
        for record_class, literal, sample in ((InEnginePanel, ep.PANEL_FIELDS, panel), (FoulPlayCadence, ep.CADENCE_FIELDS, cadence)):
            self.assertEqual(record_class._fields, literal)
            for index, field in enumerate(record_class._fields):
                with mock.patch.object(record_class, field, _substitute(tuple.__getitem__(sample, index))):
                    for name, call in self.readers(handle).items():
                        self.assert_refused(f'{record_class.__name__}.{field}: {name}', call, 'record class is not intact')
        self.assertEqual(ep.panels(handle)[0][0], panel)

    def test_a_field_not_reading_back_as_its_value_is_refused_even_when_the_layout_passes(self):
        handle = self.handle(plan_instance())
        panel, cadence = ep.panels(handle)[0][0], ep.panels(handle)[1]
        for record_class, sample in ((InEnginePanel, panel), (FoulPlayCadence, cadence)):
            for index, field in enumerate(record_class._fields):
                with mock.patch.object(checked_record, 'layout_intact', return_value=True), \
                        mock.patch.object(record_class, field, _substitute(tuple.__getitem__(sample, index))):
                    self.assert_refused(f'{record_class.__name__}.{field}', lambda: ep.panels(handle), 'does not read back')

    def test_an_anchor_panel_relabelled_as_another_opponent_is_refused(self):
        handle = self.handle(plan_instance())
        with mock.patch.object(InEnginePanel, 'opponent_kind', 'max_damage'):
            for name, call in self.readers(handle).items():
                self.assert_refused(f'opponent_kind shadowed: {name}', call)

    def test_shadowed_cadence_bounds_are_refused(self):
        handle = self.handle(plan_instance())
        with mock.patch.object(FoulPlayCadence, 'cluster_start', 1), mock.patch.object(FoulPlayCadence, 'cluster_stop', 2):
            self.assert_refused('cadence bounds shadowed', lambda: ep.panels(handle))

    def test_an_equal_width_shift_through_replaced_properties_is_refused(self):
        handle = self.handle(plan_instance())
        shifted = {field: property(lambda self, i=ep.PANEL_FIELDS.index(field): tuple.__getitem__(self, i) + 399)
                   for field in ('cluster_start', 'cluster_stop')}
        with mock.patch.object(InEnginePanel, 'cluster_start', shifted['cluster_start']), \
                mock.patch.object(InEnginePanel, 'cluster_stop', shifted['cluster_stop']):
            for name, call in self.readers(handle).items():
                self.assert_refused(f'shifted range: {name}', call)
            with mock.patch.object(checked_record, 'layout_intact', return_value=True):
                self.assert_refused('shifted range, layout check off', lambda: ep.panels(handle), 'does not read back')


class StateProbeTests(Refusals):
    """Ordinary copy, pickle and state probes on a handle or an output record refuse cleanly or return, and never stop
    later reads (the slot-name cache they add to a class is allowed exactly when empty)."""
    def test_state_probes_leave_reads_working(self):
        from tests.test_checked_record import assert_state_probes_leave_reads_working
        handle = self.handle(plan_instance())

        def read():
            self.assertEqual(ep.panels(handle)[0][0].id, 'P-FIXED')
            self.assertEqual(self.handle(plan_instance()).sha256, handle.sha256)
        assert_state_probes_leave_reads_working(self, EvaluationPlan, lambda: handle, read, (EvaluationPlanError, TypeError))
        assert_state_probes_leave_reads_working(self, InEnginePanel, lambda: ep.panels(handle)[0][0], read, (TypeError,))
        assert_state_probes_leave_reads_working(self, FoulPlayCadence, lambda: ep.panels(handle)[1], read, (TypeError,))

    def test_the_handles_own_state_methods_refuse(self):
        handle = self.handle(plan_instance())
        for label, call in (('__getstate__', lambda: handle.__getstate__()), ('__reduce__', lambda: handle.__reduce__()),
                            ('__reduce_ex__', lambda: handle.__reduce_ex__(2))):
            self.assert_refused(label, call)
        self.assertEqual(ep.panels(handle)[0][0].id, 'P-FIXED')


def _declaration(digest, **changes):
    return dict({'schema': 'unit', 'run_id': 'unit-run', 'evaluation': {'protocol_sha256': digest, 'interval_games': 1000}},
                **changes)


def _request(declaration, protocol):
    from pokezero import v5_run as run
    snapshot = run.Snapshot(iteration=0, checkpoint='train-0001.pt', checkpoint_sha256='1' * 64, archive='actor-0001.npz',
                            archive_sha256='2' * 64, model_sha256='3' * 64)
    return run.EvaluationRequest(declared_games=1000, protocol_sha256=protocol, snapshot=snapshot,
                                 declaration_sha256=run._sha(declaration), run_directory=Path('/data/run'),
                                 checkpoint_path=Path('/data/run/train-0001.pt'), archive_path=Path('/data/run/actor-0001.npz'))


class PublicNameTests(Refusals):
    """Every public module-level name the reader could consult is documentation: a public constant rebound at run time,
    after a plan was loaded, changes nothing a reader returns, and refusals keep the module's own error type. The table
    holds 13 reader bindings and 2 helper bindings (CADENCE_FIELDS twice: empty and shortened)."""
    def outputs(self, handle, path, data, digest):
        from pokezero.rulesets import RuleSet
        in_engine, cadence = ep.panels(handle)
        record = ep.ruleset(handle)
        declaration = _declaration(digest)
        verified = ep.verify(data, _request(declaration, digest), declaration)
        types = ([type(panel) is InEnginePanel for panel in in_engine], type(cadence) is FoulPlayCadence,
                 type(record) is RuleSet, type(verified) is EvaluationPlan, type(handle) is EvaluationPlan)
        return ((in_engine, cadence), types, [ep.roster_member(handle, panel, games) for panel, games, _, _ in ROSTER],
                ep.roster_member(handle, 'P-ANCHOR', 3000), ep.document(handle), record.identity(),
                ep.load(path, digest).sha256, verified.sha256, verified == handle, ep.panels(verified) == ep.panels(handle))

    def rebindings(self):
        return [(ep, 'SCHEMA', 'pokezero.v5.evaluation_plan.other'), (ep, 'TOP_LEVEL', ep.TOP_LEVEL + ('extra',)),
                (ep, 'RUN_KEYS', ('run_id',)), (ep, 'PANEL_KEYS', ()), (ep, 'TOTAL_KEYS', ()), (ep, 'MAX_INT', 0),
                (ep, 'MAX_ROSTER_ROWS', 0), (ep, 'PANEL_FIELDS', ('id', 'id') + ep.PANEL_FIELDS[2:]),
                (ep, 'CADENCE_FIELDS', ()), (ep, 'CADENCE_FIELDS', ep.CADENCE_FIELDS[:-1]), (ep, 'EvaluationPlan', object),
                (ep, 'EvaluationPlanError', KeyError), (ep, 'InEnginePanel', tuple), (ep, 'FoulPlayCadence', tuple),
                (checked_record, 'LAZY_CLASS_ATTRIBUTES', frozenset()), (checked_record, 'Seal', tuple)]

    def test_a_public_constant_rebound_after_load_changes_nothing(self):
        data = _bytes(plan_instance())
        path, digest = self.write(data), hashlib.sha256(data).hexdigest()
        handle = ep.load(path, digest)
        expected = self.outputs(handle, path, data, digest)
        self.assertEqual(expected[1], ([True] * len(expected[0][0]), True, True, True, True))
        error = ep.EvaluationPlanError
        for module, name, value in self.rebindings():
            with self.subTest(name=f'{module.__name__}.{name} = {value!r}'), mock.patch.object(module, name, value):
                self.assertEqual(self.outputs(handle, path, data, digest), expected)
                with self.assertRaises(error):
                    ep.roster_member(handle, 'P-FIXED', True)
                with self.assertRaises(error):
                    ep.load(path, '0' * 64)

    def test_every_public_module_level_name_is_listed(self):
        """A new public module-level name must be added to the rebinding table above (or to the functions below, which
        are code, not constants)."""
        functions = {'load', 'verify', 'ruleset', 'panels', 'roster_member', 'document', 'NamedTuple', 'Any', 'Path',
                     'PosixPath', 'WindowsPath', 'annotations', 'hashlib', 'json', 'math', 're', 'weakref'}
        listed = {name for module, name, _ in self.rebindings() if module is ep}
        public = {name for name in vars(ep) if not name.startswith('_')}
        self.assertEqual(public - functions, listed)
        self.assertEqual(len(listed), 13)
        helper_functions = {'seal', 'capture', 'layout_intact', 'class_intact', 'same', 'fields_resolve_to_slots', 'slots',
                            'checked_slots', 'build', 'NamedTuple', 'Any', 'Callable', 'annotations'}
        helper_listed = {name for module, name, _ in self.rebindings() if module is checked_record}
        self.assertEqual({name for name in vars(checked_record) if not name.startswith('_')} - helper_functions, helper_listed)
        self.assertEqual(len(helper_listed), 2)


class SealReadingTests(Refusals):
    """The helper reads a seal's parts by position: a Seal whose named fields resolve elsewhere changes nothing."""
    def test_seal_fields_resolving_elsewhere_change_nothing(self):
        handle = self.handle(plan_instance())
        expected = ep.panels(handle)

        class Other(InEnginePanel):
            pass
        checked_record.seal(Other, ep.PANEL_FIELDS)
        for field, value in (('record_class', Other), ('fields', ('id', 'id') + ep.PANEL_FIELDS[2:]), ('layout', ()),
                             ('mro', (Other, InEnginePanel, tuple, object)), ('accessors', (('_make', None, None, None),))):
            with self.subTest(field=field), mock.patch.object(checked_record.Seal, field, property(lambda self, v=value: v)):
                panels = ep.panels(handle)
                self.assertEqual(panels, expected)
                self.assertTrue(all(type(panel) is InEnginePanel for panel in panels[0]))


class RuleSetRecordStateTests(Refusals):
    def test_the_rule_set_stays_readable_after_its_returned_record_is_copied(self):
        from pokezero.rulesets import RuleSet
        handle = self.handle(plan_instance())
        if '__slotnames__' in vars(RuleSet):
            delattr(RuleSet, '__slotnames__')   # as on first use in a fresh process
        record = ep.ruleset(handle)
        copy.copy(record)
        self.assertEqual(ep.ruleset(handle), record)
        self.assertEqual(ep.ruleset(handle).name, APRIL)


class MoreScheduleTests(Refusals):
    def test_a_grid_aligned_anchor_before_the_run_is_refused(self):
        plan = plan_instance()
        plan['run']['first_declared_games'] = 2000
        plan['in_engine']['panels'][0]['first_declared_games'] = 2000
        plan['in_engine']['panels'][1]['opponent_declared_games'] = 1000   # on the grid, before the run's first milestone
        self.assert_plan_refused('an anchor before the run', consistent(plan), 'not an earlier milestone of the run')


class MoreDeclarationTests(Refusals):
    def test_a_declared_mechanics_revision_against_an_open_one_is_refused_by_that_field(self):
        from pokezero import set_source
        data = _bytes(plan_instance(december_world(mechanics_revision=None)))
        digest = hashlib.sha256(data).hexdigest()
        with _registered(DEC_REV):
            declaration = _declaration(digest, **set_source.write_declaration({}, DEC_SETS), mechanics_revision=DEC_REV)
            self.assert_refused('a fully declared pair, the plan leaving the revision open',
                                lambda: ep.verify(data, _request(declaration, digest), declaration),
                                "the declaration's mechanics_revision is not the plan's world.mechanics_revision")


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
        self.assertEqual(imported, {'hashlib', 'json', 'math', 're', 'weakref', '__future__:annotations', 'pathlib:Path',
                                    'pathlib:PosixPath', 'pathlib:WindowsPath', 'typing:Any', 'typing:NamedTuple',
                                    '.:rulesets', '.:v5_run', '.:mechanics_revision', '.:set_source', '.:checked_record'})


if __name__ == '__main__':
    unittest.main()
