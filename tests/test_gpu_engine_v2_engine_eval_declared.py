"""The in-engine evaluator's declared path (gpu_engine.v2_engine_eval_runner, evaluate_declared): routing in both
directions, expectations compared binding by binding, table reuse only on every binding plus the encoder masks, no
batch across two worlds, the registered bank and its panel slice, plan admission of one roster match, terminal
evidence checked against the schedule, and immutable numbered match attempts.

No real archive, checkpoint or device run is used. The world is the registered December rule set (pokezero.rulesets)
and its set-source lineage. Its mechanics revision is not declarable on this tree yet, so tests register it, and a
stand-in revision with no rule set, by patching ``mechanics_revision.DECLARABLE`` for the test only, as the set-source
and rule-set tests do; the checkout's git state is stubbed at that revision."""

import ast
import hashlib
from dataclasses import replace
import inspect
import json
import os
from pathlib import Path
import stat
import tempfile
import time
from types import SimpleNamespace as NS
import unittest
from unittest import mock

import numpy as np

from gpu_engine import v2_engine_eval_runner as runner
from pokezero import mechanics_revision, posterior_law_flag as law, rulesets, set_source


DEC = 'sets-24c80eef'
RULESET = 'gen3rb-2026-12'
REV = '24c80eefdadc02bbcac1d3a3e69c9f89dad244f7'   # the December rule set's mechanics revision
OTHER_REV = 'fedcba9876543210fedcba9876543210fedcba98'   # a stand-in revision with no rule set
TREE = '291c46c77cf9b43193ee5888861bdc7193f2b58e91fb4b65cf07a14ef9e1c059'   # the December rule set's compiled tree
# The December record's canonical digest, pinned independently of the module (as the rule-set tests pin it)
PIN = '7bcd4519f40ff51e5f33ddc066e51526c146bdd8d9aecb791e933cd6d6c26d28'
CALC = 'e' * 64
BLOCK = dict(bootstrap_draws=200, bootstrap_generator='python_random.Random', bootstrap_seed=7, cap=0.0,
             cluster_score='mean_of_two_seats', interval='percentile_bootstrap_whole_cluster', interval_level=.9,
             interval_order_indices=[10, 189], loss=0.0, natural_draw=.5, win=1.0)


CAP = 250
MODEL_META = {'unit': 'model'}   # the declared model's metadata in these tests (V5ModelConfig is stood in)


def _model_sha():
    from pokezero import v5_run
    return v5_run._sha(MODEL_META)


def _bindings(**overrides):
    """A non-empty model-binding block: the expectations' own values."""
    record = set_source.LINEAGES[DEC]
    block = dict(category_vocabulary_sha256=record.category_vocabulary_sha256,
                 category_vocabulary_binding=record.category_vocabulary_binding,
                 category_vocab_size=record.category_vocab_size, label_vocabulary_sha256=record.label_vocabulary_sha256,
                 set_posterior_law=3, set_posterior_law_sha256=law.run_declaration(3, DEC)[1], self_moves=True,
                 v5_calc_sha256=CALC, model_sha256=_model_sha(), expectations_from='unit')
    block.update(overrides)
    return block


def _plan(bank_e=None, model_bindings=None, **engine_overrides):
    """A complete plan instance of the evaluation-plan schema with made-up values: one max-damage panel and one
    earlier-milestone panel on a December world; its roster written out from the panels."""
    panels = [dict(id='P-MAX', opponent_kind='max_damage', opponent_declared_games=None, first_declared_games=1000,
                   last_declared_games=10000, step=1000, cluster_start=100, cluster_stop=102),
              dict(id='P-ANCHOR', opponent_kind='run_milestone', opponent_declared_games=5000,
                   first_declared_games=6000, last_declared_games=10000, step=1000, cluster_start=100,
                   cluster_stop=104)]
    rows = [[p['id'], g, p['opponent_declared_games'], 2 * (p['cluster_stop'] - p['cluster_start'])]
            for p in panels for g in range(p['first_declared_games'], p['last_declared_games'] + 1, p['step'])]
    engine = dict(panels=panels, max_requests=CAP, scorer=BLOCK)
    engine.update(engine_overrides)
    return {
        'schema': 'pokezero.v5.evaluation_plan.v1', 'plan_revision': 1,
        'run': {'run_id': 'unit-run', 'first_declared_games': 1000, 'interval_games': 1000,
                'last_declared_games': 10000, 'final_is_last_milestone': True},
        'world': {'ruleset': RULESET, 'set_source': DEC, 'mechanics_revision': REV,
                  'simulator_compiled_tree_sha256': TREE},
        'in_engine': engine,
        'foulplay': {'cadence': 'unit_cadence', 'candidate_rule': None, 'cluster_start': 300, 'cluster_stop': 304},
        'roster': {'in_engine': rows, 'foulplay': [['milestone', 3000, 8]],
                   'totals': {'in_engine_matches': len(rows), 'in_engine_games': sum(r[3] for r in rows),
                              'foulplay_points': 1, 'foulplay_games': 8}},
        'analysis': {}, 'authority': {}, 'bank_e': bank_e or {'builder': 'gpu_engine/regenerate_packed.cjs'},
        'model_bindings': _bindings() if model_bindings is None else model_bindings, 'preflight': {}, 'receipts': {},
        'unresolved': [],
    }


def _plan_bytes(**overrides):
    return json.dumps(_plan(**overrides), sort_keys=True).encode()


def _loaded(**overrides):
    from pokezero import evaluation_plan
    blob = _plan_bytes(**overrides)
    with tempfile.NamedTemporaryFile(suffix='.json', delete=False) as stream:
        stream.write(blob)
    try:
        return evaluation_plan.load(stream.name, hashlib.sha256(blob).hexdigest())
    finally:
        os.unlink(stream.name)


UID = '12345678-90ab-cdef-1234-567890abcdef'
PLAN_ARGS = dict(plan_bytes=_plan_bytes(), plan_sha256=hashlib.sha256(_plan_bytes()).hexdigest(), panel_id='P-MAX',
                 bank_sha256='b' * 64, pod_uid=UID)


def _registered(*revisions):
    return mock.patch.object(mechanics_revision, 'DECLARABLE', tuple(revisions))


def _expectations(revision=REV, **overrides):
    record = set_source.LINEAGES[DEC]
    values = dict(ruleset=RULESET, ruleset_sha256=PIN, set_source=DEC, mechanics_revision=revision, compiled_tree_sha256=TREE, dex_sha256='d' * 64,
                  category_vocabulary_sha256=record.category_vocabulary_sha256,
                  category_vocabulary_binding=record.category_vocabulary_binding,
                  category_vocab_size=record.category_vocab_size,
                  label_vocabulary_sha256=record.label_vocabulary_sha256, set_posterior_law=3,
                  set_posterior_law_sha256=law.run_declaration(3, DEC)[1], self_moves=True, v5_calc_sha256=CALC,
                  model_sha256=_model_sha())
    values.update(overrides)
    return runner.DeclaredExpectations.make(**values)


def _model():
    record = set_source.LINEAGES[DEC]
    return NS(category_vocabulary_sha256=record.category_vocabulary_binding, category_vocab_size=record.category_vocab_size,
              label_vocabulary=NS(sha256=record.label_vocabulary_sha256))


def _declaration(revision):
    document = {'model': {'unit': True}, 'self_moves': True, 'v5_calc_sha256': CALC}
    set_source.write_declaration(document, DEC)
    mechanics_revision.write_declaration(document, revision)
    law.write_declaration(document, *law.run_declaration(3, DEC))
    return document


def _archive(directory, name, metadata):
    path = Path(directory) / name
    with path.open('wb') as stream:
        np.savez(stream, metadata_json=np.frombuffer(json.dumps(metadata).encode(), np.uint8))
    return path


class _Checkouts(unittest.TestCase):
    """Verified checkouts of the December mechanics revision on two folders that differ only in their dex (git state,
    Node's compiled tree and the dex load are stubbed): two worlds of one rule set whose contracts have equal masks."""

    def setUp(self):
        from pokezero.dex import ShowdownDex
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name).resolve()
        self.dexes = {'a': ShowdownDex(moves={}, species={}, type_chart={'fire': {'water': 1}}),
                      'b': ShowdownDex(moves={}, species={}, type_chart={'fire': {'grass': 3}})}
        for label in self.dexes:
            (self.base / label).mkdir()
        # the declared Node executable: a real file, bound by its real digest (declared_binding checks its bytes)
        self.node = self.base / 'bin' / 'node'
        self.node.parent.mkdir()
        self.node.write_bytes(b'#!/bin/sh\nexit 1\n')
        self.node.chmod(0o755)
        for patch in (_registered(REV, OTHER_REV), mock.patch('pokezero.v5_worker._record', return_value=None),
                      mock.patch('pokezero.declared_binding._git_state', return_value=(REV, ''))):
            patch.start()
            self.addCleanup(patch.stop)

    def runtime(self, label):
        return dict(showdown=dict(root=str(self.base / label), commit=REV, compiled_tree_sha256=TREE,
                                  node=dict(path=str(self.node), sha256=hashlib.sha256(self.node.read_bytes()).hexdigest())),
                    set_source=dict(name=DEC, root='/unit/sets'), mechanics_revision=REV)

    def checkout(self, label):
        from pokezero import declared_binding
        from pokezero.live_protocol_actor import ActorContract
        tree = json.dumps(dict(sha256=TREE, files=1))
        with mock.patch('subprocess.check_output', side_effect=[tree, tree]), \
                mock.patch('pokezero.dex.load_showdown_dex', side_effect=lambda root, **kw: self.dexes[label]):
            return declared_binding.verify_mechanics_checkout(
                self.runtime(label), ActorContract.for_set_source(DEC, REV), context='unit')

    def expectations(self, label, **overrides):
        from pokezero import declared_binding
        return _expectations(**dict(dict(dex_sha256=declared_binding.dex_sha256(self.dexes[label])), **overrides))

    def verify(self, label, *, declaration=None, runtime=None, expectations=None):
        with mock.patch('pokezero.v5_model.V5ModelConfig.from_metadata', return_value=_model()):
            return runner._verify_world(runner._expected(expectations or self.expectations(label)),
                                        declaration or _declaration(REV), runtime or self.runtime(label),
                                        self.checkout(label))

    def world(self, label):
        binding, _ = self.verify(label)
        identity = runner._world_identity(binding, runner._expected(self.expectations(label)),
                                          belief_source_hash=set_source.LINEAGES[DEC].source_hash,
                                          constructor_tree_sha256=TREE)
        return NS(identity=identity, engine=NS(struggle=0), metadata={'vocabulary': {'moves': []}},
                  dex=self.dexes[label])

    def contract(self, label, **overrides):
        from pokezero.live_protocol_actor import ActorContract
        values = dict(checkpoint_sha256='1' * 64, model_config_sha256='2' * 64, self_moves=True, set_posterior_law=3)
        values.update(overrides)
        return replace(ActorContract.for_set_source(DEC, REV), **values)


class ExpectationTests(unittest.TestCase):
    def test_every_binding_is_required_and_exactly_typed(self):
        with _registered(REV):
            expected = _expectations()
            self.assertEqual(runner._expected(expected)['mechanics_revision'], REV)
            bad = {
                'no set source': dict(set_source=None), 'no mechanics revision': dict(revision=None),
                'an unregistered revision': dict(revision=OTHER_REV), 'no compiled tree': dict(compiled_tree_sha256=None),
                'a short dex digest': dict(dex_sha256='d' * 63), 'no category binding': dict(category_vocabulary_binding=None),
                'a bool size': dict(category_vocab_size=True), 'another size': dict(category_vocab_size=916),
                'another label vocabulary': dict(label_vocabulary_sha256='8' * 64), 'no law': dict(set_posterior_law=None),
                'no law hash': dict(set_posterior_law_sha256=None), 'another law hash': dict(set_posterior_law_sha256='7' * 64),
                'the other law version': dict(set_posterior_law=2), 'self_moves as int': dict(self_moves=1),
                'no calculator commitment': dict(v5_calc_sha256=None), 'upper-case calculator': dict(v5_calc_sha256='E' * 64),
                'no rule set': dict(ruleset=None), 'an unknown rule set': dict(ruleset='gen3rb-2099-01'),
                "the April rule set": dict(ruleset='gen3rb-2026-04'),
                "a tree other than the rule set's": dict(compiled_tree_sha256='f' * 64),
            }
            for label, overrides in bad.items():
                with self.subTest(label=label), self.assertRaises(ValueError):
                    _expectations(**overrides)
        with _registered(REV, OTHER_REV), self.assertRaisesRegex(ValueError, f"rule set '{RULESET}' is not this"):
            _expectations(revision=OTHER_REV)

    def test_the_rule_set_is_read_from_its_slots_against_the_callers_pin(self):
        from pokezero.rulesets import RuleSet
        with _registered(REV):
            with self.assertRaisesRegex(ValueError, 'is not the pinned record'):
                _expectations(ruleset_sha256='0' * 64)
            real = rulesets.get(RULESET)
            mismatched = tuple.__new__(RuleSet, (RULESET, 'gen3randombattle', DEC, REV, TREE, 'gpu_engine/other.cjs'))
            with mock.patch.object(rulesets, 'get', return_value=mismatched), \
                    mock.patch.object(RuleSet, 'sha256', property(lambda self: PIN)), \
                    mock.patch.object(RuleSet, 'identity', lambda self: real.identity()):
                self.assertEqual(mismatched.sha256, PIN)          # the record's own digest claims the pin
                with self.assertRaisesRegex(ValueError, 'is not the pinned record'):
                    _expectations()
            with mock.patch.object(rulesets, 'get', return_value=real), \
                    mock.patch.object(RuleSet, 'team_builder', property(lambda self: 'gpu_engine/other.cjs')):
                self.assertEqual(real.team_builder, 'gpu_engine/other.cjs')   # the named field disagrees with its slot
                with self.assertRaisesRegex(ValueError, "team_builder does not read as its value"):
                    _expectations()
            with mock.patch.object(rulesets, 'get', return_value=tuple(real)):
                with self.assertRaisesRegex(ValueError, 'not exactly a rule-set record'):
                    _expectations()
            self.assertEqual(runner._expected(_expectations())['ruleset_sha256'], PIN)

    def test_the_december_rule_set_is_refused_by_name_until_its_revision_is_declarable(self):
        with _registered(), self.assertRaisesRegex(ValueError, f"rule set '{RULESET}' is registered but not usable"):
            _expectations()

    def test_the_expectations_are_a_checked_record(self):
        class Name(str):
            def __eq__(self, other):
                raise RuntimeError('compared')
            __hash__ = str.__hash__

        with _registered(REV):
            expected = _expectations()
            values = tuple(expected)
            self.assertEqual(runner._expected(expected)['set_source'], DEC)
            # one test per field, from the literal field list: a named field that no longer reads as its stored
            # value, and a stored value of another exact type, are both refused
            for index, field in enumerate(runner._EXPECTATION_FIELDS):
                with self.subTest(field=field, case='named field'), \
                        mock.patch.object(runner.DeclaredExpectations, field, property(lambda self: 'other')):
                    with self.assertRaisesRegex(runner.DeclaredEvaluationError, 'do not read back'):
                        runner._expected(expected)
                changed = list(values)
                changed[index] = Name(values[index]) if type(values[index]) is str else str(values[index])
                with self.subTest(field=field, case='value type'):
                    with self.assertRaisesRegex(runner.DeclaredEvaluationError, 'do not read back'):
                        runner._expected(tuple.__new__(runner.DeclaredExpectations, tuple(changed)))
            for label, record in (('a longer record', tuple.__new__(runner.DeclaredExpectations, values + (1,))),
                                  ('a plain tuple', values),
                                  ('a namespace', NS(**dict(zip(runner._EXPECTATION_FIELDS, values))))):
                with self.subTest(label=label), self.assertRaises(runner.DeclaredEvaluationError):
                    runner._expected(record)
            with self.assertRaisesRegex(runner.DeclaredEvaluationError, 'every digest'):
                runner._expected(expected._replace(dex_sha256='D' * 64))
            with self.assertRaisesRegex(runner.DeclaredEvaluationError, 'every field is required'):
                runner.DeclaredExpectations.make(**dict(zip(runner._EXPECTATION_FIELDS[1:], values[1:])))
            self.assertEqual(runner._shown(object()), 'a object')
            self.assertEqual(runner._shown('x'), "'x'")

    def test_expectations_from_a_verified_plan(self):
        with _registered(REV):
            expected = _expectations()
            self.assertEqual(runner.DeclaredExpectations.from_plan(_loaded(), dex_sha256='d' * 64, ruleset_sha256=PIN),
                             expected)
            for label, plan in (('an open model commitment', _loaded(model_bindings=_bindings(model_sha256=None))),
                                ('no ordered-token vocabulary digest', _loaded(model_bindings={
                                    k: v for k, v in _bindings().items() if k != 'category_vocabulary_sha256'}))):
                with self.subTest(label=label), self.assertRaisesRegex(ValueError, 'does not commit'):
                    runner.DeclaredExpectations.from_plan(plan, dex_sha256='d' * 64, ruleset_sha256=PIN)
            with self.assertRaises(ValueError):   # detached dicts are no longer accepted
                runner.DeclaredExpectations.from_plan(_plan(), dex_sha256='d' * 64, ruleset_sha256=PIN)
            with self.assertRaisesRegex(ValueError, "the vocabularies are not set source"):
                runner.DeclaredExpectations.from_plan(_loaded(model_bindings=_bindings(
                    category_vocabulary_sha256='0' * 64)), dex_sha256='d' * 64, ruleset_sha256=PIN)


class WorldVerificationTests(_Checkouts):
    def test_the_run_runtime_and_checkout_carry_every_expected_binding(self):
        identity, model = self.verify('a')   # the effective identity (the verifier's record of the checkout)
        self.assertEqual((identity['set_source'], identity['mechanics_revision'], identity['v5_calc_sha256'],
                          identity['set_posterior_law']), (DEC, REV, CALC, 3))
        world = self.world('a')
        self.assertEqual((world.identity['ruleset'], world.identity['ruleset_sha256']), (RULESET, PIN))
        self.assertEqual(identity['checkout']['dex_sha256'], self.expectations('a').dex_sha256)

    def test_each_binding_is_compared_in_both_directions(self):
        decl = _declaration(REV)
        rt = self.runtime('a')
        without = lambda doc, *keys: {k: v for k, v in doc.items() if k not in keys}
        cases = {
            'calculator absent from the run': (dict(declaration=without(decl, 'v5_calc_sha256')), 'run declaration has v5_calc_sha256 None'),
            'another calculator': (dict(declaration=dict(decl, v5_calc_sha256='f' * 64)), 'run declaration has v5_calc_sha256'),
            'self_moves absent from the run': (dict(declaration=without(decl, 'self_moves')), 'run declaration has self_moves False'),
            'law absent from the run': (dict(declaration=without(decl, law.KEY, law.SHA_KEY)), 'run declaration has set_posterior_law None'),
            'mechanics absent from the run': (dict(declaration=without(decl, mechanics_revision.KEY)), 'run declaration has mechanics_revision None'),
            'set source absent from the run': (dict(declaration=without(decl, set_source.KEY, set_source.SHA_KEY)), 'run declaration has set_source None'),
            'set source absent from the runtime': (dict(runtime=without(rt, 'set_source')), 'runtime has set_source None'),
            'mechanics absent from the runtime': (dict(runtime=without(rt, 'mechanics_revision')), 'runtime has mechanics_revision None'),
            'another runtime tree': (dict(runtime=dict(rt, showdown=dict(rt['showdown'], compiled_tree_sha256='f' * 64))), "not this runtime's mechanics checkout"),
            'another expected dex': (dict(expectations=self.expectations('a', dex_sha256='f' * 64)), 'verified checkout has dex_sha256'),
            "the other checkout's dex": (dict(expectations=self.expectations('b')), 'verified checkout has dex_sha256'),
            'a run on a pair with no rule set': (dict(declaration=_declaration(OTHER_REV)), 'run declaration has mechanics_revision'),
        }
        for label, (overrides, message) in cases.items():
            with self.subTest(label=label), self.assertRaises(ValueError) as caught:
                self.verify('a', **overrides)
            self.assertIn(message, str(caught.exception))
        with mock.patch.object(rulesets, 'of', return_value=rulesets.get('gen3rb-2026-04')):
            with self.assertRaisesRegex(ValueError, "run declaration rule set: the rule set 'gen3rb-2026-04' is not "
                                                    "the pinned record"):
                self.verify('a')
        with mock.patch('pokezero.v5_model.V5ModelConfig.from_metadata',
                        return_value=NS(**dict(vars(_model()), category_vocab_size=916))):
            with self.assertRaisesRegex(ValueError, 'run declaration has category_vocab_size 916'):
                runner._verify_world(runner._expected(self.expectations('a')), decl, rt, self.checkout('a'))


class RoutingTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.dir = Path(temp.name).resolve()
        registered = _registered(REV, OTHER_REV)
        registered.start()
        self.addCleanup(registered.stop)

    def declared_metadata(self, revision=REV):
        document = {}
        set_source.write_declaration(document, DEC)
        if revision is not None:
            mechanics_revision.write_declaration(document, revision)
        return document

    def test_an_april_archive_is_refused_in_declared_mode_before_any_load(self):
        from gpu_engine import v5_model
        world = NS(expected=runner._expected(_expectations()))
        cases = {'an April archive': ({}, "built on set source 'pinned'"),
                 'December sets on April mechanics': (self.declared_metadata(None), "built on mechanics revision the champion's"),
                 'another mechanics revision': (self.declared_metadata(OTHER_REV), f'built on mechanics revision {OTHER_REV}')}
        with mock.patch.object(v5_model, 'load', side_effect=AssertionError('loaded')):
            for label, (metadata, message) in cases.items():
                request = NS(archive_path=_archive(self.dir, label.replace(' ', '-') + '.npz', metadata))
                with self.subTest(label=label), self.assertRaises(ValueError) as caught:
                    runner._declared_actor(request, world, None, role='candidate')
                self.assertIn(message, str(caught.exception))

    def test_an_undeclared_run_is_refused_in_declared_mode(self):
        from pokezero import v5_deferred_evaluation as deferred
        request = NS(run_directory=self.dir / 'run', declaration_sha256='a' * 64)
        ref = NS(sha256='b' * 64, document=mock.Mock(side_effect=AssertionError('config read')))
        with mock.patch.object(deferred, 'read_owned_milestone', return_value=request), \
                mock.patch.object(deferred, 'read_evaluation_declaration', return_value={'model': {}}):
            with self.assertRaisesRegex(runner.DeclaredEvaluationError, 'evaluated by the original panels'):
                runner.evaluate_declared(ref, ref, self.dir / 'match', expectations=_expectations(), **PLAN_ARGS,
                                         source_sha='c' * 40, batch_size=1, owner='unit')

    def test_a_declared_run_or_archive_is_refused_by_the_original_panels(self):
        from pokezero import v5_deferred_evaluation as deferred
        ref = NS(sha256='a' * 64)
        undeclared = _archive(self.dir, 'april.npz', {})
        declared = _archive(self.dir, 'december.npz', self.declared_metadata())
        for label, archive, declaration in (('a declared archive', declared, {}),
                                            ('a declared run', undeclared, self.declared_metadata()),
                                            ('both', declared, self.declared_metadata())):
            request = NS(run_directory=self.dir / 'run', declaration_sha256='b' * 64, archive_path=archive)
            with self.subTest(label=label), \
                    mock.patch.object(deferred, 'read_owned_milestone', return_value=request), \
                    mock.patch.object(deferred, 'read_evaluation_declaration', return_value=declaration), \
                    mock.patch.object(runner, '_existing', side_effect=AssertionError('reached the panels')):
                with self.assertRaisesRegex(runner.DeclaredEvaluationError, 'evaluated only by evaluate_declared'):
                    runner.evaluate(ref, ref, self.dir / 'receipt.json', source_sha='c' * 40, batch_size=1)
        # control: an undeclared run and archive pass the guard into the original runner unchanged
        request = NS(run_directory=self.dir / 'run', declaration_sha256='b' * 64, archive_path=undeclared)
        with mock.patch.object(deferred, 'read_owned_milestone', return_value=request), \
                mock.patch.object(deferred, 'read_evaluation_declaration', return_value={}), \
                mock.patch.object(runner, '_existing', return_value={'original': True}):
            self.assertEqual(runner.evaluate(ref, ref, self.dir / 'receipt.json', source_sha='c' * 40, batch_size=1),
                             {'original': True})

    def test_declared_receipts_are_never_written_under_the_training_root(self):
        from pokezero import v5_deferred_evaluation as deferred
        run = self.dir / 'run'
        run.mkdir()
        ref = NS(sha256='a' * 64)
        with mock.patch.object(deferred, 'read_owned_milestone', return_value=NS(run_directory=run)):
            with self.assertRaisesRegex(ValueError, 'outside the immutable training root'):
                runner.evaluate_declared(ref, ref, run / 'evaluation', expectations=_expectations(), **PLAN_ARGS,
                                         source_sha='c' * 40, batch_size=1, owner='unit')
        self.assertEqual(list(run.iterdir()), [])

    def test_an_anchor_is_an_earlier_milestone_of_the_same_run(self):
        from pokezero import v5_deferred_evaluation as deferred
        run = self.dir / 'run'
        candidate = NS(run_directory=run, declaration_sha256='b' * 64, declared_games=6)
        for label, anchor in (('another run', NS(run_directory=self.dir / 'other', declaration_sha256='b' * 64, declared_games=5)),
                              ('another declaration', NS(run_directory=run, declaration_sha256='c' * 64, declared_games=5)),
                              ('a later milestone', NS(run_directory=run, declaration_sha256='b' * 64, declared_games=6))):
            match = self.dir / ('match-' + label.replace(' ', '-'))
            with self.subTest(label=label), \
                    mock.patch.object(deferred, 'read_owned_milestone', side_effect=[candidate, anchor]):
                with self.assertRaisesRegex(runner.DeclaredEvaluationError, 'earlier milestone of the same run'):
                    runner.evaluate_declared(NS(sha256='a' * 64), NS(sha256='a' * 64), match,
                                             expectations=_expectations(), **PLAN_ARGS, source_sha='c' * 40, batch_size=1,
                                             owner='unit', opponent=NS(sha256='d' * 64))
                # the admission failure is accounted for: a start record, a failed decision, a refusal entry
                attempt = match / 'attempt-0001'
                self.assertTrue((attempt / 'start.json').exists())
                self.assertEqual(json.loads((attempt / runner._TERMINAL).read_bytes())['decision'], 'failed')
                self.assertTrue((match / 'refusals' / 'attempt-0001-failed.json').exists())

    def test_the_declared_path_reads_no_champion(self):
        tree = ast.parse(inspect.getsource(runner))
        declared = {'evaluate_declared', '_declared_prepare', '_declared_actor', '_declared_batch', '_max_damage_side',
                    '_compile_declared_tables', '_v5_opponent', '_verify_world', '_world_identity', '_admit',
                    '_play_declared', '_bank_slice', '_plan_match', '_recheck_sides', '_committed_snapshot',
                    'evaluate_smoke', '_smoke_registration', '_smoke_anchor_cases'}
        found = {}
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and node.name in declared:
                names = set()
                for inner in ast.walk(node):
                    names.update(filter(None, (getattr(inner, 'id', None), getattr(inner, 'attr', None),
                                               getattr(inner, 'module', None))))
                    if isinstance(inner, ast.alias):
                        names.add(inner.name)
                found[node.name] = names
        self.assertEqual(set(found), declared)
        for name, names in found.items():
            with self.subTest(function=name):
                self.assertEqual([n for n in names if 'champion' in n.lower()], [])
                self.assertFalse({'_prepare', '_candidate', 'PANEL_PAIRS'} & names)

    def test_the_declared_path_reads_no_public_module_constant(self):
        public = {name for name, value in vars(runner).items()
                  if name.isupper() and not name.startswith('_') and not callable(value)}
        self.assertEqual(public, {'CONFIG_SCHEMA', 'RECEIPT_SCHEMA', 'PANEL_PAIRS', 'SEATS'})   # the original panels'
        tree = ast.parse(inspect.getsource(runner))
        start = next(i for i, node in enumerate(tree.body)
                     if isinstance(node, ast.ClassDef) and node.name == 'DeclaredEvaluationError')
        used = {getattr(inner, 'id', None) for node in tree.body[start:] for inner in ast.walk(node)}
        self.assertEqual(public & used, set())

    def test_rebinding_the_shared_seat_names_changes_nothing_the_declared_path_reads(self):
        from gpu_engine import v2_engine_evaluation
        with _registered(REV):
            blob, plan, _ = _bank()
            args = dict(bank_sha256=plan['bank_sha256'], plan_bank=plan, set_source=DEC, ruleset_tree=TREE,
                        panel_start=100, panel_stop=104)
            rows, first, addresses = runner._bank_slice(blob, **args)
            cells = runner._declared_schedule(rows)
            self.assertEqual(cells, runner.schedule(rows))
            with mock.patch.object(runner, 'SEATS', ('p2', 'p1')), \
                    mock.patch.object(v2_engine_evaluation, 'SEATS', ('p2', 'p1')):
                again = runner._bank_slice(blob, **args)
                self.assertEqual((again, runner._declared_schedule(again[0])), ((rows, first, addresses), cells))


def _bank(clusters=4, cluster_start=100, address_start=5000, seed_base=900, builder='tools/unit-builder', **header):
    """A synthetic registered bank (bytes) and the plan block registering it, built for the December set source."""
    generator = set_source.set_generator(DEC)
    starts = [dict(offset=k, seed=seed_base + cluster_start + k, teams=dict(p1=f'team-{2 * k}', p2=f'team-{2 * k + 1}'))
              for k in range(clusters)]
    document = dict(builder=dict(path=builder, sha256='c' * 64),
                    root_identity=dict(executed_sha256=generator['executed_sha256'],
                                       source_hash=set_source.lineage(DEC).source_hash, dist_tree=TREE),
                    seed_domain=generator['seed_domain'], cluster_start=cluster_start,
                    cluster_stop=cluster_start + clusters, address_start=address_start,
                    address_stop=address_start + 2 * clusters, battle_seed_base=seed_base, starts=starts)
    document.update(header)
    blob = json.dumps(document).encode()
    plan = dict(bank_sha256=hashlib.sha256(blob).hexdigest(), battle_seed_base=seed_base, builder=builder,
                builder_sha256='c' * 64, cluster_start=cluster_start, cluster_stop=cluster_start + clusters,
                constructor_address_start=address_start, constructor_address_stop=address_start + 2 * clusters,
                generator_executed_sha256=generator['executed_sha256'], seat_rule=runner._SEAT_RULE,
                seed_domain=generator['seed_domain'], teams_per_cluster=2)
    return blob, plan, document


class BankTests(unittest.TestCase):
    """The registered bank: its original bytes, its existing header checked against independent values, and the
    panel's own slice of it."""

    def setUp(self):
        registered = _registered(REV)
        registered.start()
        self.addCleanup(registered.stop)

    def slice(self, blob, plan, *, sha=None, start=100, stop=104, tree=TREE):
        return runner._bank_slice(blob, bank_sha256=plan['bank_sha256'] if sha is None else sha, plan_bank=plan,
                                  set_source=DEC, ruleset_tree=tree, panel_start=start, panel_stop=stop)

    def test_the_panel_slice_is_the_plan_cluster_range(self):
        blob, plan, document = _bank()
        rows, first, addresses = self.slice(blob, plan)
        self.assertEqual((len(rows), first, addresses), (4, 100, (5000, 5007)))
        rows, first, addresses = self.slice(blob, plan, start=101, stop=103)
        self.assertEqual((len(rows), first, addresses), (2, 101, (5002, 5005)))
        self.assertEqual([r['offset'] for r in rows], [0, 1])   # local rows, global first cluster
        self.assertEqual([r['seed'] for r in rows], [1001, 1002])
        self.assertEqual(rows[0]['teams'], document['starts'][1]['teams'])
        cells = runner.schedule(rows)
        self.assertEqual(len(cells), 4)   # two games per cluster

    def test_a_bank_that_is_not_the_registered_bytes_is_refused(self):
        blob, plan, _ = _bank()
        for label, data, sha in (('other bytes', blob + b' ', None), ('another registered digest', blob, 'f' * 64),
                                 ('a decoded document', json.loads(blob), None), ('no digest', blob, 'x')):
            with self.subTest(label=label), self.assertRaisesRegex(runner.DeclaredEvaluationError,
                                                                   'not the registered bank'):
                self.slice(data, plan, sha=sha)
        with self.assertRaisesRegex(runner.DeclaredEvaluationError, 'does not register this bank'):
            self.slice(blob, dict(plan, bank_sha256='f' * 64), sha=plan['bank_sha256'])

    def test_each_header_value_is_checked_against_an_independent_value(self):
        generator = set_source.set_generator(DEC)
        for label, header in {
                'another builder': dict(builder=dict(path='tools/other', sha256='c' * 64)),
                'another builder digest': dict(builder=dict(path='tools/unit-builder', sha256='d' * 64)),
                'another generator': dict(root_identity=dict(executed_sha256='0' * 64, dist_tree=TREE,
                                                             source_hash=set_source.lineage(DEC).source_hash)),
                'another source': dict(root_identity=dict(executed_sha256=generator['executed_sha256'],
                                                          source_hash='0' * 64, dist_tree=TREE)),
                'another tree': dict(root_identity=dict(executed_sha256=generator['executed_sha256'],
                                                        source_hash=set_source.lineage(DEC).source_hash,
                                                        dist_tree='0' * 64)),
                'another seed domain': dict(seed_domain='other-domain'),
                'another address range': dict(address_stop=5009),
                'another seed base': dict(battle_seed_base=901),
                'no root identity': dict(root_identity=None),
        }.items():
            blob, plan, _ = _bank(**header)
            with self.subTest(label=label), self.assertRaises(runner.DeclaredEvaluationError):
                self.slice(blob, plan)
        blob, plan, _ = _bank()
        with self.assertRaises(runner.DeclaredEvaluationError):   # the plan's own generator must be the pin's
            self.slice(blob, dict(plan, generator_executed_sha256='0' * 64))
        with self.assertRaises(runner.DeclaredEvaluationError):   # the header's tree must be the rule set's
            self.slice(blob, plan, tree='0' * 64)

    def test_every_start_is_the_registered_start_of_its_cluster(self):
        _, _, document = _bank()
        for label, change in {'a skipped offset': lambda s: s[2].update(offset=3),
                              'a seed off the base': lambda s: s[1].update(seed=s[1]['seed'] + 1),
                              'a bool seed': lambda s: s[0].update(seed=True),
                              'a missing seat': lambda s: s[0]['teams'].pop('p2'),
                              'an empty team': lambda s: s[0]['teams'].update(p1=''),
                              'an extra field': lambda s: s[0].update(note=1),
                              'a missing start': lambda s: s.pop()}.items():
            starts = json.loads(json.dumps(document['starts']))
            change(starts)
            blob, plan, _ = _bank(starts=starts)
            with self.subTest(label=label), self.assertRaises(runner.DeclaredEvaluationError):
                self.slice(blob, plan)

    def test_the_plan_block_and_panel_range_are_exact(self):
        blob, plan, _ = _bank()
        for label, changed in {'a bool cluster start': dict(plan, cluster_start=True),
                               'three teams per cluster': dict(plan, teams_per_cluster=3),
                               'another seat rule': dict(plan, seat_rule='other'),
                               'a short address range': dict(plan, constructor_address_stop=5007),
                               'a missing key': {k: v for k, v in plan.items() if k != 'seed_domain'}}.items():
            with self.subTest(label=label), self.assertRaises(runner.DeclaredEvaluationError):
                self.slice(blob, changed)
        for start, stop in ((99, 102), (100, 105), (102, 102), (True, 102)):
            with self.subTest(range=(start, stop)), self.assertRaisesRegex(runner.DeclaredEvaluationError,
                                                                           'not inside the bank'):
                self.slice(blob, plan, start=start, stop=stop)

    def test_a_repeated_member_or_non_finite_number_is_refused(self):
        blob, plan, _ = _bank()
        for label, data in (('a repeated member', blob[:-1] + b', "seed_domain": "x"}'),
                            ('a non-finite number', blob[:-1] + b', "extra": NaN}')):
            with self.subTest(label=label), self.assertRaises(runner.DeclaredEvaluationError):
                self.slice(data, dict(plan, bank_sha256=hashlib.sha256(data).hexdigest()))


class TableReuseTests(_Checkouts):
    """Tables compiled in one world are never reused in another, even with equal encoder masks."""

    def test_mask_equal_world_different_tables_are_compiled_fresh(self):
        world_a, world_b = self.world('a'), self.world('b')
        contract_a, contract_b = self.contract('a'), self.contract('b')
        self.assertEqual(contract_a.encoder_masks(), contract_b.encoder_masks())   # the trap's precondition
        self.assertNotEqual(world_a.identity, world_b.identity)
        compile_tables = mock.Mock(side_effect=lambda world, contract: object())
        cache = runner._TableCache(compile_tables)
        first, second = cache.tables(world_a, contract_a), cache.tables(world_b, contract_b)
        self.assertIsNot(first.device, second.device)
        self.assertEqual(compile_tables.call_count, 2)
        self.assertIs(cache.tables(world_a, contract_a), first)
        self.assertEqual(compile_tables.call_count, 2)

    def test_reuse_needs_every_binding_and_the_masks(self):
        world = self.world('a')
        contract = self.contract('a')
        compile_tables = mock.Mock(side_effect=lambda world, contract: object())
        cache = runner._TableCache(compile_tables)
        base = cache.tables(world, contract)
        self.assertIs(cache.tables(world, self.contract('a', checkpoint_sha256='3' * 64)), base)   # masks equal
        self.assertIsNot(cache.tables(world, self.contract('a', self_moves=False)), base)
        calls = compile_tables.call_count
        for key, value in world.identity.items():
            changed = 'f' * 64 if isinstance(value, str) and len(value) == 64 else {'changed': True}
            with self.subTest(binding=key):
                other = NS(identity=dict(world.identity, **{key: changed}))
                self.assertIsNot(cache.tables(other, contract), base)
                calls += 1
                self.assertEqual(compile_tables.call_count, calls)

    def test_tables_of_another_world_are_refused_before_the_batch(self):
        from gpu_engine import v2_engine_evaluation_device as device
        world_a, world_b = self.world('a'), self.world('b')
        contract = self.contract('a')
        cache = runner._TableCache(lambda world, contract: object())
        foreign = cache.tables(world_b, self.contract('b'))
        own = cache.tables(world_a, contract)
        canon = runner._canon(world_a.identity)
        rival = runner._Side(canon, 'choose', None, None, None, None, None)
        with mock.patch.object(device, 'make_batch', side_effect=AssertionError('batched')):
            for label, tables, side_contract in (('another world', foreign, contract),
                                                 ('other masks', own, self.contract('a', self_moves=False))):
                candidate = runner._Side(canon, None, 'params', 'config', side_contract, tables, None)
                with self.subTest(label=label), \
                        self.assertRaisesRegex(runner.DeclaredEvaluationError, "do not carry their side's world"):
                    runner._declared_batch(world_a, candidate, rival, max_requests=9)


class MixedPairTests(_Checkouts):
    """make_batch runs only once both sides are verified to carry the match's world."""

    def sides(self, world_label, contract_label=None):
        world = self.world(world_label)
        contract = self.contract(contract_label or world_label)
        tables = runner._TableCache(lambda world, contract: NS(belief=object())).tables(world, contract)
        return world, runner._Side(runner._canon(world.identity), 'choose-' + world_label, 'params', 'config', contract,
                                   tables, None)

    def test_two_worlds_in_one_batch_are_refused(self):
        from gpu_engine import v2_engine_evaluation_device as device
        world_a, candidate = self.sides('a')
        world_b, anchor_b = self.sides('b')
        max_damage_b = runner._Side(runner._canon(world_b.identity), 'max', None, None, None, None, None)
        with mock.patch.object(device, 'make_batch', side_effect=AssertionError('batched')):
            for label, world, first, second in (('an anchor of another world', world_a, candidate, anchor_b),
                                                ('max damage of another world', world_a, candidate, max_damage_b),
                                                ('a candidate of another world', world_b, candidate, anchor_b)):
                with self.subTest(label=label), \
                        self.assertRaisesRegex(runner.DeclaredEvaluationError, 'mixed pair is refused'):
                    runner._declared_batch(world, first, second, max_requests=9)

    def test_one_world_is_batched_with_each_sides_tables(self):
        from gpu_engine import v2_engine_evaluation_device as device
        world, candidate = self.sides('a')
        world = NS(identity=world.identity, engine='engine')
        anchor = runner._Side(candidate.world, 'anchor', 'p', 'config', candidate.contract,
                              runner._TableCache(lambda w, c: 'anchor-tables').tables(world, candidate.contract), None)
        max_damage = runner._Side(candidate.world, 'max', None, None, None, None, None)
        with mock.patch.object(device, 'make_batch', return_value='execute') as make_batch:
            self.assertEqual(runner._declared_batch(world, candidate, anchor, max_requests=9), 'execute')
            make_batch.assert_called_with('engine', candidate.tables.device, 'config', 'anchor', max_requests=9,
                                          opponent_tables='anchor-tables')
            runner._declared_batch(world, candidate, max_damage, max_requests=9)
            make_batch.assert_called_with('engine', candidate.tables.device, 'config', 'max', max_requests=9,
                                          opponent_tables=None)

    def test_max_damage_is_built_on_the_declared_vocabulary_and_dex(self):
        from gpu_engine import v2_engine_eval_max_damage as max_damage
        world = self.world('a')
        with mock.patch.object(max_damage, 'compile_tables', return_value='tables') as compile_tables, \
                mock.patch.object(max_damage, 'opponent', return_value='choose') as opponent:
            side = runner._max_damage_side(world)
        compile_tables.assert_called_once_with(world.metadata['vocabulary'], world.dex)
        opponent.assert_called_once_with('tables', world.engine.struggle)
        self.assertEqual((side.world, side.choose, side.tables), (runner._canon(world.identity), 'choose', None))


class PlanAdmissionTests(unittest.TestCase):
    """One roster match of a verified plan: in the roster, a unique panel, and that panel's opponent."""

    def test_a_roster_match_gives_its_panel_cap_scorer_and_bank(self):
        plan = _loaded()
        panel, cap, block, bank = runner._plan_match(plan, 'P-MAX', 3000, None)
        self.assertEqual((panel['id'], cap, block, bank), ('P-MAX', CAP, BLOCK, _plan()['bank_e']))
        panel, *_ = runner._plan_match(plan, 'P-ANCHOR', 6000, 5000)
        self.assertEqual((panel['cluster_start'], panel['cluster_stop']), (100, 104))

    def test_anything_off_the_roster_is_refused(self):
        plan = _loaded()
        for label, args, message in (
                ('an unknown panel', (plan, 'P-OTHER', 3000, None), 'not on the panel schedule'),
                ('a milestone off the step', (plan, 'P-MAX', 3500, None), 'not on the panel schedule'),
                ('a milestone before the panel', (plan, 'P-ANCHOR', 5000, 5000), 'not on the panel schedule'),
                ('a milestone after the panel', (plan, 'P-MAX', 11000, None), 'not on the panel schedule'),
                ('a bool milestone', (plan, 'P-MAX', True, None), 'str panel and an int milestone'),
                ('an anchor against max damage', (plan, 'P-MAX', 3000, 2000), 'registered opponent'),
                ('max damage on an anchor panel', (plan, 'P-ANCHOR', 6000, None), 'registered opponent'),
                ('a wrong-age anchor', (plan, 'P-ANCHOR', 7000, 4000), 'registered opponent'),
                ('a same-age anchor', (plan, 'P-ANCHOR', 6000, 6000), 'registered opponent'),
                ('a later anchor', (plan, 'P-ANCHOR', 6000, 7000), 'registered opponent'),
                ('a bool cap', (_loaded(max_requests=True), 'P-MAX', 3000, None), 'request cap'),
                ('a zero cap', (_loaded(max_requests=0), 'P-MAX', 3000, None), 'request cap')):
            with self.subTest(label=label), self.assertRaisesRegex(runner.DeclaredEvaluationError, message):
                runner._plan_match(*args)
        from pokezero import evaluation_plan
        with self.assertRaises(evaluation_plan.EvaluationPlanError):
            runner._plan_match(_plan(), 'P-MAX', 3000, None)   # a plain document is not a plan handle

    def test_a_panel_record_whose_named_field_disagrees_with_its_value_is_refused(self):
        from pokezero.evaluation_plan import InEnginePanel
        plan = _loaded()
        runner._plan_match(plan, 'P-MAX', 3000, None)   # seals the panel record class as it is
        for field in runner._PANEL_FIELDS:
            with self.subTest(field=field), \
                    mock.patch.object(InEnginePanel, field, property(lambda self: 'other')):
                with self.assertRaises(ValueError):
                    runner._plan_match(plan, 'P-MAX', 3000, None)


class _Counted(unittest.TestCase):
    """evaluate_declared, the PRODUCTION entry, on real files: the registered plan (a NON-EMPTY model-binding block),
    the run declaration, the run's committed state, the registered bank and the match folder. Stood in: the milestone
    dispatch reader (it returns this request), the run declaration reader, the VOID check, the model-config parser
    (V5ModelConfig.from_metadata) and the device play (_play_declared returns the receipt a correct play gives)."""

    def setUp(self):
        from dataclasses import asdict
        from pokezero import v5_run
        registered = _registered(REV)
        registered.start()
        self.addCleanup(registered.stop)
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.dir = Path(temp.name).resolve()
        self.run = self.dir / 'run'
        self.run.mkdir()
        blob, self.plan_bank, _ = _bank(builder=TEAM_BUILDER)
        (self.dir / 'bank.json').write_bytes(blob)
        self.model_meta = dict(MODEL_META)
        self.set_plan()
        self.snapshot = v5_run.Snapshot(iteration=2, checkpoint='c2.pt', checkpoint_sha256='1' * 64,
                                        archive='a2.npz', archive_sha256='2' * 64, model_sha256=_model_sha())
        (self.run / 'state.json').write_text(json.dumps(dict(snapshots=[asdict(self.snapshot)])))
        self.config = dict(schema=runner._DECLARED_CONFIG_SCHEMA, constructor_metadata={}, runtime={},
                           bank=dict(path=str(self.dir / 'bank.json'), sha256=self.plan_bank['bank_sha256']))
        self.match = self.dir / 'match'
        self.receipt_changes = {}

    def set_plan(self, **overrides):
        self.plan_bytes = _plan_bytes(bank_e=self.plan_bank, **overrides)
        self.plan_sha = hashlib.sha256(self.plan_bytes).hexdigest()
        declaration = _declaration(REV)
        declaration.update(run_id='unit-run', evaluation={'protocol_sha256': self.plan_sha, 'interval_games': 1000})
        self.declaration = declaration

    def request(self):
        from pokezero import v5_run
        return _request(self.run, 3000, self.snapshot, v5_run._sha(self.declaration), protocol=self.plan_sha)

    def play(self, match, request, expected, identity, attempt, batch_size, progress, start):
        games = _games(match.cells, first=match.first)
        receipt = dict(schema=runner._DECLARED_RECEIPT_SCHEMA, identity=identity,
                       attempt=dict(number=attempt.number, owner=attempt.owner), declared_games=request.declared_games,
                       candidate=match.sides[0], opponent=match.sides[1], world=runner._expected_world(expected),
                       max_requests=match.cap, clusters=[match.first, match.first + len(match.bank)],
                       scorer=match.block, games=games, result=runner._score(games, match.cells, match.first,
                                                                              match.cap, match.block),
                       wall_seconds=1.0)
        receipt.update(self.receipt_changes)
        return receipt

    def stand_ins(self):
        """The substituted readers (see the class docstring), as one context."""
        import contextlib
        from pokezero import v5_deferred_evaluation as deferred
        from pokezero.v5_model import V5ModelConfig
        stack = contextlib.ExitStack()
        stack.enter_context(mock.patch.object(deferred, 'read_owned_milestone', return_value=self.request()))
        stack.enter_context(mock.patch.object(deferred, 'read_evaluation_declaration', return_value=self.declaration))
        stack.enter_context(mock.patch.object(deferred, 'require_live_milestone', return_value=None))
        stack.enter_context(mock.patch.object(V5ModelConfig, 'from_metadata',
                                              side_effect=lambda meta: NS(metadata=lambda: dict(self.model_meta))))
        stack.enter_context(mock.patch.object(runner, '_play_declared', side_effect=self.play))
        return stack

    def inputs(self, *, plan_bytes=None, plan_sha=None, batch_size=4):
        return dict(expectations=_expectations(), plan_bytes=self.plan_bytes if plan_bytes is None else plan_bytes,
                    plan_sha256=self.plan_sha if plan_sha is None else plan_sha, panel_id='P-MAX',
                    bank_sha256=self.plan_bank['bank_sha256'], source_sha='c' * 40, batch_size=batch_size)

    def refs(self):
        return NS(sha256='a' * 64), NS(sha256='c' * 64, document=lambda: self.config)

    def evaluate(self, *, plan_bytes=None, plan_sha=None, owner='job-1', batch_size=4):
        with self.stand_ins():
            return runner.evaluate_declared(*self.refs(), self.match, owner=owner, pod_uid=UID,
                                            **self.inputs(plan_bytes=plan_bytes, plan_sha=plan_sha,
                                                          batch_size=batch_size))

    def attempt_path(self, number=1):
        return self.match / f'attempt-{number:04d}'


class InspectionTests(_Counted):
    """inspect_declared through the real match folder, with the same stand-ins as the counted entry tests: every status,
    a missing match, unreadable evidence, a live writer, delayed exit and terminal records; inspection writes nothing,
    and a released match's receipt is exactly scored_attempt's."""

    def inspect(self, **inputs):
        with self.stand_ins():
            return runner.inspect_declared(*self.refs(), self.match, **self.inputs(**inputs))

    def entry(self):
        with self.stand_ins():
            entry = runner._declared_entry(*self.refs(), self.match, expected=runner._expected(_expectations()),
                                           opponent=None, bindings=None,
                                           **{k: v for k, v in self.inputs().items() if k != 'expectations'})
            return entry, entry.admit()

    def tree(self):
        """Every path under the test folder with its kind, mode and bytes (a link's target, not followed)."""
        found = {}
        for root, folders, files in os.walk(self.dir):
            for name in folders + files:
                path = Path(root) / name
                content = (os.readlink(path) if path.is_symlink() else None if path.is_dir() else path.read_bytes())
                found[str(path)] = (path.is_dir(), path.lstat().st_mode, content)
        return found

    def inspected(self, status, **inputs):
        """Inspect, asserting the status and that inspection changed nothing under the test folder."""
        before = self.tree()
        state = self.inspect(**inputs)
        self.assertEqual(self.tree(), before)
        self.assertEqual(state.status, status, state.reason)
        return state

    def opened(self):
        entry, _ = self.entry()
        return runner.open_attempt(self.match, entry.identity, owner='job-1', pod_uid=UID)

    def hold_lock(self):
        """Hold the match lock exclusively, as the writing paths will (v2_distributed.acquire_output_lock)."""
        import fcntl
        self.match.mkdir(exist_ok=True)
        fd = os.open(self.match / '.resume.lock', os.O_RDWR | os.O_CREAT, 0o644)
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        self.addCleanup(os.close, fd)
        return fd

    def test_a_missing_match_is_untouched_and_nothing_is_created(self):
        state = self.inspected('untouched')
        self.assertFalse(self.match.exists())
        self.assertEqual((state.attempts, state.attempt, state.receipt, state.evidence), (0, None, None, ()))
        self.evaluate()   # the digest inspection reconstructs is the one the match's admission records
        admission = json.loads((self.attempt_path() / 'admission.json').read_bytes())
        self.assertEqual(state.admitted_sha256, admission['admitted_sha256'])

    def test_a_released_match_returns_scored_attempts_receipt_and_its_evidence(self):
        from pokezero import v2_gate_refusal
        self.evaluate()
        _exit(self.attempt_path(), 'job-1', 0)
        state = self.inspected('released')
        entry, match = self.entry()
        scored = runner.scored_attempt(self.match, entry.identity, admitted_sha256=match.sha256,
                                       **entry.expected_match(match))
        self.assertEqual((state.receipt, state.attempt, state.attempts, state.reason), (scored, 1, 1, None))
        path = self.attempt_path()
        self.assertEqual(state.evidence, tuple(
            (str(path / name), hashlib.sha256((path / name).read_bytes()).hexdigest())
            for name in ('receipt.json', runner._TERMINAL, 'admission.json', v2_gate_refusal.EXIT_RECORD)))

    def test_a_delayed_exit_record_is_complete_unreleased_until_it_is_written(self):
        self.evaluate()
        state = self.inspected('complete_unreleased')
        self.assertIn('exit', state.reason)
        self.hold_lock()   # the supervisor may still be writing it
        self.assertEqual(self.inspect().status, 'in_progress')

    def test_a_missing_admission_record_is_complete_unreleased(self):
        self.evaluate()
        _exit(self.attempt_path(), 'job-1', 0)
        (self.attempt_path() / 'admission.json').unlink()
        self.assertIn('admission', self.inspected('complete_unreleased').reason)

    def test_an_open_attempt_is_in_progress_only_with_a_live_writer(self):
        attempt = self.opened()
        state = self.inspected('interrupted_unclassified')
        self.assertEqual(state.evidence, ((str(attempt.path / 'start.json'),
                                           hashlib.sha256((attempt.path / 'start.json').read_bytes()).hexdigest()),))
        fd = self.hold_lock()
        self.assertEqual(self.inspected('in_progress').attempt, None)   # nothing is interpreted under a writer
        import fcntl
        fcntl.flock(fd, fcntl.LOCK_UN)   # the writer is gone; its lock file stays
        self.inspected('interrupted_unclassified')

    def test_a_delayed_terminal_record_is_not_a_decision(self):
        attempt = self.opened()
        runner._write_once(attempt.path / 'receipt.json', dict(staged=True))   # staged, decision not yet committed
        self.inspected('interrupted_unclassified')
        self.hold_lock()
        self.inspected('in_progress')

    def test_a_held_lock_on_a_folder_with_no_attempt_is_in_progress(self):
        self.hold_lock()
        self.inspected('in_progress')

    def test_an_eligible_interruption_is_interrupted_eligible(self):
        self.opened()
        runner.classify_interruption(self.match, 1, _pod())
        state = self.inspected('interrupted_eligible')
        self.assertEqual([Path(p).name for p, _ in state.evidence],
                         ['start.json', runner._TERMINAL, runner._EVIDENCE_FILE])

    def test_a_failed_attempt_is_failed(self):
        self.receipt_changes = dict(declared_games=6000)
        with self.assertRaises(runner.DeclaredEvaluationError):
            self.evaluate()
        state = self.inspected('failed')
        self.assertIn('failure.json', [Path(p).name for p, _ in state.evidence])

    def test_a_quarantined_match_is_quarantined(self):
        self.evaluate()
        runner._write_once(self.match / runner._QUARANTINE, dict(schema=runner._ATTEMPT_SCHEMA, reason='a unit reason',
                                                                 attempts=['attempt-0001']))
        state = self.inspected('quarantined')
        self.assertEqual((state.reason, Path(state.evidence[0][0]).name), ('a unit reason', runner._QUARANTINE))

    def test_a_quarantine_record_that_is_not_one_is_unavailable(self):
        self.evaluate()
        for label, record in (('an empty record', {}), ('no reason', dict(schema=runner._ATTEMPT_SCHEMA, reason='',
                                                                            attempts=['attempt-0001'])),
                              ('another schema', dict(schema='other', reason='r', attempts=['attempt-0001'])),
                              ('an attempt of no match', dict(schema=runner._ATTEMPT_SCHEMA, reason='r',
                                                              attempts=['attempt-0009'])),
                              ('no attempt', dict(schema=runner._ATTEMPT_SCHEMA, reason='r', attempts=[]))):
            with self.subTest(label=label):
                path = self.match / runner._QUARANTINE
                if path.exists():
                    path.unlink()
                runner._write_once(path, record)
                self.unavailable('quarantine record')

    def unavailable(self, message):
        """Inspect, asserting EvidenceUnavailable and that inspection changed nothing under the test folder."""
        before = self.tree()
        with self.assertRaisesRegex(runner.EvidenceUnavailable, message):
            self.inspect()
        self.assertEqual(self.tree(), before)

    def test_a_published_match_whose_start_record_is_removed_is_unavailable(self):
        self.evaluate()
        _exit(self.attempt_path(), 'job-1', 0)
        self.assertEqual(self.inspect().status, 'released')
        (self.attempt_path() / 'start.json').unlink()
        self.unavailable('start record is missing')

    def test_malformed_chain_records_are_unavailable(self):
        for label, name, text in (('a start record that is not JSON', 'start.json', '{'),
                                  ('a terminal decision that is not JSON', runner._TERMINAL, 'not json'),
                                  ('a terminal decision of another shape', runner._TERMINAL, '{"decision": "complete"}'),
                                  ('an admission record that is not JSON', 'admission.json', '[1,'),
                                  ('an exit record that is not JSON', 'rank-exit.json', '{'),
                                  ('a receipt that is not JSON', 'receipt.json', '{')):
            with self.subTest(label=label):
                self.setUp()
                self.evaluate()
                _exit(self.attempt_path(), 'job-1', 0)
                path = self.attempt_path() / name
                path.chmod(0o644)
                path.write_text(text)
                if name == 'receipt.json':   # keep the decision naming its staging, so only the parse can fail
                    terminal = self.attempt_path() / runner._TERMINAL
                    decision = json.loads(terminal.read_bytes())
                    terminal.chmod(0o644)
                    terminal.write_text(json.dumps(dict(decision, staged_sha256=hashlib.sha256(
                        text.encode()).hexdigest())))
                self.unavailable('missing, unreadable or malformed')

    def test_a_complete_decision_whose_receipt_is_missing_is_unavailable(self):
        self.evaluate()
        _exit(self.attempt_path(), 'job-1', 0)
        (self.attempt_path() / 'receipt.json').unlink()
        self.unavailable('staged record is missing')
        entry, match = self.entry()   # the writing path refuses it without quarantining
        with self.assertRaisesRegex(runner.DeclaredEvaluationError, 'staged record is missing'):
            runner.scored_attempt(self.match, entry.identity, admitted_sha256=match.sha256,
                                  **entry.expected_match(match))
        self.assertFalse((self.match / runner._QUARANTINE).exists())

    def test_lost_attempt_records_are_unavailable(self):
        self.receipt_changes = dict(declared_games=6000)
        with self.assertRaises(runner.DeclaredEvaluationError):
            self.evaluate()   # a failed attempt leaves its refusal entry
        import shutil
        shutil.rmtree(self.attempt_path())
        self.unavailable('no attempt')

    def test_a_writer_holding_the_lock_before_its_start_record_is_in_progress(self):
        self.hold_lock()
        (self.match / 'attempt-0001').mkdir()   # created, its start record not yet written
        state = self.inspected('in_progress')
        self.assertEqual((state.attempts, state.evidence), (0, ()))

    def test_a_writer_holding_the_lock_over_a_released_match_is_in_progress(self):
        self.evaluate()
        _exit(self.attempt_path(), 'job-1', 0)
        self.hold_lock()
        self.inspected('in_progress')

    def test_a_void_arriving_during_verification_is_not_released(self):
        from pokezero import v5_deferred_evaluation as deferred
        self.evaluate()
        _exit(self.attempt_path(), 'job-1', 0)
        calls = []

        def live(request, **kwargs):   # live at admission, VOID by the final recheck
            calls.append(request.declared_games)
            if len(calls) > 1:
                raise deferred.VoidEvaluation(dict(declared_games=request.declared_games))

        before = self.tree()
        with self.stand_ins(), mock.patch.object(deferred, 'require_live_milestone', side_effect=live):
            with self.assertRaises(deferred.VoidEvaluation):
                runner.inspect_declared(*self.refs(), self.match, **self.inputs())
        self.assertEqual(len(calls), 2)
        self.assertEqual(self.tree(), before)

    def test_a_snapshot_changing_during_verification_is_not_released(self):
        from dataclasses import asdict, replace
        self.evaluate()
        _exit(self.attempt_path(), 'job-1', 0)
        real = runner._classify

        def classify(*args):   # the committed state changes after the folder is read, before the final recheck
            state = real(*args)
            (self.run / 'state.json').write_text(json.dumps(dict(snapshots=[asdict(replace(
                self.snapshot, archive_sha256='9' * 64))])))
            return state

        with mock.patch.object(runner, '_classify', side_effect=classify):
            with self.assertRaises(runner.DeclaredEvaluationError):
                self.inspect()

    # ---- missing, unreadable or malformed records hold; well-formed records that positively disagree contradict ----

    def released(self):
        self.evaluate()
        _exit(self.attempt_path(), 'job-1', 0)
        self.assertEqual(self.inspect().status, 'released')
        return self.attempt_path()

    def replace(self, path, document):
        """Overwrite a create-once record with ``document`` (a str is written as is, anything else as JSON)."""
        path = Path(path)
        if path.exists():
            path.chmod(0o644)
        path.write_text(document if type(document) is str else json.dumps(document))

    def test_a_match_whose_lookup_fails_is_unavailable(self):
        self.match = self.dir / ('m' * 300)   # the lookup itself fails (the name is too long), so absence is unknown
        self.unavailable('cannot be looked up')

    def test_attempts_that_cannot_be_listed_are_unavailable(self):
        self.released()
        real = Path.iterdir

        def iterdir(path):
            if path == self.match:
                raise PermissionError(13, 'Permission denied')
            return real(path)

        with mock.patch.object(Path, 'iterdir', iterdir):
            self.unavailable('cannot be read')

    def test_misnumbered_attempts_are_unavailable(self):
        for label, name in (('a gap', 'attempt-0003'), ('another name', 'attempt-x')):
            with self.subTest(label=label):
                self.setUp()
                self.released()
                (self.match / name).mkdir()
                self.unavailable('numbered consecutively')

    def test_a_match_lock_that_cannot_be_opened_is_unavailable(self):
        self.released()
        (self.match / '.resume.lock').unlink()   # the evaluation's own lock file, replaced by a link to nothing
        (self.match / '.resume.lock').symlink_to(self.match / 'nowhere')
        self.unavailable('lock cannot be opened')

    def test_a_quarantine_record_that_is_not_json_is_unavailable(self):
        self.released()
        self.replace(self.match / runner._QUARANTINE, '{')
        self.unavailable('missing, unreadable or malformed')

    def test_readmission_records_with_no_attempt_are_unavailable(self):
        self.match.mkdir()
        (self.match / 'readmissions').mkdir()
        self.unavailable('no attempt')

    def test_a_refusals_path_that_is_not_a_folder_is_unavailable(self):
        self.match.mkdir()
        (self.match / 'refusals').write_text('x')
        self.unavailable('refusals cannot be listed')

    def test_start_records_of_the_wrong_shape_or_attempt_are_unavailable(self):
        for label, change in (('another shape', lambda start: dict(start, extra=1)),
                              ('another attempt number', lambda start: dict(start, attempt=2)),
                              ('an owner that is not a run name', lambda start: dict(start, owner='a b'))):
            with self.subTest(label=label):
                self.setUp()
                path = self.released() / 'start.json'
                self.replace(path, change(json.loads(path.read_bytes())))
                self.unavailable('start record is malformed')

    def test_a_missing_terminal_decision_with_an_exit_is_unavailable(self):
        path = self.released()
        (path / runner._TERMINAL).unlink()
        self.unavailable('no terminal decision is recorded')
        entry, match = self.entry()   # the writing path refuses it without quarantining
        with self.assertRaisesRegex(runner.DeclaredEvaluationError, 'no terminal decision is recorded'):
            runner.scored_attempt(self.match, entry.identity, admitted_sha256=match.sha256,
                                  **entry.expected_match(match))
        self.assertFalse((self.match / runner._QUARANTINE).exists())

    def test_a_missing_earlier_interruption_decision_is_unavailable(self):
        first = self.opened()
        runner.classify_interruption(self.match, 1, _pod())
        self.opened()
        (first.path / runner._TERMINAL).unlink()
        self.unavailable('no committed interruption')

    def test_a_terminal_decision_naming_another_attempt_is_unavailable(self):
        path = self.released() / runner._TERMINAL
        self.replace(path, dict(json.loads(path.read_bytes()), attempt=2))
        self.unavailable('terminal decision is malformed')

    def test_a_receipt_of_the_wrong_shape_is_unavailable(self):
        path = self.released()
        text = json.dumps(dict(shape='other'))
        self.replace(path / 'receipt.json', text)
        decision = json.loads((path / runner._TERMINAL).read_bytes())
        self.replace(path / runner._TERMINAL, dict(decision, staged_sha256=hashlib.sha256(text.encode()).hexdigest()))
        self.unavailable('receipt is not of the shape')

    def test_an_admission_record_of_the_wrong_shape_is_unavailable(self):
        for label, record in (('an empty record', {}), ('another schema', 'schema'), ('a digest that is not one', 'x')):
            with self.subTest(label=label):
                self.setUp()
                path = self.released() / 'admission.json'
                good = json.loads(path.read_bytes())
                if record == 'schema':
                    record = dict(good, schema='other')
                elif record == 'x':
                    record = dict(good, admitted_sha256='x')
                self.replace(path, record)
                self.unavailable('admission record is not of the shape')

    def test_an_exit_record_of_a_shape_its_supervisor_never_writes_is_unavailable(self):
        for label, change in (('two ranks', dict(world_size=2, codes={'0': 0, '1': 0})),
                              ('a rank code that is not the exit', dict(codes={'0': 3})),
                              ('another deadline code', dict(codes={'0': 0, 'deadline': 1}))):
            with self.subTest(label=label):
                self.setUp()
                path = self.released() / 'rank-exit.json'
                self.replace(path, dict(json.loads(path.read_bytes()), **change))
                self.unavailable('exit record is not of the shape')

    def test_retained_interruption_evidence_that_is_missing_or_not_a_pod_record_is_unavailable(self):
        for label in ('missing', 'not JSON', 'not a pod record'):
            with self.subTest(label=label):
                self.setUp()
                attempt = self.opened()
                runner.classify_interruption(self.match, 1, _pod())
                evidence = attempt.path / runner._EVIDENCE_FILE
                if label == 'missing':
                    evidence.unlink()
                else:
                    text = '{' if label == 'not JSON' else json.dumps(dict(metadata={}, status={}))
                    self.replace(evidence, text)
                    decision = json.loads((attempt.path / runner._TERMINAL).read_bytes())
                    self.replace(attempt.path / runner._TERMINAL, dict(
                        decision, evidence_sha256=hashlib.sha256(text.encode()).hexdigest()))
                self.unavailable('missing, unreadable or malformed')

    def test_demonstrated_mismatches_stay_contradicted(self):
        def other_identity(path):
            start = json.loads((path / 'start.json').read_bytes())
            self.replace(path / 'start.json', dict(start, identity=dict(start['identity'], panel='P-OTHER')))

        def other_owner(path):
            self.replace(path / 'rank-exit.json', dict(json.loads((path / 'rank-exit.json').read_bytes()),
                                                       attempt='job-9'))

        def failed_exit(path):
            self.replace(path / 'rank-exit.json', dict(json.loads((path / 'rank-exit.json').read_bytes()),
                                                       codes={'0': 3}, coordinator_exit=3))

        def deadline_exit(path):
            self.replace(path / 'rank-exit.json', dict(json.loads((path / 'rank-exit.json').read_bytes()),
                                                       codes={'0': 0, 'deadline': 124}))

        def later_attempt(path):
            later = self.match / 'attempt-0002'
            later.mkdir()
            runner._write_once(later / 'start.json', dict(json.loads((path / 'start.json').read_bytes()), attempt=2))

        for label, change, reason in (('another match identity', other_identity, 'different evaluator'),
                                      ('an exit naming another owner', other_owner, 'another owner'),
                                      ('complete with a failed exit', failed_exit, 'exited with code 3'),
                                      ('complete with a deadline outcome', deadline_exit, 'release evidence'),
                                      ('complete, then another attempt', later_attempt, 'later attempt exists')):
            with self.subTest(label=label):
                self.setUp()
                change(self.released())
                self.assertIn(reason, self.inspected('contradicted').reason)
                self.assertFalse((self.match / runner._QUARANTINE).exists())

    def test_retained_evidence_of_another_digest_is_contradicted(self):
        attempt = self.opened()
        runner.classify_interruption(self.match, 1, _pod())
        self.replace(attempt.path / runner._EVIDENCE_FILE, _pod(exit_code=143))
        self.assertIn('retained evidence of that digest', self.inspected('contradicted').reason)

    def test_retained_evidence_that_no_longer_establishes_the_interruption_is_contradicted(self):
        attempt = self.opened()
        runner.classify_interruption(self.match, 1, _pod())
        text = json.dumps(_pod(uid='00000000-0000-0000-0000-000000000000'))
        self.replace(attempt.path / runner._EVIDENCE_FILE, text)
        decision = json.loads((attempt.path / runner._TERMINAL).read_bytes())
        self.replace(attempt.path / runner._TERMINAL, dict(decision,
                                                           evidence_sha256=hashlib.sha256(text.encode()).hexdigest()))
        self.inspected('contradicted')

    # ---- record structure and kinds: damaged evidence holds, well-formed disagreement contradicts ----

    def test_a_start_identity_not_of_a_match_identitys_structure_is_unavailable(self):
        def nested(identity):
            return dict(identity, expectations={})

        for label, change in (('an empty identity', lambda identity: {}),
                              ('a nested expectations block of another shape', nested),
                              ('a batch size of another type', lambda identity: dict(identity, batch_size='4')),
                              ('a digest field that is not a digest', lambda identity: dict(identity,
                                                                                            config_sha256='x'))):
            with self.subTest(label=label):
                self.setUp()
                path = self.released() / 'start.json'
                start = json.loads(path.read_bytes())
                self.replace(path, dict(start, identity=change(start['identity'])))
                self.unavailable("identity is not of a match identity's structure")
                entry, match = self.entry()   # the writing path refuses it without quarantining
                with self.assertRaises(runner.DeclaredEvaluationError):
                    runner.scored_attempt(self.match, entry.identity, admitted_sha256=match.sha256,
                                          **entry.expected_match(match))
                self.assertFalse((self.match / runner._QUARANTINE).exists())

    def test_a_null_or_mistyped_value_in_a_start_identity_is_unavailable(self):
        def opponent(identity):
            return dict(identity, opponent_dispatch_sha256='x')

        for label, change in (('a mandatory digest null', lambda identity: dict(identity, config_sha256=None)),
                              ('a batch size null', lambda identity: dict(identity, batch_size=None)),
                              ('nested expectations null', lambda identity: dict(identity, expectations=None)),
                              ('a nested expectation null',
                               lambda identity: dict(identity, expectations=dict(identity['expectations'],
                                                                                 ruleset=None))),
                              ('bindings null', lambda identity: dict(identity, bindings=None)),
                              ('an opponent digest that is not a digest', opponent)):
            with self.subTest(label=label):
                self.setUp()
                path = self.released() / 'start.json'
                start = json.loads(path.read_bytes())
                self.replace(path, dict(start, identity=change(start['identity'])))
                self.unavailable("identity is not of a match identity's structure")

    def test_a_well_formed_opponent_digest_naming_another_dispatch_is_contradicted(self):
        path = self.released() / 'start.json'
        start = json.loads(path.read_bytes())
        self.replace(path, dict(start, identity=dict(start['identity'], opponent_dispatch_sha256='e' * 64)))
        self.assertIn('different evaluator', self.inspected('contradicted').reason)

    def test_an_explicit_null_in_a_pod_record_is_unavailable(self):
        def edit(change):
            def apply(pod):
                change(pod)
                return pod
            return apply

        for label, change in (
                ('conditions null', edit(lambda pod: pod['status'].update(conditions=None))),
                ('terminated null', edit(lambda pod: pod['status']['containerStatuses'][0]['state'].update(
                    terminated=None))),
                ('exit code null', edit(lambda pod: pod['status']['containerStatuses'][0]['state'][
                    'terminated'].update(exitCode=None))),
                ('container reason null', edit(lambda pod: pod['status']['containerStatuses'][0]['state'][
                    'terminated'].update(reason=None))),
                ('pod reason null without a disruption condition',
                 edit(lambda pod: pod['status'].update(conditions=[], reason=None)))):
            with self.subTest(label=label):
                self.setUp()
                self.interrupted_with(change(_pod()))
                self.unavailable('not a pod record')

    def test_omitted_termination_information_still_classifies(self):
        self.interrupted_with(_pod(exit_code=None, reason=None))   # no terminated key at all
        self.inspected('interrupted_eligible')

    def staged(self, **changes):
        path = self.released()
        receipt = json.loads((path / 'receipt.json').read_bytes())
        for key, value in changes.items():
            receipt[key] = value(receipt[key]) if callable(value) else value
        text = json.dumps(receipt)
        self.replace(path / 'receipt.json', text)
        decision = json.loads((path / runner._TERMINAL).read_bytes())
        self.replace(path / runner._TERMINAL, dict(decision, staged_sha256=hashlib.sha256(text.encode()).hexdigest()))

    def test_an_identity_bearing_receipt_object_of_another_structure_is_unavailable(self):
        for label, changes in (('candidate empty', dict(candidate={})), ('opponent empty', dict(opponent={})),
                               ('world empty', dict(world={})), ('identity empty', dict(identity={})),
                               ('candidate missing a field', dict(candidate=lambda c: {
                                   k: v for k, v in c.items() if k != 'model_sha256'})),
                               ('world binding null', dict(world=lambda w: dict(w, dex_sha256=None)))):
            with self.subTest(label=label):
                self.setUp()
                self.staged(**changes)
                self.unavailable('is not of the expected structure')

    def test_a_fully_formed_alternative_candidate_snapshot_is_contradicted(self):
        self.staged(candidate=lambda c: dict(c, archive_sha256='0' * 64))
        self.assertIn('candidate', self.inspected('contradicted').reason)

    def test_inspection_looks_again_when_a_lock_appears_after_its_lookup(self):
        self.opened()
        self.hold_lock()   # a writer took the lock between the lookup and the first fingerprint
        real = runner._writer_lock
        calls = []

        def lookup(match_dir):
            calls.append(match_dir)
            return (False, None) if len(calls) == 1 else real(match_dir)

        with mock.patch.object(runner, '_writer_lock', side_effect=lookup):
            self.assertEqual(self.inspect().status, 'in_progress')
        self.assertEqual(len(calls), 2)

    def test_a_start_time_that_is_not_a_finite_number_is_unavailable(self):
        for value in ('x', True, None):
            with self.subTest(value=value):
                self.setUp()
                path = self.released() / 'start.json'
                self.replace(path, dict(json.loads(path.read_bytes()), started_unix=value))
                self.unavailable('start record is malformed')

    def test_a_folder_named_like_a_record_is_unavailable(self):
        for name in ('failure.json', runner._TERMINAL, 'admission.json', 'rank-exit.json', 'deadline.json',
                     runner._EVIDENCE_FILE, 'receipt.json'):
            with self.subTest(name=name):
                self.setUp()
                path = self.released() / name
                if path.exists():
                    path.unlink()
                path.mkdir()   # beside an otherwise valid released attempt
                self.unavailable('is not a regular file')
        with self.subTest(name='quarantine.json'):
            self.setUp()
            self.released()
            (self.match / runner._QUARANTINE).mkdir()
            self.unavailable('is not a regular file')

    def test_two_regular_staged_outcomes_stay_contradicted(self):
        path = self.released()
        runner._write_once(path / 'failure.json', dict(late=True))
        self.inspected('contradicted')

    def interrupted_with(self, record):
        """An attempt interrupted on _pod(), its retained record then replaced by ``record`` with its digest bound in
        the decision (so only the record's own content is judged)."""
        attempt = self.opened()
        runner.classify_interruption(self.match, 1, _pod())
        text = json.dumps(record)
        self.replace(attempt.path / runner._EVIDENCE_FILE, text)
        decision = json.loads((attempt.path / runner._TERMINAL).read_bytes())
        self.replace(attempt.path / runner._TERMINAL, dict(decision, evidence_sha256=hashlib.sha256(
            text.encode()).hexdigest()))
        return attempt

    def test_a_pod_record_with_a_missing_or_mistyped_required_field_is_unavailable(self):
        def without_phase(pod):
            del pod['status']['phase']
            return pod

        def edit(path, value):
            def change(pod):
                node = pod
                for key in path[:-1]:
                    node = node[key]
                node[path[-1]] = value
                return pod
            return change

        for label, change in (('no phase', without_phase),
                              ('a UID that is not one', edit(('metadata', 'uid'), 'not-a-uid')),
                              ('conditions that are not a list', edit(('status', 'conditions'), {})),
                              ('a disruption reason that is not a str',
                               lambda pod: (pod['status']['conditions'][0].update(reason=7), pod)[1]),
                              ('a bool exit code', lambda pod: (pod['status']['containerStatuses'][0]['state'][
                                  'terminated'].update(exitCode=True), pod)[1]),
                              ('a state that is not an object',
                               lambda pod: (pod['status']['containerStatuses'][0].update(state=[]), pod)[1])):
            with self.subTest(label=label):
                self.setUp()
                self.interrupted_with(change(_pod()))
                self.unavailable('not a pod record')

    def test_a_well_formed_pod_record_of_another_phase_stays_contradicted(self):
        self.interrupted_with(_pod(phase='Running'))
        self.inspected('contradicted')

    def test_a_receipt_with_malformed_nested_evidence_is_unavailable(self):
        for label, change in (('candidate null', dict(candidate=None)), ('an attempt that is not an object',
                                                                         dict(attempt=[1, 'job-1'])),
                              ('clusters of another shape', dict(clusters=[100])),
                              ('a wall time that is not a number', dict(wall_seconds='x'))):
            with self.subTest(label=label):
                self.setUp()
                path = self.released()
                text = json.dumps(dict(json.loads((path / 'receipt.json').read_bytes()), **change))
                self.replace(path / 'receipt.json', text)
                decision = json.loads((path / runner._TERMINAL).read_bytes())
                self.replace(path / runner._TERMINAL, dict(decision, staged_sha256=hashlib.sha256(
                    text.encode()).hexdigest()))
                self.unavailable('receipt is not of the shape')

    def test_wall_seconds_is_not_compared(self):
        path = self.released()
        text = json.dumps(dict(json.loads((path / 'receipt.json').read_bytes()), wall_seconds=12345.0))
        self.replace(path / 'receipt.json', text)
        decision = json.loads((path / runner._TERMINAL).read_bytes())
        self.replace(path / runner._TERMINAL, dict(decision, staged_sha256=hashlib.sha256(text.encode()).hexdigest()))
        self.assertEqual(self.inspected('released').receipt['wall_seconds'], 12345.0)

    def test_an_exit_record_gone_during_its_read_is_unavailable(self):
        from pokezero import v2_gate_refusal
        self.released()
        with mock.patch.object(v2_gate_refusal, 'read_exit_record', return_value=None):
            self.unavailable('disappeared while it was read')

    def test_a_folder_the_fingerprint_cannot_list_is_unavailable(self):
        self.released()
        real = os.scandir

        def scandir(path='.'):
            if Path(path) == self.attempt_path():
                raise PermissionError(13, 'Permission denied')
            return real(path)

        with mock.patch.object(os, 'scandir', scandir):
            self.unavailable('cannot be read')

    def test_a_deadline_sidecar_is_diagnostic_only(self):
        path = self.released()
        runner._write_once(path / 'deadline.json', dict(expired=True, anything='else'))
        self.inspected('released')   # rank-exit.json is authoritative; the sidecar changes no status

    # ---- the match lock (held for the life of an attempt) ----

    def test_an_evaluation_waits_for_the_match_lock_and_refuses_when_it_stays_held(self):
        from gpu_engine import v2_distributed
        self.hold_lock()
        with mock.patch.object(v2_distributed, 'OUTPUT_LOCK_WAIT', 0.2):
            with self.assertRaises(v2_distributed.OutputLockRefused):
                self.evaluate()
        self.assertEqual(sorted(p.name for p in self.match.iterdir()), ['.resume.lock'])   # no attempt opened

    def test_an_interruption_is_classified_only_while_the_lock_is_free(self):
        from gpu_engine import v2_distributed
        attempt = self.opened()
        self.hold_lock()
        with self.assertRaises(v2_distributed.OutputLockRefused):
            runner.classify_interruption(self.match, 1, _pod())
        self.assertFalse((attempt.path / runner._TERMINAL).exists())

    def test_an_evaluation_releases_the_match_lock_when_it_ends(self):
        import fcntl
        self.evaluate()
        fd = os.open(self.match / '.resume.lock', os.O_RDWR)
        self.addCleanup(os.close, fd)
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)   # free again: no error

    def test_inspection_applies_the_law_prior_guard(self):
        with mock.patch.object(runner, '_refuse_law_prior_override',
                               side_effect=runner.DeclaredEvaluationError('a law prior override is held')):
            with self.assertRaisesRegex(runner.DeclaredEvaluationError, 'law prior override'):
                self.inspect()

    def test_contradicting_evidence_is_reported_and_never_quarantined_by_inspection(self):
        attempt = self.opened()
        runner.classify_interruption(self.match, 1, _pod())
        runner._write_once(attempt.path / 'receipt.json', dict(late=True))   # a late outcome after an interruption
        state = self.inspected('contradicted')
        self.assertIn('contradicts its decision', state.reason)
        self.assertFalse((self.match / runner._QUARANTINE).exists())

    def test_release_evidence_that_is_not_the_expected_matchs_is_contradicted(self):
        self.evaluate()
        _exit(self.attempt_path(), 'job-1', 0)
        admission = self.attempt_path() / 'admission.json'
        record = json.loads(admission.read_bytes())
        admission.chmod(0o644)
        admission.write_text(json.dumps(dict(record, admitted_sha256='0' * 64)))
        self.assertIn('admission', self.inspected('contradicted').reason)

    def test_a_receipt_of_another_milestone_is_contradicted(self):
        self.evaluate()
        _exit(self.attempt_path(), 'job-1', 0)
        receipt = self.attempt_path() / 'receipt.json'
        terminal = self.attempt_path() / runner._TERMINAL
        changed = (json.dumps(dict(json.loads(receipt.read_bytes()), declared_games=6000), sort_keys=True) + '\n')
        for path, text in ((receipt, changed), (terminal, json.dumps(dict(
                json.loads(terminal.read_bytes()), staged_sha256=hashlib.sha256(changed.encode()).hexdigest())))):
            path.chmod(0o644)
            path.write_text(text)
        self.assertIn('declared_games', self.inspected('contradicted').reason)

    def test_unreadable_evidence_is_unavailable(self):
        with self.subTest('no registered output folder'):
            self.match = self.dir / 'absent' / 'match'
            with self.assertRaisesRegex(runner.EvidenceUnavailable, 'not a readable folder'):
                self.inspect()
            self.assertFalse((self.dir / 'absent').exists())
        with self.subTest('the output folder is a file'):
            (self.dir / 'plain').write_text('x')
            self.match = self.dir / 'plain' / 'match'
            with self.assertRaises(runner.EvidenceUnavailable):
                self.inspect()
        with self.subTest('the match is a file'):
            self.match = self.dir / 'match-file'
            self.match.write_text('x')
            with self.assertRaisesRegex(runner.EvidenceUnavailable, 'not a folder'):
                self.inspect()
        with self.subTest('a record that cannot be read'):
            self.match = self.dir / 'match'
            self.evaluate()
            receipt = self.attempt_path() / 'receipt.json'
            receipt.unlink()
            receipt.mkdir()   # the staged receipt is now a folder: not a regular file
            with self.assertRaisesRegex(runner.EvidenceUnavailable, 'not a regular file'):
                self.inspect()

    def test_a_folder_that_changes_while_it_is_read_is_unavailable(self):
        self.opened()
        real = runner._classify
        changes = []

        def writing(match_dir, *args):
            state = real(match_dir, *args)
            if len(changes) < self.limit:   # a writer adds a file while the folder is read
                changes.append(match_dir / f'note-{len(changes)}')
                changes[-1].write_text('x')
            return state

        self.limit = 3
        with mock.patch.object(runner, '_classify', side_effect=writing):
            with self.assertRaisesRegex(runner.EvidenceUnavailable, 'changed while it was read'):
                self.inspect()
        self.limit = 4   # it settles on the next reading
        with mock.patch.object(runner, '_classify', side_effect=writing):
            self.assertEqual(self.inspect().status, 'interrupted_unclassified')

    def test_inspection_admits_the_match_as_evaluation_does(self):
        with self.assertRaisesRegex(runner.DeclaredEvaluationError, 'not the registered plan'):
            self.inspect(plan_sha='0' * 64)
        self.assertFalse(self.match.exists())

    def test_a_match_state_holds_only_consistent_values(self):
        for values in (('released', 1, 'a' * 64), ('untouched', 0, 'a' * 64, None, None, (), 'a reason'),
                       ('done', 0, 'a' * 64), ('failed', 1, 'a' * 64, 1, None, (), None)):
            with self.subTest(values=values), self.assertRaises(runner.DeclaredEvaluationError):
                runner._match_state(*values)
        state = runner._match_state('untouched', 0, 'a' * 64)
        self.assertEqual(tuple(state), ('untouched', 0, 'a' * 64, None, None, (), None))


class EntryVerificationTests(_Counted):
    """The entry verifies the plan itself and compares its digest with the execution registration's."""

    def test_the_registered_plan_is_verified_admitted_and_played(self):
        receipt = self.evaluate()
        self.assertEqual((receipt['declared_games'], receipt['clusters']), (3000, [100, 102]))
        admission = json.loads((self.attempt_path() / 'admission.json').read_bytes())
        self.assertTrue(runner._hex(admission['admitted_sha256']))

    def test_a_plan_of_another_digest_or_a_handle_is_refused(self):
        from pokezero import evaluation_plan
        with self.assertRaisesRegex(runner.DeclaredEvaluationError, 'not the registered plan'):
            self.evaluate(plan_sha='0' * 64)
        with self.assertRaisesRegex(runner.DeclaredEvaluationError, 'the plan is its bytes'):
            self.evaluate(plan_bytes=_loaded())
        other = _plan_bytes(bank_e=self.plan_bank, max_requests=CAP + 1)
        self.match = self.dir / 'match-other'   # each admission failure stops its own match for a person
        with self.assertRaises(evaluation_plan.EvaluationPlanError):   # not the plan the request binds
            self.evaluate(plan_bytes=other, plan_sha=hashlib.sha256(other).hexdigest())


class ModelCommitmentTests(_Counted):
    """Correction 6: the verified plan's model commitments constrain the evaluated model (production entry)."""

    def other_snapshot_model(self):
        from dataclasses import asdict, replace
        self.snapshot = replace(self.snapshot, model_sha256='0' * 64)
        (self.run / 'state.json').write_text(json.dumps(dict(snapshots=[asdict(self.snapshot)])))

    def test_the_plan_model_must_be_the_declared_and_committed_model(self):
        for label, change, message in (
                ('the plan commits another model', lambda: self.set_plan(model_bindings=_bindings(model_sha256='0' * 64)),
                 'model_bindings.model_sha256'),
                ('the plan leaves the model open', lambda: self.set_plan(model_bindings=_bindings(model_sha256=None)),
                 'does not commit model_bindings.model_sha256'),
                ('the plan commits another token vocabulary',
                 lambda: self.set_plan(model_bindings=_bindings(category_vocabulary_sha256='0' * 64)),
                 'category_vocabulary_sha256'),
                ('the declaration is another model', lambda: self.model_meta.update(other=True),
                 'run declaration has model_sha256'),
                ('the committed snapshot is another model', self.other_snapshot_model, 'candidate snapshot')):
            with self.subTest(label=label):
                self.setUp()
                change()
                with self.assertRaisesRegex(runner.DeclaredEvaluationError, message):
                    self.evaluate()
                self.assertEqual(json.loads((self.attempt_path() / runner._TERMINAL).read_bytes())['decision'],
                                 'failed')


class CachedReceiptTests(_Counted):
    """Corrections 1 and 3 on the production entry: a cached score is read only for the expected milestone and world,
    with exact types, and only with its release evidence (the admission digest and a successful supervisor exit);
    any failure on that path is recorded under readmissions/."""

    def release(self, code=0):
        _exit(self.attempt_path(), 'job-1', code)

    def test_a_released_cached_receipt_is_returned_without_another_attempt(self):
        first = self.evaluate()
        self.release()
        self.assertEqual(self.evaluate(owner='job-2'), first)
        self.assertEqual(sorted(p.name for p in self.match.iterdir()), ['.resume.lock', 'attempt-0001'])

    def test_a_complete_attempt_is_not_released_without_its_evidence(self):
        for label, prepare, message in (
                ('no supervisor exit', lambda: None, 'no successful exit'),
                ('a failed supervisor exit', lambda: self.release(3), 'stops for investigation'),
                ('no admission record', lambda: (self.release(), (self.attempt_path() / 'admission.json').unlink()),
                 'admission record'),
                ('another admission digest', lambda: (self.release(), self.rewrite_admission('0' * 64)),
                 'admission record')):
            with self.subTest(label=label):
                self.setUp()
                self.evaluate()
                prepare()
                with self.assertRaisesRegex(runner.DeclaredEvaluationError, message):
                    self.evaluate(owner='job-2')
                self.assertTrue(any((self.match / 'readmissions').iterdir()))

    def rewrite_admission(self, digest):
        path = self.attempt_path() / 'admission.json'
        record = json.loads(path.read_bytes())
        path.chmod(0o644)
        path.write_text(json.dumps(dict(record, admitted_sha256=digest)))

    def committed(self, **changes):
        """A committed complete attempt whose receipt carries ``changes``, with its admission digest and a successful
        exit: everything a release needs except a receipt of the expected match."""
        self.evaluate()
        expected = json.loads((self.attempt_path() / 'receipt.json').read_bytes())
        admission = json.loads((self.attempt_path() / 'admission.json').read_bytes())
        identity = json.loads((self.attempt_path() / 'start.json').read_bytes())['identity']
        match = self.dir / 'match-2'
        attempt = runner.open_attempt(match, identity, owner='job-1', pod_uid=UID)
        runner.record_admission(attempt, admission['admitted_sha256'])
        runner.finish_attempt(attempt, dict(expected, **changes))
        _exit(attempt.path, 'job-1', 0)
        self.match = match
        return expected

    def test_a_cached_receipt_of_another_milestone_or_world_is_refused(self):
        for label, changes in (('another milestone', dict(declared_games=6000)), ('an empty world', dict(world={})),
                               ('another world binding', 'world'), ('another candidate snapshot', 'candidate')):
            with self.subTest(label=label):
                self.setUp()
                if label == 'another world binding':
                    expected = runner._plain(runner._expected_world(runner._expected(_expectations())))
                    changes = dict(world=dict(expected, dex_sha256='0' * 64))
                elif label == 'another candidate snapshot':
                    changes = dict(candidate=dict(json.loads(json.dumps(
                        __import__('dataclasses').asdict(self.snapshot))), archive_sha256='0' * 64))
                self.committed(**changes)
                with self.assertRaisesRegex(runner.DeclaredEvaluationError, 'not a receipt of this expected match'):
                    self.evaluate(owner='job-2')
                self.assertTrue(any((self.match / 'readmissions').iterdir()))

    def test_a_bool_where_the_identity_has_an_int_is_refused(self):
        self.evaluate(batch_size=1)
        self.release()
        start = self.attempt_path() / 'start.json'
        record = json.loads(start.read_bytes())
        record['identity']['batch_size'] = True
        start.chmod(0o644)
        start.write_text(json.dumps(record))
        with self.assertRaisesRegex(runner.DeclaredEvaluationError, "identity is not of a match identity's structure"):
            self.evaluate(owner='job-2', batch_size=1)

    def test_the_fresh_path_checks_its_receipt_against_the_expected_match(self):
        for label, changes in (('another milestone', dict(declared_games=6000)), ('an empty world', dict(world={}))):
            with self.subTest(label=label):
                self.setUp()
                self.receipt_changes = changes
                with self.assertRaisesRegex(runner.DeclaredEvaluationError, 'not the expected match'):
                    self.evaluate()
                self.assertEqual(json.loads((self.attempt_path() / runner._TERMINAL).read_bytes())['decision'],
                                 'failed')

    def test_a_quarantined_match_is_recorded_on_the_cache_path(self):
        self.evaluate()
        self.release()
        runner._write_once(self.match / runner._QUARANTINE, dict(reason='unit'))
        with self.assertRaisesRegex(runner.DeclaredEvaluationError, 'quarantined'):
            self.evaluate(owner='job-2')
        self.assertTrue(any((self.match / 'readmissions').iterdir()))


class LawPriorTests(unittest.TestCase):
    def test_a_registered_law_prior_for_the_runs_source_is_refused_before_any_load(self):
        from gpu_engine import engine_device_belief
        source_hash = set_source.lineage(DEC).source_hash
        with mock.patch.dict(engine_device_belief._LAW_PRIORS, {source_hash: object()}):
            with self.assertRaisesRegex(runner.DeclaredEvaluationError, 'law-prior override'):
                runner._refuse_law_prior_override(source_hash)
            from pokezero import v5_deferred_evaluation as deferred
            with mock.patch.object(deferred, 'read_owned_milestone', side_effect=AssertionError('read')), \
                    _registered(REV), self.assertRaisesRegex(runner.DeclaredEvaluationError, 'law-prior override'):
                runner.evaluate_declared(NS(sha256='a' * 64), NS(sha256='a' * 64), '/unused',
                                         expectations=_expectations(), **PLAN_ARGS, source_sha='c' * 40,
                                         batch_size=1, owner='unit')
        with mock.patch.dict(engine_device_belief._LAW_PRIORS, {'0' * 64: object()}):
            runner._refuse_law_prior_override(source_hash)   # another source's synthetic prior is not this run's


def _rows(clusters=2, seed=100):
    return [dict(offset=k, seed=seed + k, teams=dict(p1='a', p2='b')) for k in range(clusters)]


def _games(cells, first=10, winner=0, requests=3):
    return [dict(cluster=first + c.offset, seat=c.seat, status='COMPLETE', winner=winner, seed=c.seed,
                 requests=requests) for c in cells]


class TerminalEvidenceTests(unittest.TestCase):
    """Each terminal is checked against its scheduled cell before anything is scored."""

    def setUp(self):
        self.cells = runner.schedule(_rows())

    def test_valid_terminals_score(self):
        games = _games(self.cells)
        games[1] = dict(games[1], status='CAPPED', winner=None, requests=CAP)
        result = runner._score(games, self.cells, 10, CAP, BLOCK)
        self.assertEqual((result['games'], result['caps'], result['clusters'], result['total']), (4, 1, 2, 4))

    def test_terminals_that_are_not_their_cells_are_refused(self):
        good = _games(self.cells)
        for label, change in {'another seed': dict(seed=999), 'another seat': dict(seat=1),
                              'another cluster': dict(cluster=11), 'a bool seed': dict(seed=True),
                              'a bool request count': dict(requests=True), 'no requests': dict(requests=0),
                              'requests over the cap': dict(requests=CAP + 1),
                              'a cap below the cap': dict(status='CAPPED', winner=None, requests=CAP - 1),
                              'a cap with a winner': dict(status='CAPPED', winner=0, requests=CAP)}.items():
            games = [dict(good[0], **change)] + good[1:]
            with self.subTest(label=label), self.assertRaises(ValueError):
                runner._score(games, self.cells, 10, CAP, BLOCK)
        for label, games in (('a missing terminal', good[:-1]), ('an extra terminal', good + good[:1]),
                             ('an extra field', [dict(good[0], note=1)] + good[1:]),
                             ('a refused game', [dict(good[0], status='REFUSED')] + good[1:])):
            with self.subTest(label=label), self.assertRaises(ValueError):
                runner._score(games, self.cells, 10, CAP, BLOCK)
        for cap in (True, 0, 2.5):
            with self.subTest(cap=cap), self.assertRaises(ValueError):
                runner._score(good, self.cells, 10, cap, BLOCK)


def _snapshot(iteration, digit):
    from pokezero.v5_run import Snapshot
    return Snapshot(iteration=iteration, checkpoint=f'c{iteration}', checkpoint_sha256=digit * 64,
                    archive=f'a{iteration}.npz', archive_sha256=digit * 63 + '0', model_sha256='7' * 64)


class FinalRecheckTests(unittest.TestCase):
    """Both snapshots are re-read from the committed state and both milestones rechecked live, right before a result
    is published or returned."""

    def setUp(self):
        from dataclasses import asdict
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.run = Path(temp.name).resolve()
        self.snaps = [_snapshot(-1, '1'), _snapshot(0, '2'), _snapshot(1, '3')]
        self.write([asdict(x) for x in self.snaps])
        self.request = NS(run_directory=self.run, snapshot=self.snaps[2], declared_games=2000)
        self.anchor = NS(run_directory=self.run, snapshot=self.snaps[1], declared_games=1000)

    def write(self, payloads):
        (self.run / 'state.json').write_text(json.dumps(dict(snapshots=payloads)))

    def test_the_committed_snapshot_is_the_requests(self):
        from dataclasses import asdict
        self.assertEqual(runner._committed_snapshot(self.request), asdict(self.snaps[2]))

    def test_a_snapshot_that_is_not_exactly_one_committed_one_is_refused(self):
        from dataclasses import asdict
        good = [asdict(x) for x in self.snaps]
        for label, payloads in (('absent', good[:2]), ('twice', good + good[2:]),
                                ('another archive', good[:2] + [dict(good[2], archive_sha256='9' * 64)]),
                                ('a bool iteration', good[:2] + [dict(good[2], iteration=True)]),
                                ('an extra field', good[:2] + [dict(good[2], note=1)])):
            self.write(payloads)
            with self.subTest(label=label), self.assertRaises(runner.DeclaredEvaluationError):
                runner._committed_snapshot(self.request)
        self.write(good)
        with self.assertRaises(runner.DeclaredEvaluationError):
            runner._committed_snapshot(NS(run_directory=self.run, snapshot=asdict(self.snaps[2]), declared_games=1))

    def test_both_sides_are_rechecked_live(self):
        from dataclasses import asdict
        from pokezero import v5_deferred_evaluation as deferred
        with mock.patch.object(deferred, 'require_live_milestone') as live:
            candidate, opponent = runner._recheck_sides(self.request, self.anchor)
        self.assertEqual([c.args[0] for c in live.call_args_list], [self.request, self.anchor])
        self.assertEqual((candidate, opponent['snapshot'], opponent['declared_games']),
                         (asdict(self.snaps[2]), asdict(self.snaps[1]), 1000))
        with mock.patch.object(deferred, 'require_live_milestone', side_effect=ValueError('void')):
            with self.assertRaisesRegex(ValueError, 'void'):
                runner._recheck_sides(self.request, None)

    def test_a_readmission_failure_is_recorded_without_an_attempt(self):
        match = self.run / 'match'
        match.mkdir()
        runner._record_readmission_failure(match, runner.DeclaredEvaluationError('not a receipt of this match'))
        (record,) = (match / 'readmissions').iterdir()
        body = json.loads(record.read_bytes())
        self.assertEqual((body['kind'], body['error']), ('readmission-failed', 'DeclaredEvaluationError'))
        self.assertEqual(sorted(p.name for p in match.iterdir()), ['readmissions'])

    def test_the_engine_source_is_an_exact_commit(self):
        for bad in (None, 'c' * 39, b'c' * 40, 'C' * 40):
            with self.subTest(source=bad), _registered(REV), \
                    self.assertRaisesRegex(runner.DeclaredEvaluationError, '40-hex commit'):
                runner.evaluate_declared(NS(sha256='a' * 64), NS(sha256='a' * 64), self.run / 'm',
                                         expectations=_expectations(), **PLAN_ARGS, source_sha=bad, batch_size=1,
                                         owner='unit')


def _container(name='worker', exit_code=137, reason='Error'):
    terminated = {} if exit_code is None and reason is None else dict(exitCode=exit_code, reason=reason)
    return dict(name=name, state=dict(terminated=terminated) if terminated else {})


def _pod(uid=UID, phase='Failed', disruption='PreemptionByScheduler', exit_code=137, reason='Error', containers=None):
    """A raw pod record as ``kubectl get pod -o json`` returns it (the parts the classifier reads); one container,
    the evaluator's ('worker', the launcher's container name), unless ``containers`` says otherwise."""
    conditions = [] if disruption is None else [dict(type='DisruptionTarget', status='True', reason=disruption)]
    statuses = [_container(exit_code=exit_code, reason=reason)] if containers is None else containers
    return dict(metadata=dict(uid=uid, name='unit-pod'),
                status=dict(phase=phase, conditions=conditions, containerStatuses=statuses))


def _exit(attempt_path, owner, code):
    """The supervisor's raw exit record for one attempt, in v2_gate_refusal's shape (as supervise writes it)."""
    from pokezero import v2_gate_refusal
    runner._write_once(Path(attempt_path) / v2_gate_refusal.EXIT_RECORD,
                       dict(attempt=owner, world_size=1, codes={'0': code}, coordinator_exit=code, wall_seconds=1.0))


class AttemptTests(unittest.TestCase):
    """Numbered attempts created once, each ended by ONE create-once terminal decision contested by the finalizer and
    the interruption classifier; the chain revalidated at consumption; contradictions quarantine the match."""

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.match = Path(temp.name).resolve() / 'match'
        self.identity = dict(dispatch_sha256='a' * 64, config='unit', batch_size=1)
        self.cells = runner.schedule(_rows())
        self.world = dict(ruleset_sha256='1' * 64)

    def open(self, owner='job-1', uid=UID):
        return runner.open_attempt(self.match, self.identity, owner=owner, pod_uid=uid)

    def receipt(self, opened, games=None, **overrides):
        games = _games(self.cells) if games is None else games
        result = runner._score(games, self.cells, 10, CAP, BLOCK) if len(games) == len(self.cells) else {}
        receipt = dict(schema=runner._DECLARED_RECEIPT_SCHEMA, identity=self.identity,
                       attempt=dict(number=opened.number, owner=opened.owner), clusters=[10, 12], scorer=BLOCK,
                       games=games, result=result, max_requests=CAP,
                       declared_games=3000, candidate=dict(path='unit'), opponent=dict(kind='max_damage'),
                       world=self.world, wall_seconds=1.0)
        receipt.update(overrides)
        return receipt

    def expected(self, **overrides):
        values = dict(declared_games=3000, world=self.world, sides=(dict(path='unit'), dict(kind='max_damage')),
                      cells=self.cells, first_cluster=10, cap=CAP, block=BLOCK)
        values.update(overrides)
        return values

    def scored(self, identity=None, match=None, **overrides):
        """The completed receipt as the chain and receipt checks read it (release evidence is tested apart)."""
        got = runner._completed_receipt(match or self.match, self.identity if identity is None else identity,
                                        **self.expected(**overrides))
        return None if got is None else got[3]

    def test_a_complete_attempt_is_immutable_scored_and_never_rerun(self):
        attempt = self.open()
        self.assertEqual((attempt.number, attempt.path.name), (1, 'attempt-0001'))
        start = json.loads((attempt.path / 'start.json').read_bytes())
        self.assertEqual((start['owner'], start['pod_uid']), ('job-1', UID))
        self.assertIsNone(self.scored())
        runner.record_admission(attempt, 'f' * 64)
        runner.finish_attempt(attempt, self.receipt(attempt))
        decision = json.loads((attempt.path / runner._TERMINAL).read_bytes())
        self.assertEqual(decision['decision'], 'complete')
        for name in ('receipt.json', runner._TERMINAL, 'start.json', 'admission.json'):
            self.assertEqual(stat.S_IMODE(os.stat(attempt.path / name).st_mode), 0o444)
        self.assertEqual(self.scored()['attempt'], dict(number=1, owner='job-1'))
        with self.assertRaisesRegex(runner.DeclaredEvaluationError, 'attempt 1 is complete'):
            self.open('job-2')

    def test_an_open_attempt_blocks_the_next_until_its_interruption_is_committed(self):
        self.open()
        for owner in ('job-1', 'job-2'):
            with self.subTest(owner=owner), self.assertRaisesRegex(runner.DeclaredEvaluationError,
                                                                   'needs its committed eligible interruption'):
                self.open(owner)
        runner.classify_interruption(self.match, 1, _pod())
        second = self.open('job-2')
        self.assertEqual(second.number, 2)
        self.assertTrue((self.match / 'attempt-0001' / 'start.json').exists())   # kept, never merged

    def test_an_attempt_record_is_read_through_its_checked_slots(self):
        attempt = self.open()
        for field in runner._ATTEMPT_FIELDS:
            with self.subTest(field=field), \
                    mock.patch.object(runner.Attempt, field, property(lambda self: 'other')):
                with self.assertRaisesRegex(runner.DeclaredEvaluationError, 'does not read back'):
                    runner.finish_attempt(attempt, self.receipt(runner.Attempt(*tuple(attempt))))
        for label, values in (('a bool number', (attempt[0], attempt[1], True, 'job-1')),
                              ('another folder', (attempt[0], attempt[0] / 'attempt-0002', 1, 'job-1'))):
            with self.subTest(label=label), self.assertRaises(runner.DeclaredEvaluationError):
                runner.fail_attempt(tuple.__new__(runner.Attempt, values), ValueError('x'))
        self.assertEqual(sorted(p.name for p in attempt[1].iterdir()), ['start.json'])

    def test_two_apparent_holders_cannot_both_create_an_attempt(self):
        with mock.patch.object(runner, '_chain', return_value=[]):
            self.open('job-1')
            with self.assertRaises(FileExistsError):
                self.open('job-2')
        self.assertEqual(sorted(p.name for p in self.match.iterdir()), ['attempt-0001'])

    def test_interruption_first_then_the_finalizer_commits_nothing_and_the_match_is_quarantined(self):
        attempt = self.open()
        runner.classify_interruption(self.match, 1, _pod())
        with self.assertRaisesRegex(runner.DeclaredEvaluationError, 'already committed'):
            runner.finish_attempt(attempt, self.receipt(attempt))
        self.assertEqual(json.loads((attempt.path / runner._TERMINAL).read_bytes())['decision'], 'interrupted')
        with self.assertRaisesRegex(runner.DeclaredEvaluationError, 'quarantined'):
            self.scored()
        self.assertTrue((self.match / runner._QUARANTINE).exists())
        with self.assertRaisesRegex(runner.DeclaredEvaluationError, 'quarantined'):
            self.open('job-2')

    def test_finalizer_first_then_the_classifier_commits_nothing(self):
        attempt = self.open()
        runner.finish_attempt(attempt, self.receipt(attempt))
        with self.assertRaisesRegex(runner.DeclaredEvaluationError, 'outcome is staged'):
            runner.classify_interruption(self.match, 1, _pod())
        self.assertEqual(self.scored()['attempt']['number'], 1)

    def test_a_late_publication_after_the_successor_completed_quarantines_both(self):
        first = self.open()
        runner.classify_interruption(self.match, 1, _pod())
        second = self.open('job-2')
        runner.finish_attempt(second, self.receipt(second))
        self.assertEqual(self.scored()['attempt']['number'], 2)   # released
        with self.assertRaisesRegex(runner.DeclaredEvaluationError, 'already committed'):
            runner.finish_attempt(first, self.receipt(first, _games(self.cells, winner=1)))   # the stale writer
        with self.assertRaisesRegex(runner.DeclaredEvaluationError, 'quarantined'):
            self.scored()   # revalidated at consumption: neither score is admissible
        record = json.loads((self.match / runner._QUARANTINE).read_bytes())
        self.assertEqual(record['attempts'], ['attempt-0001', 'attempt-0002'])
        self.assertTrue((first.path / 'receipt.json').exists() and (second.path / 'receipt.json').exists())

    def test_only_a_pod_record_that_classifies_an_interruption_of_the_original_pod_is_accepted(self):
        for label, pod in {'another pod': _pod(uid='00000000-0000-0000-0000-000000000000'),
                           'NotReady only': _pod(phase='Running', disruption='NodeNotReady'),
                           'a clean exit': _pod(exit_code=0, reason='Completed'),
                           'an out-of-memory kill with an accepted disruption': _pod(reason='OOMKilled'),
                           'another exit code': _pod(exit_code=1),
                           'an unclassified disruption': _pod(disruption='OOMKilled'),
                           'no disruption': _pod(disruption=None),
                           'a bool exit code': _pod(exit_code=True),
                           'not a pod record': dict(status={}),
                           'two containers, the evaluator second and out of memory': _pod(containers=[
                               _container('sidecar'), _container(reason='OOMKilled')]),
                           'two containers, the evaluator first and out of memory': _pod(containers=[
                               _container(reason='OOMKilled'), _container('sidecar')]),
                           'two containers, both eligible': _pod(containers=[_container(), _container('sidecar')]),
                           'one container of another name': _pod(containers=[_container('sidecar')]),
                           'no container': _pod(containers=[]),
                           'no record': None}.items():
            with self.subTest(label=label):
                # a fresh match per case: each refusal stands on its own, never on an earlier case's decision
                match = self.match.parent / ('p-' + hashlib.sha256(label.encode()).hexdigest()[:12])
                opened = runner.open_attempt(match, self.identity, owner='job-1', pod_uid=UID)
                with self.assertRaisesRegex(runner.DeclaredEvaluationError, 'not eligible'):
                    runner.classify_interruption(match, 1, pod)
                self.assertFalse((opened.path / runner._TERMINAL).exists())
        attempt = self.open()
        runner.classify_interruption(self.match, 1, _pod(exit_code=None, reason=None))
        decision = json.loads((attempt.path / runner._TERMINAL).read_bytes())
        retained = attempt.path / runner._EVIDENCE_FILE
        self.assertEqual(decision['evidence_sha256'], hashlib.sha256(retained.read_bytes()).hexdigest())
        with self.assertRaisesRegex(runner.DeclaredEvaluationError, 'already committed'):
            runner.classify_interruption(self.match, 1, _pod())

    def test_a_recorded_exit_contradicts_an_interruption(self):
        # the supervisor recorded a clean exit for a process that committed nothing: the match stops for a person,
        # and no later classification opens another attempt
        attempt = self.open()
        _exit(attempt.path, 'job-1', 0)
        with self.assertRaisesRegex(runner.DeclaredEvaluationError, 'not eligible.*exited under its supervisor'):
            runner.classify_interruption(self.match, 1, _pod(exit_code=None, reason=None))
        with self.assertRaisesRegex(runner.DeclaredEvaluationError, 'no terminal decision is recorded; it stops'):
            self.open('job-2')

    def test_an_exit_recorded_after_an_interruption_quarantines(self):
        attempt = self.open()
        runner.classify_interruption(self.match, 1, _pod())
        _exit(attempt.path, 'job-1', 137)   # the process was in fact still under its supervisor
        with self.assertRaisesRegex(runner.DeclaredEvaluationError, 'quarantined'):
            self.open('job-2')

    def test_retained_evidence_must_be_the_decisions(self):
        for label, replacement in (('another pod', _pod(uid='00000000-0000-0000-0000-000000000000')),
                                   ('the same pod, still eligible, another record', _pod(exit_code=143))):
            with self.subTest(label=label):
                match = self.match.parent / ('e-' + label.replace(' ', '-').replace(',', ''))
                attempt = runner.open_attempt(match, self.identity, owner='job-1', pod_uid=UID)
                runner.classify_interruption(match, 1, _pod())
                retained = attempt.path / runner._EVIDENCE_FILE
                retained.chmod(0o644)
                retained.write_text(json.dumps(replacement))
                self.assertEqual(runner._interruption_findings(attempt.path, json.loads(
                    (attempt.path / 'start.json').read_bytes()), replacement) == [], label.startswith('the same'))
                with self.assertRaisesRegex(runner.DeclaredEvaluationError, 'no retained evidence of that digest'):
                    runner.open_attempt(match, self.identity, owner='job-2', pod_uid=UID)

    def test_a_decision_and_an_exit_that_disagree_stop_for_investigation(self):
        for label, finish, code in (('complete with a failed exit', True, 3), ('failed with a clean exit', False, 0)):
            with self.subTest(label=label):
                match = self.match.parent / ('x-' + label.replace(' ', '-'))
                attempt = runner.open_attempt(match, self.identity, owner='job-1', pod_uid=UID)
                if finish:
                    runner.finish_attempt(attempt, self.receipt(attempt))
                else:
                    runner.fail_attempt(attempt, ValueError('x'))
                _exit(attempt.path, 'job-1', code)
                with self.assertRaisesRegex(runner.DeclaredEvaluationError, 'stops for investigation'):
                    self.scored(match=match)

    def test_a_failed_attempt_stops_the_match_for_a_person(self):
        from pokezero import v2_gate_refusal
        attempt = self.open()
        runner.fail_attempt(attempt, ValueError('engine refused seed 5'))
        failure = json.loads((attempt.path / 'failure.json').read_bytes())
        self.assertEqual((failure['error'], failure['message']), ('ValueError', 'engine refused seed 5'))
        with self.assertRaisesRegex(runner.DeclaredEvaluationError, 'attempt 1 failed'):
            self.scored()
        with self.assertRaises(v2_gate_refusal.UnclearedRefusal):
            self.open('job-2')
        self.assertEqual(v2_gate_refusal.uncleared_entries(self.match), ['attempt-0001-failed.json'])

    def test_partial_and_contradictory_publications(self):
        # an unclassified predecessor
        first = self.open()
        later = self.match / 'attempt-0002'
        later.mkdir()
        with self.assertRaisesRegex(runner.DeclaredEvaluationError, 'start record'):
            self.scored()
        runner._write_once(later / 'start.json', json.loads((first.path / 'start.json').read_bytes()) | dict(attempt=2))
        with self.assertRaisesRegex(runner.DeclaredEvaluationError, 'no committed interruption'):
            self.scored()

    def test_a_complete_attempt_followed_by_another_quarantines(self):
        first = self.open()
        runner.finish_attempt(first, self.receipt(first))
        later = self.match / 'attempt-0002'
        later.mkdir()
        runner._write_once(later / 'start.json', json.loads((first.path / 'start.json').read_bytes()) | dict(attempt=2))
        with self.assertRaisesRegex(runner.DeclaredEvaluationError, 'quarantined'):
            self.scored()

    def test_a_decision_that_is_not_its_staging_quarantines(self):
        attempt = self.open()
        receipt = self.receipt(attempt)
        runner.finish_attempt(attempt, receipt)
        self.rewrite(attempt, dict(receipt, wall_seconds=2.0))
        with self.assertRaisesRegex(runner.DeclaredEvaluationError, 'quarantined'):
            self.scored()

    def test_a_start_record_is_exact(self):
        for owner, uid in (('', UID), ('job 1', UID), ('job-1', 'not-a-uid'), ('job-1', None), (None, UID)):
            with self.subTest(owner=owner, uid=uid), self.assertRaises(runner.DeclaredEvaluationError):
                self.open(owner, uid)
        self.assertFalse(self.match.exists() and any(self.match.iterdir()))

    def test_an_attempt_of_another_identity_is_refused(self):
        attempt = self.open()
        runner.finish_attempt(attempt, self.receipt(attempt))
        other = dict(self.identity, config='other')
        with self.assertRaisesRegex(runner.DeclaredEvaluationError, 'different evaluator or milestone'):
            self.scored(other)
        with self.assertRaisesRegex(runner.DeclaredEvaluationError, 'different evaluator or milestone'):
            runner.open_attempt(self.match, other, owner='job-2', pod_uid=UID)

    def rewrite(self, attempt, receipt):
        path = attempt.path / 'receipt.json'
        path.chmod(0o644)
        path.write_text(json.dumps(receipt))

    def test_a_receipt_must_rescore_from_its_terminals(self):
        attempt = self.open()
        receipt = self.receipt(attempt, result=dict(self.receipt(attempt)['result'], total=0))
        runner.finish_attempt(attempt, receipt)
        with self.assertRaisesRegex(runner.DeclaredEvaluationError, 'does not re-score'):
            self.scored()

    def test_a_receipt_is_readmitted_only_against_the_expected_match(self):
        two_games = _games(self.cells)[:2]
        for label, change, expected in (
                ('a two-game receipt for a two-cluster match', dict(games=two_games, clusters=[10, 11]), {}),
                ('another milestone', dict(declared_games=6000), {}),
                ('an empty world', dict(world={}), {}),
                ('a bool where an int is expected', dict(identity=dict(self.identity, batch_size=True)), {}),
                ('its own smaller cluster range', dict(clusters=[10, 11]), {}),
                ('another cap', dict(max_requests=CAP + 1), {}),
                ('a bool cap', {}, dict(cap=True)),
                ('another scorer', dict(scorer=dict(BLOCK, bootstrap_seed=8)), {}),
                ('another world', dict(world=dict(ruleset_sha256='2' * 64)), {}),
                ('no world', dict(world=None, _drop='world'), {}),
                ('no candidate snapshot', dict(_drop='candidate'), {}),
                ('another attempt owner', dict(attempt=dict(number=1, owner='job-9')), {}),
                ('an extra field', dict(note=1), {}),
                ('a longer expected schedule', {}, dict(cells=runner.schedule(_rows(3)))),
                ('another seed schedule', {}, dict(cells=runner.schedule(_rows(seed=200)))),
                ('another candidate snapshot', {}, dict(sides=(dict(path='other'), dict(kind='max_damage')))),
                ('another opponent', {}, dict(sides=(dict(path='unit'), dict(kind='run_milestone'))))):
            with self.subTest(label=label):
                match = self.match.parent / f'm-{abs(hash(label))}'
                attempt = runner.open_attempt(match, self.identity, owner='job-1', pod_uid=UID)
                change = dict(change)
                drop = change.pop('_drop', None)
                receipt = self.receipt(attempt, **change)
                if drop:
                    receipt.pop(drop)
                runner.finish_attempt(attempt, receipt)
                with self.assertRaises(ValueError):
                    self.scored(match=match, **expected)
        attempt = self.open()
        runner.finish_attempt(attempt, self.receipt(attempt))
        self.assertEqual(self.scored(sides=(dict(path='unit'), dict(kind='max_damage')))['attempt']['number'], 1)

    def test_the_supervisor_records_the_childs_raw_exit_in_its_own_attempt(self):
        import sys
        from pokezero import v2_gate_refusal
        child = ('import sys; from pathlib import Path; from gpu_engine import v2_engine_eval_runner as r; '
                 'r.open_attempt(Path(sys.argv[1]), {"dispatch_sha256": "a" * 64, "config": "unit"}, owner="job-1", '
                 'pod_uid=sys.argv[2]); sys.exit(int(sys.argv[3]))')
        for code in (0, 3):
            with self.subTest(code=code):
                match = self.match.parent / f'supervised-{code}'
                got = runner.supervise([sys.executable, '-c', child, str(match), UID, str(code)], match,
                                       owner='job-1', pod_uid=UID, env=dict(os.environ, PYTHONPATH=os.pathsep.join(
                                           [os.getcwd(), os.path.join(os.getcwd(), 'src')])))
                self.assertEqual(got, code)
                record = v2_gate_refusal.read_exit_record(match / 'attempt-0001')
                self.assertEqual((record['attempt'], record['codes'], record['coordinator_exit']),
                                 ('job-1', {'0': code}, code))
                # an unsuccessful exit, or a clean exit with no committed decision, stops the match for a person
                self.assertEqual(v2_gate_refusal.uncleared_entries(match), [f'attempt-0001-exit-{code}.json'])
                with self.assertRaises(v2_gate_refusal.UnclearedRefusal):
                    runner.open_attempt(match, {"dispatch_sha256": "a" * 64, "config": "unit"}, owner='job-2',
                                        pod_uid=UID)
        nothing = self.match.parent / 'never-opened'
        self.assertEqual(runner.supervise([sys.executable, '-c', 'raise SystemExit(5)'], nothing, owner='job-1',
                                          pod_uid=UID), 5)
        self.assertFalse(nothing.exists())

    def supervise_nothing(self):
        """supervise() around a child that opens no attempt (a cache-only or refused invocation)."""
        import sys
        env = dict(os.environ, PYTHONPATH=os.pathsep.join([os.getcwd(), os.path.join(os.getcwd(), 'src')]))
        return runner.supervise([sys.executable, '-c', 'raise SystemExit(0)'], self.match, owner='job-1',
                                pod_uid=UID, env=env)

    def complete_earlier(self):
        earlier = self.open()
        runner.record_admission(earlier, 'f' * 64)
        runner.finish_attempt(earlier, self.receipt(earlier))
        return earlier

    def test_a_child_that_opens_no_attempt_supplies_no_exit_for_an_earlier_one(self):
        from pokezero import v2_gate_refusal
        earlier = self.complete_earlier()   # complete, its exit not yet recorded
        self.assertEqual(self.supervise_nothing(), 0)
        self.assertFalse((earlier.path / v2_gate_refusal.EXIT_RECORD).exists())

    def test_a_cache_only_invocation_replaces_no_recorded_exit(self):
        from pokezero import v2_gate_refusal
        earlier = self.complete_earlier()
        _exit(earlier.path, 'job-1', 0)
        before = (earlier.path / v2_gate_refusal.EXIT_RECORD).read_bytes()
        self.assertEqual(self.supervise_nothing(), 0)   # no FileExistsError
        self.assertEqual((earlier.path / v2_gate_refusal.EXIT_RECORD).read_bytes(), before)
        self.assertEqual(v2_gate_refusal.uncleared_entries(self.match), [])

    # ---- supervise with a deadline: the supervisor owns the child's process group from launch ----

    def supervised(self, script, *args, deadline=2.0, grace=1.0):
        import sys
        env = dict(os.environ, PYTHONPATH=os.pathsep.join([os.getcwd(), os.path.join(os.getcwd(), 'src')]))
        started = time.monotonic()
        code = runner.supervise([sys.executable, '-c', script, str(self.match), UID, *args], self.match,
                                owner='job-1', pod_uid=UID, env=env, deadline_seconds=deadline, grace_seconds=grace)
        return code, time.monotonic() - started

    OPEN = ('import sys; from pathlib import Path; from gpu_engine import v2_engine_eval_runner as r; '
            'r.open_attempt(Path(sys.argv[1]), {"dispatch_sha256": "a" * 64, "config": "unit", "batch_size": 1}, '
            'owner="job-1", pod_uid=sys.argv[2]); ')

    @staticmethod
    def alive(pid):
        """The process exists and has not exited (an exited process awaiting collection is not alive)."""
        try:
            fields = Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()
        except FileNotFoundError:
            return False
        return fields[0] != 'Z'

    def test_a_child_stalled_before_its_own_initialisation_is_ended_at_the_deadline(self):
        import signal
        code, elapsed = self.supervised('import time; time.sleep(120)', deadline=1.0, grace=2.0)
        self.assertEqual(code, -signal.SIGTERM)
        self.assertLess(elapsed, 10)
        self.assertFalse(self.match.exists())   # it opened nothing, so nothing is recorded

    def test_a_child_that_ignores_term_is_killed_and_its_deadline_recorded(self):
        import signal
        from pokezero import v2_gate_refusal
        script = self.OPEN + 'import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(120)'
        code, elapsed = self.supervised(script, deadline=10.0, grace=1.0)
        self.assertEqual(code, -signal.SIGKILL)
        self.assertLess(elapsed, 30)
        attempt = self.match / 'attempt-0001'
        record = v2_gate_refusal.read_exit_record(attempt)
        self.assertEqual((record['codes'], record['coordinator_exit']), ({'0': -9, 'deadline': 124}, -9))
        deadline = json.loads((attempt / 'deadline.json').read_bytes())
        self.assertEqual((deadline['expired'], deadline['signals']), (True, ['SIGTERM', 'SIGKILL']))
        self.assertEqual(v2_gate_refusal.uncleared_entries(self.match), ['attempt-0001-exit--9.json'])
        with self.assertRaisesRegex(runner.DeclaredEvaluationError, 'no terminal decision is recorded'):
            runner._read_chain(self.match, self.identity)   # the chain stops for investigation

    def test_a_descendant_surviving_the_child_is_ended(self):
        script = ('import subprocess, sys; child = subprocess.Popen(["sleep", "120"]); '
                  'open(sys.argv[3], "w").write(str(child.pid)); ' + self.OPEN.replace('; ', '; ', 1) +
                  'sys.exit(0)')
        marker = self.match.parent / 'descendant.pid'
        code, _ = self.supervised(script, str(marker), deadline=30.0, grace=2.0)
        self.assertEqual(code, 0)
        descendant = int(marker.read_text())
        self.assertFalse(self.alive(descendant))
        deadline = json.loads((self.match / 'attempt-0001' / 'deadline.json').read_bytes())
        self.assertEqual((deadline['expired'], deadline['descendants_ended'], deadline['signals']),
                         (False, 1, ['SIGTERM']))

    def test_without_a_deadline_supervise_is_unchanged(self):
        import sys
        from pokezero import v2_gate_refusal
        env = dict(os.environ, PYTHONPATH=os.pathsep.join([os.getcwd(), os.path.join(os.getcwd(), 'src')]))
        code = runner.supervise([sys.executable, '-c', self.OPEN + 'raise SystemExit(0)', str(self.match), UID],
                                self.match, owner='job-1', pod_uid=UID, env=env)
        self.assertEqual(code, 0)
        attempt = self.match / 'attempt-0001'
        self.assertEqual(v2_gate_refusal.read_exit_record(attempt)['codes'], {'0': 0})
        self.assertFalse((attempt / 'deadline.json').exists())

    def test_the_final_wait_on_the_leader_is_bounded_whatever_the_group_enumeration_shows(self):
        import signal
        script = 'import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(120)'
        with mock.patch.object(runner, '_group_members', return_value=[]):   # an enumeration that sees nothing
            code, elapsed = self.supervised(script, deadline=1.0, grace=1.0)
        self.assertEqual(code, -signal.SIGKILL)   # the leader was still ended, by its own bounded wait
        self.assertLess(elapsed, 30)

    def test_a_process_whose_record_cannot_be_read_is_counted_as_live(self):
        real = Path.read_text
        me = os.getpid()

        def read_text(path, *args, **kwargs):
            if path == Path(f'/proc/{me}/stat'):
                raise PermissionError(13, 'Permission denied')
            return real(path, *args, **kwargs)

        with mock.patch.object(Path, 'read_text', read_text):
            self.assertIn(me, runner._group_members(os.getpgid(0) + 10 ** 9))   # counted whatever its group

    def test_a_child_whose_group_cannot_be_established_is_reaped_finitely(self):
        import sys
        real = os.getpgid
        with mock.patch.object(os, 'getpgid', side_effect=lambda pid: real(0)):   # the child seems in our group
            started = time.monotonic()
            with self.assertRaisesRegex(runner.DeclaredEvaluationError, 'not the leader of a new process group'):
                runner.supervise([sys.executable, '-c', 'import time; time.sleep(120)'], self.match, owner='job-1',
                                 pod_uid=UID, deadline_seconds=30.0, grace_seconds=1.0)
            self.assertLess(time.monotonic() - started, 15)

    def test_killing_a_child_that_never_ends_refuses_after_a_finite_wait(self):
        import subprocess

        class Stuck:
            pid, kills = 4242, 0

            def kill(self):
                Stuck.kills += 1

            def wait(self, timeout=None):
                if timeout is None:
                    raise AssertionError('an unbounded wait')
                raise subprocess.TimeoutExpired('child', timeout)

        with self.assertRaisesRegex(runner.DeclaredEvaluationError, 'did not end after KILL'):
            runner._kill_and_reap(Stuck(), wait_seconds=0.01)
        self.assertEqual(Stuck.kills, 2)

    def test_a_deadline_must_be_positive_bounded_seconds(self):
        for deadline, grace in ((0, 1.0), (-1, 1.0), (True, 1.0), (1.0, 0), (1.0, 10 ** 6)):
            with self.subTest(deadline=deadline, grace=grace), self.assertRaises(runner.DeclaredEvaluationError):
                runner.supervise(['true'], self.match, owner='job-1', pod_uid=UID, deadline_seconds=deadline,
                                 grace_seconds=grace)

    def test_attempts_are_numbered_consecutively(self):
        self.match.mkdir()
        (self.match / 'attempt-0002').mkdir()
        with self.assertRaisesRegex(runner.DeclaredEvaluationError, 'numbered consecutively'):
            self.open()
        (self.match / 'attempt-0002').rmdir()
        (self.match / 'attempt-x').mkdir()
        with self.assertRaisesRegex(runner.DeclaredEvaluationError, 'numbered consecutively'):
            self.open()


SMOKE_SCHEMA = 'unit.smoke.v1'   # the caller supplies the registered schema string; this one is test-only


def _smoke(part='A', **overrides):
    """A test-only smoke registration of the documented shape (bytes, digest)."""
    archive = dict(archive_path='/unit/c.npz', archive_sha256='1' * 64, checkpoint_sha256='2' * 64,
                   model_sha256='3' * 64)
    if part == 'A':
        candidate = dict(archive, kind='development_fixture', run_directory='/unit/dev-run', declared_games=2000,
                         declaration_sha256='4' * 64)
        opponent = dict(kind='max_damage', run_directory=None, archive_path=None, archive_sha256=None,
                        checkpoint_sha256=None, model_sha256=None, declared_games=None)
        cases = []
    else:
        candidate = dict(archive, kind='milestone', run_directory='/unit/run', declared_games=5000,
                         declaration_sha256='4' * 64)
        opponent = dict(kind='checkpoint', run_directory='/unit/run', archive_path='/unit/o.npz',
                        archive_sha256='5' * 64, checkpoint_sha256='6' * 64, model_sha256='3' * 64,
                        declared_games=4000)
        cases = ['wrong', 'same_age', 'later', 'incompatible_world']
    document = dict(schema=SMOKE_SCHEMA, part=part, plan_sha256='9' * 64, ruleset=RULESET,
                    ruleset_sha256=PIN, candidate=candidate, opponent=opponent, anchor_refusal_cases=cases,
                    bank=dict(bank_sha256='b' * 64, attestation_sha256='a' * 64, cluster_start=200, cluster_stop=300,
                              constructor_address_start=7000, constructor_address_stop=7200),
                    batches=[128, 72], max_requests=CAP, output_root='/unit/smoke', gpu=dict(count=1), unscored=True)
    for key, value in overrides.items():
        document[key] = value
    blob = json.dumps(document).encode()
    return blob, hashlib.sha256(blob).hexdigest()


class SmokeRegistrationTests(unittest.TestCase):
    def check(self, blob, sha, schema=SMOKE_SCHEMA, plan='9' * 64):
        return runner._smoke_registration(blob, registration_sha256=sha, schema=schema, plan_sha256=plan)

    def test_both_parts_are_read(self):
        for part in ('A', 'B'):
            with self.subTest(part=part):
                reg = self.check(*_smoke(part))
                self.assertEqual((reg['part'], reg['batches'], reg['declaration_sha256']), (part, [128, 72], '4' * 64))

    def test_a_registration_that_is_not_the_registered_one_or_not_well_formed_is_refused(self):
        blob, sha = _smoke('A')
        base_b = json.loads(_smoke('B')[0])
        cases = {
            'other bytes': (blob + b' ', sha), 'another schema': (blob, sha, 'unit.other.v1'),
            'another plan': (blob, sha, SMOKE_SCHEMA, '8' * 64),
            'scored': _smoke('A', unscored=False), 'two full batches': _smoke('A', batches=[128, 128]),
            'partial first': _smoke('A', batches=[72, 128]), 'one batch': _smoke('A', batches=[200]),
            'a bool batch': _smoke('A', batches=[True, 199]), 'part A with anchor cases':
                _smoke('A', anchor_refusal_cases=['wrong']),
            'part B without its cases': _smoke('B', anchor_refusal_cases=[]),
            'part B development_fixture candidate refused': _smoke('B', candidate=dict(base_b['candidate'], kind='development_fixture')),
            'part B development_fixture opponent refused': _smoke('B', opponent=dict(base_b['opponent'], kind='development_fixture')),
            'part B same-age opponent': _smoke('B', opponent=dict(base_b['opponent'], declared_games=5000)),
            'part B same archive': _smoke('B', opponent=dict(base_b['opponent'], archive_sha256='1' * 64)),
            'part B another run': _smoke('B', opponent=dict(base_b['opponent'], run_directory='/unit/other')),
            'part B with no run': _smoke('B', opponent=dict(base_b['opponent'], run_directory=None)),
            'part A initializer_fixture refused': _smoke('A', candidate=dict(json.loads(blob)['candidate'],
                                                                             kind='initializer_fixture',
                                                                             run_directory=None, declared_games=None)),
            'part A milestone kind refused': _smoke('A', candidate=dict(json.loads(blob)['candidate'],
                                                                        kind='milestone')),
            'part A checkpoint kind refused': _smoke('A', candidate=dict(json.loads(blob)['candidate'],
                                                                         kind='checkpoint')),
            'part A fixture without a run': _smoke('A', candidate=dict(json.loads(blob)['candidate'],
                                                                       run_directory=None)),
            'part A fixture without positive games': _smoke('A', candidate=dict(json.loads(blob)['candidate'],
                                                                                declared_games=None)),
            'part C': _smoke('C'), 'a relative output root': _smoke('A', output_root='smoke'),
            'a missing field': _smoke('A', gpu=None)[0].replace(b', "gpu": null', b''),
        }
        for label, args in cases.items():
            if label == 'a missing field':
                args = (args, hashlib.sha256(args).hexdigest())
            with self.subTest(label=label), self.assertRaises(runner.DeclaredEvaluationError):
                self.check(*args)


TEAM_BUILDER = 'gpu_engine/regenerate_packed.cjs'   # the December rule set's team builder


def _request(run, games, snapshot, declaration_sha256, protocol='9' * 64):
    from pokezero import v5_run
    return v5_run.EvaluationRequest(declared_games=games, protocol_sha256=protocol, snapshot=snapshot,
                                    declaration_sha256=declaration_sha256, run_directory=run,
                                    checkpoint_path=run / snapshot.checkpoint, archive_path=run / snapshot.archive)


class _Smoke(unittest.TestCase):
    """ENTRY-ORCHESTRATION tests of evaluate_smoke on a test-only registration: the registered plan, the declaration,
    the smoke bank and (part B) the run's committed state are real files. Substituted: the milestone dispatch reader
    (read_owned_milestone returns this test's requests), model parsing (V5ModelConfig.from_metadata), the device
    (jax.devices), preparation, the actors, the decoder, the batch and gameplay. These are not end-to-end dispatch or
    engine tests: a real deferred-dispatch and compact-ledger fixture, and the real engine, remain integration
    requirements."""

    def setUp(self):
        from dataclasses import asdict
        from pokezero import v5_run
        registered = _registered(REV)
        registered.start()
        self.addCleanup(registered.stop)
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.dir = Path(temp.name).resolve()
        self.run = self.dir / 'run'
        self.run.mkdir()
        _, plan_bank, _ = _bank(builder=TEAM_BUILDER)
        self.plan_bytes = _plan_bytes(bank_e=plan_bank)
        self.plan_sha = hashlib.sha256(self.plan_bytes).hexdigest()
        smoke_blob, smoke_bank, _ = _bank(cluster_start=200, address_start=7000, builder=TEAM_BUILDER)
        (self.dir / 'smoke-bank.json').write_bytes(smoke_blob)
        self.smoke_bank = smoke_bank
        declaration = _declaration(REV)
        self.declaration_bytes = json.dumps(declaration, sort_keys=True).encode()
        self.declaration_sha = hashlib.sha256(self.declaration_bytes).hexdigest()
        model = _model_sha()
        self.snaps = [v5_run.Snapshot(iteration=i, checkpoint=f'c{i}.pt', checkpoint_sha256=d * 64,
                                      archive=f'a{i}.npz', archive_sha256=d * 63 + '0', model_sha256=model)
                      for i, d in ((3, '4'), (4, '5'))]
        (self.run / 'state.json').write_text(json.dumps(dict(snapshots=[asdict(x) for x in self.snaps])))
        self.requests = {4000: _request(self.run, 4000, self.snaps[0], self.declaration_sha),
                         5000: _request(self.run, 5000, self.snaps[1], self.declaration_sha)}
        # Genuine trainer-format development run for Part A (distinct run_id, canonical declaration.json,
        # committed iteration-0 trained snapshot + real actor-0.npz alongside iteration -1 initializer).
        self.dev_run = self.dir / 'dev-run'
        (self.dev_run / 'artifacts').mkdir(parents=True)
        dev_decl = dict(_declaration(REV), run_id='unit-dev-run', iterations=[[{'games': {'run_id': 'unit-dev-run', 'first_ordinal': 0, 'game_count': 2000, 'stream_start': 1, 'identity_seed_start': 1, 'team_start': 1}}]])
        self.dev_declaration_bytes = v5_run._json(dev_decl).encode('utf-8')
        self.dev_declaration_sha = hashlib.sha256(self.dev_declaration_bytes).hexdigest()
        (self.dev_run / 'declaration.json').write_bytes(self.dev_declaration_bytes)
        dev_arch_bytes = b'unit-dev-actor-0'
        (self.dev_run / 'artifacts' / 'actor-0.npz').write_bytes(dev_arch_bytes)
        dev_init = v5_run.Snapshot(iteration=-1, checkpoint='artifacts/init.pt', checkpoint_sha256='0' * 64,
                                   archive='artifacts/init.npz', archive_sha256='9' * 64, model_sha256=model)
        self.dev_snap = v5_run.Snapshot(iteration=0, checkpoint='artifacts/train-0.pt', checkpoint_sha256='2' * 64,
                                        archive='artifacts/actor-0.npz',
                                        archive_sha256=hashlib.sha256(dev_arch_bytes).hexdigest(), model_sha256=model)
        (self.dev_run / 'state.json').write_text(json.dumps(dict(
            declaration_sha256=self.dev_declaration_sha, snapshots=[asdict(dev_init), asdict(self.dev_snap)])))
        self.config = dict(schema=runner._DECLARED_CONFIG_SCHEMA, constructor_metadata={}, runtime={},
                           bank=dict(path=str(self.dir / 'smoke-bank.json'), sha256=smoke_bank['bank_sha256']))

    def side(self, kind, games=None, snapshot=None, *, run_dir=None):
        base = self.run if run_dir is None else run_dir
        return dict(kind=kind, run_directory=str(base), archive_path=str(base / snapshot.archive),
                    archive_sha256=snapshot.archive_sha256, checkpoint_sha256=snapshot.checkpoint_sha256,
                    model_sha256=snapshot.model_sha256, declared_games=games)

    def registration(self, part, **overrides):
        if part == 'A':
            candidate = dict(self.side('development_fixture', 2000, self.dev_snap, run_dir=self.dev_run),
                             declaration_sha256=self.dev_declaration_sha)
            opponent = dict(kind='max_damage', run_directory=None, archive_path=None, archive_sha256=None,
                            checkpoint_sha256=None, model_sha256=None, declared_games=None)
            cases = []
        else:
            candidate = dict(self.side('milestone', 5000, self.snaps[1]), declaration_sha256=self.declaration_sha)
            opponent = self.side('checkpoint', 4000, self.snaps[0])
            cases = ['wrong', 'same_age', 'later', 'incompatible_world']
        document = dict(schema=SMOKE_SCHEMA, part=part, plan_sha256=self.plan_sha, ruleset=RULESET, ruleset_sha256=PIN,
                        candidate=candidate, opponent=opponent, anchor_refusal_cases=cases,
                        bank=dict(bank_sha256=self.smoke_bank['bank_sha256'], attestation_sha256='a' * 64,
                                  cluster_start=200, cluster_stop=204, constructor_address_start=7000,
                                  constructor_address_stop=7008),
                        batches=[5, 3], max_requests=CAP, output_root=str(self.dir / 'smoke'), gpu=dict(count=1),
                        unscored=True)
        document.update(overrides)
        blob = json.dumps(document).encode()
        return blob, hashlib.sha256(blob).hexdigest()

    def evaluate(self, blob, sha, *, owner='job-1', declaration_bytes=None):
        from dataclasses import asdict
        from gpu_engine.v2_engine_evaluation import Terminal
        from pokezero import v5_deferred_evaluation as deferred
        played = []

        def play(cells, arrays, policy, execute, candidate, opponent, batch, *, progress=None):
            played.append(batch)
            return [Terminal(c.seed, c.seat, 3, False, 0) for c in cells]

        def milestone(reference):
            games = int(Path(reference.path).parent.name)
            if Path(reference.path) != deferred._milestone_path(self.run, games):
                raise AssertionError('another dispatch path')
            return self.requests[games]

        from pokezero.v5_model import V5ModelConfig
        world = NS(identity={}, metadata={}, show={})
        with mock.patch('jax.devices', return_value=[NS(platform='gpu')]), \
                mock.patch.object(V5ModelConfig, 'from_metadata',
                                  side_effect=lambda meta: NS(metadata=lambda: dict(MODEL_META))), \
                mock.patch.object(deferred, 'read_owned_milestone', side_effect=milestone), \
                mock.patch.object(runner, '_declared_prepare', return_value=world), \
                mock.patch.object(runner, '_declared_actor',
                                  side_effect=lambda side, w, c, role: NS(params=role, snapshot=asdict(side.snapshot))), \
                mock.patch.object(runner, '_max_damage_side', return_value=NS(params='max', snapshot=None)), \
                mock.patch.object(runner, '_declared_batch', return_value='execute'), \
                mock.patch.object(runner, '_declared_decode', return_value=({}, {})), \
                mock.patch.object(runner, '_play', side_effect=play):
            receipt = runner.evaluate_smoke(blob, NS(sha256='c' * 64, document=lambda: self.config),
                                            registration_sha256=sha, schema=SMOKE_SCHEMA,
                                            expectations=_expectations(), plan_bytes=self.plan_bytes,
                                            plan_sha256=self.plan_sha,
                                            declaration_bytes=(self.declaration_bytes if declaration_bytes is None
                                                               else declaration_bytes),
                                            source_sha='c' * 40, owner=owner, pod_uid=UID)
        return receipt, played


class SmokeEndToEndTests(_Smoke):
    def test_part_a_runs_end_to_end_with_a_partial_batch_and_reads_back(self):
        from dataclasses import asdict
        blob, sha = self.registration('A')
        receipt, played = self.evaluate(blob, sha, declaration_bytes=self.dev_declaration_bytes)
        self.assertEqual(played, [5])   # one batch width; _play pads the second, partial batch (3 of 5)
        self.assertEqual((len(receipt['games']), receipt['batches'], receipt['opponent']), (8, [5, 3], None))
        self.assertEqual(receipt['candidate'], asdict(self.dev_snap))
        self.assertEqual(receipt['world'], runner._plain(runner._expected_world(runner._expected(_expectations()))))
        again, played = self.evaluate(blob, sha, declaration_bytes=self.dev_declaration_bytes)   # read back
        self.assertEqual((again, played), (receipt, []))

    def test_part_a_refuses_unproven_or_invalid_development_fixture(self):
        from dataclasses import asdict
        from pokezero import v5_run

        def make_dev_run(name, *, run_id='unit-dev-run-2', games=2000, state_decl_override=None,
                         snapshots_override=None, extra_decl=None, tamper_archive=False):
            rdir = self.dir / name
            (rdir / 'artifacts').mkdir(parents=True)
            decl = dict(_declaration(REV), run_id=run_id, iterations=[[{'games': {'run_id': run_id, 'first_ordinal': 0, 'game_count': games, 'stream_start': 1, 'identity_seed_start': 1, 'team_start': 1}}]])
            if extra_decl:
                decl.update(extra_decl)
            dbytes = v5_run._json(decl).encode('utf-8')
            dsha = hashlib.sha256(dbytes).hexdigest()
            (rdir / 'declaration.json').write_bytes(dbytes)
            abytes = b'actor-' + name.encode()
            (rdir / 'artifacts' / 'actor-0.npz').write_bytes(b'tampered' if tamper_archive else abytes)
            snap = v5_run.Snapshot(iteration=0, checkpoint='artifacts/train-0.pt', checkpoint_sha256='7' * 64,
                                   archive='artifacts/actor-0.npz', archive_sha256=hashlib.sha256(abytes).hexdigest(),
                                   model_sha256=_model_sha())
            snaps = [asdict(snap)] if snapshots_override is None else snapshots_override(snap)
            (rdir / 'state.json').write_text(json.dumps(dict(
                declaration_sha256=dsha if state_decl_override is None else state_decl_override,
                snapshots=snaps)))
            return rdir, dbytes, dsha, snap

        # 1. Counted run masquerading as development (same run_id as plan['run']['run_id'] == 'unit-run')
        rdir, dbytes, dsha, snap = make_dev_run('same-id', run_id='unit-run')
        cand = dict(self.side('development_fixture', 2000, snap, run_dir=rdir), declaration_sha256=dsha)
        with self.assertRaisesRegex(runner.DeclaredEvaluationError, 'run_id must differ'):
            self.evaluate(*self.registration('A', candidate=cand), declaration_bytes=dbytes)

        # 2. Wrong state declaration binding
        rdir, dbytes, dsha, snap = make_dev_run('wrong-state-decl', state_decl_override='f' * 64)
        cand = dict(self.side('development_fixture', 2000, snap, run_dir=rdir), declaration_sha256=dsha)
        with self.assertRaisesRegex(runner.DeclaredEvaluationError, 'declaration_sha256'):
            self.evaluate(*self.registration('A', candidate=cand), declaration_bytes=dbytes)

        # 3. Uncommitted snapshot (only iteration -1 initializer present)
        rdir, dbytes, dsha, snap = make_dev_run(
            'only-init',
            snapshots_override=lambda s: [dict(asdict(s), iteration=-1)],
        )
        cand = dict(self.side('development_fixture', 2000, snap, run_dir=rdir), declaration_sha256=dsha)
        with self.assertRaisesRegex(runner.DeclaredEvaluationError, 'exactly one committed iteration-0'):
            self.evaluate(*self.registration('A', candidate=cand), declaration_bytes=dbytes)

        # 4. Duplicate iteration-0 snapshot
        rdir, dbytes, dsha, snap = make_dev_run(
            'dup-iter0',
            snapshots_override=lambda s: [asdict(s), dict(asdict(s), checkpoint_sha256='8' * 64)],
        )
        cand = dict(self.side('development_fixture', 2000, snap, run_dir=rdir), declaration_sha256=dsha)
        with self.assertRaisesRegex(runner.DeclaredEvaluationError, 'exactly one committed iteration-0'):
            self.evaluate(*self.registration('A', candidate=cand), declaration_bytes=dbytes)

        # 5. Tampered archive bytes on disk
        rdir, dbytes, dsha, snap = make_dev_run('tamper-arch', tamper_archive=True)
        cand = dict(self.side('development_fixture', 2000, snap, run_dir=rdir), declaration_sha256=dsha)
        with self.assertRaisesRegex(runner.DeclaredEvaluationError, 'archive file missing or digest mismatch'):
            self.evaluate(*self.registration('A', candidate=cand), declaration_bytes=dbytes)

        # 6. Wrong archive path / digest in registration
        bad_cand = dict(self.side('development_fixture', 2000, self.dev_snap, run_dir=self.dev_run),
                        declaration_sha256=self.dev_declaration_sha, archive_sha256='e' * 64)
        with self.assertRaises(runner.DeclaredEvaluationError):
            self.evaluate(*self.registration('A', candidate=bad_cand), declaration_bytes=self.dev_declaration_bytes)

        # 7. Wrong declared_games vs iteration-0 cumulative games
        bad_games = dict(self.side('development_fixture', 9999, self.dev_snap, run_dir=self.dev_run),
                         declaration_sha256=self.dev_declaration_sha)
        with self.assertRaisesRegex(runner.DeclaredEvaluationError, 'cumulative games'):
            self.evaluate(*self.registration('A', candidate=bad_games), declaration_bytes=self.dev_declaration_bytes)

        # 8a. Incompatible model_sha256 refused by untouched _model_commitments (:1809)
        rdir, dbytes, dsha, snap = make_dev_run(
            'bad-model',
            snapshots_override=lambda s: [dict(asdict(s), model_sha256='e' * 64)],
        )
        bad_model_snap = v5_run.Snapshot(**dict(asdict(snap), model_sha256='e' * 64))
        cand = dict(self.side('development_fixture', 2000, bad_model_snap, run_dir=rdir), declaration_sha256=dsha)
        with self.assertRaisesRegex(runner.DeclaredEvaluationError, 'model_sha256'):
            self.evaluate(*self.registration('A', candidate=cand, output_root=str(self.dir / 'bad-model-out')),
                          declaration_bytes=dbytes)

        # 8b. Incompatible calculator commitment (v5_calc_sha256) refused by REAL UNMOCKED _declared_prepare -> _verify_world (:577)
        from pokezero import declared_binding
        from pokezero.v5_model import V5ModelConfig
        node_bin = self.dir / 'node'
        node_bin.write_bytes(b'#!/bin/sh\nexit 0\n')
        node_bin.chmod(0o755)
        rt_doc = {
            'schema': 'pokezero.phasec.runtime.v1',
            'set_source': {'name': DEC, 'root': str(self.dir)},
            'mechanics_revision': REV,
            'showdown': {
                'root': str(self.dir), 'commit': REV, 'compiled_tree_sha256': TREE,
                'node': {'path': str(node_bin), 'sha256': hashlib.sha256(node_bin.read_bytes()).hexdigest()},
            },
        }
        rt_bytes = json.dumps(rt_doc, sort_keys=True).encode('utf-8')
        rt_path = self.dir / 'runtime-real-prep.json'
        rt_path.write_bytes(rt_bytes)
        real_cfg = dict(
            schema=runner._DECLARED_CONFIG_SCHEMA,
            runtime=dict(path=str(rt_path), sha256=hashlib.sha256(rt_bytes).hexdigest()),
            constructor_metadata={},
            bank=dict(path=str(self.dir / 'smoke-bank.json'), sha256=self.smoke_bank['bank_sha256']),
        )
        fake_co = object()
        fake_id = {'revision': REV, 'compiled_tree_sha256': TREE, 'dex_sha256': runner._expected(_expectations())['dex_sha256']}
        model_obj = _model()
        model_obj.metadata = lambda: dict(MODEL_META)
        # Note: _declared_prepare and _verify_world are NOT mocked here! Only jax.devices, checkout git-verify, and V5ModelConfig.
        with mock.patch('jax.devices', return_value=[NS(platform='gpu')]), \
                mock.patch.object(V5ModelConfig, 'from_metadata', return_value=model_obj), \
                mock.patch.object(declared_binding, 'verify_mechanics_checkout', return_value=fake_co), \
                mock.patch.object(declared_binding, 'check_association', return_value=fake_co), \
                mock.patch.object(declared_binding.VerifiedCheckout, 'identity', return_value=fake_id):
            wrong_calc = 'f' * 64 if CALC != 'f' * 64 else '0' * 64
            for bad_label, bad_extra, err_cls, err_pat in (
                ('bad-calc', {'v5_calc_sha256': wrong_calc}, runner.DeclaredEvaluationError, 'v5_calc_sha256'),
                ('bad-law', {'set_posterior_law_sha256': 'f' * 64}, runner.DeclaredEvaluationError, 'set_posterior_law'),
                ('bad-mech', {'mechanics_revision': OTHER_REV}, mechanics_revision.MechanicsRevisionError, 'no declarable mechanics revision'),
                ('bad-source', {'set_source': 'sets-other'}, set_source.SetSourceError, 'no declarable lineage'),
            ):
                with self.subTest(real_prepare_negative=bad_label):
                    r_bad, db_bad, ds_bad, sp_bad = make_dev_run(bad_label + '-run', extra_decl=bad_extra)
                    c_bad = dict(self.side('development_fixture', 2000, sp_bad, run_dir=r_bad), declaration_sha256=ds_bad)
                    b_bad, s_bad = self.registration('A', candidate=c_bad, output_root=str(self.dir / (bad_label + '-out')))
                    with self.assertRaisesRegex(err_cls, err_pat):
                        runner.evaluate_smoke(
                            b_bad, NS(sha256='c' * 64, document=lambda: real_cfg),
                            registration_sha256=s_bad, schema=SMOKE_SCHEMA,
                            expectations=_expectations(), plan_bytes=self.plan_bytes,
                            plan_sha256=self.plan_sha, declaration_bytes=db_bad,
                            source_sha='c' * 40, owner='job-' + bad_label, pod_uid=UID,
                        )

        # 9. Provenance admission runs BEFORE cached receipt readback
        blob, sha = self.registration('A')
        self.evaluate(blob, sha, declaration_bytes=self.dev_declaration_bytes)
        (self.dev_run / 'artifacts' / 'actor-0.npz').write_bytes(b'corrupted-after-cache')
        with self.assertRaisesRegex(runner.DeclaredEvaluationError, 'archive file missing or digest mismatch'):
            self.evaluate(blob, sha, declaration_bytes=self.dev_declaration_bytes)

    def test_part_b_runs_end_to_end_with_both_sides_joined_to_their_committed_milestones(self):
        from dataclasses import asdict
        blob, sha = self.registration('B')
        receipt, _ = self.evaluate(blob, sha)
        self.assertEqual((receipt['candidate'], receipt['opponent']),
                         (asdict(self.snaps[1]), asdict(self.snaps[0])))
        self.assertEqual(sorted(receipt['anchor_refusals']), ['incompatible_world', 'later', 'same_age', 'wrong'])

    def test_part_b_refuses_sides_that_are_not_their_registered_earlier_milestones(self):
        swapped_candidate = dict(self.side('milestone', 5000, self.snaps[0]), declaration_sha256=self.declaration_sha)
        swapped_opponent = self.side('checkpoint', 4000, self.snaps[1])
        later = dict(self.side('milestone', 5000, self.snaps[1]), declaration_sha256=self.declaration_sha)
        for label, overrides in (
                ('the two archive identities exchanged under the same labels',
                 dict(candidate=swapped_candidate, opponent=swapped_opponent)),
                ('a candidate archive under the opponent label', dict(opponent=self.side('checkpoint', 4000, self.snaps[1]))),
                ('another run declaration', dict(candidate=dict(later, declaration_sha256='f' * 64)))):
            with self.subTest(label=label):
                blob, sha = self.registration('B', **overrides)
                with self.assertRaises(runner.DeclaredEvaluationError):
                    self.evaluate(blob, sha)
        self.requests[4000] = _request(self.run, 4000, self.snaps[1], self.declaration_sha)   # an earlier label on a
        self.requests[5000] = _request(self.run, 5000, self.snaps[0], self.declaration_sha)   # later iteration
        blob, sha = self.registration('B', candidate=swapped_candidate, opponent=swapped_opponent)
        with self.assertRaisesRegex(runner.DeclaredEvaluationError, 'not an earlier committed milestone'):
            self.evaluate(blob, sha)

    def test_a_smoke_applies_the_registered_plans_model_commitments(self):
        _, plan_bank, _ = _bank(builder=TEAM_BUILDER)
        self.plan_bytes = _plan_bytes(bank_e=plan_bank, model_bindings=_bindings(model_sha256='0' * 64))
        self.plan_sha = hashlib.sha256(self.plan_bytes).hexdigest()
        for part in ('A', 'B'):
            with self.subTest(part=part):
                blob, sha = self.registration(part, output_root=str(self.dir / f'model-{part}'))
                decl_b = self.dev_declaration_bytes if part == 'A' else self.declaration_bytes
                with self.assertRaisesRegex(runner.DeclaredEvaluationError, 'model_bindings.model_sha256'):
                    self.evaluate(blob, sha, declaration_bytes=decl_b)

    def test_a_smoke_read_back_checks_every_identity_field(self):
        from dataclasses import asdict, replace
        blob, sha = self.registration('A')
        receipt, _ = self.evaluate(blob, sha, declaration_bytes=self.dev_declaration_bytes)
        legacy_3field = {
            'archive_sha256': self.dev_snap.archive_sha256,
            'checkpoint_sha256': self.dev_snap.checkpoint_sha256,
            'model_sha256': self.dev_snap.model_sha256,
        }
        for label, field, value in (
                ('candidate-diff-archive', 'candidate', asdict(replace(self.dev_snap, archive_sha256='9' * 64))),
                ('candidate-legacy-3field', 'candidate', legacy_3field),
                ('world', 'world', {}), ('batches', 'batches', [4, 4]),
                ('anchor_refusals', 'anchor_refusals', {'wrong': 'x'}),
                ('opponent', 'opponent', {'kind': 'max_damage'})):
            with self.subTest(case=label):
                output = self.dir / f'other-{label}'
                blob2, sha2 = self.registration('A', output_root=str(output))
                identity = json.loads((self.dir / 'smoke' / 'smoke-A' / 'attempt-0001' / 'start.json').read_bytes())
                identity = dict(identity['identity'], registration_sha256=sha2)
                attempt = runner.open_attempt(output / 'smoke-A', identity, owner='job-1', pod_uid=UID)
                runner.finish_attempt(attempt, dict(receipt, identity=identity, **{field: value},
                                                    attempt=dict(number=1, owner='job-1')))
                with self.assertRaisesRegex(runner.DeclaredEvaluationError, f'is not a receipt of this smoke.*{field}'):
                    self.evaluate(blob2, sha2, declaration_bytes=self.dev_declaration_bytes)


class AnchorRuleTests(unittest.TestCase):
    def test_each_registered_anchor_case_is_refused_before_batching(self):
        expected = dict(set_source=DEC, mechanics_revision=REV)
        refused = runner._smoke_anchor_cases(5000, '4' * 64, 4000, '4' * 64, (DEC, REV), expected)
        self.assertEqual(sorted(refused), ['incompatible_world', 'later', 'same_age', 'wrong'])
        self.assertIn('match world', refused['incompatible_world'])
        with self.assertRaises(runner.DeclaredEvaluationError):   # a real pair off the match world refuses too
            runner._smoke_anchor_cases(5000, '4' * 64, 4000, '4' * 64, (DEC, OTHER_REV), expected)
        with self.assertRaises(runner.DeclaredEvaluationError):   # a real opponent of another declaration refuses
            runner._smoke_anchor_cases(5000, '4' * 64, 4000, '5' * 64, (DEC, REV), expected)


class SmokeReceiptTests(unittest.TestCase):
    """A smoke receipt is never read as a counted one, nor a counted one as a smoke."""

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.match = Path(temp.name).resolve() / 'smoke-A'
        self.identity = dict(kind='smoke', registration_sha256='1' * 64)
        self.cells = runner.schedule(_rows())
        self.expected = dict(batches=[3, 1], world={}, anchor_cases=[], candidate={}, opponent=None)

    def smoke_receipt(self, attempt, **overrides):
        games = _games(self.cells)
        receipt = dict(schema=runner._SMOKE_RECEIPT_SCHEMA, identity=self.identity,
                       attempt=dict(number=attempt.number, owner=attempt.owner), games=games, caps=0,
                       clusters=[10, 12], max_requests=CAP, batches=[3, 1], anchor_refusals={}, world={},
                       candidate={}, opponent=None, unscored=True, wall_seconds=1.0)
        receipt.update(overrides)
        return receipt

    def read(self, match=None):
        return runner._smoke_receipt(match or self.match, self.identity, cells=self.cells, first_cluster=10, cap=CAP,
                                     expected=self.expected)

    def test_a_smoke_receipt_is_read_only_as_a_smoke(self):
        attempt = runner.open_attempt(self.match, self.identity, owner='job-1', pod_uid=UID)
        runner.finish_attempt(attempt, self.smoke_receipt(attempt))
        self.assertIs(self.read()['unscored'], True)
        with self.assertRaisesRegex(runner.DeclaredEvaluationError, 'not a receipt of this expected match'):
            runner._completed_receipt(self.match, self.identity, declared_games=None, world={}, sides=({}, None),
                                      cells=self.cells, first_cluster=10, cap=CAP, block=BLOCK)

    def test_a_smoke_receipt_with_a_wrong_cap_count_or_terminal_is_refused(self):
        for label, change in (('cap count', dict(caps=1)), ('a bool cap count', dict(caps=False)),
                              ('scored', dict(unscored=False)),
                              ('a counted schema', dict(schema=runner._DECLARED_RECEIPT_SCHEMA)),
                              ('a padded terminal', dict(games=_games(self.cells) + _games(self.cells)[:1]))):
            with self.subTest(label=label):
                match = self.match.parent / ('s-' + label.replace(' ', '-'))
                attempt = runner.open_attempt(match, self.identity, owner='job-1', pod_uid=UID)
                runner.finish_attempt(attempt, self.smoke_receipt(attempt, **change))
                with self.assertRaises(runner.DeclaredEvaluationError):
                    self.read(match)


class DeclaredDecodeTests(unittest.TestCase):
    """The declared gameplay path packs each row's teams in their physical order (p1, then p2) whatever the shared
    module constants say, and refuses a seed outside the unsigned 32-bit range."""

    def test_the_declared_path_decodes_in_physical_order_with_the_seat_constants_rebound(self):
        from gpu_engine import v2_engine_evaluation
        rows = [dict(offset=0, seed=7, teams=dict(p1='first', p2='second')),
                dict(offset=1, seed=8, teams=dict(p1='third', p2='fourth'))]
        match = NS(anchor=None, cells=runner._declared_schedule(rows), first=10, bank=rows, cap=CAP, block=BLOCK,
                   config={}, declaration={}, sides=({}, dict(kind='max_damage')))
        world = NS(identity={}, metadata={'vocabulary': 'v'},
                   show={'node': {}, 'root': '/unit/show', 'compiled_tree_sha256': TREE})
        packed = []

        def check_output(args, input, text):
            packed.extend(json.loads(input))
            return json.dumps(dict(vocabulary='v', teams=[[]] * len(packed), genderPolicy={}))

        class Stop(Exception):
            pass

        with mock.patch.object(runner, 'SEATS', ('p2', 'p1')), \
                mock.patch.object(v2_engine_evaluation, 'SEATS', ('p2', 'p1')), \
                mock.patch('jax.devices', return_value=[NS(platform='gpu')]), \
                mock.patch.object(runner, '_declared_prepare', return_value=world), \
                mock.patch.object(runner, '_declared_actor', return_value=NS(params='c', snapshot={})), \
                mock.patch.object(runner, '_max_damage_side', return_value=NS(params=None, snapshot=None)), \
                mock.patch.object(runner, '_declared_batch', return_value='execute'), \
                mock.patch.object(runner, '_artifact', return_value=NS(verify=lambda: '/unit/node')), \
                mock.patch.object(runner.subprocess, 'check_output', side_effect=check_output), \
                mock.patch.object(runner, '_play', side_effect=Stop):
            with self.assertRaises(Stop):
                runner._play_declared(match, NS(declared_games=3000), {}, {}, None, 4, None, 0.0)
        self.assertEqual(packed, ['first', 'second', 'third', 'fourth'])

    def test_a_seed_outside_the_unsigned_32_bit_range_is_refused(self):
        for seed in (2 ** 32, -1):
            with self.subTest(seed=seed), self.assertRaisesRegex(runner.DeclaredEvaluationError, 'unsigned 32-bit'):
                runner._declared_schedule([dict(offset=0, seed=seed, teams=dict(p1='a', p2='b'))])


class PartialBatchTests(unittest.TestCase):
    def test_padding_of_a_partial_batch_never_reaches_a_terminal(self):
        cells = runner.schedule(_rows(100))   # 200 games: one full batch of 128 and one partial of 72
        seen = []

        def execute(state, seats, seeds, enabled, candidate, opponent):
            enabled = np.asarray(enabled)
            seen.append(int(enabled.sum()))
            status = np.where(enabled, 1, 99)          # padded rows carry a status the runner refuses
            return status, np.zeros(len(enabled), np.int32), np.full(len(enabled), 3, np.int32)

        from gpu_engine import v5_device_rollout
        with mock.patch.object(runner, '_raw', side_effect=lambda arrays, policy, batch: (None, None)), \
                mock.patch.object(v5_device_rollout, 'COMPLETE', 1), mock.patch.object(v5_device_rollout, 'CAPPED', 2):
            outcomes = runner._play(cells, None, None, execute, 'c', 'o', 128)
        self.assertEqual(seen, [128, 72])
        self.assertEqual(len(outcomes), 200)
        self.assertEqual([(t.seed, t.seat) for t in outcomes], [(c.seed, c.seat) for c in cells])
        games = [dict(cluster=10 + c.offset, seat=c.seat, status='COMPLETE', winner=t.winner, seed=t.seed,
                      requests=t.requests) for c, t in zip(cells, outcomes)]
        self.assertEqual(len(runner._checked_games(games, cells, 10, CAP)), 200)


if __name__ == '__main__':
    unittest.main()
