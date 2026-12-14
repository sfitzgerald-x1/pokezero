"""The in-engine evaluator's declared path (gpu_engine.v2_engine_eval_runner, evaluate_declared): routing in both
directions, expectations compared binding by binding, table reuse only on every binding plus the encoder masks (T1),
no batch across two worlds (T2), and immutable numbered match attempts.

No real archive, checkpoint or device run is used. The world is the registered December rule set (pokezero.rulesets)
and its set-source lineage. Its mechanics revision is not declarable on this tree yet, so tests register it, and a
stand-in revision with no rule set, by patching ``mechanics_revision.DECLARABLE`` for the test only, as the set-source
and rule-set tests do; the checkout's git state is stubbed at that revision."""

import ast
from dataclasses import replace
import inspect
import json
import os
from pathlib import Path
import stat
import tempfile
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


def _registered(*revisions):
    return mock.patch.object(mechanics_revision, 'DECLARABLE', tuple(revisions))


def _expectations(revision=REV, **overrides):
    record = set_source.LINEAGES[DEC]
    values = dict(ruleset=RULESET, ruleset_sha256=PIN, set_source=DEC, mechanics_revision=revision, compiled_tree_sha256=TREE, dex_sha256='d' * 64,
                  category_vocabulary_binding=record.category_vocabulary_binding,
                  category_vocab_size=record.category_vocab_size,
                  label_vocabulary_sha256=record.label_vocabulary_sha256, set_posterior_law=3,
                  set_posterior_law_sha256=law.run_declaration(3, DEC)[1], self_moves=True, v5_calc_sha256=CALC)
    values.update(overrides)
    return runner.DeclaredExpectations(**values)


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
        for patch in (_registered(REV, OTHER_REV), mock.patch('pokezero.v5_worker._record', return_value=None),
                      mock.patch('pokezero.declared_binding._git_state', return_value=(REV, ''))):
            patch.start()
            self.addCleanup(patch.stop)

    def runtime(self, label):
        return dict(showdown=dict(root=str(self.base / label), commit=REV, compiled_tree_sha256=TREE,
                                  node=dict(path='/unit/node', sha256='9' * 64)),
                    set_source=dict(name=DEC, root='/unit/sets'), mechanics_revision=REV)

    def checkout(self, label):
        from pokezero import declared_binding
        from pokezero.live_protocol_actor import ActorContract
        tree = json.dumps(dict(sha256=TREE, files=1))
        with mock.patch('subprocess.check_output', side_effect=[tree, tree]), \
                mock.patch('pokezero.dex.load_showdown_dex', side_effect=lambda root: self.dexes[label]):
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
            forged = tuple.__new__(RuleSet, (RULESET, 'gen3randombattle', DEC, REV, TREE, 'gpu_engine/other.cjs'))
            with mock.patch.object(rulesets, 'get', return_value=forged), \
                    mock.patch.object(RuleSet, 'sha256', property(lambda self: PIN)), \
                    mock.patch.object(RuleSet, 'identity', lambda self: real.identity()):
                self.assertEqual(forged.sha256, PIN)          # the record's own digest claims the pin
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

    def test_consumers_read_the_checked_values_not_the_attributes(self):
        class Name(str):
            def __eq__(self, other):
                raise RuntimeError('compared')
            __hash__ = str.__hash__

        with _registered(REV):
            expected = _expectations()
            with mock.patch.object(runner.DeclaredExpectations, 'set_source', property(lambda self: 'other'),
                                   create=True):
                self.assertEqual(expected.set_source, 'other')                  # visible to attribute access
                self.assertEqual(runner._expected(expected)['set_source'], DEC)  # never read by a consumer
            changed = _expectations()
            object.__setattr__(changed, 'dex_sha256', 'D' * 64)
            with self.assertRaisesRegex(runner.DeclaredEvaluationError, 'every digest'):
                runner._expected(changed)
            extra = _expectations()
            object.__setattr__(extra, 'extra', 1)
            with self.assertRaisesRegex(runner.DeclaredEvaluationError, 'exactly their fields'):
                runner._expected(extra)
            for label, overrides in (('a str-subclass set source', dict(set_source=Name(DEC))),
                                     ('a str-subclass revision', dict(revision=Name(REV)))):
                with self.subTest(label=label), self.assertRaises(runner.DeclaredEvaluationError):
                    _expectations(**overrides)
            with self.assertRaises(runner.DeclaredEvaluationError):
                runner._expected(NS(**{k: getattr(expected, k) for k in runner._EXPECTATION_FIELDS}))
            self.assertEqual(runner._shown(object()), 'a object')
            self.assertEqual(runner._shown('x'), "'x'")

    def test_expectations_from_the_plan_blocks(self):
        with _registered(REV):
            expected = _expectations()
            world = dict(ruleset=RULESET, set_source=DEC, mechanics_revision=REV, simulator_compiled_tree_sha256=TREE)
            bindings = {k: getattr(expected, k) for k in ('category_vocabulary_binding', 'category_vocab_size',
                        'label_vocabulary_sha256', 'set_posterior_law', 'set_posterior_law_sha256', 'self_moves',
                        'v5_calc_sha256')}
            self.assertEqual(runner.DeclaredExpectations.from_plan(world, bindings, dex_sha256='d' * 64,
                                                                   ruleset_sha256=PIN), expected)
            with self.assertRaises(ValueError):   # a plan whose revision is not yet filled in
                runner.DeclaredExpectations.from_plan(dict(world, mechanics_revision=None), bindings,
                                                      dex_sha256='d' * 64, ruleset_sha256=PIN)


class WorldVerificationTests(_Checkouts):
    def test_the_run_runtime_and_checkout_carry_every_expected_binding(self):
        binding, model = self.verify('a')
        identity = binding.identity()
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
            'another runtime tree': (dict(runtime=dict(rt, showdown=dict(rt['showdown'], compiled_tree_sha256='f' * 64))), 'runtime has compiled_tree_sha256'),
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
                runner.evaluate_declared(ref, ref, self.dir / 'match', expectations=_expectations(),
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
                runner.evaluate_declared(ref, ref, run / 'evaluation', expectations=_expectations(),
                                         source_sha='c' * 40, batch_size=1, owner='unit')
        self.assertEqual(list(run.iterdir()), [])

    def test_an_anchor_is_an_earlier_milestone_of_the_same_run(self):
        from pokezero import v5_deferred_evaluation as deferred
        run = self.dir / 'run'
        candidate = NS(run_directory=run, declaration_sha256='b' * 64, declared_games=6)
        for label, anchor in (('another run', NS(run_directory=self.dir / 'other', declaration_sha256='b' * 64, declared_games=5)),
                              ('another declaration', NS(run_directory=run, declaration_sha256='c' * 64, declared_games=5)),
                              ('a later milestone', NS(run_directory=run, declaration_sha256='b' * 64, declared_games=6))):
            with self.subTest(label=label), \
                    mock.patch.object(deferred, 'read_owned_milestone', side_effect=[candidate, anchor]):
                with self.assertRaisesRegex(runner.DeclaredEvaluationError, 'earlier milestone of the same run'):
                    runner.evaluate_declared(NS(sha256='a' * 64), NS(sha256='a' * 64), self.dir / 'match',
                                             expectations=_expectations(), source_sha='c' * 40, batch_size=1,
                                             owner='unit', opponent=NS(sha256='d' * 64))

    def test_the_declared_path_reads_no_champion(self):
        tree = ast.parse(inspect.getsource(runner))
        declared = {'evaluate_declared', '_declared_prepare', '_declared_actor', '_declared_batch', '_max_damage_side',
                    '_compile_declared_tables', '_v5_opponent', '_verify_world', '_world_identity'}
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


class BankTests(unittest.TestCase):
    """A declared match's bank is bound to its build: its header names the declared set source's own generator."""

    def test_only_a_bank_drawn_by_the_declared_generator_is_played(self):
        starts = [dict(offset=0, seed=7, teams={'p1': 'a', 'p2': 'b'})]
        generator = set_source.set_generator(DEC)
        good = dict(set_generator=generator, set_generator_sha256=set_source.set_generator_sha256(generator),
                    starts=starts)
        with _registered(REV):
            expected = runner._expected(_expectations())
            self.assertIs(runner._declared_bank(good, expected), starts)
            other = dict(generator, executed_sha256='0' * 64)
            refused = {
                'a bare list of starts': starts,
                'no generator header': dict(starts=starts),
                'another generator': dict(good, set_generator=other,
                                          set_generator_sha256=set_source.set_generator_sha256(other)),
                'a digest that is not its object\'s': dict(good, set_generator_sha256='0' * 64),
                'no starts list': {k: v for k, v in good.items() if k != 'starts'},
            }
            for label, document in refused.items():
                with self.subTest(label=label), self.assertRaises(ValueError):
                    runner._declared_bank(document, expected)


class TableReuseTests(_Checkouts):
    """T1: tables compiled in one world are never reused in another, even with equal encoder masks."""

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
    """T2: make_batch runs only once both sides are verified to carry the match's world."""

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


class AttemptTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.match = Path(temp.name).resolve() / 'match'
        self.identity = dict(dispatch_sha256='a' * 64, config='unit')

    def games(self, winner=0):
        return [dict(cluster=c, seat=s, status='COMPLETE', winner=winner, seed=c, requests=3)
                for c in (10, 11) for s in (0, 1)]

    def receipt(self, attempt, games=None):
        games = self.games() if games is None else games
        return dict(schema=runner.DECLARED_RECEIPT_SCHEMA, identity=self.identity,
                    attempt=dict(number=attempt.number, owner=attempt.owner), clusters=[10, 12], scorer=BLOCK,
                    games=games, result=runner._score(games, range(10, 12), BLOCK))

    def test_a_complete_attempt_is_immutable_scored_and_never_rerun(self):
        attempt = runner.begin_attempt(self.match, self.identity, owner='job-1')
        self.assertEqual((attempt.number, attempt.path.name), (1, 'attempt-0001'))
        self.assertTrue((self.match / runner.OWNER_FILE).exists())
        self.assertIsNone(runner.scored_attempt(self.match, self.identity))
        runner.finish_attempt(attempt, self.receipt(attempt))
        self.assertFalse((self.match / runner.OWNER_FILE).exists())
        self.assertEqual(stat.S_IMODE(os.stat(attempt.path / 'receipt.json').st_mode), 0o444)
        self.assertEqual(runner.scored_attempt(self.match, self.identity)['attempt'], dict(number=1, owner='job-1'))
        with self.assertRaisesRegex(runner.DeclaredEvaluationError, 'never rerun after a complete'):
            runner.begin_attempt(self.match, self.identity, owner='job-2')
        self.assertFalse((self.match / runner.OWNER_FILE).exists())

    def test_an_overlapping_owner_is_refused(self):
        runner.begin_attempt(self.match, self.identity, owner='job-1')
        with self.assertRaisesRegex(runner.DeclaredEvaluationError, "owned by 'job-1'; an overlapping job"):
            runner.begin_attempt(self.match, self.identity, owner='job-2')
        self.assertEqual(sorted(p.name for p in self.match.iterdir()), ['attempt-0001', runner.OWNER_FILE])

    def test_an_interrupted_attempt_is_kept_marked_and_never_merged(self):
        first = runner.begin_attempt(self.match, self.identity, owner='job-1')   # the job dies here
        with self.assertRaisesRegex(runner.DeclaredEvaluationError, "owned by 'job-1', not by 'job-9'"):
            runner.begin_attempt(self.match, self.identity, owner='job-2', reclaim='job-9')
        second = runner.begin_attempt(self.match, self.identity, owner='job-2', reclaim='job-1')
        self.assertEqual(second.number, 2)
        self.assertTrue((first.path / 'start.json').exists())
        marker = json.loads((first.path / 'interrupted.json').read_bytes())
        self.assertEqual((marker['attempt'], marker['next_attempt']), (1, 2))
        self.assertEqual(json.loads((second.path / 'start.json').read_bytes())['reclaimed_from'], 'job-1')
        with self.assertRaisesRegex(runner.DeclaredEvaluationError, 'no longer owned'):
            runner.finish_attempt(first, self.receipt(first, self.games(winner=1)))   # the old job wakes up late
        runner.finish_attempt(second, self.receipt(second))
        scored = runner.scored_attempt(self.match, self.identity)
        self.assertEqual((scored['attempt']['number'], scored['games']), (2, self.games()))
        self.assertFalse((first.path / 'receipt.json').exists())

    def test_reclaiming_needs_an_owner(self):
        with self.assertRaisesRegex(runner.DeclaredEvaluationError, 'nothing to reclaim'):
            runner.begin_attempt(self.match, self.identity, owner='job-2', reclaim='job-1')
        with self.assertRaises(runner.DeclaredEvaluationError):
            runner.begin_attempt(self.match, self.identity, owner='job-1', reclaim='job-1')
        for owner in ('', 'a b', 'x' * 129, None):
            with self.subTest(owner=owner), self.assertRaises(runner.DeclaredEvaluationError):
                runner.begin_attempt(self.match, self.identity, owner=owner)

    def test_a_failed_attempt_ends_the_match(self):
        attempt = runner.begin_attempt(self.match, self.identity, owner='job-1')
        runner.fail_attempt(attempt, ValueError('engine refused seed 5'))
        failure = json.loads((attempt.path / 'failure.json').read_bytes())
        self.assertEqual((failure['error'], failure['message']), ('ValueError', 'engine refused seed 5'))
        self.assertIsNone(runner.scored_attempt(self.match, self.identity))
        with self.assertRaisesRegex(runner.DeclaredEvaluationError, 'attempt 1 is failed'):
            runner.begin_attempt(self.match, self.identity, owner='job-2')

    def test_an_attempt_of_another_identity_is_refused(self):
        attempt = runner.begin_attempt(self.match, self.identity, owner='job-1')
        runner.finish_attempt(attempt, self.receipt(attempt))
        other = dict(self.identity, config='other')
        with self.assertRaisesRegex(runner.DeclaredEvaluationError, 'different evaluator or milestone'):
            runner.scored_attempt(self.match, other)
        with self.assertRaisesRegex(runner.DeclaredEvaluationError, 'different evaluator or milestone'):
            runner.begin_attempt(self.match, other, owner='job-2')

    def test_a_receipt_must_rescore_from_its_terminals(self):
        attempt = runner.begin_attempt(self.match, self.identity, owner='job-1')
        receipt = self.receipt(attempt)
        runner.finish_attempt(attempt, receipt)
        path = attempt.path / 'receipt.json'
        path.chmod(0o644)
        path.write_text(json.dumps(dict(receipt, games=[dict(g, winner=g['seat']) for g in receipt['games']])))
        with self.assertRaisesRegex(runner.DeclaredEvaluationError, 'does not re-score'):
            runner.scored_attempt(self.match, self.identity)

    def test_attempts_are_numbered_consecutively(self):
        self.match.mkdir()
        (self.match / 'attempt-0002').mkdir()
        with self.assertRaisesRegex(runner.DeclaredEvaluationError, 'numbered consecutively'):
            runner.begin_attempt(self.match, self.identity, owner='job-1')
        self.assertFalse((self.match / runner.OWNER_FILE).exists())


if __name__ == '__main__':
    unittest.main()
