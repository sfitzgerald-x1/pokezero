"""A declared set source through the run (pokezero.set_source, part 2): plan, runtime, contract, law, calculator K1 tables,
trainer checkpoints, actor archives, the evaluator, the live actor and the websocket raw factory.

Each refusal added for a declared set source is exercised here and its message asserted. Undeclared documents carry no
key: the plan manifest, the contract identity and namespace, checkpoint and archive metadata, the law hash.
Oracles: the default law hash is recomputed here from posterior_law_flag.declaration with the frozen K1 prior and the
champion's source; lineage values are read from set_source.LINEAGES only where a test needs a registered lineage.
"""
import contextlib
from dataclasses import replace
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace as NS
import unittest
from types import MappingProxyType
from unittest import mock

from pokezero import set_source
from pokezero.set_source import SetSourceError, SetSourceLineage

HAS_JAX = importlib.util.find_spec('jax') is not None
HAS_TORCH = importlib.util.find_spec('torch') is not None
DEC = 'sets-24c80eef'


class _Sealed:
    """A stand-in whose only readable attributes are the ones given: reading any other means the code went past the guard
    under test, which fails the test by assertion (not by an incidental error)."""
    def __init__(self, **values):
        self.__dict__.update(values)

    def __getattr__(self, name):
        raise AssertionError(f'read {name!r}: the code went past the guard under test')


class _SealedDict(dict):
    def __getitem__(self, key):
        raise AssertionError(f'read {key!r}: the code went past the guard under test')


def _past(what):
    return AssertionError(f'{what}: the code went past the guard under test')



# Modules a patched call may import for the first time. A module first imported while a test patches a name it imports at
# module level (``from .category_vocab import CategoryVocabulary``) would keep the patched object after the test; so the
# evaluator tests import them all before patching.
_PRELOAD = ('pokezero.category_vocab', 'pokezero.dex', 'pokezero.randbat', 'pokezero.randbat_vocab', 'pokezero.v5_phasec',
            'pokezero.v5_worker', 'pokezero.v5_evaluation', 'pokezero.declared_binding', 'pokezero.live_protocol_actor',
            'pokezero.foulplay_bridge', 'pokezero.v2_foulplay_arms', 'gpu_engine.v4_encoder', 'gpu_engine.public_belief',
            'gpu_engine.v5_live_protocol', 'gpu_engine.private_team', 'gpu_engine.public_moves', 'gpu_engine.public_types',
            'test_v5_worker')


def _preload():
    import importlib
    for name in _PRELOAD:
        importlib.import_module(name)


def _lineage_of(model):
    """The December record with this (unit) model's vocabulary bindings, so export's lineage comparison reaches past the
    vocabularies to the declarations under test (a real December model carries the real record's)."""
    record = set_source.LINEAGES[DEC]._replace(category_vocabulary_binding=model.category_vocabulary_sha256,
                                               category_vocab_size=model.category_vocab_size,
                                               label_vocabulary_sha256=model.label_vocabulary.sha256)
    return mock.patch.object(set_source, 'LINEAGES', MappingProxyType({DEC: record}))

def _hex_or_none(value):
    """True for an absent calculator commitment or an exact sha256 hex str (the fixtures that build a run declaration)."""
    return value is None or (type(value) is str and len(value) == 64 and all(c in '0123456789abcdef' for c in value))


class _Stop(Exception):
    pass


def _engine_revision():
    """The GPU engine's mechanics revision: every device entry point refuses any other, and an undeclared one, by name."""
    from gpu_engine.mechanics_pin import ENGINE_MECHANICS_REVISION
    return ENGINE_MECHANICS_REVISION


class RegistryReadTests(unittest.TestCase):
    """Every lookup PR 2 adds reads the lineage record through set_source.lineage(), which refuses a tampered entry."""
    def test_a_tampered_record_is_refused_by_every_lookup(self):
        record = set_source.LINEAGES[DEC]
        tampered = record._replace(category_vocab_size=True)
        lookups = {'law_inputs': lambda: set_source.law_inputs(DEC),
                   'name_of_source_hash': lambda: set_source.name_of_source_hash(record.source_hash),
                   'name_of_label_vocabulary': lambda: set_source.name_of_label_vocabulary(record.label_vocabulary_sha256),
                   'set_generator': lambda: set_source.set_generator(DEC)}
        for label, call in lookups.items():
            with self.subTest(lookup=label), mock.patch.object(set_source, 'LINEAGES', MappingProxyType({DEC: tampered})):
                with self.assertRaises(ValueError) as caught:
                    call()
                self.assertIn('is not an intact record of its pin', str(caught.exception))

    def test_the_lookups_find_the_december_record(self):
        record = set_source.LINEAGES[DEC]
        self.assertEqual(set_source.name_of_source_hash(record.source_hash), DEC)
        self.assertEqual(set_source.name_of_label_vocabulary(record.label_vocabulary_sha256), DEC)
        self.assertIsNone(set_source.name_of_source_hash('f5a5265143d423af'))
        self.assertIsNone(set_source.name_of_label_vocabulary('0' * 64))
        self.assertEqual(set_source.law_inputs(DEC), (record.k1_prior_sha256, record.source_hash))


class ContractAdversaryTests(unittest.TestCase):
    """WORKER-RULES validator rules 6 and 7 for the declared actor contract (a frozen dataclass that predates this change,
    so it can be changed in place): every public reader of a declared contract's set-source fields re-validates the
    contract first, and each malformed contract below is refused with ValueError (SetSourceError is one) by each of them:
    never another exception type, never a returned value."""

    def readers(self):
        from gpu_engine import v5_live_protocol as protocol
        def load_factory(contract):
            with mock.patch('gpu_engine.v5_model.load', return_value=(None, None, {})), \
                    mock.patch.object(protocol, 'take_declaration', side_effect=_past('declaration taken')):
                return protocol.load_factory('/unit/a.npz', catalog=None, contract=contract, expected_archive_sha256='a' * 64,
                                             expected_checkpoint_sha256='b' * 64, expected_category_vocabulary_sha256='c' * 64,
                                             expected_label_vocabulary_sha256='d' * 64, enable_v5=True, expected_set_source=DEC)
        from pokezero.live_protocol_actor import ActorContract
        good = lambda: ActorContract.for_set_source(DEC)
        return {'identity': lambda c: c.identity(), 'namespace': lambda c: c.namespace,
                'require_set_source_fields': lambda c: c.require_set_source_fields(), 'load_factory': load_factory,
                '== (left)': lambda c: c == good(), '== (right)': lambda c: good() == c,
                '!= (left)': lambda c: c != good(), '!= (right)': lambda c: good() != c,
                'hash': lambda c: hash(c), 'dictionary key': lambda c: {good(): 'registered'}.get(c),
                'set membership': lambda c: c in {good()}}

    def malformed(self):
        from collections import UserString
        from pokezero.live_protocol_actor import ActorContract
        record = set_source.LINEAGES[DEC]
        def changed(**fields):
            contract = ActorContract.for_set_source(DEC)
            for name, value in fields.items():
                object.__setattr__(contract, name, value)
            return contract
        return {'a str-like set source': lambda: changed(set_source=UserString(DEC)),
                'a bool set source': lambda: changed(set_source=True),
                'the default named as a set source': lambda: changed(set_source='pinned'),
                'an unregistered set source': lambda: changed(set_source='sets-00000000'),
                "April's source": lambda: changed(belief_set_source_hash='f5a5265143d423af'),
                'a str-like source': lambda: changed(belief_set_source_hash=UserString(record.source_hash)),
                'another vocabulary': lambda: changed(category_vocab_sha256='a' * 64),
                'a bool size': lambda: changed(categorical_vocab_size=True),
                'a float size': lambda: changed(categorical_vocab_size=float(record.category_vocab_size)),
                'the champion size': lambda: changed(categorical_vocab_size=916),
                'vars().update': lambda: (lambda c: (vars(c).update(category_vocab_sha256='b' * 64), c)[1])(ActorContract.for_set_source(DEC))}

    def test_every_reader_refuses_every_malformed_declared_contract(self):
        for label, make in self.malformed().items():
            for reader, call in self.readers().items():
                with self.subTest(contract=label, reader=reader):
                    try:
                        value = call(make())
                    except ValueError:
                        continue
                    except Exception as error:   # noqa: BLE001 - the point of the test
                        self.fail(f'{reader} <- {label}: raised {type(error).__name__}, not a refusal: {error}')
                    self.fail(f'{reader} <- {label}: returned {value!r} instead of refusing')

    def test_the_intact_declared_and_undeclared_contracts_pass(self):
        from pokezero.live_protocol_actor import ActorContract
        declared = ActorContract.for_set_source(DEC)
        self.assertEqual(declared.identity()['set_source'], DEC)
        champion = ActorContract.champion()
        self.assertNotIn('set_source', champion.identity())
        self.assertEqual(champion.namespace, ActorContract.champion().namespace)

    def test_no_contract_method_answers_for_a_foreign_receiver_or_a_subclass(self):
        """Rule 9b: every method of the contract calls the defining class's validation by name."""
        import dataclasses
        from pokezero.live_protocol_actor import ActorContract
        good = ActorContract.for_set_source(DEC)
        methods = {'require_set_source_fields': lambda c: ActorContract.require_set_source_fields(c),
                   'identity': lambda c: ActorContract.identity(c), 'namespace': lambda c: ActorContract.namespace.fget(c),
                   '__eq__': lambda c: ActorContract.__eq__(c, good), '__ne__': lambda c: ActorContract.__ne__(c, good),
                   '__hash__': lambda c: ActorContract.__hash__(c)}
        foreign = {'None': None, 'a namespace of the same fields': NS(**{f.name: getattr(good, f.name)
                                                                          for f in dataclasses.fields(good)})}

        class Lying(ActorContract):
            def require_set_source_fields(self):   # waves a malformed contract through
                return None

            def identity(self):                    # and answers with the registered contract's identity
                return ActorContract.identity(good)

            __hash__ = ActorContract.__hash__

        lying = object.__new__(Lying)   # built without __post_init__, which would refuse a subclass at once
        for f in dataclasses.fields(good):
            object.__setattr__(lying, f.name, getattr(good, f.name))
        object.__setattr__(lying, 'categorical_vocab_size', 916)   # malformed for its declared set source
        with self.assertRaisesRegex(ValueError, 'exactly an ActorContract'):
            Lying(**{f.name: getattr(good, f.name) for f in dataclasses.fields(good)})
        cases = dict(foreign, **{'an overriding subclass': lying})
        for label, receiver in cases.items():
            for method, call in methods.items():
                with self.subTest(receiver=label, method=method):
                    try:
                        value = call(receiver)
                    except ValueError:
                        continue
                    except Exception as error:   # noqa: BLE001 - the point of the test
                        self.fail(f'{method} <- {label}: raised {type(error).__name__}, not a refusal: {error}')
                    self.fail(f'{method} <- {label}: returned {value!r} instead of refusing')
        for name, call in (('inherited namespace', lambda: lying.namespace), ('inherited !=', lambda: lying != good),
                           ('inherited hash', lambda: hash(lying)), ('dictionary lookup', lambda: {good: 1}.get(lying))):
            with self.subTest(case=name), self.assertRaises(ValueError):
                call()
        self.assertIs(ActorContract.__eq__(good, None), NotImplemented)
        self.assertTrue(good != None)   # noqa: E711 - a non-contract compares unequal, as before

    def test_intact_contracts_compare_and_hash_as_the_generated_dataclass_did(self):
        import dataclasses
        from pokezero.live_protocol_actor import ActorContract
        declared, again = ActorContract.for_set_source(DEC), ActorContract.for_set_source(DEC)
        champion = ActorContract.champion()
        self.assertTrue(declared == again and not declared != again)
        self.assertEqual(hash(declared), hash(again))
        self.assertEqual({declared: 'registered'}.get(again), 'registered')
        self.assertTrue(declared != champion and not declared == champion)
        self.assertEqual(champion, ActorContract.champion())
        values = lambda c: tuple(getattr(c, f.name) for f in dataclasses.fields(c))
        self.assertEqual(hash(champion), hash(values(champion)))
        self.assertIs(champion.__eq__(object()), NotImplemented)


class ContractTests(unittest.TestCase):
    def test_undeclared_contract_is_the_champion_byte_for_byte(self):
        from pokezero.live_protocol_actor import ActorContract, _canonical, _sha
        champion = ActorContract.champion()
        self.assertIsNone(champion.set_source)
        self.assertIs(type(ActorContract.for_set_source(None)), ActorContract)
        self.assertEqual(ActorContract.for_set_source(None), champion)
        self.assertNotIn('set_source', champion.identity())
        self.assertNotIn('mixture_training', champion.identity())
        self.assertEqual(champion.namespace, '7fa8eb235ed3a44363a40e7765af9505f4a0fadb71ca420c71f17767d61f42b4')
        self.assertEqual(champion.switch_legality, 'execution')   # the April convention, omitted from the identity
        legacy = {k: v for k, v in champion.__dict__.items()
                  if k not in ('self_moves', 'set_posterior_law', 'set_source', 'mechanics_revision',
                               'switch_legality', 'mixture_training')}
        self.assertEqual(champion.namespace, _sha(_canonical(legacy)))

    def test_declared_contract_takes_its_lineage_and_keeps_mechanics(self):
        from pokezero.live_protocol_actor import ActorContract
        champion = ActorContract.champion()
        record = set_source.LINEAGES[DEC]
        declared = ActorContract.for_set_source(DEC)
        self.assertEqual((declared.belief_set_source_hash, declared.category_vocab_sha256, declared.categorical_vocab_size,
                          declared.set_source),
                         (record.source_hash, record.category_vocabulary_sha256, record.category_vocab_size, DEC))
        self.assertEqual((declared.showdown_revision, declared.feature_masks, declared.checkpoint_sha256),
                         (champion.showdown_revision, champion.feature_masks, champion.checkpoint_sha256))
        self.assertEqual(declared.identity()['set_source'], DEC)
        self.assertNotEqual(declared.namespace, champion.namespace)

    def test_a_contract_naming_a_set_source_with_other_tables_is_refused(self):
        from pokezero.live_protocol_actor import ActorContract
        declared = ActorContract.for_set_source(DEC)
        for field, value in (('belief_set_source_hash', 'f5a5265143d423af'), ('category_vocab_sha256', 'a' * 64),
                             ('categorical_vocab_size', 916)):
            with self.subTest(field=field):
                with self.assertRaises(ValueError) as caught:
                    replace(declared, **{field: value})
                self.assertIn(f"set source '{DEC}' needs its lineage's source, vocabulary and size", str(caught.exception))
        with self.assertRaises(ValueError) as caught:
            replace(ActorContract.champion(), set_source='pinned')
        self.assertIn("'pinned' is never declared", str(caught.exception))


class LawTests(unittest.TestCase):
    def test_the_undeclared_law_hash_is_todays(self):
        from pokezero.posterior_law_flag import declaration, run_declaration
        from pokezero.set_posterior_tables import K1_PRIOR_SHA256
        for law in (2, 3):
            self.assertEqual(run_declaration(law), declaration(law, prior_sha256=K1_PRIOR_SHA256, source_binding='f5a5265143d423af'))
            self.assertEqual(run_declaration(law, None), run_declaration(law))
        self.assertEqual(run_declaration(None, DEC), (None, None))

    def test_a_declared_law_hash_binds_the_lineages_prior_and_source(self):
        from pokezero.posterior_law_flag import declaration, run_declaration
        record = set_source.LINEAGES[DEC]
        self.assertEqual(run_declaration(3, DEC), declaration(3, prior_sha256=record.k1_prior_sha256,
                                                              source_binding=record.source_hash))
        self.assertNotEqual(run_declaration(3, DEC), run_declaration(3))

    def test_k1_prior_reads_a_declared_sources_own_tables_only_with_every_default(self):
        from pokezero import set_posterior_tables as T
        source = NS(metadata=NS(source_hash=set_source.LINEAGES[DEC].source_hash), universes={})
        with mock.patch.object(set_source, 'declared_prior_inputs', side_effect=_Stop) as declared:
            with self.assertRaises(_Stop):
                T.k1_prior(source)
            declared.assert_called_once_with(source)
            declared.reset_mock()
        # Its result is what k1_prior reads: the declared table, contexts and recorded hash, never the default loaders.
        own = (NS(species={}), {'counts': {}}, T.LAW.prior_sha256({}))
        with mock.patch.object(set_source, 'declared_prior_inputs', return_value=own), \
                mock.patch.object(T, 'load_generator_weights', side_effect=AssertionError('the default tables were read')), \
                mock.patch.object(T, 'load_p1_contexts', side_effect=AssertionError('the default tables were read')):
            self.assertEqual(T.k1_prior(source), {})
        with mock.patch.object(set_source, 'declared_prior_inputs', return_value=own[:2] + ('0' * 64,)), \
                mock.patch.object(T, 'load_generator_weights', side_effect=AssertionError('the default tables were read')), \
                mock.patch.object(T, 'load_p1_contexts', side_effect=AssertionError('the default tables were read')):
            with self.assertRaises(ValueError) as caught:
                T.k1_prior(source)
            self.assertIn('the K1 prior does not reproduce its frozen hash', str(caught.exception))
        with mock.patch.object(set_source, 'declared_prior_inputs', side_effect=_Stop) as declared:
            table = NS(species={})
            T.k1_prior(source, table=table, contexts={'counts': {}}, expected_sha256=T.LAW.prior_sha256({}))
            declared.assert_not_called()

    def test_declared_prior_inputs_is_none_for_any_other_source(self):
        for value in ('f5a5265143d423af', 'other'):
            self.assertIsNone(set_source.declared_prior_inputs(NS(metadata=NS(source_hash=value))))


class CalculatorK1Tests(unittest.TestCase):
    def test_the_k1_tables_must_be_built_on_the_runs_set_source(self):
        from pokezero.v5_calc_model import check_k1_source
        record = set_source.LINEAGES[DEC]
        april = dict(source_hash='f5a5265143d423af', prior_sha256='p', sha256='t')
        december = dict(source_hash=record.source_hash, prior_sha256=record.k1_prior_sha256, sha256=record.k1_tables_sha256)
        check_k1_source(april, None)
        check_k1_source(december, DEC)
        with self.assertRaises(ValueError) as caught:
            check_k1_source(december, None)
        self.assertIn(f"built on source '{record.source_hash}', not on set source 'pinned'", str(caught.exception))
        with self.assertRaises(ValueError) as caught:
            check_k1_source(april, DEC)
        self.assertIn(f"not on set source '{DEC}'", str(caught.exception))
        for field in ('prior_sha256', 'sha256'):
            with self.subTest(field=field):
                with self.assertRaises(ValueError) as caught:
                    check_k1_source(dict(december, **{field: '0' * 64}), DEC)
                self.assertIn(f"not set source '{DEC}''s lineage tables", str(caught.exception))

    def test_the_calculator_build_refuses_k1_tables_of_another_source_first(self):
        from pokezero import v5_calc_model
        from test_declared_binding import _k1_payload, _lineage, _patched
        record = set_source.LINEAGES[DEC]
        stub = dict(source_hash=record.source_hash, prior_sha256=record.k1_prior_sha256, sha256=record.k1_tables_sha256)
        with mock.patch('pokezero.v5_worker._record', side_effect=_Stop) as read:
            with self.assertRaises(ValueError) as caught:
                v5_calc_model.build(_SealedDict(), None, stub)
            self.assertIn("not on set source 'pinned'", str(caught.exception))
            # a declared run: a stub that only names the lineage's digests is refused by content, before anything is read
            with self.assertRaises(ValueError) as caught:
                v5_calc_model.build({'category_vocabulary': {}}, None, stub, set_source=DEC)
            self.assertIn('the K1 class tables are not a complete payload', str(caught.exception))
            read.assert_not_called()
            k1 = _k1_payload()
            with _patched(_lineage(k1['sha256'])), self.assertRaises(_Stop):   # tables whose content is the lineage's pass
                v5_calc_model.build({'category_vocabulary': {}}, None, k1, set_source=DEC)

    def test_a_declared_law_k1_declaration_binds_the_lineage_prior(self):
        from pokezero.v5_calc_model import k1_declaration
        from pokezero.posterior_law_flag import run_declaration
        from test_declared_binding import _k1_payload, _lineage, _patched
        k1 = _k1_payload()
        with _patched(_lineage(k1['sha256'])):
            self.assertEqual(k1_declaration(k1, set_posterior_law=3, set_source=DEC)['law_sha256'], run_declaration(3, DEC)[1])
            with self.assertRaises(ValueError) as caught:
                k1_declaration(k1, set_posterior_law=3)
            self.assertIn('different prior than the declared law reads', str(caught.exception))
            self.assertEqual(k1_declaration(k1), k1_declaration(k1, set_source=DEC))   # law off: the declaration is unchanged

def _synthetic_lineage(vocab, labels, contract):
    from pokezero.v5_phasec import category_binding
    from pokezero.live_protocol_actor import _vocab_sha
    return SetSourceLineage(lineage='unit-1', pin=DEC, pin_sha256='1' * 64, source_hash='c77b19b6990ed2e5',
                            source_rows_sha256='2' * 64, source_payload_sha256='3' * 64, k1_prior_sha256='4' * 64,
                            k1_tables_sha256='5' * 64, category_vocabulary_sha256=_vocab_sha(vocab),
                            category_vocabulary_binding=category_binding(vocab), category_vocab_size=vocab.size,
                            label_vocabulary_sha256=labels.sha256)


class PlanAndRuntimeTests(unittest.TestCase):
    """The worker's bound-artifact fixture (test_v5_worker) with a synthetic lineage for its vocabularies."""

    def setUp(self):
        import test_v5_worker as fx
        self.fx = fx
        self.authored = fx.WorkerTests()
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.recipe, self.contract, self.document, self.runtime_record, self.runtime = self.authored.fixture(self.root)

    def lineage_patch(self):
        from pokezero.category_vocab import CategoryVocabulary
        from test_v5_contract import vocabulary
        vocab = CategoryVocabulary(tuple('unit' + str(i) for i in range(111)), 16, {})
        record = _synthetic_lineage(vocab, vocabulary(), self.contract)
        return record, mock.patch.object(set_source, 'LINEAGES', MappingProxyType({DEC: record}))

    def declared_runtime(self, record, *, name=DEC, vocab_source=DEC):
        vocab = json.loads(Path(self.runtime['category_vocabulary']['path']).read_bytes())
        document = dict(tokens=vocab['tokens'], oov_buckets=vocab['oov_buckets'], aliases=vocab['aliases'],
                        category_vocab_sha256=record.category_vocabulary_sha256, source_hash=record.source_hash)
        set_source.write_declaration(document, vocab_source)
        category = self.fx.record(self.root / f'vocabulary-{name}-{vocab_source}.json', document)
        runtime = dict(self.runtime, category_vocabulary=category,
                       **({} if name is None else {'set_source': dict(name=name, root='/unit/december')}))
        return self.fx.record(self.root / f'runtime-{name}-{vocab_source}.json', runtime)

    def test_undeclared_manifest_carries_no_key(self):
        manifest = self.recipe.manifest()
        self.assertNotIn('set_source', manifest)
        self.assertNotIn('set_source_sha256', manifest)

    def test_declared_plan_round_trips_with_its_runtime(self):
        record, patch = self.lineage_patch()
        with patch:
            on = replace(self.recipe, set_source=DEC)
            manifest = on.manifest()
            self.assertEqual((manifest['set_source'], manifest['set_source_sha256']), (DEC, record.sha256))
            self.assertEqual({k: v for k, v in manifest.items() if k not in ('set_source', 'set_source_sha256')},
                             self.recipe.manifest())
            document = self.fx.record(self.root / 'plan-declared.json', manifest)
            loaded = self.authored.load(document, self.declared_runtime(record), self.contract).plan
            self.assertEqual(loaded, on)

    def test_the_plans_calculator_commitment_is_declared_only_beside_a_declaration_and_is_exact(self):
        """Plan.__post_init__: v5_calc_sha256 needs a declared set source or mechanics revision, and is an exact
        lowercase sha256 hex str."""
        from collections import UserString
        record, patch = self.lineage_patch()
        with patch:
            with self.assertRaisesRegex(ValueError, 'plan: v5_calc_sha256 is declared only beside a set source or '
                                                    'mechanics revision'):
                replace(self.recipe, v5_calc_sha256='a' * 64)
            for bad in ('A' * 64, 'a' * 63, b'a' * 64, UserString('a' * 64), 7):
                with self.subTest(value=bad), self.assertRaisesRegex(ValueError, 'plan: v5_calc_sha256 is a sha256 hex str'):
                    replace(self.recipe, set_source=DEC, v5_calc_sha256=bad)
            self.assertEqual(replace(self.recipe, set_source=DEC, v5_calc_sha256='a' * 64).v5_calc_sha256, 'a' * 64)

    def test_the_worker_gives_the_phase_c_builder_both_declarations(self):
        """v5_worker's plan admission hands the Phase C builder the set source AND the mechanics revision the run
        declares, so the recipe it compares with is built under both (never re-derived without one)."""
        from pokezero import v5_phasec as phase
        record, patch = self.lineage_patch()
        seen = []
        def spy(original):
            def bound(*args, **kwargs):
                seen.append((kwargs.get('set_source'), kwargs.get('mechanics_revision')))
                return original(*args, **kwargs)
            return bound
        with patch, _registered(REV), \
                mock.patch.object(phase, 'bind_plan', spy(phase.bind_plan)), \
                mock.patch.object(phase, 'bind_campaign_plan', spy(phase.bind_campaign_plan)):
            manifest = replace(self.recipe, set_source=DEC, mechanics_revision=REV).manifest()
            document = self.fx.record(self.root / 'plan-mechanics.json', manifest)
            try:
                self.authored.load(document, self.declared_runtime(record), self.contract)
            except ValueError:
                pass   # the runtime here declares no mechanics revision; only what the builder was given is checked
        self.assertIn((DEC, REV), seen)

    def test_a_stale_lineage_digest_in_the_plan_is_refused(self):
        record, patch = self.lineage_patch()
        with patch:
            manifest = dict(replace(self.recipe, set_source=DEC).manifest(), set_source_sha256='a' * 64)
            document = self.fx.record(self.root / 'plan-stale.json', manifest)
            with self.assertRaisesRegex(ValueError, 'full original plan differs'):
                self.authored.load(document, self.declared_runtime(record), self.contract)

    def test_a_runtime_on_another_set_source_than_the_plan_is_refused_by_name(self):
        record, patch = self.lineage_patch()
        with patch:
            declared = self.fx.record(self.root / 'plan-d.json', replace(self.recipe, set_source=DEC).manifest())
            with self.assertRaises(ValueError) as caught:
                self.authored.load(self.document, self.declared_runtime(record), self.contract)
            self.assertIn(f"runtime: built on set source '{DEC}', but this consumer is built on 'pinned'", str(caught.exception))
            with self.assertRaises(ValueError) as caught:
                self.authored.load(declared, self.runtime_record, self.contract)
            self.assertIn(f"runtime: built on set source 'pinned', but this consumer is built on '{DEC}'", str(caught.exception))

    def test_a_vocabulary_document_of_another_set_source_is_refused(self):
        record, patch = self.lineage_patch()
        with patch:
            declared = self.fx.record(self.root / 'plan-v.json', replace(self.recipe, set_source=DEC).manifest())
            with self.assertRaises(ValueError) as caught:
                self.authored.load(declared, self.declared_runtime(record, vocab_source=None), self.contract)
            self.assertIn('complete exact runtime declaration fields required', str(caught.exception))
            changed = record._replace(category_vocabulary_binding='9' * 64)
            with mock.patch.object(set_source, 'LINEAGES', MappingProxyType({DEC: changed})):
                with self.assertRaises(ValueError) as caught:
                    self.authored.load(declared, self.declared_runtime(record), self.contract)
            self.assertIn(f"set source '{DEC}': the category vocabulary's rows, spare rows or aliases differ from its lineage",
                          str(caught.exception))
            other = record._replace(pin='sets-00000000')
            with mock.patch.object(set_source, 'LINEAGES', MappingProxyType({DEC: record, 'sets-00000000': other})):
                with self.assertRaises(ValueError) as caught:
                    self.authored.load(declared, self.declared_runtime(record, vocab_source='sets-00000000'), self.contract)
            self.assertIn(f"category vocabulary: built on set source 'sets-00000000', but this consumer is built on '{DEC}'",
                          str(caught.exception))

    def test_the_v5_trainer_and_python_routes_refuse_a_declared_plan(self):
        from pokezero import v5_run, v5_worker as w, v5_python_backend as python
        record, patch = self.lineage_patch()
        with patch:
            on = replace(self.recipe, set_source=DEC)
            with self.assertRaises(v5_run.MissingDependency) as caught:
                v5_run._run(on, self.root / 'run', backend=None)
            self.assertIn(f"declaring set source '{DEC}' trains on the V2 fused route only", str(caught.exception))
        inputs = _Sealed(plan=NS(self_moves=False, set_posterior_law=None, set_source=DEC, pool_sha256='p' * 64))
        from gpu_engine.mechanics_guard import EngineMechanicsMismatch
        # The device-table route refuses a plan without the engine's mechanics revision by name, before its own checks.
        with self.assertRaisesRegex(EngineMechanicsMismatch, r'v5_worker\.prepare_runtime: .*undeclared mechanics revision'):
            w.prepare_runtime(inputs)
        on_engine = _Sealed(plan=NS(self_moves=False, set_posterior_law=None, set_source=DEC,
                                    mechanics_revision=_engine_revision(), pool_sha256='p' * 64))
        with self.assertRaisesRegex(ValueError, 'declaring a set source collects on the device route only'):
            w.prepare_runtime(on_engine)
        with self.assertRaisesRegex(ValueError, 'declaring a set source collects on the device route only'):
            python.prepare(inputs)
        declared_runtime = dict(self.runtime, set_source=dict(name=DEC, root='/unit/december'))
        with self.assertRaisesRegex(EngineMechanicsMismatch, r'v5_worker\._prepare_runtime: .*undeclared mechanics revision'):
            w._prepare_runtime(declared_runtime, {}, expected_pool_sha256='p' * 64)
        with self.assertRaisesRegex(ValueError, 'declaring a set source collects on the device route only'):
            w._prepare_runtime(dict(declared_runtime, mechanics_revision=_engine_revision()), {}, expected_pool_sha256='p' * 64)


def _frozen_as_compile_encoder_freezes(dex):
    """``dex`` frozen exactly as v4_encoder.compile_encoder freezes the serving catalog's dex."""
    from dataclasses import replace
    from types import MappingProxyType
    from pokezero.dex import ShowdownDex
    return ShowdownDex(
        MappingProxyType({k: replace(v, boosts=MappingProxyType(dict(v.boosts))) for k, v in dex.moves.items()}),
        MappingProxyType({k: replace(v, base_stats=MappingProxyType(dict(v.base_stats))) for k, v in dex.species.items()}),
        MappingProxyType({k: MappingProxyType(dict(v)) for k, v in dex.type_chart.items()}))


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class DeviceRuntimeTests(unittest.TestCase):
    def inputs(self, *, plan_source=DEC, runtime_source=DEC):
        # The device route admits only the engine's mechanics revision (refusing an undeclared one by name), so the plan,
        # the runtime and its mechanics checkout declare it; the set-source checks below are then the ones exercised.
        from pokezero import mechanics_revision
        engine = _engine_revision()
        runtime = dict(showdown=dict(root='/unit/showdown', compiled_tree_sha256='d' * 64, commit=engine),
                       constructor_pool=dict(path='/unit/pool.npz', sha256='p' * 64), source_commit='s' * 40)
        mechanics_revision.write_declaration(runtime, engine)
        if runtime_source is not None:
            runtime['set_source'] = dict(name=runtime_source, root='/unit/december')
        return NS(runtime=runtime, plan=NS(pool_sha256='p' * 64, set_source=plan_source, mechanics_revision=engine),
                  vocabulary=dict(tokens=['a'], oov_buckets=1, aliases={}))

    def test_an_undeclared_mechanics_revision_is_refused_by_name(self):
        from gpu_engine.mechanics_guard import EngineMechanicsMismatch
        from pokezero import v5_worker as w
        inputs = self.inputs()
        undeclared = NS(runtime={k: v for k, v in inputs.runtime.items() if k != 'mechanics_revision'},
                        plan=NS(pool_sha256='p' * 64, set_source=DEC), vocabulary=inputs.vocabulary)
        with mock.patch.object(w, 'declared_tables', side_effect=_past('declared tables built')), \
                self.assertRaisesRegex(EngineMechanicsMismatch, r'v5_worker\.prepare_device_runtime runtime: .*undeclared'):
            w.prepare_device_runtime(undeclared)

    def test_a_runtime_on_another_set_source_is_refused(self):
        from pokezero import v5_worker as w
        with mock.patch.object(w, 'declared_tables', side_effect=_past('declared tables built')), \
                mock.patch('pokezero.randbat.load_gen3_randbat_source_cached', side_effect=_past('source loaded')), \
                self.assertRaises(ValueError) as caught:
            w.prepare_device_runtime(self.inputs(runtime_source=None))
        self.assertIn(f"runtime: built on set source 'pinned', but this consumer is built on '{DEC}'", str(caught.exception))

    def test_a_pool_drawn_by_another_generator_is_refused(self):
        from pokezero import v5_worker as w
        record = set_source.LINEAGES[DEC]
        source = NS(metadata=NS(source_hash=record.source_hash))
        pool = NS(metadata=lambda: dict(compiled_tree=dict(sha256='d' * 64)))
        with (mock.patch.object(w, 'verify_mechanics_checkout', return_value=NS(dex=object())),
              mock.patch('pokezero.declared_binding.checked_dex', return_value=object()),
              mock.patch.object(w, 'declared_tables', return_value=NS(world=NS(source=source))),
              mock.patch('pokezero.dex.load_showdown_dex_cached', return_value=object()),
              mock.patch('gpu_engine.public_belief.compile_source', return_value=object()),
              mock.patch('gpu_engine.v4_encoder.compile_encoder', return_value=object()),
              mock.patch('gpu_engine.source_provenance.load_constructor_pool', return_value=pool),
              mock.patch('gpu_engine.source_provenance._pool', return_value=dict(pool_sha256='p' * 64)),
              mock.patch('gpu_engine.v5_device_backend.prepare', side_effect=_past('device tables prepared'))):
            with self.assertRaises(ValueError) as caught:
                w.prepare_device_runtime(self.inputs())
        self.assertIn(f"constructor pool: drawn by generator None, not by the declared set source '{DEC}'", str(caught.exception))

    def test_an_undeclared_device_runtime_refuses_by_name_before_reading_pool(self):
        """On the December GPU engine, an undeclared device runtime is refused by EngineMechanicsMismatch
        at entry before opening any pool (declared pool-generator mismatches remain covered by
        test_a_pool_from_another_generator_is_refused)."""
        from gpu_engine.mechanics_guard import EngineMechanicsMismatch
        from pokezero import v5_worker as w
        from pokezero.live_protocol_actor import ActorContract
        source = NS(metadata=NS(source_hash=ActorContract.champion().belief_set_source_hash))
        obj = set_source.set_generator(DEC)
        for header in ({'set_generator': dict(obj), 'set_generator_sha256': set_source.set_generator_sha256(obj)},
                       {'set_generator': dict(obj)}, {'set_generator_sha256': set_source.set_generator_sha256(obj)}):
            with self.subTest(keys=sorted(header)):
                pool = NS(metadata=lambda header=header: dict(compiled_tree=dict(sha256='d' * 64), **header))
                base = self.inputs(plan_source=None, runtime_source=None)
                undeclared = NS(runtime={k: v for k, v in base.runtime.items() if k != 'mechanics_revision'},
                                plan=NS(pool_sha256='p' * 64, set_source=None), vocabulary=base.vocabulary)
                with (mock.patch.object(w, 'verify_mechanics_checkout', side_effect=_past('checkout verified')),
                      mock.patch.object(w, 'declared_tables', return_value=None),   # undeclared: no declared tables
                      mock.patch('pokezero.randbat.load_gen3_randbat_source_cached', return_value=source),
                      mock.patch('pokezero.dex.load_showdown_dex_cached', return_value=object()),
                      mock.patch('gpu_engine.public_belief.compile_source', return_value=object()),
                      mock.patch('gpu_engine.v4_encoder.compile_encoder', return_value=object()),
                      mock.patch('gpu_engine.source_provenance.load_constructor_pool', return_value=pool),
                      mock.patch('gpu_engine.source_provenance._pool', return_value=dict(pool_sha256='p' * 64)),
                      mock.patch('gpu_engine.v5_device_backend.prepare', side_effect=_past('device tables prepared'))):
                    with self.assertRaisesRegex(EngineMechanicsMismatch, r'v5_worker\.prepare_device_runtime runtime: .*undeclared'):
                        w.prepare_device_runtime(undeclared)

    def test_a_declared_source_that_is_not_the_lineages_is_refused(self):
        from pokezero import v5_worker as w
        source = NS(metadata=NS(source_hash='f5a5265143d423af'))
        with (mock.patch.object(w, 'verify_mechanics_checkout', return_value=NS(dex=object())),
              mock.patch('pokezero.declared_binding.checked_dex', return_value=object()),
              mock.patch.object(w, 'declared_tables', return_value=NS(world=NS(source=source))),
              mock.patch('pokezero.dex.load_showdown_dex_cached', return_value=object()),
              mock.patch('gpu_engine.public_belief.compile_source', side_effect=_past('belief source compiled'))):
            with self.assertRaises(ValueError) as caught:
                w.prepare_device_runtime(self.inputs())
        self.assertIn(f"set source '{DEC}': the loaded belief source is not its lineage's", str(caught.exception))

    def test_the_runtimes_vocabulary_must_be_the_rebuilt_one(self):
        from pokezero import v5_worker as w
        built = NS(tokens=('a',), oov_buckets=1, aliases={})
        tables = NS(category_vocabulary=built, world=NS(source=None))
        runtime = dict(showdown=dict(root='/unit/showdown'), set_source=dict(name=DEC, root='/unit/december'))
        checkout = NS(root=str(Path('/unit/showdown').resolve()), dex=object())
        verified = object()
        with mock.patch.object(set_source, 'load', return_value=tables) as load, \
                mock.patch('pokezero.declared_binding.check_association', side_effect=lambda c, r, **_: c), \
                mock.patch('pokezero.declared_binding.checked_dex', return_value=verified) as checked, \
                mock.patch('pokezero.declared_binding.checked_node', return_value='/verified/node'), \
                mock.patch('gpu_engine.device_set_posterior.register_source') as register:
            self.assertIs(w.declared_tables(runtime, dict(tokens=['a'], oov_buckets=1, aliases={}), checkout=checkout), tables)
            register.assert_called_once()
            # a copy of the verifier's dex (declared_binding.checked_dex), never the object's field nor a cached one
            self.assertIs(load.call_args.kwargs['dex'], verified)
            self.assertIs(checked.call_args.args[0], checkout)
            with self.assertRaises(ValueError) as caught:
                w.declared_tables(runtime, dict(tokens=['b'], oov_buckets=1, aliases={}), checkout=checkout)
        self.assertIn(f"set source '{DEC}': the runtime's category vocabulary is not the one its lineage builds",
                      str(caught.exception))
        self.assertIsNone(w.declared_tables(dict(showdown=dict(root='/x')), {}))

    def test_the_node_that_ran_the_build_is_checked_again_after_it(self):
        """declared_tables re-checks the verified Node executable after the build that ran it: an executable replaced
        between the check before the run and the run is refused there."""
        from pokezero import v5_worker as w
        from pokezero.declared_binding import DeclaredBindingError
        built = NS(tokens=('a',), oov_buckets=1, aliases={})
        runtime = dict(showdown=dict(root='/unit/showdown'), set_source=dict(name=DEC, root='/unit/december'))
        checkout = NS(root=str(Path('/unit/showdown').resolve()), dex=object())
        replaced = DeclaredBindingError('the declared Node executable changed since the checkout was verified')
        with mock.patch.object(set_source, 'load', return_value=NS(category_vocabulary=built, world=NS(source=None))), \
                mock.patch('pokezero.declared_binding.check_association', side_effect=lambda c, r, **_: c), \
                mock.patch('pokezero.declared_binding.checked_dex', return_value=object()), \
                mock.patch('pokezero.declared_binding.checked_node', side_effect=['/verified/node', replaced]) as node, \
                mock.patch('gpu_engine.device_set_posterior.register_source', side_effect=_past('tables registered')):
            with self.assertRaises(DeclaredBindingError) as caught:
                w.declared_tables(runtime, dict(tokens=['a'], oov_buckets=1, aliases={}), checkout=checkout)
        self.assertIn('changed since the checkout was verified', str(caught.exception))
        self.assertEqual(node.call_count, 2)


def _archive(path, metadata):
    import numpy as np
    blob = io.BytesIO()
    np.savez_compressed(blob, metadata_json=np.frombuffer(json.dumps(metadata, sort_keys=True).encode(), np.uint8))
    Path(path).write_bytes(blob.getvalue())
    return hashlib.sha256(blob.getvalue()).hexdigest()


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class ArchiveTests(unittest.TestCase):
    """The choke point: gpu_engine.v5_model.load refuses an archive whose set source is not the caller's, naming both."""

    def load(self, metadata, expected):
        from gpu_engine import v5_model
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'actor.npz'
            digest = _archive(path, metadata)
            return v5_model.load(path, expected_archive_sha256=digest, expected_checkpoint_sha256='b' * 64,
                                 expected_category_vocabulary_sha256='c' * 64, expected_label_vocabulary_sha256='d' * 64,
                                 enable_v5=True, **({} if expected is None else dict(expected_set_source=expected)))

    def test_a_declared_archive_is_refused_by_an_undeclared_loader_naming_both(self):
        declared = set_source.write_declaration({}, DEC)
        with self.assertRaises(ValueError) as caught:
            self.load(declared, None)
        self.assertIn(f"v5 actor archive: built on set source '{DEC}', but this consumer is built on 'pinned'",
                      str(caught.exception))

    def test_an_undeclared_archive_is_refused_by_a_declared_loader_naming_both(self):
        with self.assertRaises(ValueError) as caught:
            self.load({}, DEC)
        self.assertIn(f"v5 actor archive: built on set source 'pinned', but this consumer is built on '{DEC}'",
                      str(caught.exception))

    def test_a_matching_declaration_passes_the_choke_point(self):
        declared = set_source.write_declaration({}, DEC)
        with self.assertRaises(ValueError) as caught:   # the next check (the archive's other fields) is reached
            self.load(declared, DEC)
        self.assertNotIsInstance(caught.exception, SetSourceError)
        with self.assertRaises(ValueError) as caught:
            self.load({}, None)
        self.assertNotIsInstance(caught.exception, SetSourceError)

    def test_archive_set_source_reads_the_declaration(self):
        from gpu_engine.v5_live_protocol import archive_set_source
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'a.npz'
            _archive(path, set_source.write_declaration({}, DEC))
            self.assertEqual(archive_set_source(path), DEC)
            _archive(path, {})
            self.assertIsNone(archive_set_source(path))

    def test_take_declaration_refuses_another_set_source(self):
        from gpu_engine.v5_live_protocol import take_declaration
        from pokezero.live_protocol_actor import ActorContract
        record = set_source.LINEAGES[DEC]
        champion = ActorContract.champion()
        catalog = NS(source=NS(source_hash='f5a5265143d423af'), masks=NS(set_posterior_law=None, self_moves=False))
        with self.assertRaises(ValueError) as caught:
            take_declaration(set_source.write_declaration({}, DEC), contract=champion, catalog=catalog)
        self.assertIn(f"v5 serving contract: built on set source '{DEC}', but this consumer is built on 'pinned'",
                      str(caught.exception))
        declared = ActorContract.for_set_source(DEC)
        with self.assertRaises(ValueError) as caught:   # the declared contract on a catalog of another source
            take_declaration(set_source.write_declaration({}, DEC), contract=declared, catalog=catalog)
        self.assertIn(f"v5 serving catalog: its source is not set source '{DEC}''s", str(caught.exception))
        good = NS(source=NS(source_hash=record.source_hash), masks=NS(set_posterior_law=None, self_moves=False))
        self.assertEqual(take_declaration(set_source.write_declaration({}, DEC), contract=declared, catalog=good),
                         (declared, good))

    def issue(self, contract, *, real_dex=None, **change):
        """compile_declared_catalog with its inputs stubbed to pass (each stub is named for what it stands in for); any
        keyword in ``change`` replaces one input. Returns the issued catalog. ``real_dex``: a real ShowdownDex as the
        verifier's copy, hashed by the real dex_sha256, and the catalog's dex frozen as compile_encoder freezes it."""
        from gpu_engine import v5_live_protocol as protocol
        record = set_source.LINEAGES[DEC]
        Source = type('Gen3RandbatSource', (), {})
        source = Source()
        source.metadata = NS(source_hash=record.source_hash)
        Vocabulary = type('CategoryVocabulary', (), {})
        inputs = dict(checkout=NS(revision=contract.showdown_revision, dex='OBJECT_DEX'), source=source,
                      vocabulary=Vocabulary(), checkpoint_sha256='b' * 64)
        inputs.update(change)
        verified = 'VERIFIED_DEX' if real_dex is None else real_dex
        class _IssuedCatalog:
            pass
        issued = _IssuedCatalog()
        issued.dex = verified if real_dex is None else _frozen_as_compile_encoder_freezes(real_dex)
        issued.source = NS(source_hash=record.source_hash)
        digest = (mock.patch('pokezero.declared_binding.dex_sha256', side_effect=lambda dex: 'h:' + str(dex))
                  if real_dex is None else contextlib.nullcontext())
        with mock.patch('pokezero.declared_binding.check_checkout', side_effect=lambda c, **_: c), \
                mock.patch('pokezero.declared_binding.checked_dex', return_value=verified), \
                digest, \
                mock.patch('pokezero.randbat.Gen3RandbatSource', Source), \
                mock.patch('pokezero.category_vocab.CategoryVocabulary', Vocabulary), \
                mock.patch('pokezero.live_protocol_actor._vocab_sha', return_value=contract.category_vocab_sha256), \
                mock.patch.object(set_source, 'source_payload_sha256', return_value=record.source_payload_sha256), \
                mock.patch.object(set_source, 'vocabulary_identities', return_value=(
                    record.category_vocabulary_sha256, record.category_vocabulary_binding, record.category_vocab_size)), \
                mock.patch('gpu_engine.public_belief.compile_source', return_value='COMPILED'), \
                mock.patch('gpu_engine.v4_encoder.compile_encoder', return_value=issued) as compile_encoder:
            catalog = protocol.compile_declared_catalog(contract, **inputs)
        # compiled with the verifier's own copy of the dex (checked_dex), never the checkout object's field
        self.assertIs(compile_encoder.call_args.args[1], verified)
        return catalog

    def test_a_catalog_whose_dex_compile_encoder_froze_is_served(self):
        # Through load_factory with the REAL dex digest: the issuer hashed the verifier's unfrozen copy, and the catalog's
        # dex is frozen (MappingProxyType) by compile_encoder; it is served, and a changed frozen dex is refused.
        from gpu_engine import v5_live_protocol as protocol
        from pokezero.dex import ShowdownDex
        from pokezero.live_protocol_actor import ActorContract
        contract = ActorContract.for_set_source(DEC)
        catalog = self.issue(contract, real_dex=ShowdownDex(moves={}, species={},
                                                             type_chart={'Fire': {'Water': 1, 'Grass': 2}}))

        def load():
            with mock.patch('gpu_engine.v5_model.load', return_value=(None, None, {})), \
                    mock.patch('pokezero.declared_binding.check_checkout', side_effect=lambda c, **_: c), \
                    mock.patch('gpu_engine.v4_encoder.check_catalog', side_effect=lambda c: c), \
                    mock.patch.object(protocol, 'take_declaration', side_effect=_past('declaration taken')):
                protocol.load_factory('/unit/a.npz', catalog=catalog, contract=contract, expected_archive_sha256='a' * 64,
                                      expected_checkpoint_sha256='b' * 64, expected_category_vocabulary_sha256='c' * 64,
                                      expected_label_vocabulary_sha256='d' * 64, enable_v5=True, expected_set_source=DEC)
        with self.assertRaises(AssertionError) as reached:   # served: it reaches take_declaration
            load()
        self.assertIn('declaration taken', str(reached.exception))
        object.__setattr__(catalog, 'dex', _frozen_as_compile_encoder_freezes(
            ShowdownDex(moves={}, species={}, type_chart={'Fire': {'Water': 1, 'Grass': 1}})))
        with self.assertRaises(ValueError) as caught:
            load()
        self.assertIn("the declared catalog's dex was changed after it was issued", str(caught.exception))

    def test_a_declared_contract_is_served_only_on_a_catalog_the_module_issued_for_it(self):
        from gpu_engine import v5_live_protocol as protocol
        from pokezero.live_protocol_actor import ActorContract
        contract = ActorContract.for_set_source(DEC)
        def load(catalog, contract=contract):
            with mock.patch('gpu_engine.v5_model.load', return_value=(None, None, {})), \
                    mock.patch('pokezero.declared_binding.check_checkout', side_effect=lambda c, **_: c), \
                    mock.patch('pokezero.declared_binding.dex_sha256', side_effect=lambda dex: 'h:' + str(dex)), \
                    mock.patch('gpu_engine.v4_encoder.check_catalog', side_effect=lambda c: c), \
                    mock.patch.object(protocol, 'take_declaration', side_effect=_past('declaration taken')):
                protocol.load_factory('/unit/a.npz', catalog=catalog, contract=contract, expected_archive_sha256='a' * 64,
                                      expected_checkpoint_sha256='b' * 64, expected_category_vocabulary_sha256='c' * 64,
                                      expected_label_vocabulary_sha256='d' * 64, enable_v5=True, expected_set_source=DEC)
        # a caller-built catalog (here one that looks right) is refused before anything is taken from it
        with self.assertRaises(ValueError) as caught:
            load(NS(dex='VERIFIED_DEX', source=NS(source_hash=set_source.LINEAGES[DEC].source_hash)))
        self.assertIn('a declared contract is served only on a catalog compile_declared_catalog issued',
                      str(caught.exception))
        issued = self.issue(contract)
        with self.assertRaises(AssertionError) as reached:   # the issued catalog reaches take_declaration
            load(issued)
        self.assertIn('declaration taken', str(reached.exception))
        # issued for another contract (law 3): refused
        with self.assertRaises(ValueError) as caught:
            load(issued, contract=replace(contract, set_posterior_law=3))
        self.assertIn('the declared catalog was issued for another contract', str(caught.exception))
        # a contract whose law is not the run's stated law: refused before the catalog is looked at
        with self.assertRaises(ValueError) as caught:
            with mock.patch('gpu_engine.v5_model.load', return_value=(None, None, {})):
                protocol.load_factory('/unit/a.npz', catalog=issued, contract=contract, expected_archive_sha256='a' * 64,
                                      expected_checkpoint_sha256='b' * 64, expected_category_vocabulary_sha256='c' * 64,
                                      expected_label_vocabulary_sha256='d' * 64, enable_v5=True, expected_set_source=DEC,
                                      expected_set_posterior_law=3)
        self.assertIn("the contract's set_posterior_law None is not the expected 3", str(caught.exception))
        # its dex changed after issue: refused
        issued.dex = 'OTHER_DEX'
        with self.assertRaises(ValueError) as caught:
            load(issued)
        self.assertIn("the declared catalog's dex was changed after it was issued", str(caught.exception))

    def test_the_issuer_compiles_only_from_verified_inputs(self):
        from pokezero.live_protocol_actor import ActorContract
        contract = ActorContract.for_set_source(DEC)
        cases = {
            'a checkout at another revision': (dict(checkout=NS(revision='0' * 40, dex='VERIFIED_DEX')),
                                               "the verified checkout is not at the contract's Showdown revision"),
            'a source that is not a Gen3RandbatSource': (dict(source=NS(metadata=NS(source_hash='x'))),
                                                         'the belief source is exactly a Gen3RandbatSource'),
            'a vocabulary that is not a CategoryVocabulary': (dict(vocabulary=NS()),
                                                              "the category vocabulary is not the contract's"),
            'a checkpoint digest that is not exact': (dict(checkpoint_sha256=b'b' * 64),
                                                      'an exact sha256 checkpoint digest is required'),
        }
        for label, (change, needle) in cases.items():
            with self.subTest(case=label), self.assertRaises(ValueError) as caught:
                self.issue(contract, **change)
            self.assertIn(needle, str(caught.exception))
        with self.assertRaises(ValueError) as caught:
            self.issue(ActorContract.champion())
        self.assertIn('the contract declares neither a set source nor a mechanics revision', str(caught.exception))

    def test_load_factory_refuses_a_contract_on_another_set_source_than_expected(self):
        from gpu_engine import v5_live_protocol as protocol
        from pokezero.live_protocol_actor import ActorContract
        for contract, expected in ((ActorContract.champion(), DEC), (ActorContract.for_set_source(DEC), None)):
            with mock.patch('gpu_engine.v5_model.load', return_value=(None, None, {})) as load, \
                    mock.patch.object(protocol, 'take_declaration', side_effect=_past('declaration taken')), \
                    self.assertRaises(ValueError) as caught:
                protocol.load_factory('/unit/a.npz', catalog=None, contract=contract, expected_archive_sha256='a' * 64,
                                      expected_checkpoint_sha256='b' * 64, expected_category_vocabulary_sha256='c' * 64,
                                      expected_label_vocabulary_sha256='d' * 64, enable_v5=True, expected_set_source=expected)
            self.assertEqual(load.call_args.kwargs['expected_set_source'], expected)
            self.assertIn(f"v5 factory: the contract's set source {contract.set_source!r} is not the expected {expected!r}",
                          str(caught.exception))

    def test_a_contract_changed_after_construction_is_refused_at_its_use(self):
        from gpu_engine import v5_live_protocol as protocol
        from pokezero.live_protocol_actor import ActorContract
        changes = {'object.__setattr__': lambda c: object.__setattr__(c, 'belief_set_source_hash', 'f5a5265143d423af'),
                   'vars().update': lambda c: vars(c).update(categorical_vocab_size=916),
                   'vocabulary digest': lambda c: object.__setattr__(c, 'category_vocab_sha256', 'a' * 64)}
        for label, change in changes.items():
            contract = ActorContract.for_set_source(DEC)
            change(contract)
            with self.subTest(change=label), \
                    mock.patch('gpu_engine.v5_model.load', return_value=(None, None, {})), \
                    mock.patch.object(protocol, 'take_declaration', side_effect=_past('declaration taken')):
                with self.assertRaises(ValueError) as caught:
                    protocol.load_factory('/unit/a.npz', catalog=None, contract=contract, expected_archive_sha256='a' * 64,
                                          expected_checkpoint_sha256='b' * 64, expected_category_vocabulary_sha256='c' * 64,
                                          expected_label_vocabulary_sha256='d' * 64, enable_v5=True, expected_set_source=DEC)
                self.assertIn(f"set source '{DEC}' needs its lineage's source, vocabulary and size", str(caught.exception))
        self.assertEqual(ActorContract.for_set_source(DEC).belief_set_source_hash, set_source.LINEAGES[DEC].source_hash)

    def test_the_catalog_law_hash_uses_its_sources_prior(self):
        from gpu_engine.v5_live_protocol import catalog_law_declaration
        from pokezero.posterior_law_flag import run_declaration
        record = set_source.LINEAGES[DEC]
        for source_hash, name in (('f5a5265143d423af', None), (record.source_hash, DEC)):
            catalog = NS(source=NS(source_hash=source_hash), masks=NS(set_posterior_law=3))
            self.assertEqual(catalog_law_declaration(catalog), run_declaration(3, name))

    def test_mutated_issued_catalog_is_refused_by_check_catalog_before_recompilation(self):
        import jax.numpy as jnp
        import test_gpu_engine_v4_encoder as v4_fx
        from gpu_engine import v4_encoder, v5_live_protocol as protocol
        from pokezero import live_protocol_actor as live
        from pokezero.live_protocol_actor import ActorContract
        v4_fx.V4EncoderTests.setUpClass()
        base = set_source.LINEAGES[DEC]
        raw_source = replace(v4_fx.V4EncoderTests.public.source,
                             metadata=replace(v4_fx.V4EncoderTests.public.source.metadata, source_hash=base.source_hash))
        vocab = v4_fx.V4EncoderTests.vocab
        dex = v4_fx.V4EncoderTests.inputdex
        vocab_sha, vocab_binding, vocab_size = set_source.vocabulary_identities(vocab)
        record = base._replace(source_payload_sha256=set_source.source_payload_sha256(raw_source),
                               category_vocabulary_sha256=vocab_sha,
                               category_vocabulary_binding=vocab_binding,
                               category_vocab_size=vocab_size)
        with mock.patch.object(set_source, 'LINEAGES', MappingProxyType({DEC: record})):
            contract = replace(ActorContract.for_set_source(DEC),
                               feature_masks=tuple((k, v4_fx.V4EncoderTests.masks[k]) for k in live.MASK_NAMES))
            checkout = NS(revision=contract.showdown_revision)
            with mock.patch('pokezero.declared_binding.check_checkout', side_effect=lambda c, **_: c), \
                    mock.patch('pokezero.declared_binding.checked_dex', return_value=dex):
                catalog = protocol.compile_declared_catalog(
                    contract, checkout=checkout, source=raw_source, vocabulary=vocab, checkpoint_sha256='b' * 64)
            opposite = set_source.write_declaration({'self_moves': not contract.self_moves}, DEC)
            # Positive control: an intact issued catalog recompiles cleanly for opposite self_moves.
            taken, recompiled = protocol.take_declaration(opposite, contract=contract, catalog=catalog)
            self.assertIs(taken.self_moves, not contract.self_moves)
            self.assertIs(recompiled.masks.self_moves, not contract.self_moves)
            # Change SourceTables.device in place, keeping hash, species_names, variants and dex intact.
            changed_device = catalog.source.device._replace(pool=jnp.zeros_like(catalog.source.device.pool))
            object.__setattr__(catalog.source, 'device', changed_device)
            # 1) load_factory checks the issued catalog BEFORE take_declaration is entered.
            with mock.patch('gpu_engine.v5_model.load', return_value=(None, None, opposite)), \
                    mock.patch('pokezero.declared_binding.check_checkout', side_effect=lambda c, **_: c), \
                    mock.patch.object(protocol, 'take_declaration', side_effect=_past('declaration taken')):
                with self.assertRaisesRegex(ValueError, 'original encoder catalog edges required'):
                    protocol.load_factory(
                        '/unit/a.npz', catalog=catalog, contract=contract, expected_archive_sha256='a' * 64,
                        expected_checkpoint_sha256='b' * 64, expected_category_vocabulary_sha256='c' * 64,
                        expected_label_vocabulary_sha256='d' * 64, enable_v5=True, expected_set_source=DEC)
            # 2) load_factory with the real take_declaration refuses without recompiling.
            with mock.patch('gpu_engine.v5_model.load', return_value=(None, None, opposite)), \
                    mock.patch('pokezero.declared_binding.check_checkout', side_effect=lambda c, **_: c), \
                    mock.patch.object(v4_encoder, 'compile_encoder', side_effect=AssertionError('recompiled')) as recompile:
                with self.assertRaisesRegex(ValueError, 'original encoder catalog edges required'):
                    protocol.load_factory(
                        '/unit/a.npz', catalog=catalog, contract=contract, expected_archive_sha256='a' * 64,
                        expected_checkpoint_sha256='b' * 64, expected_category_vocabulary_sha256='c' * 64,
                        expected_label_vocabulary_sha256='d' * 64, enable_v5=True, expected_set_source=DEC)
                recompile.assert_not_called()
            # 3) Direct take_declaration with opposite self_moves refuses before recompiling.
            with mock.patch.object(v4_encoder, 'compile_encoder', side_effect=AssertionError('recompiled')) as recompile:
                with self.assertRaisesRegex(ValueError, 'original encoder catalog edges required'):
                    protocol.take_declaration(opposite, contract=contract, catalog=catalog)
                recompile.assert_not_called()

    def test_issued_catalog_record_is_dropped_on_gc_and_reused_id_is_refused(self):
        import gc
        import weakref
        from gpu_engine import v5_live_protocol as protocol
        from pokezero.live_protocol_actor import ActorContract
        contract = ActorContract.for_set_source(DEC)
        catalog = self.issue(contract)
        key = id(catalog)
        probe = weakref.ref(catalog)
        self.assertIn(key, protocol._ISSUED_CATALOGS)
        self.assertIsInstance(protocol._ISSUED_CATALOGS[key][0], weakref.ref)
        self.assertIs(protocol._ISSUED_CATALOGS[key][0](), catalog)
        saved_entry = protocol._ISSUED_CATALOGS[key]
        del catalog
        gc.collect()
        self.assertIsNone(probe())
        self.assertNotIn(key, protocol._ISSUED_CATALOGS)
        class _Replacement:
            pass
        replacement = _Replacement()
        replacement.dex = 'VERIFIED_DEX'
        replacement.source = NS(source_hash=set_source.LINEAGES[DEC].source_hash)
        def load(candidate):
            with mock.patch('gpu_engine.v5_model.load', return_value=(None, None, {})), \
                    mock.patch('pokezero.declared_binding.check_checkout', side_effect=lambda c, **_: c), \
                    mock.patch('pokezero.declared_binding.dex_sha256', side_effect=lambda dex: 'h:' + str(dex)), \
                    mock.patch('gpu_engine.v4_encoder.check_catalog', side_effect=lambda c: c), \
                    mock.patch.object(protocol, 'take_declaration', side_effect=_past('declaration taken')):
                protocol.load_factory(
                    '/unit/a.npz', catalog=candidate, contract=contract, expected_archive_sha256='a' * 64,
                    expected_checkpoint_sha256='b' * 64, expected_category_vocabulary_sha256='c' * 64,
                    expected_label_vocabulary_sha256='d' * 64, enable_v5=True, expected_set_source=DEC)
        # Even if a fresh object reuses the collected catalog's id (or lands on a stale dead-ref entry), it is refused.
        with mock.patch.dict(protocol._ISSUED_CATALOGS, {id(replacement): saved_entry}):
            with self.assertRaisesRegex(ValueError, 'a declared contract is served only on a catalog compile_declared_catalog issued'):
                load(replacement)
        with self.assertRaisesRegex(ValueError, 'a declared contract is served only on a catalog compile_declared_catalog issued'):
            load(replacement)

    def test_load_factory_refuses_hostile_contract_and_expectation_sentinels_before_comparing(self):
        from gpu_engine import v5_live_protocol as protocol
        from pokezero.live_protocol_actor import ActorContract
        class _Sentinel:
            def __eq__(self, other):
                raise RuntimeError('compared')
            def __ne__(self, other):
                raise RuntimeError('compared')
        def load(contract, **extra):
            with mock.patch('gpu_engine.v5_model.load', return_value=(None, None, {})), \
                    mock.patch.object(protocol, 'take_declaration', side_effect=_past('declaration taken')):
                protocol.load_factory(
                    '/unit/a.npz', catalog=None, contract=contract, expected_archive_sha256='a' * 64,
                    expected_checkpoint_sha256='b' * 64, expected_category_vocabulary_sha256='c' * 64,
                    expected_label_vocabulary_sha256='d' * 64, enable_v5=True, **extra)
        def mutated(field):
            c = ActorContract.for_set_source(DEC)
            object.__setattr__(c, field, _Sentinel())
            return c
        cases = (
            ('contract.set_source', lambda: load(mutated('set_source'), expected_set_source=DEC)),
            ('contract.mechanics_revision', lambda: load(mutated('mechanics_revision'), expected_set_source=DEC)),
            ('contract.set_posterior_law',
             lambda: load(mutated('set_posterior_law'), expected_set_source=DEC, expected_set_posterior_law=3)),
            ('expected_set_source', lambda: load(ActorContract.for_set_source(DEC), expected_set_source=_Sentinel())),
            ('expected_mechanics_revision',
             lambda: load(ActorContract.for_set_source(DEC), expected_set_source=DEC,
                          expected_mechanics_revision=_Sentinel())),
            ('expected_set_posterior_law',
             lambda: load(ActorContract.for_set_source(DEC), expected_set_source=DEC,
                          expected_set_posterior_law=_Sentinel())),
        )
        for label, call in cases:
            with self.subTest(case=label):
                try:
                    call()
                except Exception as error:   # the module's own refusal, never a sentinel's comparison
                    caught = error
                else:
                    caught = None
                self.assertIsInstance(caught, ValueError, f'not refused by name: {caught!r}')


@unittest.skipUnless(HAS_TORCH, 'requires torch')
class TrainerTests(unittest.TestCase):
    def test_checkpoint_records_and_resume_checks_the_set_source(self):
        import test_v2_trainer as tt
        from pokezero import v2_trainer as v2
        model, loss, train = tt.configurations()
        with tempfile.TemporaryDirectory() as directory:
            paths = {}
            # The declared checkpoint is made and exported under one December record carrying the unit model's vocabulary
            # bindings (the digest it records is that record's); the undeclared one under the real registry.
            lineage = lambda name: _lineage_of(model) if name is not None else contextlib.nullcontext()
            for name in (None, DEC):
                paths[name] = Path(directory) / f'{name}.pt'
                with lineage(name):
                    runtime = v2.create(model, loss, train, enable_v5=True, self_moves=True, set_source=name)
                    metadata = v2._v5_metadata(runtime)
                    self.assertEqual(set_source.read_declaration(metadata), set_source.run_declaration(name))
                    # save writes the declaration again, under the same record; a declared runtime only against its
                    # admitted plan's declaration
                    v2.save_checkpoint(paths[name], runtime, **({} if name is None else
                                                                 dict(run_declaration=(name, None, None, None))))
                if name is None:
                    self.assertFalse({'set_source', 'set_source_sha256'} & set(metadata))
            with lineage(DEC):
                self.assertEqual(v2.load_checkpoint(paths[DEC], enable_v5=True, set_source=DEC).set_source, DEC)
            self.assertIsNone(v2.load_checkpoint(paths[None], enable_v5=True).set_source)
            for path, name, recorded in ((paths[DEC], None, DEC), (paths[None], DEC, None)):
                with self.subTest(name=name):
                    with lineage(DEC), self.assertRaises(ValueError) as caught:
                        v2.load_checkpoint(path, enable_v5=True, set_source=name)
                    self.assertIn(f"checkpoint resume: built on set source '{recorded or 'pinned'}'", str(caught.exception))
            # The actor archive exported from each checkpoint carries exactly the checkpoint's declaration, given the
            # admitted run's declaration as the expectation; any other expectation (including none for a declared
            # checkpoint) is refused, naming both.
            import numpy as np
            for name in (None, DEC):
                other = DEC if name is None else None
                with self.subTest(expected=other, checkpoint=name):
                    with lineage(name), self.assertRaises(ValueError) as caught:
                        v2.export_actor(paths[name], Path(directory) / 'refused.npz', expected_self_moves=True,
                                        expected_set_source=other)
                    self.assertIn(f"v5 checkpoint export: built on set source '{name or 'pinned'}', but this consumer is built on "
                                  f"'{other or 'pinned'}'", str(caught.exception))
                out = Path(directory) / f'{name}.npz'
                with lineage(name):
                    # a declared checkpoint is exported only against the run's law too (here: off)
                    v2.export_actor(paths[name], out, expected_self_moves=True, expected_set_source=name,
                                    **({} if name is None else dict(expected_set_posterior_law=None)))
                with np.load(out) as archive:
                    metadata = json.loads(archive['metadata_json'].tobytes())
                with self.subTest(exported=name), lineage(name):
                    self.assertEqual(set_source.read_declaration(metadata), set_source.run_declaration(name))
                    if name is None:
                        self.assertFalse({'set_source', 'set_source_sha256'} & set(metadata))


class TrainingLaunchTests(unittest.TestCase):
    """A training launch declaring a set source must declare its mechanics revision: December sets on the champion's
    mechanics are constructible for tests of the mechanism, never admitted by the fused trainer."""

    def test_the_config_launch_refuses_a_set_source_without_mechanics_before_reading_anything(self):
        from gpu_engine import v2_fused
        with tempfile.TemporaryDirectory() as directory:
            config = Path(directory) / 'config.json'
            config.write_text(json.dumps({'set_source': DEC, 'runtime': {}, 'labels': {}, 'bank': {}}))
            args = NS(config=str(config), arm='B', iterations=1)
            with mock.patch('pokezero.v5_worker._record', side_effect=_past('runtime read')), \
                    self.assertRaises(ValueError) as caught:
                v2_fused.prepare(args)
        self.assertIn(f"training launch: set source '{DEC}' is declared without a mechanics revision", str(caught.exception))

    def test_the_declaration_launch_refuses_a_set_source_without_mechanics_before_preparing(self):
        from gpu_engine import v2_fused
        inputs = NS(plan=NS(set_source=DEC, mechanics_revision=None), runtime={}, gender_policy=None)
        args = NS(config=None, material=None, declaration='/unit/d.json', declaration_sha256='a' * 64, runtime='/unit/r.json',
                  runtime_sha256='b' * 64, plan_arm='B0')
        with mock.patch('pokezero.v5_worker.load_inputs', return_value=inputs), \
                mock.patch('pokezero.v5_worker._probe', side_effect=_past('runtime probed')), \
                self.assertRaises(ValueError) as caught:
            v2_fused.prepare(args)
        self.assertIn(f"training launch: set source '{DEC}' is declared without a mechanics revision", str(caught.exception))

    def test_both_declared_and_neither_declared_are_admitted_past_the_check(self):
        """Both declared, on the engine's mechanics revision, passes the launch check. Neither declared also passes the launch
        check, and is then refused by name because the GPU engine runs only its own mechanics revision."""
        from gpu_engine import v2_fused
        from gpu_engine.mechanics_guard import EngineMechanicsMismatch
        from pokezero import mechanics_revision
        engine = _engine_revision()
        args = NS(config=None, material=None, declaration='/unit/d.json', declaration_sha256='a' * 64, runtime='/unit/r.json',
                  runtime_sha256='b' * 64, plan_arm='B0')
        for set_source_name, revision in ((None, None), (DEC, engine)):
            runtime = mechanics_revision.write_declaration({}, revision)
            inputs = NS(plan=NS(set_source=set_source_name, mechanics_revision=revision), runtime=runtime, gender_policy=None)
            with self.subTest(set_source=set_source_name, mechanics=revision), \
                    mock.patch('pokezero.v5_worker.load_inputs', return_value=inputs), \
                    mock.patch('pokezero.v5_worker._probe', side_effect=_Stop):
                if revision is None:
                    with self.assertRaisesRegex(EngineMechanicsMismatch, r'v2_fused\.prepare runtime: .*undeclared'):
                        v2_fused.prepare(args)
                else:
                    with self.assertRaises(_Stop):
                        v2_fused.prepare(args)


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class FusedActorTests(unittest.TestCase):
    def test_the_fused_actor_load_passes_the_plans_set_source_to_the_choke_point(self):
        from gpu_engine import v2_fused
        seen = {}
        def load(*args, **kwargs):
            seen.update(kwargs)
            raise _Stop
        from gpu_engine.mechanics_guard import EngineMechanicsMismatch
        engine = _engine_revision()
        snapshot = NS(archive='a.npz', archive_sha256='a' * 64, checkpoint_sha256='b' * 64, iteration=2)
        for name in (None, DEC):
            # A plan without the engine's mechanics revision is refused by name before the archive is read.
            plan = NS(model=NS(category_vocabulary_sha256='c' * 64, label_vocabulary=NS(sha256='d' * 64)),
                      self_moves=False, set_posterior_law=None, set_source=name)
            seen.clear()
            with self.subTest(set_source=name, mechanics=None), \
                    mock.patch('gpu_engine.v5_model.load', side_effect=_past('archive read')), \
                    self.assertRaisesRegex(EngineMechanicsMismatch, r'v2_fused\.load_actor: .*undeclared'):
                v2_fused.load_actor(plan, snapshot, '/unit')
            # On the engine's revision the plan's set source and mechanics revision both reach the choke point.
            plan = NS(model=NS(category_vocabulary_sha256='c' * 64, label_vocabulary=NS(sha256='d' * 64)),
                      self_moves=False, set_posterior_law=None, set_source=name, mechanics_revision=engine)
            with self.subTest(set_source=name, mechanics=engine), \
                    mock.patch('gpu_engine.v5_model.load', side_effect=load), self.assertRaises(_Stop):
                v2_fused.load_actor(plan, snapshot, '/unit')
            self.assertEqual(seen['expected_set_source'], name)
            self.assertEqual(seen['expected_mechanics_revision'], engine)


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class ConstructorTruthTests(unittest.TestCase):
    def test_unmatched_members_are_refused_only_for_a_declared_source(self):
        import numpy as np
        from gpu_engine import v5_device_rollout as rollout, public_belief
        class Compiled:
            pass
        indices = np.zeros((1, 2), np.int64)
        arrays = {key: np.zeros((1, 6) if key != 'moves' else (1, 6, 4), np.int32)
                  for key in ('species', 'level', 'moves', 'ability', 'item', 'hidden_power_type')}
        raw = NS(hp=np.zeros((1,)), species=arrays['species'][indices], level=arrays['level'][indices],
                 moves=arrays['moves'][indices], base_ability=arrays['ability'][indices], item=arrays['item'][indices],
                 hidden_power_type=arrays['hidden_power_type'][indices])
        vocabulary = dict(species=['x'], moves=['x'], abilities=['x'], items=['x'], types=['x'])
        pool = NS(metadata=lambda: dict(vocabulary=vocabulary), arrays=arrays)
        for source_hash, refused in ((set_source.LINEAGES[DEC].source_hash, True), ('f5a5265143d423af', False)):
            source = NS(metadata=NS(source_hash=source_hash))
            compiled = Compiled(); compiled.source_hash = source_hash
            # The census and the compiled tables are the lineage's (their own refusals are tested in
            # test_declared_device_source); this test is about members that match no variant.
            rows = set_source.LINEAGES[DEC].source_rows_sha256
            with (mock.patch.object(rollout.contract, 'source_variant_census', return_value=dict(source_rows_sha256=rows)),
                  mock.patch.object(public_belief, 'SourceTables', Compiled),
                  mock.patch('gpu_engine.declared_device_source.require_compiled'),
                  mock.patch('gpu_engine.v5_collection_data.matching_hidden_set', return_value=None)):
                call = lambda: rollout.constructor_truth(raw, pool, indices, source=source,
                                                         vocabulary=NS(source_binding_sha256=rows), compiled_source=compiled)
                if refused:
                    with self.assertRaises(ValueError) as caught:
                        call()
                    self.assertIn(f"set source '{DEC}': 12 constructor team members match no variant", str(caught.exception))
                else:
                    self.assertFalse(bool(np.asarray(call().known).any()))


@unittest.skipUnless(HAS_JAX and HAS_TORCH, 'requires JAX and torch')
class EvaluatorTests(unittest.TestCase):
    def test_the_evaluator_refuses_a_runtime_on_another_set_source_than_the_archive(self):
        from pokezero import v5_evaluation as evaluation
        # a plain dict, as Artifact.document() returns (json.load): runtime_declaration accepts exactly a dict
        runtime = dict(showdown=dict(node=dict(path='/unit/node'), root='/unit/showdown', compiled_tree_sha256='t'))
        with (mock.patch.object(evaluation.Artifact, 'document', return_value=runtime),
              mock.patch('pokezero.v5_worker.declared_tables', side_effect=_past('declared tables built')),
              mock.patch('pokezero.v5_worker._source'), mock.patch('pokezero.v5_worker._probe'),
              mock.patch('subprocess.check_output', return_value=json.dumps(dict(sha256='t'))),
              mock.patch('gpu_engine.v5_live_protocol.archive_set_source', return_value=DEC)):
            with self.assertRaises(ValueError) as caught:
                evaluation._factory(dict(runtime=dict(path='/unit/runtime.json', sha256='a' * 64)),
                                    NS(archive_path='/unit/a.npz'))
        self.assertIn(f"evaluation runtime: built on set source '{DEC}', but this consumer is built on 'pinned'",
                      str(caught.exception))


@unittest.skipUnless(HAS_JAX and HAS_TORCH, 'requires JAX and torch')
class WebsocketFactoryTests(unittest.TestCase):
    def test_an_archive_on_another_set_source_is_refused_before_anything_is_built(self):
        from pokezero import websocket_ladder, v5_run
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            digest = _archive(root / 'actor.npz', set_source.write_declaration({}, DEC))
            snapshot = v5_run.Snapshot(1, 'c.pt', 'b' * 64, 'actor.npz', digest, 'e' * 64)
            with mock.patch.dict(os.environ, {'JAX_PLATFORMS': 'cpu'}), \
                    mock.patch('pokezero.v5_evaluation.Artifact.document', side_effect=_past('runtime read')):
                with self.assertRaises(ValueError) as caught:
                    websocket_ladder.load_raw_factory(root, runtime=dict(path='/unit/r.json', sha256='a' * 64),
                                                      snapshot=snapshot, expected_archive_sha256=digest,
                                                      expected_checkpoint_sha256='b' * 64)
            self.assertIn(f"websocket raw actor archive: built on set source '{DEC}', but this consumer is built on 'pinned'",
                          str(caught.exception))
            with mock.patch.dict(os.environ, {'JAX_PLATFORMS': 'cpu'}):
                with self.assertRaisesRegex(ValueError, 'another archive or checkpoint'):
                    websocket_ladder.load_raw_factory(root, runtime={}, snapshot=snapshot, expected_archive_sha256='0' * 64,
                                                      expected_checkpoint_sha256='b' * 64)

    def test_the_raw_factory_refuses_off_cpu(self):
        from pokezero import websocket_ladder
        with mock.patch.dict(os.environ, {'JAX_PLATFORMS': 'cuda'}):
            with self.assertRaisesRegex(ValueError, 'runs on CPU only'):
                websocket_ladder.load_raw_factory('/unit', runtime={}, snapshot=None, expected_archive_sha256='a' * 64,
                                                  expected_checkpoint_sha256='b' * 64)


class EndpointTests(unittest.TestCase):
    """v5_endpoint._checked_result (persisted-result replay): declared operation is refused until part 3 of declared set
    sources, from the recipe's side and from the model's (absent direction); undeclared results are checked as on main."""

    def check(self, recipe, label_sha256):
        from pokezero import v5_endpoint as endpoint
        class Configs(dict):
            pass
        configs = Configs(A0=(NS(), NS()))
        configs.models = dict(A0=NS(label_vocabulary=NS(sha256=label_sha256), category_vocabulary_sha256='c' * 64))
        row = dict(arm='A0', seat='p1', offset=0, seed=1, fp_seed=2, fp_core=3)
        actual = dict(offset=0, seed=1, fp_seed=2, status='FAILED', score=None, duration_seconds=1.0, reason='x',
                      source_result_sha256=None, source_game=None, invocation_id='i')
        protocol = dict(schema=endpoint.SCHEMA, arms=[dict(name='A0', snapshot=dict(
            checkpoint_sha256='b' * 64, model_sha256='e' * 64, archive_sha256='a' * 64))])
        return endpoint._checked_result(row, dict(row=actual, recipe=recipe, namespace='n', invocation_id='i'), configs, protocol)

    def test_persisted_result_replay_refuses_declared_operation_from_either_side(self):
        from pokezero import v5_endpoint as endpoint
        record = set_source.LINEAGES[DEC]
        declared = set_source.write_declaration({}, DEC)
        with _registered(REV):
            for label, recipe, labels, suffix in (
                    ('a recipe declaring a set source', declared, '0' * 64,
                     ": the result's recipe declares set_source, set_source_sha256"),
                    ('a recipe declaring a mechanics revision', {'mechanics_revision': REV}, '0' * 64,
                     ": the result's recipe declares mechanics_revision"),
                    ('a recipe carrying an orphan lineage digest', {'set_source_sha256': record.sha256}, '0' * 64,
                     ": the result's recipe declares set_source_sha256"),
                    ('a recipe carrying only a calculator commitment', {'v5_calc_sha256': 'a' * 64}, '0' * 64,
                     ": the result's recipe declares v5_calc_sha256"),
                    ("a model with a lineage's labels (the absent direction)", {}, record.label_vocabulary_sha256, '')):
                with self.subTest(side=label):
                    with self.assertRaises(ValueError) as caught:
                        self.check(recipe, labels)
                    self.assertEqual(str(caught.exception), endpoint.DECLARED_REFUSED + suffix)
        with self.assertRaisesRegex(ValueError, 'original endpoint panel/frozen actor binding differs'):
            self.check({}, '0' * 64)   # undeclared on both sides: past the refusal, main's checks as before


# --------------------------------------------------------------------------------------------- mechanics revision
# A stand-in registered revision (the engine's constant is not on main yet, so the real registry is empty): 40 hex
# characters, spelled out here, never the champion's.
REV = '0123456789abcdef0123456789abcdef01234567'
OTHER_REV = 'fedcba9876543210fedcba9876543210fedcba98'


def _engine_revision():
    """The GPU engine's mechanics revision: every device entry point refuses any other, and an undeclared one, by name."""
    from gpu_engine.mechanics_pin import ENGINE_MECHANICS_REVISION
    return ENGINE_MECHANICS_REVISION


def _registered(*revisions):
    from pokezero import mechanics_revision
    return mock.patch.object(mechanics_revision, 'DECLARABLE', tuple(revisions))


class MechanicsRevisionModuleTests(unittest.TestCase):
    def test_nothing_is_declarable_until_the_engine_constant_lands(self):
        """The engine's constant has landed: it is the one declarable revision; nothing else is."""
        from pokezero import mechanics_revision as m
        self.assertEqual(m.DECLARABLE, (_engine_revision(),))
        self.assertIsNone(m.check(None))
        self.assertEqual(m.check(_engine_revision()), _engine_revision())
        for value in (REV, m.champion_revision()):
            with self.subTest(value=value), self.assertRaises(m.MechanicsRevisionError):
                m.check(value)

    def test_names_in_records_out(self):
        from collections import UserString
        from pokezero import mechanics_revision as m
        self.assertNotEqual(REV, m.champion_revision())
        with _registered(REV, OTHER_REV):
            self.assertEqual(m.check(REV), REV)
            self.assertEqual(m.effective(None), m.champion_revision())
            self.assertEqual(m.effective(REV), REV)
            for label, bad in (('a str-like', UserString(REV)), ('bytes', REV.encode()), ('upper case', REV.upper()),
                               ('unregistered', 'a' * 40), ("the champion's", m.champion_revision()), ('an int', 3)):
                with self.subTest(value=label), self.assertRaises(m.MechanicsRevisionError):
                    m.check(bad)
            document = m.write_declaration({}, REV)
            self.assertEqual(document, {'mechanics_revision': REV})
            self.assertEqual(m.read_declaration(document), REV)
            self.assertEqual(m.write_declaration(dict(document), None), {})
            self.assertEqual(m.write_declaration({}, None), {})
            with self.assertRaisesRegex(m.MechanicsRevisionError, 'cannot be rewritten'):
                m.write_declaration(dict(document), OTHER_REV)
            for bad in ({'mechanics_revision': None}, {'mechanics_revision': UserString(REV)}, [('mechanics_revision', REV)]):
                with self.subTest(document=bad), self.assertRaises(m.MechanicsRevisionError):
                    m.read_declaration(bad)
            with self.assertRaises(m.MechanicsRevisionError) as caught:
                m.require_equal(REV, None, context='unit')
            self.assertIn(f"unit: built on mechanics revision {REV}, but this consumer is built on the champion's", str(caught.exception))
            with self.assertRaises(m.MechanicsRevisionError) as caught:
                m.require_equal(None, REV, context='unit')
            self.assertIn(f"but this consumer is built on {REV}", str(caught.exception))
            m.require_equal(REV, REV, context='unit')
            m.require_equal(None, None, context='unit')

    def test_a_malformed_registry_is_refused(self):
        from pokezero import mechanics_revision as m
        for label, registry in (('a list', [REV]), ('a repeat', (REV, REV)), ("the champion's", (REV, m.champion_revision())),
                                ('not hex', ('z' * 40,)), ('short', (REV[:39],))):
            with self.subTest(registry=label), mock.patch.object(m, 'DECLARABLE', registry), \
                    self.assertRaisesRegex(m.MechanicsRevisionError, 'registry is malformed'):
                m.check(REV)


class MechanicsContractTests(unittest.TestCase):
    def test_a_declared_contract_carries_the_revision_and_the_undeclared_one_is_the_champion(self):
        from pokezero.live_protocol_actor import ActorContract, _canonical, _sha
        champion = ActorContract.champion()
        self.assertIsNone(champion.mechanics_revision)
        self.assertNotIn('mechanics_revision', champion.identity())
        self.assertEqual(ActorContract.for_set_source(None, None), champion)
        self.assertEqual(champion.switch_legality, 'execution')
        legacy = {k: v for k, v in champion.__dict__.items()
                  if k not in ('self_moves', 'set_posterior_law', 'set_source', 'mechanics_revision',
                               'switch_legality', 'mixture_training')}
        self.assertEqual(champion.namespace, _sha(_canonical(legacy)))
        with _registered(REV):
            declared = ActorContract.for_set_source(DEC, REV)
            self.assertEqual((declared.set_source, declared.showdown_revision, declared.mechanics_revision), (DEC, REV, REV))
            self.assertEqual(declared.identity()['mechanics_revision'], REV)
            self.assertNotEqual(declared.namespace, ActorContract.for_set_source(DEC).namespace)
        with self.assertRaises(ValueError):   # nothing is declarable on the real registry
            ActorContract.for_set_source(DEC, REV)

    def test_the_default_set_source_on_declared_mechanics_is_refused_by_name(self):
        from pokezero.live_protocol_actor import ActorContract
        from pokezero.mechanics_revision import MechanicsRevisionError
        with _registered(REV):
            with self.assertRaises(MechanicsRevisionError) as caught:
                ActorContract.for_set_source(None, REV)
            self.assertIn(f'actor contract: the default set source on mechanics revision {REV} is unsupported',
                          str(caught.exception))
            changed = ActorContract.for_set_source(DEC, REV)
            object.__setattr__(changed, 'set_source', None)   # a contract changed in place to the unsupported pairing
            with self.assertRaisesRegex(MechanicsRevisionError, 'the default set source on mechanics revision .* is unsupported'):
                changed.require_set_source_fields()

    def test_every_reader_refuses_a_malformed_mechanics_contract(self):
        from collections import UserString
        from pokezero.live_protocol_actor import ActorContract
        with _registered(REV, OTHER_REV):
            def changed(**fields):
                contract = ActorContract.for_set_source(DEC, REV)
                for name, value in fields.items():
                    object.__setattr__(contract, name, value)
                return contract
            malformed = {"the champion's showdown revision": lambda: changed(showdown_revision=ActorContract.champion().showdown_revision),
                         'another registered revision': lambda: changed(showdown_revision=OTHER_REV),
                         'a str-like revision': lambda: changed(mechanics_revision=UserString(REV)),
                         'an unregistered revision': lambda: changed(mechanics_revision='a' * 40, showdown_revision='a' * 40),
                         'vars().update': lambda: (lambda c: (vars(c).update(showdown_revision=OTHER_REV), c)[1])(
                             ActorContract.for_set_source(DEC, REV))}
            good = lambda: ActorContract.for_set_source(DEC, REV)
            readers = {'identity': lambda c: c.identity(), 'namespace': lambda c: c.namespace,
                       'require_set_source_fields': lambda c: c.require_set_source_fields(),
                       '== (left)': lambda c: c == good(), '== (right)': lambda c: good() == c, 'hash': lambda c: hash(c),
                       'dictionary key': lambda c: {good(): 'registered'}.get(c)}
            for label, make in malformed.items():
                for reader, call in readers.items():
                    with self.subTest(contract=label, reader=reader):
                        try:
                            value = call(make())
                        except ValueError:
                            continue
                        except Exception as error:   # noqa: BLE001 - the point of the test
                            self.fail(f'{reader} <- {label}: raised {type(error).__name__}, not a refusal: {error}')
                        self.fail(f'{reader} <- {label}: returned {value!r} instead of refusing')
            self.assertEqual(good(), good())


class MechanicsPlanAndRuntimeTests(unittest.TestCase):
    """The worker fixture with a synthetic lineage (PlanAndRuntimeTests); a declared mechanics revision always goes with a
    declared set source, the one supported pairing on other mechanics."""
    setUp = PlanAndRuntimeTests.setUp
    lineage_patch = PlanAndRuntimeTests.lineage_patch

    def runtime_at(self, name, record, *, revision=None, commit=None, sets=DEC):
        vocab = json.loads(Path(self.runtime['category_vocabulary']['path']).read_bytes())
        document = dict(tokens=vocab['tokens'], oov_buckets=vocab['oov_buckets'], aliases=vocab['aliases'],
                        category_vocab_sha256=record.category_vocabulary_sha256, source_hash=record.source_hash)
        if sets is not None:
            set_source.write_declaration(document, sets)
        category = self.fx.record(self.root / f'vocabulary-mechanics-{name}.json', document)
        runtime = dict(self.runtime, **({} if sets is None else
                                        dict(category_vocabulary=category, set_source=dict(name=sets, root='/unit/december'))),
                       **({} if revision is None else {'mechanics_revision': revision}))
        if commit is not None:
            runtime['showdown'] = dict(runtime['showdown'], commit=commit)
        return self.fx.record(self.root / f'runtime-mechanics-{name}.json', runtime)

    def plan(self, **declared):
        return self.fx.record(self.root / f"plan-{'-'.join(map(str, declared.values()))}.json",
                              replace(self.recipe, **declared).manifest())

    def test_undeclared_manifest_carries_no_key(self):
        self.assertNotIn('mechanics_revision', self.recipe.manifest())

    def test_a_plan_declaring_an_unregistered_revision_is_refused(self):
        from collections import UserString
        with _registered(REV):
            for label, bad in (('unregistered', 'a' * 40), ('a str-like', UserString(REV)), ("the champion's",
                               __import__('pokezero.mechanics_revision', fromlist=['x']).champion_revision())):
                with self.subTest(value=label), self.assertRaisesRegex(ValueError, 'plan:'):
                    replace(self.recipe, set_source=DEC, mechanics_revision=bad)

    def test_declared_plan_round_trips_with_its_runtime(self):
        record, patch = self.lineage_patch()
        with patch, _registered(REV), mock.patch('pokezero.mechanics_revision.champion_revision',
                                                 return_value=self.contract.showdown_revision):
            on = replace(self.recipe, set_source=DEC, mechanics_revision=REV)
            manifest = on.manifest()
            self.assertEqual(manifest['mechanics_revision'], REV)
            self.assertEqual({k: v for k, v in manifest.items() if k != 'mechanics_revision'},
                             replace(self.recipe, set_source=DEC).manifest())
            document = self.fx.record(self.root / 'plan-mechanics.json', manifest)
            loaded = self.authored.load(document, self.runtime_at('on', record, revision=REV, commit=REV), self.contract).plan
            self.assertEqual(loaded, on)

    def test_the_default_set_source_on_declared_mechanics_is_refused_by_name(self):
        record, patch = self.lineage_patch()
        with patch, _registered(REV), mock.patch('pokezero.mechanics_revision.champion_revision',
                                                 return_value=self.contract.showdown_revision):
            with self.assertRaisesRegex(ValueError, f'plan: the default set source on mechanics revision {REV} is unsupported'):
                replace(self.recipe, mechanics_revision=REV)
            runtime = self.runtime_at('default-on-rev', record, revision=REV, commit=REV, sets=None)
            with self.assertRaises(ValueError) as caught:
                self.authored.load(self.document, runtime, self.contract)
            self.assertIn(f'runtime: the default set source on mechanics revision {REV} is unsupported', str(caught.exception))
            from pokezero import v5_worker as w
            with self.assertRaisesRegex(ValueError, f'runtime: the default set source on mechanics revision {REV} is unsupported'):
                w._runtime_metadata(dict(self.runtime, mechanics_revision=REV), expected_pool_sha256='p' * 64)

    def test_both_directions_refuse_by_name(self):
        champion = self.contract.showdown_revision
        record, patch = self.lineage_patch()
        with patch, _registered(REV), mock.patch('pokezero.mechanics_revision.champion_revision', return_value=champion):
            declared = self.plan(set_source=DEC, mechanics_revision=REV)
            sets_only = self.plan(set_source=DEC)
            cases = {'a declared runtime on a checkout at the champion revision':
                         (declared, self.runtime_at('dec-on-apr', record, revision=REV, commit=champion),
                          f"runtime: the mechanics checkout is at {champion!r}, but the run is built on mechanics revision {REV}"),
                     'an undeclared runtime on a checkout at the declared revision':
                         (sets_only, self.runtime_at('apr-on-dec', record, commit=REV),
                          f"runtime: the mechanics checkout is at {REV!r}, but the run is built on mechanics revision the champion's"),
                     'a declared plan on an undeclared runtime':
                         (declared, self.runtime_at('sets-only', record),
                          f"runtime: built on mechanics revision the champion's ({champion}), but this consumer is built on {REV}"),
                     'an undeclared plan on a declared runtime':
                         (sets_only, self.runtime_at('dec', record, revision=REV, commit=REV),
                          f"runtime: built on mechanics revision {REV}, but this consumer is built on the champion's")}
            for label, (document, runtime, message) in cases.items():
                with self.subTest(case=label):
                    with self.assertRaises(ValueError) as caught:
                        self.authored.load(document, runtime, self.contract)
                    self.assertIn(message, str(caught.exception))

    def test_the_v5_trainer_and_python_routes_refuse_a_declared_plan(self):
        from pokezero import v5_run, v5_worker as w, v5_python_backend as python
        with _registered(REV), mock.patch('pokezero.mechanics_revision.champion_revision',
                                          return_value=self.contract.showdown_revision):
            record, patch = self.lineage_patch()
            with patch:
                on = replace(self.recipe, set_source=DEC, mechanics_revision=REV)
                with self.assertRaises(v5_run.MissingDependency) as caught:
                    v5_run._run(on, self.root / 'run', backend=None)
            self.assertIn(f'declaring mechanics revision {REV} trains on the V2 fused route only', str(caught.exception))
            inputs = _Sealed(plan=NS(self_moves=False, set_posterior_law=None, set_source=None, mechanics_revision=REV,
                                     pool_sha256='p' * 64))
            from gpu_engine.mechanics_guard import EngineMechanicsMismatch
            # The device-table route admits only the engine's mechanics revision, refusing any other by name first.
            with self.subTest(route='prepare_runtime'), self.assertRaisesRegex(
                    EngineMechanicsMismatch, rf"v5_worker\.prepare_runtime: .*received mechanics revision '{REV}'"):
                w.prepare_runtime(inputs)
            with self.subTest(route='prepare'), \
                    self.assertRaisesRegex(ValueError, 'declaring a mechanics revision collects on the device route only'):
                python.prepare(inputs)
            with self.assertRaisesRegex(EngineMechanicsMismatch,
                                        rf"v5_worker\._prepare_runtime: .*received mechanics revision '{REV}'"):
                w._prepare_runtime(dict(self.runtime, mechanics_revision=REV), {}, expected_pool_sha256='p' * 64)
        # On the engine's own (registered) revision, both device-table routes still refuse a declared plan or runtime.
        on_engine = _Sealed(plan=NS(self_moves=False, set_posterior_law=None, set_source=None,
                                    mechanics_revision=_engine_revision(), pool_sha256='p' * 64))
        with self.assertRaisesRegex(ValueError, 'declaring a mechanics revision collects on the device route only'):
            w.prepare_runtime(on_engine)
        with self.assertRaisesRegex(ValueError, 'declaring a mechanics revision collects on the device route only'):
            w._prepare_runtime(dict(self.runtime, mechanics_revision=_engine_revision()), {}, expected_pool_sha256='p' * 64)


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class MechanicsArchiveTests(unittest.TestCase):
    def load_mechanics(self, metadata, expected):
        from gpu_engine import v5_model
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'actor.npz'
            digest = _archive(path, metadata)
            return v5_model.load(path, expected_archive_sha256=digest, expected_checkpoint_sha256='b' * 64,
                                 expected_category_vocabulary_sha256='c' * 64, expected_label_vocabulary_sha256='d' * 64,
                                 enable_v5=True, expected_set_source=DEC,
                                 **({} if expected is None else dict(expected_mechanics_revision=expected)))

    def test_the_choke_point_refuses_both_directions_naming_both(self):
        from pokezero.mechanics_revision import MechanicsRevisionError
        sets = set_source.write_declaration({}, DEC)
        with _registered(REV):
            with self.assertRaises(ValueError) as caught:
                self.load_mechanics(dict(sets, mechanics_revision=REV), None)
            self.assertIn(f"v5 actor archive: built on mechanics revision {REV}, but this consumer is built on the champion's",
                          str(caught.exception))
            with self.assertRaises(ValueError) as caught:
                self.load_mechanics(dict(sets), REV)
            self.assertIn(f"but this consumer is built on {REV}", str(caught.exception))
            with self.assertRaises(ValueError) as caught:   # matching: the next check (the archive's other fields) is reached
                self.load_mechanics(dict(sets, mechanics_revision=REV), REV)
            self.assertNotIsInstance(caught.exception, MechanicsRevisionError)
            self.assertNotIsInstance(caught.exception, SetSourceError)
        with self.assertRaises(MechanicsRevisionError):   # nothing is declarable on the real registry
            self.load_mechanics(dict(sets, mechanics_revision=REV), None)

    def test_archive_mechanics_revision_reads_the_declaration(self):
        from gpu_engine.v5_live_protocol import archive_mechanics_revision
        with tempfile.TemporaryDirectory() as directory, _registered(REV):
            path = Path(directory) / 'a.npz'
            _archive(path, set_source.write_declaration({'mechanics_revision': REV}, DEC))
            self.assertEqual(archive_mechanics_revision(path), REV)
            _archive(path, {})
            self.assertIsNone(archive_mechanics_revision(path))

    def test_take_declaration_and_load_factory_refuse_another_revision(self):
        from gpu_engine import v5_live_protocol as protocol
        from pokezero.live_protocol_actor import ActorContract
        catalog = NS(source=NS(source_hash=set_source.LINEAGES[DEC].source_hash),
                     masks=NS(set_posterior_law=None, self_moves=False))
        metadata = set_source.write_declaration({'mechanics_revision': REV}, DEC)
        with _registered(REV):
            with self.assertRaises(ValueError) as caught:
                protocol.take_declaration(metadata, contract=ActorContract.for_set_source(DEC), catalog=catalog)
            self.assertIn(f"v5 serving contract: built on mechanics revision {REV}, but this consumer is built on the champion's",
                          str(caught.exception))
            declared = ActorContract.for_set_source(DEC, REV)
            self.assertEqual(protocol.take_declaration(metadata, contract=declared, catalog=catalog), (declared, catalog))
            for contract, expected in ((ActorContract.for_set_source(DEC), REV), (declared, None)):
                with mock.patch('gpu_engine.v5_model.load', return_value=(None, None, {})) as load, \
                        mock.patch.object(protocol, 'take_declaration', side_effect=_past('declaration taken')), \
                        self.assertRaises(ValueError) as caught:
                    protocol.load_factory('/unit/a.npz', catalog=None, contract=contract, expected_archive_sha256='a' * 64,
                                          expected_checkpoint_sha256='b' * 64, expected_category_vocabulary_sha256='c' * 64,
                                          expected_label_vocabulary_sha256='d' * 64, enable_v5=True,
                                          expected_set_source=DEC, expected_mechanics_revision=expected)
                self.assertEqual(load.call_args.kwargs['expected_mechanics_revision'], expected)
                self.assertIn(f"v5 factory: the contract's mechanics revision {contract.mechanics_revision!r} is not the "
                              f"expected {expected!r}", str(caught.exception))


@unittest.skipUnless(HAS_JAX and HAS_TORCH, 'requires JAX and torch')
class MechanicsTrainerTests(unittest.TestCase):
    def test_checkpoint_records_and_resume_checks_the_revision(self):
        import test_v2_trainer as tt
        import numpy as np
        from pokezero import v2_trainer as v2, mechanics_revision as m
        model, loss, train = tt.configurations()
        with tempfile.TemporaryDirectory() as directory, _registered(REV), _lineage_of(model):
            paths = {}
            for revision in (None, REV):
                runtime = v2.create(model, loss, train, enable_v5=True, self_moves=True, set_source=DEC,
                                    mechanics_revision=revision)
                metadata = v2._v5_metadata(runtime)
                self.assertEqual(m.read_declaration(metadata), revision)
                if revision is None:
                    self.assertNotIn('mechanics_revision', metadata)
                paths[revision] = Path(directory) / f'{revision}.pt'
                v2.save_checkpoint(paths[revision], runtime, run_declaration=(DEC, revision, None, None))
            self.assertEqual(v2.load_checkpoint(paths[REV], enable_v5=True, set_source=DEC,
                                                mechanics_revision=REV).mechanics_revision, REV)
            self.assertIsNone(v2.load_checkpoint(paths[None], enable_v5=True, set_source=DEC).mechanics_revision)
            for path, revision in ((paths[REV], None), (paths[None], REV)):
                with self.subTest(resume=revision), self.assertRaisesRegex(ValueError, 'checkpoint resume: built on mechanics revision'):
                    v2.load_checkpoint(path, enable_v5=True, set_source=DEC, mechanics_revision=revision)
            with self.assertRaisesRegex(ValueError, 'trainer runtime: the default set source on mechanics revision'):
                v2.create(model, loss, train, enable_v5=True, self_moves=True, mechanics_revision=REV)
            for revision in (None, REV):
                out = Path(directory) / f'{revision}.npz'
                v2.export_actor(paths[revision], out, expected_self_moves=True, expected_set_source=DEC,
                                expected_mechanics_revision=revision, expected_set_posterior_law=None)
                with np.load(out) as archive:
                    metadata = json.loads(archive['metadata_json'].tobytes())
                with self.subTest(exported=revision):
                    self.assertEqual(m.read_declaration(metadata), revision)


class MechanicsServingTests(unittest.TestCase):
    def evaluate(self, runtime):
        from pokezero import v5_evaluation as evaluation
        _preload()
        protocol = dict(runtime=dict(path='/unit/runtime.json', sha256='a' * 64),
                        label_vocabulary_sha256=set_source.LINEAGES[DEC].label_vocabulary_sha256)
        with (mock.patch.object(evaluation.Artifact, 'document', return_value=runtime)), \
                mock.patch('pokezero.v5_worker._source'), mock.patch('pokezero.v5_worker._probe'), \
                mock.patch('pokezero.v5_worker._record'), \
                mock.patch('subprocess.check_output', side_effect=_past('Node run on the checkout')), \
                mock.patch('gpu_engine.v5_live_protocol.archive_set_source', return_value=DEC), \
                mock.patch('gpu_engine.v5_live_protocol.archive_mechanics_revision', return_value=REV), \
                mock.patch('pokezero.category_vocab.CategoryVocabulary', side_effect=_past('vocabulary built')), \
                contextlib.ExitStack() as stack:
            # a run that declares exactly what the runtime does, and an archive that declares exactly what the
            # archive-reading stand-ins above return: the refusal under test is the checkout's
            for patch in EvaluatorBindingTests.agreeing(
                    EvaluatorBindingTests.declaration(runtime, protocol), (DEC, REV)):
                stack.enter_context(patch)
            with self.assertRaises(ValueError) as caught:
                evaluation._factory(protocol, EvaluatorBindingTests.request())
        return str(caught.exception)

    def test_the_evaluator_refuses_a_runtime_on_another_revision_than_the_archive(self):
        show = dict(node=dict(path='/unit/node'), root='/unit/showdown', compiled_tree_sha256='t', commit=REV)
        vocabulary = dict(path='/unit/v.json', sha256='b' * 64)
        sets = dict(set_source=dict(name=DEC, root='/unit/december'))
        with _registered(REV):
            self.assertIn(f"evaluation runtime: built on mechanics revision {REV}, but this consumer is built on the champion's",
                          self.evaluate(dict(showdown=show, category_vocabulary=vocabulary, **sets)))
            # the checkout itself (git, declared_binding.verify_mechanics_checkout), not the runtime's recorded string
            champion = __import__('pokezero.mechanics_revision', fromlist=['x']).champion_revision()
            with tempfile.TemporaryDirectory() as root, \
                    mock.patch('pokezero.declared_binding._git_state', return_value=(champion, '')):
                node = Path(root).resolve() / 'node'   # a real file: the verifier reads and hashes the declared Node
                node.write_bytes(b'#!/bin/sh\nexit 0\n')
                checkout = dict(node=dict(path=str(node), sha256=hashlib.sha256(node.read_bytes()).hexdigest()),
                                root=root, compiled_tree_sha256='f' * 64, commit=champion)
                self.assertIn(f"evaluation runtime: the mechanics checkout is at {champion!r} (the runtime records "
                              f"{champion!r}), but the run is built on Showdown revision {REV}",
                              self.evaluate(dict(showdown=checkout, category_vocabulary=vocabulary,
                                                 mechanics_revision=REV, **sets)))


    # The websocket factory refuses every declared caller before reading anything (tests/test_declared_binding.py,
    # RefusedRouteTests). Its remaining checks guard the UNDECLARED caller: a declared archive is refused at the archive
    # comparison, and the mechanics checkout must be the champion's.
    @unittest.skipUnless(HAS_JAX and HAS_TORCH, 'requires JAX and torch')
    def test_the_websocket_factory_refuses_a_declared_archive_under_an_undeclared_caller(self):
        from pokezero import websocket_ladder, v5_run
        with tempfile.TemporaryDirectory() as directory, _registered(REV):
            root = Path(directory)
            digest = _archive(root / 'actor.npz', {'mechanics_revision': REV})
            snapshot = v5_run.Snapshot(1, 'c.pt', 'b' * 64, 'actor.npz', digest, 'e' * 64)
            with mock.patch.dict(os.environ, {'JAX_PLATFORMS': 'cpu'}), \
                    mock.patch('pokezero.v5_evaluation.Artifact.document', side_effect=_past('runtime read')):
                with self.assertRaises(ValueError) as caught:
                    websocket_ladder.load_raw_factory(root, runtime=dict(path='/unit/r.json', sha256='a' * 64),
                                                      snapshot=snapshot, expected_archive_sha256=digest,
                                                      expected_checkpoint_sha256='b' * 64)
            self.assertIn(f"websocket raw actor archive: built on mechanics revision {REV}, but this consumer is built on the "
                          f"champion's", str(caught.exception))

    @unittest.skipUnless(HAS_JAX and HAS_TORCH, 'requires JAX and torch')
    def test_the_websocket_factory_refuses_a_mechanics_checkout_off_the_champion_revision_both_ways(self):
        from pokezero import websocket_ladder, v5_run
        from pokezero.live_protocol_actor import ActorContract
        champion = ActorContract.champion().showdown_revision
        versions = dict(python='3', jax='j', numpy='n', torch='t', torch_cuda=None)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            digest = _archive(root / 'actor.npz', {})
            snapshot = v5_run.Snapshot(1, 'c.pt', 'b' * 64, 'actor.npz', digest, 'e' * 64)
            for label, commit, head in (('runtime records another revision', REV, champion),
                                        ('git HEAD at another revision', champion, REV)):
                runtime = dict(versions=versions, precision_policy=dict(jax_matmul='highest', torch_matmul='highest'),
                               showdown=dict(node=dict(path='/unit/node', sha256='a' * 64), root='/unit/showdown',
                                             commit=commit, compiled_tree_sha256='t'),
                               category_vocabulary=dict(path='/unit/v.json', sha256='b' * 64))
                output = lambda args, _head=head, **_: _head + '\n' if args[0] == 'git' else json.dumps(dict(sha256='t'))
                with self.subTest(case=label), mock.patch.dict(os.environ, {'JAX_PLATFORMS': 'cpu'}), \
                        mock.patch('pokezero.v5_evaluation.Artifact.document', side_effect=[runtime, _SealedDict()]), \
                        mock.patch('pokezero.v2_foulplay_arms._versions', return_value=versions), \
                        mock.patch('pokezero.v5_worker._record'), mock.patch('jax.config.update'), \
                        mock.patch('torch.set_float32_matmul_precision'), mock.patch('torch.set_num_threads'), \
                        mock.patch('subprocess.check_output', side_effect=output):
                    with self.assertRaises(ValueError) as caught:
                        websocket_ladder.load_raw_factory(root, runtime=dict(path='/unit/r.json', sha256='a' * 64),
                                                          snapshot=snapshot, expected_archive_sha256=digest,
                                                          expected_checkpoint_sha256='b' * 64)
                    self.assertIn(f'websocket raw actor: the mechanics checkout is at {head} (runtime says {commit})',
                                  str(caught.exception))

@unittest.skipUnless(HAS_JAX and HAS_TORCH, 'requires JAX and torch')
class EvaluatorBindingTests(unittest.TestCase):
    """v5_evaluation._factory on a DECLARED runtime: every expectation is the protocol-bound runtime's (set source,
    mechanics revision, the lineage's label vocabulary, the protocol's calculator commitment), never the archive's own;
    the mechanics checkout is verified itself on the CPU and GPU paths before anything is read from it. An undeclared
    runtime is evaluated exactly as before."""

    LABEL = set_source.LINEAGES[DEC].label_vocabulary_sha256
    CALC = '9' * 64

    def runtime(self, mechanics=None, *, name=DEC):
        return dict(showdown=dict(node=dict(path='/unit/node', sha256='a' * 64), root='/unit/showdown',
                                  compiled_tree_sha256='f' * 64, commit='0' * 40),
                    category_vocabulary=dict(path='/unit/v.json', sha256='b' * 64),
                    source_commit='c' * 40, source_archive_sha256='d' * 64,
                    **({} if name is None else dict(set_source=dict(name=name, root='/unit/december'))),
                    **({} if mechanics is None else dict(mechanics_revision=mechanics)))

    def protocol(self, **extra):
        return dict(runtime=dict(path='/unit/runtime.json', sha256='a' * 64), label_vocabulary_sha256=self.LABEL,
                    model_sha256='e' * 64, deterministic=True, **extra)

    @staticmethod
    def request(archive_path='/unit/a.npz'):
        from pokezero import v5_run
        return v5_run.EvaluationRequest(
            declared_games=1_000_000, declaration_sha256='d' * 64, protocol_sha256='0' * 64,
            snapshot=NS(checkpoint_sha256='b' * 64, model_sha256='e' * 64, archive_sha256='a' * 64),
            run_directory=Path('/unit/run'), checkpoint_path=Path('/unit/c.pt'), archive_path=Path(archive_path))

    @staticmethod
    def declaration(runtime, protocol):
        """The run declaration that agrees with ``runtime`` and ``protocol``: what a correct declared run records."""
        from pokezero import mechanics_revision
        value = set_source.write_declaration({}, set_source.runtime_declaration(runtime)[0])
        mechanics_revision.write_declaration(value, runtime.get('mechanics_revision'))
        if 'v5_calc_sha256' in protocol:
            value['v5_calc_sha256'] = protocol['v5_calc_sha256']
        return value

    @staticmethod
    def agreeing(declaration, archive=None, *, calc=None):
        """Patches under which the run declaration is ``declaration`` and, when ``archive`` = (name, mechanics) is
        given, the archive's metadata declares exactly that (and carries a layer whose commitment is ``calc``)."""
        from pokezero import mechanics_revision
        patches = [mock.patch('pokezero.v5_deferred_evaluation.read_evaluation_declaration', return_value=declaration)]
        if archive is not None:
            metadata = set_source.write_declaration({}, archive[0])
            mechanics_revision.write_declaration(metadata, archive[1])
            if calc is not None:   # a layer built for this run's inputs (law off, the archive's mechanics)
                metadata['v5_calc'] = RunAgreementTests.built_layer(law=None, mechanics=archive[1])
                patches.append(mock.patch('pokezero.declared_binding.calculator_commitment', return_value=calc))
            orig_read_bytes = Path.read_bytes
            patches.append(mock.patch.object(
                Path, 'read_bytes', lambda self: b'unit' if self == Path('/unit/a.npz') else orig_read_bytes(self)))
            patches.append(mock.patch('pokezero.declared_refusal.bound_archive_metadata', return_value=metadata))
        return patches

    def run_factory(self, runtime, protocol, *, archive, cpu_only=False, environ=None):
        """_factory up to load_factory (which stops it); returns (the order of every checkout step, load_factory's
        keyword arguments, the dex compile_encoder was given, the mocks)."""
        from pokezero import v5_evaluation as evaluation
        from pokezero.live_protocol_actor import ActorContract
        steps, seen = [], {}
        checkout = NS(dex='UNCHECKED_DEX')   # its dex is taken only through checked_dex
        mocks = NS(verify=mock.Mock(side_effect=lambda *a, **k: steps.append('verify') or checkout),
                   tables=mock.Mock(side_effect=lambda *a, **k: steps.append('tables') or NS(world=NS(source='SOURCE'))),
                   check=mock.Mock(side_effect=lambda *a, **k: steps.append('dex') or 'VERIFIED_DEX'),
                   checkout=checkout)
        def compile_encoder(source, dex, vocabulary, **_):
            seen['dex'] = dex
            return 'CATALOG'
        def load_factory(path, **kwargs):
            seen['kwargs'] = kwargs
            raise _Stop()
        def issue(contract, *, checkout, source, vocabulary, checkpoint_sha256):
            # stands in for the serving module's issuer: what it is handed, and the dex it reads (through the check)
            from pokezero import declared_binding
            seen['dex'] = declared_binding.checked_dex(checkout, context='unit')
            seen['issued'] = dict(contract=contract, checkout=checkout, source=source, vocabulary=vocabulary)
            return 'CATALOG'
        vocabulary = dict(tokens=['x'], oov_buckets=1, aliases={})
        name, mechanics = archive
        contract = ActorContract.for_set_source(set_source.runtime_declaration(runtime)[0], runtime.get('mechanics_revision'))
        import jax, numpy as np, sys, torch
        versions = dict(python='.'.join(map(str, sys.version_info[:3])), jax=jax.__version__, numpy=np.__version__,
                        torch=torch.__version__, torch_cuda=torch.version.cuda)
        runtime = dict(runtime, versions=versions, precision_policy=dict(jax_matmul='highest', torch_matmul='highest'))
        _preload()
        with contextlib.ExitStack() as stack:
            for patch in (mock.patch.object(evaluation.Artifact, 'document', side_effect=[runtime, vocabulary]),
                          mock.patch.dict(os.environ, environ or {}),
                          mock.patch('pokezero.local_showdown.checkout_simulator_revision',
                                     return_value=contract.showdown_revision),
                          mock.patch('pokezero.declared_binding.verify_mechanics_checkout', mocks.verify),
                          mock.patch('pokezero.declared_binding.checked_dex', mocks.check),
                          mock.patch('pokezero.v5_worker.declared_tables', mocks.tables),
                          mock.patch('pokezero.v5_worker._source', side_effect=lambda *_: steps.append('source')),
                          mock.patch('pokezero.v5_worker._probe'), mock.patch('pokezero.v5_worker._record'),
                          mock.patch('jax.config.update'), mock.patch('torch.set_float32_matmul_precision'),
                          mock.patch('torch.set_num_threads'),
                          mock.patch('subprocess.check_output', side_effect=_past('Node run on an unverified checkout')),
                          mock.patch('pokezero.dex.load_showdown_dex_cached', side_effect=_past('path-cached dex read')),
                          mock.patch('pokezero.randbat.load_gen3_randbat_source_cached', side_effect=_past('champion source read')),
                          mock.patch('pokezero.category_vocab.CategoryVocabulary', return_value='VOCABULARY'),
                          mock.patch('pokezero.live_protocol_actor._vocab_sha', return_value=contract.category_vocab_sha256),
                          mock.patch('pokezero.v5_phasec.category_binding', return_value='c' * 64),
                          mock.patch('gpu_engine.public_belief.compile_source', return_value='COMPILED'),
                          mock.patch('gpu_engine.v4_encoder.compile_encoder', side_effect=compile_encoder),
                          mock.patch('gpu_engine.v5_live_protocol.archive_law', return_value=None),
                          mock.patch('gpu_engine.v5_live_protocol.archive_set_source', return_value=name),
                          mock.patch('gpu_engine.v5_live_protocol.archive_mechanics_revision', return_value=mechanics),
                          mock.patch('gpu_engine.v5_live_protocol.load_factory', side_effect=load_factory),
                          mock.patch('gpu_engine.v5_live_protocol.compile_declared_catalog', side_effect=issue),
                          *self.agreeing(self.declaration(runtime, protocol), archive,
                                         calc=protocol.get('v5_calc_sha256'))):
                stack.enter_context(patch)
            with self.assertRaises(_Stop):
                evaluation._factory(protocol, self.request(), cpu_only=cpu_only)
        return steps, seen['kwargs'], seen['dex'], mocks

    def refusal(self, runtime, protocol, archive_path=None):
        """The refusal _factory gives before the source, the checkout or the vocabulary is touched. Without an archive
        file, the archive's (unbound, diagnostic) reads return the runtime's own declarations."""
        from pokezero import v5_evaluation as evaluation
        _preload()
        with contextlib.ExitStack() as stack:
            if archive_path is None:
                stack.enter_context(mock.patch('gpu_engine.v5_live_protocol.archive_set_source',
                                               return_value=set_source.runtime_declaration(runtime)[0]))
                stack.enter_context(mock.patch('gpu_engine.v5_live_protocol.archive_mechanics_revision',
                                               return_value=runtime.get('mechanics_revision')))
            agreeing = (self.agreeing(self.declaration(runtime, protocol),
                                      None if archive_path else (set_source.runtime_declaration(runtime)[0],
                                                                 runtime.get('mechanics_revision')))
                        if _hex_or_none(protocol.get('v5_calc_sha256')) else [])
            for patch in (mock.patch.object(evaluation.Artifact, 'document', return_value=runtime),
                          mock.patch('pokezero.v5_worker._source', side_effect=_past('source checked')),
                          mock.patch('pokezero.declared_binding.verify_mechanics_checkout',
                                     side_effect=_past('checkout verified')), *agreeing):
                stack.enter_context(patch)
            with self.assertRaises(ValueError) as caught:
                evaluation._factory(protocol, self.request(archive_path or '/unit/a.npz'))
        return str(caught.exception)

    def test_the_archive_is_compared_with_the_runtime_never_with_itself(self):
        with tempfile.TemporaryDirectory() as directory, _registered(REV, OTHER_REV):
            root = Path(directory)
            _archive(root / 'x.npz', set_source.write_declaration({'mechanics_revision': REV}, DEC))
            _archive(root / 'none.npz', {})
            # an archive on revision X handed to a runtime on revision Y: refused, naming both
            self.assertIn(f'evaluation runtime: built on mechanics revision {REV}, but this consumer is built on {OTHER_REV}',
                          self.refusal(self.runtime(OTHER_REV), self.protocol(), str(root / 'x.npz')))
            # an archive declaring nothing handed to a runtime declaring a set source: refused, naming both
            self.assertIn(f"evaluation runtime: built on set source 'pinned', but this consumer is built on '{DEC}'",
                          self.refusal(self.runtime(), self.protocol(), str(root / 'none.npz')))
        # the values load_factory compares the bound archive with, and the contract, are the RUNTIME's own objects
        # (the archive's unbound read is only a diagnostic: here it agrees by value, as distinct objects)
        engine = _engine_revision()
        runtime = self.runtime(engine)
        steps, kwargs, _, _ = self.run_factory(runtime, self.protocol(), archive=(DEC[:3] + DEC[3:], engine[:4] + engine[4:]))
        self.assertIs(kwargs.get('expected_set_source'), runtime['set_source']['name'])
        self.assertIs(kwargs.get('expected_mechanics_revision'), runtime['mechanics_revision'])
        self.assertEqual((kwargs['contract'].set_source, kwargs['contract'].mechanics_revision), (DEC, engine))
        # the run's law (off here) is stated to the loader, so a declared archive's law is compared, never skipped
        self.assertIn('expected_set_posterior_law', kwargs)
        self.assertIsNone(kwargs['expected_set_posterior_law'])

    def test_an_undeclared_runtime_refuses_an_archive_that_declares_a_set_source(self):
        from pokezero import v5_evaluation as evaluation
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'x.npz'
            digest = _archive(path, set_source.write_declaration({}, DEC))
            runtime = self.runtime(name=None)
            verify = mock.Mock()
            non_request = NS(archive_path=path,
                             snapshot=NS(checkpoint_sha256='b' * 64, model_sha256='e' * 64, archive_sha256=digest))
            with mock.patch.object(evaluation.Artifact, 'document', return_value=runtime), \
                    mock.patch('pokezero.v5_worker._source'), mock.patch('pokezero.v5_worker._probe'), \
                    mock.patch('pokezero.declared_binding.verify_mechanics_checkout', verify), \
                    mock.patch('subprocess.check_output', return_value=json.dumps(dict(sha256='f' * 64))):
                with self.assertRaises(ValueError) as caught:
                    evaluation._factory(self.protocol(), non_request)
            self.assertIn(f"evaluation runtime: built on set source '{DEC}', but this consumer is built on 'pinned'",
                          str(caught.exception))
            self.assertFalse(verify.called)
            bound_request = replace(self.request(str(path)),
                                    snapshot=NS(checkpoint_sha256='b' * 64, model_sha256='e' * 64, archive_sha256=digest))
            with mock.patch.object(evaluation.Artifact, 'document', return_value=runtime), \
                    mock.patch('pokezero.v5_deferred_evaluation.read_evaluation_declaration', return_value={}), \
                    mock.patch('pokezero.v5_worker._source', side_effect=_past('source checked')):
                with self.assertRaises(ValueError) as caught:
                    evaluation._factory(self.protocol(), bound_request)
            self.assertIn(f"the run declares set source None, but its archive carries '{DEC}'",
                          str(caught.exception))

    def test_both_paths_verify_the_checkout_before_reading_it(self):
        from pokezero.live_protocol_actor import ActorContract
        engine = _engine_revision()
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            for mechanics in (engine, None):
                runtime = self.runtime(mechanics)
                (out / 'source.json').write_text(json.dumps(dict(commit=runtime['source_commit'],
                                                                 archive_sha256=runtime['source_archive_sha256'])))
                environ = dict(V2_OUT=str(out), V2_SOURCE_COMMIT=runtime['source_commit'])
                for label, cpu_only, env, first in (('CPU with V2_OUT', True, environ, 'verify'),
                                                    ('GPU', False, {}, 'source')):
                    with self.subTest(path=label, mechanics=mechanics):
                        steps, kwargs, dex, mocks = self.run_factory(runtime, self.protocol(), archive=(DEC, mechanics),
                                                                     cpu_only=cpu_only, environ=env)
                        # verified before the tables or the dex are read from it (and the GPU path still checks its source)
                        self.assertEqual(steps, ([] if first == 'verify' else ['source']) + ['verify', 'tables', 'dex'])
                        (args, kw), = [(c.args, c.kwargs) for c in mocks.verify.call_args_list]
                        self.assertIs(args[0]['set_source'], runtime['set_source'])
                        # a declared set source on undeclared mechanics: the effective (champion) checkout is verified
                        self.assertEqual(args[1], ActorContract.for_set_source(DEC, mechanics))
                        self.assertEqual(args[1].showdown_revision,
                                         engine if mechanics else ActorContract.champion().showdown_revision)
                        self.assertEqual(kw, dict(context='evaluation runtime'))
                        self.assertIs(mocks.tables.call_args.kwargs.get('checkout'), mocks.checkout)
                        self.assertIs(mocks.check.call_args.args[0], mocks.checkout)
                        self.assertEqual(dex, 'VERIFIED_DEX')

    def test_a_declared_factory_takes_its_expectations_from_the_run(self):
        """_factory on a declared runtime reads the RUN's declaration (bound by the request) and refuses a run that does
        not declare what the runtime does; a request that carries no run is refused outright."""
        from pokezero import v5_evaluation as evaluation
        with _registered(REV):
            runtime = self.runtime(REV)
            with mock.patch('pokezero.v5_deferred_evaluation.read_evaluation_declaration', return_value={}), \
                    mock.patch('gpu_engine.v5_live_protocol.archive_set_source', return_value=DEC), \
                    mock.patch('gpu_engine.v5_live_protocol.archive_mechanics_revision', return_value=REV), \
                    mock.patch.object(evaluation.Artifact, 'document', return_value=runtime), \
                    mock.patch('pokezero.v5_worker._source', side_effect=_past('source checked')):
                _preload()
                with self.assertRaises(ValueError) as caught:
                    evaluation._factory(self.protocol(), self.request())
                self.assertIn(f"the run declares set source None, but its runtime carries '{DEC}'", str(caught.exception))
                with self.assertRaises(ValueError) as caught:
                    evaluation._factory(self.protocol(), NS(archive_path='/unit/a.npz'))
                self.assertIn('a declared evaluation needs a request bound to its run declaration', str(caught.exception))

    def test_the_expected_label_vocabulary_is_the_lineages(self):
        engine = _engine_revision()
        self.assertIn(f"evaluation protocol: the expected label vocabulary is not set source '{DEC}''s lineage's",
                      self.refusal(self.runtime(engine), dict(self.protocol(), label_vocabulary_sha256='0' * 64)))
        _, kwargs, _, _ = self.run_factory(self.runtime(engine), self.protocol(), archive=(DEC, engine))
        self.assertEqual(kwargs['expected_label_vocabulary_sha256'], self.LABEL)

    def test_the_calculator_commitment_is_the_protocols(self):
        engine = _engine_revision()
        _, kwargs, _, _ = self.run_factory(self.runtime(engine), self.protocol(v5_calc_sha256=self.CALC), archive=(DEC, engine))
        self.assertEqual(kwargs.get('expected_v5_calc_sha256'), self.CALC)
        # a declared protocol without one: none is passed, so load refuses any calculator the archive carries
        _, kwargs, _, _ = self.run_factory(self.runtime(engine), self.protocol(), archive=(DEC, engine))
        self.assertNotIn('expected_v5_calc_sha256', kwargs)
        for bad in ('A' * 64, '9' * 63, b'9' * 64, None):
            with self.subTest(value=bad):
                self.assertIn('evaluation protocol: v5_calc_sha256 is an exact sha256 hex str',
                              self.refusal(self.runtime(engine), self.protocol(v5_calc_sha256=bad)))
        self.assertIn('evaluation protocol: v5_calc_sha256 is accepted only beside a runtime that declares',
                      self.refusal(self.runtime(name=None), self.protocol(v5_calc_sha256=self.CALC)))

    def test_an_undeclared_runtime_is_evaluated_exactly_as_before(self):
        from pokezero import v5_evaluation as evaluation
        from pokezero.live_protocol_actor import ActorContract
        champion = ActorContract.champion()
        read, seen = [], {}
        class Protocol(dict):
            def __getitem__(self, key):
                read.append(key)
                return dict.__getitem__(self, key)
            def get(self, key, default=None):
                read.append(key)
                return dict.get(self, key, default)
        def compile_encoder(source, dex, vocabulary, **_):
            seen['dex'] = dex
            return 'CATALOG'
        def load_factory(path, **kwargs):
            seen['kwargs'] = kwargs
            raise _Stop()
        from pokezero import rulesets
        runtime = self.runtime(name=None)
        pinned_tree = rulesets.of(None, None).simulator_compiled_tree_sha256
        runtime['showdown'] = dict(runtime['showdown'], commit=champion.showdown_revision,
                                   compiled_tree_sha256=pinned_tree)
        verify, check, node = mock.Mock(), mock.Mock(), mock.Mock(return_value=json.dumps(dict(sha256=pinned_tree)))
        source = mock.Mock()
        _preload()
        with contextlib.ExitStack() as stack:
            for patch in (mock.patch.object(evaluation.Artifact, 'document',
                                            side_effect=[runtime, dict(tokens=['x'], oov_buckets=1, aliases={})]),
                          mock.patch('pokezero.local_showdown.checkout_simulator_revision',
                                     return_value=champion.showdown_revision),
                          mock.patch('pokezero.declared_binding.verify_mechanics_checkout', verify),
                          mock.patch('pokezero.declared_binding.check_checkout', check),
                          mock.patch('pokezero.declared_binding.checked_dex', check),
                          mock.patch('pokezero.v5_worker._source', source), mock.patch('pokezero.v5_worker._probe'),
                          mock.patch('subprocess.check_output', node),
                          mock.patch('pokezero.dex.load_showdown_dex_cached', return_value='CACHED_DEX'),
                          mock.patch('pokezero.randbat.load_gen3_randbat_source_cached',
                                     return_value=NS(metadata=NS(source_hash=champion.belief_set_source_hash))),
                          mock.patch('pokezero.category_vocab.CategoryVocabulary', return_value='VOCABULARY'),
                          mock.patch('pokezero.live_protocol_actor._vocab_sha', return_value=champion.category_vocab_sha256),
                          mock.patch('pokezero.v5_phasec.category_binding', return_value='c' * 64),
                          mock.patch('gpu_engine.public_belief.compile_source', return_value='COMPILED'),
                          mock.patch('gpu_engine.v4_encoder.compile_encoder', side_effect=compile_encoder),
                          mock.patch('gpu_engine.v5_live_protocol.archive_law', return_value=None),
                          mock.patch('gpu_engine.v5_live_protocol.archive_set_source', return_value=None),
                          mock.patch('gpu_engine.v5_live_protocol.archive_mechanics_revision', return_value=None),
                          mock.patch('gpu_engine.v5_live_protocol.load_factory', side_effect=load_factory),
                          *self.agreeing({}, (None, None))):
                stack.enter_context(patch)
            with self.assertRaises(_Stop):
                evaluation._factory(Protocol(self.protocol()), self.request())
        self.assertFalse(verify.called)
        self.assertFalse(check.called)
        self.assertTrue(source.called)
        self.assertTrue(node.called)   # the compiled-tree check of today
        self.assertEqual(read, ['runtime', 'label_vocabulary_sha256', 'deterministic'])   # no new key is read
        self.assertEqual(seen['dex'], 'CACHED_DEX')
        kwargs = seen['kwargs']
        self.assertIsNone(kwargs['expected_set_source'])
        self.assertIsNone(kwargs['expected_mechanics_revision'])
        self.assertNotIn('expected_v5_calc_sha256', kwargs)
        self.assertEqual(kwargs['contract'], replace(champion, checkpoint_sha256='b' * 64, model_config_sha256='e' * 64,
                                                     set_posterior_law=None))


ROOT = os.environ.get('POKEZERO_SHOWDOWN_ROOT')
DEC_ROOT = os.environ.get('POKEZERO_SEARCH_TABLES_ROOT_24C80EEF')


@unittest.skipUnless(ROOT and DEC_ROOT, 'needs built checkouts of the default pin (POKEZERO_SHOWDOWN_ROOT) and of '
                     'sets-24c80eef (POKEZERO_SEARCH_TABLES_ROOT_24C80EEF)')
class LineageCoverageTests(unittest.TestCase):
    """Every species, move, ability and item of any variant of the declared source has its own enumerated row in the
    lineage's category vocabulary (never a spare, hashed row): a team member that matches a variant of the declared
    source encodes no name as unknown."""

    def test_every_name_of_every_variant_has_its_own_row(self):
        from pokezero.dex import load_showdown_dex_cached, normalize_id
        tables = set_source.load(DEC, set_source_root=DEC_ROOT, mechanics_root=ROOT)
        vocabulary, dex = tables.category_vocabulary, load_showdown_dex_cached(ROOT)
        enumerated = range(1, len(vocabulary.tokens) + 1)
        missing, checked = [], 0
        for key, universe in tables.world.source.universes.items():
            info = dex.species_info(universe.variants[0].species)
            names = [f'species:{info.name if info is not None and info.name else universe.variants[0].species}']
            for variant in universe.variants:
                names += [f'move:{normalize_id(m)}' for m in variant.moves]
                names += [f'belief:possible_move:{normalize_id(m)}' for m in variant.moves]
                names += [f'belief:possible_ability:{normalize_id(variant.ability)}'] if variant.ability else []
                names += [f'belief:possible_item:{normalize_id(variant.item)}'] if variant.item else []
            for name in names:
                checked += 1
                if vocabulary.encode(name) not in enumerated:
                    missing.append(name)
        self.assertGreater(checked, 1000)
        self.assertEqual(sorted(set(missing)), [])
        for move in ('psybeam', 'hiddenpowerwater'):   # December's own two names, written out here
            self.assertIn(vocabulary.encode(f'belief:possible_move:{move}'), enumerated)



@unittest.skipUnless(importlib.util.find_spec('numpy') is not None, 'requires numpy (the archives)')
class RunAgreementTests(unittest.TestCase):
    """The staged evaluator's request check (v5_evaluation._check_request, through _run_agreement): the RUN's declaration
    (bound by its digest) against the runtime, the protocol and the archive (bound by its digest), in BOTH directions.
    Each side declares ALONE, with every other side absent, and each is refused by name; undeclared everywhere and
    declared consistently everywhere pass."""

    CALC = '9' * 64

    def check(self, *, run=None, runtime=None, protocol=None, archive=None, archive_sha256=None):
        from pokezero import v5_evaluation as evaluation
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'a.npz'
            digest = _archive(path, archive or {})
            request = NS(archive_path=path, snapshot=NS(archive_sha256=digest if archive_sha256 is None else archive_sha256))
            runtime_document = dict(showdown=dict(root='/unit/showdown'), **(runtime or {}))
            protocol_document = dict(runtime=dict(path='/unit/runtime.json', sha256='a' * 64), model_sha256='e' * 64,
                                     **(protocol or {}))
            with mock.patch.object(evaluation, '_check_request_binding', return_value=dict(run or {})), \
                    mock.patch.object(evaluation.Artifact, 'document', return_value=runtime_document), \
                    mock.patch('pokezero.declared_binding.calculator_commitment', return_value=self.CALC):
                evaluation._check_request(request, protocol_document, NS(sha256='0' * 64), 'd' * 64)

    def refused(self, needle, **sides):
        with self.assertRaises(ValueError) as caught:
            self.check(**sides)
        self.assertIn(needle, str(caught.exception))

    @staticmethod
    def built_layer(*, law=None, mechanics=REV):
        """A calculator layer declaration as v5_calc_model.build writes it for a December run under ``law`` and
        ``mechanics`` (its K1 entry and Showdown revision); its commitment is the test's CALC."""
        from pokezero import v5_calc as v5
        from pokezero.posterior_law_flag import run_declaration
        record = set_source.LINEAGES[DEC]
        k1 = dict(sha256=record.k1_tables_sha256, prior_sha256=record.k1_prior_sha256, source_hash=record.source_hash,
                  declared=None, law=law)
        if law is not None:
            k1.update(law_sha256=run_declaration(law, DEC)[1], held_column=v5.HELD_ITEM_COLUMN)
        from pokezero import mechanics_revision
        showdown = mechanics_revision.champion_revision() if mechanics is None else mechanics
        return dict(version='v5calc', calc=dict(k1=k1, source=dict(showdown=showdown)), width=512)

    def test_undeclared_everywhere_and_declared_consistently_pass(self):
        from pokezero import mechanics_revision
        self.check()
        with _registered(REV):
            run = mechanics_revision.write_declaration(set_source.write_declaration({}, DEC), REV)
            run['v5_calc_sha256'] = self.CALC
            self.check(run=run, runtime=dict(set_source=dict(name=DEC, root='/unit/december'), mechanics_revision=REV),
                       protocol=dict(v5_calc_sha256=self.CALC),
                       archive=dict(mechanics_revision.write_declaration(set_source.write_declaration({}, DEC), REV),
                                    v5_calc=self.built_layer()))

    def test_a_layer_committed_to_but_built_under_another_law_is_refused(self):
        # run, protocol and archive all carry law 3 and the same commitment; the committed layer was built law-off
        from pokezero import mechanics_revision, posterior_law_flag as law
        with _registered(REV):
            base = mechanics_revision.write_declaration(set_source.write_declaration({}, DEC), REV)
            lawful = law.write_declaration(dict(base), *law.run_declaration(3, DEC))
            run = dict(lawful, v5_calc_sha256=self.CALC)
            self.refused('evaluation archive: the calculator was built under set-posterior law None',
                         run=run, runtime=dict(set_source=dict(name=DEC, root='/unit/december'), mechanics_revision=REV),
                         protocol=dict(v5_calc_sha256=self.CALC),
                         archive=dict(lawful, v5_calc=self.built_layer(law=None)))
            try:
                self.check(run=run, runtime=dict(set_source=dict(name=DEC, root='/unit/december'), mechanics_revision=REV),
                           protocol=dict(v5_calc_sha256=self.CALC), archive=dict(lawful, v5_calc=self.built_layer(law=3)))
            except Exception as error:
                self.fail(f'a layer built under the run\'s own law was refused: {error!r}')

    def test_the_run_alone_declares(self):
        from pokezero import mechanics_revision
        self.refused(f"the run declares set source '{DEC}', but its runtime carries None",
                     run=set_source.write_declaration({}, DEC))
        with _registered(REV):
            self.refused(f"the run declares mechanics revision '{REV}', but its runtime carries None",
                         run=mechanics_revision.write_declaration({}, REV))
        self.refused(f"the run declares calculator commitment '{self.CALC}', but its protocol carries None",
                     run=dict(v5_calc_sha256=self.CALC))
        # an orphan lineage digest (no name) is refused by the declaration reader
        with self.assertRaises(SetSourceError):
            self.check(run=dict(set_source_sha256=set_source.LINEAGES[DEC].sha256))

    def test_the_runtime_alone_declares(self):
        self.refused(f"the run declares set source None, but its runtime carries '{DEC}'",
                     runtime=dict(set_source=dict(name=DEC, root='/unit/december')))
        with _registered(REV):
            self.refused(f"the run declares mechanics revision None, but its runtime carries '{REV}'",
                         runtime=dict(mechanics_revision=REV))

    def test_the_protocol_alone_declares(self):
        self.refused('v5_calc_sha256 is accepted only beside a runtime that declares',
                     protocol=dict(v5_calc_sha256=self.CALC))

    def test_the_archive_alone_declares(self):
        from pokezero import mechanics_revision
        self.refused(f"the run declares set source None, but its archive carries '{DEC}'",
                     archive=set_source.write_declaration({}, DEC))
        with _registered(REV):
            self.refused(f"the run declares mechanics revision None, but its archive carries '{REV}'",
                         archive=mechanics_revision.write_declaration({}, REV))
        # a calculator layer on an archive that declares nothing else, under a run that declares nothing: the
        # undeclared evaluation, unchanged (its legacy v5 layer is the archive's own); beside a declared set source the
        # same layer is compared with the run's commitment
        try:
            self.check(archive=dict(v5_calc={'layer': 'unit'}))
        except Exception as error:
            self.fail(f'an undeclared archive with a legacy calculator was refused: {error!r}')
        self.refused(f"the run declares calculator commitment None, but its archive carries '{self.CALC}'",
                     run=set_source.write_declaration({}, DEC),
                     runtime=dict(set_source=dict(name=DEC, root='/unit/december')),
                     archive=dict(set_source.write_declaration({}, DEC), v5_calc={'layer': 'unit'}))

    @unittest.skipUnless(HAS_TORCH, 'requires torch')
    def test_a_real_undeclared_v5_calculator_archive_is_evaluated_as_on_main(self):
        # An undeclared legacy archive carrying the v5 calculator layer (a v2 checkpoint with the layer, exported as
        # the fused trainer exports it): the run, the runtime and the archive declare nothing, so nothing is compared.
        import test_v2_trainer as tt
        from test_v5_calc_layer import stand_in
        from pokezero import v2_trainer as v2, v5_evaluation as evaluation
        model, loss, train = tt.configurations()
        tables, layer = stand_in(model.width)
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / 'legacy.pt'
            v2.save_checkpoint(checkpoint, v2.create(model, loss, train, enable_v5=True, self_moves=True,
                                                     v5_calc=(tables, layer)))
            archive = Path(directory) / 'legacy.npz'
            v2.export_actor(checkpoint, archive, expected_self_moves=True)
            from pokezero import v5_calc_model as cm
            from pokezero.declared_refusal import archive_metadata
            self.assertIn(cm.METADATA_KEY, archive_metadata(archive.read_bytes(), context='test'))
            digest = hashlib.sha256(archive.read_bytes()).hexdigest()
            runtime_document = dict(showdown=dict(root='/unit/showdown'))
            protocol_document = dict(runtime=dict(path='/unit/runtime.json', sha256='a' * 64), model_sha256='e' * 64)
            with mock.patch.object(evaluation, '_check_request_binding', return_value={}), \
                    mock.patch.object(evaluation.Artifact, 'document', return_value=runtime_document):
                try:
                    evaluation._check_request(NS(archive_path=archive, snapshot=NS(archive_sha256=digest)),
                                              protocol_document, NS(sha256='0' * 64), 'd' * 64)
                except Exception as error:
                    self.fail(f'a real undeclared v5-calculator archive was refused: {error!r}')
                self.assertEqual(evaluation._run_agreement({}, protocol_document, runtime_document, archive, digest),
                                 dict(set_source=None, mechanics_revision=None, v5_calc_sha256=None, law=(None, None)))

    def test_hostile_str_likes_are_refused_by_type_before_any_comparison(self):
        """A str subclass whose ==, != and hash raise, standing in for each declared value of the run and the runtime:
        every one is refused by the module's own error (a ValueError), never by the hostile comparison's."""
        from pokezero import mechanics_revision, posterior_law_flag as law

        class Hostile(str):
            def __eq__(self, other):
                raise RuntimeError('compared')

            def __ne__(self, other):
                raise RuntimeError('compared')

            def __hash__(self):
                raise RuntimeError('hashed')

        version, digest = law.run_declaration(3)
        with _registered(REV):
            cases = {
                'run set source': dict(run={'set_source': Hostile(DEC),
                                            'set_source_sha256': set_source.LINEAGES[DEC].sha256}),
                'run lineage digest': dict(run={'set_source': DEC,
                                                'set_source_sha256': Hostile(set_source.LINEAGES[DEC].sha256)}),
                'run mechanics revision': dict(run={'mechanics_revision': Hostile(REV)}),
                'run calculator commitment': dict(run={'v5_calc_sha256': Hostile(self.CALC)}),
                'run law hash': dict(run={'set_posterior_law': version, 'set_posterior_law_sha256': Hostile(digest)}),
                'runtime set source': dict(runtime=dict(set_source=dict(name=Hostile(DEC), root='/unit/december'))),
                'runtime mechanics revision': dict(runtime=dict(mechanics_revision=Hostile(REV))),
                'protocol calculator commitment': dict(runtime=dict(set_source=dict(name=DEC, root='/unit/december')),
                                                       protocol=dict(v5_calc_sha256=Hostile(self.CALC))),
            }
            for label, sides in cases.items():
                with self.subTest(value=label):
                    with self.assertRaises(ValueError):
                        self.check(**sides)

    def test_the_law_is_the_runs_recomputed_and_the_archive_must_carry_it(self):
        from pokezero import posterior_law_flag as law
        run = law.write_declaration({}, *law.run_declaration(3))
        self.check(run=run, archive=dict(run))
        self.refused('the run declares set-posterior law', run=run)                       # archive without it
        self.refused('the run declares set-posterior law (None, None), but its archive carries', archive=dict(run))
        other = law.write_declaration({}, *law.run_declaration(2))
        self.refused('the run declares set-posterior law', run=run, archive=other)
        # a run whose recorded law hash is not the law over its own inputs
        forged = law.write_declaration({}, 3, 'f' * 64)
        self.refused("set_posterior_law hash is not the law over its own set source's inputs", run=forged,
                     archive=dict(forged))

    def test_a_declared_run_with_an_undeclared_runtime_is_refused_at_the_factory(self):
        from pokezero import mechanics_revision, posterior_law_flag as law, v5_evaluation as evaluation, v5_run
        undeclared_runtime = dict(showdown=dict(root='/unit/showdown'))
        protocol = dict(runtime=dict(path='/unit/runtime.json', sha256='a' * 64),
                        label_vocabulary_sha256=set_source.LINEAGES[DEC].label_vocabulary_sha256,
                        model_sha256='e' * 64, deterministic=True)
        with tempfile.TemporaryDirectory() as directory, _registered(REV):
            root = Path(directory)
            archive_path = root / 'a.npz'
            digest = _archive(archive_path, {})
            declared_archive_path = root / 'declared.npz'
            declared_digest = _archive(declared_archive_path, set_source.write_declaration({}, DEC))

            def make_request(path, sha256):
                return v5_run.EvaluationRequest(
                    declared_games=1_000_000, declaration_sha256='d' * 64, protocol_sha256='0' * 64,
                    snapshot=NS(checkpoint_sha256='b' * 64, model_sha256='e' * 64, archive_sha256=sha256),
                    run_directory=root, checkpoint_path=root / 'c.pt', archive_path=path)

            law_decl = law.write_declaration({}, *law.run_declaration(3))
            factory_cases = (
                ('declared run set source vs undeclared runtime',
                 set_source.write_declaration({}, DEC), archive_path, digest,
                 f"the run declares set source '{DEC}', but its runtime carries None"),
                ('declared run mechanics vs undeclared runtime',
                 mechanics_revision.write_declaration({}, REV), archive_path, digest,
                 f"the run declares mechanics revision '{REV}', but its runtime carries None"),
                ('declared run calculator vs undeclared protocol',
                 dict(v5_calc_sha256=self.CALC), archive_path, digest,
                 f"the run declares calculator commitment '{self.CALC}', but its protocol carries None"),
                ('declared run law vs undeclared archive',
                 law_decl, archive_path, digest,
                 'the run declares set-posterior law'),
                ('undeclared run vs declared archive',
                 {}, declared_archive_path, declared_digest,
                 f"the run declares set source None, but its archive carries '{DEC}'"),
            )
            for label, run_decl, path, sha256, needle in factory_cases:
                with self.subTest(case=label), \
                        mock.patch.object(evaluation.Artifact, 'document', return_value=undeclared_runtime), \
                        mock.patch('pokezero.v5_deferred_evaluation.read_evaluation_declaration', return_value=run_decl), \
                        mock.patch('pokezero.v5_worker._source', side_effect=_past('source checked')):
                    with self.assertRaises(ValueError) as caught:
                        evaluation._factory(protocol, make_request(path, sha256))
                    self.assertIn(needle, str(caught.exception))

            # Declared run + matching declared runtime + undeclared archive: refused by name at _check_request.
            self.refused(f"the run declares set source '{DEC}', but its archive carries None",
                         run=set_source.write_declaration({}, DEC),
                         runtime=dict(set_source=dict(name=DEC, root='/unit/december')),
                         archive={})

            # Non-EvaluationRequest on an undeclared runtime stays unchanged (does not read a run declaration).
            with mock.patch.object(evaluation.Artifact, 'document', return_value=undeclared_runtime), \
                    mock.patch('pokezero.v5_deferred_evaluation.read_evaluation_declaration',
                               side_effect=AssertionError('run declaration read for non-EvaluationRequest')), \
                    mock.patch('pokezero.v5_worker._source', side_effect=_Stop):
                with self.assertRaises(_Stop):
                    evaluation._factory(protocol, NS(archive_path=archive_path,
                                                     snapshot=NS(archive_sha256=digest)))

    def test_the_archive_side_reads_only_the_bound_bytes(self):
        from pokezero import declared_refusal, v5_evaluation as evaluation, v5_run
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / 'a.npz'
            path.write_bytes(b'PK\x03\x04not a valid zip and not the bound bytes')
            bound = hashlib.sha256(b'the bound archive').hexdigest()
            runtime_document = dict(showdown=dict(root='/unit/showdown'))
            protocol_document = dict(runtime=dict(path='/unit/runtime.json', sha256='a' * 64),
                                     model_sha256='e' * 64, deterministic=True)
            request = v5_run.EvaluationRequest(
                declared_games=1_000_000, declaration_sha256='d' * 64, protocol_sha256='0' * 64,
                snapshot=NS(checkpoint_sha256='b' * 64, model_sha256='e' * 64, archive_sha256=bound),
                run_directory=root, checkpoint_path=root / 'c.pt', archive_path=path)

            # Both _check_request and direct _factory refuse mismatched archive bytes BEFORE parsing metadata.
            with mock.patch.object(declared_refusal, 'archive_metadata',
                                   side_effect=AssertionError('unbound archive bytes were parsed')), \
                    mock.patch.object(evaluation.Artifact, 'document', return_value=runtime_document), \
                    mock.patch.object(evaluation, '_check_request_binding', return_value={}), \
                    mock.patch('pokezero.v5_deferred_evaluation.read_evaluation_declaration', return_value={}), \
                    mock.patch('pokezero.v5_worker._source', side_effect=_past('source checked')):
                for call in (
                    lambda: evaluation._check_request(request, protocol_document, NS(sha256='0' * 64), 'd' * 64),
                    lambda: evaluation._factory(protocol_document, request),
                ):
                    with self.assertRaises(ValueError) as caught:
                        call()
                    self.assertIn(f'not the bound {bound}', str(caught.exception))

            # Bound non-archive bytes: accepted as carrying no declarations.
            path.write_bytes(b'not a zip')
            bound_non_zip = hashlib.sha256(b'not a zip').hexdigest()
            request = replace(request, snapshot=NS(checkpoint_sha256='b' * 64, model_sha256='e' * 64,
                                                   archive_sha256=bound_non_zip))
            with mock.patch.object(evaluation.Artifact, 'document', return_value=runtime_document), \
                    mock.patch.object(evaluation, '_check_request_binding', return_value={}):
                evaluation._check_request(request, protocol_document, NS(sha256='0' * 64), 'd' * 64)

# ----------------------------------------------------------------------------------------------------------------------
# Round 3: standalone pairing (P2-10), the legacy calculator (P1-7), the Torch calculator (P1-8) and --config (P2-11).

def _record(**fields):
    """The December record with ``fields`` replaced (registered for the test), so a unit model can carry some of a
    lineage's vocabulary bindings and not others."""
    record = set_source.LINEAGES[DEC]._replace(**fields)
    return mock.patch.object(set_source, 'LINEAGES', MappingProxyType({DEC: record}))


@unittest.skipUnless(HAS_TORCH, 'requires torch')
class StandaloneArtifactTests(unittest.TestCase):
    """gpu_engine.v5_model.export and load, the real functions, on a real unit checkpoint and the archive exported from it,
    with declarations written into their metadata (digests rebound)."""

    @classmethod
    def setUpClass(cls):
        import test_v2_trainer as tt
        from pokezero import v2_trainer as v2
        cls.directory = tempfile.TemporaryDirectory()
        cls.root = Path(cls.directory.name)
        cls.model, loss, train = tt.configurations()
        cls.checkpoint = cls.root / 'undeclared.pt'
        v2.save_checkpoint(cls.checkpoint, v2.create(cls.model, loss, train, enable_v5=True, self_moves=True))
        cls.archive = cls.root / 'undeclared.npz'
        cls.receipt = v2.export_actor(cls.checkpoint, cls.archive, expected_self_moves=True)
        cls.count = 0

    @classmethod
    def tearDownClass(cls):
        cls.directory.cleanup()

    def fresh(self, suffix):
        type(self).count += 1
        return self.root / f'{self.count}{suffix}'

    def export(self, declarations, **expected):
        import torch
        from gpu_engine import v5_model
        payload = torch.load(self.checkpoint, map_location='cpu', weights_only=True)
        payload['metadata'] = dict(payload['metadata'], **declarations)
        payload['metadata_sha256'] = v5_model._sha(payload['metadata'])
        path = self.fresh('.pt')
        torch.save(payload, path)
        expected.setdefault('expected_set_posterior_law', None)   # the run's law (off), stated as a declared run must
        return v5_model.export(path, self.fresh('.npz'), expected_checkpoint_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                               enable_v5=True, self_moves=True, **expected)

    def load(self, declarations, **expected):
        import numpy as np
        from gpu_engine import v5_model
        with np.load(self.archive) as archive:
            arrays = {name: archive[name] for name in archive.files}
        metadata = dict(json.loads(arrays.pop('metadata_json').tobytes()), **declarations)
        path = self.fresh('.npz')
        with path.open('xb') as stream:
            np.savez_compressed(stream, metadata_json=np.frombuffer(json.dumps(metadata, sort_keys=True).encode(), np.uint8),
                                **arrays)
        expected.setdefault('expected_set_posterior_law', None)   # the run's law (off), stated as a declared run must
        return v5_model.load(path, expected_archive_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                             expected_checkpoint_sha256=self.receipt['checkpoint_sha256'],
                             expected_category_vocabulary_sha256=self.model.category_vocabulary_sha256,
                             expected_label_vocabulary_sha256=self.model.label_vocabulary.sha256, enable_v5=True, **expected)

    def refused(self, declarations, message, **expected):
        for route, call, context in (('export', self.export, 'v5 checkpoint export'),
                                     ('load', self.load, 'v5 actor archive')):
            with self.subTest(route=route):
                with self.assertRaises(ValueError) as caught:
                    call(declarations() if callable(declarations) else declarations, **expected)
                self.assertIn(f'{context}: {message}', str(caught.exception))

    def test_a_mechanics_only_artifact_is_refused_at_load_and_export(self):
        with _registered(REV):
            self.refused({'mechanics_revision': REV}, f'the default set source on mechanics revision {REV} is unsupported',
                         expected_mechanics_revision=REV)

    def test_a_stripped_source_with_a_matching_mechanics_only_expectation_is_refused(self):
        with _registered(REV), _record(label_vocabulary_sha256=self.model.label_vocabulary.sha256):
            self.refused({'mechanics_revision': REV},
                         f"the model's label vocabulary is set source '{DEC}''s, which the artifact does not declare",
                         expected_mechanics_revision=REV)

    def test_a_stripped_source_with_a_lineage_category_binding_alone_is_refused(self):
        message = f"the model's category vocabulary binding is set source '{DEC}''s, which the artifact does not declare"
        with _registered(REV), _record(category_vocabulary_binding=self.model.category_vocabulary_sha256):
            self.refused({}, message)                                                     # nothing declared
            self.refused({'mechanics_revision': REV}, message, expected_mechanics_revision=REV)   # mechanics-only

    def test_a_declared_models_label_vocabulary_alone_must_be_the_lineages(self):
        same = dict(category_vocabulary_binding=self.model.category_vocabulary_sha256,
                    category_vocab_size=self.model.category_vocab_size)
        with _record(**same):   # category binding and size are the lineage's; the label vocabulary is not
            self.refused(lambda: set_source.write_declaration({}, DEC),
                         f"the model's vocabularies are not set source '{DEC}''s lineage's", expected_set_source=DEC)
        with _record(**same, label_vocabulary_sha256=self.model.label_vocabulary.sha256):   # all three: admitted
            self.assertEqual(set_source.read_declaration(self.export(set_source.write_declaration({}, DEC),
                                                                     expected_set_source=DEC))[0], DEC)
            if HAS_JAX:   # a successful load returns JAX arrays
                self.load(set_source.write_declaration({}, DEC), expected_set_source=DEC)

    def test_a_declared_artifact_carrying_the_legacy_calculator_is_refused_at_load_and_export(self):
        legacy = {'damage_calc': {'version': 'v1'}}
        self.refused(dict(set_source.write_declaration({}, DEC), **legacy),
                     'an artifact declaring set_source, set_source_sha256 carries the legacy damage-calc layer',
                     expected_set_source=DEC)
        with _registered(REV):
            self.refused(dict(set_source.write_declaration({'mechanics_revision': REV}, DEC), **legacy),
                         'an artifact declaring set_source, set_source_sha256, mechanics_revision carries the legacy',
                         expected_set_source=DEC, expected_mechanics_revision=REV)

    def test_undeclared_artifacts_load_and_export_as_before(self):
        self.assertNotIn('set_source', self.export({}))
        if HAS_JAX:   # a successful load returns JAX arrays
            self.load({})


class _StopHere(Exception):
    pass


class DeclaredLegacyCalculatorTrainerTests(unittest.TestCase):
    """The trainer's own admission (create) and restore refuse the legacy calculator for a declared run."""

    def sides(self):
        return (dict(set_source=DEC), dict(set_source=DEC, mechanics_revision=REV), dict(v5_calc_sha256='a' * 64))

    def test_create_refuses_the_legacy_calculator_for_a_declared_run(self):
        from pokezero import v2_trainer as v2
        with _registered(REV):
            for side in self.sides():
                with self.subTest(side=side), self.assertRaises(ValueError) as caught, \
                        mock.patch.object(v2, '_check_run_calculator', side_effect=_past('the calculator checked')):
                    v2.create(None, None, None, enable_v5=True, self_moves=True, damage_calc=('tables', {}), **side)
                self.assertIn('trainer runtime: the legacy damage calculator is refused for a run declaring '
                              f"{', '.join(side)}", str(caught.exception))

    def test_restore_refuses_the_legacy_calculator_for_a_declared_run_before_reading_the_checkpoint(self):
        from pokezero import v2_trainer as v2
        with _registered(REV), mock.patch('pokezero.checkpoint_self_moves.checked_checkpoint',
                                          side_effect=_past('the checkpoint read')):
            for side in self.sides():
                with self.subTest(side=side), self.assertRaises(ValueError) as caught:
                    v2.load_checkpoint('/unit/c.pt', enable_v5=True, damage_calc=('tables', {}), **side)
                self.assertIn('checkpoint resume: the legacy damage calculator is refused for a run declaring',
                              str(caught.exception))

    def test_an_undeclared_run_takes_the_legacy_calculator_as_before(self):
        from pokezero import v2_trainer as v2
        with mock.patch('pokezero.checkpoint_self_moves.checked_checkpoint', side_effect=_StopHere), \
                self.assertRaises(_StopHere):
            v2.load_checkpoint('/unit/c.pt', enable_v5=True, damage_calc=('tables', {}))


DECEMBER_CALCULATOR_FLAGS = ('--v5-calc', 'v1', '--v5-calc-k1', '/unit/k1/tables.json', '--v5-calc-k1-sha256', 'c' * 64,
                             '--v5-calc-store', 'jax', '--v5-calc-packed', '--v5-calc-chunk', '4096',
                             '--v5-calc-live-gate', '4')


class FusedCalculatorFlagTests(unittest.TestCase):
    """v2_fused.prepare: a declared plan refuses the calculator paths not bound to its declaration, by name, before the
    runtime is probed; the December launch's calculator flags pass."""

    def args(self, *extra):
        from gpu_engine import v2_fused
        return v2_fused.parse_args(['--reference-run', '/unit/reference', '--out', '/unit/out', '--declaration',
                                    '/unit/d.json', '--declaration-sha256', 'a' * 64, '--runtime', '/unit/r.json',
                                    '--runtime-sha256', 'b' * 64, '--plan-arm', 'B0', *extra])

    def prepare(self, plan, args):
        from gpu_engine import v2_fused
        from pokezero import mechanics_revision
        runtime = mechanics_revision.write_declaration({}, getattr(plan, 'mechanics_revision', None))
        inputs = NS(plan=plan, runtime=runtime, gender_policy=None)
        with mock.patch('pokezero.v5_worker.load_inputs', return_value=inputs), \
                mock.patch('pokezero.v5_worker._probe', side_effect=_StopHere):
            return v2_fused.prepare(args)

    def plans(self):
        engine = _engine_revision()
        return {'set source and mechanics': NS(set_source=DEC, mechanics_revision=engine, v5_calc_sha256='d' * 64),
                'mechanics only': NS(set_source=None, mechanics_revision=engine, v5_calc_sha256=None),
                'commitment only': NS(set_source=None, mechanics_revision=None, v5_calc_sha256='d' * 64)}

    def test_the_december_calculator_flags_pass_admission(self):
        from gpu_engine.mechanics_guard import EngineMechanicsMismatch
        args = self.args(*DECEMBER_CALCULATOR_FLAGS)
        for label, plan in self.plans().items():
            with self.subTest(plan=label):
                if plan.mechanics_revision is None:
                    with self.assertRaisesRegex(EngineMechanicsMismatch, r'v2_fused\.prepare runtime: .*undeclared'):
                        self.prepare(plan, args)
                else:
                    with self.assertRaises(_StopHere):   # reached the probe: admitted
                        self.prepare(plan, args)

    def test_a_declared_plan_refuses_the_unbound_calculator_flags(self):
        from gpu_engine.mechanics_guard import EngineMechanicsMismatch
        cases = {'--damage-calc': ('--damage-calc', 'v1'), '--damage-calc-cudagraph': ('--damage-calc-cudagraph',),
                 '--v5-calc-cudagraph': ('--v5-calc-cudagraph',), "--v5-calc-store 'torch'": ('--v5-calc-store', 'torch')}
        for flag, extra in cases.items():
            args = self.args(*extra)
            for label, plan in self.plans().items():
                with self.subTest(flag=flag, plan=label):
                    if plan.mechanics_revision is None:
                        with self.assertRaisesRegex(EngineMechanicsMismatch, r'v2_fused\.prepare runtime: .*undeclared'):
                            self.prepare(plan, args)
                    else:
                        with self.assertRaises(ValueError) as caught:
                            self.prepare(plan, args)
                        self.assertIn(f'training launch: {flag} ', str(caught.exception))

    def test_an_undeclared_fused_plan_is_refused_before_calculator_flags(self):
        """On the December GPU engine, v2_fused.prepare refuses undeclared plans with EngineMechanicsMismatch
        before admitting any calculator flag; declared plans exercise all calculator-flag admissions and
        refusals in the two tests above."""
        from gpu_engine.mechanics_guard import EngineMechanicsMismatch
        plan = NS(set_source=None, mechanics_revision=None, v5_calc_sha256=None)
        for extra in (('--damage-calc', 'v1', '--damage-calc-cudagraph'), ('--v5-calc-store', 'torch', '--v5-calc-cudagraph')):
            with self.subTest(flags=extra), self.assertRaisesRegex(EngineMechanicsMismatch,
                                                                   r'v2_fused\.prepare runtime: .*undeclared'):
                self.prepare(plan, self.args(*extra))

    def test_a_config_carrying_an_uncarried_declaration_key_is_refused_by_presence(self):
        from gpu_engine import v2_fused
        from pokezero import v5_run
        expected = ('mixture_calc', 'mixture_law', 'set_source_sha256', 'set_posterior_law_sha256',
                    'v5_calc', 'v5_calc_sha256', 'learner_token_backward')
        for key in expected:   # the written list, not the module's tuple: removing a key fails its own refusal below
            values = (None, '', 0, False, 'not-a-digest', 'a' * 64)
            if key == 'learner_token_backward':   # the valid mode itself is refused too, as well as malformed and null
                values = (v5_run.LEARNER_TOKEN_BACKWARD, None, '', 'fixed-role-fp32-v2', 1, True)
            for value in values:
                with self.subTest(key=key, value=value), tempfile.TemporaryDirectory() as directory:
                    config = Path(directory) / 'config.json'
                    config.write_text(json.dumps({key: value, 'runtime': {}, 'labels': {}, 'bank': {}}))
                    with mock.patch('pokezero.v5_worker._record', side_effect=_past('runtime read')), \
                            self.assertRaises(ValueError) as caught:
                        v2_fused.prepare(NS(config=str(config), arm='B', iterations=1))
                    self.assertIn(f'training launch: the config carries {key}, which a --config launch cannot carry',
                                  str(caught.exception))
        self.assertEqual(set(v2_fused.CONFIG_UNCARRIED_KEYS), set(expected))
        with tempfile.TemporaryDirectory() as directory:   # without them: as before, on to the runtime
            config = Path(directory) / 'config.json'
            config.write_text(json.dumps({'runtime': {}, 'labels': {}, 'bank': {}}))
            with mock.patch('pokezero.v5_worker._record', side_effect=_StopHere), self.assertRaises(_StopHere):
                v2_fused.prepare(NS(config=str(config), arm='B', iterations=1))


def _unit_calculator(**extra):
    import numpy as np
    from pokezero import declared_binding, v5_calc_classes
    tables = {'c.a': np.arange(4, dtype=np.int32), 'k.b': np.ones((2, 3), np.float32), 'rung.M': np.zeros(10, np.int32),
              'rung.R': np.zeros(2, np.int32), **extra}
    layer = dict(version='v5calc', calc=dict(tables_sha256=v5_calc_classes.tables_sha256(tables), rung=dict(M=10, R=2),
                                             k1=dict(law=None)), width=512)
    return tables, layer, declared_binding.calculator_commitment(layer)


class DeclaredStoreBackendTests(unittest.TestCase):
    """v5_calc_model.add_store_features (the store entry) refuses the Torch calculator and its CUDA graph for a declared
    run, before reading the store; undeclared Torch is unchanged."""

    def test_a_declared_store_refuses_the_torch_backend_and_its_graph(self):
        from pokezero import v5_calc_model as layer
        for options, message in ((dict(backend='torch'), "backend 'torch' is refused"),
                                 (dict(backend='jax', graphed=True), 'a CUDA graph (graphed) is refused')):
            with self.subTest(options=options), self.assertRaises(ValueError) as caught:
                layer.add_store_features(_Sealed(), None, None, binding=('a' * 64, {}), **options)
            self.assertIn(message, str(caught.exception))

    def test_an_undeclared_store_takes_the_torch_backend_as_before(self):
        from pokezero import v5_calc_model as layer
        with self.assertRaisesRegex(AssertionError, "read 'tensors'"):   # past the refusal, reading the store
            layer.add_store_features(_Sealed(), None, None, backend='torch', graphed=True)


@unittest.skipUnless(HAS_JAX and HAS_TORCH, 'requires JAX and torch')
class DeclaredJaxCalculatorCacheTests(unittest.TestCase):
    """jax_feature_chunks for a declared run: the device copy is keyed by the commitment, and the tables are checked
    against it on a cold admission and on a warm reuse alike; a rung override refuses. (No chunk is computed: the row
    count is zero, so nothing is compiled.)"""

    def chunks(self, tables, binding, rung=None):
        import torch
        from pokezero import v5_calc_model as layer
        empty = torch.zeros((0, 1, 1), dtype=torch.int32)
        return list(layer.jax_feature_chunks(empty, empty.float(), tables, rung, binding=binding))

    def test_cold_admission_checks_the_tables_and_keys_the_copy_by_commitment(self):
        from pokezero import v5_calc_model as layer
        tables, declared, commitment = _unit_calculator()
        forged = dict(tables, **{'k.b': tables['k.b'] + 1})
        with mock.patch.dict(layer._JAX, clear=True):
            with self.assertRaisesRegex(ValueError, 'do not hash to their declaration'):
                self.chunks(forged, (commitment, declared))
            self.assertEqual(dict(layer._JAX), {})   # refused before any device copy
            self.assertEqual(self.chunks(tables, (commitment, declared)), [])
            self.assertEqual(list(layer._JAX), [('declared', commitment, 4096)])

    def test_warm_reuse_still_refuses_tables_that_are_not_the_commitments(self):
        from pokezero import v5_calc_model as layer
        tables, declared, commitment = _unit_calculator()
        forged = dict(tables, **{'k.b': tables['k.b'] + 1})
        cached = (mock.Mock(side_effect=AssertionError('no chunk to compute')), 'device tables')
        with mock.patch.dict(layer._JAX, {('declared', commitment, 4096): cached}, clear=True):
            with self.assertRaisesRegex(ValueError, 'do not hash to their declaration'):
                self.chunks(forged, (commitment, declared))
            self.assertEqual(self.chunks(tables, (commitment, declared)), [])   # the committed tables reuse the copy
            self.assertIs(layer._JAX[('declared', commitment, 4096)], cached)

    def test_a_rung_override_is_refused(self):
        from pokezero import v5_calc_model as layer
        tables, declared, commitment = _unit_calculator()
        with mock.patch.dict(layer._JAX, clear=True), \
                self.assertRaisesRegex(ValueError, 'takes its rung from its committed declaration only'):
            self.chunks(tables, (commitment, declared), rung=dict(M=10, R=2))


if __name__ == '__main__':
    unittest.main()
