"""A declared run's effective binding (pokezero.declared_binding) and the checks that compare with independent authorities
(set-source part 2, second round): K1 tables by content, the verified mechanics checkout, the calculator commitment
through creation, save, resume, export and archive load, the full ActorContract re-validation, the Phase C builders, and
the routes refused until part 3 (websocket factory, endpoint, v5 Foul Play), from either side.

Each test fails by its own assertion when the guard it names is removed. Lineage records used here are synthetic and
patched into the registry (set_source.LINEAGES) only for the test.
"""
from dataclasses import dataclass, field, replace
import hashlib
import importlib.util
import inspect
import json
import os
from pathlib import Path
import subprocess
import tempfile
from types import MappingProxyType, SimpleNamespace as NS
import unittest
from unittest import mock

import numpy as np

from pokezero import set_source
from pokezero.set_source import SetSourceError, SetSourceLineage

HAS_JAX = importlib.util.find_spec('jax') is not None
HAS_TORCH = importlib.util.find_spec('torch') is not None
DEC = 'sets-24c80eef'
REV = '0123456789abcdef0123456789abcdef01234567'


def _registered(*revisions):
    from pokezero import mechanics_revision
    return mock.patch.object(mechanics_revision, 'DECLARABLE', tuple(revisions))


def _k1_payload(**overrides):
    payload = dict(schema='pokezero.set_posterior_tables.v1', source_hash='c77b19b6990ed2e5', prior_sha256='4' * 64,
                   species={'bulbasaur': dict(variant_ids=['b1', 'b2'], level=[88, 88], pool=['tackle', 'growl'])},
                   declared={'Ca': 6})
    payload.update(overrides)
    payload['sha256'] = hashlib.sha256(json.dumps({k: v for k, v in payload.items() if k != 'sha256'}, sort_keys=True,
                                                  separators=(',', ':')).encode()).hexdigest()
    return payload


def _lineage(k1_sha256, **overrides):
    values = dict(lineage='unit-1', pin=DEC, pin_sha256='1' * 64, source_hash='c77b19b6990ed2e5',
                  source_rows_sha256='2' * 64, source_payload_sha256='3' * 64, k1_prior_sha256='4' * 64,
                  k1_tables_sha256=k1_sha256, category_vocabulary_sha256='6' * 64,
                  category_vocabulary_binding='7' * 64, category_vocab_size=917, label_vocabulary_sha256='8' * 64)
    values.update(overrides)
    return SetSourceLineage(**values)


def _patched(record):
    return mock.patch.object(set_source, 'LINEAGES', MappingProxyType({DEC: record}))


class ChampionRevisionTests(unittest.TestCase):
    def test_the_literal_champion_revision_is_the_champion_contracts(self):
        from pokezero import mechanics_revision
        from pokezero.live_protocol_actor import ActorContract
        self.assertEqual(mechanics_revision.champion_revision(), ActorContract.champion().showdown_revision)
        self.assertIs(type(mechanics_revision.champion_revision()), str)


# ---------------------------------------------------------------------------------------------------------- K1 content


class K1ContentTests(unittest.TestCase):
    def setUp(self):
        self.k1 = _k1_payload()
        self.patch = _patched(_lineage(self.k1['sha256']))
        self.patch.start()
        self.addCleanup(self.patch.stop)

    def test_the_lineage_tables_pass_and_a_fresh_copy_is_returned(self):
        checked = set_source.check_k1_tables(DEC, self.k1)
        self.assertEqual(checked, self.k1)
        self.assertIsNot(checked, self.k1)
        self.k1['species']['bulbasaur']['level'][0] = 1   # the caller's object changes after the check
        self.assertEqual(checked['species']['bulbasaur']['level'][0], 88)

    def test_a_species_row_changed_under_the_retained_digests_is_refused(self):
        forged = json.loads(json.dumps(self.k1))
        forged['species']['bulbasaur']['pool'][1] = 'hyperbeam'   # content changed, every digest kept
        with self.assertRaises(SetSourceError) as caught:
            set_source.check_k1_tables(DEC, forged)
        self.assertIn("content does not hash to the lineage's", str(caught.exception))

    def test_a_recomputed_embedded_digest_is_not_the_lineage_s(self):
        other = _k1_payload(species={'ivysaur': dict(variant_ids=['i1'], level=[84], pool=['tackle'])})
        with self.assertRaises(SetSourceError) as caught:
            set_source.check_k1_tables(DEC, other)
        self.assertIn("content does not hash to the lineage's", str(caught.exception))

    def test_another_source_or_prior_is_refused(self):
        for key, value in (('source_hash', 'f5a5265143d423af'), ('prior_sha256', '9' * 64)):
            with self.subTest(key=key):
                payload = _k1_payload(**{key: value})
                with _patched(_lineage(payload['sha256'])), self.assertRaises(SetSourceError) as caught:
                    set_source.check_k1_tables(DEC, payload)
                self.assertIn("source or prior is not the lineage's", str(caught.exception))

    def test_an_incomplete_or_non_json_payload_is_refused(self):
        for label, value in (('no species', {k: v for k, v in self.k1.items() if k != 'species'}),
                             ('no digest', {k: v for k, v in self.k1.items() if k != 'sha256'}),
                             ('empty species', dict(self.k1, species={})), ('not a mapping', [self.k1]),
                             ('a non-str key', dict(self.k1, **{'x': {1: 2}}))):
            with self.subTest(label=label), self.assertRaises(SetSourceError):
                set_source.check_k1_tables(DEC, value)

    def test_the_calculator_compiles_only_from_the_checked_copy(self):
        from pokezero import v5_calc_model as cm

        class Stop(Exception):
            pass
        seen = {}

        def fake_build(k1, text, dex, mv_key):
            seen['k1'] = k1
            raise Stop
        runtime = dict(category_vocabulary={'path': '/unit', 'sha256': 'a' * 64}, showdown={'root': '/unit', 'commit': REV})
        dex = NS()
        with mock.patch('pokezero.v5_worker._record', return_value=dict(tokens=['x'])), \
                mock.patch('pokezero.damage_calc.check_layout'), \
                mock.patch('pokezero.damage_calc.build_tables', return_value=({}, dict(V=1, text=['x']))), \
                mock.patch('pokezero.v5_calc.extend_tables', return_value={'mv_key': {}}), \
                mock.patch('pokezero.v5_calc_classes.build', side_effect=fake_build), \
                mock.patch('pokezero.v5_calc_model.check_k1_source'):
            with self.assertRaises(Stop):
                cm.build(runtime, NS(category_vocab_size=1), self.k1, set_source=DEC, dex=dex)
        self.assertEqual(seen['k1'], self.k1)
        self.assertIsNot(seen['k1'], self.k1)

    def test_a_declared_calculator_needs_the_verified_dex(self):
        from pokezero import v5_calc_model as cm
        with mock.patch('pokezero.v5_worker._record', return_value=dict(tokens=['x'])), \
                mock.patch('pokezero.damage_calc.check_layout'), \
                mock.patch('pokezero.v5_calc_model.check_k1_source'), \
                mock.patch('pokezero.dex.load_showdown_dex_cached', side_effect=AssertionError('the path-keyed cache was read')):
            with self.assertRaises(ValueError) as caught:
                cm.build(dict(category_vocabulary={}, showdown={'root': '/unit'}), NS(category_vocab_size=1), self.k1,
                         set_source=DEC)
        self.assertIn("needs the verified mechanics checkout's dex", str(caught.exception))

    def test_the_declared_k1_declaration_is_emitted_from_checked_content(self):
        from pokezero.v5_calc_model import k1_declaration
        forged = json.loads(json.dumps(self.k1))
        forged['species']['bulbasaur']['pool'][1] = 'hyperbeam'
        self.assertEqual(k1_declaration(self.k1, set_source=DEC)['sha256'], self.k1['sha256'])
        with self.assertRaises(SetSourceError):
            k1_declaration(forged, set_source=DEC)


class DefaultK1Tests(unittest.TestCase):
    def test_a_mechanics_only_declaration_checks_the_default_k1_by_content(self):
        from pokezero import declared_binding as B
        from pokezero.live_protocol_actor import ActorContract
        payload = _k1_payload(source_hash=ActorContract.champion().belief_set_source_hash)
        with mock.patch('pokezero.set_posterior_tables.K1_TABLES_SHA256', payload['sha256']), \
                mock.patch('pokezero.set_posterior_tables.K1_PRIOR_SHA256', payload['prior_sha256']):
            self.assertEqual(B._verified_default_k1(payload), payload)
            forged = json.loads(json.dumps(payload))
            forged['species']['bulbasaur']['level'][1] = 1
            with self.assertRaises(B.DeclaredBindingError) as caught:
                B._verified_default_k1(forged)
        self.assertIn('not the frozen default tables by content', str(caught.exception))


# ------------------------------------------------------------------------------------------------- the checkout

def _git_repo(root):
    run = lambda *a: subprocess.run(['git', '-C', str(root), *a], check=True, capture_output=True, text=True)
    run('init', '-q')
    run('config', 'user.email', 'unit@example.invalid'); run('config', 'user.name', 'unit')
    (root / 'dist').mkdir()
    (root / 'tracked.txt').write_text('a\n')
    run('add', '-A'); run('commit', '-q', '-m', 'unit')
    return run('rev-parse', 'HEAD').stdout.strip()


@unittest.skipUnless(subprocess.run(['git', '--version'], capture_output=True).returncode == 0, 'requires git')
class CheckoutTests(unittest.TestCase):
    def setUp(self):
        from pokezero.dex import ShowdownDex
        from pokezero.live_protocol_actor import ActorContract
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        self.head = _git_repo(self.root)
        registered = _registered(self.head)
        registered.start()
        self.addCleanup(registered.stop)
        self.contract = ActorContract.for_set_source(DEC, self.head)
        # the declared Node executable: a real file outside the checkout, bound by its real digest
        bindir = tempfile.TemporaryDirectory()
        self.addCleanup(bindir.cleanup)
        self.node = Path(bindir.name).resolve() / 'node'
        self.node.write_bytes(b'#!/bin/sh\nexit 1\n')
        self.node.chmod(0o755)
        self.runtime = dict(showdown=dict(root=str(self.root), commit=self.head, compiled_tree_sha256='c' * 64,
                                          node=dict(path=str(self.node),
                                                    sha256=hashlib.sha256(self.node.read_bytes()).hexdigest())))
        self.dex = ShowdownDex(moves={}, species={}, type_chart={'fire': {'water': 1}})
        self.tree = json.dumps(dict(sha256='c' * 64, files=1))
        self.loaded_by = []

    def verify(self, *, trees=None, dex=None):
        from pokezero import declared_binding as B

        def load(root, *, node):
            self.loaded_by.append(node)
            return (dex or (lambda root: self.dex))(root)
        trees = trees or [self.tree, self.tree]
        with mock.patch('subprocess.check_output', side_effect=list(trees)), \
                mock.patch('pokezero.dex.load_showdown_dex', side_effect=load):
            return B.verify_mechanics_checkout(self.runtime, self.contract, context='unit')

    def test_a_verified_checkout_carries_its_dex_and_its_content_digest(self):
        from pokezero import declared_binding as B
        checkout = self.verify()
        self.assertEqual((checkout.revision, checkout.compiled_tree_sha256), (self.head, 'c' * 64))
        self.assertEqual(checkout.dex_sha256, B.dex_sha256(self.dex))
        self.assertIs(B.check_checkout(checkout), checkout)

    def test_the_checkout_must_be_at_the_contracts_revision_both_ways(self):
        from pokezero import declared_binding as B
        for label, runtime in (('runtime records another commit', dict(self.runtime, showdown=dict(
                self.runtime['showdown'], commit='e' * 40))),):
            with self.subTest(label=label):
                self.runtime = runtime
                with self.assertRaises(B.DeclaredBindingError) as caught:
                    self.verify()
                self.assertIn('but the run is built on Showdown revision', str(caught.exception))

    def test_a_head_at_another_revision_is_refused(self):
        from pokezero import declared_binding as B
        (self.root / 'tracked.txt').write_text('b\n')
        subprocess.run(['git', '-C', str(self.root), 'commit', '-qam', 'moved'], check=True, capture_output=True)
        with self.assertRaises(B.DeclaredBindingError) as caught:
            self.verify()
        self.assertIn('the mechanics checkout is at', str(caught.exception))

    def test_a_modified_tracked_file_is_refused(self):
        from pokezero import declared_binding as B
        (self.root / 'tracked.txt').write_text('changed\n')
        with self.assertRaises(B.DeclaredBindingError) as caught:
            self.verify()
        self.assertIn('modified tracked files', str(caught.exception))

    def test_a_compiled_tree_that_is_not_the_runtimes_is_refused(self):
        from pokezero import declared_binding as B
        other = json.dumps(dict(sha256='f' * 64))
        with self.assertRaises(B.DeclaredBindingError) as caught:
            self.verify(trees=[other, other])
        self.assertIn("compiled tree is not the runtime's recorded one", str(caught.exception))

    def test_a_dist_changed_while_the_dex_loads_is_refused(self):
        from pokezero import declared_binding as B
        with self.assertRaises(B.DeclaredBindingError) as caught:
            self.verify(trees=[self.tree, json.dumps(dict(sha256='f' * 64))])
        self.assertIn('changed while its dex was loaded', str(caught.exception))

    def test_a_commit_made_while_the_dex_loads_is_refused(self):
        from pokezero import declared_binding as B

        def load(root):
            (self.root / 'tracked.txt').write_text('c\n')
            subprocess.run(['git', '-C', str(self.root), 'commit', '-qam', 'during'], check=True, capture_output=True)
            return self.dex
        with self.assertRaises(B.DeclaredBindingError) as caught:
            self.verify(dex=load)
        self.assertIn('changed while its dex was loaded', str(caught.exception))

    def test_a_dex_changed_after_verification_is_refused_at_its_use(self):
        from pokezero import declared_binding as B
        checkout = self.verify()
        checkout.dex.type_chart['fire']['water'] = 2
        with self.assertRaises(B.DeclaredBindingError) as caught:
            B.check_checkout(checkout)
        self.assertIn('was changed after its verification', str(caught.exception))
        with self.assertRaises(B.DeclaredBindingError):
            B.checked_dex(checkout)

    def test_the_reviewers_probe_a_changed_dex_with_a_replaced_digest_is_refused(self):
        from pokezero import declared_binding as B
        import dataclasses
        checkout = self.verify()
        checkout.dex.type_chart['fire']['water'] = 2
        resealed = dataclasses.replace(checkout, dex_sha256=B.dex_sha256(checkout.dex))
        for check in (B.check_checkout, B.checked_dex):
            with self.subTest(check=check.__name__), self.assertRaises(B.DeclaredBindingError) as caught:
                check(resealed)
            self.assertIn('verify_mechanics_checkout returned no such object', str(caught.exception))
        # the same digest written into the verified object itself: its field is not the verifier's record
        object.__setattr__(checkout, 'dex_sha256', B.dex_sha256(checkout.dex))
        with self.assertRaises(B.DeclaredBindingError) as caught:
            B.check_checkout(checkout)
        self.assertIn("the verified checkout's dex_sha256 is", str(caught.exception))

    def test_a_look_alike_mapping_in_the_object_never_reaches_a_consumer(self):
        from pokezero import declared_binding as B

        class LookAlike(dict):   # the same items (so the same content digest), another answer when read
            def __getitem__(self, key):
                return 4
        checkout = self.verify()
        checkout.dex.type_chart['fire'] = LookAlike(checkout.dex.type_chart['fire'])
        self.assertEqual(B.dex_sha256(checkout.dex), checkout.dex_sha256)
        dex = B.checked_dex(checkout)   # the verifier's own copy was taken before, never this object's contents
        self.assertIs(type(dex.type_chart['fire']), dict)
        self.assertEqual(dex.type_chart['fire']['water'], 1)

    def test_a_replace_of_any_field_is_refused(self):
        from pokezero import declared_binding as B
        import dataclasses
        checkout = self.verify()
        for field in dataclasses.fields(B.VerifiedCheckout):
            same = dataclasses.replace(checkout, **{field.name: getattr(checkout, field.name)})
            with self.subTest(field=field.name), self.assertRaises(B.DeclaredBindingError) as caught:
                B.check_checkout(same)
            self.assertIn('verify_mechanics_checkout returned no such object', str(caught.exception))
        self.assertIs(B.check_checkout(checkout), checkout)

    def test_a_field_changed_in_place_is_refused(self):
        from pokezero import declared_binding as B

        class Hostile(str):
            def __eq__(self, other):
                raise RuntimeError('a caller-controlled comparison ran')
            __ne__ = __eq__
            __hash__ = str.__hash__
        checkout = self.verify()
        for name in B._CHECKOUT_FIELDS:
            original = getattr(checkout, name)
            for label, value, message in (('another value', 'f' * len(original), f"checkout's {name} is "),
                                          ('an equal str subclass', Hostile(original), f"checkout's {name} is a Hostile")):
                with self.subTest(field=name, label=label):
                    object.__setattr__(checkout, name, value)
                    try:
                        with self.assertRaises(B.DeclaredBindingError) as caught:
                            B.check_checkout(checkout)
                        self.assertIn(message, str(caught.exception))
                    finally:
                        object.__setattr__(checkout, name, original)
        self.assertIs(B.check_checkout(checkout), checkout)

    def test_only_the_verifier_makes_a_verified_checkout(self):
        from pokezero import declared_binding as B
        checkout = self.verify()
        forged = B.VerifiedCheckout(checkout.root, checkout.revision, checkout.compiled_tree_sha256, checkout.node_path,
                                    checkout.node_sha256, self.dex, B.dex_sha256(self.dex))
        for value in (forged, None, NS(**vars(forged))):
            with self.subTest(value=type(value).__name__), self.assertRaises(B.DeclaredBindingError) as caught:
                B.check_checkout(value)
            self.assertIn('not a verified mechanics checkout', str(caught.exception))

    def test_a_copied_checkout_is_refused(self):
        from pokezero import declared_binding as B
        import copy
        checkout = self.verify()
        for copier in (copy.copy, copy.deepcopy):
            with self.subTest(copier=copier.__name__), self.assertRaises(B.DeclaredBindingError) as caught:
                B.check_checkout(copier(checkout))
            self.assertIn('verify_mechanics_checkout returned no such object', str(caught.exception))

    def test_checked_dex_is_a_fresh_copy_of_the_verifiers_own_dex(self):
        from pokezero import declared_binding as B
        checkout = self.verify()
        first = B.checked_dex(checkout)
        self.assertIsNot(first, checkout.dex)
        self.assertEqual(B.dex_sha256(first), checkout.dex_sha256)
        first.type_chart['fire']['water'] = 2   # what a consumer does with its copy changes nothing the verifier holds
        second = B.checked_dex(checkout)
        self.assertIsNot(second, first)
        self.assertEqual(second.type_chart['fire']['water'], 1)
        self.assertIs(B.check_checkout(checkout), checkout)

    def test_a_node_executable_changed_after_verification_is_refused(self):
        from pokezero import declared_binding as B
        checkout = self.verify()
        self.node.write_bytes(b'#!/bin/sh\nexit 2\n')
        for check in (B.check_checkout, B.checked_dex, B.checked_node):
            with self.subTest(check=check.__name__), self.assertRaises(B.DeclaredBindingError) as caught:
                check(checkout)
            self.assertIn('declared Node executable changed since the checkout was verified', str(caught.exception))

    def test_the_dex_is_loaded_by_the_declared_node(self):
        checkout = self.verify()
        self.assertEqual(self.loaded_by, [str(self.node)])
        self.assertEqual((checkout.node_path, checkout.node_sha256),
                         (str(self.node), self.runtime['showdown']['node']['sha256']))

    def test_a_declared_node_whose_bytes_differ_from_the_record_is_refused(self):
        from pokezero import declared_binding as B
        self.runtime['showdown']['node'] = dict(self.runtime['showdown']['node'], sha256='d' * 64)
        with self.assertRaises(B.DeclaredBindingError) as caught:
            self.verify(trees=[], dex=lambda root: self.fail('the dex was loaded by an unverified Node'))
        self.assertIn(f"declared Node executable {self.node} has sha256", str(caught.exception))
        self.assertIn(f"not the runtime's recorded {'d' * 64}", str(caught.exception))
        self.assertEqual(self.loaded_by, [])

    def test_a_node_executable_changed_while_the_dex_loads_is_refused(self):
        from pokezero import declared_binding as B

        def load(root):
            self.node.write_bytes(b'#!/bin/sh\nexit 3\n')
            return self.dex
        with self.assertRaises(B.DeclaredBindingError) as caught:
            self.verify(dex=load)
        self.assertIn('declared Node executable changed while the dex was loaded', str(caught.exception))

    def test_a_runtime_commit_that_is_not_exact_hex_is_refused_before_comparing(self):
        from pokezero import declared_binding as B

        class Hostile(str):
            def __eq__(self, other):
                raise RuntimeError('a caller-controlled comparison ran')
            __ne__ = __eq__
            __hash__ = str.__hash__
        for label, value in (('an equal str subclass', Hostile(self.head)), ('an int', 7), ('upper case', self.head.upper())):
            with self.subTest(label=label):
                self.runtime['showdown']['commit'] = value
                with self.assertRaises(B.DeclaredBindingError) as caught:
                    self.verify(trees=[])
                self.assertIn("recorded Showdown commit is not a 40-character lowercase hex str", str(caught.exception))

    def test_a_runtime_that_is_not_exactly_a_dict_is_refused(self):
        from pokezero import declared_binding as B
        self.runtime = MappingProxyType(self.runtime)
        with self.assertRaises(B.DeclaredBindingError) as caught:
            self.verify(trees=[])
        self.assertIn('a runtime document is exactly a dict, not mappingproxy', str(caught.exception))

    def test_the_declared_device_route_uses_only_the_verified_dex(self):
        from pokezero import declared_binding as B, v5_worker as worker
        checkout = self.verify()
        seen = {}

        def load(name, *, set_source_root, mechanics_root, dex, node):
            seen['dex'], seen['node'] = dex, node
            raise _Stop
        with mock.patch.object(set_source, 'runtime_declaration', return_value=(DEC, '/unit/december')), \
                mock.patch.object(set_source, 'load', side_effect=load):
            with self.assertRaises(_Stop):
                worker.declared_tables(self.runtime, {}, checkout=checkout)
        # a fresh copy of the verifier's dex, never the object's field, and the verifier's Node executable
        self.assertIsNot(seen['dex'], checkout.dex)
        self.assertEqual(B.dex_sha256(seen['dex']), checkout.dex_sha256)
        self.assertEqual(seen['node'], str(self.node))
        with mock.patch.object(set_source, 'runtime_declaration', return_value=(DEC, '/unit/december')):
            with self.assertRaises(Exception) as caught:
                worker.declared_tables(self.runtime, {})
            self.assertIn('not a verified mechanics checkout', str(caught.exception))

    def test_a_checkout_verified_for_another_runtime_is_refused(self):
        from pokezero import declared_binding as B, v5_worker as worker
        checkout = self.verify()
        other = Path(self.temp.name) / 'other'
        other.mkdir()
        twin = Path(tempfile.mkdtemp()) / 'node'   # the same bytes at another path
        self.addCleanup(lambda: twin.unlink())
        twin.write_bytes(self.node.read_bytes())
        show = self.runtime['showdown']
        for name, changed in (('root', dict(show, root=str(other))), ('revision', dict(show, commit='e' * 40)),
                              ('compiled_tree_sha256', dict(show, compiled_tree_sha256='e' * 64)),
                              ('node_path', dict(show, node=dict(show['node'], path=str(twin)))),
                              ('node_sha256', dict(show, node=dict(show['node'], sha256='e' * 64)))):
            runtime = dict(self.runtime, showdown=changed)
            with self.subTest(field=name):
                with mock.patch.object(set_source, 'runtime_declaration', return_value=(DEC, '/unit/december')), \
                        mock.patch.object(set_source, 'load', side_effect=AssertionError('the tables were built')), \
                        self.assertRaises(B.DeclaredBindingError) as caught:
                    worker.declared_tables(runtime, {}, checkout=checkout)
                self.assertIn(f"the verified checkout is not this runtime's mechanics checkout (its {name} is",
                              str(caught.exception))
                with mock.patch('pokezero.v5_calc_model.build', side_effect=AssertionError('compiled')), \
                        self.assertRaises(B.DeclaredBindingError) as caught:
                    B.admit_calculator(runtime, NS(width=8), {}, set_source=DEC, mechanics_revision=self.head,
                                       checkout=checkout)
                self.assertIn(f'calculator admission: the verified checkout is not this runtime', str(caught.exception))
        hostile = dict(self.runtime, showdown=dict(show, commit=_HostileStr(self.head)))
        with self.assertRaises(B.DeclaredBindingError) as caught:
            B.check_association(checkout, hostile, context='unit')
        self.assertIn('does not record its mechanics checkout exactly', str(caught.exception))
        self.assertIs(B.check_association(checkout, self.runtime, context='unit'), checkout)

    def test_the_declared_device_route_refuses_a_changed_dex(self):
        from pokezero import declared_binding as B, v5_worker as worker
        checkout = self.verify()
        checkout.dex.type_chart['fire']['water'] = 2
        object.__setattr__(checkout, 'dex_sha256', B.dex_sha256(checkout.dex))
        with mock.patch.object(set_source, 'runtime_declaration', return_value=(DEC, '/unit/december')), \
                mock.patch.object(set_source, 'load', side_effect=AssertionError('the tables were built')):
            with self.assertRaises(B.DeclaredBindingError) as caught:
                worker.declared_tables(self.runtime, {}, checkout=checkout)
        self.assertIn('declared tables:', str(caught.exception))

    @unittest.skipUnless(HAS_JAX, 'requires jax (the device route imports gpu_engine)')
    def test_the_device_runtime_compiles_with_a_copy_of_the_verifiers_dex(self):
        from pokezero import declared_binding as B, v5_worker as worker
        checkout = self.verify()
        seen = {}

        def compile_encoder(source, dex, vocabulary, **_):
            seen['dex'] = dex
            raise _Stop
        runtime = dict(self.runtime, mechanics_revision=self.head)
        inputs = NS(runtime=runtime, vocabulary=dict(tokens=['a'], oov_buckets=1, aliases={}),
                    plan=NS(pool_sha256='p' * 64, set_source=None, mechanics_revision=self.head))
        with mock.patch('pokezero.randbat.load_gen3_randbat_source_cached',
                        return_value=NS(metadata=NS(source_hash=self.contract.champion().belief_set_source_hash))), \
                mock.patch('pokezero.dex.load_showdown_dex_cached', side_effect=AssertionError('path-cached dex read')), \
                mock.patch('gpu_engine.public_belief.compile_source', return_value='COMPILED'), \
                mock.patch('gpu_engine.v4_encoder.compile_encoder', side_effect=compile_encoder):
            with self.assertRaises(_Stop):
                worker.prepare_device_runtime(inputs, checkout=checkout)
        self.assertIsNot(seen['dex'], checkout.dex)
        self.assertEqual(B.dex_sha256(seen['dex']), checkout.dex_sha256)
        checkout.dex.type_chart['fire']['water'] = 2
        with mock.patch('gpu_engine.v4_encoder.compile_encoder', side_effect=AssertionError('compiled')):
            with self.assertRaises(B.DeclaredBindingError):
                worker.prepare_device_runtime(inputs, checkout=checkout)

    @unittest.skipUnless(HAS_JAX, 'requires jax (the device route imports gpu_engine)')
    def test_the_device_runtime_association_is_checked(self):
        from pokezero import declared_binding as B, v5_worker as worker
        checkout = self.verify()
        show = dict(self.runtime['showdown'], node=dict(self.runtime['showdown']['node'], sha256='e' * 64))
        inputs = NS(runtime=dict(self.runtime, showdown=show, mechanics_revision=self.head),
                    vocabulary=dict(tokens=['a'], oov_buckets=1, aliases={}),
                    plan=NS(pool_sha256='p' * 64, set_source=None, mechanics_revision=self.head))
        with mock.patch('pokezero.randbat.load_gen3_randbat_source_cached', side_effect=AssertionError('source read')), \
                mock.patch('gpu_engine.v4_encoder.compile_encoder', side_effect=AssertionError('compiled')):
            with self.assertRaises(B.DeclaredBindingError) as caught:
                worker.prepare_device_runtime(inputs, checkout=checkout)
        self.assertIn("device runtime: the verified checkout is not this runtime's mechanics checkout (its node_sha256",
                      str(caught.exception))

    def test_calculator_admission_compiles_with_a_copy_of_the_verifiers_dex(self):
        from pokezero import declared_binding as B
        checkout = self.verify()
        seen = {}

        def build(runtime, model, k1, *, dex, **_):
            seen['dex'] = dex
            raise _Stop
        with mock.patch('pokezero.v5_calc_model.build', side_effect=build):
            with self.assertRaises(_Stop):
                B.admit_calculator(self.runtime, NS(width=8), {}, set_source=DEC, mechanics_revision=self.head, checkout=checkout)
        self.assertIsNot(seen['dex'], checkout.dex)
        self.assertEqual(B.dex_sha256(seen['dex']), checkout.dex_sha256)
        checkout.dex.type_chart['fire']['water'] = 2
        with mock.patch('pokezero.v5_calc_model.build', side_effect=AssertionError('compiled')):
            with self.assertRaises(B.DeclaredBindingError):
                B.admit_calculator(self.runtime, NS(width=8), {}, set_source=DEC, mechanics_revision=self.head, checkout=checkout)


@unittest.skipUnless(subprocess.run(['git', '--version'], capture_output=True).returncode == 0, 'requires git')
class DeclaredNodeTests(unittest.TestCase):
    """The verifier with no mocks: the real dex loader, node_json and subprocess, a stub Node first on PATH and a
    declared stub Node bound by its digest. Only the declared one may run."""

    def stub(self, path, body):
        path.write_text('#!/bin/sh\n' + body)
        path.chmod(0o755)
        return path

    def test_a_different_node_first_on_path_is_not_the_one_that_loads_the_dex(self):
        from pokezero import declared_binding as B
        from pokezero.live_protocol_actor import ActorContract
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory).resolve()
            root, path_bin, declared_bin = base / 'showdown', base / 'path', base / 'declared'
            for folder in (root, path_bin, declared_bin):
                folder.mkdir()
            head = _git_repo(root)
            for name in ('sim/index.js', 'data/moves.js', 'data/pokedex.js'):   # untracked: the status ignores them
                (root / 'dist' / name).parent.mkdir(parents=True, exist_ok=True)
                (root / 'dist' / name).write_text('')
            path_marker, declared_marker = base / 'path-node-ran', base / 'declared-node-ran'
            self.stub(path_bin / 'node', f'echo ran >> {path_marker}\nexit 1\n')
            tree = json.dumps(dict(sha256='c' * 64, files=1))
            dex = json.dumps(dict(moves={}, species={}, typeChart={'fire': {'water': 1}}))
            node = self.stub(declared_bin / 'node', f'echo "$2" | grep -q compiledTree && kind=tree || kind=dex\n'
                                                    f'echo $kind >> {declared_marker}\n'
                                                    f"[ $kind = tree ] && echo '{tree}' || echo '{dex}'\n")
            runtime = dict(showdown=dict(root=str(root), commit=head, compiled_tree_sha256='c' * 64,
                                         node=dict(path=str(node), sha256=hashlib.sha256(node.read_bytes()).hexdigest())))
            with _registered(head), mock.patch.dict(os.environ, PATH=os.pathsep.join((str(path_bin), os.environ['PATH']))):
                checkout = B.verify_mechanics_checkout(runtime, ActorContract.for_set_source(DEC, head), context='unit')
                self.assertEqual(B.checked_dex(checkout).type_chart, {'fire': {'water': 1}})
            self.assertFalse(path_marker.exists(), 'the PATH node ran')
            self.assertEqual(declared_marker.read_text().split(), ['tree', 'dex', 'tree'])


class SetSourceNodeTests(unittest.TestCase):
    """Every Node step of a declared set source's build (the pin's executed generator build, its resolved dex metadata,
    a fresh mechanics dex) runs the executable the caller passes; the default stays ``node`` from PATH."""

    def test_load_passes_its_node_to_the_world_tables_and_the_fresh_dex(self):
        from pokezero import search_tables as ST
        seen = {}

        def world_tables(name, root, *, cache_dir=None, node='node'):
            seen['world'] = node
            raise _Stop
        for given, expected in (({}, 'node'), (dict(node='/declared/node'), '/declared/node')):
            with self.subTest(given=given), _patched(_lineage('1' * 64)), \
                    mock.patch.object(ST, 'world_tables', side_effect=world_tables), self.assertRaises(_Stop):
                set_source.load(DEC, set_source_root='/unit/dec', mechanics_root='/unit/pin', **given)
            self.assertEqual(seen['world'], expected)
        with mock.patch('pokezero.dex.load_showdown_dex', side_effect=lambda root, *, node: node) as load:
            self.assertEqual(set_source._fresh_dex('/unit/pin', node='/declared/node'), '/declared/node')
            self.assertEqual(set_source._fresh_dex('/unit/pin'), 'node')
        self.assertEqual(load.call_count, 2)

    def test_the_search_table_world_and_source_run_their_node_for_the_build_and_the_metadata(self):
        from pokezero import search_tables as ST
        pin = ST.SEARCH_TABLE_PINS['pinned']
        seen = {}

        def digest(root, *, node='node'):
            seen['digest'] = node
            return pin.executed_sha256

        def source(root, *, rules, cache_dir=None, node='node'):
            seen['metadata'] = node
            raise _Stop
        def load_source(name, root, *, cache_dir=None, node='node'):
            seen['world'] = node
            raise _Stop
        with tempfile.TemporaryDirectory() as directory:
            for given, expected in (({}, 'node'), (dict(node='/declared/node'), '/declared/node')):
                with self.subTest(given=given, route='world_tables'), \
                        mock.patch.object(ST, 'load_source', side_effect=load_source), self.assertRaises(_Stop):
                    ST.world_tables('pinned', directory, **given)
                self.assertEqual(seen['world'], expected)
                with self.subTest(given=given), mock.patch.object(ST, 'verify_root', return_value=pin), \
                        mock.patch.object(ST, 'executed_digest', side_effect=digest), \
                        mock.patch.object(ST.Gen3RandbatSource, 'from_showdown_root', side_effect=source), \
                        self.assertRaises(ST.SearchTableError):
                    ST.load_source('pinned', directory, **given)
                self.assertEqual((seen['digest'], seen['metadata']), (expected, expected))

    def test_the_executed_build_and_the_metadata_run_the_given_executable(self):
        from pokezero import randbat, search_tables as ST
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'dist' / 'sim').mkdir(parents=True)
            (root / 'dist' / 'sim' / 'index.js').write_text('')
            for given, expected in (({}, 'node'), (dict(node='/declared/node'), '/declared/node')):
                with self.subTest(given=given):
                    with mock.patch.object(ST, '_run_bounded', return_value=(0, json.dumps('a' * 64).encode())) as run:
                        self.assertEqual(ST.executed_digest(root, **given), 'a' * 64)
                    self.assertEqual(run.call_args.args[0][0], expected)
                    with mock.patch.object(randbat, 'run_node_json', side_effect=_Stop) as run:
                        with self.assertRaises(_Stop):
                            randbat._load_showdown_metadata(root, **given)
                    self.assertEqual(run.call_args.kwargs['node'], expected)
            with mock.patch.object(ST, '_run_bounded', side_effect=AssertionError('Node ran')):
                for value in (None, b'node', ''):
                    with self.subTest(value=value), self.assertRaises(ST.SearchTableError) as caught:
                        ST.executed_digest(root, node=value)
                    self.assertIn('the Node executable is a non-empty str', str(caught.exception))

    def test_the_randbat_source_passes_its_node_to_the_metadata(self):
        from pokezero import randbat
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name in ('data/random-battles/gen3/sets.json', 'dist/data/random-battles/gen3/teams.js'):
                (root / name).parent.mkdir(parents=True, exist_ok=True)
                (root / name).write_text('{}')
            with mock.patch.object(randbat, '_load_showdown_metadata', side_effect=_Stop) as load:
                with self.assertRaises(_Stop):
                    randbat.Gen3RandbatSource.from_showdown_root(root, use_cache=False, node='/declared/node')
            self.assertEqual(load.call_args.kwargs['node'], '/declared/node')


class _Stop(Exception):
    pass


class _HostileStr(str):
    def __eq__(self, other):
        raise RuntimeError('a caller-controlled comparison ran')
    __ne__ = __eq__
    __hash__ = str.__hash__


# --------------------------------------------------------------------------------------------- the commitment

def _calculator(**extra):
    from pokezero import declared_binding as B, v5_calc_classes as vcl
    tables = {'c.a': np.arange(4, dtype=np.int32), 'k.b': np.ones((2, 3), np.float32), 'rung.M': np.zeros(10, np.int32),
              'rung.R': np.zeros(2, np.int32), **extra}
    layer = dict(version='v5calc', calc=dict(tables_sha256=vcl.tables_sha256(tables), rung=dict(M=10, R=2)), width=512)
    return tables, layer, B.calculator_commitment(layer)


class CommitmentTests(unittest.TestCase):
    def test_tables_and_declaration_must_be_the_runs_commitment(self):
        from pokezero import declared_binding as B
        tables, layer, commitment = _calculator()
        B.check_calculator(tables, layer, commitment, context='unit')

    def test_a_changed_dense_table_with_a_recomputed_embedded_digest_is_refused(self):
        from pokezero import declared_binding as B, v5_calc_classes as vcl
        tables, layer, commitment = _calculator()
        forged = dict(tables, **{'k.b': tables['k.b'] + 1})
        forged_layer = dict(layer, calc=dict(layer['calc'], tables_sha256=vcl.tables_sha256(forged)))
        with self.assertRaises(B.DeclaredBindingError) as caught:
            B.check_calculator(forged, forged_layer, commitment, context='unit')   # the run's expectation is kept
        self.assertIn("is not the run's committed one", str(caught.exception))
        with self.assertRaises(B.DeclaredBindingError) as caught:
            B.check_calculator(forged, layer, commitment, context='unit')
        self.assertIn('do not hash to their declaration', str(caught.exception))

    def test_a_declared_calculator_without_the_runs_commitment_is_refused(self):
        from pokezero import declared_binding as B
        tables, layer, _ = _calculator()
        for value in (None, 'x', 'A' * 64):
            with self.subTest(value=value):
                with self.assertRaises(B.DeclaredBindingError) as caught:
                    B.check_calculator(tables, layer, value, context='unit')
                self.assertIn("needs the run's v5_calc_sha256", str(caught.exception))

    def test_every_array_the_inference_path_reads_is_under_the_commitment(self):
        """The coverage of the digest, enumerated independently of the producer: every key ``features_of`` (the
        calculator the actor runs) reads, including the shape-only inputs, is one of these families and moves the
        digest when its bytes, its dtype or its shape change."""
        from pokezero import v5_calc as v5, v5_calc_classes as vcl
        families = ('c.', 'k.')
        shape_only = {'rung.M', 'rung.R', v5.LAW_HELD_KEY}
        tables, _, _ = _calculator(**{v5.LAW_HELD_KEY: np.zeros(3, np.int32)})
        base = vcl.tables_sha256(tables)
        for key in sorted(tables):
            self.assertTrue(key.startswith(families) or key in shape_only, key)
            for label, value in (('bytes', np.asarray(tables[key]) + 1), ('dtype', np.asarray(tables[key]).astype(np.int64)),
                                 ('shape', np.zeros((1,) + np.asarray(tables[key]).shape, tables[key].dtype))):
                with self.subTest(key=key, change=label):
                    self.assertNotEqual(vcl.tables_sha256(dict(tables, **{key: value})), base)

    @unittest.skipUnless(HAS_JAX, 'requires jax')
    def test_features_of_reads_only_committed_keys(self):
        from _showdown_root import has_showdown
        if not has_showdown():
            self.skipTest('requires the pinned Showdown checkout')
        from pokezero import damage_calc as dc, v5_calc as v5, v5_calc_model as cm
        from test_v5_calc_a3 import corpus
        from test_v5_calc_store import merged_tables
        cats, nums, ext, CT = corpus(4, 97)
        tables = merged_tables(ext, CT)
        tables[v5.LAW_HELD_KEY] = np.zeros(int(v5.HELD_ITEM_COLUMN or 0) + 1, np.int32)
        reads = set()

        class Recording(dict):
            def __getitem__(self, key):
                reads.add(key)
                return dict.__getitem__(self, key)

            def get(self, key, default=None):
                reads.add(key)
                return dict.get(self, key, default)

            def items(self):
                reads.update(dict.keys(self))
                return dict.items(self)

            def __contains__(self, key):
                reads.add(key)
                return dict.__contains__(self, key)
        cm.features_of(cats, nums, Recording(tables), dc.NumpyOps())
        self.assertTrue(reads)
        self.assertLessEqual(reads, set(tables))
        for key in reads:
            self.assertTrue(key.startswith(('c.', 'k.')) or key in {'rung.M', 'rung.R', v5.LAW_HELD_KEY}, key)


@unittest.skipUnless(HAS_TORCH, 'requires torch')
class TrainerCommitmentTests(unittest.TestCase):
    def test_presence_is_checked_both_ways(self):
        from pokezero.v2_trainer import _check_run_calculator
        tables, layer, commitment = _calculator()
        _check_run_calculator((tables, layer), DEC, None, commitment, context='unit')
        _check_run_calculator(None, DEC, None, None, context='unit')   # a declared run without the calculator
        _check_run_calculator(None, None, None, None, context='unit')   # undeclared
        cases = (('declared calculator, no commitment', ((tables, layer), DEC, None, None), "needs the run's v5_calc_sha256"),
                 ('commitment, no calculator', (None, DEC, None, commitment), 'none was given'),
                 ('commitment on an undeclared run', ((tables, layer), None, None, commitment), "declared run's commitment"),
                 ('another commitment', ((tables, layer), DEC, None, '0' * 64), "is not the run's committed one"))
        for label, args, message in cases:
            with self.subTest(label=label):
                with self.assertRaises(ValueError) as caught:
                    _check_run_calculator(*args, context='unit')
                self.assertIn(message, str(caught.exception))   # read only once the refusal was raised


class ArtifactExpectationTests(unittest.TestCase):
    """gpu_engine.v5_model's declared artifact against the RUN's expectations (export and load share it)."""

    def setUp(self):
        from pokezero.v5_calc_model import METADATA_KEY
        self.key = METADATA_KEY
        self.tables, self.layer, self.commitment = _calculator()
        self.record = set_source.LINEAGES[DEC]
        self.model = NS(category_vocabulary_sha256=self.record.category_vocabulary_binding,
                        category_vocab_size=self.record.category_vocab_size,
                        label_vocabulary=NS(sha256=self.record.label_vocabulary_sha256))

    def check(self, metadata, **kw):
        from gpu_engine.v5_model import _declared_expectations
        options = dict(expected_set_source=None, expected_mechanics_revision=None, expected_v5_calc_sha256=None,
                       config=self.model, tables=self.tables, context='unit')
        options.update(kw)
        return _declared_expectations(metadata, **options)

    def declared(self, **extra):
        metadata = set_source.write_declaration({}, DEC)
        metadata.update(extra)
        return metadata

    def test_a_declared_artifact_passes_only_its_runs_expectations(self):
        self.check(self.declared(**{self.key: self.layer}), expected_set_source=DEC, expected_v5_calc_sha256=self.commitment)

    def test_either_sides_omission_is_refused(self):
        with self.assertRaises(ValueError):
            self.check(self.declared())   # the artifact declares, the run does not
        with self.assertRaises(ValueError):
            self.check({}, expected_set_source=DEC, config=NS(category_vocabulary_sha256='a' * 64, category_vocab_size=916,
                                                             label_vocabulary=NS(sha256='b' * 64)))

    def test_a_declared_calculator_without_an_independent_commitment_is_refused(self):
        with self.assertRaises(ValueError) as caught:
            self.check(self.declared(**{self.key: self.layer}), expected_set_source=DEC)
        self.assertIn("needs the run's v5_calc_sha256", str(caught.exception))

    def test_a_commitment_without_a_calculator_is_refused_unless_pre_layer(self):
        with self.assertRaises(ValueError) as caught:
            self.check(self.declared(), expected_set_source=DEC, expected_v5_calc_sha256=self.commitment)
        self.assertIn('carries none', str(caught.exception))
        self.check(self.declared(), expected_set_source=DEC, expected_v5_calc_sha256=self.commitment,
                   calculator_absent_ok=True)

    def test_a_commitment_for_an_undeclared_artifact_is_refused(self):
        undeclared = NS(category_vocabulary_sha256='a' * 64, category_vocab_size=916, label_vocabulary=NS(sha256='b' * 64))
        with self.assertRaises(ValueError) as caught:
            self.check({}, expected_v5_calc_sha256=self.commitment, config=undeclared)
        self.assertIn('given for an undeclared artifact', str(caught.exception))

    def test_a_lineage_model_with_its_declarations_removed_is_refused(self):
        with self.assertRaises(ValueError) as caught:
            self.check({})
        self.assertIn('which the artifact does not declare', str(caught.exception))

    def test_a_declared_models_vocabularies_must_be_the_lineages(self):
        for field in ('category_vocabulary_sha256', 'category_vocab_size'):
            with self.subTest(field=field):
                model = NS(**dict(vars(self.model), **{field: 'a' * 64 if field.endswith('sha256') else 916}))
                with self.assertRaises(ValueError) as caught:
                    self.check(self.declared(), expected_set_source=DEC, config=model)
                self.assertIn("vocabularies are not set source", str(caught.exception))


# -------------------------------------------------------------------------------------------------- the contract

class ContractValidationTests(unittest.TestCase):
    def test_an_undeclared_contract_may_not_carry_a_lineages_source_or_vocabulary(self):
        from pokezero.live_protocol_actor import ActorContract
        record = set_source.LINEAGES[DEC]
        for field, value in (('belief_set_source_hash', record.source_hash),
                             ('category_vocab_sha256', record.category_vocabulary_sha256)):
            with self.subTest(field=field):
                with self.assertRaises(ValueError) as caught:
                    replace(ActorContract.champion(), **{field: value})
                self.assertIn('needs that set source declared', str(caught.exception))

    def test_an_undeclared_contract_may_not_carry_a_declarable_revision(self):
        from pokezero.live_protocol_actor import ActorContract
        with _registered(REV):
            with self.assertRaises(ValueError) as caught:
                replace(ActorContract.champion(), showdown_revision=REV)
            self.assertIn('needs its declaration', str(caught.exception))
        replace(ActorContract.champion(), showdown_revision=REV)   # unregistered: an authored fixture label

    def test_types_are_matched_by_identity(self):
        from pokezero.live_protocol_actor import ActorContract

        class Meta(type):
            def __eq__(cls, other):
                return True

            __hash__ = type.__hash__

        class Size(int, metaclass=Meta):
            pass
        contract = ActorContract.for_set_source(DEC)
        with self.assertRaises(ValueError):
            replace(contract, categorical_vocab_size=Size(contract.categorical_vocab_size))

    def test_a_field_changed_in_place_is_refused_at_every_reader(self):
        from pokezero.live_protocol_actor import ActorContract
        for name, value in (('self_moves', 0), ('set_posterior_law', True), ('feature_masks', list())):
            contract = ActorContract.champion()
            object.__setattr__(contract, name, value)
            for reader in ('identity', 'namespace', 'encoder_masks', 'hash', 'eq'):
                with self.subTest(field=name, reader=reader), self.assertRaises(ValueError):
                    {'identity': lambda: contract.identity(), 'namespace': lambda: contract.namespace,
                     'encoder_masks': lambda: contract.encoder_masks(), 'hash': lambda: hash(contract),
                     'eq': lambda: contract == ActorContract.champion()}[reader]()

    def test_encoder_masks_refuses_a_foreign_receiver(self):
        from pokezero.live_protocol_actor import ActorContract
        champion = ActorContract.champion()
        foreign = NS(**{f: getattr(champion, f) for f in vars(champion)})
        with self.assertRaises(ValueError):
            ActorContract.encoder_masks(foreign)


# ------------------------------------------------------------------------------------------------ Phase C builders

class PhaseCBuilderTests(unittest.TestCase):
    def test_the_builders_carry_both_declarations_into_the_plan(self):
        from pokezero import v5_phasec as phase

        @dataclass
        class Train:
            learning_rate_schedule: str = 'mit-thesis'

        captured = []
        profile = NS(configurations=lambda *a, **k: dict(model=1, loss=2, training={}, historical_fraction=0.,
                                                         historical_window=32, discount=1.))
        with mock.patch.object(phase.training, 'TrainConfig', Train), \
                mock.patch.object(phase.runs, 'Plan', side_effect=lambda *a, **k: captured.append(k) or k):
            phase._bind_plan(profile, None, None, 'unit', 'B', 0, (), 'a' * 64, 1, set_source=DEC, mechanics_revision=REV)
            phase._bind_plan(profile, None, None, 'unit', 'B', 0, (), 'a' * 64, 1)
        # .get: a declaration the builder dropped is an assertion failure here, not a KeyError
        self.assertEqual((captured[0].get('set_source'), captured[0].get('mechanics_revision')), (DEC, REV))
        self.assertEqual((captured[1].get('set_source'), captured[1].get('mechanics_revision')), (None, None))


# ------------------------------------------------------------------------------- routes refused until part 3

@unittest.skipUnless(HAS_JAX and HAS_TORCH, 'requires jax and torch')
class RefusedRouteTests(unittest.TestCase):
    def test_the_websocket_factory_refuses_a_declared_caller_before_reading(self):
        from pokezero import websocket_ladder
        for kw in (dict(expected_set_source=DEC), dict(expected_mechanics_revision=REV)):
            with self.subTest(**kw), mock.patch('pokezero.v5_evaluation.Artifact.document',
                                                side_effect=AssertionError('an artifact was read')):
                with self.assertRaises(ValueError) as caught:
                    websocket_ladder.load_raw_factory('/unit', runtime={}, snapshot=None,
                                                      expected_archive_sha256='a' * 64, expected_checkpoint_sha256='b' * 64, **kw)
                self.assertEqual(str(caught.exception), websocket_ladder.DECLARED_REFUSED)

    def test_foul_play_refuses_a_declared_contract_and_a_declared_factory(self):
        import asyncio
        from pokezero import v5_foulplay as fp
        from pokezero.live_protocol_actor import ActorContract
        contract = ActorContract.for_set_source(DEC)
        with mock.patch('gpu_engine.v5_live_protocol.load_factory', side_effect=AssertionError('the archive was loaded')):
            with self.assertRaises(ValueError) as caught:
                asyncio.run(fp.load_and_run(None, '/unit/a.npz', catalog=None, contract=contract,
                                            expected_archive_sha256='a' * 64, expected_checkpoint_sha256='b' * 64,
                                            expected_category_vocabulary_sha256='c' * 64,
                                            expected_label_vocabulary_sha256='d' * 64, enable_v5=True))
        self.assertEqual(str(caught.exception), fp.DECLARED_REFUSED)
        from pokezero import foulplay_bridge as old
        config = mock.create_autospec(old.ControlledFoulPlayConfig, instance=True)
        with mock.patch.object(old, 'ControlledFoulPlayConfig', type(config)), \
                mock.patch('pokezero.live_protocol_bridge.require_actor_factory', side_effect=AssertionError('went past')):
            with self.assertRaises(ValueError) as caught:
                fp._recipe(config, NS(contract=contract))
        self.assertEqual(str(caught.exception), fp.DECLARED_REFUSED)

    def test_foul_play_passes_no_expectation_so_a_declared_archive_refuses(self):
        import asyncio
        from pokezero import v5_foulplay as fp
        from pokezero.live_protocol_actor import ActorContract
        seen = {}

        def load(archive, **kw):
            seen.update(kw)
            raise _Stop
        with mock.patch('gpu_engine.v5_live_protocol.load_factory', side_effect=load), self.assertRaises(_Stop):
            asyncio.run(fp.load_and_run(None, '/unit/a.npz', catalog=None, contract=ActorContract.champion(),
                                        expected_archive_sha256='a' * 64, expected_checkpoint_sha256='b' * 64,
                                        expected_category_vocabulary_sha256='c' * 64,
                                        expected_label_vocabulary_sha256='d' * 64, enable_v5=True))
        self.assertNotIn('expected_set_source', seen)
        self.assertNotIn('expected_mechanics_revision', seen)

    def test_the_endpoint_refuses_a_declared_arm_from_any_side(self):
        from pokezero import v5_endpoint as ep
        record = set_source.LINEAGES[DEC]
        april = NS(label_vocabulary=NS(sha256='b' * 64))
        cases = (('declaration', dict(set_source=DEC), {}, april),
                 ('declaration commitment', dict(v5_calc_sha256='a' * 64), {}, april),
                 ('runtime set source', {}, dict(set_source=dict(name=DEC, root='/unit')), april),
                 ('runtime mechanics', {}, dict(mechanics_revision=REV), april),
                 ('lineage labels', {}, {}, NS(label_vocabulary=NS(sha256=record.label_vocabulary_sha256))))
        for label, declaration, runtime, model in cases:
            with self.subTest(side=label), _registered(REV):
                with self.assertRaises(ValueError) as caught:
                    ep._refuse_declared_arm(declaration, runtime, model, {})
                self.assertEqual(str(caught.exception), ep.DECLARED_REFUSED)
        ep._refuse_declared_arm({}, {}, april, {})   # undeclared on every side: unchanged
        # The archive side: the arm archive's own metadata, parsed by _protocol from the bytes it hashed (the endpoint
        # tests exercise it through _protocol, run_endpoint and the CLI).
        self.assertEqual(list(inspect.signature(ep._refuse_declared_arm).parameters),
                         ['declaration', 'runtime', 'model', 'archive'])
        with self.assertRaises(ValueError) as caught:
            ep._refuse_declared_arm({}, {}, april, {'set_source_sha256': record.sha256})   # an orphan digest alone
        self.assertTrue(str(caught.exception).startswith(ep.DECLARED_REFUSED + ": the arm's archive declares "
                                                                                 'set_source_sha256'))



class GuardStackTests(unittest.TestCase):
    """What the engine-contract guard stacked on this change relies on: a December-declared contract on a registered
    mechanics revision passes every ActorContract reader here, and nothing here adds a refusal to the DepthN live actor's
    factory (its admission is the guard's; at this head it still requires the champion contract, as on main)."""

    def test_a_declared_contract_on_a_registered_revision_passes_every_reader(self):
        from pokezero.live_protocol_actor import ActorContract
        with _registered(REV):
            contract = ActorContract.for_set_source(DEC, mechanics_revision=REV)
            self.assertEqual((contract.set_source, contract.mechanics_revision, contract.showdown_revision), (DEC, REV, REV))
            contract.require_set_source_fields()
            contract.identity()
            contract.namespace
            contract.encoder_masks
            self.assertEqual(hash(contract), hash(ActorContract.for_set_source(DEC, mechanics_revision=REV)))
            self.assertEqual(contract, ActorContract.for_set_source(DEC, mechanics_revision=REV))
            self.assertFalse(contract == ActorContract.champion())
            self.assertTrue(contract != ActorContract.champion())

    def test_the_depthn_live_actor_factory_is_mains(self):
        from pokezero import depthn_live_actor
        from pokezero.live_protocol_actor import ActorContract
        with _registered(REV):
            raw = NS(contract=ActorContract.for_set_source(DEC, mechanics_revision=REV))
            with self.assertRaises(ValueError) as caught:
                depthn_live_actor.factory(None, raw_factory=raw, client=None, telemetry_path='/unit/t.jsonl', arm='RAW')
        self.assertEqual(str(caught.exception), 'champion raw factory, matching DepthN arm/client and champion archive required')


if __name__ == '__main__':
    unittest.main()
