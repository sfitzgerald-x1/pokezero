"""A declared run's effective binding (pokezero.declared_binding) and the checks that compare with independent authorities
(set-source part 2, second round): K1 tables by content, the verified mechanics checkout, the calculator commitment
through creation, save, resume, export and archive load, the full ActorContract re-validation, the Phase C builders, and
the routes refused until part 3 (websocket factory, endpoint, v5 Foul Play), from either side.

Each test fails by its own assertion when the guard it names is removed. Lineage records used here are synthetic and
patched into the registry (set_source.LINEAGES) only for the test.
"""
from dataclasses import dataclass, field, replace
import contextlib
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

from gpu_engine.mechanics_pin import ENGINE_MECHANICS_REVISION
from pokezero import set_source
from pokezero import set_source as set_source_module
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
        registered = _registered(self.head, ENGINE_MECHANICS_REVISION)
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

    def test_checked_node_rehashes_the_bytes_even_where_the_file_identity_does_not_move(self):
        # A filesystem whose stat does not move on a rewrite (coarse timestamps, an in-place copy) passes the identity
        # check; the executable is about to run, so checked_node re-hashes its bytes and refuses.
        from pokezero import declared_binding as B
        checkout = self.verify()
        stat = B._node_stat(str(self.node), context='unit', when='now')
        self.node.write_bytes(b'#!/bin/sh\nexit 2\n')
        with mock.patch.object(B, '_node_stat', return_value=stat):
            B.check_checkout(checkout)   # the identity alone does not see it
            with self.assertRaises(B.DeclaredBindingError) as caught:
                B.checked_node(checkout)
        self.assertIn('declared Node executable changed since the checkout was verified', str(caught.exception))

    def test_a_dex_frozen_as_the_serving_catalog_freezes_it_has_the_same_digest(self):
        # v4_encoder.compile_encoder freezes the catalog's dex into MappingProxyType fields; the serving issuer hashes the
        # unfrozen dex at issue and the frozen catalog.dex at every check, so both must have one digest (and a
        # mappingproxy cannot be copied, so the digest never copies).
        import dataclasses as dc
        from types import MappingProxyType
        from pokezero import declared_binding as B
        from pokezero.dex import MoveInfo, ShowdownDex, SpeciesInfo
        move = MoveInfo(id='flamethrower', name='Flamethrower', type='Fire', category='Special', gen3_category='Special',
                        base_power=95, accuracy=1.0, priority=0, recoil=False, drain=False, heal=False, status='brn',
                        boosts={'spa': 0}, target='normal', selfdestruct=False, effect_chance=10, pp=24)
        mon = SpeciesInfo(id='charizard', name='Charizard', types=('Fire', 'Flying'), base_stats={'hp': 78, 'spe': 100},
                          weight_kg=90.5)
        dex = ShowdownDex(moves={'flamethrower': move}, species={'charizard': mon},
                          type_chart={'Fire': {'Water': 1, 'Grass': 2}})
        frozen = ShowdownDex(   # exactly as compile_encoder freezes it
            MappingProxyType({k: dc.replace(v, boosts=MappingProxyType(dict(v.boosts))) for k, v in dex.moves.items()}),
            MappingProxyType({k: dc.replace(v, base_stats=MappingProxyType(dict(v.base_stats)))
                              for k, v in dex.species.items()}),
            MappingProxyType({k: MappingProxyType(dict(v)) for k, v in dex.type_chart.items()}))
        legacy = hashlib.sha256(json.dumps(dc.asdict(dex), sort_keys=True, separators=(',', ':'),
                                           default=repr).encode()).hexdigest()
        self.assertEqual(B.dex_sha256(dex), legacy)          # the unfrozen digest is unchanged
        self.assertEqual(B.dex_sha256(frozen), legacy)       # and the frozen dex has the same one
        changed = ShowdownDex(frozen.moves, frozen.species,
                              MappingProxyType({'Fire': MappingProxyType({'Water': 1, 'Grass': 1})}))
        self.assertNotEqual(B.dex_sha256(changed), legacy)

    def test_the_compiled_tree_is_hashed_by_the_declared_node(self):
        # The executable of every compiled-tree hash, as the verifier hands it to subprocess (an assertion witness; the
        # real-subprocess witness is DeclaredNodeTests).
        from pokezero import declared_binding as B
        argv0, trees = [], [self.tree, self.tree]

        def run(args, *a, **k):
            argv0.append(args[0])
            return trees.pop(0)
        with mock.patch('subprocess.check_output', side_effect=run), \
                mock.patch('pokezero.dex.load_showdown_dex', side_effect=lambda root, *, node: self.dex):
            B.verify_mechanics_checkout(self.runtime, self.contract, context='unit')
        self.assertEqual(argv0, [str(self.node), str(self.node)])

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
        from pokezero.live_protocol_actor import ActorContract
        dec_show = dict(self.runtime['showdown'], commit=ENGINE_MECHANICS_REVISION)
        runtime = dict(self.runtime, showdown=dec_show,
                       set_source=dict(name=DEC, root='/unit/december'),
                       mechanics_revision=ENGINE_MECHANICS_REVISION)
        dec_contract = ActorContract.for_set_source(DEC, ENGINE_MECHANICS_REVISION)
        with mock.patch.object(B, '_git_state', return_value=(ENGINE_MECHANICS_REVISION, False)), \
                mock.patch('subprocess.check_output', side_effect=[self.tree, self.tree]), \
                mock.patch('pokezero.dex.load_showdown_dex', return_value=self.dex):
            checkout = B.verify_mechanics_checkout(runtime, dec_contract, context='unit')
        seen = {}

        def compile_encoder(source, dex, vocabulary, **_):
            seen['dex'] = dex
            raise _Stop
        inputs = NS(runtime=runtime, vocabulary=dict(tokens=['a'], oov_buckets=1, aliases={}),
                    plan=NS(pool_sha256='p' * 64, set_source=DEC, mechanics_revision=ENGINE_MECHANICS_REVISION))
        dec_source = NS(metadata=NS(source_hash=set_source.lineage(DEC).source_hash))
        with mock.patch.object(worker, 'declared_tables', return_value=NS(world=NS(source=dec_source))), \
                mock.patch('pokezero.dex.load_showdown_dex_cached', side_effect=AssertionError('path-cached dex read')), \
                mock.patch('gpu_engine.public_belief.compile_source', return_value='COMPILED'), \
                mock.patch('gpu_engine.v4_encoder.compile_encoder', side_effect=compile_encoder):
            with self.assertRaises(_Stop):
                worker.prepare_device_runtime(inputs, checkout=checkout)
        self.assertIsNot(seen['dex'], checkout.dex)
        self.assertEqual(B.dex_sha256(seen['dex']), checkout.dex_sha256)
        checkout.dex.type_chart['fire']['water'] = 2
        with mock.patch.object(worker, 'declared_tables', return_value=NS(world=NS(source=dec_source))), \
                mock.patch('gpu_engine.v4_encoder.compile_encoder', side_effect=AssertionError('compiled')):
            with self.assertRaises(B.DeclaredBindingError):
                worker.prepare_device_runtime(inputs, checkout=checkout)

    @unittest.skipUnless(HAS_JAX, 'requires jax (the device route imports gpu_engine)')
    def test_the_device_runtime_association_is_checked(self):
        from pokezero import declared_binding as B, v5_worker as worker
        from pokezero.live_protocol_actor import ActorContract
        dec_show = dict(self.runtime['showdown'], commit=ENGINE_MECHANICS_REVISION)
        dec_runtime = dict(self.runtime, showdown=dec_show,
                           set_source=dict(name=DEC, root='/unit/december'),
                           mechanics_revision=ENGINE_MECHANICS_REVISION)
        dec_contract = ActorContract.for_set_source(DEC, ENGINE_MECHANICS_REVISION)
        with mock.patch.object(B, '_git_state', return_value=(ENGINE_MECHANICS_REVISION, False)), \
                mock.patch('subprocess.check_output', side_effect=[self.tree, self.tree]), \
                mock.patch('pokezero.dex.load_showdown_dex', return_value=self.dex):
            checkout = B.verify_mechanics_checkout(dec_runtime, dec_contract, context='unit')
        show = dict(dec_show, node=dict(dec_show['node'], sha256='e' * 64))
        inputs = NS(runtime=dict(dec_runtime, showdown=show),
                    vocabulary=dict(tokens=['a'], oov_buckets=1, aliases={}),
                    plan=NS(pool_sha256='p' * 64, set_source=DEC, mechanics_revision=ENGINE_MECHANICS_REVISION))
        with mock.patch.object(worker, 'declared_tables', side_effect=AssertionError('source read')), \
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
    layer = dict(version='v5calc', calc=dict(tables_sha256=vcl.tables_sha256(tables), rung=dict(M=10, R=2), k1=dict(law=None)),
                 width=512)
    return tables, layer, B.calculator_commitment(layer)


class CommitmentTests(unittest.TestCase):
    def test_the_effective_held_column_is_the_declared_laws(self):
        from pokezero import declared_binding as B, v5_calc as v5
        held = v5.HELD_ITEM_COLUMN
        on = np.zeros(held + 1, np.int32)
        def layer(tables, k1):
            from pokezero import v5_calc_classes as vcl
            built = dict(version='v5calc', calc=dict(tables_sha256=vcl.tables_sha256(tables), rung=dict(M=10, R=2), k1=k1),
                         width=512)
            return tables, built, B.calculator_commitment(built)
        base = _calculator()[0]
        cases = (
            ('on: declared and carried', dict(base, **{v5.LAW_HELD_KEY: on}), dict(law=3, held_column=held), None),
            ('off: neither', base, dict(law=None), None),
            ('on: the table missing', base, dict(law=3, held_column=held), 'carries the held-item column'),
            ('on: the table of another length', dict(base, **{v5.LAW_HELD_KEY: np.zeros(held + 2, np.int32)}),
             dict(law=3, held_column=held), 'carries the held-item column'),
            ('on: another column declared', dict(base, **{v5.LAW_HELD_KEY: on}), dict(law=3, held_column=held + 1),
             'carries the held-item column'),
            ('on: a bool column', dict(base, **{v5.LAW_HELD_KEY: on}), dict(law=3, held_column=True),
             'carries the held-item column'),
            ('off: the table carried', dict(base, **{v5.LAW_HELD_KEY: on}), dict(law=None), 'carries no held-item column'),
            ('off: the column declared', base, dict(law=None, held_column=held), 'carries no held-item column'),
        )
        for label, tables, k1, message in cases:
            with self.subTest(case=label):
                tables, built, commitment = layer(tables, k1)
                try:
                    B.check_calculator(tables, built, commitment, context='unit')
                except ValueError as error:
                    caught = error
                else:
                    caught = None
                if message is None:
                    self.assertIsNone(caught, f'refused: {caught!r}')
                else:
                    self.assertIsInstance(caught, ValueError)
                    self.assertIn(message, str(caught))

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
        april = NS(label_vocabulary=NS(sha256='b' * 64), category_vocabulary_sha256='c' * 64)
        cases = (('declaration', dict(set_source=DEC), {}, april),
                 ('declaration commitment', dict(v5_calc_sha256='a' * 64), {}, april),
                 ('runtime set source', {}, dict(set_source=dict(name=DEC, root='/unit')), april),
                 ('runtime mechanics', {}, dict(mechanics_revision=REV), april),
                 ('lineage labels', {}, {}, NS(label_vocabulary=NS(sha256=record.label_vocabulary_sha256),
                                               category_vocabulary_sha256='c' * 64)),
                 ('a lineage category binding', {}, {}, NS(label_vocabulary=NS(sha256='b' * 64),
                                                           category_vocabulary_sha256=record.category_vocabulary_binding)))
        for label, declaration, runtime, model in cases:
            with self.subTest(side=label), _registered(REV):
                with self.assertRaises(ValueError) as caught:
                    ep._refuse_declared_arm(declaration, runtime, model, {})
                self.assertTrue(str(caught.exception).startswith(ep.DECLARED_REFUSED), str(caught.exception))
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


# ------------------------------------------------- round 3: the fused actor's pre-layer provenance, save and initializer

_REAL_LINEAGES = set_source.LINEAGES


@contextlib.contextmanager
def _modules_patched(stand_ins):
    """Put exactly these entries in sys.modules for the block and restore exactly them after. (mock.patch.dict over
    sys.modules restores the WHOLE dict: a module first imported inside the block is dropped, and a later import makes
    a second copy of its classes, so an exact-type check against the first copy fails in an unrelated test.)"""
    import sys
    missing = object()
    saved = {name: sys.modules.get(name, missing) for name in stand_ins}
    sys.modules.update(stand_ins)
    try:
        yield
    finally:
        for name, value in saved.items():
            if value is missing:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = value


def _host_jax():
    """On a host without JAX only: a stand-in for jax.numpy (asarray) and for gpu_engine.private_self_moves holding its
    two pure-Python run-actor checks compiled from their real source, so a CPU test reaches the code after the load.
    With JAX present nothing is replaced."""
    import ast
    import contextlib
    import sys
    import types
    if HAS_JAX:
        return contextlib.nullcontext()
    numpy_module = types.ModuleType('jax.numpy')
    numpy_module.asarray = np.asarray
    jax = types.ModuleType('jax')
    jax.numpy = numpy_module
    private = types.ModuleType('gpu_engine.private_self_moves')
    source = (Path(__file__).resolve().parent.parent / 'gpu_engine' / 'private_self_moves.py').read_text()
    wanted = [node for node in ast.parse(source).body if isinstance(node, ast.FunctionDef)
              and node.name in ('check_run_actor', 'checked_actor_initializer')]
    exec(compile(ast.Module(body=wanted, type_ignores=[]), 'gpu_engine/private_self_moves.py', 'exec'), private.__dict__)
    return _modules_patched({'jax': jax, 'jax.numpy': numpy_module, 'gpu_engine.private_self_moves': private})


def _event_sha(value):
    from pokezero.checkpoint_self_moves import _sha
    return _sha(value)


class _FusedRun:
    """A unit model under a December record carrying its vocabularies, a stand-in calculator, and the artifacts a fused
    run reads: archives exported from real V2 checkpoints, a reference run (declaration and journal) and a parent."""

    def __init__(self, case, directory, *, default_mechanics=None):
        import test_v2_trainer as tt
        from test_set_source_run import _lineage_of
        from test_v5_calc_layer import stand_in
        from pokezero import declared_binding as B
        self.default_mechanics = default_mechanics
        self.root = Path(directory)
        self.model, self.loss, self.train = tt.configurations()
        case.enterContext(_lineage_of(self.model))
        case.enterContext(_registered(REV, ENGINE_MECHANICS_REVISION))
        self.tables, self.layer = stand_in(self.model.width)
        self._layers = {}
        self.layer = self.layer_for()
        self.commitment = B.calculator_commitment(self.layer)
        self.case = case

    _DEFAULT_MECH = object()

    def _mech(self, set_source, mechanics):
        return (self.default_mechanics if set_source is not None else None) if mechanics is self._DEFAULT_MECH else mechanics

    def layer_for(self, law=None, mechanics=_DEFAULT_MECH):
        mechanics = self.default_mechanics if mechanics is self._DEFAULT_MECH else mechanics
        """The stand-in calculator's layer declaration as BUILT for a run on December's set source under ``law`` and
        ``mechanics`` (its K1 entry and Showdown revision are those inputs', as v5_calc_model.build writes them)."""
        key = (law, mechanics)
        if key not in self._layers:
            from pokezero import mechanics_revision, set_source as S, v5_calc as v5, v5_calc_model as cm
            from pokezero.posterior_law_flag import run_declaration
            record = S.lineage(DEC)
            k1 = dict(sha256=record.k1_tables_sha256, prior_sha256=record.k1_prior_sha256, source_hash=record.source_hash,
                      declared=None, law=law)
            if law is not None:
                k1.update(law_sha256=run_declaration(law, DEC)[1], held_column=v5.HELD_ITEM_COLUMN)
            from test_v5_calc_layer import stand_in
            from pokezero import v5_calc_classes as vcl
            tables, layer = stand_in(self.model.width)
            if law is not None and v5.HELD_ITEM_COLUMN is not None:   # the law's held column, as build carries it
                import numpy as np
                tables = dict(tables, **{v5.LAW_HELD_KEY: np.zeros(v5.HELD_ITEM_COLUMN + 1, np.int32)})
            calc = dict(layer['calc'], k1=k1, tables_sha256=vcl.tables_sha256(tables),
                        source=dict(showdown=mechanics_revision.champion_revision() if mechanics is None else mechanics))
            self._layers[key] = (tables, cm.declaration(calc, width=self.model.width))
        return self._layers[key][1]

    def tables_for(self, law=None, mechanics=_DEFAULT_MECH):
        mechanics = self.default_mechanics if mechanics is self._DEFAULT_MECH else mechanics
        self.layer_for(law, mechanics)
        return self._layers[(law, mechanics)][0]

    def commitment_for(self, law=None, mechanics=_DEFAULT_MECH):
        mechanics = self.default_mechanics if mechanics is self._DEFAULT_MECH else mechanics
        from pokezero import declared_binding as B
        return B.calculator_commitment(self.layer_for(law, mechanics))

    def runtime(self, *, set_source=DEC, mechanics=_DEFAULT_MECH, law=None, calc=False):
        mechanics = self._mech(set_source, mechanics)
        from pokezero import v2_trainer as v2
        return v2.create(self.model, self.loss, self.train, enable_v5=True, self_moves=True, set_source=set_source,
                         mechanics_revision=mechanics, set_posterior_law=law,
                         **(dict(v5_calc=(self.tables_for(law, mechanics), self.layer_for(law, mechanics)))
                            if calc else {}),
                         # (an undeclared run's v5 calculator is the legacy one: no commitment)
                         **(dict(v5_calc_sha256=self.commitment_for(law, mechanics))
                            if calc and (set_source is not None or mechanics is not None) else {}))

    def declaration_of(self, *, set_source=DEC, mechanics=_DEFAULT_MECH, law=None, calc=False):
        mechanics = self._mech(set_source, mechanics)
        """The admitted plan's (set source, mechanics revision, law, commitment) a runtime() so made was created with."""
        declared = set_source is not None or mechanics is not None
        return (set_source, mechanics, law, self.commitment_for(law, mechanics) if calc and declared else None)

    def checkpoint(self, name, *, steps=0, **options):
        import torch
        from pokezero import v2_trainer as v2
        runtime = self.runtime(**options)
        runtime.steps = steps
        self.made = getattr(self, 'made', 0) + 1
        with torch.no_grad():   # distinct weights per artifact: the seeded runtimes are otherwise byte-identical
            runtime.model.final_norm.weight.add_(self.made / 64)
        path = self.root / f'{name}.pt'
        declared = options.get('set_source', DEC) is not None or self._mech(options.get('set_source', DEC), options.get('mechanics', self._DEFAULT_MECH)) is not None
        return path, v2.save_checkpoint(path, runtime, **(dict(run_declaration=self.declaration_of(**options))
                                                          if declared else {}))

    def archive(self, name, *, iteration=0, set_source=DEC, mechanics=_DEFAULT_MECH, law=None, calc=False, steps=0):
        mechanics = self._mech(set_source, mechanics)
        import contextlib
        from pokezero import v2_trainer as v2, v5_run
        path, receipt = self.checkpoint(name, set_source=set_source, mechanics=mechanics, law=law, calc=calc, steps=steps)
        out = self.root / f'{name}.npz'
        declared = set_source is not None or mechanics is not None
        # an undeclared artifact of this unit model is exported under the real registry, where its vocabularies are
        # nobody's (under the patched record they are December's, which export refuses to leave undeclared)
        with (contextlib.nullcontext() if declared else mock.patch.object(set_source_module, 'LINEAGES', _REAL_LINEAGES)):
            metadata = v2.export_actor(path, out, expected_self_moves=True, expected_set_source=set_source,
                                       expected_mechanics_revision=mechanics,
                                       expected_v5_calc_sha256=self.commitment_for(law, mechanics) if calc and declared else None,
                                       **(dict(expected_set_posterior_law=law) if declared else {}))
        return v5_run.Snapshot(iteration, path.name, receipt['sha256'], out.name, metadata['weights_archive_sha256'],
                               v5_run._sha(self.model.metadata()))

    def plan(self, *, set_source=DEC, mechanics=_DEFAULT_MECH, law=None, calc=True):
        mechanics = self._mech(set_source, mechanics)
        return NS(model=self.model, self_moves=True, set_source=set_source, mechanics_revision=mechanics,
                  set_posterior_law=law, v5_calc_sha256=self.commitment_for(law, mechanics)
                  if calc and (set_source is not None or mechanics is not None) else None)

    def reference(self, first, **declared):
        """A reference run in ``self.root``: its declaration (carrying ``declared``), and a journal binding it by digest
        with the initializer's CHECKPOINT and SNAPSHOT events."""
        from dataclasses import asdict
        from pokezero.checkpoint_self_moves import checked_checkpoint
        metadata = checked_checkpoint(self.root / first.checkpoint, expected_checkpoint_sha256=first.checkpoint_sha256).metadata
        declaration = dict(schema='pokezero.finite_run.v5', model=metadata['model'], loss=metadata['loss'],
                           train=metadata['training'], self_moves=True, **declared)
        (self.root / 'declaration.json').write_text(json.dumps(declaration))
        self.declaration = declaration
        journal = self.root / 'journal'
        if journal.exists():
            for item in journal.iterdir():
                item.unlink()
        journal.mkdir(exist_ok=True)
        previous = None
        for index, (kind, payload) in enumerate((
                ('RUN_STARTED', dict(declaration_sha256=_event_sha(declaration))),
                ('CHECKPOINT', dict(iteration=-1, path=first.checkpoint, sha256=first.checkpoint_sha256,
                                    steps=metadata['steps'], rows=0)),
                ('SNAPSHOT', asdict(first)))):
            event = dict(sequence=index, previous=previous, kind=kind, payload=payload)
            event['sha256'] = _event_sha(event)
            (journal / f'{index:09d}.json').write_text(json.dumps(event))
            previous = event['sha256']
        return self.root

    def parent(self, snapshots, **declared):
        """A cooldown parent output: state.json with its snapshots and declaration digest, and the declaration."""
        from dataclasses import asdict
        from pokezero import v5_run
        root = self.root / 'parent'
        root.mkdir(exist_ok=True)
        declaration = dict(iterations=[], **declared)
        (root / 'declaration.json').write_text(json.dumps(declaration))
        (root / 'state.json').write_text(json.dumps(dict(snapshots=[asdict(item) for item in snapshots], row_order='file',
                                                         declaration_sha256=v5_run._sha(declaration), reports=[])))
        return root

    def law_keys(self, version=3):
        from pokezero.posterior_law_flag import run_declaration, write_declaration
        return write_declaration({}, *run_declaration(version, DEC))

    def load(self, plan, snapshot, *, provenance=None, loads=frozenset({'first'}), v5_calc=None):
        from gpu_engine import v2_fused
        calc = {} if plan.v5_calc_sha256 is None and v5_calc is None else dict(v5_calc=v5_calc or (
            self.tables_for(plan.set_posterior_law, plan.mechanics_revision),
            self.layer_for(plan.set_posterior_law, plan.mechanics_revision)))
        with _host_jax():
            return v2_fused.load_actor(plan, snapshot, self.root, **calc,
                                       **({} if provenance is None else dict(provenance=provenance, loads=loads)))


@unittest.skipUnless(HAS_TORCH, 'requires torch')
class FusedPreLayerProvenanceTests(unittest.TestCase):
    """gpu_engine.v2_fused.load_actor -> gpu_engine.v5_model.load: a declared run's archive must carry its committed
    calculator and its law, unless gpu_engine.layer_provenance proves, from run declarations, that it predates them."""

    def setUp(self):
        self.directory = self.enterContext(tempfile.TemporaryDirectory())
        self.run = _FusedRun(self, self.directory, default_mechanics=ENGINE_MECHANICS_REVISION)

    def refused(self, message, *args, **kwargs):
        with self.assertRaises(ValueError) as caught:
            self.run.load(*args, **kwargs)
        self.assertIn(message, str(caught.exception))

    def test_the_initializer_is_admitted_and_padded_from_the_committed_tables(self):
        from gpu_engine import layer_provenance, v5_model
        first = self.run.archive('init', iteration=-1)
        proof = layer_provenance.of_reference_run(self.run.reference(first), first)
        params = self.run.load(self.run.plan(), first, provenance=proof)
        self.assertTrue(set(v5_model.shapes(self.run.model)) < set(params))
        self.assertTrue(any(name.startswith('v5_calc') for name in params))

    def test_an_own_run_snapshot_without_the_layer_is_refused(self):
        from gpu_engine import layer_provenance
        first = self.run.archive('init', iteration=-1)
        proof = layer_provenance.of_reference_run(self.run.reference(first), first)
        own = self.run.archive('own', iteration=0)
        carries_none = 'the run commits a calculator but the artifact carries none'
        self.refused(carries_none, self.run.plan(), own, provenance=proof)            # not in the proof
        self.refused(carries_none, self.run.plan(), first, provenance=proof, loads=frozenset({'own'}))
        self.refused(carries_none, self.run.plan(), first, provenance=proof, loads=frozenset({'first', 'own'}))
        self.refused(carries_none, self.run.plan(), first)                              # no proof at all

    def test_the_untrained_initializer_is_proved_whatever_the_reference_declares(self):
        from gpu_engine import layer_provenance
        first = self.run.archive('init', iteration=-1)
        reference = self.run.reference(first, v5_calc_sha256=self.run.commitment_for(3), **self.run.law_keys())
        self.run.load(self.run.plan(law=3), first, provenance=layer_provenance.of_reference_run(reference, first))

    def test_the_initializer_must_be_the_journals_with_its_archive_bytes(self):
        from dataclasses import replace
        from gpu_engine import layer_provenance
        first = self.run.archive('init', iteration=-1)
        reference = self.run.reference(first)
        with self.assertRaises(ValueError) as caught:
            layer_provenance.of_reference_run(reference, replace(first, archive_sha256='0' * 64))
        self.assertIn("the initializer is not the reference run journal's iteration -1 snapshot", str(caught.exception))
        (self.run.root / first.archive).write_bytes(b'changed after publication')
        with self.assertRaises(ValueError) as caught:
            layer_provenance.of_reference_run(reference, first)
        self.assertIn("reference provenance: the initializer archive is not the journal's", str(caught.exception))

    def test_a_trained_initializer_is_not_proved(self):
        from gpu_engine import layer_provenance
        first = self.run.archive('trained', iteration=-1, steps=1)
        reference = self.run.reference(first)
        with self.assertRaises(ValueError) as caught:
            layer_provenance.of_reference_run(reference, first)
        self.assertIn('reference provenance: an untrained iteration -1 initializer is required', str(caught.exception))

    def test_padding_with_altered_tables_is_refused(self):
        from gpu_engine import layer_provenance
        from pokezero import v5_calc_classes as vcl
        first = self.run.archive('init', iteration=-1)
        proof = layer_provenance.of_reference_run(self.run.reference(first), first)
        forged = dict(self.run.tables, **{'c.stand_in': self.run.tables['c.stand_in'] + 1})
        self.refused('do not hash to their declaration', self.run.plan(), first, provenance=proof,
                     v5_calc=(forged, self.run.layer))
        layer = dict(self.run.layer, calc=dict(self.run.layer['calc'], tables_sha256=vcl.tables_sha256(forged)))
        self.refused("is not the run's committed one", self.run.plan(), first, provenance=proof, v5_calc=(forged, layer))

    def test_pre_law_and_pre_calculator_are_proved_separately(self):
        from gpu_engine import layer_provenance
        initializer = self.run.archive('parent-init', iteration=-1)
        history = self.run.archive('parent-0', iteration=0)
        plan = self.run.plan(law=3)
        snapshots = [initializer, history]
        proof = layer_provenance.of_parent(self.run.parent(snapshots, **self.run.law_keys()))   # pre-calculator only
        self.refused('set_posterior_law declaration (None, None) differs', plan, history, provenance=proof,
                     loads=frozenset({'inherited'}))
        proof = layer_provenance.of_parent(self.run.parent(snapshots, v5_calc_sha256=self.run.commitment_for(3)))   # pre-law only
        self.refused('the run commits a calculator but the artifact carries none', plan, history, provenance=proof,
                     loads=frozenset({'inherited'}))
        proof = layer_provenance.of_parent(self.run.parent(snapshots))
        self.run.load(plan, history, provenance=proof, loads=frozenset({'inherited'}))

    def test_a_pre_law_proof_never_exempts_a_calculator_built_under_another_law(self):
        # A genuine pre-law parent whose archives carry a law-off calculator; the plan declares law 3 and commits to
        # that very (law-off) calculator; the proof excuses the archive's absent top-level law, never its calculator.
        from gpu_engine import layer_provenance, v5_model
        initializer = self.run.archive('parent-init', iteration=-1)
        history = self.run.archive('parent-0', iteration=0, calc=True)
        proof = layer_provenance.of_parent(self.run.parent([initializer, history],
                                                           v5_calc_sha256=self.run.commitment_for()))   # pre-law only
        plan = NS(model=self.run.model, self_moves=True, set_source=DEC,
                  mechanics_revision=ENGINE_MECHANICS_REVISION, set_posterior_law=3,
                  v5_calc_sha256=self.run.commitment_for())
        self.refused('the calculator was built under set-posterior law None', plan, history, provenance=proof,
                     loads=frozenset({'inherited'}), v5_calc=(self.run.tables_for(), self.run.layer_for()))
        checkpoint_proof = layer_provenance.for_roles(proof, frozenset({'inherited'}))
        try:
            v5_model.export(self.run.root / history.checkpoint, self.run.root / 'mixed.npz', enable_v5=True,
                            self_moves=True, expected_checkpoint_sha256=history.checkpoint_sha256,
                            expected_set_source=DEC, expected_mechanics_revision=ENGINE_MECHANICS_REVISION,
                            expected_v5_calc_sha256=self.run.commitment_for(),
                            expected_set_posterior_law=3, pre_layer=checkpoint_proof)
        except ValueError as error:
            caught = error
        else:
            caught = None
        self.assertIsInstance(caught, ValueError)
        self.assertIn('the calculator was built under set-posterior law None', str(caught))

    def test_a_declared_archive_without_the_runs_law_is_refused_without_a_proof(self):
        own = self.run.archive('own', iteration=0)
        self.refused('set_posterior_law declaration (None, None) differs', self.run.plan(law=3, calc=False), own)
        lawful = self.run.archive('lawful', iteration=1, law=3)
        self.refused("differs from the run's (None, None)", self.run.plan(calc=False), lawful)
        self.run.load(self.run.plan(law=3, calc=False), lawful)
        # with the calculator: an archive's calculator built under another law than the run's is refused as well
        calculated = self.run.archive('calculated', iteration=2, calc=True, law=3)
        self.run.load(self.run.plan(law=3), calculated)

    def test_the_cooldown_first_and_inherited_history_are_proved_by_the_parents_declaration(self):
        from dataclasses import replace
        from gpu_engine import layer_provenance
        initializer = self.run.archive('parent-init', iteration=-1)
        history = self.run.archive('parent-0', iteration=0)
        decision = self.run.archive('parent-1', iteration=1)
        root = self.run.parent([initializer, history, decision])
        proof = layer_provenance.of_parent(root)
        first = replace(decision, iteration=-1)   # the parent snapshot, renumbered as the child's first
        self.run.load(self.run.plan(), first, provenance=proof, loads=frozenset({'first'}))
        self.run.load(self.run.plan(), history, provenance=proof, loads=frozenset({'inherited'}))
        # the parent's own initializer is not one of its archives the child loads, and nothing is proven for it
        self.refused('carries none', self.run.plan(), initializer, provenance=proof, loads=frozenset({'inherited'}))
        committing = layer_provenance.of_parent(self.run.parent([initializer, history, decision],
                                                                v5_calc_sha256=self.run.commitment))
        for snapshot, load in ((first, 'first'), (history, 'inherited')):
            with self.subTest(load=load):
                self.refused('carries none', self.run.plan(), snapshot, provenance=committing, loads=frozenset({load}))

    def test_a_digest_never_inherits_the_more_permissive_role(self):
        from gpu_engine import layer_provenance, v2_fused
        first = self.run.archive('init', iteration=-1)
        proof = layer_provenance.of_reference_run(self.run.reference(first), first)
        # the reference initializer stands only for a run's first actor, not for inherited history
        self.refused('carries none', self.run.plan(), first, provenance=proof, loads=frozenset({'inherited'}))
        own = self.run.archive('own', iteration=0)
        self.assertEqual(v2_fused.archive_loads(first.archive_sha256, (first,), [first, own]),
                         frozenset({'inherited', 'first'}))
        self.assertEqual(v2_fused.archive_loads(own.archive_sha256, (), [first, own, own]), frozenset({'own'}))

    def test_a_branch_restart_is_never_warm_started_for_a_declared_layer(self):
        from gpu_engine import layer_provenance, v2_fused
        first = self.run.archive('init', iteration=-1)
        source = self.run.archive('source', iteration=4, calc=True, law=3)
        plan = self.run.plan(law=3)
        proof = layer_provenance.of_reference_run(self.run.reference(first), first)
        self.assertEqual(v2_fused.warm_starts(plan, proof, source, frozenset({'own'}), calculator=True, law=True),
                         (False, False))
        self.assertEqual(v2_fused.warm_starts(plan, proof, first, frozenset({'first'}), calculator=True, law=True),
                         (True, True))
        self.assertEqual(v2_fused.warm_starts(plan, None, source, frozenset({'own'}), calculator=True, law=True),
                         (True, True))   # no proof (an undeclared run): exactly the requested warm starts

    def test_the_restore_law_warm_start_admits_only_a_law_less_checkpoint_when_asked(self):
        from gpu_engine import layer_provenance
        from pokezero import v2_trainer as v2
        path, _ = self.run.checkpoint('lawless')
        with self.assertRaises(ValueError) as caught:
            v2.load_checkpoint(path, enable_v5=True, set_source=DEC, set_posterior_law=3)
        self.assertIn('checkpoint resume: set_posterior_law declaration (None, None) differs', str(caught.exception))
        # a declared run's direct warm start: a caller's boolean alone is refused by name
        with self.assertRaises(ValueError) as caught:
            v2.load_checkpoint(path, enable_v5=True, set_source=DEC, set_posterior_law=3, law_warm_start=True)
        self.assertIn("a declared run's warm start needs a layer provenance proof for this checkpoint",
                      str(caught.exception))
        # the proof must name THIS checkpoint (by its digest): one for another checkpoint admits nothing here
        first = self.run.archive('init', iteration=-1)
        proof = layer_provenance.for_roles(layer_provenance.of_reference_run(self.run.reference(first), first),
                                           frozenset({'first'}))
        with self.assertRaises(ValueError) as caught:
            v2.load_checkpoint(path, enable_v5=True, set_source=DEC, mechanics_revision=ENGINE_MECHANICS_REVISION,
                               set_posterior_law=3, law_warm_start=True, pre_layer=proof)
        self.assertIn('checkpoint resume: set_posterior_law declaration (None, None) differs', str(caught.exception))
        try:
            restored = v2.load_checkpoint(self.run.root / first.checkpoint, enable_v5=True, set_source=DEC,
                                          mechanics_revision=ENGINE_MECHANICS_REVISION, set_posterior_law=3,
                                          law_warm_start=True, pre_layer=proof)
        except Exception as error:
            self.fail(f'the proven initializer checkpoint was refused: {error!r}')
        self.assertEqual(restored.set_posterior_law, 3)

    def test_a_declared_direct_warm_start_takes_only_the_layer_its_proof_covers(self):
        # A cooldown parent that declares the law proves its archives predate only the calculator: a law warm start
        # from its checkpoint is not admitted by that proof, a calculator warm start is.
        from gpu_engine import layer_provenance
        from pokezero import v2_trainer as v2
        initializer = self.run.archive('parent-init', iteration=-1)
        history = self.run.archive('parent-0', iteration=0, law=3)
        proof = layer_provenance.for_roles(layer_provenance.of_parent(
            self.run.parent([initializer, history], **self.run.law_keys())), frozenset({'first'}))
        calc = dict(v5_calc=(self.run.tables_for(3), self.run.layer_for(3)), v5_calc_sha256=self.run.commitment_for(3))
        with self.assertRaises(ValueError) as caught:
            v2.load_checkpoint(self.run.root / history.checkpoint, enable_v5=True, set_source=DEC,
                               mechanics_revision=ENGINE_MECHANICS_REVISION, set_posterior_law=3, **calc)
        self.assertIn('run declares the v5 calculator but the checkpoint has none', str(caught.exception))
        with self.assertRaises(ValueError) as caught:
            v2.load_checkpoint(self.run.root / history.checkpoint, enable_v5=True, set_source=DEC,
                               mechanics_revision=ENGINE_MECHANICS_REVISION, set_posterior_law=3,
                               calc_warm_start=True, **calc)
        self.assertIn("a declared run's warm start needs a layer provenance proof", str(caught.exception))
        try:
            runtime = v2.load_checkpoint(self.run.root / history.checkpoint, enable_v5=True, set_source=DEC,
                                         mechanics_revision=ENGINE_MECHANICS_REVISION, set_posterior_law=3,
                                         calc_warm_start=True, pre_layer=proof, **calc)
        except Exception as error:
            self.fail(f'the proven pre-calculator parent checkpoint was refused: {error!r}')
        self.assertEqual(runtime.v5_calc_sha256, self.run.commitment_for(3))
        with self.assertRaises(ValueError) as caught:   # an undeclared restore takes no proof
            v2.load_checkpoint(self.run.root / history.checkpoint, enable_v5=True, set_posterior_law=3,
                               pre_layer=proof)
        self.assertIn('a layer provenance proof is for a declared run only', str(caught.exception))

    def test_the_fused_actor_passes_the_mechanics_expectation(self):
        from gpu_engine.mechanics_guard import EngineMechanicsMismatch
        plain = self.run.archive('plain', iteration=0, mechanics=None)
        self.refused('built on mechanics revision', self.run.plan(mechanics=ENGINE_MECHANICS_REVISION, calc=False), plain)
        revised = self.run.archive('revised', iteration=1, mechanics=ENGINE_MECHANICS_REVISION)
        with self.assertRaises(EngineMechanicsMismatch):
            self.run.load(self.run.plan(mechanics=None, calc=False), revised)
        with self.assertRaises(EngineMechanicsMismatch):
            self.run.load(self.run.plan(mechanics=REV, calc=False), revised)
        self.run.load(self.run.plan(mechanics=ENGINE_MECHANICS_REVISION, calc=False), revised)

    def test_an_archive_with_every_declaration_removed_is_refused(self):
        stripped = self.run.archive('stripped', iteration=0, set_source=None)
        self.refused('undeclared mechanics revision', self.run.plan(), stripped)

    def test_only_the_provenance_module_issues_a_proof(self):
        from gpu_engine import layer_provenance, v5_model
        first = self.run.archive('init', iteration=-1)
        proof = layer_provenance.of_reference_run(self.run.reference(first), first)
        for forged in (frozenset({first.archive_sha256}), object(), layer_provenance.LayerProvenance.__new__(
                layer_provenance.LayerProvenance)):
            with self.subTest(forged=type(forged).__name__), self.assertRaises(ValueError) as caught:
                v5_model.load(self.run.root / first.archive, expected_archive_sha256=first.archive_sha256,
                              expected_checkpoint_sha256=first.checkpoint_sha256,
                              expected_category_vocabulary_sha256=self.run.model.category_vocabulary_sha256,
                              expected_label_vocabulary_sha256=self.run.model.label_vocabulary.sha256, enable_v5=True,
                              expected_set_source=DEC, expected_v5_calc_sha256=self.run.commitment,
                              expected_set_posterior_law=None, pre_layer=forged)
            self.assertIn('not a verified layer provenance', str(caught.exception))
        with self.assertRaises(ValueError):
            layer_provenance.LayerProvenance(object())
        with self.assertRaises(TypeError):
            import pickle
            pickle.dumps(proof)


@unittest.skipUnless(HAS_TORCH, 'requires torch')
class InitializerExportTests(unittest.TestCase):
    """v5_run.Store.snapshot at iteration -1 -> gpu_engine.v5_model.export: a run's own untrained initializer is exported
    under a plan committing a calculator or declaring a law only with a proof the store mints itself from its journal."""

    def setUp(self):
        self.run = _FusedRun(self, self.enterContext(tempfile.TemporaryDirectory()))
        self.first = self.run.archive('init', iteration=-1)
        self.run.reference(self.first, v5_calc_sha256=self.run.commitment_for(3), **self.run.law_keys())
        self.checkpoint = dict(iteration=-1, path=self.first.checkpoint, sha256=self.first.checkpoint_sha256, steps=0,
                               rows=0)

    def store(self, **plan):
        from pokezero import v5_run
        store = v5_run.Store.__new__(v5_run.Store)
        declaration = self.run.declaration
        store.path = self.run.root
        (self.run.root / 'artifacts').mkdir(exist_ok=True)
        store.plan = NS(**dict(vars(self.run.plan(law=3)), evaluation=None, manifest=lambda: declaration), **plan)
        store.emit = lambda kind, **payload: None
        return store

    def test_the_initializer_is_exported_with_the_stores_own_proof(self):
        snapshot = self.store().snapshot(self.checkpoint, iteration=-1)
        self.assertEqual(snapshot.checkpoint_sha256, self.first.checkpoint_sha256)

    def test_the_snapshot_iteration_is_bound_to_the_checkpoint_records(self):
        for record, iteration in ((self.checkpoint, 0), (dict(self.checkpoint, iteration=0), -1)):
            with self.subTest(record=record['iteration'], iteration=iteration), self.assertRaises(ValueError) as caught:
                self.store().snapshot(record, iteration=iteration)
            self.assertIn("declared run snapshot: the checkpoint record's iteration", str(caught.exception))

    def test_a_trained_checkpoint_labelled_as_the_initializer_is_refused(self):
        from pokezero import v5_run
        trained = self.run.archive('trained', iteration=-1, steps=1)
        self.run.reference(trained, v5_calc_sha256=self.run.commitment_for(3), **self.run.law_keys())
        record = dict(iteration=-1, path=trained.checkpoint, sha256=trained.checkpoint_sha256, steps=1, rows=0)
        with self.assertRaises(ValueError) as caught:
            self.store().snapshot(record, iteration=-1)
        self.assertIn('initializer provenance: an untrained iteration -1 initializer is required', str(caught.exception))

    def test_the_proof_is_bound_to_the_plans_declaration(self):
        other = dict(self.run.declaration, note='another declaration')
        store = self.store()
        store.plan.manifest = lambda: other
        with self.assertRaises(ValueError) as caught:
            store.snapshot(self.checkpoint, iteration=-1)
        self.assertIn("binds another declaration than the plan's", str(caught.exception))

    def test_export_takes_only_an_issued_proof_for_the_checkpoint_it_reads(self):
        from gpu_engine import layer_provenance, v5_model
        from pokezero import v5_run
        proof = layer_provenance.of_initializer_checkpoint(self.run.root, self.checkpoint,
                                                          expected_declaration_sha256=v5_run._sha(self.run.declaration))
        options = dict(expected_checkpoint_sha256=self.first.checkpoint_sha256, enable_v5=True, self_moves=True,
                       expected_set_source=DEC, expected_v5_calc_sha256=self.run.commitment_for(3), expected_set_posterior_law=3)
        path = self.run.root / self.first.checkpoint
        with self.assertRaises(ValueError) as caught:
            v5_model.export(path, self.run.root / 'forged.npz', pre_layer=frozenset({self.first.checkpoint_sha256}),
                            **options)
        self.assertIn('v5 checkpoint export: not a verified layer provenance', str(caught.exception))
        with self.assertRaises(ValueError) as caught:
            v5_model.export(path, self.run.root / 'none.npz', **options)
        self.assertIn('the run commits a calculator but the artifact carries none', str(caught.exception))
        v5_model.export(path, self.run.root / 'proved.npz', pre_layer=proof, **options)
        trained, receipt = self.run.checkpoint('trained')
        with self.assertRaises(ValueError) as caught:   # a checkpoint the proof does not name
            v5_model.export(trained, self.run.root / 'trained.npz', pre_layer=proof,
                            **dict(options, expected_checkpoint_sha256=receipt['sha256']))
        self.assertIn('the run commits a calculator but the artifact carries none', str(caught.exception))

    def test_a_record_that_is_not_the_journals_iteration_minus_one_checkpoint_is_refused(self):
        from gpu_engine import layer_provenance
        for record, message in ((dict(self.checkpoint, iteration=0), 'the iteration -1 CHECKPOINT dict'),
                                (dict(self.checkpoint, sha256='0' * 64), '')):
            with self.subTest(record=record), self.assertRaises(ValueError) as caught:
                layer_provenance.of_initializer_checkpoint(self.run.root, record, expected_declaration_sha256='0' * 64)
            self.assertIn(message, str(caught.exception))

    def test_a_declared_law_carrying_iteration_0_checkpoint_snapshots_without_a_proof(self):
        path, receipt = self.run.checkpoint('iter0', steps=1, law=3, calc=True)
        record = dict(iteration=0, path=path.name, sha256=receipt['sha256'], steps=1, rows=0)
        journal = self.run.root / 'journal'
        existing = sorted(journal.glob('*.json'))
        last = json.loads(existing[-1].read_text())
        event = dict(sequence=len(existing), previous=last['sha256'], kind='CHECKPOINT', payload=record)
        event['sha256'] = _event_sha(event)
        (journal / f'{len(existing):09d}.json').write_text(json.dumps(event))
        try:
            snapshot = self.store().snapshot(record, iteration=0)
        except Exception as error:
            self.fail(f'a declared law-carrying iteration-0 checkpoint was refused: {error!r}')
        self.assertEqual(snapshot.iteration, 0)
        self.assertEqual(snapshot.checkpoint_sha256, receipt['sha256'])
        self.assertTrue((self.run.root / snapshot.archive).exists())

    def test_snapshot_refuses_hostile_iteration_and_checkpoint_before_comparing(self):
        class _Sentinel:
            def __eq__(self, other):
                raise RuntimeError('compared')
            def __ne__(self, other):
                raise RuntimeError('compared')
        class _SubDict(dict):
            def get(self, *args, **kwargs):
                raise RuntimeError('compared')
        store = self.store()
        try:
            store.snapshot(self.checkpoint, iteration=_Sentinel())
        except Exception as error:   # the module's own refusal, never a sentinel's comparison
            caught = error
        else:
            caught = None
        self.assertIsInstance(caught, ValueError, f'not refused by name: {caught!r}')
        self.assertIn("declared run snapshot: the checkpoint record's iteration", str(caught))
        try:
            store.snapshot(dict(self.checkpoint, iteration=_Sentinel()), iteration=-1)
        except Exception as error:   # the module's own refusal, never a sentinel's comparison
            caught = error
        else:
            caught = None
        self.assertIsInstance(caught, ValueError, f'not refused by name: {caught!r}')
        self.assertIn("declared run snapshot: the checkpoint record's iteration", str(caught))
        try:
            store.snapshot(_SubDict(self.checkpoint), iteration=-1)
        except Exception as error:   # the module's own refusal, never a sentinel's comparison
            caught = error
        else:
            caught = None
        self.assertIsInstance(caught, ValueError, f'not refused by name: {caught!r}')
        self.assertIn('declared run snapshot: checkpoint record must be an exact dict', str(caught))


@unittest.skipUnless(HAS_TORCH, 'requires torch')
class StandaloneLawTests(unittest.TestCase):
    """gpu_engine.v5_model export and load compare a declared artifact's set-posterior law with the run's, recomputed
    from the run's law version and set source; an undeclared artifact with no law stated is unchanged."""

    def setUp(self):
        self.run = _FusedRun(self, self.enterContext(tempfile.TemporaryDirectory()))

    def test_export_compares_the_law_both_ways(self):
        from pokezero import v2_trainer as v2
        path, _ = self.run.checkpoint('lawful', law=3)
        for stated, message in (({}, 'none was stated'), (dict(expected_set_posterior_law=None), "differs from the run's"),
                                (dict(expected_set_posterior_law=2), "differs from the run's")):
            with self.subTest(stated=stated), self.assertRaises(ValueError) as caught:
                v2.export_actor(path, self.run.root / 'refused.npz', expected_self_moves=True, expected_set_source=DEC,
                                **stated)
            self.assertIn(message, str(caught.exception))
        v2.export_actor(path, self.run.root / 'lawful.npz', expected_self_moves=True, expected_set_source=DEC,
                        expected_set_posterior_law=3)
        undeclared, _ = self.run.checkpoint('undeclared', set_source=None, law=3)
        with mock.patch.object(set_source_module, 'LINEAGES', _REAL_LINEAGES):
            v2.export_actor(undeclared, self.run.root / 'undeclared.npz', expected_self_moves=True)   # as before

    def test_load_compares_the_law_both_ways(self):
        from gpu_engine import v5_model
        snapshot = self.run.archive('lawful', law=3)

        def load(**stated):
            with _host_jax():
                return v5_model.load(self.run.root / snapshot.archive, expected_archive_sha256=snapshot.archive_sha256,
                                     expected_checkpoint_sha256=snapshot.checkpoint_sha256,
                                     expected_category_vocabulary_sha256=self.run.model.category_vocabulary_sha256,
                                     expected_label_vocabulary_sha256=self.run.model.label_vocabulary.sha256,
                                     enable_v5=True, expected_set_source=DEC, **stated)
        for stated, message in (({}, 'none was stated'), (dict(expected_set_posterior_law=None), "differs from the run's")):
            with self.subTest(stated=stated), self.assertRaises(ValueError) as caught:
                load(**stated)
            self.assertIn(message, str(caught.exception))
        load(expected_set_posterior_law=3)


@unittest.skipUnless(HAS_TORCH, 'requires torch')
class InitializerAuthorityTests(unittest.TestCase):
    """gpu_engine.v2_fused.load_scratch_weights -> v2_bench_trainer.configurations: the initializer checkpoint's
    declarations against the ADMITTED PLAN's, both ways, with its law and calculator presence proved for a declared run."""

    def setUp(self):
        self.run = _FusedRun(self, self.enterContext(tempfile.TemporaryDirectory()))

    def scratch(self, first, plan_declaration, *, runtime, provenance=None):
        from gpu_engine import v2_fused
        from pokezero.checkpoint_self_moves import original_initializer
        initializer, proof = original_initializer(self.run.root, first)
        v2_fused.load_scratch_weights(runtime, self.run.root / first.checkpoint, initializer, proof, self.run.train,
                                      checkpoint_sha256=first.checkpoint_sha256, run_declaration=plan_declaration,
                                      **({} if provenance is None else dict(provenance=provenance)))

    def refused(self, message, *args, **kwargs):
        with self.assertRaises(ValueError) as caught:
            self.scratch(*args, **kwargs)
        self.assertIn(message, str(caught.exception))

    def test_a_declared_initializer_under_an_undeclared_plan_is_refused(self):
        first = self.run.archive('init', iteration=-1)
        self.run.reference(first)
        self.refused(f"initializer checkpoint: built on set source '{DEC}', but this consumer is built on 'pinned'",
                     first, (None, None, None, None), runtime=self.run.runtime(set_source=None))

    def test_an_undeclared_initializer_under_a_declared_plan_is_refused(self):
        first = self.run.archive('init', iteration=-1, set_source=None)   # every declaration removed
        self.run.reference(first)
        self.refused(f"initializer checkpoint: built on set source 'pinned', but this consumer is built on '{DEC}'",
                     first, (DEC, None, None, None), runtime=self.run.runtime())

    def test_the_initializers_law_and_calculator_must_be_proven_or_equal(self):
        from gpu_engine import layer_provenance
        first = self.run.archive('init', iteration=-1)
        reference = self.run.reference(first, **self.run.law_keys(), v5_calc_sha256=self.run.commitment_for(3))
        declaration = (DEC, None, 3, self.run.commitment_for(3))
        self.refused('initializer checkpoint: set_posterior_law declaration (None, None) differs', first, declaration,
                     runtime=self.run.runtime(law=3, calc=True))   # no proof
        self.refused('and is not proven to predate it', first, (DEC, None, None, self.run.commitment),
                     runtime=self.run.runtime(calc=True))
        lawful = self.run.archive('lawful', iteration=-1, law=2)
        self.run.reference(lawful, **self.run.law_keys())
        self.refused("initializer checkpoint: set_posterior_law declaration (2, ", lawful, declaration,
                     runtime=self.run.runtime(law=3, calc=True),
                     provenance=layer_provenance.of_reference_run(self.run.root, lawful))
        # the verified untrained initializer predates both layers, whatever its run's declaration says
        reference = self.run.reference(first, **self.run.law_keys(), v5_calc_sha256=self.run.commitment_for(3))
        runtime = self.run.runtime(law=3, calc=True)
        self.scratch(first, declaration, runtime=runtime, provenance=layer_provenance.of_reference_run(reference, first))
        self.assertEqual(max(float(b.shared.abs().max()) for b in runtime.model.v5_calc.blocks.values()), 0.0)

    def test_the_initializers_mechanics_revision_is_compared_both_ways(self):
        revised = self.run.archive('revised', iteration=-1, mechanics=REV)
        self.run.reference(revised)
        self.refused('initializer checkpoint: built on mechanics revision', revised, (DEC, None, None, None),
                     runtime=self.run.runtime())
        plain = self.run.archive('plain', iteration=-1)
        self.run.reference(plain)
        self.refused('initializer checkpoint: built on mechanics revision', plain, (DEC, REV, None, None),
                     runtime=self.run.runtime(mechanics=REV))

    def test_an_initializer_carrying_a_calculator_is_refused(self):
        first = self.run.archive('init', iteration=-1, calc=True)
        self.run.reference(first, v5_calc_sha256=self.run.commitment)
        self.refused('a scratch initializer carries no calculator layer', first, (DEC, None, None, self.run.commitment),
                     runtime=self.run.runtime(calc=True))


@unittest.skipUnless(HAS_TORCH, 'requires torch')
class SaveAndResumeAuthorityTests(unittest.TestCase):
    """v2_trainer.save_checkpoint compares what it writes with the ADMITTED PLAN's declarations (the fused run passes
    them), never with the runtime's own; resume compares the checkpoint with the plan's commitment the run passes."""

    def setUp(self):
        self.run = _FusedRun(self, self.enterContext(tempfile.TemporaryDirectory()))
        self.declaration = (DEC, None, 3, self.run.commitment_for(3))

    def paired(self):
        """A declared runtime whose tables, layer declaration and own commitment were changed together."""
        from pokezero import declared_binding as B, v5_calc_classes as vcl
        runtime = self.run.runtime(law=3, calc=True)
        forged = dict(runtime.v5_calc_tables, **{'c.stand_in': runtime.v5_calc_tables['c.stand_in'] + 1})
        runtime.v5_calc_tables = forged
        runtime.v5_calc = dict(runtime.v5_calc, calc=dict(runtime.v5_calc['calc'], tables_sha256=vcl.tables_sha256(forged)))
        runtime.v5_calc_sha256 = B.calculator_commitment(runtime.v5_calc)
        return runtime

    def test_a_paired_change_is_refused_at_save(self):
        from pokezero import v2_trainer as v2
        runtime = self.paired()
        with self.assertRaises(ValueError) as caught:
            v2.save_checkpoint(self.run.root / 'refused.pt', runtime, run_declaration=self.declaration)
        self.assertIn("checkpoint save: the calculator is not the run's committed one", str(caught.exception))
        self.assertFalse((self.run.root / 'refused.pt').exists())
        v2.save_checkpoint(self.run.root / 'plain.pt', self.run.runtime(law=3, calc=True), run_declaration=self.declaration)

    def test_a_declared_runtime_is_saved_only_against_the_declaration_it_was_created_with(self):
        from pokezero import v2_trainer as v2
        runtime = self.run.runtime(law=3, calc=True)
        with self.assertRaises(ValueError) as caught:
            v2.save_checkpoint(self.run.root / 'bare.pt', runtime)
        self.assertIn("a declared runtime is saved only against its admitted plan's declaration (run_declaration); none "
                      'was given', str(caught.exception))
        for label, declaration in (('another law', (DEC, None, None, self.run.commitment_for(3))),
                                   ('another commitment', (DEC, None, 3, self.run.commitment_for())),
                                   ('every value removed', (None, None, None, None))):
            with self.subTest(declaration=label), self.assertRaises(ValueError) as caught:
                v2.save_checkpoint(self.run.root / 'other.pt', runtime, run_declaration=declaration)
            self.assertIn('is not the one this runtime was created or restored with', str(caught.exception))
        # every field removed together, and no declaration passed: still the creation record's runtime
        for name in ('set_source', 'mechanics_revision', 'set_posterior_law', 'v5_calc_sha256'):
            setattr(runtime, name, None)
        runtime.v5_calc = runtime.v5_calc_tables = None
        with self.assertRaises(ValueError) as caught:
            v2.save_checkpoint(self.run.root / 'removed.pt', runtime)
        self.assertIn('none was given', str(caught.exception))
        # an undeclared runtime given declarations afterwards
        plain = self.run.runtime(set_source=None)
        plain.set_source = DEC
        with self.assertRaises(ValueError) as caught:
            v2.save_checkpoint(self.run.root / 'added.pt', plain)
        self.assertIn('carries declarations it was not created or restored with', str(caught.exception))
        self.assertFalse(any((self.run.root / name).exists() for name in ('bare.pt', 'other.pt', 'removed.pt', 'added.pt')))

    def test_a_declared_runtime_binds_its_lineages_vocabularies_at_create(self):
        from dataclasses import replace
        from pokezero import v2_trainer as v2
        other = replace(self.run.model, category_vocab_size=self.run.model.category_vocab_size + 1)
        with self.assertRaises(ValueError) as caught:
            v2.create(other, self.run.loss, self.run.train, enable_v5=True, self_moves=True, set_source=DEC)
        self.assertIn("trainer runtime: the model's vocabularies are not set source", str(caught.exception))

    def test_a_calculator_built_under_other_inputs_is_refused_whatever_its_commitment(self):
        # a layer built under law None, committed as itself, given to a law-3 run (and on another Showdown revision)
        from pokezero import v2_trainer as v2
        for label, layer, options, message in (
                ('law', self.run.layer_for(None), dict(set_posterior_law=3),
                 'the calculator was built under set-posterior law None'),
                ('mechanics', self.run.layer_for(None, REV), {}, 'the calculator was built on Showdown')):
            from pokezero import declared_binding as B
            with self.subTest(inputs=label), self.assertRaises(ValueError) as caught:
                v2.create(self.run.model, self.run.loss, self.run.train, enable_v5=True, self_moves=True,
                          set_source=DEC, v5_calc=(self.run.tables, layer),
                          v5_calc_sha256=B.calculator_commitment(layer), **options)
            self.assertIn(message, str(caught.exception))

    def test_a_copy_or_replacement_of_a_declared_runtime_is_never_saved(self):
        import copy
        import dataclasses
        import gc
        from pokezero import v2_trainer as v2
        runtime = self.run.runtime()
        declaration = self.run.declaration_of()
        cases = (
            ('replace removing the set source', lambda: dataclasses.replace(runtime, set_source=None), None,
             'is saved only as the object the trainer issued'),
            ('replace removing the origin too', lambda: dataclasses.replace(runtime, set_source=None, declared_origin=None),
             None, "holds a declared runtime's model or optimizer"),
            ('replace keeping the declaration', lambda: dataclasses.replace(runtime), declaration,
             'is saved only as the object the trainer issued'),
            ('deepcopy (fresh model and optimizer)', lambda: copy.deepcopy(runtime), declaration,
             'is saved only as the object the trainer issued'),
        )
        for label, make, run_declaration, message in cases:
            with self.subTest(copy=label):
                other = make()
                try:
                    v2.save_checkpoint(self.run.root / 'copy.pt', other,
                                       **({} if run_declaration is None else dict(run_declaration=run_declaration)))
                except ValueError as error:
                    caught = error
                else:
                    caught = None
                self.assertIsInstance(caught, ValueError)
                self.assertIn(message, str(caught))
        # the parts' records outlive the original runtime object
        replaced = dataclasses.replace(runtime, set_source=None, declared_origin=None)
        del runtime
        gc.collect()
        try:
            v2.save_checkpoint(self.run.root / 'after.pt', replaced)
        except ValueError as error:
            caught = error
        else:
            caught = None
        self.assertIsInstance(caught, ValueError)
        self.assertIn("holds a declared runtime's model or optimizer", str(caught))
        self.assertFalse((self.run.root / 'copy.pt').exists() or (self.run.root / 'after.pt').exists())

    def test_a_declared_runtime_whose_model_configuration_changed_is_not_saved(self):
        from dataclasses import replace
        from pokezero import v2_trainer as v2
        runtime = self.run.runtime()
        runtime.model_config = replace(runtime.model_config, category_vocab_size=runtime.model_config.category_vocab_size + 1)
        try:
            v2.save_checkpoint(self.run.root / 'changed.pt', runtime, run_declaration=self.run.declaration_of())
        except ValueError as error:
            caught = error
        else:
            caught = None
        self.assertIsInstance(caught, ValueError)
        self.assertIn("the runtime's model configuration is not the one it was created or restored with", str(caught))

    def test_a_runtime_built_from_fresh_parts_saves_as_before(self):
        # the trainer never issued it, and it holds no issued declared runtime's parts: exactly as on main
        from pokezero import v2_trainer as v2
        made = self.run.runtime(set_source=None)
        fresh = v2.Runtime(made.model_config, made.loss_config, made.train_config, made.v2_config, made.model,
                           made.optimizer, made.rng, made.source_contract, made.device, self_moves=made.self_moves)
        try:
            v2.save_checkpoint(self.run.root / 'fresh.pt', fresh)
        except Exception as error:
            self.fail(f'a runtime built from fresh, undeclared parts was refused: {error!r}')
        self.assertTrue((self.run.root / 'fresh.pt').exists())

    def test_a_paired_change_is_refused_at_resume(self):
        # The trainer saves no paired change (above), so the paired checkpoint is written as a file an adversary edits:
        # a valid declared checkpoint whose tables and layer declaration are changed together, its metadata digest
        # recomputed.
        import torch
        from pokezero import v2_trainer as v2, v5_calc_classes as vcl, v5_calc_model as cm
        from pokezero.checkpoint_self_moves import _sha
        path = self.run.root / 'valid.pt'
        v2.save_checkpoint(path, self.run.runtime(law=3, calc=True), run_declaration=self.declaration)
        payload = torch.load(path, map_location='cpu', weights_only=True)
        tables = cm.tables_from_payload(payload)
        forged = dict(tables, **{'c.stand_in': tables['c.stand_in'] + 1})
        layer = payload['metadata'][cm.METADATA_KEY]
        payload['metadata'][cm.METADATA_KEY] = dict(layer, calc=dict(layer['calc'], tables_sha256=vcl.tables_sha256(forged)))
        payload[cm.TABLES_KEY] = cm.payload_tables(forged)
        payload['metadata_sha256'] = _sha(payload['metadata'])
        paired = self.run.root / 'paired.pt'
        torch.save(payload, paired)
        with self.assertRaises(ValueError) as caught:
            v2.load_checkpoint(paired, enable_v5=True, v5_calc=(self.run.tables_for(3), self.run.layer_for(3)), set_source=DEC,
                               set_posterior_law=3, v5_calc_sha256=self.run.commitment_for(3))
        self.assertIn("checkpoint resume: the calculator is not the run's committed one", str(caught.exception))

    def test_a_runtime_with_every_declaration_removed_is_refused_at_save(self):
        from pokezero import v2_trainer as v2
        cases = (('set source', dict(set_source=None), "checkpoint save: built on set source 'pinned'"),
                 ('law', dict(set_posterior_law=None), 'checkpoint save: set_posterior_law declaration (None, None)'),
                 ('calculator', dict(v5_calc=None, v5_calc_tables=None),
                  f'the run commits calculator {self.run.commitment_for(3)}, but the checkpoint carries none'),
                 ('commitment', dict(v5_calc_sha256=None), "the runtime's calculator commitment None is not the run's"))
        for label, fields, message in cases:
            with self.subTest(removed=label):
                runtime = self.run.runtime(law=3, calc=True)
                for name, value in fields.items():
                    setattr(runtime, name, value)
                with self.assertRaises(ValueError) as caught:
                    v2.save_checkpoint(self.run.root / f'{label}.pt', runtime, run_declaration=self.declaration)
                self.assertIn(message, str(caught.exception))
        stripped = self.run.runtime(law=3, calc=True)
        for name in ('set_source', 'set_posterior_law', 'v5_calc', 'v5_calc_tables', 'v5_calc_sha256'):
            setattr(stripped, name, None)
        with self.assertRaises(ValueError) as caught:
            v2.save_checkpoint(self.run.root / 'stripped.pt', stripped, run_declaration=self.declaration)
        self.assertIn("checkpoint save: built on set source 'pinned'", str(caught.exception))
        # a plan without a calculator: none may be written
        with self.assertRaises(ValueError) as caught:
            v2.save_checkpoint(self.run.root / 'extra.pt', self.run.runtime(calc=True),
                               run_declaration=(DEC, None, None, None))
        self.assertIn("checkpoint save: the run declaration ('sets-24c80eef', None, None, None) is not the one this "
                      'runtime was created or restored with', str(caught.exception))
        # ...and a runtime created without one that is given a calculator afterwards writes none either
        added = self.run.runtime()
        added.v5_calc, added.v5_calc_tables = self.run.layer, self.run.tables
        with self.assertRaises(ValueError) as caught:
            v2.save_checkpoint(self.run.root / 'added.pt', added, run_declaration=(DEC, None, None, None))
        self.assertIn('the run commits no calculator, but the checkpoint carries one', str(caught.exception))

    def test_a_stripped_checkpoint_is_refused_at_resume(self):
        from pokezero import v2_trainer as v2
        path, _ = self.run.checkpoint('stripped', set_source=None)
        with self.assertRaises(ValueError) as caught:
            v2.load_checkpoint(path, enable_v5=True, v5_calc=(self.run.tables, self.run.layer), set_source=DEC,
                               v5_calc_sha256=self.run.commitment)
        self.assertIn("checkpoint resume: built on set source 'pinned'", str(caught.exception))

    def test_an_undeclared_save_is_unchanged(self):
        from pokezero import v2_trainer as v2
        runtime = self.run.runtime(set_source=None, law=3)
        v2.save_checkpoint(self.run.root / 'undeclared.pt', runtime)


class FusedRunWiringTests(unittest.TestCase):
    """The fused worker's main passes the ADMITTED PLAN's declarations and its pre-layer proof to every consumer."""

    def calls(self, name):
        import ast
        import inspect
        from gpu_engine import v2_fused
        tree = ast.parse(inspect.getsource(v2_fused.main).lstrip())
        return [node for node in ast.walk(tree) if isinstance(node, ast.Call) and (
            getattr(node.func, 'id', None) == name or getattr(node.func, 'attr', None) == name)]

    def keyword(self, call, name):
        import ast
        return next(ast.unparse(k.value) for k in call.keywords if k.arg == name)

    def test_the_scratch_load_takes_the_plans_declarations_and_the_proof(self):
        [call] = self.calls('load_scratch_weights')
        self.assertEqual(self.keyword(call, 'run_declaration'), '_plan_declaration(plan)')
        self.assertEqual(self.keyword(call, 'provenance'), 'provenance')

    def test_the_save_takes_the_plans_declarations(self):
        [call] = self.calls('save_checkpoint')
        self.assertIn("dict(run_declaration=run_declaration)", __import__('ast').unparse(call))
        [assigned] = [node for node in __import__('ast').walk(__import__('ast').parse(
            __import__('inspect').getsource(__import__('gpu_engine.v2_fused', fromlist=['main']).main).lstrip()))
            if isinstance(node, __import__('ast').Assign) and getattr(node.targets[0], 'id', None) == 'run_declaration']
        self.assertEqual(__import__('ast').unparse(assigned.value), '_run_declaration(plan)')

    def test_the_proof_and_warm_starts_come_from_run_declarations(self):
        import ast
        [call] = self.calls('run_provenance')
        self.assertEqual(self.keyword(call, 'first'), 'first')
        self.assertEqual(self.keyword(call, 'parent_root'), 'parent_root')
        self.assertEqual(len(self.calls('warm_starts')), 2)
        [resume] = self.calls('_load_committed_checkpoint')
        self.assertEqual((self.keyword(resume, 'calc_warm_start'), self.keyword(resume, 'law_warm_start')),
                         ('calc_warm_start', 'law_warm_start'))
        [cooldown] = self.calls('load_campaign_cooldown')
        self.assertTrue(self.keyword(cooldown, 'calc_warm_start').startswith('warm_starts(plan, provenance, first,'))

    def test_every_fused_actor_load_takes_the_role_restricted_proof(self):
        import ast
        loads = self.calls('load_actor')
        self.assertEqual(len(loads), 3)
        for call in loads:
            self.assertIn('**proof', ast.unparse(call))
        import inspect
        from gpu_engine import v2_fused
        source = inspect.getsource(v2_fused.main)
        self.assertIn('if loaded_roles.get(digest) != loads:\n                params.pop(digest, None)', source)
        self.assertIn('proof = dict(provenance=provenance, loads=loads)', source)

    def test_plan_declarations_are_read_from_the_plan(self):
        from gpu_engine import v2_fused
        plan = NS(set_source=DEC, mechanics_revision=None, set_posterior_law=3, v5_calc_sha256='c' * 64)
        self.assertEqual(v2_fused._run_declaration(plan), (DEC, None, 3, 'c' * 64))
        self.assertIsNone(v2_fused._run_declaration(NS(set_source=None, mechanics_revision=None)))
        self.assertEqual(v2_fused._run_expectations(plan), dict(expected_set_source=DEC, expected_v5_calc_sha256='c' * 64,
                                                                expected_set_posterior_law=3))
        self.assertEqual(v2_fused._run_expectations(NS(set_source=None, mechanics_revision=None, set_posterior_law=3)), {})


@unittest.skipUnless(HAS_TORCH, 'requires torch')
class FusedCalculatorAdmissionTests(unittest.TestCase):
    """gpu_engine.v2_fused.main's calculator admission (the --v5-calc block): the compiled calculator must be the
    declaration's committed one, a declared run with the calculator needs a commitment, and a commitment needs the
    calculator."""

    def main(self, plan, *, v5_calc=True, commitment=None):
        from gpu_engine import v2_fused
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            runtime = root / 'runtime.json'
            runtime.write_text('{}')
            k1 = root / 'k1.json'
            k1.write_text('{}')
            sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
            argv = ['--declaration', str(root / 'd.json'), '--declaration-sha256', 'a' * 64, '--runtime', str(runtime),
                    '--runtime-sha256', sha(runtime), '--plan-arm', 'B0', '--reference-run', str(root / 'reference'),
                    '--out', str(root / 'out')]
            if v5_calc:
                argv += ['--v5-calc', 'v1', '--v5-calc-k1', str(k1), '--v5-calc-k1-sha256', sha(k1)]
            context = dict(plan=plan, declared={}, checkout=object(), preparation_seconds=0)
            admitted = (dict(t=np.zeros(1)), dict(layer=1), {}, commitment)
            import sys
            import types
            stand_ins = {} if HAS_JAX else {   # a host without JAX: main's device imports, never reached here
                'gpu_engine.v2_collector': types.ModuleType('gpu_engine.v2_collector'),
                'gpu_engine.v5_device_backend': types.SimpleNamespace(RuntimeBackend=None)}
            with _modules_patched(stand_ins), \
                    mock.patch.object(v2_fused, 'prepare', return_value=context), \
                    mock.patch('pokezero.declared_binding.admit_calculator', return_value=admitted) as admit, \
                    mock.patch.object(v2_fused, 'log'), self.assertRaises((ValueError, _Stop)) as caught:
                v2_fused.main(argv)
            return caught.exception, admit

    def plan(self, commitment):
        def manifest():
            raise _Stop   # the first step after the admission
        return NS(set_source=DEC, mechanics_revision=None, set_posterior_law=None, v5_calc_sha256=commitment,
                  model=NS(width=8), train=NS(), manifest=manifest)

    def test_a_wrong_commitment_is_refused(self):
        error, admit = self.main(self.plan('a' * 64), commitment='b' * 64)
        self.assertIn("compiles to " + 'b' * 64 + ", not the declaration's committed " + 'a' * 64, str(error))
        admit.assert_called_once()

    def test_a_declared_calculator_without_a_commitment_is_refused(self):
        error, admit = self.main(self.plan(None), commitment='b' * 64)
        self.assertIn('a declared run with the v5 calculator needs v5_calc_sha256 in its declaration', str(error))
        admit.assert_not_called()

    def test_a_commitment_without_the_calculator_is_refused(self):
        error, admit = self.main(self.plan('a' * 64), v5_calc=False)
        self.assertIn('the declaration commits a v5 calculator (v5_calc_sha256) but the run does not use one', str(error))
        admit.assert_not_called()

    def test_the_committed_calculator_is_admitted(self):
        error, admit = self.main(self.plan('a' * 64), commitment='a' * 64)
        self.assertIsInstance(error, _Stop)   # past the admission, at the manifest
        admit.assert_called_once()




@unittest.skipUnless(HAS_TORCH, 'requires torch')
class DeclaredLayerMatrixTests(unittest.TestCase):
    """Every declared layer configuration across every route, each cell decided by an assertion: a positive control
    that must succeed, or a named refusal that must fire. Configurations: undeclared (bare, and with the legacy v5
    calculator), and a declared set source with neither layer, the law only, the calculator only, or both; a
    mechanics-only declaration on the default source is a refusal (an unsupported pairing). Routes: create, save,
    resume, branch restore and cooldown (the fused wrapper's warm-start flags into the trainer), export and load
    (initializer and trained), and persisted evaluation reuse (the run-agreement gate). Set MATRIX_OUT to a path to
    write the outcome table."""

    CONFIGS = (
        ('undeclared', dict(set_source=None, law=None, calc=False)),
        ('undeclared + legacy v5 calculator', dict(set_source=None, law=None, calc=True)),
        ('declared, neither layer', dict(set_source=DEC, law=None, calc=False)),
        ('declared, law only', dict(set_source=DEC, law=3, calc=False)),
        ('declared, calculator only', dict(set_source=DEC, law=None, calc=True)),
        ('declared, both layers', dict(set_source=DEC, law=3, calc=True)),
    )
    ROUTES = ('create', 'save', 'resume', 'branch restore', 'cooldown', 'export (initializer)', 'export (trained)',
              'load (initializer)', 'load (trained)', 'persisted evaluation reuse')

    def setUp(self):
        self.run = _FusedRun(self, self.enterContext(tempfile.TemporaryDirectory()),
                             default_mechanics=ENGINE_MECHANICS_REVISION)
        self.cells = {}

    def trainer_options(self, cfg):
        declared = cfg['set_source'] is not None
        mech = ENGINE_MECHANICS_REVISION if declared else None
        calc = cfg['calc']
        return dict(enable_v5=True, set_source=cfg['set_source'],
                    mechanics_revision=mech, set_posterior_law=cfg['law'],
                    **(dict(v5_calc=(self.run.tables_for(cfg['law'], mech), self.run.layer_for(cfg['law'], mech))) if calc else {}),
                    **(dict(v5_calc_sha256=self.run.commitment_for(cfg['law'], mech)) if calc and declared else {}))

    def plan(self, cfg):
        return self.run.plan(set_source=cfg['set_source'], law=cfg['law'], calc=cfg['calc'])

    def route(self, name, cfg, tag):
        import contextlib
        from gpu_engine import v2_fused
        from pokezero import v2_trainer as v2, v5_evaluation as evaluation
        from pokezero import posterior_law_flag as law_flag
        options = dict(set_source=cfg['set_source'], law=cfg['law'], calc=cfg['calc'])
        if name == 'create':
            return self.run.runtime(**options)
        if name == 'save':
            path, receipt = self.run.checkpoint(f'{tag}-save', **options)
            self.assertTrue(path.exists())
            return receipt
        if name in ('resume', 'branch restore', 'cooldown'):
            path, receipt = self.run.checkpoint(f'{tag}-{name.split()[0]}', **options)
            flags = {}
            if name != 'resume':   # the fused wrapper's flags, for this run's plan and no pre-layer provenance
                snapshot = self.run.archive(f'{tag}-{name.split()[0]}-snap', **options)
                calculator, law = v2_fused.warm_starts(self.plan(cfg), None, snapshot, frozenset({'own'}),
                                                       calculator=True, law=name == 'branch restore')
                flags = dict(calc_warm_start=calculator, law_warm_start=law)
            return v2.load_checkpoint(path, expected_checkpoint_sha256=receipt['sha256'], **flags,
                                      **self.trainer_options(cfg))
        if name.startswith('export'):
            snapshot = self.run.archive(f'{tag}-export', iteration=-1 if 'initializer' in name else 0,
                                        steps=0 if 'initializer' in name else 1, **options)
            self.assertTrue((self.run.root / snapshot.archive).exists())
            return snapshot
        if name.startswith('load'):
            snapshot = self.run.archive(f'{tag}-load', iteration=-1 if 'initializer' in name else 0,
                                        steps=0 if 'initializer' in name else 1, **options)
            undeclared = cfg['set_source'] is None
            legacy = dict(v5_calc=(self.run.tables_for(cfg['law']), self.run.layer_for(cfg['law']))) \
                if undeclared and cfg['calc'] else {}
            if undeclared:
                from gpu_engine.mechanics_guard import EngineMechanicsMismatch
                with mock.patch.object(set_source_module, 'LINEAGES', _REAL_LINEAGES), \
                        self.assertRaises(EngineMechanicsMismatch):
                    self.run.load(self.plan(cfg), snapshot, **legacy)
                return 'refused-undeclared'
            with (mock.patch.object(set_source_module, 'LINEAGES', _REAL_LINEAGES) if undeclared
                  else contextlib.nullcontext()):
                return self.run.load(self.plan(cfg), snapshot, **legacy)
        if name == 'persisted evaluation reuse':
            snapshot = self.run.archive(f'{tag}-eval', **options)
            archive = self.run.root / snapshot.archive
            declared = cfg['set_source'] is not None
            run_declaration = {} if not declared else set_source_module.write_declaration({}, cfg['set_source'])
            if declared:
                run_declaration['mechanics_revision'] = ENGINE_MECHANICS_REVISION
            law_flag.write_declaration(run_declaration, *law_flag.run_declaration(cfg['law'], cfg['set_source']))
            runtime = {} if not declared else dict(set_source=dict(name=cfg['set_source'], root='/unit/december'),
                                                   mechanics_revision=ENGINE_MECHANICS_REVISION)
            protocol = {}
            if cfg['calc'] and declared:
                run_declaration['v5_calc_sha256'] = protocol['v5_calc_sha256'] = self.run.commitment_for(cfg['law'])
            return evaluation._run_agreement(run_declaration, protocol, runtime, archive, snapshot.archive_sha256)
        raise AssertionError(name)

    def test_every_configuration_on_every_route(self):
        for label, cfg in self.CONFIGS:
            for index, name in enumerate(self.ROUTES):
                with self.subTest(configuration=label, route=name):
                    try:
                        self.route(name, cfg, f'c{self.CONFIGS.index((label, cfg))}r{index}')
                    except Exception as error:
                        self.cells[(label, name)] = f'REFUSED: {type(error).__name__}: {error}'
                        self.fail(f'{label} / {name} was refused: {error!r}')
                    self.cells[(label, name)] = 'ok'
        self.write()

    def test_the_fused_wrapper_requests_only_the_layers_a_declared_plan_has(self):
        # the flags the wrapper hands the trainer, before any proof: a declared run warm-starts only a layer it has
        from gpu_engine import v2_fused
        for label, cfg, expected in (
                ('neither', dict(set_source=DEC, law=None, calc=False), (False, False)),
                ('law only', dict(set_source=DEC, law=3, calc=False), (False, True)),
                ('calculator only', dict(set_source=DEC, law=None, calc=True), (True, False)),
                ('both', dict(set_source=DEC, law=3, calc=True), (True, True)),
                ('undeclared', dict(set_source=None, law=None, calc=False), (True, True))):
            with self.subTest(configuration=label):
                self.assertEqual(v2_fused.warm_starts(self.plan(cfg), None, None, frozenset({'own'}),
                                                      calculator=True, law=True), expected)

    def test_the_mechanics_only_declaration_on_the_default_source_is_refused_by_name(self):
        # a declared mechanics revision with the default set source is an unsupported pairing at every entry
        from pokezero import v2_trainer as v2
        try:
            v2.create(self.run.model, self.run.loss, self.run.train, enable_v5=True, self_moves=True,
                      mechanics_revision=REV)
        except ValueError as error:
            caught = error
        else:
            caught = None
        self.assertIsInstance(caught, ValueError)
        self.assertIn('mechanics revision', str(caught))

    def test_branch_restore_and_cooldown_against_pre_law_and_pre_calculator_parents(self):
        # A run with both layers restoring from a cooldown parent that predates one of them: the fused wrapper admits
        # the warm start only where the parent's declaration proves it, and the trainer takes it only with that proof.
        from gpu_engine import layer_provenance, v2_fused
        from pokezero import v2_trainer as v2
        cfg = dict(set_source=DEC, law=3, calc=True)
        plan = self.plan(cfg)
        cases = (
            # (parent, the layer it predates, the parent declaration's keys, route, flags, outcome)
            ('pre-calculator parent', dict(law=3, calc=False), lambda: self.run.law_keys(), 'cooldown', True, False,
             None),
            ('pre-calculator parent', dict(law=3, calc=False), lambda: self.run.law_keys(), 'branch restore', True,
             True, None),
            ('pre-law parent', dict(law=None, calc=True), lambda: dict(v5_calc_sha256=self.run.commitment_for()),
             'cooldown', True, False, 'set_posterior_law declaration (None, None) differs'),
            ('pre-law parent', dict(law=None, calc=True), lambda: dict(v5_calc_sha256=self.run.commitment_for()),
             'branch restore', True, True, "the calculator is not the run's committed one"),
        )
        for number, (parent, layers, keys, route, calculator, law, refusal) in enumerate(cases):
            with self.subTest(parent=parent, route=route):
                initializer = self.run.archive(f'm{number}-init', iteration=-1)
                history = self.run.archive(f'm{number}-0', iteration=0, **layers)
                provenance = layer_provenance.of_parent(self.run.parent([initializer, history], **keys()))
                first = history
                loads = frozenset({'first'})
                calc_flag, law_flag = v2_fused.warm_starts(plan, provenance, first, loads, calculator=calculator, law=law)
                try:
                    runtime = v2.load_checkpoint(self.run.root / first.checkpoint,
                                                 expected_checkpoint_sha256=first.checkpoint_sha256,
                                                 calc_warm_start=calc_flag, law_warm_start=law_flag,
                                                 pre_layer=v2_fused.layer_provenance_for(provenance, loads),
                                                 **self.trainer_options(cfg))
                except ValueError as error:
                    caught = error
                else:
                    caught = None
                if refusal is None:
                    self.assertIsNone(caught, f'refused: {caught!r}')
                    self.assertEqual(runtime.v5_calc_sha256, self.run.commitment_for(3))
                else:
                    self.assertIsInstance(caught, ValueError)
                    self.assertIn(refusal, str(caught))

    def write(self):
        import os
        target = os.environ.get('MATRIX_OUT')
        if not target:
            return
        rows = ['| Configuration | ' + ' | '.join(self.ROUTES) + ' |', '|---' * (len(self.ROUTES) + 1) + '|']
        for label, _ in self.CONFIGS:
            rows.append(f'| {label} | ' + ' | '.join(self.cells.get((label, name), '?') for name in self.ROUTES) + ' |')
        Path(target).write_text('\n'.join(rows) + '\n')


if __name__ == '__main__':
    unittest.main()
