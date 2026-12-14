"""Set-list versions (src/pokezero/set_versions.py): the registered path (the committed registry, which holds the April
version only, and the default version built by the rule port), and the authoring path (the December head, a CANDIDATE
built from a recorded exact enumeration; it is not registered).

Oracles that do not use the module under test:
- the default version's source hash, row-census binding and K1 prior hash, recorded earlier by other code and tests
  (``PINNED_SOURCE_CENSUS``, the search-table pin, the world tests' rows golden, ``K1_PRIOR_SHA256``), and today's builders
  called directly on the same checkout, compared entry by entry for every species;
- for the recorded December enumeration: the fixture file itself, read as plain JSON, with the set key, the per-context
  weights and the prior recipe and its canonical hash written out in this file (``oracle_set_key``, ``oracle_prior``,
  ``oracle_prior_sha256``); the per-species set counts and build digests of an earlier census of the real generator (a
  separate tool); and the December search-table pin's committed weight table and K1 prior (written by
  ``scripts/search_tables_generate.cjs`` over the rule port's variant list, in an earlier run), matched set by set by
  semantic identity (species, level, sorted moves, ability, item) through the rule port's December variant list.

Checks that use the module itself: the refusal and authoring tests (they call the loader and assert its message), the
registry tests, the source-payload binding tests (which perturb one field of a small source and expect its hash to change),
the warm-cache regressions (whose oracle for "not corrupted" is a fresh load in a separate interpreter and the recorded
counts of today's dex), and the census, set counts and per-species sums read from a built set list.
"""
from __future__ import annotations

import copy
import dataclasses
from fractions import Fraction
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import tempfile
from types import MappingProxyType, SimpleNamespace as NS
import unittest
from unittest import mock

from pokezero import search_tables as ST
from pokezero import set_versions as V

REPO = Path(__file__).resolve().parents[1]
FIXTURE = REPO / 'tests' / 'fixtures' / 'set_versions' / 'enumeration-24c80eef.json'
ROOT = os.environ.get('POKEZERO_SHOWDOWN_ROOT')
DECEMBER_ROOT = os.environ.get('POKEZERO_SEARCH_TABLES_ROOT_24C80EEF')

# Recorded values (oracles). The default version:
APRIL_COMMIT = 'f76228a1354b5d0f307ca2d16101294ad3a2308b'
APRIL_SOURCE_HASH = 'f5a5265143d423af'
APRIL_ROWS_SHA256 = '01f51bc38812474a95169b3614605272f06426f1a93edc4e04bc0f3f078ec035'   # tests/test_search_tables_worlds.py
APRIL_K1_PRIOR_SHA256 = '5301b80edf7966dbcd1d129d49ace9cda8356c393fb406b8deaf2653bd6c21fc'
# sha256 of today's row census (v5_contract.source_variant_census), canonical JSON, recorded from main's tree.
APRIL_CENSUS_SHA256 = '85c20e4f39bbdb7e3e4299f94bffee29d5383b60d9db87b6318ea479eecfa1ce'
# The December head (24c80eef), from the earlier census of the real generator: build digests and per-species set counts.
DECEMBER_COMMIT = '24c80eefdadc02bbcac1d3a3e69c9f89dad244f7'
DECEMBER_EXECUTED = '79911428138a81444414ec2f235cfcfddad5f9610c639fbe3c1ffcb368b4a7cd'
DECEMBER_SETS_SHA256 = 'cffa624ce30795754307b805a81ca65736c3de1416cd96dc6ff1c02c1cbfaa19'
DECEMBER_SETS = 1178
DECEMBER_MAXIMUM = (40, ('swalot',))
DECEMBER_SETS_PER_SPECIES_SHA256 = '9ba4a6a90c40b282f3a0ae8a2416cd93587d8094317099ad401581511f8ff501'
COMPILER_SHA256 = 'd85596c06c7a5d95c39b16b3be706ab825febcdbc3936a2136716d36986efc3a'   # gen3_generator_weights.cjs
# The December candidate entry (authoring path; not registered), authored once from the fixture and the pin's
# team-context counts.
DECEMBER_ENUMERATION_SHA256 = '62b3ec0ee9bbcf11de9539fa9d186b5dee2ccd4409db35e7f90cb57a09acb89a'
DECEMBER_ROWS_SHA256 = 'b350493034c6d83ecf0d7d7678b2bc542dd430fda38d18eaa70142c6a0af2378'
DECEMBER_PRIOR_SHA256 = 'e0dbfd278317ca73cffddacbbf4a73de239f7f1326fc1d682ffb22eb6e418041'
# The weight-table commitments (``table_sha256``), recorded once from the pinned files: the December fixture's weight
# table and the April generator table. oracle_table_sha256 below recomputes both from the plain files.
APRIL_TABLE_SHA256 = 'fdd60c00a86c6fbd822821e894b2fec836964cf042a1e772666210b776006451'
DECEMBER_TABLE_SHA256 = 'a4c5af0725a37938855f794e228da7a278ce57970340b5b0306960d5d5a82308'
DECEMBER_ENTRY = V.candidate_version(
    index=2, name='24c80eef', origin='enumeration', showdown_commit=DECEMBER_COMMIT, executed_sha256=DECEMBER_EXECUTED,
    sets_sha256=DECEMBER_SETS_SHA256, source_hash=DECEMBER_ENUMERATION_SHA256, rows_sha256=DECEMBER_ROWS_SHA256,
    weights_sha256=DECEMBER_ENUMERATION_SHA256,
    contexts_sha256='1195f5adc2ef55ff4604f6785c5e2035cf44c7f6d8e3c2839c7b4960bfa1967b', prior_sha256=DECEMBER_PRIOR_SHA256,
    payload_sha256=DECEMBER_ENUMERATION_SHA256, table_sha256=DECEMBER_TABLE_SHA256)
OTHER_COMMIT = '1' * 40


def canonical(value) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(',', ':'), default=list).encode()


def fixture() -> dict:
    return json.loads(FIXTURE.read_text())


def december_contexts() -> dict:
    return ST.pack_payload('sets-24c80eef', 'p1_contexts')


def _ident(value) -> str:
    return re.sub('[^a-z0-9]', '', str(value).lower())


def oracle_set_key(species, level, moves, ability, item) -> str:
    """The enumerator's set key (``setKey`` in scripts/gen3_generator_weights.cjs), written out here."""
    return json.dumps([_ident(species), level, sorted(_ident(m) for m in moves), _ident(ability), _ident(item)],
                      separators=(',', ':'))


def semantic(species, level, moves, ability, item) -> tuple:
    """A set's semantic identity: species, level, sorted move ids, ability id, item id."""
    return (_ident(species), level, tuple(sorted(_ident(m) for m in moves)), _ident(ability), _ident(item or ''))


def oracle_prior(payload: dict, contexts: dict) -> dict:
    """The K1 prior recipe over a plain enumeration payload, written out here: a species whose 16 context rows are equal
    takes that row over the denominator; any other mixes its context rows by the sampled context counts."""
    prior = {}
    for name, row in payload['species'].items():
        denominator = int(row['denominator'])
        rows = [[int(w) for w in row['rows'][c]] for c in row['contexts']]
        if all(r == rows[0] for r in rows):
            prior[name] = [Fraction(w, denominator) for w in rows[0]]
            continue
        counts = contexts['counts'][name]
        total = sum(counts)
        prior[name] = [sum(Fraction(counts[c], total) * Fraction(rows[c][i], denominator) for c in range(16))
                       for i in range(len(row['sets']))]
    return prior


def oracle_table_sha256(rows) -> str:
    """The weight-table commitment, written out here: for every species in sorted order, [key, denominator, ordered variant
    ids, the 16 context rows in context order], as canonical JSON (sorted keys, compact), sha256."""
    body = [[key, denominator, list(ids), [list(r) for r in contexts]] for key, denominator, ids, contexts in sorted(rows)]
    return hashlib.sha256(json.dumps(body, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def december_table_rows(payload) -> list:
    """The December fixture's weight table, read as plain JSON: variant ids are the set keys (oracle_set_key)."""
    return [(name, int(row['denominator']), [oracle_set_key(name, *item) for item in row['sets']],
             [[int(w) for w in row['rows'][c]] for c in row['contexts']]) for name, row in payload['species'].items()]


def april_table_rows() -> list:
    """The April generator table (src/pokezero/data/gen3_generator_weights.json), read as plain JSON."""
    payload = json.loads((REPO / 'src' / 'pokezero' / 'data' / 'gen3_generator_weights.json').read_text())
    return [(name, int(row['denominator']), list(row['variant_ids']), [[int(w) for w in row['contexts'][str(i)]] for i in range(16)])
            for name, row in payload['species'].items()]


def oracle_prior_sha256(prior) -> str:
    """The canonical prior hash (species key -> list-order fractions 'n/d', sorted keys, compact JSON), written out here."""
    rows = {key: [f'{p.numerator}/{p.denominator}' for p in prior[key]] for key in sorted(prior)}
    return hashlib.sha256(json.dumps(rows, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def thaw(value):
    """A plain copy of a record's read-only value (proxies to dicts, tuples to lists)."""
    if isinstance(value, (dict, MappingProxyType)):
        return {key: thaw(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [thaw(item) for item in value]
    return value


def rehash(payload: dict) -> dict:
    body = {k: v for k, v in payload.items() if k != 'sha256'}
    payload['sha256'] = hashlib.sha256(json.dumps(body, separators=(',', ':'), ensure_ascii=False).encode()).hexdigest()
    return payload


def registry(version) -> tuple:
    """A candidate registry (authoring path) of the April fields and ``version``."""
    return V.candidate_registry((replaced(V.APRIL), version))


def replaced(version, **changes) -> V.CandidateVersion:
    """A validated CANDIDATE entry with ``version``'s fields but for ``changes`` (built afresh by ``candidate_version``)."""
    return V.candidate_version(**{**{field: getattr(version, field) for field in V.FIELDS}, **changes})


def unregistered(version, **changes) -> V.SetVersion:
    """A raw SetVersion with ``version``'s fields but for ``changes``: the registered type, not built by the registry (every
    registered reader validates it, and refuses it unless it is the registry's own entry)."""
    return V.SetVersion(**{**{field: getattr(version, field) for field in V.FIELDS}, **changes})


def with_registry(reg, call=lambda: V.registered_version(1)):
    """A registered-path call with ``reg`` standing in for the committed registry (which every read validates again)."""
    with mock.patch.object(V, 'DEFAULT_REGISTRY', reg):
        return call()


def check_candidate(value):
    return V._check_built(value, V.CandidateSetList)


def check_registered(value):
    return V._check_built(value, V.SetList)


_PORT_BUILT = []


def port_built():
    """April's registered set list, built once per process from the checkout (needs ROOT)."""
    if not _PORT_BUILT:
        _PORT_BUILT.append(V.build_set_list('f76228a1', showdown_root=ROOT))
    return _PORT_BUILT[0]


class RegistryTests(unittest.TestCase):
    def test_default_registry_holds_april_only(self):
        self.assertEqual(V.DEFAULT_REGISTRY, (V.APRIL,))
        self.assertIs(V.registered_version(1), V.APRIL)
        self.assertIs(V.registered_version('f76228a1'), V.APRIL)
        self.assertEqual((V.APRIL.index, V.APRIL.origin, V.APRIL.showdown_commit), (1, 'port', APRIL_COMMIT))
        self.assertEqual([v['name'] for v in V.registry_identity()], ['f76228a1'])

    def test_december_is_a_candidate_not_a_registered_entry(self):
        self.assertIs(type(DECEMBER_ENTRY), V.CandidateVersion)
        for name in ('24c80eef', 2):
            with self.subTest(name=name):
                with self.assertRaises(Exception) as caught:
                    V.registered_version(name)
                self.assertIn('unknown set-list version', str(caught.exception))

    def test_april_entry_equals_todays_recorded_identities(self):
        from pokezero.generator_weights import EXECUTED_PIN, SHOWDOWN_PIN
        from pokezero.set_posterior_tables import K1_PRIOR_SHA256, P1_CONTEXTS_SHA256
        from pokezero.v5_contract import PINNED_SOURCE_CENSUS
        pin = ST.search_table_pin('pinned')
        self.assertEqual(V.APRIL.showdown_commit, SHOWDOWN_PIN)
        self.assertEqual(V.APRIL.executed_sha256, EXECUTED_PIN)
        self.assertEqual(V.APRIL.sets_sha256, pin.sets_sha256)
        self.assertEqual(V.APRIL.source_hash, pin.source_hash)
        self.assertEqual(V.APRIL.source_hash, PINNED_SOURCE_CENSUS['source_hash'])
        self.assertEqual(V.APRIL.source_hash, APRIL_SOURCE_HASH)
        self.assertEqual(V.APRIL.rows_sha256, APRIL_ROWS_SHA256)
        self.assertEqual(V.APRIL.weights_sha256, ST.PACK['pinned']['generator_weights'][1])
        self.assertEqual(V.APRIL.contexts_sha256, P1_CONTEXTS_SHA256)
        self.assertEqual(V.APRIL.contexts_sha256, ST.PACK['pinned']['p1_contexts'][1])
        self.assertEqual(V.APRIL.prior_sha256, K1_PRIOR_SHA256)
        self.assertEqual(V.APRIL.prior_sha256, APRIL_K1_PRIOR_SHA256)

    def test_version_zero_means_no_list(self):
        self.assertEqual(V.NO_LIST, 0)
        self.assertIsNone(V.registered_version(0))
        self.assertIsNone(V.build_set_list(0))

    def test_unknown_version_indices_refuse(self):
        from collections import UserString
        for index in (-1, 2, True, '1', 1.0, None, '24c80eef', 'F76228A1', UserString('f76228a1'), b'f76228a1'):
            with self.subTest(index=index):
                with self.assertRaises(Exception) as caught:
                    V.registered_version(index)
                self.assertIn('unknown set-list version', str(caught.exception))

    def test_malformed_registries_and_entries_refuse(self):
        other = replaced(V.APRIL, index=2, name='other', showdown_commit=OTHER_COMMIT, executed_sha256='1' * 64)
        cases = (
            (lambda: V.candidate_registry((other,)), 'numbered 1..n'),
            (lambda: V.candidate_registry((replaced(V.APRIL), replaced(other, name=V.APRIL.name))), 'names are unique'),
            (lambda: V.candidate_registry(()), 'nonempty tuple'),
            (lambda: with_registry((unregistered(other),)), 'numbered 1..n'),
            (lambda: with_registry((V.APRIL, unregistered(other, name=V.APRIL.name))), 'names are unique'),
            (lambda: with_registry(()), 'nonempty tuple'),
            (lambda: replaced(V.APRIL, index=0), '0 means no list'),
            (lambda: replaced(V.APRIL, origin='latest'), 'unknown set-list origin'),
            (lambda: replaced(V.APRIL, showdown_commit='f76228a1'), 'full upstream commit'),
            (lambda: replaced(V.APRIL, prior_sha256='x'), 'prior_sha256'),
            (lambda: replaced(V.APRIL, origin='enumeration', source_hash='a' * 64), 'reads its weights'),
            (lambda: replaced(DECEMBER_ENTRY, payload_sha256='a' * 64), 'read from its enumeration file only'),
            (lambda: replaced(V.APRIL, payload_sha256='x'), 'payload_sha256'),
            (lambda: replaced(V.APRIL, table_sha256='x'), 'table_sha256: a sha256 is required'),
            (lambda: replaced(V.APRIL, name='F76228A1'), 'a version name is a canonical id'),
            (lambda: replaced(V.APRIL, name='april-1'), 'a version name is a canonical id'),
            (lambda: replaced(V.APRIL, name=''), 'a version name is a canonical id'),
            (lambda: replaced(V.APRIL, source_hash='a' * 64), 'source_hash: a randbat source hash'),
            (lambda: replaced(V.APRIL, source_hash='F5A5265143D423AF'), 'source_hash: a randbat source hash'),
            (lambda: replaced(DECEMBER_ENTRY, source_hash='G' * 64), 'source_hash: a randbat source hash'),
            (lambda: with_registry((unregistered(V.APRIL, name='Not An Id'),)), 'a version name is a canonical id'),
        )
        for make, message in cases:
            with self.subTest(message=message):
                with self.assertRaises(Exception) as caught:
                    make()
                self.assertIn(message, str(caught.exception))

    def test_a_second_build_of_one_commit_refuses(self):
        """A version is one upstream commit: another build (or any other entry) of a registered commit is refused, in a
        candidate registry and in the committed registry."""
        second = replaced(V.APRIL, index=2, name='rebuilt', executed_sha256='1' * 64, sets_sha256='2' * 64)
        with self.assertRaises(Exception) as caught:
            registry(second)
        self.assertIn('a version is one upstream commit: each commit is registered once', str(caught.exception))
        with self.assertRaises(Exception) as caught:
            registry(replaced(DECEMBER_ENTRY, showdown_commit=V.APRIL.showdown_commit))
        self.assertIn('each commit is registered once', str(caught.exception))
        with self.assertRaises(Exception) as caught:
            with_registry((V.APRIL, unregistered(second)))
        self.assertIn('a version is one upstream commit: each commit is registered once', str(caught.exception))
        self.assertEqual(len(registry(DECEMBER_ENTRY)), 2)

    def test_the_registered_path_builds_the_default_port_version_only(self):
        """build_set_list builds only the committed registry's port entries, from a checkout: a root of None refuses, an
        enumeration entry placed in the registry refuses, and a port entry other than the default refuses."""
        with self.assertRaises(Exception) as caught:
            V.build_set_list(1)
        self.assertIn('showdown_root is required', str(caught.exception))
        other = unregistered(V.APRIL, index=2, name='other', showdown_commit=OTHER_COMMIT, executed_sha256='1' * 64)
        with self.assertRaises(Exception) as caught:
            with_registry((V.APRIL, other), lambda: V.build_set_list(2, showdown_root='/nonexistent'))
        self.assertIn('only the default version is built by the rule port', str(caught.exception))
        with self.assertRaises(Exception) as caught:
            with_registry((V.APRIL, unregistered(DECEMBER_ENTRY)), lambda: V.build_set_list(2, showdown_root='/nonexistent'))
        self.assertIn('the registered path builds port versions only', str(caught.exception))
        with self.assertRaises(TypeError):
            V.build_set_list(1, showdown_root='/nonexistent', enumeration=FIXTURE)   # no enumeration on the registered path

    def test_the_port_refuses_any_entry_but_the_default_one(self):
        """The default entry's build under another index or name is not the default entry: refused before any file is read."""
        renamed = ((unregistered(V.APRIL, name='renamed'),), 1)
        moved = ((unregistered(DECEMBER_ENTRY, index=1), unregistered(V.APRIL, index=2)), 2)
        for (reg, index), label in ((renamed, 'renamed'), (moved, 'index 2')):
            with self.subTest(label):
                with self.assertRaises(Exception) as caught:
                    with_registry(reg, lambda: V.build_set_list(index, showdown_root='/nonexistent'))
                self.assertIn('only the default version is built by the rule port', str(caught.exception))

    def test_the_port_check_compares_against_a_value_of_its_own(self):
        """The port's expected entry is constructed anew from its literals, not read from the registered object: with the
        module's APRIL name and its registry pointing at a renamed entry, the build is still refused."""
        self.assertEqual(V._default_entry(), V.APRIL)
        self.assertIsNot(V._default_entry(), V.APRIL)
        renamed = unregistered(V.APRIL, name='renamed')
        with mock.patch.object(V, 'APRIL', renamed):
            with self.assertRaises(Exception) as caught:
                with_registry((renamed,), lambda: V.build_set_list(1, showdown_root='/nonexistent'))
        self.assertIn('only the default version is built by the rule port', str(caught.exception))

    def test_candidates_are_distinct_types_that_no_registered_taker_accepts(self):
        """A candidate shares no base with a registered value, no function converts it, and every registered taker refuses
        it at its exact-type check."""
        built = V.author_set_list(DECEMBER_ENTRY, enumeration=FIXTURE, contexts=december_contexts())
        for candidate, registered in ((V.CandidateVersion, V.SetVersion), (V.CandidateSetList, V.SetList)):
            self.assertEqual(set(candidate.__mro__) & set(registered.__mro__), {tuple, object})
            self.assertFalse(issubclass(candidate, registered) or issubclass(registered, candidate))
        cases = (
            (lambda: V.SetVersion.identity(DECEMBER_ENTRY), 'a registry entry is a SetVersion'),
            (lambda: V.SetVersion.sha256.fget(DECEMBER_ENTRY), 'a registry entry is a SetVersion'),
            (lambda: V.SetVersion.__hash__(DECEMBER_ENTRY), 'a registry entry is a SetVersion'),
            (lambda: V.SetVersion.__eq__(DECEMBER_ENTRY, V.APRIL), 'a registry entry is a SetVersion'),
            (lambda: V.APRIL == replaced(V.APRIL), 'a set version is compared only with a set version'),
            (lambda: V.SetList.census(built), 'a set list is a SetList'),
            (lambda: V.SetList.__eq__(built, built), 'a set list is a SetList'),
            (lambda: V.SetList.__hash__(built), 'a set list is a SetList'),
            (lambda: check_registered(V.SetList(*built)), 'a registry entry is a SetVersion'),
            (lambda: V.registered_version(DECEMBER_ENTRY), 'unknown set-list version'),
            (lambda: V.build_set_list(DECEMBER_ENTRY, showdown_root='/nonexistent'), 'unknown set-list version'),
            (lambda: with_registry((replaced(V.APRIL),)), 'a registry entry is a SetVersion'),
            (lambda: with_registry((replaced(V.APRIL),), V.registry_sha256), 'a registry entry is a SetVersion'),
        )
        for call, message in cases:
            with self.subTest(message=message):
                with self.assertRaises(Exception) as caught:
                    call()
                self.assertIs(type(caught.exception), V.SetVersionError, repr(caught.exception))
                self.assertIn(message, str(caught.exception))
        self.assertTrue(built.candidate_census()['candidate'])
        self.assertNotEqual(replaced(V.APRIL).candidate_sha256, V.APRIL.sha256)   # a candidate's digest is marked as one

    def test_a_well_formed_self_consistent_entry_that_is_not_registered_refuses(self):
        """April's fields under another name, and December's fields, each a valid SetVersion: every method refuses."""
        for entry in (unregistered(V.APRIL, name='renamed'), unregistered(V.APRIL, table_sha256='0' * 64),
                      unregistered(DECEMBER_ENTRY, index=1)):
            for call in (entry.identity, lambda: entry.sha256, lambda: hash(entry), lambda: entry == V.APRIL,
                         lambda: V.APRIL == entry):
                with self.subTest(entry=entry.name, call=call):
                    with self.assertRaises(Exception) as caught:
                        call()
                    self.assertIn('is not a registered entry', str(caught.exception))

    def test_no_existing_module_imports_the_registry(self):
        """The plain path cannot reach the new module: no other source file imports it (import statements, parsed)."""
        import ast
        found = []
        for folder in ('src', 'gpu_engine', 'scripts'):
            for path in sorted((REPO / folder).rglob('*.py')):
                if path.name == 'set_versions.py':
                    continue
                tree = ast.parse(path.read_text(encoding='utf-8', errors='replace'))
                for node in ast.walk(tree):
                    names = ([a.name for a in node.names] if isinstance(node, ast.Import) else
                             [node.module or ''] + [a.name for a in node.names] if isinstance(node, ast.ImportFrom) else [])
                    if any('set_versions' in name for name in names):
                        found.append(str(path.relative_to(REPO)))
        self.assertEqual(found, [])


@unittest.skipUnless(ROOT, 'needs a built Showdown checkout at the default pin (POKEZERO_SHOWDOWN_ROOT)')
class RegisteredRootTests(unittest.TestCase):
    """build_set_list's root is caller-supplied, so it is held to the entry's pinned commit and files on every build: the
    right name with a root at another commit, or with an altered file, refuses."""

    def refused(self, root, message):
        with self.assertRaises(Exception) as caught:
            V.build_set_list('f76228a1', showdown_root=root)
        self.assertIs(type(caught.exception), V.SetVersionError, repr(caught.exception))
        self.assertIn(message, str(caught.exception))

    def files(self, folder, alter=None):
        for relative in (ST.SETS, ST.GENERATOR, ST.BUILT_GENERATOR):
            target = Path(folder) / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            data = (Path(ROOT) / relative).read_bytes()
            target.write_bytes(alter(data) if alter and relative == ST.SETS else data)

    def test_a_root_with_an_altered_file_refuses(self):
        with tempfile.TemporaryDirectory() as folder:
            self.files(folder, alter=lambda data: data + b'\n')
            self.refused(folder, 'differs from the pinned file')

    def test_a_root_at_another_commit_refuses(self):
        import subprocess
        with tempfile.TemporaryDirectory() as folder:
            self.files(folder)   # the pinned files, byte for byte, in a repository at another commit
            git = ['git', '-C', folder, '-c', 'user.name=t', '-c', 'user.email=t@example.invalid']
            subprocess.run(git[:3] + ['init', '-q'], check=True)
            subprocess.run(git + ['add', '-A'], check=True)
            subprocess.run(git + ['commit', '-q', '-m', 'other'], check=True)
            self.refused(folder, f'checkout is not commit {APRIL_COMMIT}')

    @unittest.skipUnless(DECEMBER_ROOT, 'needs the December checkout (POKEZERO_SEARCH_TABLES_ROOT_24C80EEF)')
    def test_the_december_checkout_refuses(self):
        self.refused(DECEMBER_ROOT, "the checkout is not the version's pinned commit and files")

    def test_no_root_and_a_missing_root_refuse(self):
        with self.assertRaises(Exception) as caught:
            V.build_set_list('f76228a1')
        self.assertIn('showdown_root is required', str(caught.exception))
        self.refused('/nonexistent', "the checkout is not the version's pinned commit and files")


class _EqualsAnything(type):
    """A metaclass whose classes compare equal to every class: ``type(x) in (tuple,)`` admits its instances, while
    ``type(x) is tuple`` does not."""
    def __eq__(cls, other):
        return True
    __hash__ = type.__hash__


class LooksLikeTuple(list, metaclass=_EqualsAnything):
    """A mutable list whose type compares equal to tuple (and to every other type)."""


APRIL_VALUES = dict(   # written out here: the expected default entry, constructed independently of the module's object
    index=1, name='f76228a1', origin='port', showdown_commit=APRIL_COMMIT,
    executed_sha256='a27248481987e94a95cd2a1261ec7f2900b097c84bc1b670ab85f92c0db63f78',
    sets_sha256='367bf8b3a45700aa6c0bc44089b8a4db623dd909f88d7fc2935a066418d3d4cb', source_hash=APRIL_SOURCE_HASH,
    rows_sha256=APRIL_ROWS_SHA256, weights_sha256='22c41e107150650a76d274946acad097a14d017806f9c07d472e3565b1df2528',
    contexts_sha256='13b19140a384da3edf5f818d763559fce0f3fe54acdabc26fe15e6904e60d684', prior_sha256=APRIL_K1_PRIOR_SHA256,
    payload_sha256='9b1f7e5d0b477eb0d57d8384e42c4cf10139186e0e7abc6525affaac23de0b28', table_sha256=APRIL_TABLE_SHA256)


class ImmutableRegistryTests(unittest.TestCase):
    """The shared registry and its entries are immutable values. Each way of changing a value through a shared reference
    (a ``vars()`` update, ``object.__setattr__``, re-initialisation, attribute assignment) fails on the entry and on the
    registry, and afterwards both still equal values constructed independently here."""

    def setUp(self):
        self.entry, self.registry = V.APRIL, V.DEFAULT_REGISTRY
        self.other = replaced(DECEMBER_ENTRY, index=9)

    def tearDown(self):
        self.assertIs(V.registered_version(1), V.APRIL)
        self.assertEqual({f: getattr(V.APRIL, f) for f in V.FIELDS}, APRIL_VALUES)
        self.assertEqual([[getattr(v, f) for f in V.FIELDS] for v in V.DEFAULT_REGISTRY], [list(APRIL_VALUES.values())])

    def unchanged(self):
        self.assertEqual({f: getattr(self.entry, f) for f in V.FIELDS}, APRIL_VALUES)
        self.assertEqual(len(self.registry), 1)
        self.assertIs(self.registry[0], self.entry)
        self.assertEqual(V.registered_version(1).name, 'f76228a1')

    def test_a_vars_update_changes_neither_the_entry_nor_the_registry(self):
        with self.assertRaises(TypeError):
            vars(self.entry).update(index=9, name='changed')
        with self.assertRaises(TypeError):
            vars(self.registry).update(versions=(self.entry, self.other))
        self.unchanged()

    def test_object_setattr_changes_neither_the_entry_nor_the_registry(self):
        with self.assertRaises((AttributeError, TypeError)):
            object.__setattr__(self.entry, 'name', 'changed')
        with self.assertRaises((AttributeError, TypeError)):
            object.__setattr__(self.registry, 'versions', (self.entry, self.other))
        self.unchanged()

    def test_reinitialising_changes_neither_the_entry_nor_the_registry(self):
        values = dict(APRIL_VALUES, index=9, name='changed')
        for value, args, kwargs in ((self.entry, tuple(values.values()), {}), (self.entry, (), values),
                                    (self.registry, ((self.entry, self.other),), {})):
            try:
                value.__init__(*args, **kwargs)
            except TypeError:
                pass
        self.unchanged()

    def test_attribute_and_item_assignment_change_neither_the_entry_nor_the_registry(self):
        with self.assertRaises(AttributeError):
            self.entry.name = 'changed'
        with self.assertRaises((AttributeError, TypeError)):
            self.registry.versions = (self.entry, self.other)
        with self.assertRaises(TypeError):
            self.registry[0] = self.other
        self.unchanged()

    def test_every_entry_field_is_a_primitive_of_its_exact_type(self):
        for field in V.FIELDS:
            with self.subTest(field=field):
                self.assertIs(type(getattr(V.APRIL, field)), V.FIELD_TYPES[field])

    def test_a_registry_or_entry_not_built_by_the_constructors_is_refused_when_read(self):
        bad_entry = V.SetVersion(**dict(APRIL_VALUES, name='Not An Id'))   # the raw type, not the registry's
        cases = (
            ([V.APRIL], 'a registry is a nonempty tuple of versions'),
            ((tuple(V.APRIL),), 'a registry entry is a SetVersion'),
            ((bad_entry,), 'a version name is a canonical id'),
            ((V.SetVersion(**dict(APRIL_VALUES, index=True)),), 'index: an exact int is required'),
        )
        for reg, message in cases:
            with self.subTest(message=message):
                with self.assertRaises(Exception) as caught:
                    with_registry(reg)
                self.assertIn(message, str(caught.exception))
        with self.assertRaises(Exception) as caught:
            V.candidate_version(**{k: v for k, v in APRIL_VALUES.items() if k != 'payload_sha256'})
        self.assertIn('a version has exactly the fields', str(caught.exception))


LISTED_SET_VALUES = ('venusaur', 81, ('leechseed', 'sleeppowder', 'sludgebomb', 'synthesis'), 'overgrow', 'leftovers')


class ValidatorChecklistTests(unittest.TestCase):
    """The warp's validator checklist, run against every reader: exact type, then exact length before any field is read,
    then the exact primitive type of every field, then the values; for the entry (through the registry reader), the
    registry container, a listed set and a built (candidate) set list. Values are written out in this file."""

    @classmethod
    def setUpClass(cls):
        cls.built = V.author_set_list(DECEMBER_ENTRY, enumeration=FIXTURE, contexts=december_contexts())

    def refused(self, call, message):
        with self.assertRaises(Exception) as caught:
            call()
        self.assertIn(message, str(caught.exception))

    def read(self, entry):
        return lambda: with_registry((entry,))

    def test_a_str_like_or_bool_in_any_entry_field_is_refused(self):
        from collections import UserString
        for field in V.FIELDS:
            value = APRIL_VALUES[field]
            bad = True if field == 'index' else UserString(value)
            with self.subTest(field=field):
                self.refused(self.read(V.SetVersion(**dict(APRIL_VALUES, **{field: bad}))), f'{field}: an exact')
        origin = UserString('port')
        entry = V.SetVersion(**dict(APRIL_VALUES, origin=origin))
        self.refused(self.read(entry), 'origin: an exact str is required')
        self.refused(lambda: V.candidate_version(**dict(APRIL_VALUES, origin=UserString('port'))), 'origin: an exact str is required')

    def test_an_over_long_entry_is_refused_even_after_its_extra_element_changes(self):
        extra = []
        entry = tuple.__new__(V.SetVersion, (*APRIL_VALUES.values(), extra))
        self.assertIs(type(entry), V.SetVersion)
        self.assertEqual(len(entry), 14)
        self.refused(self.read(entry), 'a registry entry has exactly 13 fields')
        extra.append('changed')
        self.refused(self.read(entry), 'a registry entry has exactly 13 fields')
        self.refused(lambda: with_registry((entry,), V.registry_sha256), 'a registry entry has exactly 13 fields')
        self.refused(lambda: with_registry((entry,), V.registry_identity), 'a registry entry has exactly 13 fields')
        candidate = tuple.__new__(V.CandidateVersion, (*APRIL_VALUES.values(), extra))
        self.refused(lambda: V.candidate_registry((candidate,)), 'an authored entry has exactly 13 fields')

    def test_a_shortened_entry_is_refused_not_an_index_error(self):
        for length in (12, 1, 0):
            entry = tuple.__new__(V.SetVersion, tuple(APRIL_VALUES.values())[:length])
            with self.subTest(length=length):
                with self.assertRaises(Exception) as caught:
                    with_registry((entry,))
                self.assertIs(type(caught.exception), V.SetVersionError, repr(caught.exception))
                self.assertIn('a registry entry has exactly 13 fields', str(caught.exception))

    def test_a_subclass_entry_or_registry_is_refused(self):
        class Entry(V.SetVersion):
            pass
        class Registry(tuple):
            pass
        self.refused(self.read(Entry(**APRIL_VALUES)), 'a registry entry is a SetVersion')
        self.refused(lambda: with_registry(Registry((V.APRIL,))), 'a registry is a nonempty tuple of versions')
        self.refused(lambda: V.candidate_registry(Registry((replaced(V.APRIL),))), 'a registry is a nonempty tuple of versions')

    def test_replace_with_an_invalid_value_is_refused_when_read(self):
        from collections import UserString
        for changes, message in ((dict(origin='latest'), 'unknown set-list origin'), (dict(name='Not An Id'), 'canonical id'),
                                 (dict(origin=UserString('port')), 'origin: an exact str'), (dict(index=0), '0 means no list')):
            with self.subTest(changes=changes):
                self.refused(self.read(V.APRIL._replace(**changes)), message)

    def test_a_listed_set_of_another_shape_is_refused(self):
        good = V.ListedSet(*LISTED_SET_VALUES)
        self.assertIs(V.check_listed_set(good), good)
        class Sub(V.ListedSet):
            pass
        cases = ((tuple(LISTED_SET_VALUES), 'a listed set is a ListedSet'), (Sub(*LISTED_SET_VALUES), 'a listed set is a ListedSet'),
                 (tuple.__new__(V.ListedSet, (*LISTED_SET_VALUES, [])), 'a listed set has exactly 5 fields'),
                 (tuple.__new__(V.ListedSet, LISTED_SET_VALUES[:4]), 'a listed set has exactly 5 fields'))
        for value, message in cases:
            with self.subTest(message=message, length=len(value)):
                self.refused(lambda: V.check_listed_set(value), message)

    def test_a_listed_set_field_of_another_type_is_refused(self):
        from collections import UserString
        species, level, moves, ability, item = LISTED_SET_VALUES
        cases = ((V.ListedSet(UserString(species), level, moves, ability, item), 'listed set species: an exact str'),
                 (V.ListedSet(species, True, moves, ability, item), 'listed set level: an exact int'),
                 (V.ListedSet(species, level, list(moves), ability, item), 'listed set moves: an exact tuple'),
                 (V.ListedSet(species, level, moves, ability, UserString(item)), 'listed set item: an exact str'),
                 (V.ListedSet(species, level, (UserString('leechseed'),) + moves[1:], ability, item), 'listed set moves: each an exact str'),
                 (V.ListedSet(species, 0, moves, ability, item), 'listed set level: 1 to 100'))
        for value, message in cases:
            with self.subTest(message=message):
                self.refused(lambda: V.check_listed_set(value), message)

    def test_a_listed_set_s_stored_form_is_validated_before_its_key(self):
        """A listed set's stored values follow the enumeration file's rules before any key is derived: an empty species,
        an empty or over-long move tuple, a non-canonical, unsorted or repeated move, a non-canonical ability (which the key
        would otherwise canonicalise into a valid one) and a non-canonical item each refuse, through check_listed_set and
        through .key."""
        species, level, moves, ability, item = LISTED_SET_VALUES
        cases = ((V.ListedSet('', level, moves, ability, item), 'listed set species: a canonical id'),
                 (V.ListedSet('Venusaur', level, moves, ability, item), 'listed set species: a canonical id'),
                 (V.ListedSet(species, level, (), ability, item), 'listed set moves: one to four'),
                 (V.ListedSet(species, level, moves + ('toxic',), ability, item), 'listed set moves: one to four'),
                 (V.ListedSet(species, level, ('Leech Seed',) + moves[1:], ability, item), 'listed set moves: canonical ids'),
                 (V.ListedSet(species, level, tuple(reversed(moves)), ability, item), 'listed set moves: sorted and distinct'),
                 (V.ListedSet(species, level, (moves[0], moves[0]), ability, item), 'listed set moves: sorted and distinct'),
                 (V.ListedSet(species, level, moves, '!PRESSURE', item), 'listed set ability: a canonical id'),
                 (V.ListedSet(species, level, moves, '', item), 'listed set ability: a canonical id'),
                 (V.ListedSet(species, level, moves, ability, 'Leftovers'), 'listed set item: empty or a canonical id'))
        for value, message in cases:
            with self.subTest(message=message, value=value[:1] + value[2:]):
                self.refused(lambda: V.check_listed_set(value), message)
                self.refused(lambda: V.ListedSet.key.fget(value), message)
        good = V.ListedSet(species, level, moves, ability, '')
        self.assertIs(V.check_listed_set(good), good)

    def test_a_set_list_of_another_shape_is_refused(self):
        self.assertIs(check_candidate(self.built), self.built)
        class Sub(V.CandidateSetList):
            pass
        cases = ((tuple(self.built), 'a candidate set list is a CandidateSetList'),
                 (Sub(*self.built), 'a candidate set list is a CandidateSetList'),
                 (V.SetList(*self.built), 'a candidate set list is a CandidateSetList'),
                 (tuple.__new__(V.CandidateSetList, (*self.built, [])), 'a candidate set list has exactly 7 fields'),
                 (tuple.__new__(V.CandidateSetList, tuple(self.built)[:6]), 'a candidate set list has exactly 7 fields'))
        for value, message in cases:
            with self.subTest(message=message, length=len(value)):
                self.refused(lambda: check_candidate(value), message)

    def test_a_set_list_with_a_mutable_table_a_foreign_source_or_a_bad_entry_is_refused(self):
        built = self.built
        cases = ((built._replace(prior=dict(built.prior)), 'set list prior: a read-only mapping'),
                 (built._replace(contexts=dict(built.contexts)), 'set list contexts: a read-only mapping'),
                 (built._replace(source=NS(metadata=None)), 'set list source: None or a randbat source'),
                 (built._replace(version=built.version._replace(origin='latest')), 'unknown set-list origin'),
                 (built._replace(sets=MappingProxyType({'x': [V.ListedSet(*LISTED_SET_VALUES)]})), 'each species a non-empty tuple of listed sets'),
                 (built._replace(sets=MappingProxyType({'x': (V.ListedSet(*LISTED_SET_VALUES[:1], True, *LISTED_SET_VALUES[2:]),)})),
                  'listed set level: an exact int'))
        for value, message in cases:
            with self.subTest(message=message):
                self.refused(lambda: check_candidate(value), message)

    def test_each_content_check_refuses_with_its_own_message(self):
        """Each check on a set list's mapping contents and digests, with a case only that check's message names."""
        from pokezero.generator_weights import SpeciesWeights
        built = self.built
        first, second = list(built.sets)[:2]
        class Key(str):
            pass
        def keyed(table, key, value=None, drop=False):
            items = {k: v for k, v in table.items() if not (drop and k == key)}
            if value is not None:
                items[key] = value
            return MappingProxyType(items)
        rekeyed = {field: MappingProxyType({(Key(k) if k == first else k): v for k, v in getattr(built, field).items()})
                   for field in ('sets', 'weights', 'prior')}
        w = built.weights[first]
        cases = [(built._replace(**{field: MappingProxyType({})}), f'set list {field}: a non-empty mapping')
                 for field in ('sets', 'weights', 'prior', 'contexts')]
        cases += [
            (built._replace(**rekeyed), 'set list sets: keys are exact str'),
            (built._replace(sets=keyed(built.sets, first, ())), 'set list sets: each species a non-empty tuple of listed sets'),
            (built._replace(sets=keyed(built.sets, first, built.sets[second])), f'a listed set of {second!r} under the key {first!r}'),
            (built._replace(weights=keyed(built.weights, first, drop=True)), 'set list weights: keyed exactly like the sets'),
            (built._replace(prior=keyed(built.prior, first, drop=True)), 'set list prior: keyed exactly like the sets'),
            (built._replace(weights=keyed(built.weights, first, SpeciesWeights(w.denominator, w.variant_ids[:-1], w.contexts))),
             'set list weights: each species a SpeciesWeights with one column per listed set'),
            (built._replace(prior=keyed(built.prior, first, built.prior[first][:-1])), 'set list prior: each species one Fraction per listed set'),
            (built._replace(**{f: keyed(getattr(built, f), first, drop=True) for f in ('sets', 'weights', 'prior')}),
             "set list weights: the stored table is not the version's (table_sha256)"),
            (built._replace(contexts=MappingProxyType({**built.contexts, 'seeds': ()})), "set list contexts: not the version's team-context counts"),
            (built._replace(prior=MappingProxyType({k: tuple(reversed(r)) for k, r in built.prior.items()})), "set list prior: not the version's prior"),
            (built._replace(contexts=MappingProxyType({**built.contexts, 'counts': MappingProxyType(
                {(Key(k) if i == 0 else k): v for i, (k, v) in enumerate(built.contexts['counts'].items())})})),
             'set list contexts: a nested key that is not an exact str'),
            (built._replace(contexts=MappingProxyType({**built.contexts, 'seeds': list(built.contexts['seeds'])})),
             'set list contexts: a nested value of type list'),
            (built._replace(contexts=MappingProxyType({**built.contexts, 'seeds': LooksLikeTuple(built.contexts['seeds'])})),
             'set list contexts: a nested value of type LooksLikeTuple'),
            (built._replace(weights=keyed(built.weights, first, SpeciesWeights(float(w.denominator), w.variant_ids, w.contexts))),
             'set list weights: an exact int denominator, str variant ids and 16 exact-int rows summing to it'),
            (built._replace(weights=keyed(built.weights, first, SpeciesWeights(w.denominator, w.variant_ids, list(w.contexts)))),
             'set list weights: an exact int denominator, str variant ids and 16 exact-int rows summing to it'),
            (built._replace(weights=keyed(built.weights, first, SpeciesWeights(w.denominator + 1, w.variant_ids, w.contexts))),
             'set list weights: an exact int denominator, str variant ids and 16 exact-int rows summing to it'),
        ]
        # The reviewer's substitutions on Absol (two sets, denominator 2, every context (1, 1)), and the entry's build field.
        a = built.weights['absol']
        self.assertEqual((a.denominator, a.contexts), (2, ((1, 1),) * 16))
        absol = lambda row: built._replace(weights=keyed(built.weights, 'absol', row))
        broken = fixture()
        broken['species']['absol']['denominator'] = '4'   # the content changed, its recorded self-hash kept
        cases += [
            (absol(SpeciesWeights(2, tuple(reversed(a.variant_ids)), a.contexts)),
             "set list weights: variant ids are not the listed sets' identities, in order"),
            (absol(SpeciesWeights(2, a.variant_ids, ((-1, 3),) * 16)), 'set list weights: a negative weight'),
            (absol(SpeciesWeights(2, a.variant_ids, ((2, 0),) * 16)), "set list weights: the stored table is not the version's (table_sha256)"),
            (built._replace(version=built.version._replace(sets_sha256='0' * 64)), "set list enumeration: not the version's file or build"),
            (built._replace(enumeration=None), 'set list: a port list carries its source, an enumeration list its enumeration file'),
            (built._replace(enumeration=dict(fixture())), 'set list enumeration: None or a read-only enumeration file is required'),
            (built._replace(enumeration=V._frozen(broken)), 'enumeration: hash mismatch'),
            (built._replace(enumeration=MappingProxyType({**built.enumeration, 'context_keys': list(built.enumeration['context_keys'])})),
             'set list enumeration: a nested value of type list'),
        ]
        for value, message in cases:
            with self.subTest(message=message):
                self.refused(lambda: check_candidate(value), message)

    def test_the_census_checks_the_set_list_first(self):
        self.refused(lambda: tuple.__new__(V.CandidateSetList, (*self.built, [])).candidate_census(),
                     'a candidate set list has exactly 7 fields')
        self.refused(lambda: self.built._replace(weights=dict(self.built.weights)).candidate_census(),
                     'set list weights: a read-only mapping')


# The adversary test's exemptions: each public name of the module or of a record type that it does not feed malformed
# records, with the reason. Anything public that is neither driven nor listed here fails the test.
ADVERSARY_EXEMPT = {
    'set_key': 'takes primitives (species, level, moves, ability, item); no record',
    'prior_bytes': 'takes a prior mapping; no record',
    'contexts_sha256': 'takes a team-context payload; no record',
    'source_payload': "takes a randbat source (randbat's type, not a record of this module)",
    'source_payload_sha256': "takes a randbat source (randbat's type, not a record of this module)",
    'load_enumeration': 'takes a file path; no record',
    'validate_enumeration': 'takes an enumeration payload; no record',
    'SetVersionError': 'the exception type',
    'SetVersion': 'the record type: calling it is the raw named-tuple constructor, whose result every registered reader '
                  'validates and holds to the committed registry',
    'CandidateVersion': 'the record type (raw named-tuple constructor); candidate_version is the validating constructor, '
                        'driven below, and every reader validates its result',
    'ListedSet': 'the record type (raw named-tuple constructor); every reader validates its result',
    'SetList': 'the record type (raw named-tuple constructor); every reader checks its result in full',
    'CandidateSetList': 'the record type (raw named-tuple constructor); every reader checks its result in full',
}
# Public attributes of the record types that are not methods of this module: the named tuple's field getters (raw
# positional reads, the data every validator gates before use) and tuple's own sequence methods.
RECORD_EXEMPT = {'count': "tuple's sequence method: counts equal elements; reads no identity",
                 'index': "tuple's sequence method (and the entries' index field): a position or a raw field read"}
# The path column: which path each driven callable belongs to. Registered takers work against the committed registry
# and get the "well-formed, self-consistent, not registered" probe and the candidate probe; authoring takers return
# candidates; structural takers check a value's own form (a listed set is not an authority).
PATHS = {
    'registered_version': 'registered', 'registry_identity': 'registered', 'registry_sha256': 'registered',
    'build_set_list': 'registered',
    'SetVersion.identity': 'registered', 'SetVersion.sha256': 'registered', 'SetVersion.__eq__': 'registered',
    'SetVersion.__hash__': 'registered', 'SetVersion.__eq__ (right operand)': 'registered', 'SetVersion.__ne__': 'registered',
    'SetList.census': 'registered', 'SetList.__eq__': 'registered', 'SetList.__hash__': 'registered',
    'SetList.__eq__ (right operand)': 'registered', 'SetList.__ne__': 'registered',
    'candidate_version': 'authoring', 'candidate_registry': 'authoring', 'author_enumeration_version': 'authoring',
    'author_set_list': 'authoring',
    'CandidateVersion.candidate_identity': 'authoring', 'CandidateVersion.candidate_sha256': 'authoring',
    'CandidateVersion.__eq__': 'authoring', 'CandidateVersion.__hash__': 'authoring',
    'CandidateVersion.__eq__ (right operand)': 'authoring', 'CandidateVersion.__ne__': 'authoring',
    'CandidateSetList.candidate_census': 'authoring', 'CandidateSetList.__eq__': 'authoring',
    'CandidateSetList.__hash__': 'authoring', 'CandidateSetList.__eq__ (right operand)': 'authoring',
    'CandidateSetList.__ne__': 'authoring',
    'check_listed_set': 'structural', 'ListedSet.key': 'structural', 'ListedSet.__eq__': 'structural',
    'ListedSet.__hash__': 'structural', 'ListedSet.__eq__ (right operand)': 'structural', 'ListedSet.__ne__': 'structural',
}
RECORD_TYPES = ('SetVersion', 'CandidateVersion', 'ListedSet', 'SetList', 'CandidateSetList')


class AdversaryTests(unittest.TestCase):
    """One introspective adversary: every public callable of the module and every public method and property of the five
    record types, fed every malformed generator for each record-typed argument (including self). Each call must raise
    SetVersionError: never another exception and never a returned value. Exemptions only through ADVERSARY_EXEMPT and
    RECORD_EXEMPT, each with its reason. Every driven callable has a path (PATHS); every registered taker is also fed
    well-formed, self-consistent values that are not registered, and candidates."""

    @classmethod
    def setUpClass(cls):
        cls.payload, cls.contexts = fixture(), december_contexts()
        cls.built = V.author_set_list(DECEMBER_ENTRY, enumeration=cls.payload, contexts=cls.contexts)
        cls.port = port_built() if ROOT else None

    # -------------------------------------------------------------- malformed generators (values written out here)
    @staticmethod
    def shapes(good, cls):
        """Over-long (before and after its extra element is mutated), shortened, empty, subclass, plain tuple."""
        extra = []
        overlong = tuple.__new__(cls, (*good, extra))
        yield 'over-long', overlong
        extra.append('changed')
        yield 'over-long, extra element mutated', overlong
        yield 'shortened', tuple.__new__(cls, tuple(good)[:-1])
        yield 'empty', tuple.__new__(cls, ())
        yield 'subclass', type('Sub', (cls,), {})(*good)
        yield 'plain tuple', tuple(good)

    def malformed_entries(self, cls):
        from collections import UserString
        good = cls(**APRIL_VALUES)
        yield from self.shapes(good, cls)
        for field, value in APRIL_VALUES.items():
            yield f'{field} {"bool" if field == "index" else "str-like"}', good._replace(
                **{field: True if field == 'index' else UserString(value)})
        for changes in (dict(origin='latest'), dict(index=0), dict(name='Not An Id'), dict(prior_sha256='x'),
                        dict(source_hash='a' * 64), dict(showdown_commit='f76228a1'), dict(table_sha256='x')):
            yield f'_replace {changes}', good._replace(**changes)

    def unregistered_entries(self):
        """Well-formed, self-consistent SetVersions that are not the registry's: April renamed, April with another table
        commitment, December's fields."""
        yield 'not registered: April renamed', unregistered(V.APRIL, name='renamed')
        yield 'not registered: April with another table commitment', unregistered(V.APRIL, table_sha256='0' * 64)
        yield "not registered: December's fields", unregistered(DECEMBER_ENTRY, index=1)

    def entries(self):
        """For registered entry takers: malformed SetVersions, unregistered ones, and candidates."""
        yield from self.malformed_entries(V.SetVersion)
        yield from self.unregistered_entries()
        yield 'a candidate (April fields)', replaced(V.APRIL)
        yield 'a candidate (December)', DECEMBER_ENTRY

    def candidate_entries(self):
        """For candidate entry takers: malformed CandidateVersions, and registered SetVersions (the other type)."""
        yield from self.malformed_entries(V.CandidateVersion)
        yield 'a registered entry (the other type)', V.APRIL
        yield 'an unregistered SetVersion (the other type)', unregistered(DECEMBER_ENTRY)

    def listed_sets(self):
        from collections import UserString
        good = V.ListedSet(*LISTED_SET_VALUES)
        yield from self.shapes(good, V.ListedSet)
        for field in ('species', 'ability', 'item'):
            yield f'{field} str-like', good._replace(**{field: UserString(getattr(good, field))})
        yield 'level bool', good._replace(level=True)
        yield 'moves a list', good._replace(moves=list(good.moves))
        yield 'a str-like move', good._replace(moves=(UserString(good.moves[0]),) + good.moves[1:])
        yield 'moves a list whose type equals tuple', good._replace(moves=LooksLikeTuple(good.moves))
        for label, changes in (('an empty species', dict(species='')), ('an empty move tuple', dict(moves=())),
                               ('five moves', dict(moves=good.moves + ('toxic',))), ('unsorted moves', dict(moves=tuple(reversed(good.moves)))),
                               ('a repeated move', dict(moves=(good.moves[0], good.moves[0]))), ('a non-canonical move', dict(moves=('Leech Seed',))),
                               ('ability !PRESSURE', dict(ability='!PRESSURE')), ('an empty ability', dict(ability='')),
                               ('a non-canonical item', dict(item='Leftovers'))):
            yield label, good._replace(**changes)
        yield '_replace level 0', good._replace(level=0)

    def table_lists(self, built, cls):
        """Malformed derivatives of a good built list (its type ``cls``) that apply to either origin."""
        from pokezero.generator_weights import SpeciesWeights
        yield from self.shapes(built, cls)
        first = next(iter(built.sets))
        for field in ('sets', 'weights', 'prior', 'contexts'):
            table = dict(getattr(built, field))
            key = next(iter(table))
            yield f'{field} empty', built._replace(**{field: MappingProxyType({})})
            yield f'{field} a non-str key', built._replace(**{field: MappingProxyType({1 if k == key else k: v for k, v in table.items()})})
            yield f'{field} an entry removed', built._replace(**{field: MappingProxyType({k: v for k, v in table.items() if k != key})})
            yield f'{field} a mutable dict', built._replace(**{field: table})
        for field in ('sets', 'prior'):
            yield f'{field} an empty row tuple', built._replace(**{field: MappingProxyType({**getattr(built, field), first: ()})})
        others = list(built.sets)
        yield 'sets: a species row under another key', built._replace(sets=MappingProxyType(
            {**built.sets, others[0]: built.sets[others[1]]}))
        yield 'every table with its first species removed', built._replace(**{
            field: MappingProxyType({k: v for k, v in getattr(built, field).items() if k != first}) for field in ('sets', 'weights', 'prior')})
        yield '_replace contexts substituted', built._replace(contexts=MappingProxyType({**built.contexts, 'seeds': ()}))
        yield '_replace prior reversed', built._replace(prior=MappingProxyType({k: tuple(reversed(r)) for k, r in built.prior.items()}))
        w = built.weights[first]
        for label, row in (('a float denominator', SpeciesWeights(float(w.denominator), w.variant_ids, w.contexts)),
                           ('list context rows', SpeciesWeights(w.denominator, w.variant_ids, list(w.contexts))),
                           ('a row off its denominator', SpeciesWeights(w.denominator + 1, w.variant_ids, w.contexts)),
                           ('variant ids whose type equals tuple', SpeciesWeights(w.denominator, LooksLikeTuple(w.variant_ids), w.contexts)),
                           ('variant ids reversed', SpeciesWeights(w.denominator, tuple(reversed(w.variant_ids)), w.contexts)),
                           ('a negative weight', SpeciesWeights(w.denominator, w.variant_ids,
                                                                tuple((r[0] - 1,) + r[1:-1] + (r[-1] + 1,) if len(r) > 1 else (-1,) for r in w.contexts)))):
            yield f'weights: {label}', built._replace(weights=MappingProxyType({**built.weights, first: row}))
        seeds = built.contexts['seeds']
        for label, value in (('a nested list', list(seeds)), ('a nested list whose type equals tuple', LooksLikeTuple(seeds))):
            yield f'contexts: {label}', built._replace(contexts=MappingProxyType({**built.contexts, 'seeds': value}))
        yield 'sets: a row tuple whose type equals tuple', built._replace(sets=MappingProxyType(
            {**built.sets, first: LooksLikeTuple(built.sets[first])}))
        for label, row in self.listed_sets():
            yield f'a listed set: {label}', built._replace(sets=MappingProxyType({**built.sets, first: (row,) + built.sets[first][1:]}))

    def candidate_lists(self):
        """For candidate list takers: malformed derivatives of December's candidate list, the reviewer's substitutions,
        the enumeration-file probes, and registered-type lists (the other type)."""
        from pokezero.generator_weights import SpeciesWeights
        built = self.built
        yield from self.table_lists(built, V.CandidateSetList)
        a = built.weights['absol']
        for label, row in (("Absol's variant ids reversed", SpeciesWeights(a.denominator, tuple(reversed(a.variant_ids)), a.contexts)),
                           ("Absol's contexts (2, 0)", SpeciesWeights(a.denominator, a.variant_ids, ((2, 0),) * 16)),
                           ("Absol's contexts (-1, 3)", SpeciesWeights(a.denominator, a.variant_ids, ((-1, 3),) * 16))):
            yield f'weights: {label}', built._replace(weights=MappingProxyType({**built.weights, 'absol': row}))
        yield 'version: sets_sha256 zeroes', built._replace(version=built.version._replace(sets_sha256='0' * 64))
        yield 'version: the registered April entry (the other type)', built._replace(version=V.APRIL)
        yield 'version: a port candidate', built._replace(version=replaced(V.APRIL))
        yield '_replace source foreign', built._replace(source=NS(universes={}))
        yield 'enumeration: removed', built._replace(enumeration=None)
        yield 'enumeration: a mutable dict', built._replace(enumeration=dict(self.payload))
        broken = fixture()
        broken['species']['absol']['denominator'] = '4'
        yield 'enumeration: content changed under its recorded hash', built._replace(enumeration=V._frozen(broken))
        yield 'enumeration: a nested mutable list', built._replace(enumeration=MappingProxyType(
            {**built.enumeration, 'context_keys': list(built.enumeration['context_keys'])}))
        for label, entry in self.malformed_entries(V.CandidateVersion):
            yield f'version: {label}', built._replace(version=entry)
        yield 'a registered-type list holding the candidate', V.SetList(*built)
        if self.port is not None:   # April's port list repacked as a candidate: only the enumeration-origin check refuses it
            yield "April's port list repacked as a candidate", V.CandidateSetList(*self.port)._replace(
                version=V.CandidateVersion(*self.port.version))

    def registered_lists(self):
        """For registered list takers: the shapes, the not-registered probe (December's candidate tables under an
        unregistered SetVersion, self-consistent), a candidate list, and, with a checkout, every malformed derivative
        of April's registered list, including malformed sources."""
        unreg = V.SetList(*self.built._replace(version=unregistered(DECEMBER_ENTRY, index=1)))
        yield from self.shapes(unreg, V.SetList)
        yield "not registered: December's tables under an unregistered SetVersion", unreg
        yield 'a candidate list (the other type)', self.built
        if self.port is None:
            return
        built = self.port
        yield from self.table_lists(built, V.SetList)
        first = next(iter(built.sets))
        universes = built.source.universes
        source = lambda **u: built._replace(source=dataclasses.replace(built.source, universes=u))
        yield 'source: a species missing', source(**{k: v for k, v in universes.items() if k != first})
        yield 'source: a universe None', source(**{**universes, first: None})
        yield 'source: a universe a mapping', source(**{**universes, first: dict(vars(universes[first]))})
        yield 'source: a variant replaced', source(**{**universes, first: dataclasses.replace(
            universes[first], variants=(NS(**vars(universes[first].variants[0])),) + universes[first].variants[1:])})
        yield 'source: variants a list', source(**{**universes, first: dataclasses.replace(
            universes[first], variants=list(universes[first].variants))})
        yield 'source: universes a read-only mapping', built._replace(source=dataclasses.replace(
            built.source, universes=MappingProxyType(dict(universes))))
        yield 'source: metadata a namespace', built._replace(source=dataclasses.replace(
            built.source, metadata=NS(**vars(built.source.metadata))))
        yield 'source: a variant level changed', source(**{**universes, first: dataclasses.replace(
            universes[first], variants=(dataclasses.replace(universes[first].variants[0], level=1),) + universes[first].variants[1:])})
        yield 'source: removed', built._replace(source=None)
        for label, entry in self.unregistered_entries():
            yield f'version: {label}', built._replace(version=entry)
        yield 'version: a candidate', built._replace(version=replaced(V.APRIL))
        for label, entry in self.malformed_entries(V.SetVersion):
            yield f'version: {label}', built._replace(version=entry)
        yield 'enumeration: added', built._replace(enumeration=self.built.enumeration)

    def registries(self):
        """Stand-ins for the committed registry: malformed, unregistered-but-valid, and candidate registries."""
        yield 'a list', [V.APRIL]
        yield 'a tuple subclass', type('Registry', (tuple,), {})((V.APRIL,))
        yield 'empty', ()
        yield 'a plain tuple entry', (tuple(V.APRIL),)
        yield 'a non-record entry', (None,)
        yield 'a candidate registry', registry(DECEMBER_ENTRY)
        for label, entry in self.malformed_entries(V.SetVersion):
            yield f'entry: {label}', (entry,)

    def candidate_registries(self):
        yield 'a list', [replaced(V.APRIL)]
        yield 'a tuple subclass', type('Registry', (tuple,), {})((replaced(V.APRIL),))
        yield 'empty', ()
        yield 'a non-record entry', (None,)
        yield 'the committed registry (the other type)', V.DEFAULT_REGISTRY
        for label, entry in self.malformed_entries(V.CandidateVersion):
            yield f'entry: {label}', (entry,)

    def port_registries(self):
        """The registries above, and registries whose default entry is substituted: valid entries, refused where the
        port compares them with its independently constructed expected value."""
        yield from self.registries()
        yield 'the default entry renamed (substituted)', (unregistered(V.APRIL, name='renamed'),)

    def names(self):
        """Names and indices that are not a committed entry's, including values of other types."""
        from collections import UserString
        for value in (-1, 2, True, 1.0, None, '24c80eef', 'F76228A1', '1', UserString('f76228a1'), b'f76228a1',
                      V.APRIL, DECEMBER_ENTRY, LooksLikeTuple(['f76228a1'])):
            yield f'name {value!r:.40}', value

    def roots(self):
        """Roots for the right name that are not the pinned checkout (without one: none, missing, empty, not a path)."""
        empty = tempfile.mkdtemp()
        self.addCleanup(os.rmdir, empty)
        for label, root in (('no root', None), ('a missing root', '/nonexistent'), ('an empty folder', empty),
                            ('a file', str(FIXTURE)), ('an int', 1), ('a list', [ROOT or '/nonexistent'])):
            yield label, root

    def authoring_arguments(self):
        from collections import UserString
        for label, index, name in (('index bool', True, 'dec'), ('index 0', 0, 'dec'), ('name str-like', 2, UserString('dec')),
                                   ('name not an id', 2, 'Not An Id')):
            yield label, dict(index=index, name=name)
        payload = self.payload
        for label, enumeration in (('the file as a read-only mapping', MappingProxyType(payload)), ('the file as a list', [payload]),
                                   ('the file as a dict subclass', type('Payload', (dict,), {})(payload))):
            yield label, dict(index=2, name='dec', enumeration=enumeration)

    def field_sets(self):
        from collections import UserString
        for field, value in APRIL_VALUES.items():
            yield f'{field} {"bool" if field == "index" else "str-like"}', dict(
                APRIL_VALUES, **{field: True if field == 'index' else UserString(value)})
        yield 'a field omitted', {k: v for k, v in APRIL_VALUES.items() if k != 'payload_sha256'}
        yield 'an extra field', dict(APRIL_VALUES, extra='x')

    # -------------------------------------------------------------- what each public callable is fed
    def drivers(self):
        payload, contexts = self.payload, self.contexts
        good_listed = V.ListedSet(*LISTED_SET_VALUES)
        good_list = self.port   # April's registered list (with a checkout); without one the right operand is any list
        return {
            # registered path
            'registered_version': (('name', V.registered_version), ('registry', with_registry)),
            'registry_identity': (('registry', lambda reg: with_registry(reg, V.registry_identity)),),
            'registry_sha256': (('registry', lambda reg: with_registry(reg, V.registry_sha256)),),
            'build_set_list': (('name', lambda x: V.build_set_list(x, showdown_root='/nonexistent')),
                               ('port_registry', lambda reg: with_registry(reg, lambda: V.build_set_list(1, showdown_root='/nonexistent'))),
                               ('root', lambda root: V.build_set_list('f76228a1', showdown_root=root))),
            'SetVersion.identity': (('entry', lambda x: V.SetVersion.identity(x)),),
            'SetVersion.sha256': (('entry', lambda x: V.SetVersion.sha256.fget(x)),),
            'SetVersion.__eq__': (('entry', lambda x: V.SetVersion.__eq__(x, V.APRIL)),),
            'SetVersion.__hash__': (('entry', lambda x: V.SetVersion.__hash__(x)),),
            'SetVersion.__eq__ (right operand)': (('entry', lambda x: V.SetVersion.__eq__(V.APRIL, x)),),
            'SetVersion.__ne__': (('entry', lambda x: V.SetVersion.__ne__(x, V.APRIL)),),
            'SetList.census': (('setlist', lambda x: V.SetList.census(x)),),
            'SetList.__eq__': (('setlist', lambda x: V.SetList.__eq__(x, good_list if good_list is not None else x)),),
            'SetList.__hash__': (('setlist', lambda x: V.SetList.__hash__(x)),),
            'SetList.__eq__ (right operand)': (('setlist', lambda x: V.SetList.__eq__(good_list, x) if good_list is not None
                                                else V.SetList.__eq__(x, x)),),
            'SetList.__ne__': (('setlist', lambda x: V.SetList.__ne__(x, good_list if good_list is not None else x)),),
            # authoring path
            'candidate_version': (('fields', lambda x: V.candidate_version(**x)),),
            'candidate_registry': (('candidate_registry', V.candidate_registry),),
            'author_enumeration_version': (('authoring', lambda x: V.author_enumeration_version(
                x['index'], x['name'], x.get('enumeration', payload), contexts)),),
            'author_set_list': (('candidate_entry', lambda x: V.author_set_list(x, enumeration=payload, contexts=contexts)),),
            'CandidateVersion.candidate_identity': (('candidate_entry', lambda x: V.CandidateVersion.candidate_identity(x)),),
            'CandidateVersion.candidate_sha256': (('candidate_entry', lambda x: V.CandidateVersion.candidate_sha256.fget(x)),),
            'CandidateVersion.__eq__': (('candidate_entry', lambda x: V.CandidateVersion.__eq__(x, DECEMBER_ENTRY)),),
            'CandidateVersion.__hash__': (('candidate_entry', lambda x: V.CandidateVersion.__hash__(x)),),
            'CandidateVersion.__eq__ (right operand)': (('candidate_entry', lambda x: V.CandidateVersion.__eq__(DECEMBER_ENTRY, x)),),
            'CandidateVersion.__ne__': (('candidate_entry', lambda x: V.CandidateVersion.__ne__(x, DECEMBER_ENTRY)),),
            'CandidateSetList.candidate_census': (('candidate_list', lambda x: V.CandidateSetList.candidate_census(x)),),
            'CandidateSetList.__eq__': (('candidate_list', lambda x: V.CandidateSetList.__eq__(x, self.built)),),
            'CandidateSetList.__hash__': (('candidate_list', lambda x: V.CandidateSetList.__hash__(x)),),
            'CandidateSetList.__eq__ (right operand)': (('candidate_list', lambda x: V.CandidateSetList.__eq__(self.built, x)),),
            'CandidateSetList.__ne__': (('candidate_list', lambda x: V.CandidateSetList.__ne__(x, self.built)),),
            # structural (not an authority)
            'check_listed_set': (('listed', V.check_listed_set),),
            'ListedSet.key': (('listed', lambda x: V.ListedSet.key.fget(x)),),
            'ListedSet.__eq__': (('listed', lambda x: V.ListedSet.__eq__(x, good_listed)),),
            'ListedSet.__hash__': (('listed', lambda x: V.ListedSet.__hash__(x)),),
            'ListedSet.__eq__ (right operand)': (('listed', lambda x: V.ListedSet.__eq__(good_listed, x)),),
            'ListedSet.__ne__': (('listed', lambda x: V.ListedSet.__ne__(x, good_listed)),),
        }

    def test_every_public_callable_refuses_every_malformed_record(self):
        drivers = self.drivers()
        public = {name for name, value in vars(V).items()
                  if not name.startswith('_') and callable(value) and getattr(value, '__module__', None) == V.__name__}
        for cls in (getattr(V, name) for name in RECORD_TYPES):
            for name in dir(cls):
                if not name.startswith('_') and name not in cls._fields and name not in RECORD_EXEMPT:
                    public.add(f'{cls.__name__}.{name}')
            for name in ('__eq__', '__ne__', '__hash__', '__eq__ (right operand)'):   # equality and hash validate both records too
                public.add(f'{cls.__name__}.{name}')
        unclassified = sorted(public - set(drivers) - set(ADVERSARY_EXEMPT))
        self.assertEqual(unclassified, [], 'public callables neither driven nor exempted with a reason')
        self.assertEqual(sorted(set(drivers) - public), [], 'drivers for names that are not public callables')
        self.assertEqual(sorted(set(drivers) ^ set(PATHS)), [], 'every driven callable has exactly one path')
        self.assertEqual(set(PATHS.values()), {'registered', 'authoring', 'structural'})
        generators = dict(entry=self.entries, candidate_entry=self.candidate_entries, listed=self.listed_sets,
                          setlist=self.registered_lists, candidate_list=self.candidate_lists, registry=self.registries,
                          candidate_registry=self.candidate_registries, port_registry=self.port_registries,
                          fields=self.field_sets, authoring=self.authoring_arguments, name=self.names, root=self.roots)
        failures, probes, per_path, probed, origins = [], 0, {}, {}, {}

        def origin(error):
            """The exception's type and its raising frame (file name, line, function)."""
            import traceback
            frames = traceback.extract_tb(error.__traceback__)
            where = f'{Path(frames[-1].filename).name}:{frames[-1].lineno}:{frames[-1].name}' if frames else '?'
            return f'{type(error).__name__}@{where}'
        for name, feeds in sorted(drivers.items()):
            for kind, call in feeds:
                for label, value in generators[kind]():
                    probes += 1
                    per_path[PATHS[name]] = per_path.get(PATHS[name], 0) + 1
                    probed.setdefault(name, set()).add(label)
                    try:
                        returned = call(value)
                    except V.SetVersionError as error:
                        where = origin(error)
                        origins[where] = origins.get(where, 0) + 1
                        if type(error) is not V.SetVersionError:
                            failures.append((name, label, f'raised a subclass {where}'))
                    except Exception as error:   # noqa: BLE001 - any other exception is a failure of the module
                        where = origin(error)
                        origins[where] = origins.get(where, 0) + 1
                        failures.append((name, label, f'raised {where}: {str(error)[:200]}'))
                    else:
                        origins['returned'] = origins.get('returned', 0) + 1
                        failures.append((name, label, f'returned {type(returned).__name__}'))
        # Every registered taker of a record got a not-registered probe and a candidate probe.
        for name, path in sorted(PATHS.items()):
            if path == 'registered' and name not in ('registered_version', 'registry_identity', 'registry_sha256', 'build_set_list'):
                with self.subTest(name=name):
                    self.assertTrue(any(label.startswith(('not registered', 'version: not registered')) for label in probed[name]))
                    self.assertTrue(any('candidate' in label for label in probed[name]))
        # A named tuple is not a dataclass: dataclasses.replace refuses it before any record is made.
        for record in (V.APRIL, DECEMBER_ENTRY, V.ListedSet(*LISTED_SET_VALUES), self.built):
            with self.assertRaises(TypeError):
                dataclasses.replace(record, source=None)
        print('ADVERSARY ' + json.dumps(dict(callables=len(drivers), exempt=len(ADVERSARY_EXEMPT) + len(RECORD_EXEMPT), probes=probes,
                                              failures=len(failures), paths=per_path,
                                              path_callables={p: sum(1 for v in PATHS.values() if v == p) for p in sorted(set(PATHS.values()))},
                                              registered_list_content=self.port is not None, origins=origins)),
              file=sys.stderr, flush=True)
        report = '\n'.join(' | '.join(failure) for failure in failures)   # every failing probe, with its type and origin
        self.assertEqual(failures, [], f'{len(failures)} of {probes} probes did not refuse with SetVersionError:\n{report}')


# The public methods and properties of each record type (besides equality and hash), as the receiver tests drive them.
RECORD_METHODS = {'SetVersion': ('identity', 'sha256'), 'CandidateVersion': ('candidate_identity', 'candidate_sha256'),
                  'ListedSet': ('key',), 'SetList': ('census',), 'CandidateSetList': ('candidate_census',)}
DUNDERS = ('__eq__', '__ne__', '__hash__')


class ReceiverTests(unittest.TestCase):
    """No method or property of a record dispatches through an unvalidated receiver. Each is called unbound with foreign
    receivers, equality and inequality in both operand orders, and each record type is subclassed with one method
    overridden to return a forged value: every inherited method and property, bound and unbound, refuses."""

    @classmethod
    def setUpClass(cls):
        candidate = V.author_set_list(DECEMBER_ENTRY, enumeration=FIXTURE, contexts=december_contexts())
        cls.good = {'SetVersion': V.APRIL, 'CandidateVersion': DECEMBER_ENTRY, 'ListedSet': V.ListedSet(*LISTED_SET_VALUES),
                    'CandidateSetList': candidate,
                    # April's registered list with a checkout; without one, the unregistered December list stands in
                    'SetList': port_built() if ROOT else V.SetList(*candidate._replace(version=unregistered(DECEMBER_ENTRY, index=1)))}

    def refuses(self, call, label):
        with self.subTest(label):
            try:
                returned = call()
            except V.SetVersionError as error:
                self.assertIs(type(error), V.SetVersionError, label)
            except Exception as error:   # noqa: BLE001 - any other exception is a failure of the module
                self.fail(f'{label}: raised {type(error).__name__}: {error}')
            else:
                self.fail(f'{label}: returned {returned!r:.80}')

    def unbound(self, cls, name):
        attr = vars(cls)[name]
        return attr.fget if isinstance(attr, property) else attr

    def test_foreign_receivers_refuse_and_foreign_operands_are_never_equal(self):
        other_kinds = list(self.good.values())
        for type_name, good in self.good.items():
            cls = getattr(V, type_name)
            foreign = [None, object(), 1, 'x', (), [], tuple(good)] + [v for v in other_kinds if type(v) is not cls]
            for name in RECORD_METHODS[type_name] + DUNDERS:
                method = self.unbound(cls, name)
                for value in foreign:
                    label = f'{type_name}.{name} on a {type(value).__name__} receiver'
                    if name in ('__eq__', '__ne__'):
                        self.refuses(lambda: method(value, good), f'{label}, a valid right operand')
                        self.refuses(lambda: method(value, value), f'{label}, the same foreign right operand')
                        self.refuses(lambda: method(value, None), f'{label}, None on the right')
                    else:
                        self.refuses(lambda: method(value), label)
            for value in foreign:   # a valid receiver: a record-shaped foreign operand refuses; anything else is unequal
                label = f'{type_name} equality with a {type(value).__name__} on the right'
                if isinstance(value, tuple):
                    self.refuses(lambda: cls.__eq__(good, value), label)
                    self.refuses(lambda: cls.__ne__(good, value), label.replace('equality', 'inequality'))
                else:
                    with self.subTest(label):
                        self.assertIs(cls.__eq__(good, value), False)
                        self.assertIs(cls.__ne__(good, value), True)

    def test_an_overriding_subclass_gets_nothing_through_inherited_methods(self):
        """For each record type and each of its public methods, properties, __eq__ and __hash__: a subclass overriding
        that one to return a forged value (the genuine record's own answer) is driven through every other method and
        property, bound (inherited) and unbound (the defining class's), and in both operand orders of equality."""
        for type_name, good in self.good.items():
            cls = getattr(V, type_name)
            names = RECORD_METHODS[type_name] + DUNDERS
            for overridden in names:
                genuine = self.unbound(cls, overridden)
                if overridden == '__hash__':
                    forged = {'__hash__': lambda self: 0}
                elif overridden in ('__eq__', '__ne__'):
                    forged = {overridden: lambda self, other: overridden == '__eq__'}
                    if overridden == '__eq__':   # defining __eq__ alone would set __hash__ to None; keep the inherited one
                        forged['__hash__'] = vars(cls)['__hash__']
                else:
                    try:
                        answer = genuine(good)   # the genuine record's own answer, which the subclass forges
                    except Exception:   # noqa: BLE001 - the stand-in list without a checkout is not registered
                        answer = 'forged'

                    value = answer
                    forged = {overridden: (property(lambda self: value) if isinstance(vars(cls)[overridden], property)
                                           else (lambda self: value))}
                Forged = type(f'Forged{type_name}', (cls,), forged)
                record = Forged(*good)
                for name in names:
                    if name == overridden:
                        continue
                    label = f'{type_name} overriding {overridden}: {name}'
                    method = self.unbound(cls, name)
                    if name in ('__eq__', '__ne__'):
                        self.refuses(lambda: method(record, good), f'{label} (unbound, forged receiver)')
                        self.refuses(lambda: method(good, record), f'{label} (unbound, forged right operand)')
                        self.refuses(lambda: getattr(record, name)(good), f'{label} (inherited, bound)')
                    else:
                        self.refuses(lambda: method(record), f'{label} (unbound)')
                        bound = (lambda: getattr(record, name)) if isinstance(vars(cls)[name], property) else (
                            lambda: getattr(record, name)())
                        self.refuses(bound, f'{label} (inherited, bound)')


class PortRefusalTests(unittest.TestCase):
    """Each check of the port build refuses with its own message. The builders it calls are replaced by stand-ins, so
    no checkout is needed; the stand-ins pass every earlier check and fail only the one under test."""

    def build(self, *, source_hash=V.APRIL.source_hash, payload=V.APRIL.payload_sha256, provenance=V.APRIL.weights_sha256,
              contexts=None, prior=None, rows='0' * 64, table=V.APRIL.table_sha256):
        from pokezero import generator_weights, set_posterior_tables, v5_contract
        from pokezero.generator_weights import SpeciesWeights
        from pokezero.randbat import Gen3RandbatSource, Gen3RandbatSpeciesUniverse, Gen3RandbatVariant, RandbatSourceMetadata
        variant = Gen3RandbatVariant('venusaur-1-variant-1', 'venusaur-1', 'Venusaur', 'Staller', 81,
                                     ('leechseed', 'sludgebomb'), 'Overgrow', 'Leftovers')
        metadata = RandbatSourceMetadata('gen3randombattle', 3, None, None, None, source_hash)
        source = Gen3RandbatSource(metadata=metadata,   # a one-species stand-in of the exact types
                                   universes={'venusaur': Gen3RandbatSpeciesUniverse('Venusaur', 81, (variant,))})
        species = MappingProxyType({'venusaur': SpeciesWeights(1, ('venusaur-1-variant-1',), ((1,),) * 16)})
        patches = [mock.patch.object(V, '_fresh_port_source', lambda *a, **k: source),
                   mock.patch.object(V, 'source_payload_sha256', lambda s: payload),
                   mock.patch.object(generator_weights, 'load_generator_weights',
                                     lambda s: NS(provenance=provenance, species=species)),
                   mock.patch.object(v5_contract, 'source_variant_census', lambda s: {'source_rows_sha256': rows}),
                   mock.patch.object(V, '_weights_commitment', lambda w: table)]   # the stand-in table's commitment
        if contexts is not None:
            patches.append(mock.patch.object(set_posterior_tables, 'load_p1_contexts', lambda: contexts))
        patches.append(mock.patch.object(set_posterior_tables, 'k1_prior', prior or (lambda *a, **k: {'venusaur': (Fraction(1),)})))
        for patch in patches:
            patch.start()
            self.addCleanup(patch.stop)
        return V.build_set_list('f76228a1', showdown_root='/nonexistent')

    def refused(self, message, **kw):
        with self.assertRaises(Exception) as caught:
            self.build(**kw)
        self.assertIn(message, str(caught.exception))

    def test_a_port_source_of_another_hash_refuses(self):
        self.refused("the port source is not the version's", source_hash='0' * 16)

    def test_a_port_source_of_other_contents_refuses(self):
        self.refused("the port source's contents (species universes or dex metadata) are not the version's", payload='0' * 64)

    def test_a_weight_table_of_another_hash_refuses(self):
        self.refused("the weight table is not the version's", provenance='0' * 64)

    def test_team_context_counts_of_another_hash_refuse(self):
        self.refused("the team-context counts are not the version's", contexts={'counts': {}})

    def test_a_prior_that_does_not_reproduce_its_hash_refuses(self):
        def prior(*a, **k):
            raise ValueError('the K1 prior does not reproduce its frozen hash')
        self.refused("the prior is not the version's", prior=prior)

    def test_a_row_census_of_another_hash_refuses(self):
        self.refused("the row census is not the version's")

    def test_a_weight_table_of_other_contents_refuses(self):
        self.refused("set list weights: the stored table is not the version's (table_sha256)", table='0' * 63 + '1')


class EnumerationTests(unittest.TestCase):
    """The December head built from its recorded enumeration (tests/fixtures/set_versions/enumeration-24c80eef.json)."""

    @classmethod
    def setUpClass(cls):
        cls.payload = V.load_enumeration(FIXTURE)
        cls.raw = fixture()   # plain JSON, not through the loader
        cls.contexts = december_contexts()
        try:
            cls.built = V.author_set_list(DECEMBER_ENTRY, enumeration=FIXTURE, contexts=cls.contexts)
        except V.SetVersionError as error:
            cls.built, cls.refusal = None, str(error)

    def setUp(self):
        if self.built is None:
            self.fail(f'the recorded December version was refused: {self.refusal}')

    def test_the_fixture_is_the_december_generator(self):
        pin = ST.search_table_pin('sets-24c80eef')
        self.assertEqual(self.payload['showdown_commit'], DECEMBER_COMMIT)
        self.assertEqual(self.payload['showdown_commit'], pin.showdown_commit)
        self.assertEqual(self.payload['executed_sha256'], DECEMBER_EXECUTED)
        self.assertEqual(self.payload['executed_sha256'], pin.executed_sha256)
        self.assertEqual(self.payload['sets_sha256'], DECEMBER_SETS_SHA256)
        self.assertEqual(self.payload['sets_sha256'], pin.sets_sha256)
        self.assertEqual(self.payload['compiler_sha256'], COMPILER_SHA256)
        self.assertEqual(self.payload['compiler_sha256'],
                         hashlib.sha256((REPO / 'scripts' / 'gen3_generator_weights.cjs').read_bytes()).hexdigest())
        self.assertEqual(self.payload['recorder_sha256'],
                         hashlib.sha256((REPO / 'scripts' / 'set_versions_enumerate.cjs').read_bytes()).hexdigest())

    def test_the_candidate_entry_is_authored_from_the_files(self):
        self.assertEqual(V.author_enumeration_version(2, '24c80eef', FIXTURE, self.contexts), DECEMBER_ENTRY)

    def test_the_table_literals_are_the_pinned_files_commitments(self):
        """The registered table commitments are literals. Recomputed here from the plain files, without the module, they
        equal the literals; and admission from the file (author_enumeration_version, the second route) gives the same December
        commitment. The fixture's own self-hash is unchanged."""
        self.assertEqual(oracle_table_sha256(december_table_rows(fixture())), DECEMBER_TABLE_SHA256)
        self.assertEqual(oracle_table_sha256(april_table_rows()), APRIL_TABLE_SHA256)
        self.assertEqual(V.author_enumeration_version(2, '24c80eef', FIXTURE, self.contexts).table_sha256, DECEMBER_TABLE_SHA256)
        self.assertEqual(V.APRIL.table_sha256, APRIL_TABLE_SHA256)
        self.assertEqual(fixture()['sha256'], DECEMBER_ENUMERATION_SHA256)

    def test_every_generated_set_is_listed_with_prior_weight_above_zero(self):
        built = self.built
        # Listed: every set the file records as generated, in any context, and nothing else.
        for name, row in self.payload['species'].items():
            generated = [i for i in range(len(row['sets'])) if any(w[i] != '0' for w in row['rows'])]
            keys = [oracle_set_key(name, *s) for s in row['sets']]
            self.assertEqual([keys[i] for i in generated], [s.key for s in built.sets[name]])
        # Prior weight above zero for every listed set, and a probability per species.
        zero = [(name, s.key) for name, rows in built.sets.items() for s, p in zip(rows, built.prior[name]) if not p > 0]
        self.assertEqual(zero, [])
        for name, row in built.prior.items():
            self.assertEqual(len(row), len(built.sets[name]))
            self.assertEqual(sum(row), 1)
        # Oracle 1: the earlier census of the real generator (a separate tool).
        census = built.candidate_census()
        counts = dict(census['species_variants'])
        self.assertEqual(census['variant_rows'], DECEMBER_SETS)
        self.assertEqual((census['maximum'], census['maximum_species']), DECEMBER_MAXIMUM)
        self.assertEqual(census['species'], 220)
        self.assertEqual(hashlib.sha256(json.dumps(counts, sort_keys=True, separators=(',', ':')).encode()).hexdigest(),
                         DECEMBER_SETS_PER_SPECIES_SHA256)

    def test_each_weight_vector_is_the_fixtures_indexed_row_under_its_set_key(self):
        """Set identity, per returned column: each SpeciesWeights.variant_ids entry is its listed set's key and the fixture's
        set at that position (key written out here), and each context's weight vector is the fixture's indexed context row,
        column for column."""
        compared = 0
        self.assertEqual(list(self.built.weights), list(self.raw['species']))
        self.assertEqual(list(self.built.sets), list(self.raw['species']))
        for name, row in self.raw['species'].items():
            mine, listed = self.built.weights[name], self.built.sets[name]
            keys = [oracle_set_key(name, *s) for s in row['sets']]
            self.assertEqual(list(mine.variant_ids), keys, name)
            self.assertEqual([s.key for s in listed], keys, name)
            self.assertEqual([[s.species, s.level, list(s.moves), s.ability, s.item] for s in listed],
                             [[name, *s] for s in row['sets']], name)
            self.assertEqual(mine.denominator, int(row['denominator']), name)
            self.assertEqual(len(mine.contexts), 16, name)
            for c in range(16):
                self.assertEqual(list(mine.contexts[c]), [int(w) for w in row['rows'][row['contexts'][c]]], (name, c))
                compared += 1
        self.assertEqual(compared, 220 * 16)

    def test_the_prior_is_recomputed_independently_set_by_set(self):
        """The returned prior equals the prior recipe written out here over the plain fixture, set by set in list order,
        and its canonical hash, computed here, is the recorded one."""
        expected = oracle_prior(self.raw, self.contexts)
        self.assertEqual(list(self.built.prior), list(expected))
        for name, row in expected.items():
            self.assertEqual(list(self.built.prior[name]), row, name)
            keys = [oracle_set_key(name, *s) for s in self.raw['species'][name]['sets']]
            self.assertEqual(dict(zip((s.key for s in self.built.sets[name]), self.built.prior[name])), dict(zip(keys, row)), name)
            self.assertEqual(sum(row), 1, name)
        self.assertEqual(sum(len(row) for row in expected.values()), DECEMBER_SETS)
        self.assertEqual(oracle_prior_sha256(expected), DECEMBER_PRIOR_SHA256)
        self.assertEqual(oracle_prior_sha256(self.built.prior), DECEMBER_PRIOR_SHA256)

    def test_a_caller_owned_count_changed_after_a_build_does_not_change_the_record(self):
        contexts = december_contexts()
        built = V.author_set_list(DECEMBER_ENTRY, enumeration=FIXTURE, contexts=contexts)
        before = thaw(built.contexts)
        self.assertEqual(before, december_contexts())
        self.assertEqual(V.contexts_sha256(before), DECEMBER_ENTRY.contexts_sha256)
        first = next(iter(contexts['counts']))
        contexts['counts'][first][0] += 1
        contexts['seeds'].append('changed')
        contexts['teams'] += 1
        self.assertEqual(thaw(built.contexts), before)
        self.assertEqual(V.contexts_sha256(thaw(built.contexts)), DECEMBER_ENTRY.contexts_sha256)
        with self.assertRaises(TypeError):
            built.contexts['counts'][first][0] = 0
        with self.assertRaises(TypeError):
            built.contexts['counts'][first] = [0] * 16

    def test_weights_and_prior_match_the_december_pins_committed_table(self):
        """Oracle 2, value multisets only (no checkout needed): the December search-table pin's weight table (rule-port
        variant order, written by another script) has, per species and context, the listed sets' nonzero weights, and its
        K1 prior (hash-checked against the pin) the listed sets' prior values. Set identity is checked by
        DecemberPortOracleTests."""
        from pokezero.generator_weights import SpeciesWeights
        from pokezero.set_posterior_tables import k1_prior
        from types import SimpleNamespace
        pin = ST.search_table_pin('sets-24c80eef')
        table = ST.pack_payload('sets-24c80eef', 'generator_weights')['species']
        port = {k: SpeciesWeights(int(r['denominator']), tuple(r['variant_ids']),
                                  tuple(tuple(int(w) for w in r['contexts'][str(c)]) for c in range(16)))
                for k, r in table.items()}
        port_prior = k1_prior(SimpleNamespace(universes=dict.fromkeys(port)), table=SimpleNamespace(species=port),
                              contexts=self.contexts, expected_sha256=pin.k1_prior_sha256)
        self.assertEqual(set(port), set(self.built.weights))
        compared = 0
        for name, mine in self.built.weights.items():
            theirs = port[name]
            live = [i for i in range(len(theirs.variant_ids)) if any(c[i] for c in theirs.contexts)]
            self.assertEqual(len(live), len(mine.variant_ids), name)
            for c in range(16):
                self.assertEqual(sorted(Fraction(w, mine.denominator) for w in mine.contexts[c] if w),
                                 sorted(Fraction(theirs.contexts[c][i], theirs.denominator) for i in live
                                        if theirs.contexts[c][i]), (name, c))
                compared += 1
            self.assertEqual(sorted(self.built.prior[name]), sorted(port_prior[name][i] for i in live), name)
            self.assertEqual(sum(1 for p in port_prior[name] if p), len(mine.variant_ids), name)
        self.assertEqual(compared, 220 * 16)


class EnumerationRefusalTests(unittest.TestCase):
    """Each guard refuses with its own message (assertRaises, then the message), so a removed guard fails by assertion."""

    @classmethod
    def setUpClass(cls):
        cls.base = fixture()
        cls.contexts = december_contexts()

    def refused(self, message, payload=None, *, version=None, contexts=None):
        payload = self.base if payload is None else payload
        with self.assertRaises(Exception) as caught:
            V.author_set_list(version or DECEMBER_ENTRY, enumeration=payload,
                              contexts=self.contexts if contexts is None else contexts)
        self.assertIn(message, str(caught.exception))

    def edited(self, edit, *, hashed=True):
        payload = copy.deepcopy(self.base)
        edit(payload)
        return rehash(payload) if hashed else payload

    def species_with(self, predicate):
        return next(name for name, row in self.base['species'].items() if predicate(row))

    def test_a_changed_file_refuses(self):
        name = self.species_with(lambda row: len(row['sets']) > 1)
        def edit(p):
            p['species'][name]['denominator'] = str(int(p['species'][name]['denominator']) * 2)
        self.refused('hash mismatch', self.edited(edit, hashed=False))

    def test_a_listed_set_that_is_never_generated_refuses(self):
        name = self.species_with(lambda row: len(row['rows']) == 1 and len(row['sets']) > 1)
        def edit(p):
            row = p['species'][name]
            weights = [int(w) for w in row['rows'][0]]
            weights[0], weights[1] = 0, weights[0] + weights[1]
            row['rows'][0] = [str(w) for w in weights]
        self.refused('a listed set is never generated', self.edited(edit))

    def test_sets_out_of_set_key_order_refuse(self):
        name = self.species_with(lambda row: len(row['sets']) > 1)
        def edit(p):
            row = p['species'][name]
            row['sets'] = row['sets'][::-1]
            row['rows'] = [w[::-1] for w in row['rows']]
        self.refused('set-key order', self.edited(edit))

    def test_duplicate_sets_refuse(self):
        """A set listed twice, its weight split between the two copies (sorted order kept, every row still sums)."""
        name = self.species_with(lambda row: any(int(w) for w in row['rows'][0]))
        def edit(p):
            row = p['species'][name]
            i = next(i for i, w in enumerate(row['rows'][0]) if int(w))
            row['sets'].insert(i + 1, copy.deepcopy(row['sets'][i]))
            row['denominator'] = str(2 * int(row['denominator']))
            row['rows'] = [[str(2 * int(w)) for w in r[:i]] + [r[i], r[i]] + [str(2 * int(w)) for w in r[i + 1:]]
                           for r in row['rows']]
        self.refused(f'{name}: sets are distinct', self.edited(edit))

    def test_duplicate_weight_rows_refuse(self):
        """The same weight row recorded twice, with one context pointing at the copy (every row still used)."""
        name = self.species_with(lambda row: row['contexts'].count(row['contexts'][0]) > 1)
        def edit(p):
            row = p['species'][name]
            row['rows'].append(list(row['rows'][row['contexts'][0]]))
            row['contexts'][0] = len(row['rows']) - 1
        self.refused(f'{name}: weight rows are distinct', self.edited(edit))

    def test_a_malformed_commit_refuses(self):
        for commit in ('24c80eef', DECEMBER_COMMIT.upper(), DECEMBER_COMMIT + '0', 7):
            with self.subTest(commit=commit):
                self.refused('enumeration: commit', self.edited(lambda p: p.__setitem__('showdown_commit', commit)))

    def test_each_shape_guard_refuses_with_its_own_message(self):
        """One case per remaining shape guard of validate_enumeration, each with its own message."""
        name = self.species_with(lambda row: len(row['sets']) > 1 and len(row['sets'][0][1]) > 1)
        def at(edit):
            return lambda p: edit(p['species'][name])
        def unsorted_moves(row):
            row['sets'][0][1] = row['sets'][0][1][::-1]
        cases = (
            (lambda p: p.pop('complete'), 'enumeration: fields'),
            (lambda p: p.__setitem__('schema', 'other'), 'enumeration: schema'),
            (lambda p: p.__setitem__('complete', False), 'enumeration: schema'),
            (lambda p: p.__setitem__('executed_sha256', 'A' * 64), 'enumeration: executed_sha256'),
            (lambda p: p.__setitem__('sets_sha256', 'a' * 63), 'enumeration: sets_sha256'),
            (lambda p: p.__setitem__('compiler_sha256', None), 'enumeration: compiler_sha256'),
            (lambda p: p.__setitem__('recorder_sha256', ''), 'enumeration: recorder_sha256'),
            (lambda p: p.__setitem__('species', {}), 'enumeration: species'),
            (lambda p: p['species'].__setitem__('Bad-Key', p['species'].pop(name)), 'enumeration: Bad-Key: species key'),
            (at(lambda row: row.pop('contexts')), f'enumeration: {name}: fields'),
            (at(lambda row: row['sets'].__setitem__(0, row['sets'][0][:3])), f'{name}: set shape'),
            (at(lambda row: row['sets'][0].__setitem__(0, 101)), f'{name}: level'),
            (at(unsorted_moves), f'{name}: moves'),
            (at(lambda row: row['sets'][0].__setitem__(2, 'Bad Ability')), f'{name}: ability'),
            (at(lambda row: row['sets'][0].__setitem__(3, 'Bad Item')), f'{name}: item'),
            (at(lambda row: row.__setitem__('denominator', '0')), f'{name}: denominator'),
            (at(lambda row: row.__setitem__('denominator', 12)), f'{name}: denominator'),
            (at(lambda row: row.__setitem__('rows', [])), f'{name}: weight rows'),
        )
        for edit, message in cases:
            with self.subTest(message=message):
                self.refused(message, self.edited(edit))

    def test_json_values_of_another_exact_type_refuse(self):
        """Exact primitive types at the JSON boundary, at every depth, before any equality: true does not stand for 1,
        1.0 does not stand for 1, and a number does not stand for a decimal string (each file edit keeps its self-hash
        recomputed, so only the type check can refuse it). Two negative cases per place."""
        name = self.species_with(lambda row: len(row['sets']) > 1)
        def at(edit):
            return lambda p: edit(p['species'][name])
        def first_weight(value):
            def edit(row):
                row['rows'][0][0] = value
            return edit
        file_cases = (
            (at(lambda row: row['sets'][0].__setitem__(0, True)), f'{name}: level'),
            (at(lambda row: row['sets'][0].__setitem__(0, float(row['sets'][0][0]))), f'{name}: level'),
            (at(lambda row: row['contexts'].__setitem__(row['contexts'].index(1) if 1 in row['contexts'] else 0,
                                                         True if 1 in row['contexts'] else False)), f'{name}: context rows'),
            (at(lambda row: row['contexts'].__setitem__(0, float(row['contexts'][0]))), f'{name}: context rows'),
            (at(lambda row: row.__setitem__('denominator', int(row['denominator']))), f'{name}: denominator'),
            (at(lambda row: row.__setitem__('denominator', float(row['denominator']))), f'{name}: denominator'),
            (at(first_weight(1)), f'{name}: weight row'),
            (at(first_weight(True)), f'{name}: weight row'),
            (lambda p: p.__setitem__('complete', 1), 'enumeration: schema'),
            (lambda p: p.__setitem__('complete', 1.0), 'enumeration: schema'),
            (lambda p: p['species'].__setitem__(1, p['species'].pop(name)), 'enumeration: 1: species key'),
            (lambda p: p['species'].__setitem__(True, p['species'].pop(name)), 'enumeration: True: species key'),
        )
        for edit, message in file_cases:
            with self.subTest(message=message):
                self.refused(message, self.edited(edit))
        counted = next(iter(self.contexts['counts']))
        def counts(edit):
            changed = copy.deepcopy(self.contexts)
            edit(changed)
            return changed
        context_cases = (
            (counts(lambda c: c['counts'][counted].__setitem__(0, bool(c['counts'][counted][0]))), f'team-context counts: {counted} counts'),
            (counts(lambda c: c['counts'][counted].__setitem__(0, float(c['counts'][counted][0]))), f'team-context counts: {counted} counts'),
            (counts(lambda c: c.__setitem__('contexts', 16.0)), 'team-context counts: schema'),
            (counts(lambda c: c.__setitem__('contexts', True)), 'team-context counts: schema'),
            (counts(lambda c: c.__setitem__('teams', float(c['teams']))), 'team-context counts: totals'),
            (counts(lambda c: c.__setitem__('sets', float(c['sets']))), 'team-context counts: totals'),
        )
        for contexts, message in context_cases:
            with self.subTest(message=message):
                self.refused(message, contexts=contexts)

    def test_a_strictly_unparseable_file_refuses(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'enumeration.json'
            path.write_text('{"schema": 1, "schema": 2}')
            with self.assertRaises(Exception) as caught:
                V.load_enumeration(path)
            self.assertIn('duplicate', str(caught.exception))

    def test_team_context_counts_with_their_sha256_refuse(self):
        self.refused('a payload without its sha256', contexts=dict(self.contexts, sha256='0' * 64))

    def test_more_than_64_sets_refuse(self):
        name = self.species_with(lambda row: len(row['rows']) == 1)
        def edit(p):
            row = p['species'][name]
            level, moves, ability, item = row['sets'][0]
            extra = [[level, moves, ability, f'item{i:03d}'] for i in range(65)]
            row['sets'] = sorted(row['sets'] + extra, key=lambda s: oracle_set_key(name, *s))
            row['rows'] = [['1'] * len(row['sets'])]
            row['denominator'] = str(len(row['sets']))
        self.refused('1..64 sets', self.edited(edit))

    def test_a_weight_row_off_its_denominator_refuses(self):
        name = self.species_with(lambda row: len(row['sets']) > 1)
        def edit(p):
            p['species'][name]['rows'][0][0] = str(int(p['species'][name]['rows'][0][0]) + 1)
        self.refused('weight row', self.edited(edit))

    def test_context_rows_must_cover_16_contexts_and_every_row(self):
        name = self.species_with(lambda row: len(row['rows']) > 1)
        self.refused('context rows', self.edited(lambda p: p['species'][name].__setitem__('contexts', [0] * 16)))
        self.refused('context rows', self.edited(lambda p: p['species'][name]['contexts'].pop()))

    def test_a_file_of_another_build_refuses(self):
        version = replaced(DECEMBER_ENTRY, executed_sha256='1' * 64)
        self.refused('recorded from another generator build', version=version)
        version = replaced(DECEMBER_ENTRY, source_hash='2' * 64, weights_sha256='2' * 64, payload_sha256='2' * 64)
        self.refused('the enumeration file is not the version', version=version)

    def test_team_context_counts_of_another_build_refuse(self):
        from pokezero.set_posterior_tables import load_p1_contexts
        self.refused('team-context counts: bound to another generator build', contexts=load_p1_contexts())
        changed = copy.deepcopy(self.contexts)
        first = next(iter(changed['counts']))
        changed['counts'][first][0] += 1
        self.refused("team-context counts: not the version's", contexts=changed)

    def test_counts_must_cover_exactly_the_context_dependent_species(self):
        changed = copy.deepcopy(self.contexts)
        changed['counts'].pop(next(iter(changed['counts'])))
        version = replaced(DECEMBER_ENTRY, contexts_sha256=V.contexts_sha256(changed))
        self.refused('cover exactly the context-dependent species', version=version, contexts=changed)

    def test_a_recorded_prior_or_census_that_differs_refuses(self):
        self.refused("the prior is not the version's", version=replaced(DECEMBER_ENTRY, prior_sha256='3' * 64))
        self.refused("the row census is not the version's", version=replaced(DECEMBER_ENTRY, rows_sha256='4' * 64))

    def test_a_generated_set_without_prior_weight_refuses(self):
        """Counts that never sample the only contexts generating a set would give it prior 0: refused."""
        found = None
        for name in self.contexts['counts']:
            row = self.base['species'][name]
            rows = [row['rows'][c] for c in row['contexts']]
            for i in range(len(row['sets'])):
                live = [c for c in range(16) if rows[c][i] != '0']
                if len(live) < 16 and sum(self.contexts['counts'][name][c] for c in range(16) if c not in live) > 0:
                    found = (name, live)
                    break
            if found:
                break
        self.assertIsNotNone(found, 'no context-dependent set in the fixture')
        name, live = found
        changed = copy.deepcopy(self.contexts)
        changed['counts'][name] = [0 if c in live else n for c, n in enumerate(changed['counts'][name])]
        version = V.author_enumeration_version(2, '24c80eef', self.base, changed)
        self.refused('a generated set has no prior weight', version=version, contexts=changed)


class AuthoringTests(unittest.TestCase):
    """author_enumeration_version: what authoring an entry from the files can and cannot catch."""

    @classmethod
    def setUpClass(cls):
        cls.base = fixture()
        cls.contexts = december_contexts()

    def edited(self, edit):
        payload = copy.deepcopy(self.base)
        edit(payload)
        return rehash(payload)

    def free_species(self, predicate=lambda row: True):
        """A species whose prior does not depend on the team context (it has no sampled counts)."""
        return next(name for name, row in self.base['species'].items()
                    if name not in self.contexts['counts'] and len(row['rows']) == 1 and predicate(row))

    def test_authoring_refuses_what_the_files_show(self):
        from pokezero.set_posterior_tables import load_p1_contexts
        name = self.free_species(lambda row: len(row['sets']) > 1)
        dependent = next(iter(self.contexts['counts']))
        def off(p):
            p['species'][name]['rows'][0][0] = str(int(p['species'][name]['rows'][0][0]) + 1)
        changed = copy.deepcopy(self.base)
        changed['species'][name]['denominator'] = '7'
        fewer = copy.deepcopy(self.contexts)
        fewer['counts'].pop(dependent)
        extra = copy.deepcopy(self.contexts)
        extra['counts'][name] = [1] * 16
        cases = (
            (changed, self.contexts, 'hash mismatch'),
            (self.edited(off), self.contexts, f'{name}: weight row'),
            (self.edited(lambda p: p['species'][name]['sets'].reverse()), self.contexts, f'{name}: sets are in set-key order'),
            (self.base, load_p1_contexts(), 'team-context counts: bound to another generator build'),
            (self.base, fewer, 'cover exactly the context-dependent species'),
            (self.base, extra, 'cover exactly the context-dependent species'),
        )
        for payload, contexts, message in cases:
            with self.subTest(message=message):
                with self.assertRaises(Exception) as caught:
                    V.author_enumeration_version(2, '24c80eef', payload, contexts)
                self.assertIn(message, str(caught.exception))

    def test_authoring_cannot_see_what_is_missing_but_the_pinned_entry_refuses_it(self):
        """A removed species, the species in reverse order, and a removed set with the denominator repaired are each a
        well-formed file: author_enumeration_version authors an entry for each, and that entry builds. The pinned December entry
        refuses each one. Completeness of a newly authored file needs an independent census or re-execution."""
        gone = self.free_species()
        name = self.free_species(lambda row: sum(1 for w in row['rows'][0] if int(w)) > 1)
        def remove_species(p):
            p['species'].pop(gone)
        def reverse_species(p):
            p['species'] = dict(reversed(list(p['species'].items())))
        def remove_set(p):
            row = p['species'][name]
            weight = int(row['rows'][0][0])
            del row['sets'][0]
            row['rows'] = [r[1:] for r in row['rows']]
            row['denominator'] = str(int(row['denominator']) - weight)
        for edit, sets in ((remove_species, DECEMBER_SETS - len(self.base['species'][gone]['sets'])),
                           (reverse_species, DECEMBER_SETS), (remove_set, DECEMBER_SETS - 1)):
            with self.subTest(edit=edit.__name__):
                payload = self.edited(edit)
                entry = V.author_enumeration_version(2, '24c80eef', payload, self.contexts)
                self.assertNotEqual(entry, DECEMBER_ENTRY)
                built = V.author_set_list(entry, enumeration=payload, contexts=self.contexts)
                self.assertEqual(built.candidate_census()['variant_rows'], sets)
                with self.assertRaises(Exception) as caught:
                    V.author_set_list(DECEMBER_ENTRY, enumeration=payload, contexts=self.contexts)
                self.assertIn("the enumeration file is not the version's", str(caught.exception))


@unittest.skipUnless(DECEMBER_ROOT, 'needs a built Showdown checkout at the December pin (POKEZERO_SEARCH_TABLES_ROOT_24C80EEF)')
class DecemberPortOracleTests(unittest.TestCase):
    """Oracle 2 by set identity: the December search-table pin's committed weight table and K1 prior, over the rule port's
    December variant list (search_tables.world_tables on a built checkout; no set_versions code), matched to the returned
    set list by semantic identity (species, level, sorted moves, ability, item), duplicate port representations summed."""

    @classmethod
    def setUpClass(cls):
        cls.cache = tempfile.TemporaryDirectory()
        cls.contexts = december_contexts()
        try:
            cls.tables = ST.world_tables('sets-24c80eef', DECEMBER_ROOT, cache_dir=cls.cache.name)
            cls.built = V.author_set_list(DECEMBER_ENTRY, enumeration=FIXTURE, contexts=cls.contexts)
        except Exception as error:   # reported by setUp as a failure, not an error
            cls.tables, cls.refusal = None, f'{type(error).__name__}: {error}'

    @classmethod
    def tearDownClass(cls):
        cls.cache.cleanup()

    def setUp(self):
        if self.tables is None:
            self.fail(f'the December oracle could not be built: {self.refusal}')

    def test_weights_and_prior_match_the_december_pin_by_set_identity(self):
        table = ST.pack_payload('sets-24c80eef', 'generator_weights')['species']
        source, port_prior = self.tables.source, self.tables.k1_prior
        self.assertEqual(set(source.universes), set(table))   # the pin's table is keyed alphabetically, the source in dex order
        self.assertEqual(set(source.universes), set(self.built.sets))
        cases = sets = 0
        for key, universe in source.universes.items():
            row = table[key]
            self.assertEqual(row['variant_ids'], [v.variant_id for v in universe.variants], key)
            denominator = int(row['denominator'])
            theirs = [{} for _ in range(16)]
            their_prior = {}
            for j, v in enumerate(universe.variants):
                ident = semantic(key, v.level, v.moves, v.ability, v.item)
                for c in range(16):
                    theirs[c][ident] = theirs[c].get(ident, 0) + Fraction(int(row['contexts'][str(c)][j]), denominator)
                their_prior[ident] = their_prior.get(ident, 0) + port_prior[key][j]
            generated = {ident for ident in theirs[0] if any(theirs[c][ident] for c in range(16))}
            mine_weights = self.built.weights[key]
            listed = [semantic(s.species, s.level, s.moves, s.ability, s.item) for s in self.built.sets[key]]
            declared = [semantic(name, level, moves, ability, item)
                        for name, level, moves, ability, item in map(json.loads, mine_weights.variant_ids)]
            self.assertEqual(declared, listed, key)
            self.assertEqual(len(set(listed)), len(listed), key)
            self.assertEqual(set(listed), generated, key)
            for c in range(16):
                mine = {ident: Fraction(w, mine_weights.denominator) for ident, w in zip(declared, mine_weights.contexts[c])}
                self.assertEqual({k: v for k, v in mine.items() if v}, {k: v for k, v in theirs[c].items() if v}, (key, c))
                cases += 1
            mine_prior = dict(zip(listed, self.built.prior[key]))
            self.assertEqual(mine_prior, {k: v for k, v in their_prior.items() if k in generated}, key)
            self.assertTrue(all(their_prior[k] == 0 for k in their_prior if k not in generated), key)
            sets += len(listed)
        self.assertEqual((cases, sets), (220 * 16, DECEMBER_SETS))


def _today(root, cache):
    """Today's default set source and tables, by the builders every current consumer calls (not set_versions)."""
    from pokezero.generator_weights import load_generator_weights
    from pokezero.randbat import Gen3RandbatSource
    from pokezero.set_posterior_tables import k1_prior, load_p1_contexts
    source = Gen3RandbatSource.from_showdown_root(root, cache_dir=cache, use_cache=False)
    table = load_generator_weights(source)
    return source, table, load_p1_contexts(), k1_prior(source, table=table)


def per_species_tables(source, table, contexts, prior, dex):
    """Every table the default set source feeds, split per species into comparable entries: the source rows, the weight
    table, the context counts, the K1 prior, the K1 class tables (set_posterior_tables.build) and the device belief
    tables (public_belief.compile_source)."""
    import numpy as np
    from gpu_engine import public_belief
    from pokezero import set_posterior_tables as T
    out = {'source': {}, 'weights': {}, 'contexts': {}, 'prior': {}, 'k1_tables': {}, 'belief_pool': {}, 'belief_predicates': {},
           'belief_valid': {}}
    for key, universe in source.universes.items():
        out['source'][key] = [v.to_summary() for v in universe.variants] + [universe.species, universe.level]
        row = table.species[key]
        out['weights'][key] = [row.denominator, list(row.variant_ids)] + [list(c) for c in row.contexts]
        out['contexts'][key] = contexts['counts'].get(key)
        out['prior'][key] = [f'{p.numerator}/{p.denominator}' for p in prior[key]]
    k1 = T.build(source, dex, prior, table=table)
    for key, value in k1['species'].items():
        out['k1_tables'][key] = [value[field] for field in sorted(value)]
    compiled = public_belief.compile_source(source)
    pool, predicates, valid = (np.asarray(compiled.device.pool), np.asarray(compiled.device.predicates),
                               np.asarray(compiled.device.variant_valid))
    for key, index in compiled.species_ids.items():
        out['belief_pool'][key] = pool[index].tolist()
        out['belief_predicates'][key] = predicates[:, index].tolist()
        out['belief_valid'][key] = valid[index].tolist()
    head = dict(source_hash=source.metadata.source_hash, table=table.provenance,
                contexts={k: v for k, v in contexts.items() if k != 'counts'}, k1={k: v for k, v in k1.items() if k != 'species'},
                belief=dict(names=compiled.species_names, predicates=sorted(compiled.predicate_ids.items()),
                            binding=np.asarray(compiled.device.binding).tolist()))
    return out, head


@unittest.skipUnless(ROOT, 'needs a built Showdown checkout at the default pin (POKEZERO_SHOWDOWN_ROOT)')
class DefaultVersionTests(unittest.TestCase):
    """The default version, built through the registry, against today's builders on the same checkout."""

    @classmethod
    def setUpClass(cls):
        from pokezero.dex import load_showdown_dex_cached
        cls.cache = tempfile.TemporaryDirectory()
        cls.today = _today(ROOT, cls.cache.name)
        cls.dex = load_showdown_dex_cached(ROOT)
        try:
            cls.built = port_built()
        except V.SetVersionError as error:
            cls.built, cls.refusal = None, str(error)

    @classmethod
    def tearDownClass(cls):
        cls.cache.cleanup()

    def setUp(self):
        if self.built is None:
            self.fail(f'the default version was refused: {self.refusal}')

    def test_source_hash_row_census_and_prior_are_todays_byte_for_byte(self):
        from pokezero import set_posterior_law as LAW
        from pokezero.v5_contract import PINNED_SOURCE_CENSUS, source_variant_census
        source, table, contexts, prior = self.today
        built = self.built
        self.assertEqual(built.source.metadata.source_hash, source.metadata.source_hash)
        self.assertEqual(built.source.metadata.source_hash, APRIL_SOURCE_HASH)
        census, today = canonical(built.census()), canonical(source_variant_census(source))
        self.assertEqual(census, today)
        self.assertEqual(built.census()['source_rows_sha256'], APRIL_ROWS_SHA256)
        expected = dict(PINNED_SOURCE_CENSUS)
        self.assertEqual(len(built.census()['species_over_capacity']), expected.pop('species_over64'))
        self.assertEqual({k: built.census()[k] for k in expected}, expected)
        self.assertEqual(hashlib.sha256(census).hexdigest(), APRIL_CENSUS_SHA256)
        self.assertEqual(V.prior_bytes(built.prior), V.prior_bytes(prior))
        self.assertEqual(hashlib.sha256(V.prior_bytes(built.prior)).hexdigest(), APRIL_K1_PRIOR_SHA256)
        self.assertEqual(LAW.prior_sha256(built.prior), APRIL_K1_PRIOR_SHA256)

    def test_listed_sets_are_the_port_rows_in_todays_order(self):
        source = self.today[0]
        self.assertEqual(list(self.built.sets), list(source.universes))
        for key, universe in source.universes.items():
            self.assertEqual([s.key for s in self.built.sets[key]],
                             [oracle_set_key(key, v.level, v.moves, v.ability, v.item) for v in universe.variants], key)
        self.assertEqual(sum(len(rows) for rows in self.built.sets.values()), 1682)

    def test_every_table_is_todays_entry_by_entry_for_every_species(self):
        """Leg 1 of byte identity, within one tree: each table today's default path builds, from today's builders and
        from the registry's objects, compared entry by entry for all 220 species."""
        source, table, contexts, prior = self.today
        theirs, their_head = per_species_tables(source, table, contexts, prior, self.dex)
        weights = type(table)(table.provenance, table.source_hash, self.built.weights, table.variant_manifest_sha256)
        mine, my_head = per_species_tables(self.built.source, weights, self.built.contexts, self.built.prior, self.dex)
        self.assertEqual(canonical(my_head), canonical(their_head))
        differing, compared = [], 0
        for name in theirs:
            self.assertEqual(list(mine[name]), list(theirs[name]), name)
            self.assertEqual(len(theirs[name]), 220, name)
            for key in theirs[name]:
                compared += 1
                if canonical(mine[name][key]) != canonical(theirs[name][key]):
                    differing.append((name, key))
        self.assertEqual(differing, [])
        self.assertEqual(compared, 8 * 220)

    def test_the_entry_binds_the_fresh_sources_whole_payload(self):
        """Today's builder, loading fresh without any cache, gives the payload the entry records; so does the build."""
        self.assertEqual(V.source_payload_sha256(self.today[0]), V.APRIL.payload_sha256)
        self.assertEqual(V.source_payload_sha256(self.built.source), V.APRIL.payload_sha256)
        self.assertEqual((len(self.built.source.move_metadata), len(self.built.source.species_metadata)), (938, 1516))

    def test_a_port_list_whose_rows_are_not_the_sources_is_refused(self):
        """A port list's rows are exactly its source's variants, in order: the same rows of one species in another order
        keep the census, the weights' column count and the prior, and are refused by this check alone."""
        built = self.built
        name = next(k for k, rows in built.sets.items() if len(set(rows)) > 1)
        swapped = MappingProxyType({**built.sets, name: tuple(reversed(built.sets[name]))})
        with self.assertRaises(Exception) as caught:
            check_registered(built._replace(sets=swapped))
        self.assertIn("set list sets: not exactly the source's species and rows, in order", str(caught.exception))
        self.assertIs(check_registered(built), built)

    def test_a_port_list_holding_another_entry_is_refused(self):
        """A port list's entry must be the registry's own and the default entry constructed anew: the same list under a
        renamed entry is refused as not registered; under another entry the registry holds, by the default-entry check."""
        with self.assertRaises(Exception) as caught:
            check_registered(self.built._replace(version=V.APRIL._replace(name='renamed')))
        self.assertIn("set version 'renamed' is not a registered entry", str(caught.exception))
        other = unregistered(V.APRIL, index=2, name='other', showdown_commit=OTHER_COMMIT, executed_sha256='1' * 64)
        with self.assertRaises(Exception) as caught:
            with_registry((V.APRIL, other), lambda: check_registered(self.built._replace(version=other)))
        self.assertIn('set list version: a port list holds only the default entry', str(caught.exception))

    def test_a_port_list_repacked_as_a_candidate_is_refused(self):
        """April's legitimate port list repacked as a candidate (its entry's fields as a CandidateVersion) passes every
        check but one: a candidate set list is authored from an enumeration file. That check refuses it, and so does
        each candidate taker."""
        built = self.built
        repacked = V.CandidateSetList(*built)._replace(version=V.CandidateVersion(*built.version))
        for call in (lambda: check_candidate(repacked), repacked.candidate_census, lambda: hash(repacked),
                     lambda: repacked == repacked):
            with self.subTest(call=call):
                with self.assertRaises(Exception) as caught:
                    call()
                self.assertIs(type(caught.exception), V.SetVersionError, repr(caught.exception))
                self.assertIn('a candidate set list is authored from an enumeration file', str(caught.exception))

    def test_a_malformed_port_source_refuses_with_the_named_error(self):
        """A port list's source is checked (its shape, then its whole payload) before any species or variant of it is
        read: a source with a species missing, or with a universe of None, refuses with SetVersionError, not KeyError or
        AttributeError."""
        built = self.built
        universes = built.source.universes
        first = next(iter(universes))
        cases = ((dataclasses.replace(built.source, universes={k: v for k, v in universes.items() if k != first}),
                  "set list source: its contents are not the version's (payload_sha256)"),
                 (dataclasses.replace(built.source, universes={**universes, first: None}), 'set list source: a malformed source'),
                 (dataclasses.replace(built.source, universes=MappingProxyType(dict(universes))), 'set list source: a malformed source'),
                 (dataclasses.replace(built.source, metadata=NS(**vars(built.source.metadata))), 'set list source: a malformed source'))
        for source, message in cases:
            with self.subTest(message=message):
                with self.assertRaises(Exception) as caught:
                    check_registered(built._replace(source=source))
                self.assertIs(type(caught.exception), V.SetVersionError, repr(caught.exception))
                self.assertIn(message, str(caught.exception))

    def test_a_port_list_whose_source_changed_after_the_build_is_refused(self):
        """A port list's source is held to the entry's payload_sha256 on every check: the same source with one move's
        metadata changed keeps the rows, the census and the prior, and is refused by that check alone."""
        built = self.built
        moves = dict(built.source.move_metadata)
        first = next(iter(moves))
        moves[first] = dict(moves[first], basePower=1)
        changed = dataclasses.replace(built.source, move_metadata=moves)
        with self.assertRaises(Exception) as caught:
            check_registered(built._replace(source=changed))
        self.assertIn("set list source: its contents are not the version's (payload_sha256)", str(caught.exception))

    def test_the_records_counts_are_a_frozen_copy(self):
        """The port's record keeps a deep read-only copy of the counts it read: changing that object afterwards changes
        nothing in the record."""
        from pokezero import set_posterior_tables as T
        read, real = [], T.load_p1_contexts
        def spy():
            read.append(real())
            return read[-1]
        with mock.patch.object(T, 'load_p1_contexts', spy):
            built = V.build_set_list('f76228a1', showdown_root=ROOT)
        self.assertEqual(len(read), 1)
        before = thaw(built.contexts)
        self.assertEqual(before, real())
        first = next(iter(read[0]['counts']))
        read[0]['counts'][first][0] += 1
        read[0]['seeds'].append('changed')
        self.assertEqual(thaw(built.contexts), before)
        self.assertEqual(V.contexts_sha256(thaw(built.contexts)), V.APRIL.contexts_sha256)
        with self.assertRaises(TypeError):
            built.contexts['counts'][first][0] = 0


def small_source(**changes):
    """A two-species randbat source written out here, for the payload binding tests."""
    from pokezero.randbat import Gen3RandbatSource, Gen3RandbatSpeciesUniverse, Gen3RandbatVariant, RandbatSourceMetadata
    def variant(species, n, moves):
        return Gen3RandbatVariant(variant_id=f'{species.lower()}-1-variant-{n}', source_set_id=f'{species.lower()}-1',
                                  species=species, role='Staller', level=changes.get('variant_level', 81), moves=moves,
                                  ability='Overgrow', item='Leftovers')
    universes = {'venusaur': Gen3RandbatSpeciesUniverse('Venusaur', changes.get('level', 81),
                                                        (variant('Venusaur', 1, changes.get('moves', ('leechseed', 'sludgebomb'))),)),
                 'milotic': Gen3RandbatSpeciesUniverse('Milotic', 77, (variant('Milotic', 1, ('surf', 'recover')),))}
    if changes.get('reorder'):
        universes = dict(reversed(list(universes.items())))
    metadata = RandbatSourceMetadata(format_id='gen3randombattle', generation=3, showdown_root=changes.get('root', '/a'),
                                     sets_path=changes.get('root', '/a') + '/sets.json', generator_path='teams.js',
                                     source_hash=changes.get('source_hash', 'f5a5265143d423af'))
    moves = {'surf': {'type': 'Water', 'basePower': changes.get('surf_power', 95)}, 'recover': {'type': 'Normal', 'basePower': 0}}
    species = {'milotic': {'types': ['Water'], 'baseStats': {'hp': changes.get('hp', 95), 'atk': 60}},
               'venusaur': {'types': ['Grass', 'Poison'], 'baseStats': {'hp': 80, 'atk': 82}}}
    return Gen3RandbatSource(metadata, universes, move_metadata=moves, species_metadata=species)


class SourcePayloadTests(unittest.TestCase):
    """``payload_sha256`` binds everything a port source returns: one field changed in a small source changes the hash;
    only where the checkout lies does not."""

    def assertBound(self, **change):
        self.assertNotEqual(V.source_payload_sha256(small_source(**change)), V.source_payload_sha256(small_source()), change)

    def test_move_metadata_is_bound(self):
        self.assertBound(surf_power=96)

    def test_species_base_stats_are_bound(self):
        self.assertBound(hp=96)

    def test_the_universe_level_is_bound(self):
        self.assertBound(level=80)

    def test_variants_species_order_and_source_hash_are_bound(self):
        for change in (dict(moves=('leechseed', 'sleeppowder')), dict(variant_level=80), dict(reorder=True),
                       dict(source_hash='0' * 16)):
            with self.subTest(change=change):
                self.assertBound(**change)

    def test_a_value_of_another_type_in_a_source_is_refused(self):
        """Types are matched exactly: a list whose type compares equal to every type, or a non-str key, is refused."""
        source = small_source()
        for label, moves in (('a LooksLikeTuple', {**source.move_metadata, 'surf': LooksLikeTuple([1])}),
                             ('a non-str key', {**source.move_metadata, 1: {'type': 'Normal'}})):
            with self.subTest(label):
                with self.assertRaises(Exception) as caught:
                    V.source_payload_sha256(dataclasses.replace(source, move_metadata=moves))
                self.assertIs(type(caught.exception), V.SetVersionError)
                self.assertIn('a port source holds', str(caught.exception))

    def test_where_the_checkout_lies_is_not_bound(self):
        self.assertEqual(V.source_payload_sha256(small_source(root='/b')), V.source_payload_sha256(small_source()))


_WARM_CACHE_PROBE = r"""
import json, sys
from pokezero import search_tables as ST
from pokezero import set_versions as V
root, mode = sys.argv[1], sys.argv[2]
def probe(source):
    first = next(iter(source.universes.values()))
    milotic = source.species_metadata.get('milotic', {}).get('baseStats', {})
    return dict(moves=len(source.move_metadata), milotic_base_stats=sum(milotic.values()),
                levels=sorted({u.level for u in source.universes.values()}), first_level=first.level,
                source_hash=source.metadata.source_hash)
out = {}
if mode == 'warm':
    out['fresh'] = probe(ST.load_source(ST.DEFAULT_SEARCH_TABLES, root))   # writes the default cache under HOME
else:
    out['cached'] = probe(ST.load_source(ST.DEFAULT_SEARCH_TABLES, root))   # reads it
    try:
        built = V.build_set_list('f76228a1', showdown_root=root)
        out['built'] = probe(built.source)
        out['built_payload'] = V.source_payload_sha256(built.source)
    except Exception as error:
        out['refused'] = f'{type(error).__name__}: {error}'
print(json.dumps(out))
"""


@unittest.skipUnless(ROOT, 'needs a built Showdown checkout at the default pin (POKEZERO_SHOWDOWN_ROOT)')
class WarmCacheTests(unittest.TestCase):
    """The default version never trusts the on-disk source cache. A cache is written by a load in one interpreter, then
    corrupted with its embedded hash unchanged; a fresh interpreter whose loader reads that cache builds the default
    version, which must not carry the corruption and must still reproduce the entry's payload."""

    @classmethod
    def setUpClass(cls):
        cls.home = tempfile.TemporaryDirectory()
        cls.warm, cls.fresh = cls.run_probe(Path(cls.home.name) / 'warm', 'warm')['fresh'], None
        cls.cache_file = Path(cls.home.name) / 'warm' / '.cache' / 'pokezero' / f'gen3randbat-{V.APRIL.source_hash}.json'

    @classmethod
    def tearDownClass(cls):
        cls.home.cleanup()

    @staticmethod
    def run_probe(home, mode):
        import subprocess
        import sys
        home.mkdir(parents=True, exist_ok=True)
        package = str(Path(V.__file__).resolve().parents[1])
        env = dict(os.environ, HOME=str(home), PYTHONPATH=os.pathsep.join([package, os.environ.get('PYTHONPATH', '')]))
        done = subprocess.run([sys.executable, '-B', '-c', _WARM_CACHE_PROBE, ROOT, mode], env=env, capture_output=True,
                              text=True, timeout=1800)
        if done.returncode != 0:
            raise AssertionError(f'probe {mode} failed: {done.stderr[-2000:]}')
        return json.loads(done.stdout.strip().splitlines()[-1])

    def corrupted(self, name, corrupt):
        import shutil
        home = Path(self.home.name) / name
        shutil.copytree(Path(self.home.name) / 'warm', home)
        path = home / '.cache' / 'pokezero' / self.cache_file.name
        payload = json.loads(path.read_text())
        corrupt(payload)
        self.assertEqual(payload['metadata']['source_hash'], V.APRIL.source_hash)
        path.write_text(json.dumps(payload))
        return self.run_probe(home, 'read')

    def check(self, out, field, corrupt_value):
        self.assertEqual(out['cached'][field], corrupt_value, 'the loader did not read the corrupted cache (vacuous test)')
        self.assertNotIn('refused', out, out.get('refused'))
        self.assertEqual(out['built'], self.warm)
        self.assertEqual(out['built_payload'], V.APRIL.payload_sha256)

    def test_dummy_move_metadata_in_a_warm_cache_is_not_trusted(self):
        def corrupt(payload):
            payload['move_metadata'] = {'dummy': {'name': 'Dummy', 'type': 'Normal', 'category': 'Status', 'basePower': 0}}
        self.assertEqual(self.warm['moves'], 938)
        self.check(self.corrupted('moves', corrupt), 'moves', 1)

    def test_changed_species_base_stats_in_a_warm_cache_are_not_trusted(self):
        def corrupt(payload):
            for row in payload['species_metadata'].values():
                row['baseStats'] = {stat: 1 for stat in row.get('baseStats', {})}
        self.check(self.corrupted('species', corrupt), 'milotic_base_stats', 6)

    def test_a_changed_universe_level_in_a_warm_cache_is_not_trusted(self):
        def corrupt(payload):
            for universe in payload['universes'].values():
                universe['level'] = 1
        self.check(self.corrupted('level', corrupt), 'levels', [1])



if __name__ == '__main__':
    unittest.main()
