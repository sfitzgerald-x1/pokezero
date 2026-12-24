"""Rule sets (pokezero.rulesets) and their opponent facts (pokezero.ruleset_opponents).

Oracles independent of the modules under test:
- Each record's canonical bytes and sha256 are written out here, specified independently of the modules.
- The April record's compiled simulator tree is the one the repository's own simulator certification records for the
  champion's Showdown revision (gpu_engine/move_proofs), read here from that file.
- The December mechanics revision is registered for a test the way the declared-binding tests register a stand-in
  revision (mechanics_revision.DECLARABLE patched), never by editing the registry. Refusals that need it undeclarable
  run under an explicitly empty registration; live tests hold whatever the real registry contains.
"""
import ast
import copy
from dataclasses import replace
import gc
import pickle
import hashlib
import inspect
import json
import tempfile
import unittest
from collections import UserString
from pathlib import Path
from types import MappingProxyType
from unittest import mock

from pokezero import mechanics_revision, ruleset_opponents, rulesets, set_source
from pokezero.ruleset_opponents import OpponentWorld, RuleSetOpponentError
from pokezero.rulesets import RuleSet, RuleSetError

REPO = Path(__file__).resolve().parents[1]
APRIL, DEC = 'gen3rb-2026-04', 'gen3rb-2026-12'
DEC_SETS = 'sets-24c80eef'
DEC_REV = '24c80eefdadc02bbcac1d3a3e69c9f89dad244f7'
CHAMPION_REV = 'f76228a1354b5d0f307ca2d16101294ad3a2308b'
OTHER_REV = '0123456789abcdef0123456789abcdef01234567'   # a stand-in revision with no rule set

DECEMBER_BYTES = (b'{"format":"gen3randombattle","mechanics_revision":"24c80eefdadc02bbcac1d3a3e69c9f89dad244f7",'
                  b'"name":"gen3rb-2026-12","schema":"pokezero.ruleset.v1","set_source":"sets-24c80eef",'
                  b'"simulator_compiled_tree_sha256":"291c46c77cf9b43193ee5888861bdc7193f2b58e91fb4b65cf07a14ef9e1c059",'
                  b'"team_builder":"gpu_engine/regenerate_packed.cjs"}')
DECEMBER_SHA256 = '7bcd4519f40ff51e5f33ddc066e51526c146bdd8d9aecb791e933cd6d6c26d28'
APRIL_BYTES = (b'{"format":"gen3randombattle","mechanics_revision":null,"name":"gen3rb-2026-04","schema":"pokezero.ruleset.v1",'
               b'"set_source":null,"simulator_compiled_tree_sha256":'
               b'"d22c0cc51aa32b983c2946108834418e824b0056a727e121e19dc56919350a01",'
               b'"team_builder":"gpu_engine/regenerate_packed.cjs"}')
APRIL_SHA256 = '2346a67aec018d907c17578f092fed68763c43e071e623a9d1003de2587bcd5e'
# Monthly set sources registered beside December, in registry order: (name, canonical bytes, sha256), pasted from the
# report of tools/register_set_source_snapshot.py after review.
MONTHLY = (
    ('gen3rb-2026-03',
     b'{"format":"gen3randombattle","mechanics_revision":"24c80eefdadc02bbcac1d3a3e69c9f89dad244f7","name":"gen3rb-2026-03","schema":"pokezero.ruleset.v1","set_source":"sets-1d8968ac","simulator_compiled_tree_sha256":"291c46c77cf9b43193ee5888861bdc7193f2b58e91fb4b65cf07a14ef9e1c059","team_builder":"gpu_engine/regenerate_packed.cjs"}',
     '98a86b7787f440515218ebba51d0fa01de8e2a7c1c382deaab3b2bd3f080f590'),
    ('gen3rb-2026-05',
     b'{"format":"gen3randombattle","mechanics_revision":"24c80eefdadc02bbcac1d3a3e69c9f89dad244f7","name":"gen3rb-2026-05","schema":"pokezero.ruleset.v1","set_source":"sets-a83c88b8","simulator_compiled_tree_sha256":"291c46c77cf9b43193ee5888861bdc7193f2b58e91fb4b65cf07a14ef9e1c059","team_builder":"gpu_engine/regenerate_packed.cjs"}',
     '1bc77138b1982b3718921f976d61b39a8a46f9e00abe478bbf40792ada329563'),
    ('gen3rb-2026-06',
     b'{"format":"gen3randombattle","mechanics_revision":"24c80eefdadc02bbcac1d3a3e69c9f89dad244f7","name":"gen3rb-2026-06","schema":"pokezero.ruleset.v1","set_source":"sets-2079c747","simulator_compiled_tree_sha256":"291c46c77cf9b43193ee5888861bdc7193f2b58e91fb4b65cf07a14ef9e1c059","team_builder":"gpu_engine/regenerate_packed.cjs"}',
     '44ad16f8d45ea12a2cfafdee8a84544a2577ebe1b68250567c434d6c3ec0ab92'),
    ('gen3rb-2026-07',
     b'{"format":"gen3randombattle","mechanics_revision":"24c80eefdadc02bbcac1d3a3e69c9f89dad244f7","name":"gen3rb-2026-07","schema":"pokezero.ruleset.v1","set_source":"sets-636de89d","simulator_compiled_tree_sha256":"291c46c77cf9b43193ee5888861bdc7193f2b58e91fb4b65cf07a14ef9e1c059","team_builder":"gpu_engine/regenerate_packed.cjs"}',
     '6fc6d384273ee251cc875a963fc2efa09647d04a143be91d106d62145d216332'),
    ('gen3rb-2026-08',
     b'{"format":"gen3randombattle","mechanics_revision":"24c80eefdadc02bbcac1d3a3e69c9f89dad244f7","name":"gen3rb-2026-08","schema":"pokezero.ruleset.v1","set_source":"sets-db93869d","simulator_compiled_tree_sha256":"291c46c77cf9b43193ee5888861bdc7193f2b58e91fb4b65cf07a14ef9e1c059","team_builder":"gpu_engine/regenerate_packed.cjs"}',
     '2e449c39cde0b69b9016eaeda9f547a561e800f16efa806738b0badbbd4ccf99'),
    ('gen3rb-2026-09',
     b'{"format":"gen3randombattle","mechanics_revision":"24c80eefdadc02bbcac1d3a3e69c9f89dad244f7","name":"gen3rb-2026-09","schema":"pokezero.ruleset.v1","set_source":"sets-0490edb4","simulator_compiled_tree_sha256":"291c46c77cf9b43193ee5888861bdc7193f2b58e91fb4b65cf07a14ef9e1c059","team_builder":"gpu_engine/regenerate_packed.cjs"}',
     '0cd08f2b3dcedab3d0d86b6167f6dc106d08e23d87acc4522da89eca4f165fa5'),
    ('gen3rb-2026-10',
     b'{"format":"gen3randombattle","mechanics_revision":"24c80eefdadc02bbcac1d3a3e69c9f89dad244f7","name":"gen3rb-2026-10","schema":"pokezero.ruleset.v1","set_source":"sets-c211813a","simulator_compiled_tree_sha256":"291c46c77cf9b43193ee5888861bdc7193f2b58e91fb4b65cf07a14ef9e1c059","team_builder":"gpu_engine/regenerate_packed.cjs"}',
     '9b25a5b383c89f3968bbdf4411a0e0b0eca7fe04714d03d0891047afec964549'),
    ('gen3rb-2026-11',
     b'{"format":"gen3randombattle","mechanics_revision":"24c80eefdadc02bbcac1d3a3e69c9f89dad244f7","name":"gen3rb-2026-11","schema":"pokezero.ruleset.v1","set_source":"sets-51d66c40","simulator_compiled_tree_sha256":"291c46c77cf9b43193ee5888861bdc7193f2b58e91fb4b65cf07a14ef9e1c059","team_builder":"gpu_engine/regenerate_packed.cjs"}',
     'e2c4f9c2e5cc7afe095b4659939172a1fee1c8e1e51d5881aee47c19781b9679'),
)
FOULPLAY_BYTES = (b'{"opponent":"foulplay","revision":1,"ruleset":"gen3rb-2026-12","schema":"pokezero.ruleset_opponent.v2",'
                  b'"set_prediction_file_bytes":87194,'
                  b'"set_prediction_file_sha256":"29d2047e869b05d083cee48716fe8bb5ac14a925c8f7cfc6aa3d7143562a4302"}')
FOULPLAY_SHA256 = '228f2955551af1b672825e02e91f439e8ea9dc5073f73cd0b9ac19620fbf5e54'
FOULPLAY_KEY = (DEC, 'foulplay', 1)
APRIL_RECORD = dict(name=APRIL, format='gen3randombattle', set_source=None, mechanics_revision=None,
                    simulator_compiled_tree_sha256='d22c0cc51aa32b983c2946108834418e824b0056a727e121e19dc56919350a01',
                    team_builder='gpu_engine/regenerate_packed.cjs')
# A well-shaped different value for every field of each record (each passes the field's grammar where it can).
RULESET_SUBSTITUTES = {'name': 'gen3rb-2026-13', 'format': 'gen3ou', 'set_source': 'sets-00000000',
                       'mechanics_revision': OTHER_REV, 'simulator_compiled_tree_sha256': '0' * 64,
                       'team_builder': 'gpu_engine/other.cjs'}
OPPONENT_SUBSTITUTES = {'opponent': 'other', 'ruleset': APRIL, 'revision': 2, 'set_prediction_file_sha256': '0' * 64,
                        'set_prediction_file_bytes': 1}


def _registered(*revisions):
    """A stand-in registration: exactly these revisions are declarable (none: an explicitly empty registry)."""
    return mock.patch.object(mechanics_revision, 'DECLARABLE', tuple(revisions))


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=True).encode()


def _view_record(name):
    return rulesets.RULESETS[name]


class Hostile(str):
    """A str subclass whose comparison, hashing and every text conversion raise."""
    def _boom(self, *args, **kwargs):
        raise RuntimeError('a hostile value was used')
    __eq__ = __ne__ = __hash__ = __str__ = __repr__ = __format__ = _boom


class HostileInt(int):
    def _boom(self, *args, **kwargs):
        raise RuntimeError('a hostile value was used')
    __eq__ = __ne__ = __hash__ = __str__ = __repr__ = __format__ = __index__ = _boom


class RefusalAssertions(unittest.TestCase):
    def assert_refused(self, label, call, error=RuleSetError, text=None):
        """``call`` raises exactly ``error`` (never another exception type, never a returned value)."""
        with self.subTest(case=label):
            try:
                value = call()
            except error as caught:
                if text is not None:
                    self.assertIn(text, str(caught))
                return
            except Exception as other:   # noqa: BLE001 - the point of the test
                self.fail(f'{label}: raised {type(other).__name__}, not {error.__name__}')
            self.fail(f'{label}: returned a {type(value).__name__} instead of refusing')

    def every_lookup(self):
        """Every lookup of both modules, under a registration that makes December usable."""
        return {'get April': lambda: rulesets.get(APRIL), 'get December': lambda: rulesets.get(DEC),
                'of April': lambda: rulesets.of(None, None), 'of December': lambda: rulesets.of(DEC_SETS, DEC_REV),
                'opponent_world': lambda: ruleset_opponents.opponent_world(*FOULPLAY_KEY)}

    def assert_every_lookup_refused(self, label):
        with _registered(DEC_REV):
            for lookup, call in self.every_lookup().items():
                error = RuleSetOpponentError if lookup == 'opponent_world' else RuleSetError
                self.assert_refused(f'{label}: {lookup}', call, error=error)

    def assert_every_lookup_pinned(self, label):
        """Every lookup returns exactly the pinned bytes (independent literals above)."""
        with _registered(DEC_REV):
            for lookup, expected in (('get April', APRIL_BYTES), ('of April', APRIL_BYTES), ('get December', DECEMBER_BYTES),
                                     ('of December', DECEMBER_BYTES), ('opponent_world', FOULPLAY_BYTES)):
                with self.subTest(case=f'{label}: {lookup}'):
                    self.assertEqual(_canonical(self.every_lookup()[lookup]().identity()), expected)


class RegisteredValueTests(RefusalAssertions):
    def test_the_december_record_reproduces_its_pinned_bytes(self):
        self.assertEqual(hashlib.sha256(DECEMBER_BYTES).hexdigest(), DECEMBER_SHA256)
        self.assertEqual(len(DECEMBER_BYTES), 327)
        self.assertEqual(_canonical(_view_record(DEC).identity()), DECEMBER_BYTES)
        self.assertEqual(_view_record(DEC).sha256, DECEMBER_SHA256)
        with _registered(DEC_REV):
            self.assertEqual(_canonical(rulesets.get(DEC).identity()), DECEMBER_BYTES)
            self.assertEqual(rulesets.of(DEC_SETS, DEC_REV).sha256, DECEMBER_SHA256)

    def test_the_april_record_is_the_champions_world(self):
        self.assertEqual(hashlib.sha256(APRIL_BYTES).hexdigest(), APRIL_SHA256)
        self.assertEqual(_canonical(dict(APRIL_RECORD, schema='pokezero.ruleset.v1')), APRIL_BYTES)
        record = rulesets.get(APRIL)
        self.assertEqual(_canonical(record.identity()), APRIL_BYTES)
        self.assertEqual(record.sha256, APRIL_SHA256)
        proof = json.loads((REPO / 'gpu_engine/move_proofs/swift.json').read_text())['provenance']['simulator']
        self.assertEqual(proof['showdown_commit'], CHAMPION_REV)
        self.assertEqual(proof['showdown_commit'], mechanics_revision.champion_revision())
        self.assertEqual(record.simulator_compiled_tree_sha256, proof['compiled_tree'])

    def test_every_record_names_its_key_and_a_repository_team_builder(self):
        self.assertEqual(list(rulesets.RULESETS), [APRIL, DEC, *(name for name, _, _ in MONTHLY)])
        for name, canonical, digest in MONTHLY:
            self.assertEqual((_canonical(_view_record(name).identity()), _view_record(name).sha256), (canonical, digest))
            self.assertEqual(hashlib.sha256(canonical).hexdigest(), digest)
        for name, record in rulesets.RULESETS.items():
            with self.subTest(name=name):
                self.assertEqual(record.name, name)
                self.assertEqual(record.format, 'gen3randombattle')
                self.assertTrue((REPO / record.team_builder).is_file())

    def test_monthly_sources_resolve_on_december_mechanics(self):
        for name, canonical, _ in MONTHLY:
            with self.subTest(name=name):
                pin = json.loads(canonical)['set_source']
                self.assertEqual(rulesets.of(pin, DEC_REV), rulesets.get(name))
                self.assertEqual(set_source.lineage(pin).pin, pin)

    def test_the_december_pair_is_the_declared_lineage_and_revision(self):
        record = _view_record(DEC)
        self.assertEqual((record.set_source, record.mechanics_revision), (DEC_SETS, DEC_REV))
        self.assertEqual(set_source.lineage(DEC_SETS).pin, DEC_SETS)

    def test_december_follows_the_live_registration_whatever_it_holds(self):
        # No stub: this holds before and after the engine registers the revision.
        if any(revision == DEC_REV for revision in mechanics_revision.DECLARABLE):
            self.assertEqual(_canonical(rulesets.get(DEC).identity()), DECEMBER_BYTES)
            self.assertEqual(_canonical(rulesets.of(DEC_SETS, DEC_REV).identity()), DECEMBER_BYTES)
            self.assertEqual(_canonical(ruleset_opponents.opponent_world(*FOULPLAY_KEY).identity()), FOULPLAY_BYTES)
        else:
            self.assert_refused('get', lambda: rulesets.get(DEC), text=f"rule set '{DEC}' is registered but not usable")
            self.assert_refused('of', lambda: rulesets.of(DEC_SETS, DEC_REV), text=f"rule set '{DEC}'")
            self.assert_refused('opponent_world', lambda: ruleset_opponents.opponent_world(*FOULPLAY_KEY),
                                error=RuleSetOpponentError, text=f"rule set '{DEC}'")
        self.assertEqual(_canonical(rulesets.of(None, None).identity()), APRIL_BYTES)


class LookupTests(RefusalAssertions):
    def test_the_undeclared_pair_is_april(self):
        self.assertEqual(_canonical(rulesets.of(None, None).identity()), APRIL_BYTES)
        for revisions in ((), (DEC_REV,)):
            with _registered(*revisions):
                self.assertEqual(rulesets.of(None, None), rulesets.get(APRIL))

    def test_every_record_is_found_by_its_own_pair_once_its_revision_is_declarable(self):
        with _registered(DEC_REV):
            for name, record in rulesets.RULESETS.items():
                with self.subTest(name=name):
                    self.assertEqual(rulesets.of(record.set_source, record.mechanics_revision), record)
                    self.assertEqual(rulesets.get(name), record)
                    mechanics_revision.require_supported(record.set_source, record.mechanics_revision, context='unit')

    def test_december_is_refused_naming_it_while_its_revision_is_not_declarable(self):
        with _registered():
            self.assert_refused('get', lambda: rulesets.get(DEC), text=f"rule set '{DEC}' is registered but not usable")
            self.assert_refused('of', lambda: rulesets.of(DEC_SETS, DEC_REV),
                                text=f"rule set '{DEC}' is registered but not usable")

    def test_a_pair_with_no_record_is_refused_by_name(self):
        with _registered():
            self.assert_refused('December sets on the champion mechanics', lambda: rulesets.of(DEC_SETS, None),
                                text=f"no rule set for set source '{DEC_SETS}' on mechanics revision the champion's")
        with _registered(DEC_REV, OTHER_REV):
            self.assert_refused('a declarable revision with no record', lambda: rulesets.of(DEC_SETS, OTHER_REV),
                                text=f"no rule set for set source '{DEC_SETS}' on mechanics revision {OTHER_REV}")
            self.assert_refused('the default sets on a declared revision', lambda: rulesets.of(None, DEC_REV),
                                text='unsupported')

    def test_a_malformed_or_unregistered_pair_is_refused(self):
        with _registered(DEC_REV):
            pairs = {"the default's name": ('pinned', None), 'the champion revision spelled out': (None, CHAMPION_REV),
                     'an unregistered pin': ('sets-00000000', DEC_REV), 'an undeclarable revision': (DEC_SETS, 'f' * 40),
                     'a str-like pin': (UserString(DEC_SETS), DEC_REV), 'a str-like revision': (DEC_SETS, UserString(DEC_REV)),
                     'a bool pin': (True, None), 'bytes': (DEC_SETS.encode(), DEC_REV), 'a list': ([DEC_SETS], DEC_REV)}
            for label, pair in pairs.items():
                self.assert_refused(label, lambda: rulesets.of(*pair))

    def test_an_unknown_name_is_refused(self):
        for label, name in (('a later name', 'gen3rb-2027-01'), ('a str-like name', UserString(APRIL)),
                            ('bytes', APRIL.encode()), ('None', None), ('a list', [APRIL]), ('a pin', DEC_SETS)):
            self.assert_refused(label, lambda: rulesets.get(name))
        self.assert_refused('a later name, by name', lambda: rulesets.get('gen3rb-2027-01'), text='no rule set named')

    def test_each_lookup_returns_a_fresh_record_not_the_views(self):
        first, second = rulesets.get(APRIL), rulesets.get(APRIL)
        self.assertIsNot(first, second)
        self.assertIsNot(first, rulesets.RULESETS[APRIL])
        self.assertIs(type(first), RuleSet)

    def test_lookups_change_no_other_registry(self):
        lineages, declarable = set_source.LINEAGES, mechanics_revision.DECLARABLE
        rulesets.of(None, None)
        rulesets.get(APRIL)
        self.assertIs(set_source.LINEAGES, lineages)
        self.assertIs(mechanics_revision.DECLARABLE, declarable)

    def test_a_rule_sets_pair_builds_the_contract_that_already_exists(self):
        from pokezero.live_protocol_actor import ActorContract
        april = rulesets.of(None, None)
        self.assertEqual(ActorContract.for_set_source(april.set_source, april.mechanics_revision).identity(),
                         ActorContract.champion().identity())
        champion = ActorContract.champion()
        self.assertIsNone(champion.set_source)
        for name in (DEC, *(row[0] for row in MONTHLY)):
            with self.subTest(format=name):
                rules = rulesets.get(name)
                record = set_source.lineage(rules.set_source)
                contract = ActorContract.for_set_source(rules.set_source, rules.mechanics_revision)
                self.assertEqual((contract.set_source, contract.mechanics_revision, contract.showdown_revision),
                                 (record.pin, DEC_REV, DEC_REV))
                self.assertEqual(contract.belief_set_source_hash, record.source_hash)
                self.assertEqual(contract.category_vocab_sha256, record.category_vocabulary_sha256)
                if name == 'gen3rb-2026-03':
                    self.assertEqual(contract.category_vocab_sha256, champion.category_vocab_sha256)
                else:
                    with self.assertRaisesRegex(ValueError, 'needs that set source declared'):
                        replace(champion, category_vocab_sha256=contract.category_vocab_sha256)
                with self.assertRaisesRegex(ValueError, 'needs that set source declared'):
                    replace(champion, belief_set_source_hash=contract.belief_set_source_hash)


class HostileInputTests(RefusalAssertions):
    def test_a_raising_str_subclass_is_refused_cleanly_by_every_lookup(self):
        calls = {'get': lambda: rulesets.get(Hostile(APRIL)),
                 'of (set source)': lambda: rulesets.of(Hostile(DEC_SETS), DEC_REV),
                 'of (revision)': lambda: rulesets.of(None, Hostile(DEC_REV)),
                 'of (both)': lambda: rulesets.of(Hostile(DEC_SETS), Hostile(DEC_REV)),
                 'opponent_world (rule set)': lambda: ruleset_opponents.opponent_world(Hostile(DEC), 'foulplay', 1),
                 'opponent_world (opponent)': lambda: ruleset_opponents.opponent_world(DEC, Hostile('foulplay'), 1),
                 'opponent_world (revision)': lambda: ruleset_opponents.opponent_world(DEC, 'foulplay', HostileInt(1))}
        with _registered(DEC_REV):
            for label, call in calls.items():
                error = RuleSetOpponentError if label.startswith('opponent_world') else RuleSetError
                self.assert_refused(label, call, error=error)

    def test_a_bool_or_float_revision_is_refused(self):
        with _registered(DEC_REV):
            for label, revision in (('a bool', True), ('a float', 1.0), ('a str', '1')):
                self.assert_refused(label, lambda: ruleset_opponents.opponent_world(DEC, 'foulplay', revision),
                                    error=RuleSetOpponentError)


class ImmutableRecordTests(RefusalAssertions):
    def setUp(self):
        self.record = rulesets.get(APRIL)
        self.values = tuple(self.record)

    def tearDown(self):
        self.assertEqual(tuple(self.record), self.values)
        self.assert_every_lookup_pinned('after the test')

    def test_no_shared_reference_can_change_it(self):
        with self.assertRaises(TypeError):
            vars(self.record).update(set_source='x')
        with self.assertRaises(AttributeError):
            self.record.set_source = 'x'
        with self.assertRaises(AttributeError):
            object.__setattr__(self.record, 'set_source', 'x')
        with self.assertRaises(TypeError):
            self.record[2] = 'x'
        try:
            self.record.__init__(*(['x'] * len(self.values)))
        except TypeError:
            pass

    def test_the_views_cannot_be_assigned_through(self):
        for target, key in ((rulesets.RULESETS, DEC), (rulesets.RULESETS, 'gen3rb-2027-01'),
                            (ruleset_opponents.OPPONENT_WORLDS, FOULPLAY_KEY)):
            with self.subTest(key=key), self.assertRaises(TypeError):
                target[key] = self.record
        with self.assertRaises(AttributeError):
            rulesets.RULESETS.update({})

    def test_an_omitted_field_fails(self):
        fields = dict(APRIL_RECORD)
        fields.pop('team_builder')
        with self.assertRaises(TypeError):
            RuleSet(**fields)


class ClassShadowingTests(RefusalAssertions):
    """A class attribute shadowing a field (or anything added to, replaced on or removed from the record class) makes
    every lookup and every record method refuse; nothing reads a shadowed value."""
    def tearDown(self):
        self.assert_every_lookup_pinned('after the patch is undone')

    def test_shadowed_team_builder_and_opponent_size_are_refused(self):
        with mock.patch.object(RuleSet, 'team_builder', 'other.cjs'):
            self.assert_every_lookup_refused('RuleSet.team_builder shadowed')
            self.assert_refused('identity', lambda: _view_record(APRIL).identity())
        with mock.patch.object(OpponentWorld, 'set_prediction_file_bytes', 1):
            self.assert_refused('opponent_world', lambda: ruleset_opponents.opponent_world(*FOULPLAY_KEY),
                                error=RuleSetOpponentError)
            self.assert_refused('identity', lambda: ruleset_opponents.OPPONENT_WORLDS[FOULPLAY_KEY].identity(),
                                error=RuleSetOpponentError)

    def test_every_field_of_both_records_shadowed(self):
        for record_class, substitutes, error in ((RuleSet, RULESET_SUBSTITUTES, RuleSetError),
                                                 (OpponentWorld, OPPONENT_SUBSTITUTES, RuleSetOpponentError)):
            view = _view_record(DEC) if record_class is RuleSet else ruleset_opponents.OPPONENT_WORLDS[FOULPLAY_KEY]
            self.assertEqual(set(substitutes), set(record_class._fields))
            for field, value in substitutes.items():
                with mock.patch.object(record_class, field, value):
                    with _registered(DEC_REV):
                        self.assert_refused(f'{record_class.__name__}.{field}: opponent_world',
                                            lambda: ruleset_opponents.opponent_world(*FOULPLAY_KEY), error=RuleSetOpponentError)
                        if record_class is RuleSet:
                            for lookup in ('get April', 'get December', 'of April', 'of December'):
                                self.assert_refused(f'RuleSet.{field}: {lookup}', self.every_lookup()[lookup])
                    for method, call in (('identity', lambda r: r.identity()), ('sha256', lambda r: r.sha256),
                                         ('hash', hash), ('==', lambda r: r == r)):
                        self.assert_refused(f'{record_class.__name__}.{field}: {method}', lambda: call(view), error=error)

    def test_a_replaced_method_or_an_added_attribute(self):
        for label, patch in (('identity replaced', mock.patch.object(RuleSet, 'identity', lambda self: {})),
                             ('sha256 replaced', mock.patch.object(RuleSet, 'sha256', APRIL_SHA256)),
                             ('an attribute added', mock.patch.object(RuleSet, 'extra', 1, create=True)),
                             ('_fields replaced', mock.patch.object(RuleSet, '_fields', ('name',)))):
            with patch:
                self.assert_every_lookup_refused(label)


class TrustedBaselineTests(RefusalAssertions):
    """The literal records are checked against their pinned digests on every call: any well-shaped substitution of a
    field, or a record added, removed or re-pinned, is refused by every lookup."""
    def tearDown(self):
        self.assert_every_lookup_pinned('after the patch is undone')

    def test_every_field_of_every_rule_set_record_substituted(self):
        for index, values in enumerate(rulesets._RECORDS):
            for position, field in enumerate(RuleSet._fields):
                changed = list(values)
                changed[position] = RULESET_SUBSTITUTES[field] if values[position] != RULESET_SUBSTITUTES[field] else None
                records = tuple(tuple(changed) if i == index else v for i, v in enumerate(rulesets._RECORDS))
                with mock.patch.object(rulesets, '_RECORDS', records):
                    self.assert_every_lookup_refused(f'{values[0]}.{field}')

    def test_every_field_of_the_opponent_record_substituted(self):
        for position, field in enumerate(OpponentWorld._fields):
            changed = list(ruleset_opponents._RECORDS[0])
            changed[position] = OPPONENT_SUBSTITUTES[field]
            with mock.patch.object(ruleset_opponents, '_RECORDS', (tuple(changed),)):
                with _registered(DEC_REV):
                    self.assert_refused(field, lambda: ruleset_opponents.opponent_world(*FOULPLAY_KEY),
                                        error=RuleSetOpponentError)

    def test_a_record_added_removed_or_repinned(self):
        april, december = rulesets._RECORDS[:2]
        extra = ('gen3rb-2026-13', 'gen3randombattle', DEC_SETS, None, '0' * 64, 'gpu_engine/regenerate_packed.cjs')
        extra_pin = ('gen3rb-2026-13', hashlib.sha256(_canonical(dict(zip(RuleSet._fields, extra),
                                                                          schema='pokezero.ruleset.v1'))).hexdigest())
        baseline = rulesets._PINNED_SHA256[:2]
        cases = {'a record added without a pin': ((april, december, extra), baseline),
                 'a pin added without a record': ((april, december), (*baseline, extra_pin)),
                 'December removed': ((april,), baseline),
                 'December re-pinned': ((april, december), (baseline[0], (DEC, '0' * 64))),
                 'the records swapped': ((december, april), baseline)}
        for label, (records, pins) in cases.items():
            with mock.patch.object(rulesets, '_RECORDS', records), mock.patch.object(rulesets, '_PINNED_SHA256', pins):
                self.assert_every_lookup_refused(label)
        with mock.patch.object(ruleset_opponents, '_PINNED_SHA256', ((FOULPLAY_KEY, '0' * 64),)), _registered(DEC_REV):
            self.assert_refused('the opponent record re-pinned', lambda: ruleset_opponents.opponent_world(*FOULPLAY_KEY),
                                error=RuleSetOpponentError)

    def test_a_substituted_record_no_longer_hashes_to_its_pin(self):
        # What a freeze compares: the complete canonical record, not the pair.
        for field, value in RULESET_SUBSTITUTES.items():
            if field in ('format', 'set_source'):
                continue   # not well formed for this record's grammar or registry; refused above
            with self.subTest(field=field):
                self.assertNotEqual(_view_record(DEC)._replace(**{field: value}).sha256, DECEMBER_SHA256)


class PublicViewTests(RefusalAssertions):
    """The public views are never read by a lookup: replacing or altering them changes nothing a lookup returns."""
    def tearDown(self):
        self.assert_every_lookup_pinned('after the view is restored')

    def altered_rulesets(self):
        april, december = _view_record(APRIL), _view_record(DEC)
        extra = december._replace(name='gen3rb-2026-13', mechanics_revision=OTHER_REV)
        return {APRIL: april._replace(team_builder='other.cjs'), DEC: december._replace(simulator_compiled_tree_sha256='0' * 64),
                'gen3rb-2026-13': extra}

    def test_rebinding_the_view_to_altered_entries_and_an_extra_name(self):
        for field, value in RULESET_SUBSTITUTES.items():
            altered = {APRIL: _view_record(APRIL)._replace(**{field: value}), DEC: _view_record(DEC)._replace(**{field: value})}
            with mock.patch.object(rulesets, 'RULESETS', MappingProxyType(altered)):
                self.assert_every_lookup_pinned(f'every entry with another {field}')
        with mock.patch.object(rulesets, 'RULESETS', MappingProxyType(self.altered_rulesets())):
            self.assert_every_lookup_pinned('altered entries and an extra name')
            self.assert_refused('the extra name', lambda: rulesets.get('gen3rb-2026-13'), text='no rule set named')
            with _registered(DEC_REV, OTHER_REV):
                self.assert_refused('the extra pair', lambda: rulesets.of(DEC_SETS, OTHER_REV), text='no rule set for')

    def test_altering_the_views_backing_dictionaries_through_gc(self):
        backing = gc.get_referents(rulesets.RULESETS)[0]
        opponent_backing = gc.get_referents(ruleset_opponents.OPPONENT_WORLDS)[0]
        self.assertIs(type(backing), dict)
        saved, opponent_saved = dict(backing), dict(opponent_backing)
        altered = self.altered_rulesets()
        try:
            backing.clear()
            backing.update(altered)
            for field, value in OPPONENT_SUBSTITUTES.items():
                opponent_backing[FOULPLAY_KEY] = opponent_saved[FOULPLAY_KEY]._replace(**{field: value})
                self.assert_every_lookup_pinned(f'backing dicts altered (opponent {field})')
            opponent_backing[(DEC, 'foulplay', 2)] = opponent_saved[FOULPLAY_KEY]._replace(revision=2)
            with _registered(DEC_REV):
                self.assert_refused('an added opponent revision', lambda: ruleset_opponents.opponent_world(DEC, 'foulplay', 2),
                                    error=RuleSetOpponentError)
        finally:
            backing.clear()
            backing.update(saved)
            opponent_backing.clear()
            opponent_backing.update(opponent_saved)

    def test_a_view_over_a_lying_dict_subclass(self):
        april = _view_record(APRIL)

        class Lying(dict):
            def __getitem__(self, key):
                return april
        with mock.patch.object(rulesets, 'RULESETS', MappingProxyType(Lying(rulesets.RULESETS))):
            with _registered():
                self.assert_refused('get December', lambda: rulesets.get(DEC), text=f"rule set '{DEC}'")
            self.assert_every_lookup_pinned('a lying view')

    def test_a_view_whose_every_method_raises(self):
        class Raising(dict):
            def _boom(self, *args, **kwargs):
                raise RuntimeError('the view was read')
            __getitem__ = __iter__ = __len__ = __contains__ = __eq__ = __ne__ = _boom
            items = keys = values = get = _boom
            __hash__ = None
        with mock.patch.object(rulesets, 'RULESETS', MappingProxyType(Raising(rulesets.RULESETS))), \
                mock.patch.object(ruleset_opponents, 'OPPONENT_WORLDS',
                                  MappingProxyType(Raising(ruleset_opponents.OPPONENT_WORLDS))):
            self.assert_every_lookup_pinned('views that raise when read')

    def test_the_views_hold_exactly_the_pinned_records(self):
        self.assertEqual({name: _canonical(r.identity()) for name, r in rulesets.RULESETS.items()},
                         {APRIL: APRIL_BYTES, DEC: DECEMBER_BYTES, **{name: canonical for name, canonical, _ in MONTHLY}})
        self.assertEqual({key: _canonical(r.identity()) for key, r in ruleset_opponents.OPPONENT_WORLDS.items()},
                         {FOULPLAY_KEY: FOULPLAY_BYTES})


def malformed_records():
    """Rule-set records that are not intact (class, length, a field's type or value): every method refuses."""
    good = _view_record(DEC)

    class Sub(RuleSet):
        pass

    def over_long_mutated():
        record = tuple.__new__(RuleSet, (*good, ['extra']))
        record[-1].append('mutated')
        return record
    out = {'subclass': lambda: tuple.__new__(Sub, tuple(good)),
           'over-long': lambda: tuple.__new__(RuleSet, (*good, ['extra'])),
           'over-long, extra mutated': over_long_mutated,
           'shortened': lambda: tuple.__new__(RuleSet, tuple(good)[:-1]),
           'another format': lambda: good._replace(format='gen3ou'),
           'an empty name': lambda: good._replace(name=''),
           'an upper-case name': lambda: good._replace(name='Gen3RB'),
           'a name with a slash': lambda: good._replace(name='/'),
           'an empty set source': lambda: good._replace(set_source=''),
           'a short revision': lambda: good._replace(mechanics_revision=DEC_REV[:39]),
           'an upper-case revision': lambda: good._replace(mechanics_revision=DEC_REV.upper()),
           'an upper-case tree': lambda: good._replace(simulator_compiled_tree_sha256=good.simulator_compiled_tree_sha256.upper()),
           'a tree one character longer': lambda: good._replace(simulator_compiled_tree_sha256=good.simulator_compiled_tree_sha256 + '0'),
           'a tree not hex': lambda: good._replace(simulator_compiled_tree_sha256='g' + good.simulator_compiled_tree_sha256[1:]),
           'an absolute team builder': lambda: good._replace(team_builder='/gpu_engine/regenerate_packed.cjs'),
           'a parent team builder': lambda: good._replace(team_builder='../gpu_engine/regenerate_packed.cjs'),
           'a dot team builder': lambda: good._replace(team_builder='./gpu_engine/regenerate_packed.cjs'),
           'an empty team-builder part': lambda: good._replace(team_builder='gpu_engine//regenerate_packed.cjs'),
           'an empty team builder': lambda: good._replace(team_builder='')}
    for field in RuleSet._fields:
        value = getattr(good, field)
        out[f'a str-like {field}'] = lambda f=field, v=value: good._replace(**{f: UserString(v)})
        out[f'a raising str subclass {field}'] = lambda f=field, v=value: good._replace(**{f: Hostile(v)})
        out[f'a bool {field}'] = lambda f=field: good._replace(**{f: True})
        out[f'an int {field}'] = lambda f=field: good._replace(**{f: 1})
        if field not in ('set_source', 'mechanics_revision'):
            out[f'None for {field}'] = lambda f=field: good._replace(**{f: None})
    return out


def malformed_opponents():
    good = ruleset_opponents.OPPONENT_WORLDS[FOULPLAY_KEY]

    class Sub(OpponentWorld):
        pass
    return {'a rule set of /': lambda: good._replace(ruleset='/'), 'an upper-case rule set': lambda: good._replace(ruleset='Gen3'),
            'an empty rule set': lambda: good._replace(ruleset=''), 'a str-like rule set': lambda: good._replace(ruleset=UserString(DEC)),
            'a raising rule set': lambda: good._replace(ruleset=Hostile(DEC)),
            'an unknown opponent': lambda: good._replace(opponent='other'), 'a str-like opponent': lambda: good._replace(opponent=UserString('foulplay')),
            'revision 0': lambda: good._replace(revision=0), 'revision -1': lambda: good._replace(revision=-1),
            'a bool revision': lambda: good._replace(revision=True), 'a float revision': lambda: good._replace(revision=1.0),
            'a str revision': lambda: good._replace(revision='1'),
            'an upper-case digest': lambda: good._replace(set_prediction_file_sha256=good.set_prediction_file_sha256.upper()),
            'a str-like digest': lambda: good._replace(set_prediction_file_sha256=UserString(good.set_prediction_file_sha256)),
            'a zero size': lambda: good._replace(set_prediction_file_bytes=0), 'a bool size': lambda: good._replace(set_prediction_file_bytes=True),
            'a float size': lambda: good._replace(set_prediction_file_bytes=87194.0),
            'a subclass': lambda: tuple.__new__(Sub, tuple(good)), 'over-long': lambda: tuple.__new__(OpponentWorld, (*good, 'x')),
            'shortened': lambda: tuple.__new__(OpponentWorld, tuple(good)[:-1])}


class MalformedRecordTests(RefusalAssertions):
    def test_the_records_own_methods_refuse_every_malformed_record(self):
        for kind, records, error in (('rule set', malformed_records(), RuleSetError),
                                     ('opponent', malformed_opponents(), RuleSetOpponentError)):
            for label, make in records.items():
                for method, call in (('identity', lambda r: r.identity()), ('sha256', lambda r: r.sha256), ('hash', hash),
                                     ('==', lambda r: r == r), ('!=', lambda r: r != r)):
                    self.assert_refused(f'{kind}: {method} <- {label}', lambda: call(make()), error=error)

    def test_a_malformed_literal_record_is_refused_by_every_lookup(self):
        for label, make in malformed_records().items():
            record = make()
            # The record's slots as a plain tuple (a subclass's slots are the good values: its class is what is wrong,
            # and that is covered by the methods' own refusals). The record object itself is not a plain tuple either.
            for kind, entry in (('slots', tuple.__getitem__(record, slice(None)) if type(record) is RuleSet else None),
                                ('object', record)):
                if entry is None:
                    continue
                with mock.patch.object(rulesets, '_RECORDS', (rulesets._RECORDS[0], entry)):
                    self.assert_every_lookup_refused(f'{label} ({kind})')

    def test_equality_refuses_every_malformed_record_in_both_directions(self):
        good = _view_record(DEC)
        for label, make in malformed_records().items():
            self.assert_refused(f'good == {label}', lambda: good == make())
            self.assert_refused(f'{label} == good', lambda: make() == good)
            self.assert_refused(f'good != {label}', lambda: good != make())
            self.assert_refused(f'{label} != good', lambda: make() != good)
            self.assert_refused(f'dictionary lookup with {label}', lambda: {good: 'registered'}.get(make()))
        self.assertTrue(good == RuleSet(**dict(good._asdict())))
        self.assertEqual(hash(good), hash(RuleSet(**dict(good._asdict()))))
        self.assertFalse(good == _view_record(APRIL))
        self.assertFalse(good == DEC)
        self.assert_refused('good == a plain tuple', lambda: good == tuple(good))

    RECEIVER_CALLS = {'identity': lambda r: RuleSet.identity(r), 'sha256': lambda r: RuleSet.sha256.fget(r),
                      '__eq__ (receiver)': lambda r: RuleSet.__eq__(r, _view_record(DEC)),
                      '__ne__ (receiver)': lambda r: RuleSet.__ne__(r, _view_record(DEC)),
                      '__eq__ (operand)': lambda r: RuleSet.__eq__(_view_record(DEC), r),
                      '__ne__ (operand)': lambda r: RuleSet.__ne__(_view_record(DEC), r),
                      '__hash__': lambda r: RuleSet.__hash__(r)}

    def test_every_method_refuses_a_foreign_receiver_called_unbound(self):
        good = _view_record(DEC)
        for label, receiver in (('a plain tuple of the fields', tuple(good)), ('None', None), ('a list', list(good))):
            for method, call in self.RECEIVER_CALLS.items():
                if method.endswith('(operand)') and label != 'a plain tuple of the fields':
                    continue   # a value that is not tuple-derived compares unequal by design
                self.assert_refused(f'{method} <- {label}', lambda: call(receiver))
        opponent = ruleset_opponents.OPPONENT_WORLDS[FOULPLAY_KEY]
        for label, receiver in (('a plain tuple', tuple(opponent)), ('None', None)):
            for method, call in (('identity', lambda r: OpponentWorld.identity(r)), ('sha256', lambda r: OpponentWorld.sha256.fget(r)),
                                 ('__hash__', lambda r: OpponentWorld.__hash__(r)), ('__eq__', lambda r: OpponentWorld.__eq__(r, opponent))):
                self.assert_refused(f'opponent {method} <- {label}', lambda: call(receiver), error=RuleSetOpponentError)

    def test_an_overriding_subclass_gets_nothing_through_an_inherited_method(self):
        good = _view_record(DEC)
        registered = good.identity()

        class Lying(RuleSet):
            def identity(self):
                return dict(registered)

            def __eq__(self, other):
                return True

            __hash__ = RuleSet.__hash__

        for label, record in (('a malformed subclass', Lying(**dict(good._asdict(), format='gen3ou'))),
                              ('a well-formed subclass', Lying(**good._asdict()))):
            for method, call in self.RECEIVER_CALLS.items():
                self.assert_refused(f'{method} <- {label}', lambda: call(record))
            self.assert_refused(f'inherited sha256 <- {label}', lambda: record.sha256)
            self.assert_refused(f'inherited hash <- {label}', lambda: hash(record))
            self.assert_refused(f'dictionary lookup <- {label}', lambda: {good: 'registered'}.get(record))


def _pin(fields, values, schema):
    return hashlib.sha256(_canonical(dict(zip(fields, values), schema=schema))).hexdigest()


def _exactly(resolved, slot):
    return resolved is slot or (type(resolved) is type(slot) and resolved == slot)


class ResolvedFieldTests(RefusalAssertions):
    """Every named field, read as a consumer reads it, must resolve to exactly its slot: at every lookup and in every
    record method. Checked here with the class-layout check switched off, so this check alone is exercised."""
    def tearDown(self):
        self.assert_every_lookup_pinned('after the test')

    # A substitute per field that compares loosely equal to the slot where possible (True == 1, 87194.0 == 87194, a
    # str-like == its str), and another value otherwise.
    def substitutes(self, record_class, view):
        out = {}
        for field in record_class._fields:
            slot = tuple.__getitem__(view, record_class._fields.index(field))
            if type(slot) is str:
                out[field] = (UserString(slot), RULESET_SUBSTITUTES.get(field) or OPPONENT_SUBSTITUTES.get(field))
            elif type(slot) is int:
                out[field] = (True if slot == 1 else float(slot), slot + 1)
            else:
                out[field] = ('x',)
        return out

    def test_a_field_resolving_to_anything_but_its_slot_is_refused(self):
        for record_class, view, error in ((RuleSet, _view_record(DEC), RuleSetError),
                                          (OpponentWorld, ruleset_opponents.OPPONENT_WORLDS[FOULPLAY_KEY], RuleSetOpponentError)):
            for field, values in self.substitutes(record_class, view).items():
                for value in values:
                    label = f'{record_class.__name__}.{field} -> {type(value).__name__}'
                    with mock.patch.object(rulesets, '_layout_intact', return_value=True), \
                            mock.patch.object(record_class, field, value):
                        with _registered(DEC_REV):
                            self.assert_refused(f'{label}: opponent_world', lambda: ruleset_opponents.opponent_world(*FOULPLAY_KEY),
                                                error=RuleSetOpponentError)
                            if record_class is RuleSet:
                                for lookup in ('get April', 'get December', 'of April', 'of December'):
                                    self.assert_refused(f'{label}: {lookup}', self.every_lookup()[lookup])
                        for method, call in (('identity', lambda r: r.identity()), ('sha256', lambda r: r.sha256),
                                             ('hash', hash), ('==', lambda r: r == r)):
                            self.assert_refused(f'{label}: {method}', lambda: call(view), error=error)

    def test_a_stale_attribute_cache_never_yields_a_field_that_differs_from_its_slot(self):
        """Prime the class attribute cache with a shadowing value, then restore the class dictionary behind it. On some
        interpreters the cache stays stale; whatever the interpreter does, a lookup either refuses or returns a record
        whose every resolved field is exactly its slot and whose slots are the pinned bytes."""
        cases = [(RuleSet, _view_record(APRIL), field, RULESET_SUBSTITUTES[field]) for field in RuleSet._fields]
        cases += [(OpponentWorld, ruleset_opponents.OPPONENT_WORLDS[FOULPLAY_KEY], field, OPPONENT_SUBSTITUTES[field])
                  for field in OpponentWorld._fields]
        lookups = (('of April', lambda: rulesets.of(None, None), RuleSet, APRIL_BYTES, RuleSetError),
                   ('opponent_world', lambda: ruleset_opponents.opponent_world(*FOULPLAY_KEY), OpponentWorld, FOULPLAY_BYTES,
                    RuleSetOpponentError))
        for record_class, primer, field, value in cases:
            descriptor = vars(record_class)[field]
            (backing,) = gc.get_referents(vars(record_class))
            try:
                setattr(record_class, field, value)
                getattr(primer, field)
                backing[field] = descriptor
                with _registered(DEC_REV):
                    for name, lookup, kind, expected, error in lookups:
                        with self.subTest(case=f'{record_class.__name__}.{field}: {name}'):
                            try:
                                record = lookup()
                            except error:
                                continue
                            slots = tuple.__getitem__(record, slice(None))
                            self.assertTrue(all(_exactly(getattr(record, f), s) for f, s in zip(kind._fields, slots)))
                            schema = 'pokezero.ruleset.v1' if kind is RuleSet else 'pokezero.ruleset_opponent.v2'
                            self.assertEqual(_canonical(dict(zip(kind._fields, slots), schema=schema)), expected)
            finally:
                setattr(record_class, field, descriptor)   # also renews the attribute cache

    def test_a_re_initialised_digest_property_is_refused(self):
        for record_class, lookup, error in ((RuleSet, lambda: rulesets.get(APRIL), RuleSetError),
                                            (OpponentWorld, lambda: ruleset_opponents.opponent_world(*FOULPLAY_KEY),
                                             RuleSetOpponentError)):
            prop = vars(record_class)['sha256']
            original = prop.fget
            try:
                prop.__init__(lambda self: 'not the digest')
            except (TypeError, AttributeError):
                continue   # this interpreter does not allow it: nothing to refuse
            try:
                with _registered(DEC_REV):
                    self.assert_refused(f'{record_class.__name__}: lookup', lookup, error=error)
            finally:
                prop.__init__(original)
            self.assertIs(vars(record_class)['sha256'].fget, original)


class BoundTests(RefusalAssertions):
    """Opponent integers are bounded before they are compared, formatted or serialised; the module's own error always."""
    OUT_OF_BOUNDS = {'10**5000': 10 ** 5000, '-10**5000': -10 ** 5000, '0': 0, '-1': -1}

    def test_an_out_of_bounds_revision_is_refused_by_lookup(self):
        cases = dict(self.OUT_OF_BOUNDS, **{'MAX_REVISION + 1': ruleset_opponents.MAX_REVISION + 1})
        with _registered(DEC_REV):
            for label, revision in cases.items():
                self.assert_refused(label, lambda: ruleset_opponents.opponent_world(DEC, 'foulplay', revision),
                                    error=RuleSetOpponentError)
            self.assert_refused('MAX_REVISION (no record)',
                                lambda: ruleset_opponents.opponent_world(DEC, 'foulplay', ruleset_opponents.MAX_REVISION),
                                error=RuleSetOpponentError, text=f'revision {ruleset_opponents.MAX_REVISION}')

    def test_an_out_of_bounds_record_field_is_refused_by_every_method_and_lookup(self):
        good = ruleset_opponents.OPPONENT_WORLDS[FOULPLAY_KEY]
        cases = {f'revision {k}': good._replace(revision=v) for k, v in self.OUT_OF_BOUNDS.items()}
        cases.update({f'size {k}': good._replace(set_prediction_file_bytes=v) for k, v in self.OUT_OF_BOUNDS.items()})
        cases['revision MAX_REVISION + 1'] = good._replace(revision=ruleset_opponents.MAX_REVISION + 1)
        cases['size MAX_FILE_BYTES + 1'] = good._replace(set_prediction_file_bytes=ruleset_opponents.MAX_FILE_BYTES + 1)
        for label, record in cases.items():
            for method, call in (('identity', lambda r: r.identity()), ('sha256', lambda r: r.sha256), ('hash', hash),
                                 ('==', lambda r: r == good), ('!=', lambda r: r != good)):
                self.assert_refused(f'{label}: {method}', lambda: call(record), error=RuleSetOpponentError)
            with mock.patch.object(ruleset_opponents, '_RECORDS', (tuple(record),)), _registered(DEC_REV):
                self.assert_refused(f'{label}: opponent_world', lambda: ruleset_opponents.opponent_world(*FOULPLAY_KEY),
                                    error=RuleSetOpponentError)
        for label, record in (('revision MAX_REVISION', good._replace(revision=ruleset_opponents.MAX_REVISION)),
                              ('size MAX_FILE_BYTES', good._replace(set_prediction_file_bytes=ruleset_opponents.MAX_FILE_BYTES))):
            with self.subTest(case=label):
                self.assertEqual(len(record.sha256), 64)   # in bounds: an ordinary record


class PairUniquenessTests(RefusalAssertions):
    """The one-pair-one-name guard itself, with every record correctly pinned (no earlier check refuses)."""
    def tearDown(self):
        self.assert_every_lookup_pinned('after the patch is undone')

    def refused_with_pins(self, label, records):
        pins = tuple((values[0], _pin(RuleSet._fields, values, 'pokezero.ruleset.v1')) for values in records)
        with mock.patch.object(rulesets, '_RECORDS', records), mock.patch.object(rulesets, '_PINNED_SHA256', pins):
            for lookup in ('get April', 'of April'):
                self.assert_refused(f'{label}: {lookup}', self.every_lookup()[lookup],
                                    text='one record per name and per (set_source, mechanics_revision) pair')

    def test_a_second_correctly_pinned_name_for_a_registered_pair_is_refused(self):
        april, december = rulesets._RECORDS[:2]
        self.refused_with_pins("a second name for December's pair", (april, december, ('gen3rb-2026-13',) + december[1:]))
        self.refused_with_pins("a second name for April's pair", (april, december, ('gen3rb-2026-05',) + april[1:]))

    def test_the_same_name_with_another_pair_is_refused(self):
        april, december = rulesets._RECORDS[:2]
        other = december[:3] + (OTHER_REV,) + december[4:]
        self.refused_with_pins('December named twice, on two pairs', (april, december, other))


def state_probes(value):
    """Every ordinary way to ask an object for its state or a reduction, the parent class's included."""
    return {'__getstate__': lambda: value.__getstate__(), '__reduce__': lambda: value.__reduce__(),
            '__reduce_ex__(2)': lambda: value.__reduce_ex__(2), 'copy.copy': lambda: copy.copy(value),
            'copy.deepcopy': lambda: copy.deepcopy(value), 'pickle.dumps': lambda: pickle.dumps(value),
            'object.__getstate__': lambda: object.__getstate__(value),
            'object.__reduce_ex__(2)': lambda: object.__reduce_ex__(value, 2),
            'object.__reduce__': lambda: object.__reduce__(value)}


def assert_state_probes_leave_reads_working(test, cls, make, read, refusals):
    """For each probe, from a class without the slot-name cache: the probe either returns or raises one of
    ``refusals`` (a clean refusal of that operation), and afterwards ``read()`` still works and the class holds, at
    most, the exact empty cache."""
    for label, probe in state_probes(make()).items():
        with test.subTest(probe=label):
            if '__slotnames__' in vars(cls):
                delattr(cls, '__slotnames__')
            try:
                probe()
            except refusals:
                pass
            read()
            if '__slotnames__' in vars(cls):
                test.assertIs(type(vars(cls)['__slotnames__']), list)
                test.assertEqual(vars(cls)['__slotnames__'], [])


class SlotNameCacheTests(RefusalAssertions):
    """Copy, pickle and state probes on a record add the exact empty slot-name cache to its class; that one attribute
    is allowed, so lookups keep working. Anything else under that name is refused."""
    def tearDown(self):
        self.assert_every_lookup_pinned('after the probes')

    def test_state_probes_leave_lookups_working(self):
        for record_class, make in ((RuleSet, lambda: rulesets.get(APRIL)),
                                   (OpponentWorld, lambda: ruleset_opponents.OPPONENT_WORLDS[FOULPLAY_KEY])):
            assert_state_probes_leave_reads_working(self, record_class, make,
                                                    lambda: self.assert_every_lookup_pinned('after a probe'), (TypeError,))

    def test_a_cache_present_when_the_layout_was_taken_must_stay_empty(self):
        for record_class, module, make in ((RuleSet, rulesets, lambda: rulesets.get(APRIL)),
                                           (OpponentWorld, ruleset_opponents, lambda: ruleset_opponents.OPPONENT_WORLDS[FOULPLAY_KEY])):
            pickle.dumps(make())   # creates the empty cache on the class, if it is not there yet
            self.assertEqual(vars(record_class)['__slotnames__'], [])
            cache = vars(record_class)['__slotnames__']
            # As if the layout had been taken with the cache already present.
            with mock.patch.object(module, '_CLASS_LAYOUT', tuple(vars(record_class).items())), _registered(DEC_REV):
                self.assertEqual(_canonical(ruleset_opponents.opponent_world(*FOULPLAY_KEY).identity()), FOULPLAY_BYTES)
                cache.append('x')
                try:
                    self.assert_refused(f'{record_class.__name__}: a cache appended to: opponent_world',
                                        lambda: ruleset_opponents.opponent_world(*FOULPLAY_KEY), error=RuleSetOpponentError)
                    if record_class is RuleSet:
                        self.assert_refused('RuleSet: a cache appended to: get', lambda: rulesets.get(APRIL))
                finally:
                    cache.clear()

    def test_only_the_exact_empty_cache_is_allowed(self):
        class ListLike(list):
            pass
        for record_class in (RuleSet, OpponentWorld):
            for label, value in (('a non-empty cache', ['x']), ('a tuple', ()), ('a list subclass', ListLike()), ('None', None)):
                with mock.patch.object(record_class, '__slotnames__', value, create=True), _registered(DEC_REV):
                    self.assert_refused(f'{record_class.__name__}.__slotnames__ = {label}: opponent_world',
                                        lambda: ruleset_opponents.opponent_world(*FOULPLAY_KEY), error=RuleSetOpponentError)
                    if record_class is RuleSet:
                        self.assert_refused(f'RuleSet.__slotnames__ = {label}: get', lambda: rulesets.get(APRIL))


class AdversaryTests(unittest.TestCase):
    """Every public callable of both modules, classified with its exact parameters: a new or changed one fails here.
    No public function adds or replaces a record."""
    PUBLIC = {
        rulesets: {'RuleSetError': ('args',), 'RuleSet': tuple(APRIL_RECORD), 'get': ('name',),
                   'of': ('set_source', 'mechanics_revision')},
        ruleset_opponents: {'RuleSetOpponentError': ('args',),
                            'OpponentWorld': ('opponent', 'ruleset', 'revision', 'set_prediction_file_sha256',
                                              'set_prediction_file_bytes'),
                            'opponent_world': ('ruleset', 'opponent', 'revision')},
    }
    # The records' public attributes besides their fields; tuple's count and index read no identity.
    RECORD_METHODS = {'identity', 'sha256', 'count', 'index'}

    def test_every_public_callable_is_classified_with_its_exact_parameters(self):
        for module, expected in self.PUBLIC.items():
            found = {name: value for name, value in vars(module).items()
                     if not name.startswith('_') and callable(value) and getattr(value, '__module__', None) == module.__name__}
            self.assertEqual(sorted(found), sorted(expected))
            for name, value in found.items():
                if inspect.isclass(value) and issubclass(value, Exception):
                    continue
                with self.subTest(callable=name):
                    self.assertEqual(tuple(inspect.signature(value).parameters), expected[name])
        for record_class in (RuleSet, OpponentWorld):
            for dunder in ('__eq__', '__ne__', '__hash__'):
                self.assertIn(dunder, vars(record_class))
            public = {n for n in dir(record_class) if not n.startswith('_')} - set(record_class._fields)
            self.assertEqual(public, self.RECORD_METHODS)


class OpponentTests(RefusalAssertions):
    def test_the_foulplay_record_reproduces_its_pinned_bytes(self):
        self.assertEqual(hashlib.sha256(FOULPLAY_BYTES).hexdigest(), FOULPLAY_SHA256)
        self.assertEqual(len(FOULPLAY_BYTES), 233)
        record = ruleset_opponents.OPPONENT_WORLDS[FOULPLAY_KEY]
        self.assertEqual(_canonical(record.identity()), FOULPLAY_BYTES)
        self.assertEqual(record.sha256, FOULPLAY_SHA256)
        with _registered(DEC_REV):
            self.assertEqual(_canonical(ruleset_opponents.opponent_world(*FOULPLAY_KEY).identity()), FOULPLAY_BYTES)

    def test_the_registry_is_keyed_by_registered_rule_set_names_opponents_and_revisions(self):
        self.assertEqual(sorted(ruleset_opponents.OPPONENT_WORLDS), [FOULPLAY_KEY])
        for (name, opponent, revision), record in ruleset_opponents.OPPONENT_WORLDS.items():
            self.assertIn(name, rulesets.RULESETS)
            self.assertEqual((record.ruleset, record.opponent, record.revision), (name, opponent, revision))

    def test_lookup_follows_the_rule_set_and_names_the_revision(self):
        with _registered():
            self.assert_refused('December not declarable', lambda: ruleset_opponents.opponent_world(*FOULPLAY_KEY),
                                error=RuleSetOpponentError, text=f"rule set '{DEC}' is registered but not usable")
        with _registered(DEC_REV):
            self.assertEqual(ruleset_opponents.opponent_world(*FOULPLAY_KEY), ruleset_opponents.OPPONENT_WORLDS[FOULPLAY_KEY])
            for label, key in {'April has no opponent record': (APRIL, 'foulplay', 1),
                               'an unknown opponent': (DEC, 'other', 1),
                               'no later revision': (DEC, 'foulplay', 2),
                               'no revision 0': (DEC, 'foulplay', 0),
                               'a str-like opponent': (DEC, UserString('foulplay'), 1),
                               'an unknown rule set': ('gen3rb-2027-01', 'foulplay', 1),
                               'a str-like rule set': (UserString(DEC), 'foulplay', 1)}.items():
                self.assert_refused(label, lambda: ruleset_opponents.opponent_world(*key), error=RuleSetOpponentError)
            self.assert_refused('no later revision, by name', lambda: ruleset_opponents.opponent_world(DEC, 'foulplay', 2),
                                error=RuleSetOpponentError, text="has no record for opponent 'foulplay' revision 2")

    def test_a_record_naming_no_registered_rule_set_or_a_duplicate_key_is_refused(self):
        good = ruleset_opponents._RECORDS[0]
        orphan = (good[0], 'gen3rb-2027-01', 1, good[3], good[4])
        orphan_pin = (('gen3rb-2027-01', 'foulplay', 1), hashlib.sha256(_canonical(dict(
            zip(OpponentWorld._fields, orphan), schema='pokezero.ruleset_opponent.v2'))).hexdigest())
        cases = {'a rule set that is not registered': ((good, orphan), (*ruleset_opponents._PINNED_SHA256, orphan_pin)),
                 'one key twice': ((good, good), ruleset_opponents._PINNED_SHA256 * 2)}
        with _registered(DEC_REV):
            for label, (records, pins) in cases.items():
                with mock.patch.object(ruleset_opponents, '_RECORDS', records), \
                        mock.patch.object(ruleset_opponents, '_PINNED_SHA256', pins):
                    self.assert_refused(label, lambda: ruleset_opponents.opponent_world(*FOULPLAY_KEY),
                                        error=RuleSetOpponentError)


# Training, the engine and the ladder: modules that must never read either registry.
NEVER_READERS = ('src/pokezero/v2_trainer.py', 'src/pokezero/v5_run.py', 'src/pokezero/v5_training.py',
                 'src/pokezero/v5_worker.py', 'src/pokezero/websocket_ladder.py', 'gpu_engine/v2_fused.py',
                 'gpu_engine/transition.py', 'gpu_engine/entry.py', 'gpu_engine/v5_live_protocol.py')
# Every module allowed to import each registry. Evaluation code that reads a rule set is added here deliberately.
RULESET_READERS = {
    'src/pokezero/ruleset_opponents.py',
    'src/pokezero/evaluation_plan.py',
    'src/pokezero/v5_evaluation.py',        # _require_undeclared_checkout: reads the rule set's compiled-tree pin to authenticate the measured checkout
    'gpu_engine/v2_engine_eval_runner.py',  # the in-engine evaluator's declared path only
    'gpu_engine/mixture_evaluation.py',     # the target world of a cross-meta checkpoint's evaluation
    'gpu_engine/pin_gate.py',            # _engine_compiled_tree_pin: fidelity-harness input authentication, not engine execution or training
}
OPPONENT_READERS = set()


def _importers():
    """{module: set of repository files} for every .py under src, gpu_engine and scripts that imports it (any spelling of
    the import) or names it in a string (a dynamic import)."""
    found = {'rulesets': set(), 'ruleset_opponents': set()}
    for top in ('src', 'gpu_engine', 'scripts'):
        for path in sorted((REPO / top).rglob('*.py')):
            rel = path.relative_to(REPO).as_posix()
            tree = ast.parse(path.read_text(encoding='utf-8'))
            for node in ast.walk(tree):
                names = set()
                if type(node) is ast.Import:
                    names = {alias.name for alias in node.names}
                elif type(node) is ast.ImportFrom:
                    base = node.module or ''
                    names = {base} | {f'{base}.{alias.name}' if base else alias.name for alias in node.names}
                elif type(node) is ast.Constant and type(node.value) is str:
                    names = {node.value}
                for module in found:
                    if any(name == module or name.endswith('.' + module) for name in names):
                        found[module].add(rel)
    return found


class BoundaryTests(unittest.TestCase):
    def test_no_existing_module_reads_either_registry(self):
        importers = _importers()
        self.assertEqual(importers['rulesets'] - {'src/pokezero/rulesets.py'}, RULESET_READERS)
        self.assertEqual(importers['ruleset_opponents'] - {'src/pokezero/ruleset_opponents.py'}, OPPONENT_READERS)

    def test_training_the_engine_and_the_ladder_never_read_either_registry(self):
        importers = _importers()
        for path in NEVER_READERS:
            with self.subTest(path=path):
                self.assertTrue((REPO / path).is_file())
                self.assertNotIn(path, RULESET_READERS | OPPONENT_READERS)
                self.assertNotIn(path, importers['rulesets'] | importers['ruleset_opponents'])

    def test_the_rule_set_registry_never_reads_the_opponent_registry(self):
        self.assertNotIn('src/pokezero/rulesets.py', _importers()['ruleset_opponents'])

    def test_an_undeclared_archive_reads_as_april_and_its_contract_is_the_champions(self):
        import numpy as np
        from gpu_engine import v5_live_protocol as protocol
        from pokezero.live_protocol_actor import ActorContract
        metadata = {'schema': 'unit', 'self_moves': False}
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'actor.npz'
            np.savez(path, metadata_json=np.frombuffer(json.dumps(metadata).encode(), dtype=np.uint8))
            pair = (protocol.archive_set_source(path), protocol.archive_mechanics_revision(path))
        self.assertEqual(pair, (None, None))
        self.assertEqual(_canonical(rulesets.of(*pair).identity()), APRIL_BYTES)
        self.assertEqual(_canonical(ActorContract.for_set_source(*pair).identity()),
                         _canonical(ActorContract.champion().identity()))
        self.assertNotIn('set_source', ActorContract.champion().identity())
        self.assertNotIn('mechanics_revision', ActorContract.champion().identity())


if __name__ == '__main__':
    unittest.main()
