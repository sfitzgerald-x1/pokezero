"""Rule sets (pokezero.rulesets) and their opponent facts (pokezero.ruleset_opponents).

Oracles independent of the modules under test:
- The December rule set's and its Foul Play record's canonical bytes and sha256 are written out here, pinned before the
  modules existed.
- The April record's compiled simulator tree is the one the repository's own simulator certification records for the
  champion's Showdown revision (gpu_engine/move_proofs), read here from that file.
- The December mechanics revision is not declarable on this tree yet; tests register it the way the declared-binding
  tests register a stand-in revision (mechanics_revision.DECLARABLE patched), never by editing the registry.
"""
import ast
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
FOULPLAY_BYTES = (b'{"opponent":"foulplay","ruleset":"gen3rb-2026-12","schema":"pokezero.ruleset_opponent.v1",'
                  b'"set_prediction_file_bytes":87194,'
                  b'"set_prediction_file_sha256":"29d2047e869b05d083cee48716fe8bb5ac14a925c8f7cfc6aa3d7143562a4302"}')
FOULPLAY_SHA256 = '67f874f0b407cdd78506f76f9838c9fa4f26134ff58cebef8fb26ef114fc91b3'
APRIL_RECORD = dict(name=APRIL, format='gen3randombattle', set_source=None, mechanics_revision=None,
                    simulator_compiled_tree_sha256='d22c0cc51aa32b983c2946108834418e824b0056a727e121e19dc56919350a01',
                    team_builder='gpu_engine/regenerate_packed.cjs')


def _registered(*revisions):
    return mock.patch.object(mechanics_revision, 'DECLARABLE', tuple(revisions))


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=True).encode()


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
                self.fail(f'{label}: raised {type(other).__name__}, not {error.__name__}: {other}')
            self.fail(f'{label}: returned {value!r} instead of refusing')


class RegisteredValueTests(unittest.TestCase):
    def test_the_december_record_reproduces_its_pinned_bytes(self):
        record = rulesets.RULESETS[DEC]
        self.assertEqual(_canonical(record.identity()), DECEMBER_BYTES)
        self.assertEqual(hashlib.sha256(DECEMBER_BYTES).hexdigest(), DECEMBER_SHA256)
        self.assertEqual(record.sha256, DECEMBER_SHA256)
        with _registered(DEC_REV):
            self.assertEqual(_canonical(rulesets.get(DEC).identity()), DECEMBER_BYTES)

    def test_the_april_record_is_the_champions_world(self):
        record = rulesets.RULESETS[APRIL]
        self.assertEqual(record.identity(), dict(APRIL_RECORD, schema='pokezero.ruleset.v1'))
        proof = json.loads((REPO / 'gpu_engine/move_proofs/swift.json').read_text())['provenance']['simulator']
        self.assertEqual(proof['showdown_commit'], CHAMPION_REV)
        self.assertEqual(proof['showdown_commit'], mechanics_revision.champion_revision())
        self.assertEqual(record.simulator_compiled_tree_sha256, proof['compiled_tree'])

    def test_every_record_names_its_key_and_a_repository_team_builder(self):
        self.assertEqual(sorted(rulesets.RULESETS), [APRIL, DEC])
        for name, record in rulesets.RULESETS.items():
            with self.subTest(name=name):
                self.assertEqual(record.name, name)
                self.assertEqual(record.format, 'gen3randombattle')
                self.assertTrue((REPO / record.team_builder).is_file())

    def test_the_december_pair_is_the_declared_lineage_and_revision(self):
        record = rulesets.RULESETS[DEC]
        self.assertEqual((record.set_source, record.mechanics_revision), (DEC_SETS, DEC_REV))
        self.assertEqual(set_source.lineage(DEC_SETS).pin, DEC_SETS)


class LookupTests(RefusalAssertions):
    def test_the_undeclared_pair_is_april(self):
        self.assertIs(rulesets.of(None, None), rulesets.RULESETS[APRIL])
        self.assertIs(rulesets.get(APRIL), rulesets.RULESETS[APRIL])
        with _registered(DEC_REV):
            self.assertIs(rulesets.of(None, None), rulesets.RULESETS[APRIL])

    def test_every_record_is_found_by_its_own_pair_once_its_revision_is_declarable(self):
        with _registered(DEC_REV):
            for name, record in rulesets.RULESETS.items():
                with self.subTest(name=name):
                    self.assertIs(rulesets.of(record.set_source, record.mechanics_revision), record)
                    self.assertIs(rulesets.get(name), record)
                    mechanics_revision.require_supported(record.set_source, record.mechanics_revision, context='unit')

    def test_december_is_refused_by_name_until_its_revision_is_declarable(self):
        self.assertEqual(mechanics_revision.DECLARABLE, ())
        self.assert_refused('get', lambda: rulesets.get(DEC), text=f"rule set '{DEC}' is registered but not usable")
        self.assert_refused('of', lambda: rulesets.of(DEC_SETS, DEC_REV), text='the declared pair is not admitted')

    def test_a_pair_with_no_record_is_refused_by_name(self):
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
            self.assert_refused(label, lambda: rulesets.get(name), text='no rule set named')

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
        with _registered(DEC_REV):
            december = rulesets.get(DEC)
            contract = ActorContract.for_set_source(december.set_source, december.mechanics_revision)
            self.assertEqual((contract.set_source, contract.mechanics_revision, contract.showdown_revision),
                             (DEC_SETS, DEC_REV, DEC_REV))


class ImmutableRecordTests(RefusalAssertions):
    def setUp(self):
        self.record = rulesets.RULESETS[DEC]
        self.values = tuple(self.record)

    def tearDown(self):
        self.assertEqual(tuple(rulesets.RULESETS[DEC]), self.values)
        self.assertEqual(rulesets.RULESETS[DEC].sha256, DECEMBER_SHA256)

    def test_no_shared_reference_can_change_it(self):
        with self.assertRaises(TypeError):
            vars(self.record).update(set_source=None)
        with self.assertRaises(AttributeError):
            self.record.set_source = None
        with self.assertRaises(AttributeError):
            object.__setattr__(self.record, 'set_source', None)
        with self.assertRaises(TypeError):
            self.record[2] = None
        try:
            self.record.__init__(*(['x'] * len(self.values)))
        except TypeError:
            pass

    def test_a_registered_name_cannot_be_overridden_or_added(self):
        for target, key in ((rulesets.RULESETS, DEC), (rulesets.RULESETS, 'gen3rb-2027-01'),
                            (ruleset_opponents.OPPONENT_WORLDS, DEC), (ruleset_opponents.OPPONENT_WORLDS[DEC], 'foulplay')):
            with self.subTest(key=key), self.assertRaises(TypeError):
                target[key] = self.record
        with self.assertRaises(AttributeError):
            rulesets.RULESETS.update({})
        # No public function adds or replaces an entry: AdversaryTests lists every public callable (get and of only).

    def test_an_omitted_field_fails(self):
        fields = dict(APRIL_RECORD)
        fields.pop('team_builder')
        with self.assertRaises(TypeError):
            RuleSet(**fields)


def _good_records():
    return rulesets.RULESETS[APRIL], rulesets.RULESETS[DEC]


def malformed_records():
    """Records that are not intact (the class, length, a field's type or value): every reader and every method refuses."""
    _, good = _good_records()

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
           'a name with a space': lambda: good._replace(name='gen3 rb'),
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
        out[f'a bool {field}'] = lambda f=field: good._replace(**{f: True})
        out[f'an int {field}'] = lambda f=field: good._replace(**{f: 1})
        if field not in ('set_source', 'mechanics_revision'):
            out[f'None for {field}'] = lambda f=field: good._replace(**{f: None})
    return out


def registry_refused_records():
    """Intact records the registry refuses: what they name is not registered or not allowed."""
    _, good = _good_records()
    return {'an unregistered set source': lambda: good._replace(set_source='sets-00000000'),
            "the default set source's name": lambda: good._replace(set_source='pinned'),
            "the champion's revision spelled out": lambda: good._replace(mechanics_revision=CHAMPION_REV),
            'the default set source on a declared revision': lambda: good._replace(set_source=None),
            'another name than its key': lambda: good._replace(name='gen3rb-2026-13')}


class MalformedRecordTests(RefusalAssertions):
    def readers(self):
        return {'get': lambda: rulesets.get(DEC), 'of (the December pair)': lambda: rulesets.of(DEC_SETS, DEC_REV),
                'of (April)': lambda: rulesets.of(None, None),
                'opponent_world': lambda: ruleset_opponents.opponent_world(DEC, 'foulplay')}

    def test_every_reader_refuses_a_registry_holding_a_malformed_record(self):
        april, _ = _good_records()
        cases = dict(malformed_records(), **registry_refused_records())
        with _registered(DEC_REV):
            for label, make in cases.items():
                registry = MappingProxyType({APRIL: april, DEC: make()})
                with mock.patch.object(rulesets, 'RULESETS', registry):
                    for reader, call in self.readers().items():
                        error = RuleSetOpponentError if reader == 'opponent_world' else RuleSetError
                        self.assert_refused(f'{reader} <- {label}', call, error=error)

    def test_a_malformed_registry_is_refused(self):
        april, december = _good_records()
        registries = {'a plain dict': {APRIL: april, DEC: december},
                      'a non-str key': MappingProxyType({APRIL: april, DEC: december, 3: december}),
                      'two records for one pair': MappingProxyType({APRIL: april, DEC: december,
                                                                    'gen3rb-2026-13': december._replace(name='gen3rb-2026-13')}),
                      'two undeclared records': MappingProxyType({APRIL: april, 'gen3rb-2026-05': april._replace(name='gen3rb-2026-05')}),
                      'no undeclared record': MappingProxyType({DEC: december})}
        with _registered(DEC_REV):
            for label, registry in registries.items():
                with mock.patch.object(rulesets, 'RULESETS', registry):
                    self.assert_refused(f'get <- {label}', lambda: rulesets.get(DEC))
                    self.assert_refused(f'of <- {label}', lambda: rulesets.of(None, None))

    def test_the_records_own_methods_refuse_every_malformed_record(self):
        for label, make in malformed_records().items():
            for method, call in (('identity', lambda r: r.identity()), ('sha256', lambda r: r.sha256),
                                 ('hash', hash)):
                self.assert_refused(f'{method} <- {label}', lambda: call(make()))

    def test_equality_refuses_every_malformed_record_in_both_directions(self):
        _, good = _good_records()
        for label, make in malformed_records().items():
            self.assert_refused(f'good == {label}', lambda: good == make())
            self.assert_refused(f'{label} == good', lambda: make() == good)
            self.assert_refused(f'good != {label}', lambda: good != make())
            self.assert_refused(f'{label} != good', lambda: make() != good)
            self.assert_refused(f'dictionary lookup with {label}', lambda: {good: 'registered'}.get(make()))
        self.assertTrue(good == RuleSet(**dict(good._asdict())))
        self.assertEqual(hash(good), hash(RuleSet(**dict(good._asdict()))))
        self.assertFalse(good == rulesets.RULESETS[APRIL])
        self.assertFalse(good == DEC)
        self.assert_refused('good == a plain tuple', lambda: good == tuple(good))

    RECEIVER_CALLS = {'identity': lambda r: RuleSet.identity(r), 'sha256': lambda r: RuleSet.sha256.fget(r),
                      '__eq__ (receiver)': lambda r: RuleSet.__eq__(r, rulesets.RULESETS[DEC]),
                      '__ne__ (receiver)': lambda r: RuleSet.__ne__(r, rulesets.RULESETS[DEC]),
                      '__eq__ (operand)': lambda r: RuleSet.__eq__(rulesets.RULESETS[DEC], r),
                      '__ne__ (operand)': lambda r: RuleSet.__ne__(rulesets.RULESETS[DEC], r),
                      '__hash__': lambda r: RuleSet.__hash__(r)}

    def test_every_method_refuses_a_foreign_receiver_called_unbound(self):
        _, good = _good_records()
        for label, receiver in (('a plain tuple of the fields', tuple(good)), ('None', None), ('a list', list(good))):
            for method, call in self.RECEIVER_CALLS.items():
                if method.endswith('(operand)') and label != 'a plain tuple of the fields':
                    continue   # a value that is not tuple-derived compares unequal by design
                self.assert_refused(f'{method} <- {label}', lambda: call(receiver))

    def test_an_overriding_subclass_gets_nothing_through_an_inherited_method(self):
        _, good = _good_records()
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


class AdversaryTests(unittest.TestCase):
    """Every public callable of both modules, classified with its exact parameters: a new or changed one fails here."""
    PUBLIC = {
        rulesets: {'RuleSetError': ('args',), 'RuleSet': tuple(APRIL_RECORD), 'get': ('name',),
                   'of': ('set_source', 'mechanics_revision')},
        ruleset_opponents: {'RuleSetOpponentError': ('args',),
                            'OpponentWorld': ('opponent', 'ruleset', 'set_prediction_file_sha256', 'set_prediction_file_bytes'),
                            'opponent_world': ('ruleset', 'opponent')},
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
        record = ruleset_opponents.OPPONENT_WORLDS[DEC]['foulplay']
        self.assertEqual(_canonical(record.identity()), FOULPLAY_BYTES)
        self.assertEqual(hashlib.sha256(FOULPLAY_BYTES).hexdigest(), FOULPLAY_SHA256)
        self.assertEqual(record.sha256, FOULPLAY_SHA256)

    def test_the_registry_is_keyed_by_registered_rule_set_names(self):
        self.assertEqual(sorted(ruleset_opponents.OPPONENT_WORLDS), [DEC])
        for name, worlds in ruleset_opponents.OPPONENT_WORLDS.items():
            self.assertIn(name, rulesets.RULESETS)
            for opponent, record in worlds.items():
                self.assertEqual((record.opponent, record.ruleset), (opponent, name))

    def test_lookup_follows_the_rule_set(self):
        self.assert_refused('December, revision not declarable', lambda: ruleset_opponents.opponent_world(DEC, 'foulplay'),
                            error=RuleSetOpponentError, text='registered but not usable')
        with _registered(DEC_REV):
            self.assertIs(ruleset_opponents.opponent_world(DEC, 'foulplay'), ruleset_opponents.OPPONENT_WORLDS[DEC]['foulplay'])
            for label, (ruleset, opponent) in {'April has no opponent record': (APRIL, 'foulplay'),
                                               'an unknown opponent': (DEC, 'other'),
                                               'a str-like opponent': (DEC, UserString('foulplay')),
                                               'an unknown rule set': ('gen3rb-2027-01', 'foulplay'),
                                               'a str-like rule set': (UserString(DEC), 'foulplay')}.items():
                self.assert_refused(label, lambda: ruleset_opponents.opponent_world(ruleset, opponent), error=RuleSetOpponentError)

    def test_a_malformed_opponent_registry_is_refused(self):
        good = ruleset_opponents.OPPONENT_WORLDS[DEC]['foulplay']

        class Sub(OpponentWorld):
            pass
        records = {'a bool size': good._replace(set_prediction_file_bytes=True),
                   'a float size': good._replace(set_prediction_file_bytes=87194.0),
                   'a zero size': good._replace(set_prediction_file_bytes=0),
                   'a str-like digest': good._replace(set_prediction_file_sha256=UserString(good.set_prediction_file_sha256)),
                   'an upper-case digest': good._replace(set_prediction_file_sha256=good.set_prediction_file_sha256.upper()),
                   'another rule set': good._replace(ruleset=APRIL), 'an unknown opponent': good._replace(opponent='other'),
                   'a subclass': tuple.__new__(Sub, tuple(good)), 'over-long': tuple.__new__(OpponentWorld, (*good, 'x')),
                   'shortened': tuple.__new__(OpponentWorld, tuple(good)[:-1])}
        registries = {f'a record with {label}': MappingProxyType({DEC: MappingProxyType({'foulplay': record})})
                      for label, record in records.items()}
        registries.update({'a plain dict': {DEC: MappingProxyType({'foulplay': good})},
                           'a plain inner dict': MappingProxyType({DEC: {'foulplay': good}}),
                           'an empty inner mapping': MappingProxyType({DEC: MappingProxyType({})}),
                           'a key that is not a rule set': MappingProxyType({DEC: MappingProxyType({'foulplay': good}),
                                                                             'gen3rb-2027-01': MappingProxyType({'foulplay': good})})})
        with _registered(DEC_REV):
            for label, registry in registries.items():
                with mock.patch.object(ruleset_opponents, 'OPPONENT_WORLDS', registry):
                    self.assert_refused(label, lambda: ruleset_opponents.opponent_world(DEC, 'foulplay'),
                                        error=RuleSetOpponentError)
        for label, record in records.items():
            if label not in ('another rule set',):
                self.assert_refused(f'identity <- {label}', lambda: record.identity(), error=RuleSetOpponentError)


# Training, the engine and the ladder: modules that must never read either registry.
NEVER_READERS = ('src/pokezero/v2_trainer.py', 'src/pokezero/v5_run.py', 'src/pokezero/v5_training.py',
                 'src/pokezero/v5_worker.py', 'src/pokezero/websocket_ladder.py', 'gpu_engine/v2_fused.py',
                 'gpu_engine/transition.py', 'gpu_engine/entry.py', 'gpu_engine/v5_live_protocol.py')
# Every module allowed to import each registry. Evaluation code that reads a rule set is added here deliberately.
RULESET_READERS = {'src/pokezero/ruleset_opponents.py'}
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
        self.assertIs(rulesets.of(*pair), rulesets.RULESETS[APRIL])
        self.assertEqual(_canonical(ActorContract.for_set_source(*pair).identity()),
                         _canonical(ActorContract.champion().identity()))
        self.assertNotIn('set_source', ActorContract.champion().identity())
        self.assertNotIn('mechanics_revision', ActorContract.champion().identity())


if __name__ == '__main__':
    unittest.main()
