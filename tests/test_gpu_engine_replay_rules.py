"""The replay rule registry: exact records, bindings, typed refusals and independent source witnesses."""
from __future__ import annotations

import copy
import os
import pickle
import re
import subprocess
import unittest
from pathlib import Path

from pokezero import replay_rules as rr
from pokezero.replay_rules import ReplayRuleError, ReplayRules

CHAMPION = 'f76228a1354b5d0f307ca2d16101294ad3a2308b'
SUCCESSOR = '24c80eefdadc02bbcac1d3a3e69c9f89dad244f7'

# The expected records, written out independently of the registry's own table.
EXPECTED = {
    CHAMPION: dict(
        pressure_extra_pp='charged_to_called_move', white_herb_entry_drop='restored_after_entry',
        encore_without_queued_move='extra_turn', simultaneous_weather='sorted_switch_in',
        forecast_with_suppressor='reformed_on_switch_in', spikes_ko_replacement='other_entry_skipped',
        entry_ability_after_hazard_ko='targets_doomed_entrant', knocked_off_item='never_received',
        tied_switch_in_sorts='per_switcher_update', phazing_switch_in='phazed_via_queued_run_switch',
        sleep_skipped_time_refund='refund_at_switch_in', pursuit_faint_order='win_check_first',
        truant_state='clock_only', grudge_source='unless_source_fainted',
        hazard_ko_source_cleanup='post_switch_update'),
    SUCCESSOR: dict(
        pressure_extra_pp='charged_to_pp_bearing_caller', white_herb_entry_drop='restored_during_entry',
        encore_without_queued_move='no_extra_turn', simultaneous_weather='last_surviving_setter',
        forecast_with_suppressor='reformed_after_entry_hazard', spikes_ko_replacement='replacement_queued_behind_entry',
        entry_ability_after_hazard_ko='targets_replacement', knocked_off_item='stripped_on_switch_in',
        tied_switch_in_sorts='grouped_run_switch', phazing_switch_in='phazed_at_once_on_retained_speed',
        sleep_skipped_time_refund='refund_at_switch_out', pursuit_faint_order='bench_entry_first',
        truant_state='clock_and_volatile', grudge_source='unless_source_hp_zero',
        hazard_ko_source_cleanup='next_update'),
}
EXPECTED_SCOPES = dict(
    pressure_extra_pp='replayed', white_herb_entry_drop='engine-only', encore_without_queued_move='replayed',
    simultaneous_weather='engine-only', forecast_with_suppressor='replayed', spikes_ko_replacement='replayed',
    entry_ability_after_hazard_ko='replayed', knocked_off_item='replayed', tied_switch_in_sorts='engine-only',
    phazing_switch_in='engine-only', sleep_skipped_time_refund='replayed', pursuit_faint_order='engine-only',
    truant_state='replayed', grudge_source='unreachable', hazard_ko_source_cleanup='replayed')


class RecordTests(unittest.TestCase):
    def test_both_records_are_exactly_the_expected_values(self):
        self.assertEqual(rr.DESCRIBED_REVISIONS, (CHAMPION, SUCCESSOR))
        self.assertEqual(rr.FIELD_NAMES, tuple(EXPECTED[CHAMPION]))
        for revision, fields in EXPECTED.items():
            rules = rr.described_rules(revision)
            self.assertIs(type(rules), ReplayRules)
            self.assertEqual(rules.revision, revision)
            for name, value in fields.items():
                self.assertIs(type(getattr(rules, name)), str)
                self.assertEqual(getattr(rules, name), value, name)
            self.assertRegex(rules.digest, r'^[0-9a-f]{64}$')

    def test_every_field_differs_between_the_revisions_and_is_classed(self):
        for spec in rr.FIELDS:
            self.assertNotEqual(spec.values[CHAMPION], spec.values[SUCCESSOR], spec.name)
            self.assertEqual(spec.scope, EXPECTED_SCOPES[spec.name], spec.name)

    def test_the_two_digests_differ_and_cover_every_field(self):
        a, s = rr.described_rules(CHAMPION), rr.described_rules(SUCCESSOR)
        self.assertNotEqual(a.digest, s.digest)
        self.assertEqual(rr.payload(a)['fields'], EXPECTED[CHAMPION])

    def test_records_are_interned_and_immutable(self):
        a = rr.described_rules(CHAMPION)
        self.assertIs(rr.described_rules(CHAMPION), a)
        self.assertIs(copy.copy(a), a)
        self.assertIs(copy.deepcopy(a), a)
        self.assertIs(pickle.loads(pickle.dumps(a)), a)
        for attempt in (lambda: setattr(a, 'revision', SUCCESSOR), lambda: setattr(a, 'x', 1),
                        lambda: setattr(ReplayRules, 'pressure_extra_pp', None),
                        lambda: delattr(ReplayRules, 'revision')):
            with self.assertRaises((AttributeError, TypeError)):
                attempt()
        self.assertTrue(a)

    def test_no_construction_or_subclassing(self):
        with self.assertRaises(TypeError):
            ReplayRules()
        with self.assertRaises(TypeError):
            ReplayRules((CHAMPION,))
        with self.assertRaises(TypeError):
            class Sub(ReplayRules):
                pass
        with self.assertRaises(TypeError):
            type(ReplayRules)('Again', (tuple,), {})

        class Meta(type):
            pass
        with self.assertRaises(TypeError):
            Meta('Other', (ReplayRules,), {})

    def test_tuple_semantics_are_refused(self):
        a = rr.described_rules(CHAMPION)
        for attempt in (lambda: len(a), lambda: a[0], lambda: list(a), lambda: CHAMPION in a, lambda: a < a,
                        lambda: a + a, lambda: a.index(CHAMPION), lambda: a.count(CHAMPION)):
            with self.assertRaises(TypeError):
                attempt()

    def test_forged_and_malformed_records_are_refused_by_every_reader(self):
        real = rr.described_rules(CHAMPION)
        values = tuple(tuple.__iter__(real))

        class StrSub(str):
            pass
        forged = [
            tuple.__new__(ReplayRules, values),                                   # a copy, not the record
            tuple.__new__(ReplayRules, (StrSub(CHAMPION),) + values[1:]),         # str-subclass revision
            tuple.__new__(ReplayRules, values[:-1]),                              # wrong arity
            tuple.__new__(ReplayRules, (True,) + values[1:]),                     # bool for a str
            values,                                                               # a plain tuple
        ]
        for value in forged:
            with self.assertRaises(ReplayRuleError):
                rr.validated(value)
            if type(value) is ReplayRules:
                with self.assertRaises(ReplayRuleError):
                    value.pressure_extra_pp
                with self.assertRaises(ReplayRuleError):
                    hash(value)
                with self.assertRaises(ReplayRuleError):
                    value == real
                with self.assertRaises(ReplayRuleError):
                    real == value
            else:
                self.assertFalse(real == value)

    def test_equality_and_hash_are_identity(self):
        a, s = rr.described_rules(CHAMPION), rr.described_rules(SUCCESSOR)
        self.assertEqual(a, a)
        self.assertNotEqual(a, s)
        self.assertEqual(len({a, rr.described_rules(CHAMPION), s}), 2)
        self.assertFalse(a == tuple(tuple.__iter__(a)))

    def test_revisions_must_be_exact_registered_strings(self):
        class StrSub(str):
            pass
        for bad in (None, CHAMPION.upper(), CHAMPION[:8], StrSub(CHAMPION), b'f76228a1', 1, True,
                    'f' * 40):
            with self.assertRaises(ReplayRuleError):
                rr.described_rules(bad)


def _landed_parts():
    """The stack parts this tree declares landed (tests/replay_rule_enrolment.LANDED_PARTS; the enrolment test checks
    the declaration against the tree's own signals)."""
    from tests import replay_rule_enrolment
    return tuple(getattr(replay_rule_enrolment, 'LANDED_PARTS', ()))


def _successor_contract():
    """A world contract on the successor revision, built the way this tree builds one. A tree that can declare
    mechanics declares it, with the set source that goes with those mechanics; a tree that cannot (no
    `mechanics_revision` parameter) replaces the champion contract's revision."""
    import inspect
    from dataclasses import replace
    from pokezero.live_protocol_actor import ActorContract
    declare = getattr(ActorContract, 'for_set_source', None)
    if declare is not None and 'mechanics_revision' in inspect.signature(declare).parameters:
        try:
            return declare('sets-' + SUCCESSOR[:8], mechanics_revision=SUCCESSOR)
        except Exception as refusal:
            # A tree with the declaration API but without the successor registered refuses to declare it. That is
            # the stronger refusal; it is allowed only before part 1 lands, and the contract is then built by
            # replacement so the registry's own refusal is checked too.
            if 'part 1' in _landed_parts() or 'no declarable mechanics revision' not in str(refusal):
                raise
    return replace(ActorContract.champion(), showdown_revision=SUCCESSOR)


def _identifiers(text):
    """The identifiers a module defines or uses, read from its syntax tree; string literals are not identifiers."""
    import ast
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return set()
    out = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            out.add(node.id)
        elif isinstance(node, ast.Attribute):
            out.add(node.attr)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            out.add(node.name)
        elif isinstance(node, ast.arg):
            out.add(node.arg)
        elif isinstance(node, ast.keyword) and node.arg:
            out.add(node.arg)
        elif isinstance(node, ast.alias):
            out.add(node.asname or node.name.split('.')[-1])
    return out


class DistinctValueTests(unittest.TestCase):
    def _clashes(self, identifiers):
        return sorted(c for spec in rr.FIELDS for c in spec.choices if c in identifiers)

    def test_no_rule_value_is_an_identifier_of_the_engine_or_its_trackers(self):
        """A rule value never spells a state leaf, a field, a function or an argument name, so the structural
        guard reads a comparison against it as a rule comparison and nothing else. A value written as a compared
        string literal is the accepted reading form and is not an identifier."""
        from pathlib import Path
        root = Path(__file__).resolve().parents[1]
        names = set()
        for top in ('gpu_engine', 'src/pokezero'):
            for path in (root / top).rglob('*.py'):
                if path.name != 'replay_rules.py':
                    names |= _identifiers(path.read_text(errors='replace'))
        self.assertEqual(self._clashes(names), [])

    def test_a_value_spelled_as_an_identifier_is_found(self):
        value = rr.FIELDS[0].choices[0]
        self.assertEqual(self._clashes(_identifiers(f'def {value}(state):\n    return state\n')), [value])
        self.assertEqual(self._clashes(_identifiers(f'x = state.{value}\n')), [value])

    def test_a_value_compared_as_a_string_literal_is_not_an_identifier(self):
        spec = rr.FIELDS[0]
        text = f"def f(rules):\n    return rules.{spec.name} == {spec.choices[1]!r}\n"
        self.assertEqual(self._clashes(_identifiers(text)), [])


class SpecificationMutationTests(unittest.TestCase):
    """Every route that would change a record's specification after import is refused, at once or at use."""

    def _refused_at_use(self):
        record = rr._RECORDS[CHAMPION]
        for use in (lambda: rr.payload(record), rr.engine_rules, lambda: rr.described_rules(CHAMPION),
                    lambda: rr.described_rules(SUCCESSOR), lambda: pickle.loads(pickle.dumps(record))):
            with self.assertRaises(ReplayRuleError):
                use()

    def _restored(self):
        rr.payload(rr.described_rules(CHAMPION))
        rr.engine_rules()

    def test_read_only_containers_refuse_direct_writes_and_deletes(self):
        spec = rr.SPECS['pressure_extra_pp']
        with self.assertRaises(TypeError):
            spec.values[CHAMPION] = 'charged_to_pp_bearing_caller'
        with self.assertRaises(TypeError):
            del spec.values[CHAMPION]
        with self.assertRaises(TypeError):
            spec.sources[CHAMPION] = ()
        with self.assertRaises(TypeError):
            rr.SPECS['pressure_extra_pp'] = spec
        with self.assertRaises(TypeError):
            del rr.SPECS['pressure_extra_pp']
        for name in ('values', 'sources', 'markers', 'summary', 'scope', 'choices', 'name'):
            with self.assertRaises(AttributeError):
                setattr(spec, name, None)
            with self.assertRaises(AttributeError):
                delattr(spec, name)
        for target, name in ((spec.markers, 'names'), (spec.sources[CHAMPION][0], 'path')):
            with self.assertRaises(AttributeError):
                setattr(target, name, 'x')
            with self.assertRaises(AttributeError):
                delattr(target, name)
        self.assertIs(type(spec.sources[CHAMPION]), tuple)
        self.assertIs(type(spec.markers.names), tuple)

    def _swap(self, obj, name, value):
        old = object.__getattribute__(obj, name)
        object.__setattr__(obj, name, value)
        return lambda: object.__setattr__(obj, name, old)

    def test_a_nested_value_changed_behind_the_read_only_view_is_refused_at_use(self):
        spec = rr.SPECS['pressure_extra_pp']
        undo = self._swap(spec, 'values', {CHAMPION: 'charged_to_pp_bearing_caller', SUCCESSOR: 'charged_to_pp_bearing_caller'})
        try:
            self._refused_at_use()
        finally:
            undo()
        self._restored()

    def test_sources_changed_behind_the_read_only_view_are_refused_at_use(self):
        spec = rr.SPECS['knocked_off_item']
        undo = self._swap(spec, 'sources', {CHAMPION: (), SUCCESSOR: ()})
        try:
            self._refused_at_use()
        finally:
            undo()
        self._restored()

    def test_metadata_changes_are_refused_at_use(self):
        spec = rr.SPECS['truant_state']
        for name, value in (('summary', 'changed'), ('scope', 'engine-only'), ('choices', ('a', 'b')),
                            ('markers', rr.Markers(names=('x',)))):
            undo = self._swap(spec, name, value)
            try:
                self._refused_at_use()
            finally:
                undo()
        undo = self._swap(spec.markers, 'names', ('other',))
        try:
            self._refused_at_use()
        finally:
            undo()
        self._restored()

    def test_deleting_an_attribute_is_refused_at_use(self):
        spec = rr.SPECS['grudge_source']
        old = spec.summary
        object.__delattr__(spec, 'summary')
        try:
            self._refused_at_use()
        finally:
            object.__setattr__(spec, 'summary', old)
        self._restored()

    def test_rebinding_the_module_tables_is_refused_at_use(self):
        old = rr.SPECS
        rr.SPECS = {name: spec for name, spec in old.items()}
        try:
            self._refused_at_use()
        finally:
            rr.SPECS = old
        self._restored()


class BindingTests(unittest.TestCase):
    def test_engine_binding_takes_no_argument_and_names_the_engine_revision(self):
        self.assertIs(rr.engine_rules(), rr.described_rules(rr.ENGINE_REVISION))
        with self.assertRaises(TypeError):
            rr.engine_rules(SUCCESSOR)

    def test_the_engine_revision_follows_the_landed_parts(self):
        # The engine's mechanics move with the engine pin (part 1). Before it lands they are the champion's.
        if 'part 1' in _landed_parts():
            self.assertEqual(rr.ENGINE_REVISION, SUCCESSOR)
            from gpu_engine.mechanics_pin import ENGINE_MECHANICS_REVISION
            self.assertEqual(ENGINE_MECHANICS_REVISION, rr.ENGINE_REVISION)
        else:
            self.assertEqual(rr.ENGINE_REVISION, CHAMPION)
        from gpu_engine import engine_request_source
        self.assertEqual(engine_request_source.SHOWDOWN, rr.ENGINE_REVISION)

    def test_world_binding_reads_only_an_authenticated_contract(self):
        from pokezero.live_protocol_actor import ActorContract
        contract = ActorContract.champion()
        self.assertEqual(contract.showdown_revision, CHAMPION)
        self.assertIs(rr.world_rules(contract), rr.described_rules(CHAMPION))
        for bad in (CHAMPION, {'showdown_revision': CHAMPION}, None):
            with self.assertRaises(ReplayRuleError):
                rr.world_rules(bad)

        class Lookalike:
            showdown_revision = CHAMPION
        with self.assertRaises(ReplayRuleError):
            rr.world_rules(Lookalike())

    def test_the_admitted_worlds_follow_the_landed_parts(self):
        # Before part 1 lands only the champion's world is admitted. Once it lands, exactly the two described worlds
        # are, and nothing else.
        other = _successor_contract()
        self.assertEqual(other.showdown_revision, SUCCESSOR)
        if 'part 1' in _landed_parts():
            self.assertEqual(set(rr.ADMITTED_WORLD_REVISIONS), {CHAMPION, SUCCESSOR})
            self.assertEqual(len(rr.ADMITTED_WORLD_REVISIONS), 2)
            self.assertIs(rr.world_rules(other), rr.described_rules(SUCCESSOR))
        else:
            self.assertEqual(rr.ADMITTED_WORLD_REVISIONS, (CHAMPION,))
            with self.assertRaises(ReplayRuleError):
                rr.world_rules(other)
        from dataclasses import replace
        from pokezero.live_protocol_actor import ActorContract
        try:
            unknown = replace(ActorContract.champion(), showdown_revision='0' * 40)
        except ValueError:
            return                              # the tree refuses an unknown revision at construction already
        with self.assertRaises(ReplayRuleError):
            rr.world_rules(unknown)


def _normalised(text):
    return re.sub(r'\s+', ' ', text)


def _root_head(root):
    try:
        return subprocess.run(['git', '-C', str(root), 'rev-parse', 'HEAD'], check=True, capture_output=True,
                              text=True, timeout=60).stdout.strip()
    except Exception:
        return None


class SourceWitnessTests(unittest.TestCase):
    """Each record value is established by the simulator source at that revision, not by our code."""

    def _roots(self):
        roots = {}
        for variable in ('POKEZERO_SHOWDOWN_ROOT', 'POKEZERO_ENGINE_SHOWDOWN_ROOT'):
            root = os.environ.get(variable)
            if root and Path(root).is_dir():
                head = _root_head(root)
                if head in rr.DESCRIBED_REVISIONS:
                    roots[head] = Path(root)
        return roots

    def test_every_source_statement_holds_at_each_available_revision(self):
        """Each statement holds at its own revision. With both checkouts, each field also has a statement that is
        true at one revision and false at the other."""
        roots = self._roots()
        if not roots:
            self.skipTest('no Showdown checkout at a described revision')
        checked = 0
        for spec in rr.FIELDS:
            distinguishing = 0
            for revision, statements in spec.sources.items():
                root = roots.get(revision)
                other = roots.get(next(r for r in rr.DESCRIBED_REVISIONS if r != revision))
                for statement in statements:
                    if root is not None:
                        text = _normalised((root / statement.path).read_text())
                        self.assertEqual(_normalised(statement.text) in text, statement.present,
                                         f'{spec.name} at {revision[:8]}: {statement.path}: {statement.text!r}')
                        checked += 1
                    if other is not None:
                        there = _normalised(statement.text) in _normalised((other / statement.path).read_text())
                        distinguishing += there != statement.present
            if len(roots) == 2:
                self.assertGreater(distinguishing, 0, spec.name)
        self.assertGreater(checked, 0)

if __name__ == '__main__':
    unittest.main()
