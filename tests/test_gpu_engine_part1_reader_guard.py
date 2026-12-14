"""Structural guard for the part-1 readers of pressure_extra_pp and encore_without_queued_move.

A migrated reader reads its rule from the replay-rule registry exactly once and keeps no rule of its own:
- in code (docstrings and comments excluded), no simulator revision literal;
- none of the former rule tables or their fields;
- exactly one read of the registry field it replays.
A reader that only passes rules on (a wire fold) reads the field nowhere.
The behavioural witness at both revisions is tests/test_gpu_engine_part1_replay_witness.py.
"""
from __future__ import annotations

import ast
from pathlib import Path
import re
import unittest

ROOT = Path(__file__).resolve().parents[1]
PRESSURE, ENCORE, KNOCKED = 'pressure_extra_pp', 'encore_without_queued_move', 'knocked_off_item'

# reader -> {registry field: reads in code}
READERS = {
    'src/pokezero/belief.py': {PRESSURE: 1, ENCORE: 0},
    'src/pokezero/own_moves.py': {PRESSURE: 1, ENCORE: 0},
    'gpu_engine/phase_d_constructor_rules.py': {PRESSURE: 1, ENCORE: 0},
    'gpu_engine/constructor_worlds.py': {PRESSURE: 2, ENCORE: 0},   # copied_charges and fill_peer_pressure
    'gpu_engine/public_moves.py': {PRESSURE: 1, ENCORE: 0},
    'gpu_engine/engine_device_public_hooks.py': {PRESSURE: 2, ENCORE: 0},   # public and copied caller charge
    'gpu_engine/phase_d_protocol_world.py': {PRESSURE: 0, ENCORE: 1},
    'gpu_engine/v4_encoder.py': {PRESSURE: 0, ENCORE: 0},
    'gpu_engine/engine_device_belief.py': {PRESSURE: 0, ENCORE: 0},
    'gpu_engine/public_context.py': {PRESSURE: 0, ENCORE: 0},
    'gpu_engine/public_belief_refresh.py': {PRESSURE: 0, ENCORE: 0},
    'gpu_engine/phase_d_transform.py': {PRESSURE: 0, ENCORE: 0},
    'gpu_engine/phase_d_live_worlds.py': {PRESSURE: 0, ENCORE: 0},
    'gpu_engine/v5_hypothetical_state.py': {PRESSURE: 0, ENCORE: 0},
    'gpu_engine/engine_encore_callbacks.py': {PRESSURE: 0, ENCORE: 1},
    'gpu_engine/engine_sleep_talk_callbacks.py': {PRESSURE: 1, ENCORE: 0},
    'src/pokezero/local_showdown.py': {PRESSURE: 1, ENCORE: 0},
}
# belief.py's own knocked-off read moved with its table (the transitional view for three item readers reads it too).
KNOCKED_READS = {'src/pokezero/belief.py': 2}
FORMER_RULES = ('_SIMULATOR_RULES', '_SimulatorRules', 'sleep_talk_pressure_charges_caller', '_SLEEP_TALK_CALLER_EXTRA',
                'PressureLedgerRule', 'sleep_talk_caller_extra', 'pressure_ledger_rule', 'CHAMPION_SHOWDOWN_REVISION')
REVISION = re.compile(r'f76228a1|24c80eef', re.IGNORECASE)
# The pinned engine holder checks name MoveTables' static field by its former type name; public_moves aliases it.
ALIASES = {'gpu_engine/public_moves.py': {'PressureLedgerRule'}}


def _code(path):
    """The module's AST with every docstring removed."""
    tree = ast.parse((ROOT / path).read_text())
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node.body:
            first = node.body[0]
            if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant) and isinstance(first.value.value, str):
                node.body = node.body[1:] or [ast.Pass()]
    return tree


class Part1ReaderGuard(unittest.TestCase):
    def test_each_reader_reads_its_rule_once_and_keeps_none_of_its_own(self):
        for path, fields in READERS.items():
            tree = _code(path)
            with self.subTest(reader=path):
                literals = [n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str)
                            and REVISION.search(n.value)]
                self.assertEqual(literals, [], 'a simulator revision literal in code')
                names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)} | {
                    n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)} | {
                    a.name for n in ast.walk(tree) if isinstance(n, (ast.Import, ast.ImportFrom)) for a in n.names} | {
                    n.name for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.ClassDef))}
                self.assertEqual(sorted(names & (set(FORMER_RULES) - ALIASES.get(path, set()))), [])
                reads = {field: sum(1 for n in ast.walk(tree) if isinstance(n, ast.Attribute) and n.attr == field)
                         for field in (PRESSURE, ENCORE, KNOCKED)}
                for field, expected in fields.items():
                    self.assertEqual(reads[field], expected, field)
                self.assertEqual(reads[KNOCKED], KNOCKED_READS.get(path, reads[KNOCKED]), KNOCKED)

    def test_the_registry_reads_go_through_its_accessors(self):
        """Each reader takes its record from a registry accessor (described_rules through belief.replay_rules_of,
        engine_rules, or a compiled record public_moves validated) and compares the field with a named choice."""
        expected = {
            'src/pokezero/belief.py': 'replay_rules_of(',
            'src/pokezero/own_moves.py': 'replay_rules_of(',
            'gpu_engine/phase_d_constructor_rules.py': 'replay_rules_of(',
            'gpu_engine/constructor_worlds.py': 'replay_rules_of(',
            'gpu_engine/phase_d_protocol_world.py': 'replay_rules_of(',
            'gpu_engine/public_moves.py': 'require_ledger_rules(',
            'gpu_engine/engine_device_public_hooks.py': 'engine_rules(',
            'gpu_engine/engine_encore_callbacks.py': 'engine_rules(',
            'gpu_engine/engine_sleep_talk_callbacks.py': 'engine_rules(',
            'src/pokezero/local_showdown.py': 'replay_rules_of(',
        }
        from pokezero import replay_rules
        choices = {c for spec in replay_rules.FIELDS for c in spec.choices}
        for path, accessor in expected.items():
            tree = _code(path)
            with self.subTest(reader=path):
                self.assertIn(accessor, ast.unparse(tree))
                for node in ast.walk(tree):
                    if isinstance(node, ast.Compare) and any(isinstance(o, ast.Attribute) and o.attr in (PRESSURE, ENCORE)
                                                             for o in [node.left] + node.comparators):
                        consts = [o.value for o in [node.left] + node.comparators if isinstance(o, ast.Constant)]
                        self.assertTrue(consts and set(consts) <= choices, ast.unparse(node))

    def test_no_module_compares_a_rule_field_with_a_value_it_does_not_have(self):
        """Anywhere in the production tree: a registry field compared with a string must be compared with one of that
        field's current choices. A stale value name (one renamed away) would otherwise compare false forever."""
        from pathlib import Path
        from pokezero import replay_rules
        choices = {spec.name: set(spec.choices) for spec in replay_rules.FIELDS}
        root = Path(__file__).resolve().parents[1]
        stale = []
        for folder in ('src', 'gpu_engine', 'scripts'):
            for path in sorted((root / folder).rglob('*.py')):
                try:
                    tree = ast.parse(path.read_text(encoding='utf-8'))
                except SyntaxError:
                    continue
                for node in ast.walk(tree):
                    if not isinstance(node, ast.Compare):
                        continue
                    operands = [node.left] + node.comparators
                    fields = {o.attr for o in operands if isinstance(o, ast.Attribute) and o.attr in choices}
                    values = {o.value for o in operands if isinstance(o, ast.Constant) and isinstance(o.value, str)}
                    for field in fields:
                        for value in values - choices[field]:
                            stale.append(f'{path.relative_to(root)}:{node.lineno} {field} == {value!r}')
        self.assertEqual(stale, [])

    def test_the_former_ledger_tables_are_gone(self):
        from pokezero import belief, replay_rules
        from gpu_engine import public_moves
        for module, name in ((belief, '_SIMULATOR_RULES'), (public_moves, '_SLEEP_TALK_CALLER_EXTRA'),
                             (public_moves, 'CHAMPION_SHOWDOWN_REVISION'), (public_moves, 'sleep_talk_caller_extra')):
            self.assertFalse(hasattr(module, name), name)
        self.assertIs(belief.REGISTERED_SIMULATOR_REVISIONS, replay_rules.DESCRIBED_REVISIONS)
        self.assertIs(public_moves.REGISTERED_SIMULATOR_REVISIONS, replay_rules.DESCRIBED_REVISIONS)


if __name__ == '__main__':
    unittest.main()
