#!/usr/bin/env python3
"""Select the test modules a change can affect, by import, not by hand (stdlib only).

usage: select_tests_by_import.py [--root ROOT] CHANGED_FILE [CHANGED_FILE ...]

A test module (tests/test_*.py) is selected when it, or a helper module under tests/ that it imports (followed to a
fixed point), imports a changed engine or package module directly: `import gpu_engine.X`, `from gpu_engine import X`,
`from gpu_engine.X import ...`, and the same for `pokezero` (src/pokezero). Every changed file, Python or not, also
selects every test that names its file name in its text: sources are read by path too (AST and text gates such as
tests/test_gpu_engine_effect_stream_readers.py read transition.py without importing it), and .cjs bridges and .json
schemas are only read by path. Changed test files are selected themselves. Prints one module name per line
(tests.test_x), sorted.

Direct import is the rule: it selects every consumer that calls into a changed module, which is where a changed state
tuple, tracker or schema is read. It does not follow imports between engine modules (that would select nearly every
test for any engine change); the gates that bind engine sources to each other are selected because they import the
modules whose pins or lists change.
"""
import argparse
import ast
from pathlib import Path
import sys


def module_of(path):
    """('gpu_engine', 'transition') for gpu_engine/transition.py, ('pokezero', 'x') for src/pokezero/x.py, else None."""
    parts = Path(path).with_suffix('').parts
    if path.endswith('.py') and len(parts) >= 2 and parts[0] == 'gpu_engine':
        return ('gpu_engine', '.'.join(parts[1:]))
    if path.endswith('.py') and len(parts) >= 3 and parts[:2] == ('src', 'pokezero'):
        return ('pokezero', '.'.join(parts[2:]))
    return None


def imports(source):
    """Every (package, module) a source imports from gpu_engine / pokezero, and the bare names of local imports."""
    out, local = set(), set()
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                head, _, rest = alias.name.partition('.')
                if head in ('gpu_engine', 'pokezero') and rest:out.add((head, rest))
                elif not rest:local.add(head)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            head, _, rest = node.module.partition('.')
            if head in ('gpu_engine', 'pokezero'):
                if rest:out.add((head, rest))
                else:out.update((head, alias.name) for alias in node.names)
            elif '.' not in node.module:
                local.add(node.module)
                local.update(alias.name for alias in node.names)
    return out, local


def select(root, changed):
    root = Path(root);tests = root / 'tests'
    modules = {m for m in map(module_of, changed) if m}
    literal = [Path(c).name for c in changed if not c.startswith('tests/')]
    changed_tests = {Path(c).stem for c in changed if c.startswith('tests/') and c.endswith('.py')}
    graph, hit = {}, set()
    for path in tests.glob('*.py'):
        text = path.read_text(errors='replace')
        try:found, local = imports(text)
        except SyntaxError:found, local = set(), set()
        graph[path.stem] = {name for name in local if (tests / f'{name}.py').exists()}
        if found & modules or any(name in text for name in literal) or path.stem in changed_tests:hit.add(path.stem)
    changed_again = True
    while changed_again:                      # a test reaching a selected helper module is selected
        changed_again = False
        for name, local in graph.items():
            if name not in hit and local & hit:
                hit.add(name);changed_again = True
    return sorted(f'tests.{name}' for name in hit if name.startswith('test_'))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--root', default=str(Path(__file__).resolve().parents[1]))
    p.add_argument('changed', nargs='+')
    args = p.parse_args(argv)
    for name in select(args.root, args.changed):print(name)
    return 0


if __name__ == '__main__':
    sys.exit(main())
