"""Enrolment of every module that touches a replayed rule, a revision identity or the request law.

The modules are found by search, never by a hand-written list: a field's markers (declared on the field in
pokezero.replay_rules), the revision tokens, and the request-law token. Every (key, module) pair must
carry a disposition in tests/replay_rule_enrolment.py. A pair with no disposition fails, and so does a
disposition with no pair (stale) or one without a reason.

PENDING MIGRATION dispositions name the stack part that removes them. The tree may carry them until that
part's own review: a part reaches review only with none of its own left (see
test_a_part_carries_no_pending_migration_of_its_own).

python -m tests.test_gpu_engine_replay_rule_enrolment --skeleton prints the current pairs as table entries, with
the dispositions already given kept.
"""
from __future__ import annotations

import os
import re
import sys
import unittest
from pathlib import Path

from pokezero import replay_rules as rr

ROOT = Path(__file__).resolve().parents[1]
SEARCHED = ('src/pokezero', 'gpu_engine', 'scripts')
SUFFIXES = ('.py', '.js', '.mjs', '.cjs', '.sh')
SKIPPED_DIRS = {'__pycache__', 'node_modules'}

# A revision identity: either described revision, or a name that carries one.
REVISION_KEY = 'revision'
REVISION_MARKERS = (r'f76228a1|24c80eef', r'simulator_revision|showdown_revision|mechanics_revision',
                    r'showdown_commit|source_commit_label')
# The request law's input: any module that reads the forced-switch leaf derives requests or legality.
REQUEST_KEY = 'request'
REQUEST_MARKERS = (r'forced_switch',)

# The registry and the law themselves.
OWNERS = frozenset(('src/pokezero/replay_rules.py', 'gpu_engine/replay_rules_device.py', 'gpu_engine/request_law.py'))

IDENTITY = 'identity'
ENGINE = 'engine implementation'
AUDIT = 'off-model audit'
UNRELATED = 'unrelated match'
PENDING = 'pending migration'
READS = 'reads the registry or the law'
WIRE = 'wire fold, no rule of its own'
KINDS = (IDENTITY, ENGINE, AUDIT, UNRELATED, PENDING, READS, WIRE)
PARTS = ('part 1', 'part 2', 'part 3')

# The request copies the foundation left to part 2, which moved them onto the law with its suspension body.
PART2_REQUEST_COPIES = ('gpu_engine/engine_device_observation.py', 'gpu_engine/engine_request_source.py',
                        'gpu_engine/engine_lifecycle_callbacks.py', 'gpu_engine/species_diagnostic.py')


def keys():
    """Every enrolment key and its compiled markers."""
    table = {spec.name: spec.markers for spec in rr.FIELDS}
    table[REVISION_KEY] = REVISION_MARKERS
    table[REQUEST_KEY] = REQUEST_MARKERS
    return {key: tuple(re.compile(m, re.IGNORECASE) for m in markers) for key, markers in table.items()}


def searched_files(root=ROOT):
    for top in SEARCHED:
        base = root / top
        if not base.is_dir():
            continue
        for dirpath, dirnames, filenames in os.walk(base):
            dirnames[:] = sorted(d for d in dirnames if d not in SKIPPED_DIRS and not d.startswith('.'))
            for name in sorted(filenames):
                if name.endswith(SUFFIXES):
                    path = Path(dirpath) / name
                    yield path.relative_to(root).as_posix(), path


def current_pairs(root=ROOT):
    compiled = keys()
    pairs = set()
    for relative, path in searched_files(root):
        if relative in OWNERS:
            continue
        text = path.read_text(errors='replace')
        for key, markers in compiled.items():
            if any(marker.search(text) for marker in markers):
                pairs.add((key, relative))
    return pairs


def _table():
    from tests import replay_rule_enrolment
    return replay_rule_enrolment.DISPOSITIONS


def _problems(disposition):
    if disposition is None:
        return ['unclassified']
    if type(disposition) is not tuple or len(disposition) not in (2, 3):
        return ['malformed']
    kind, *rest = disposition
    if kind not in KINDS:
        return [f'unknown kind {kind!r}']
    if kind == PENDING:
        if len(rest) != 2 or rest[0] not in PARTS:
            return ['a pending migration names its part and a reason']
    elif len(rest) != 1:
        return ['a disposition gives one reason']
    reason = rest[-1]
    if type(reason) is not str or len(reason.strip()) < 12:
        return ['a disposition needs a reason']
    return []


@unittest.skipUnless(all((ROOT / top).is_dir() for top in SEARCHED), 'needs the searched source trees')
class EnrolmentTests(unittest.TestCase):
    def test_every_field_and_identity_key_is_searched(self):
        self.assertEqual(set(keys()), set(rr.FIELD_NAMES) | {REVISION_KEY, REQUEST_KEY})

    def test_no_new_pairs(self):
        new = sorted(current_pairs() - set(_table()))
        self.assertEqual(new, [], 'modules found by search with no disposition; classify them in '
                                  'tests/replay_rule_enrolment.py')

    def test_no_stale_dispositions(self):
        stale = sorted(set(_table()) - current_pairs())
        self.assertEqual(stale, [], 'dispositions whose module no longer matches; remove them')

    def test_every_pair_is_classified_with_a_reason(self):
        problems = {pair: _problems(d) for pair, d in _table().items() if _problems(d)}
        self.assertEqual(problems, {})

    def test_the_four_request_copies_read_the_law(self):
        table = _table()
        self.assertTrue(_part_two_landed())
        pairs = current_pairs()
        for path in PART2_REQUEST_COPIES:
            # A copy that no longer names the forced-switch leaf drops out of the search; one that still does is
            # classified as reading the law.
            if (REQUEST_KEY, path) in pairs:
                self.assertEqual(table[(REQUEST_KEY, path)][0], READS, path)
            else:
                self.assertNotIn((REQUEST_KEY, path), table, path)
            self.assertIn('request_law.seat_requests', (ROOT / path).read_text(), path)

    def test_a_part_carries_no_pending_migration_of_its_own(self):
        """Once a part's change is in the tree, none of that part's pending migrations may remain.

        Part 1 is in once the successor revision is admitted as a world or is the engine's; part 2 once
        the request law's suspension hook has a body; part 3 is named by POKEZERO_STACK_PART.
        """
        landed = [part for part, present in (('part 1', _part_one_landed()), ('part 2', _part_two_landed()),
                                             ('part 3', os.environ.get('POKEZERO_STACK_PART') == 'part 3')) if present]
        left = sorted(pair for pair, d in _table().items()
                      if d is not None and d[0] == PENDING and d[1] in landed)
        self.assertEqual(left, [])

    def test_a_wire_fold_carries_no_revision_and_no_rule_of_its_own(self):
        """A wire fold may carry a revision token only as an identity, so it cannot branch on one."""
        self.assertEqual(_wire_folds_carry_no_revision(), [])

    def test_no_module_compares_a_revision_outside_its_identity_disposition(self):
        """A revision may be compared only by a module classed identity or pending migration."""
        table = _table()
        token = r'(f76228a1|24c80eef|\b[A-Z][A-Z0-9_]*_REVISION\b|showdown_revision|simulator_revision)'
        compare = re.compile(r'(==|!=|\bin\b|\bis\b)[^\n]{0,80}' + token + '|' + token + r'[^\n]{0,80}(==|!=|\bnot in\b)')
        offenders = []
        for relative, path in searched_files():
            if relative in OWNERS or not relative.endswith('.py'):
                continue
            if compare.search(path.read_text(errors='replace')):
                disposition = table.get((REVISION_KEY, relative))
                if disposition is None or disposition[0] not in (IDENTITY, PENDING):
                    offenders.append(relative)
        self.assertEqual(offenders, [])


def _part_one_landed():
    return rr.SUCCESSOR_REVISION in rr.ADMITTED_WORLD_REVISIONS or rr.ENGINE_REVISION == rr.SUCCESSOR_REVISION


def _part_two_landed():
    """The suspension hook is no longer the stub that returns None."""
    import ast
    import inspect
    import textwrap
    from gpu_engine import request_law
    function = ast.parse(textwrap.dedent(inspect.getsource(request_law.suspended_replacement))).body[0]
    body = [node for node in function.body if not (isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant))]
    stub = (len(body) == 1 and isinstance(body[0], ast.Return) and isinstance(body[0].value, ast.Constant)
            and body[0].value.value is None)
    return not stub


def _wire_folds_carry_no_revision():
    """Wire folds whose revision tokens are anything but identities (a citation, a provenance pin)."""
    table = _table()
    return sorted(path for (key, path), d in table.items() if d is not None and d[0] == WIRE
                  and (table.get((REVISION_KEY, path)) or (IDENTITY,))[0] != IDENTITY)


def skeleton():
    table = {}
    try:
        table = dict(_table())
    except ImportError:
        pass
    lines = []
    for key, relative in sorted(current_pairs()):
        lines.append(f'    ({key!r}, {relative!r}): {table.get((key, relative))!r},')
    return '\n'.join(lines)


if __name__ == '__main__':
    if sys.argv[1:] == ['--skeleton']:
        print(skeleton())
    else:
        unittest.main()
