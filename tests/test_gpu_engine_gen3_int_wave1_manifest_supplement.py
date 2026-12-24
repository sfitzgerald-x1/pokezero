"""Gen 3 wave-1 integration manifest: the residual evidence required by the round-2 review (section 3), kept OUTSIDE
the frozen digest body of tests/test_gpu_engine_gen3_int_wave1_manifest.py (whose accepted records stay frozen).

The round-2 review accepted the actual three-step chain (W13 merge, W15 merge, W13 binding) plus the complete
reconstructed logical layouts as a PILOT-WAVE EXCEPTION, with no branch re-cut, and asked for this supplement:

(a) the ACTUAL planner declarations (chance_consumers.py and its mirror phase_d_chance.py) at each boundary of the
    actual chain, read from Git history, their equality across the two mirrors, their agreement with the declared
    deltas, and their refinement from one boundary to the next. The manifest's per-commit Git check excludes the
    planner structures; this file covers them.
(b) the logical-complete W13 (W13 merge + W13 binding) and W13+W15 identities, chained from the accepted base digest.
(c) a check that every later first-parent commit after the binding, through the final candidate, moves none of the
    structures (planners included). It reads history with the manifest's own helper; with
    POKEZERO_REQUIRE_GIT_HISTORY=1 missing history FAILS, never skips. The candidate is HEAD unless
    POKEZERO_WAVE1_CANDIDATE names another revision.
(d) the positional-consumer audit: wave plan v3.1 section 4, "no consumer reads a field by position", which the manifest
    does not prove. Every positional read of ChanceInputs / BattleState in gpu_engine/*.py is found by AST and must be
    in the declared inventory below, with its width and prefix checked.

The merge commits 2effffe5c (W13) and 4bda9fbbb (W15) are recorded as INCOMPLETE historical steps: their incomplete
binding is a historical fact. They are never bound laws and never executable closure points; no logical identity is
attributed to them.

Values that the review did not accept by name are REFERENCE NEEDED, printed by:
  python -B -m tests.test_gpu_engine_gen3_int_wave1_manifest_supplement --print-logical-identities
  python -B -m tests.test_gpu_engine_gen3_int_wave1_manifest_supplement --print-planner-boundaries   (needs Git history)

Nothing in this file has been run by its author.
"""
import ast
from fractions import Fraction
import functools
import json
import os
import re
import subprocess
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for _path in (str(ROOT), str(HERE)):
    if _path not in sys.path:
        sys.path.insert(0, _path)
import test_gpu_engine_gen3_int_wave1_manifest as manifest  # noqa: E402  (helpers and frozen records; its TestCases are not re-collected)
from gpu_engine import finite_law  # noqa: E402  (pure Python: no JAX)

LayoutError = manifest.LayoutError
PRINT_LOGICAL_COMMAND = 'python -B -m tests.test_gpu_engine_gen3_int_wave1_manifest_supplement --print-logical-identities'
PRINT_BOUNDARIES_COMMAND = 'python -B -m tests.test_gpu_engine_gen3_int_wave1_manifest_supplement --print-planner-boundaries'
PLANNERS = (manifest.PLANNER, manifest.PLANNER_D)
STEPS = ('base', *manifest.ORDER)

# ---------------------------------------------------------------------------------------------------------------------
# Historical step status (round-2 review, section 3): the two merges are INCOMPLETE historical steps.

STEP_STATUS = {'base': 'COMPLETE', 'W13': 'INCOMPLETE', 'W15': 'INCOMPLETE', 'W13-binding': 'COMPLETE'}
INCOMPLETE_STEP_COMMITS = {'W13': manifest.STEP_COMMITS['W13'], 'W15': manifest.STEP_COMMITS['W15']}
# The only boundaries of the actual chain at which the layout is complete (and so could be executed as a closure point).
COMPLETE_BOUNDARIES = tuple(step for step in STEPS if STEP_STATUS[step] == 'COMPLETE')

# The round-2 package's first-parent commits after the round-1 reviewed head (eddbfb4585), in order, through the
# round-2 reviewed head.
ROUND2_FIRST_PARENT_ORDER = (
    '914cb77d1e4ce22e44ba80f4209b29c901447251', 'fea0d86b95aec20239f1c6b4f4fcdbe4fedecf15',
    '73d73458f3697b625094257a78095fa60b2c8e5a', '0eca45c9b1e10bc29e1289e63c1c93139c7e9087',
    '337b37d8f6fbd5388fb1267098e55798a903fbb5', '0b788d29198c27a1a91d5cb340c1c722a34d12a1',
    'ee89265da9347e4cafa879c62be63420bfe3e682', '4454e97c05de53f89cfef1c03f9883f95f674996',
    '196895b604aa605a321b33965ef8d7e9aad57f35', '521baa2b4713a6cc52394b7bf6f8a77ebcfe0a91',
    '7d42b91933c155c59e955a4a196a14fcc503dff3', '5eb6a88870ce7cd9474bad3dc5a372fa13bdd206')
ROUND2_HEAD = ROUND2_FIRST_PARENT_ORDER[-1]
CANDIDATE_ENV = 'POKEZERO_WAVE1_CANDIDATE'


def candidate_rev(environ=None):
    environ = os.environ if environ is None else environ
    return environ.get(CANDIDATE_ENV) or 'HEAD'


# The digest of the actual planner declarations at the four boundaries of the actual chain (both
# mirrors), printed by PRINT_BOUNDARIES_COMMAND on unmodified source in a repository with the history, accepted by name.
PLANNER_BOUNDARY_DIGEST = '2292e5a3e24fa090cbd545cc5a86c0e9b4aff22c0bac260ac2339faa6232ae9c'
# The logical-complete identities, printed by PRINT_LOGICAL_COMMAND, accepted by name.
LOGICAL_IDENTITY_DIGESTS = {'W13-complete': 'fab0a3b422eac54c7adce8eb8da53a0879cf8684d815b83e6d4054b7ce892b44', 'W13+W15': '316fb5430312dba1afbc99ccccce949d588f6710cdf380e6f8b4bde87b3753f2'}


# ---------------------------------------------------------------------------------------------------------------------
# (a) Reading a planner's ACTUAL declarations (any revision's source text; no import, no JAX).

# Names a planner imports from finite_law and uses inside its constants. The two CRIT_THIRD names (Gen 3 batch W18) are read
# only by a planner text that imports them, so every earlier revision's declarations read exactly as before.
PLANNER_EXTRA = {'Observation': finite_law.Observation, 'PSYWAVE_MODULUS': finite_law.PSYWAVE_MODULUS,
                 'CRIT_THIRD_HITS': finite_law.CRIT_THIRD_HITS, 'CRIT_THIRD_BOUND': finite_law.CRIT_THIRD_BOUND}
CODE = re.compile(r'[A-Z][A-Z0-9_]{3,}')


def _assigned_names(tree):
    names = set()
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    names.add(target.id)
                elif isinstance(target, ast.Tuple):
                    names.update(t.id for t in target.elts if isinstance(t, ast.Name))
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.value is not None:
            names.add(node.target.id)
    return names


def _observation_text(observation):
    return f'{observation.kind}:{observation.argument}'


def planner_declaration(text):
    """A planner's declarations as its source holds them:
    - random_power_form: 'table' (_RANDOM_POWER_READERS), 'single' (only RANDOM_POWER_OBSERVATION) or 'absent';
    - random_power_readers: 'family.field:kind:argument' per table entry (or 'RANDOM_POWER_OBSERVATION:kind:argument');
    - random_power_observations: 'kind:argument' per reader, in order;
    - residual_tie_kinds ('kind:column') and residual_ties_refused_columns: None when the constant is absent;
    - residual_ties_codes: every exact upper-case string constant containing RESIDUAL_TIES (AST; comments do not count).
    A constant that is assigned at top level but cannot be read as a constant raises LayoutError (never 'absent')."""
    tree = ast.parse(text)
    assigned = _assigned_names(tree)
    constants = manifest.module_constants(text, PLANNER_EXTRA)

    def present(name):
        if name not in assigned:
            return False
        if name not in constants:
            raise LayoutError(f'{name} is assigned but is not a readable constant')
        return True

    if present('_RANDOM_POWER_READERS'):
        form = 'table'
        readers = tuple(f'{family}.{field}:{_observation_text(observation)}'
                        for (family, field), observation in constants['_RANDOM_POWER_READERS'])
    elif present('RANDOM_POWER_OBSERVATION'):
        form = 'single'
        readers = (f'RANDOM_POWER_OBSERVATION:{_observation_text(constants["RANDOM_POWER_OBSERVATION"])}',)
    else:
        form, readers = 'absent', ()
    kinds = (tuple(f'{kind}:{column}' for kind, column in constants['RESIDUAL_TIES_KINDS'])
             if present('RESIDUAL_TIES_KINDS') else None)
    refused = (tuple(str(c) for c in sorted(constants['RESIDUAL_TIES_NATIVE_ORDER_COLUMNS']))
               if present('RESIDUAL_TIES_NATIVE_ORDER_COLUMNS') else None)
    codes = tuple(sorted({node.value for node in ast.walk(tree)
                          if isinstance(node, ast.Constant) and type(node.value) is str
                          and 'RESIDUAL_TIES' in node.value and CODE.fullmatch(node.value)}))
    return {'random_power_form': form, 'random_power_readers': readers,
            'random_power_observations': tuple(r.split(':', 1)[1] for r in readers),
            'residual_tie_kinds': kinds, 'residual_ties_refused_columns': refused, 'residual_ties_codes': codes}


def declared_planner(layout):
    """What the manifest's declared layout says the planners hold at a step."""
    return {'random_power_observations': tuple(r.split(':', 1)[1] for r in layout['random_power_readers']),
            'residual_tie_kinds': tuple(layout['residual_tie_kinds']),
            'residual_ties_refused_columns': tuple(layout['residual_ties_refused_columns'])}


def comparable(declaration):
    """An actual declaration in declared_planner's terms (an absent constant declares nothing)."""
    return {'random_power_observations': tuple(declaration['random_power_observations']),
            'residual_tie_kinds': tuple(declaration['residual_tie_kinds'] or ()),
            'residual_ties_refused_columns': tuple(declaration['residual_ties_refused_columns'] or ())}


def boundary_problems(step, declarations, layout):
    """At one boundary: the two mirrors are equal; each agrees with the declared layout; an INCOMPLETE historical step
    declares no residual_ties law (no kinds, no refused columns)."""
    problems = []
    first, second = (declarations[path] for path in PLANNERS)
    if first != second:
        differing = sorted(k for k in set(first) | set(second) if first.get(k) != second.get(k))
        problems.append(f'{step}: the planner mirrors differ in {differing}')
    want = declared_planner(layout)
    for path in PLANNERS:
        got = declarations[path]
        if comparable(got) != want:
            problems.append(f'{step}: {path} declares {comparable(got)!r}; the declared layout says {want!r}')
        if got['random_power_form'] == 'table' and tuple(got['random_power_readers']) != tuple(layout['random_power_readers']):
            problems.append(f'{step}: {path} readers {got["random_power_readers"]!r} are not the declared '
                            f'{tuple(layout["random_power_readers"])!r}')
        if STEP_STATUS[step] == 'INCOMPLETE' and (got['residual_tie_kinds'] or got['residual_ties_refused_columns']):
            problems.append(f'{step}: {path} declares a residual_ties law at an INCOMPLETE historical step')
    return problems


RANDOM_POWER_BOUND = int(dict(e.rsplit(':', 1) for e in manifest.BASE_COORDINATES)['random_power.0'])


def _observations(texts):
    out = []
    for text in texts:
        kind, argument = text.split(':')
        out.append(finite_law.Observation(kind, int(argument)))
    return tuple(out)


@functools.lru_cache(maxsize=None)
def _partition(observations):
    return finite_law.partition(RANDOM_POWER_BOUND, observations)


def refinement_problems(path, sequence):
    """Consecutive boundaries [(step, declaration), ...] of ONE mirror: the later random_power observations contain the
    earlier ones, every later cell has equal mass and lies inside one earlier cell, the residual_ties kinds only append,
    and refused columns are never withdrawn."""
    problems = []
    for (earlier, old), (later, new) in zip(sequence, sequence[1:]):
        old_obs = _observations(old['random_power_observations'])
        new_obs = _observations(new['random_power_observations'])
        if not set(old_obs) <= set(new_obs):
            problems.append(f'{path} {earlier}->{later}: random_power observations withdrawn')
        cells = _partition(new_obs)
        if sum(c.mass for c in cells) != 1 or {c.mass for c in cells} != {Fraction(1, len(cells))}:
            problems.append(f'{path} {earlier}->{later}: random_power cells are not equal-mass')
        if any(len({tuple(o.value(v) for o in old_obs) for v in cell.members}) != 1 for cell in cells):
            problems.append(f'{path} {earlier}->{later}: a later cell straddles an earlier cell (not a refinement)')
        old_kinds, new_kinds = tuple(old['residual_tie_kinds'] or ()), tuple(new['residual_tie_kinds'] or ())
        if new_kinds[:len(old_kinds)] != old_kinds:
            problems.append(f'{path} {earlier}->{later}: residual_ties kinds {old_kinds!r} are not a prefix of {new_kinds!r}')
        if not set(old['residual_ties_refused_columns'] or ()) <= set(new['residual_ties_refused_columns'] or ()):
            problems.append(f'{path} {earlier}->{later}: a refused residual_ties column was withdrawn')
    return problems


def tree_declarations():
    return {path: planner_declaration(manifest.read_tree(path)) for path in PLANNERS}


def declarations_at(rev):
    return {path: planner_declaration(manifest._git('show', f'{rev}:{path}')) for path in PLANNERS}


def boundary_declarations():
    """The actual declarations of both mirrors at each boundary of the actual chain (needs Git history)."""
    return {step: declarations_at(manifest.STEP_COMMITS[step]) for step in STEPS}


def planner_boundary_digest(boundaries):
    return manifest.digest(boundaries)


def later_first_parent(candidate):
    binding = manifest.STEP_COMMITS['W13-binding']
    return tuple(manifest._git('rev-list', '--first-parent', '--reverse', f'{binding}..{candidate}').split())


# ---------------------------------------------------------------------------------------------------------------------
# (b) Logical-complete identities (reconstructions; never attributed to a commit).

LOGICAL_STEPS = (('W13-complete', ('W13', 'W13-binding')), ('W13+W15', ('W13', 'W13-binding', 'W15')))


def logical_records():
    records, previous = [], manifest.FROZEN_STEP_DIGESTS['base']
    for name, steps in LOGICAL_STEPS:
        layout = manifest.forward(manifest.BASE, steps, manifest.DELTAS)[-1]
        body = {'identity': name, 'logical': True, 'composed_from': list(steps), 'commit': None, 'predecessor': previous,
                'layout': {k: list(v) for k, v in layout.items()}, 'partitions': manifest.partition_summary(layout),
                'conditioned_identity': manifest.conditioned_identity(layout),
                'storage_fields': sorted(layout['battle_state'])}
        previous = manifest.digest(body)
        records.append({**body, 'digest': previous})
    return records


def logical_link_problems(records, base_digest):
    problems = []
    for i, record in enumerate(records):
        body = {k: v for k, v in record.items() if k != 'digest'}
        if manifest.digest(body) != record['digest']:
            problems.append(f'{record["identity"]}: digest does not match its body')
        expected = base_digest if i == 0 else records[i - 1]['digest']
        if record['predecessor'] != expected:
            problems.append(f'{record["identity"]}: predecessor is not the previous identity\'s digest')
    return problems


# ---------------------------------------------------------------------------------------------------------------------
# (d) Positional-consumer audit (gpu_engine/*.py, AST).

POSITIONAL_TYPES = ('ChanceInputs', 'BattleState')
CHANCE_INSTANCE_NAMES = ('chance_inputs',)
ORIGINAL_PREFIX = 6       # draws, phazing, secondary, sleep_talk, entry_ties, initial_tie: the native six-field request

# Every positional read the scan finds, by (file, enclosing scope, kind). 'full_width' names the positional tuples in
# the same function that must have exactly one entry per ChanceInputs field.
POSITIONAL_CONSUMERS = {
    ('transition.py', 'sample_chance_inputs', 'constructor:ChanceInputs'): {
        'full_width': (),
        'status': 'original six positional, every appended stream by keyword (ChanceInputs docstring: appended so '
                  'positional six-field constructors still work)'},
    ('oracle_anchor.py', 'jax_distribution', 'constructor:ChanceInputs'): {
        'full_width': (),
        'status': 'original six positional, effect by keyword; random_power and residual_ties absent (key-derived)'},
    # transition.py::step_with_chance migrated to name-keyed shapes = dict(...) + OPTIONAL_CHANCE_FIELDS in Gen 3 wave 6 (W19).
    ('v5_hypothetical_batch.py', '_chance', 'zip-fields:ChanceInputs'): {
        'full_width': ('shapes', 'limits'),
        'status': 'hypothetical grid admission: names zipped with full-width strict shape and limit tables '
                  '(a field beyond the tables raises, unnamed: a twenty-second since W25, twentieth since W27, nineteenth since W26, eighteenth since W18, eleventh at K)'},
}
# The inventory as K's tree holds it (historical; tests/test_gpu_engine_gen3_int_wave2_manifest.py scans K_COMMIT with it):
# the live rows plus step_with_chance's positional zip, which wave 6 removed from the live tree. Never used on the live tree,
# where that zip coming back is an undeclared positional consumer.
K_ONLY_POSITIONAL_CONSUMERS = {
    ('transition.py', 'step_with_chance', 'zip-instance:ChanceInputs'): {
        'full_width': ('shapes',),
        'status': 'per-field shape admission: the instance zipped with a full-width shape table (name-keyed since wave 6)'},
}
K_POSITIONAL_CONSUMERS = {**POSITIONAL_CONSUMERS, **K_ONLY_POSITIONAL_CONSUMERS}


def _type_name(node):
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    return None


def _fields_type(node):
    if isinstance(node, ast.Attribute) and node.attr == '_fields' and _type_name(node.value) in POSITIONAL_TYPES:
        return _type_name(node.value)
    return None


def _starred_range(value):
    """`*(expr for _ in range(k))` with a literal k and no condition: k; anything else: None (unknown)."""
    if not (isinstance(value, ast.GeneratorExp) and len(value.generators) == 1 and not value.generators[0].ifs):
        return None
    source = value.generators[0].iter
    if (isinstance(source, ast.Call) and isinstance(source.func, ast.Name) and source.func.id == 'range'
            and len(source.args) == 1 and not source.keywords and isinstance(source.args[0], ast.Constant)
            and type(source.args[0].value) is int):
        return source.args[0].value
    return None


def _positional_count(args):
    count = 0
    for arg in args:
        if not isinstance(arg, ast.Starred):
            count += 1
            continue
        width = _starred_range(arg.value)
        if width is None:
            return None
        count += width
    return count


def _tuple_widths(call, function):
    """For each Name argument of `call`: the element count of the last `name = (tuple display)` before it in `function`."""
    widths = {}
    if function is None:
        return widths
    for arg in call.args:
        if not isinstance(arg, ast.Name):
            continue
        best = None
        for node in ast.walk(function):
            if (isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name)
                    and node.targets[0].id == arg.id and isinstance(node.value, ast.Tuple)
                    and node.lineno < call.lineno and (best is None or node.lineno > best.lineno)):
                best = node
        if best is not None:
            widths[arg.id] = len(best.value.elts)
    return widths


class _PositionalScanner(ast.NodeVisitor):
    def __init__(self, filename):
        self.filename, self.scope, self.functions, self.sites = filename, [], [], []

    def _scoped(self, node):
        self.scope.append(node.name)
        is_function = not isinstance(node, ast.ClassDef)
        if is_function:
            self.functions.append(node)
        self.generic_visit(node)
        if is_function:
            self.functions.pop()
        self.scope.pop()

    visit_FunctionDef = visit_AsyncFunctionDef = visit_ClassDef = _scoped

    def _site(self, node, kind, **detail):
        self.sites.append({'file': self.filename, 'scope': '.'.join(self.scope) or '<module>', 'kind': kind,
                           'line': node.lineno, 'positional': None, 'keywords': (), 'widths': {}, **detail})

    def visit_Call(self, node):
        name = _type_name(node.func)
        if name in POSITIONAL_TYPES and node.args:
            self._site(node, f'constructor:{name}', positional=_positional_count(node.args),
                       keywords=tuple(k.arg for k in node.keywords))
        if (isinstance(node.func, ast.Attribute) and node.func.attr == '_make'
                and _type_name(node.func.value) in POSITIONAL_TYPES):
            self._site(node, f'make:{_type_name(node.func.value)}')
        if isinstance(node.func, ast.Name) and node.func.id in ('zip', 'enumerate'):
            function = self.functions[-1] if self.functions else None
            for arg in node.args:
                fields = _fields_type(arg)
                if fields:
                    self._site(node, f'{node.func.id}-fields:{fields}', widths=_tuple_widths(node, function))
                elif isinstance(arg, ast.Name) and arg.id in CHANCE_INSTANCE_NAMES:
                    self._site(node, f'{node.func.id}-instance:ChanceInputs', widths=_tuple_widths(node, function))
        for arg in node.args:
            if isinstance(arg, ast.Starred) and isinstance(arg.value, ast.Name) and arg.value.id in CHANCE_INSTANCE_NAMES:
                self._site(node, 'starred-instance:ChanceInputs')
        self.generic_visit(node)

    def visit_Subscript(self, node):
        fields = _fields_type(node.value)
        if fields:
            self._site(node, f'index-fields:{fields}')
        elif isinstance(node.value, ast.Name) and node.value.id in CHANCE_INSTANCE_NAMES:
            self._site(node, 'index-instance:ChanceInputs')
        self.generic_visit(node)


def scan_source(text, filename):
    scanner = _PositionalScanner(filename)
    scanner.visit(ast.parse(text))
    return scanner.sites


def scan_tree():
    sites = []
    for path in sorted((ROOT / 'gpu_engine').glob('*.py')):
        sites += scan_source(path.read_text(encoding='utf-8'), path.name)
    return sites


def audit_problems(sites, inventory, chance_fields):
    problems, found = [], {}
    for site in sites:
        found.setdefault((site['file'], site['scope'], site['kind']), []).append(site)
    for key in sorted(set(found) - set(inventory)):
        problems.append(f'undeclared positional consumer {key} at line(s) {[s["line"] for s in found[key]]}')
    for key in sorted(set(inventory) - set(found)):
        problems.append(f'declared positional consumer {key} not found (stale inventory)')
    appended = tuple(chance_fields[ORIGINAL_PREFIX:])
    for key in sorted(set(inventory) & set(found)):
        sites_here, row = found[key], inventory[key]
        if len(sites_here) != 1:
            problems.append(f'{key} occurs {len(sites_here)} times; declared once')
        for site in sites_here:
            if key[2].startswith('constructor:'):
                if site['positional'] != ORIGINAL_PREFIX:
                    problems.append(f'{key} line {site["line"]}: {site["positional"]} positional arguments, not exactly '
                                    f'the original {ORIGINAL_PREFIX}')
                stray = [k for k in site['keywords'] if k not in appended]
                if stray:
                    problems.append(f'{key} line {site["line"]}: keywords {stray!r} are not appended streams')
            for name in row['full_width']:
                width = site['widths'].get(name)
                if width != len(chance_fields):
                    problems.append(f'{key} line {site["line"]}: {name} has {width} entries, not one per field '
                                    f'({len(chance_fields)})')
    return problems


# ---------------------------------------------------------------------------------------------------------------------
# Tests (pure Python unless marked).

class PlannerDeclarationReaderTests(unittest.TestCase):
    """(a) on the working tree, and the reader's and checkers' own controls."""

    def test_the_tree_mirrors_agree_with_the_declared_composition(self):
        declarations = tree_declarations()
        final = manifest.forward(manifest.BASE, manifest.ORDER, manifest.DELTAS)[-1]
        self.assertEqual(boundary_problems('W13-binding', declarations, final), [])
        for path in PLANNERS:
            with self.subTest(path=path):
                self.assertEqual(declarations[path]['random_power_form'], 'table')
                self.assertEqual(declarations[path]['residual_ties_codes'], ('RESIDUAL_TIES_NATIVE_ORDER_UNSUPPORTED',))

    def test_reader_forms(self):
        single = planner_declaration('RANDOM_POWER_OBSERVATION = Observation("modulo", PSYWAVE_MODULUS)\n')
        self.assertEqual((single['random_power_form'], single['random_power_observations'], single['residual_tie_kinds']),
                         ('single', (f'modulo:{finite_law.PSYWAVE_MODULUS}',), None))
        absent = planner_declaration('X = 1\n')
        self.assertEqual((absent['random_power_form'], absent['random_power_observations'],
                          absent['residual_ties_refused_columns']), ('absent', (), None))
        table = planner_declaration('\n'.join((
            'A = Observation("modulo", 101)', 'B = Observation("modulo", 3)',
            '_RANDOM_POWER_READERS = ((("formula_moves", "psywave"), A), (("random_power", "tri_attack"), B))',
            'RESIDUAL_TIES_KINDS = (("ingrain", 0),)', 'RESIDUAL_TIES_NATIVE_ORDER_COLUMNS = frozenset((2, 1))',
            'R = "RESIDUAL_TIES_NATIVE_ORDER_UNSUPPORTED"', '')))
        self.assertEqual(table['random_power_readers'],
                         ('formula_moves.psywave:modulo:101', 'random_power.tri_attack:modulo:3'))
        self.assertEqual((table['residual_tie_kinds'], table['residual_ties_refused_columns'], table['residual_ties_codes']),
                         (('ingrain:0',), ('1', '2'), ('RESIDUAL_TIES_NATIVE_ORDER_UNSUPPORTED',)))

    def test_an_assigned_but_unreadable_declaration_is_refused_not_absent(self):
        for text in ('_RANDOM_POWER_READERS = make_readers()\n', 'RESIDUAL_TIES_KINDS = load()\n',
                     'RANDOM_POWER_OBSERVATION = Observation("modulo", UNKNOWN)\n'):
            with self.subTest(text=text), self.assertRaises(LayoutError):
                planner_declaration(text)

    def test_boundary_checker_negatives(self):
        declarations = tree_declarations()
        final = manifest.forward(manifest.BASE, manifest.ORDER, manifest.DELTAS)[-1]
        drifted = dict(declarations)
        drifted[PLANNERS[1]] = {**declarations[PLANNERS[1]],
                                'random_power_observations': declarations[PLANNERS[1]]['random_power_observations'][:-1]}
        self.assertNotEqual(boundary_problems('W13-binding', drifted, final), [])
        w13 = dict(zip(STEPS, manifest.forward(manifest.BASE, manifest.ORDER, manifest.DELTAS)))['W13']
        problems = boundary_problems('W13', declarations, w13)
        self.assertTrue(any('INCOMPLETE' in p for p in problems), problems)
        renamed = {path: {**d, 'random_power_readers': tuple(reversed(d['random_power_readers']))}
                   for path, d in declarations.items()}
        self.assertNotEqual(boundary_problems('W13-binding', renamed, final), [])

    def test_refinement_checker_negatives(self):
        current = tree_declarations()[PLANNERS[0]]
        self.assertEqual(refinement_problems('tree', [('a', current), ('b', current)]), [])
        withdrawn = {**current, 'random_power_observations': current['random_power_observations'][:1]}
        self.assertNotEqual(refinement_problems('tree', [('a', current), ('b', withdrawn)]), [])
        reordered = {**current, 'residual_tie_kinds': tuple(reversed(current['residual_tie_kinds']))}
        self.assertNotEqual(refinement_problems('tree', [('a', current), ('b', reordered)]), [])
        unrefused = {**current, 'residual_ties_refused_columns': ()}
        self.assertNotEqual(refinement_problems('tree', [('a', current), ('b', unrefused)]), [])


class LogicalIdentityTests(unittest.TestCase):
    """(b) the logical-complete W13 and W13+W15 identities, chained from the accepted base digest."""

    def test_chain_hangs_from_the_accepted_base(self):
        records = logical_records()
        self.assertEqual([r['identity'] for r in records], ['W13-complete', 'W13+W15'])
        self.assertEqual(manifest.step_records()[0]['digest'], manifest.FROZEN_STEP_DIGESTS['base'])
        self.assertEqual(logical_link_problems(records, manifest.FROZEN_STEP_DIGESTS['base']), [])
        relinked = [dict(r) for r in records]
        relinked[1]['predecessor'] = manifest.FROZEN_STEP_DIGESTS['base']
        self.assertNotEqual(logical_link_problems(relinked, manifest.FROZEN_STEP_DIGESTS['base']), [])
        self.assertNotEqual(records[0]['digest'], manifest.FROZEN_STEP_DIGESTS['W13'])   # never the incomplete merge's

    def test_w13_complete(self):
        layout = manifest.forward(manifest.BASE, LOGICAL_STEPS[0][1], manifest.DELTAS)[-1]
        storage = manifest.read_tree(manifest.STORAGE)
        accepted = manifest.accepted_storage_sets(storage)
        self.assertTrue(manifest.storage_complete(layout, manifest.storage_layout(storage)[0]))
        # Gen 3 wave 2: the W13-complete set is the generation its own declared generations reach (the newest through
        # K), not the tree's newest; the W05 generation after it is the wave-2 manifest's.
        self.assertEqual(frozenset(layout['battle_state']), accepted[len(layout['storage_generations'])])
        self.assertEqual(len(layout['battle_state']), 83)
        self.assertEqual(layout['move_table'], (*manifest.BASE['move_table'], 'residual_volatiles'))
        for bank in layout['key_banks']:
            self.assertIn(bank, layout['suspension_fields'])
        self.assertEqual(manifest.partition_summary(layout),
                         {'random_power': {'all': 101, 'formula_moves.psywave': 101},
                          'residual_ties': manifest.EXPECTED_PARTITIONS['W13-binding']['residual_ties']})
        identity = manifest.conditioned_identity(layout)
        self.assertEqual((tuple(identity['keyword_only']), tuple(identity['saved_banks'])),
                         manifest.EXPECTED_IDENTITIES['W13-binding'])
        self.assertEqual(tuple(identity['positional']), manifest.BASE['complete_key_positional'])
        self.assertEqual(tuple(identity['capsule_fields']), manifest.BASE['capsule_fields'])

    def test_w13_plus_w15_is_the_tree_and_the_actual_chain(self):
        complete = manifest.forward(manifest.BASE, LOGICAL_STEPS[0][1], manifest.DELTAS)[-1]
        layout = manifest.forward(manifest.BASE, LOGICAL_STEPS[1][1], manifest.DELTAS)[-1]
        self.assertEqual(layout, manifest.wave1_layout())     # Gen 3 wave 2: the tree's unchanged prefix through K
        self.assertEqual(layout, manifest.forward(manifest.BASE, manifest.ORDER, manifest.DELTAS)[-1])
        self.assertEqual(manifest.partition_summary(layout), manifest.EXPECTED_PARTITIONS['W13-binding'])
        self.assertEqual(manifest.layout_diff(complete, layout), ['move_table', 'random_power_readers'])
        self.assertEqual(manifest.conditioned_identity(complete), manifest.conditioned_identity(layout))

    def test_frozen_logical_identity_digests(self):
        """REFERENCE NEEDED until the reviewer accepts the values printed by PRINT_LOGICAL_COMMAND."""
        missing = [name for name, value in LOGICAL_IDENTITY_DIGESTS.items() if value is None]
        if missing:
            self.fail(f'REFERENCE NEEDED: {PRINT_LOGICAL_COMMAND} (identities {missing})')
        self.assertEqual({r['identity']: r['digest'] for r in logical_records()}, LOGICAL_IDENTITY_DIGESTS)


class IncompleteHistoricalStepTests(unittest.TestCase):
    """2effffe5c and 4bda9fbbb are INCOMPLETE historical steps: never a bound law, never a closure point."""

    def test_status_matches_the_declared_layouts(self):
        self.assertEqual(tuple(STEP_STATUS), STEPS)
        oldest = manifest.storage_layout(manifest.read_tree(manifest.STORAGE))[0]
        layouts = dict(zip(STEPS, manifest.forward(manifest.BASE, manifest.ORDER, manifest.DELTAS)))
        for step, status in STEP_STATUS.items():
            layout = layouts[step]
            with self.subTest(step=step, status=status):
                # The field SET of a merge is an accepted schema; what is missing there is its storage generation,
                # coordinate and key binding, so its declared storage generations do not add up to its BattleState.
                self.assertEqual(manifest.storage_complete(layout, oldest), status == 'COMPLETE')
                if status == 'INCOMPLETE':
                    self.assertIn('residual_tie_draws', layout['battle_state'])
                    self.assertNotIn('residual_tie_draws', layout['key_banks'])
                    self.assertFalse(any(c.startswith('residual_ties.') for c in layout['coordinates']))
                    self.assertEqual(layout['residual_tie_kinds'], ())

    def test_incomplete_steps_are_never_closure_points_or_logical_identities(self):
        self.assertEqual(COMPLETE_BOUNDARIES, ('base', 'W13-binding'))
        self.assertEqual(set(INCOMPLETE_STEP_COMMITS), {s for s, v in STEP_STATUS.items() if v == 'INCOMPLETE'})
        boundary_commits = {manifest.STEP_COMMITS[s] for s in COMPLETE_BOUNDARIES}
        self.assertEqual(boundary_commits & set(INCOMPLETE_STEP_COMMITS.values()), set())
        for record in logical_records():
            with self.subTest(identity=record['identity']):
                self.assertIsNone(record['commit'])
                self.assertTrue(record['logical'])
                if 'W13' in record['composed_from']:          # W13 never stands without its binding
                    self.assertIn('W13-binding', record['composed_from'])


class PositionalConsumerAuditTests(unittest.TestCase):
    """(d) every positional read of ChanceInputs / BattleState in gpu_engine/*.py is declared, prefix- and width-checked."""

    def chance_fields(self):
        return manifest.class_fields(manifest.read_tree(manifest.TRANSITION), 'ChanceInputs')

    def test_the_original_prefix_is_the_native_six(self):
        fields = self.chance_fields()
        self.assertEqual(fields[:ORIGINAL_PREFIX], manifest.BASE['chance_inputs'][:ORIGINAL_PREFIX])
        self.assertEqual(fields[:ORIGINAL_PREFIX], manifest.BASE['native_step_chance'])

    def test_the_tree(self):
        self.assertEqual(audit_problems(scan_tree(), POSITIONAL_CONSUMERS, self.chance_fields()), [])

    def test_audit_negatives(self):
        fields = self.chance_fields()
        width = len(fields)
        seventh = scan_source('def f(d):\n    return ChanceInputs(d, d, d, d, d, d, d)\n', 'x.py')
        row = {('x.py', 'f', 'constructor:ChanceInputs'): {'full_width': (), 'status': ''}}
        self.assertNotEqual(audit_problems(seventh, row, fields), [])
        self.assertNotEqual(audit_problems(seventh, {}, fields), [])                        # undeclared
        self.assertNotEqual(audit_problems([], row, fields), [])                            # stale inventory
        starred = 'def f(a, z):\n    return t.ChanceInputs(a, *(z for _ in range({})), a, effect=a)\n'
        self.assertEqual(audit_problems(scan_source(starred.format(4), 'x.py'), row, fields), [])
        self.assertNotEqual(audit_problems(scan_source(starred.format(5), 'x.py'), row, fields), [])
        unknown = scan_source('def f(xs):\n    return ChanceInputs(*xs)\n', 'x.py')
        self.assertNotEqual(audit_problems(unknown, row, fields), [])
        stray = scan_source('def f(a):\n    return ChanceInputs(a, a, a, a, a, a, draws=a)\n', 'x.py')
        self.assertNotEqual(audit_problems(stray, row, fields), [])
        narrow = 'def g(chance_inputs):\n    shapes = {}\n    for v, s in zip(chance_inputs, shapes):\n        pass\n'
        zip_row = {('x.py', 'g', 'zip-instance:ChanceInputs'): {'full_width': ('shapes',), 'status': ''}}
        full = '(' + ', '.join(['1'] * width) + ')'
        self.assertEqual(audit_problems(scan_source(narrow.format(full), 'x.py'), zip_row, fields), [])
        short = '(' + ', '.join(['1'] * (width - 1)) + ')'
        self.assertNotEqual(audit_problems(scan_source(narrow.format(short), 'x.py'), zip_row, fields), [])
        for text in ('X = BattleState._fields[3]\n', 'def h(chance_inputs):\n    return chance_inputs[6]\n',
                     'def h(chance_inputs):\n    return f(*chance_inputs)\n', 'Y = ChanceInputs._make(z)\n',
                     'def h(v):\n    return BattleState(v)\n'):
            with self.subTest(text=text):
                self.assertNotEqual(audit_problems(scan_source(text, 'x.py'), {}, fields), [])


class SupplementGitHistoryGateTests(unittest.TestCase):
    def test_missing_history_fails_when_required_and_skips_otherwise(self):
        self.assertEqual(manifest.REQUIRE_GIT_HISTORY_ENV, 'POKEZERO_REQUIRE_GIT_HISTORY')
        self.assertEqual(manifest.git_history_gate(False, {manifest.REQUIRE_GIT_HISTORY_ENV: '1'}), 'fail')
        self.assertEqual(manifest.git_history_gate(False, {}), 'skip')
        self.assertIsNone(manifest.git_history_gate(True, {manifest.REQUIRE_GIT_HISTORY_ENV: '1'}))
        self.assertEqual(candidate_rev({}), 'HEAD')
        self.assertEqual(candidate_rev({CANDIDATE_ENV: ROUND2_HEAD}), ROUND2_HEAD)


def _has_supplement_history(candidate):
    if not manifest._has_history():
        return False
    try:
        for rev in (candidate, ROUND2_HEAD, manifest.STEP_COMMITS['W13-binding'], manifest.WAVE1_PREFIX_END):
            manifest._git('rev-parse', '--verify', '--quiet', rev + '^{commit}')
        return True
    except (OSError, subprocess.CalledProcessError):
        return False


class SupplementGitHistoryTests(unittest.TestCase):
    """Needs the branch history. A skip is NOT evidence: the closure run sets POKEZERO_REQUIRE_GIT_HISTORY=1, which makes
    missing history (or an unresolvable candidate) a FAILURE."""

    def setUp(self):
        self.candidate = candidate_rev()
        gate = manifest.git_history_gate(_has_supplement_history(self.candidate), os.environ)
        if gate == 'fail':
            self.fail(f'GIT HISTORY REQUIRED and missing ({manifest.REQUIRE_GIT_HISTORY_ENV}=1): the manifest history, '
                      f'{ROUND2_HEAD}, K {manifest.WAVE1_PREFIX_END} or the candidate {self.candidate} does not resolve here')
        if gate == 'skip':
            self.skipTest(f'GIT HISTORY REQUIRED (a skip is not evidence; {manifest.REQUIRE_GIT_HISTORY_ENV}=1 makes it '
                          'a failure)')

    def test_first_parent_history_through_the_candidate(self):
        binding = manifest.STEP_COMMITS['W13-binding']
        reviewed = (manifest.FIRST_PARENT_ORDER[manifest.FIRST_PARENT_ORDER.index(binding) + 1:]
                    + ROUND2_FIRST_PARENT_ORDER)
        listed = later_first_parent(self.candidate)
        self.assertEqual(listed[:len(reviewed)], reviewed)

    def test_actual_planner_declarations_at_each_boundary(self):
        layouts = dict(zip(STEPS, manifest.forward(manifest.BASE, manifest.ORDER, manifest.DELTAS)))
        boundaries = boundary_declarations()
        problems = []
        for step, declarations in boundaries.items():
            problems += boundary_problems(step, declarations, layouts[step])
        for path in PLANNERS:
            problems += refinement_problems(path, [(step, boundaries[step][path]) for step in STEPS])
        self.assertEqual(problems, [])

    def test_later_first_parent_commits_do_not_move_the_structures(self):
        # Gen 3 wave 2: every first-parent commit after the binding THROUGH K (the unchanged prefix) is checked here;
        # the W05 boundary after K and the immobility after it are the wave-2 manifest's
        # (tests/test_gpu_engine_gen3_int_wave2_manifest.py).
        binding = declarations_at(manifest.STEP_COMMITS['W13-binding'])
        final = manifest.forward(manifest.BASE, manifest.ORDER, manifest.DELTAS)[-1]
        want = {k: final[k] for k in manifest.GIT_STRUCTURES}
        listed = later_first_parent(manifest.WAVE1_PREFIX_END)
        self.assertGreater(len(listed), 0)
        self.assertEqual(listed[-1], manifest.WAVE1_PREFIX_END)
        for rev in listed:
            got = manifest.extract(lambda path, rev=rev: manifest._git('show', f'{rev}:{path}'), manifest.GIT_STRUCTURES,
                                   tolerant=True)
            with self.subTest(later_commit=rev):
                self.assertEqual(declarations_at(rev), binding)
                self.assertEqual(got, want)        # an unreadable structure is None and fails here
        self.assertEqual(tree_declarations(), binding)

    def test_frozen_planner_boundary_digest(self):
        """REFERENCE NEEDED until the reviewer accepts the value printed by PRINT_BOUNDARIES_COMMAND."""
        if PLANNER_BOUNDARY_DIGEST is None:
            self.fail(f'REFERENCE NEEDED: {PRINT_BOUNDARIES_COMMAND}')
        self.assertEqual(planner_boundary_digest(boundary_declarations()), PLANNER_BOUNDARY_DIGEST)


def print_logical_identities():
    print(json.dumps({r['identity']: r['digest'] for r in logical_records()}, indent=1))


def print_planner_boundaries():
    boundaries = boundary_declarations()
    print(json.dumps({'boundaries': json.loads(manifest.canonical(boundaries)),
                      'digest': planner_boundary_digest(boundaries)}, indent=1, sort_keys=True))


if __name__ == '__main__':
    if '--print-logical-identities' in sys.argv:
        print_logical_identities()
    elif '--print-planner-boundaries' in sys.argv:
        print_planner_boundaries()
    else:
        unittest.main()
