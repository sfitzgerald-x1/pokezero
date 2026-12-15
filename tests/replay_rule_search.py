"""The enrolment search for replay rules, its closure, the structural guard and the computed dispositions.

Standard library only. The search has four layers.

1. Direct matches. Each field's markers (pokezero.replay_rules.FieldSpec.markers) are matched in every
   searched file: tests and the JavaScript comparisons included. Names match case-insensitively with a
   space, underscore, hyphen or nothing between words. Leaves match as exact identifiers, events match
   literally, and patterns are raw expressions. A hit inside one of the field's `exclude` senses does not
   count; those hits are tallied so that an exclusion is visible. Two more keys cover the revision
   identity and the request law.
2. Closure (Python only). A decision symbol is a top-level function, class or assignment of a directly
   matched module whose source contains a hit. A module that reaches a decision symbol through an
   import alias, an attribute reference or a call is a carrier of that key. The closure follows two
   hops, and it stops at the engine's step entry points, whose behaviour is bound to the engine's
   revision by construction.
3. The structural guard, applied to every enrolled Python pair whatever its disposition. An enrolled
   reader may not branch on a revision token except to refuse: a ternary, or an if/while/match whose
   test reads a revision token, is a violation unless the branch only raises or returns a constant. It
   also may not compare a rule value as a bare constant: a string equal to one of a field's choices
   compared with anything other than that field's registry accessor. And it may not compare a field's
   accessor with a literal that is not one of that field's current values (a stale value can never match).
4. Computed dispositions (predicates). A predicate never gives production code a safe disposition
   merely because it has no branch. 'engine implementation' is computed only inside the engine step's
   static import closure.

What the guard cannot see: a reader that hard-codes one revision's arithmetic without a branch (only a
behavioural witness finds it); a rule carried as data through a table built elsewhere; a reader more
than two hops from a match; and dynamic imports.
"""
from __future__ import annotations

import ast
import bisect
import io
import os
from pathlib import Path
import re
import tokenize

from pokezero import replay_rules as rr

ROOT = Path(__file__).resolve().parents[1]
SEARCHED = ('src/pokezero', 'gpu_engine', 'scripts', 'tests')
SUFFIXES = ('.py', '.js', '.mjs', '.cjs', '.sh')
SKIPPED_DIRS = {'__pycache__', 'node_modules'}

REVISION_KEY = 'revision'
REQUEST_KEY = 'request'
REGISTRY_OWNERS = frozenset(('src/pokezero/replay_rules.py', 'gpu_engine/replay_rules_device.py',
                             'gpu_engine/request_law.py'))
# The search, its table and its test contain every marker by construction.
SELF = frozenset(('tests/replay_rule_search.py', 'tests/replay_rule_enrolment.py',
                  'tests/test_gpu_engine_replay_rule_enrolment.py'))

REVISION_MARKERS = rr.Markers(
    names=('simulator revision', 'showdown revision', 'mechanics revision', 'showdown commit', 'source commit label'),
    patterns=(r'f76228a1', r'24c80eef'))
REQUEST_MARKERS = rr.Markers(
    names=('request seats', 'requested seats', 'seat requests', 'raw forced', 'request law'),
    leaves=('forced_switch',))

# The engine step's entry points: the closure does not continue through them.
KERNEL_ROOT = 'gpu_engine/transition.py'
KERNEL_ENTRY = frozenset(('step', 'step_with_chance', 'step_with_public', 'initialize', 'initialize_with_public',
                          'action_mask', 'legal_actions'))
CLOSURE_HOPS = 2


def _word(word):
    return re.escape(word)


def name_regex(name):
    """A name in its normalised forms: any case, words joined by a space, underscore, hyphen or nothing."""
    words = [w for w in re.split(r'\s+', name.strip()) if w]
    body = r'[\s_\-]?'.join(_word(w) for w in words)
    lead = r'(?<![A-Za-z0-9])' if len(words[0]) <= 5 else ''
    return lead + body


def compile_markers(markers):
    include = [re.compile(name_regex(n), re.IGNORECASE) for n in markers.names]
    include += [re.compile(r'(?<![A-Za-z0-9_])' + re.escape(leaf) + r'(?![A-Za-z0-9_])') for leaf in markers.leaves]
    include += [re.compile(re.escape(e)) for e in markers.events]
    include += [re.compile(p, re.IGNORECASE) for p in markers.patterns]
    exclude = [re.compile(x, re.IGNORECASE) for x in markers.exclude]
    return include, exclude


def keys():
    table = {spec.name: spec.markers for spec in rr.FIELDS}
    table[REVISION_KEY] = REVISION_MARKERS
    table[REQUEST_KEY] = REQUEST_MARKERS
    return {key: compile_markers(m) for key, m in table.items()}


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


def hits(text, compiled):
    """(line numbers of surviving hits, number of hits removed by an exclusion)."""
    include, exclude = compiled
    spans = [m.span() for x in exclude for m in x.finditer(text)]
    starts = None
    lines, dropped = set(), 0
    for regex in include:
        for m in regex.finditer(text):
            a, b = m.span()
            if spans and any(a < e and s < b for s, e in spans):
                dropped += 1
                continue
            if starts is None:
                starts = [0] + [m.end() for m in re.finditer('\n', text)]
            lines.add(bisect.bisect_right(starts, a))
    return lines, dropped


# ---- Python structure -----------------------------------------------------------------------------------

def module_name(relative):
    p = relative[:-3] if relative.endswith('.py') else relative
    if p.startswith('src/'):
        p = p[4:]
    if p.endswith('/__init__'):
        p = p[:-9]
    return p.replace('/', '.')


class Module:
    def __init__(self, relative, text):
        self.relative, self.text, self.name = relative, text, module_name(relative)
        self.tree = None
        if relative.endswith('.py'):
            try:
                self.tree = ast.parse(text)
            except SyntaxError:
                self.tree = None

    def top_level(self):
        """(name, first line, last line) of each top-level definition and assignment."""
        if self.tree is None:
            return []
        out = []
        for node in self.tree.body:
            names = []
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                names = [node.name]
            elif isinstance(node, (ast.Assign, ast.AnnAssign)):
                targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                names = [t.id for t in targets if isinstance(t, ast.Name)]
            for n in names:
                out.append((n, node.lineno, node.end_lineno))
        return out

    def imports(self):
        """alias -> (module, symbol or None): what each local name refers to (computed once)."""
        cached = getattr(self, '_imports', None)
        if cached is not None:
            return cached
        out = self._imports = {}
        if self.tree is None:
            return out
        package = self.name.rsplit('.', 1)[0] if '.' in self.name else ''
        for node in ast.walk(self.tree):
            if isinstance(node, ast.Import):
                for a in node.names:
                    out[a.asname or a.name.split('.')[0]] = (a.name if a.asname else a.name.split('.')[0], None)
                    if a.asname is None:
                        out.setdefault(a.name, (a.name, None))
            elif isinstance(node, ast.ImportFrom):
                base = node.module or ''
                if node.level:
                    parts = package.split('.') if package else []
                    parts = parts[:len(parts) - (node.level - 1)] if node.level > 1 else parts
                    base = '.'.join(parts + ([base] if base else []))
                for a in node.names:
                    out[a.asname or a.name] = (base, a.name)
        return out

    def references(self, within=None):
        """Every (module, symbol) this module (or one node of it) reaches by alias, attribute or call (memoised)."""
        memo = self.__dict__.setdefault('_references', {})
        key = id(within)
        if key not in memo:
            memo[key] = self._references_of(within)
        return memo[key]

    def _references_of(self, within):
        found = set()
        if self.tree is None:
            return found
        aliases = self.imports()
        scope = self.tree if within is None else within
        used = {n.id for n in ast.walk(scope) if isinstance(n, ast.Name)}
        for alias, (module, symbol) in aliases.items():
            if symbol is not None and (within is None or alias in used):
                found.add((module, symbol))          # from module import symbol
        for node in ast.walk(scope):
            if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id in aliases:
                module, symbol = aliases[node.value.id]
                target = module if symbol is None else module + '.' + symbol
                found.add((target, node.attr))
        return found


# Tracker, encoder and request families replay rules into the model's inputs; they are never the kernel,
# even when the step imports them, and the closure does not pass through them.
NOT_KERNEL = re.compile(r'^gpu_engine\.(?:public_|private_|engine_device_|engine_public_|engine_private_|engine_lifecycle|'
                        r'engine_request|encoder_|trace_memo|lane_index)')


def _top_level_imports(module):
    """What a module imports at its top level (function-level imports are lazy and do not count)."""
    out = set()
    if module.tree is None:
        return out
    package = module.name.rsplit('.', 1)[0] if '.' in module.name else ''
    for node in module.tree.body:
        if isinstance(node, ast.Import):
            out.update(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            base = node.module or ''
            if node.level:
                parts = package.split('.') if package else []
                parts = parts[:len(parts) - (node.level - 1)] if node.level > 1 else parts
                base = '.'.join(parts + ([base] if base else []))
            out.add(base)
            out.update(base + '.' + a.name for a in node.names)
    return out


def kernel_closure(modules):
    """The engine step's mechanics: transition.py's top-level import closure within gpu_engine, without the
    tracker, encoder and request families (module paths)."""
    by_name = {m.name: m for m in modules.values() if m.relative.startswith('gpu_engine/')}
    seen, todo = set(), [module_name(KERNEL_ROOT)]
    while todo:
        name = todo.pop()
        if name in seen or name not in by_name or NOT_KERNEL.match(name):
            continue
        seen.add(name)
        todo.extend(d for d in _top_level_imports(by_name[name]) if d in by_name and d not in seen)
    return {by_name[n].relative for n in seen}


# ---- the structural guard ------------------------------------------------------------------------------

REVISION_TOKEN = re.compile(r'f76228a1|24c80eef')
REVISION_NAMES = re.compile(r'^(?:[A-Z][A-Z0-9_]*_REVISION|showdown_revision|simulator_revision|ENGINE_REVISION)$')


def _is_presence_test(node):
    """`x is None` / `x is not None`: whether a revision was given, not which one."""
    return (isinstance(node, ast.Compare) and len(node.ops) == 1 and isinstance(node.ops[0], (ast.Is, ast.IsNot))
            and isinstance(node.comparators[0], ast.Constant) and node.comparators[0].value is None)


def _reads_revision(node):
    if _is_presence_test(node):
        return False
    if isinstance(node, ast.BoolOp):
        return any(_reads_revision(v) for v in node.values)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
        return _reads_revision(node.operand)
    for sub in ast.walk(node):
        if isinstance(sub, ast.Constant) and isinstance(sub.value, str) and REVISION_TOKEN.search(sub.value):
            return True
        if isinstance(sub, ast.Name) and REVISION_NAMES.match(sub.id):
            return True
        if isinstance(sub, ast.Attribute) and REVISION_NAMES.match(sub.attr):
            return True
    return False


def _refusal(body):
    """A branch that only refuses: raise, or a test's skipTest or fail. A branch that returns or assigns anything
    (a constant and None included) produces a value on a revision and is not a refusal."""
    if not body:
        return False
    for stmt in body:
        if isinstance(stmt, ast.Raise):
            continue
        if (isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call)
                and isinstance(stmt.value.func, ast.Attribute) and stmt.value.func.attr in ('skipTest', 'fail')):
            continue                            # a test refusing to run outside its pinned world
        return False
    return True


def _choices():
    out = {}
    for spec in rr.FIELDS:
        for choice in spec.choices:
            out.setdefault(choice, set()).add(spec.name)
    return out


def _stale_values(node):
    """(field, literal) pairs where a registry field accessor is compared, by equality or membership, with a
    string literal that is not one of that field's current values: a comparison that can never hold."""
    specs = {spec.name: spec for spec in rr.FIELDS}
    operands = [node.left] + list(node.comparators)
    fields = [o.attr for o in operands if isinstance(o, ast.Attribute) and o.attr in specs]
    if not fields:
        return []
    literals = []
    for o in operands:
        if isinstance(o, ast.Constant) and isinstance(o.value, str):
            literals.append(o.value)
        elif isinstance(o, (ast.Tuple, ast.List, ast.Set)):
            literals.extend(e.value for e in o.elts if isinstance(e, ast.Constant) and isinstance(e.value, str))
    return [(f, v) for f in fields for v in literals if v not in specs[f].choices]


def _choice_fields():
    return {v: name for name, spec in rr.SPECS.items() for v in spec.choices}


def rule_constants_by_field(text):
    """Sorted [(constant, field_name)] for string constants in code that spell a current rule value."""
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return []
    by_val = _choice_fields()
    docs = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant):
            docs.add(id(node.value))
    found = {(n.value, by_val[n.value]) for n in ast.walk(tree)
             if isinstance(n, ast.Constant) and isinstance(n.value, str) and n.value in by_val and id(n) not in docs}
    return sorted(found)


def rule_constants(text):
    """String constants in a module's code that spell a current rule value (a value of its own), sorted."""
    return [value for value, _ in rule_constants_by_field(text)]


def guard(text):
    """Violations of the structural guard in Python source: [(line, reason)]."""
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return []
    choices = _choices()
    out = []
    for node in ast.walk(tree):
        if isinstance(node, ast.IfExp) and _reads_revision(node.test):
            out.append((node.lineno, 'selects a value on a revision'))
        elif isinstance(node, (ast.If, ast.While)) and _reads_revision(node.test):
            if not (_refusal(node.body) and not node.orelse):
                out.append((node.lineno, 'branches on a revision'))
        elif isinstance(node, ast.Match) and _reads_revision(node.subject):
            out.append((node.lineno, 'matches on a revision'))
        elif isinstance(node, ast.Compare) and _stale_values(node):
            field, value = _stale_values(node)[0]
            out.append((node.lineno, f'compares {field} with {value!r}, which is not one of its values'))
        elif isinstance(node, ast.Compare) and all(isinstance(op, (ast.Eq, ast.NotEq, ast.Is, ast.IsNot)) for op in node.ops):
            # Equality only: a membership test reads a key or a member, not a rule value.
            operands = [node.left] + list(node.comparators)
            consts = [o for o in operands if isinstance(o, ast.Constant) and isinstance(o.value, str) and o.value in choices]
            if consts:
                fields = set().union(*(choices[c.value] for c in consts))
                accessor = any(isinstance(o, ast.Attribute) and o.attr in fields for o in operands)
                if not accessor:
                    out.append((node.lineno, f'compares a rule value {consts[0].value!r} without its registry accessor'))
    return sorted(out)


# ---- predicates -----------------------------------------------------------------------------------------

def _prose_lines(relative, text):
    """Lines that hold only comments, docstrings or other bare string statements."""
    lines = set()
    if relative.endswith('.py'):
        try:
            for tok in tokenize.generate_tokens(io.StringIO(text).readline):
                if tok.type == tokenize.COMMENT:
                    lines.add(tok.start[0])
            tree = ast.parse(text)
        except (SyntaxError, tokenize.TokenError, IndentationError):
            return set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
                lines.update(range(node.lineno, node.end_lineno + 1))
        return lines
    block = False
    for number, line in enumerate(text.splitlines(), start=1):
        s = line.strip()
        if block:
            lines.add(number)
            if '*/' in s:
                block = False
            continue
        if s.startswith(('//', '#', '*')):
            lines.add(number)
        elif s.startswith('/*'):
            lines.add(number)
            block = '*/' not in s
    return lines


def _vocabulary_lines(text):
    """Lines holding only string elements of a list, tuple, set or dict display that no comparison reads."""
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return set(), set()
    display, compared = set(), set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
            for e in node.elts:
                if isinstance(e, ast.Constant) and isinstance(e.value, str):
                    display.update(range(e.lineno, e.end_lineno + 1))
        elif isinstance(node, ast.Dict):
            for e in list(node.keys) + list(node.values):
                if isinstance(e, ast.Constant) and isinstance(e.value, str):
                    display.update(range(e.lineno, e.end_lineno + 1))
        elif isinstance(node, ast.Compare):
            for e in [node.left] + list(node.comparators):
                compared.update(range(e.lineno, e.end_lineno + 1))
    return display, compared


P_TEST = 'P-test: a test module; the structural guard applies, and it is not a gate oracle'
P_PROSE = 'P-prose: every hit is in a comment, docstring or bare string'
P_VOCABULARY = 'P-vocabulary: every hit is a string element of a display that no comparison reads'
P_CARRIER = 'P-carrier: reaches {via} through an alias, attribute or call; inherits that reader'
P_KERNEL = "P-kernel: inside the engine step's static import closure, bound to the engine's revision"
P_PROVENANCE = 'P-provenance: revision tokens used only as identities; the guard finds no branch on them'

COMPUTED_KINDS = {P_TEST: 'off-model audit', P_PROSE: 'unrelated match', P_VOCABULARY: 'unrelated match',
                  P_KERNEL: 'engine implementation', P_PROVENANCE: 'identity'}


_CACHE = {}


def _cached(kind, text, compute):
    """Per-text memo: a file's prose, vocabulary and guard findings are computed once per process."""
    k = (kind, hash(text), len(text))
    if k not in _CACHE:
        _CACHE[k] = compute(text)
    return _CACHE[k]


def predicate(key, relative, text, lines, kernel, carrier_via=None):
    """The computed disposition for one pair, or None when it needs a hand label."""
    if relative.startswith('tests/'):
        return P_TEST
    if carrier_via is not None and not lines:
        return P_CARRIER.format(via=carrier_via)
    prose = _cached(('prose', relative.endswith('.py')), text, lambda t: _prose_lines(relative, t))
    if lines and lines <= prose:
        return P_PROSE
    if relative.endswith('.py'):
        display, compared = _cached('vocabulary', text, _vocabulary_lines)
        code = lines - prose
        if code and code <= display and not (code & compared):
            return P_VOCABULARY
        if relative in kernel and key != REQUEST_KEY:
            return P_KERNEL
        if key == REVISION_KEY and not _cached('guard', text, guard):
            return P_PROVENANCE
    return None


# ---- the whole search ------------------------------------------------------------------------------------

class Result:
    def __init__(self):
        self.pairs = {}          # (key, relative) -> dict(lines=set, via=str|None)
        self.dropped = {}        # key -> hits removed by exclusions
        self.texts = {}
        self.kernel = set()

    def disposition(self, pair):
        key, relative = pair
        entry = self.pairs[pair]
        return predicate(key, relative, self.texts[relative], entry['lines'], self.kernel, entry['via'])


def search(root=ROOT):
    result = Result()
    compiled = keys()
    modules = {}
    for relative, path in searched_files(root):
        if relative in SELF:
            continue
        text = path.read_text(errors='replace')
        result.texts[relative] = text
        if relative.endswith('.py'):
            modules[relative] = Module(relative, text)
        if relative in REGISTRY_OWNERS:
            continue
        for key, markers in compiled.items():
            lines, dropped = hits(text, markers)
            result.dropped[key] = result.dropped.get(key, 0) + dropped
            if lines:
                result.pairs[(key, relative)] = dict(lines=lines, via=None)
    result.kernel = kernel_closure(modules)
    by_name = {m.name: m for m in modules.values()}
    # Decision symbols: top-level definitions of a directly matched production module that contain a hit.
    decisions = {}
    for (key, relative), entry in result.pairs.items():
        if relative.startswith('tests/') or relative not in modules:
            continue
        m = modules[relative]
        for name, first, last in m.top_level():
            if relative == KERNEL_ROOT and name in KERNEL_ENTRY:
                continue
            if any(first <= line <= last for line in entry['lines']):
                decisions.setdefault(key, {})[(m.name, name)] = relative
    for owner in REGISTRY_OWNERS:       # the registry and the law are decisions of their keys
        m = modules.get(owner)
        if m is None:
            continue
        for name, _, _ in m.top_level():
            if not name.startswith('_'):
                key = REQUEST_KEY if owner == 'gpu_engine/request_law.py' else REVISION_KEY
                decisions.setdefault(key, {})[(m.name, name)] = owner
    for hop in range(CLOSURE_HOPS):
        added = {}
        for relative, m in modules.items():
            refs = m.references()
            for key, symbols in decisions.items():
                if (key, relative) in result.pairs:
                    continue
                reached = sorted(f'{mod}.{sym}' for (mod, sym) in refs & symbols.keys())
                if not reached:
                    continue
                result.pairs[(key, relative)] = dict(lines=set(), via=reached[0])
                if relative.startswith('tests/') or m.tree is None:
                    continue
                # Only the definitions that themselves reach a decision carry it on.
                for node in m.tree.body:
                    if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Assign)):
                        continue
                    if m.references(node) & symbols.keys():
                        names = ([node.name] if hasattr(node, 'name') else
                                 [t.id for t in node.targets if isinstance(t, ast.Name)])
                        for name in names:
                            added.setdefault(key, {})[(m.name, name)] = relative
        for key, symbols in added.items():
            decisions.setdefault(key, {}).update(symbols)
    return result


def guard_violations(result):
    """Structural guard over every enrolled Python pair: {(key, relative): [(line, reason)]}."""
    out = {}
    for (key, relative) in result.pairs:
        if relative.endswith('.py'):
            v = _cached('guard', result.texts[relative], guard)
            if v:
                out[(key, relative)] = v
    return out


# ---- closed reference-sleep restoration consumer scan -----------------------------------------------------

# Production sinks allowed to emit or execute reference Rest / joint-sleep restoration (the gate, its guarded
# factory and the bridge scripts behind the gate). Any other file performing restoration fails the scan.
GUARDED_RESTORATION_SINKS = frozenset({
    'src/pokezero/local_showdown.py',
    'src/pokezero/mcts_eval/paper_reference_factory.py',
    'scripts/battle_bridge.mjs',
    'scripts/battle_bridge_reference_rest.mjs',
    'scripts/battle_bridge_reference_sleep.mjs',
})

# Modules implementing the sleep math / evidence / proposals themselves (no restoration commands or opt-ins).
REFERENCE_SLEEP_PRODUCERS = frozenset({
    'src/pokezero/mcts_eval/reference_sleep.py',
    'src/pokezero/mcts_eval/reference_sleep_evidence.py',
    'src/pokezero/mcts_eval/reference_sleep_joint.py',
    'src/pokezero/mcts_eval/reference_sleep_history.py',
    'src/pokezero/mcts_eval/reference_trace.py',
})

# Analysis-only modules permitted to import reference-sleep modules without issuing restoration commands.
REFERENCE_SLEEP_ANALYSIS_IMPORTS = frozenset({
    'scripts/reference_materialization_coverage.py',
})

# Static file-list manifests that name the bridge scripts without importing or invoking them.
REFERENCE_SLEEP_MANIFESTS = frozenset({
    'src/pokezero/s0_transfer_harness.py',
    'gpu_engine/fresh200_source_preflight.cjs',
})

_RESTORATION_OPTIN_KEYWORDS = frozenset({'reference_rest_sleep', 'reference_joint_sleep'})
_RESTORATION_COMMAND_TOKENS = frozenset({
    'referenceRestSleep', 'referenceJointSleep',
    'restoreReferenceSleep', 'bindReferenceRestSources', 'referenceRestState',
})
_RESTORATION_BRIDGE_NAMES = frozenset({
    'battle_bridge_reference_sleep', 'battle_bridge_reference_rest',
    'battle_bridge_reference_sleep.mjs', 'battle_bridge_reference_rest.mjs',
})
_REFERENCE_SLEEP_MODULES = frozenset({
    'reference_sleep', 'reference_sleep_evidence', 'reference_sleep_joint',
})
_JS_RESTORATION_RE = re.compile(
    r'\b(restoreReferenceSleep|bindReferenceRestSources|referenceRestState|'
    r'referenceRestSleep|referenceJointSleep|battle_bridge_reference_sleep|battle_bridge_reference_rest)\b'
)
_JS_MANIFEST_FORBIDDEN_RE = re.compile(
    r'\b(restoreReferenceSleep|bindReferenceRestSources|referenceRestState|'
    r'referenceRestSleep|referenceJointSleep)\b|'
    r'(?:import|require)[^\n]*battle_bridge_reference_(?:sleep|rest)'
)


def _python_restoration_problems(relative, text):
    """Problems in one Python file outside GUARDED_RESTORATION_SINKS, or []."""
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return ['cannot parse Python source for reference-sleep restoration scan']
    issues = []
    # Track imported aliases of reference_sleep* and bridge helpers.
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                parts = alias.name.split('.')
                if any(p in _REFERENCE_SLEEP_MODULES for p in parts):
                    if relative not in (REFERENCE_SLEEP_PRODUCERS | REFERENCE_SLEEP_ANALYSIS_IMPORTS):
                        issues.append(f'line {node.lineno}: unreviewed import of {alias.name}')
        elif isinstance(node, ast.ImportFrom):
            mod_parts = (node.module or '').split('.')
            imported_names = {a.name for a in node.names}
            if (any(p in _REFERENCE_SLEEP_MODULES for p in mod_parts)
                    or (imported_names & _REFERENCE_SLEEP_MODULES)):
                if relative not in (REFERENCE_SLEEP_PRODUCERS | REFERENCE_SLEEP_ANALYSIS_IMPORTS):
                    issues.append(f'line {node.lineno}: unreviewed from-import of {node.module or ""}')
        elif isinstance(node, ast.Call):
            for kw in node.keywords:
                if kw.arg in _RESTORATION_OPTIN_KEYWORDS:
                    issues.append(f'line {node.lineno}: passes restoration opt-in {kw.arg}= outside guarded sinks')
        elif isinstance(node, ast.Constant) and type(node.value) is str:
            val = node.value
            if val in _RESTORATION_COMMAND_TOKENS or val in _RESTORATION_OPTIN_KEYWORDS:
                issues.append(f'line {node.lineno}: restoration token {val!r} outside guarded sinks')
            elif (any(b in val for b in _RESTORATION_BRIDGE_NAMES)
                  and relative not in REFERENCE_SLEEP_MANIFESTS):
                issues.append(f'line {node.lineno}: references restoration bridge {val!r} outside guarded sinks')
    return issues


def _js_restoration_problems(relative, text):
    """Problems in one JS/MJS/CJS file outside GUARDED_RESTORATION_SINKS, or []."""
    if relative in REFERENCE_SLEEP_MANIFESTS:
        hit = _JS_MANIFEST_FORBIDDEN_RE.search(text)
        return [f'manifest file invokes or imports restoration symbol {hit.group(1)!r}'] if hit else []
    hits_found = sorted({m.group(1) for m in _JS_RESTORATION_RE.finditer(text)})
    if hits_found:
        return [f'references restoration symbols {hits_found} outside guarded sinks']
    return []


def reference_sleep_consumer_problems(root=ROOT, extra_files=None):
    """{relative: [problem, ...]} for every production file that performs or imports ungated reference-sleep
    restoration. Covers Python opt-ins, direct command construction, imported aliases and JS/MJS/CJS bridges."""
    files = {}
    for relative, path in searched_files(root):
        if relative.startswith('tests/') or relative in SELF:
            continue
        files[relative] = path.read_text(errors='replace')
    if extra_files:
        files.update(extra_files)
    problems = {}
    for relative, text in sorted(files.items()):
        if relative in GUARDED_RESTORATION_SINKS:
            continue
        if relative.endswith('.py'):
            found = _python_restoration_problems(relative, text)
        elif relative.endswith(('.js', '.mjs', '.cjs')):
            found = _js_restoration_problems(relative, text)
        else:
            continue
        if found:
            problems[relative] = found
    return problems
