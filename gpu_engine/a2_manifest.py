"""The frozen readout manifest of the December observation-parity check: which reader writes which model-visible cell.

Standard library only, and it imports nothing from this package: the evaluator loads this file by path.

A manifest (schema ``pokezero.a2.manifest.v1``) is keyed by recipe combination. For each recipe it registers, per
(role, kind, column), whether each reader may write a non-zero value there:

- ``D``: the device training path (engine carry, readout and device encoder);
- ``W``: the owning wire fold and its encoder;
- ``P``: the Python ledger encoder (tokens 0-22 only; it has no posterior tail).

Roles are token ranges of the 29-token view: ``field`` 0, ``own`` 1-6, ``opponent`` 7-12, ``move_lanes`` 13-16,
``switch_lanes`` 17-21 (together ``actions``), ``stats`` 22 and ``tail`` 23-28. A reader that writes a non-zero value in
a cell it is not registered for is an unregistered writer, and ``violations`` reports it.

An optional ``inventory`` lists the structural writer rows, one per (recipe, role, kind, column range, reader), each
with its cited writers and, when the writer reads the bound set source, the cited reads (``set_source_reads``). Each
row carries its coverage: a planned witness (``planned_witness``) for a registered writer, or a zero argument
(``evidence`` of kind zero or unreachable; with ``source_hash`` when it rests on the bound set source). The manifest is
frozen before any run (``check_freeze_ready``); observed activations are checked after the runs
(``check_observed_coverage``).
``p_setsource_cells`` recomputes, from those rows only, the cells skipped for P and W on custom-set witness runs.
"""
import json

SCHEMA = 'pokezero.a2.manifest.v1'
SETSOURCE_SCHEMA = 'pokezero.a2.p_setsource_cells.v1'
LAWDEPENDENT_SCHEMA = 'pokezero.a2.p_lawdependent_cells.v1'
READERS = ('D', 'W', 'P')
KINDS = {'numeric': 132, 'categorical': 41}
TOKENS = {'field': (0, 1), 'own': (1, 7), 'opponent': (7, 13), 'move_lanes': (13, 17), 'switch_lanes': (17, 22),
          'stats': (22, 23), 'tail': (23, 29)}
ROLES = tuple(TOKENS) + ('actions',)
ACTIONS = ('move_lanes', 'switch_lanes')
P_TOKENS = 23


class ManifestError(ValueError):
    """Every refusal of this module."""


def _key(role, kind, column):
    return f'{role}|{kind}|{column}'


def _check_cell(role, kind, column):
    if role not in TOKENS:
        raise ManifestError(f'unknown role {role!r}')
    if kind not in KINDS:
        raise ManifestError(f'unknown kind {kind!r}')
    if type(column) is not int or not 0 <= column < KINDS[kind]:
        raise ManifestError(f'{kind} column out of range: {column!r}')


def _validate(document):
    if type(document) is not dict or document.get('schema') != SCHEMA:
        raise ManifestError('a readout manifest of schema ' + SCHEMA + ' is required')
    recipes = document.get('recipes')
    if type(recipes) is not dict or not recipes:
        raise ManifestError('the manifest registers no recipe')
    if document.get('december_recipe') not in recipes:
        raise ManifestError('the declared December recipe is not one of the registered recipes')
    for name, recipe in recipes.items():
        writers = recipe.get('registered_writers') if type(recipe) is dict else None
        if type(writers) is not dict:
            raise ManifestError(f'recipe {name!r} has no registered writers')
        expected = {_key(r, k, c) for r in TOKENS for k, w in KINDS.items() for c in range(w)}
        if set(writers) != expected:
            missing, extra = sorted(expected - set(writers))[:3], sorted(set(writers) - expected)[:3]
            raise ManifestError(f'recipe {name!r} must register every cell exactly once (missing {missing}, extra {extra})')
        for key, entry in writers.items():
            if (type(entry) is not dict or not set(READERS) <= set(entry)
                    or set(entry) - set(READERS) - {'source_hash', 'zero_on_source'}):
                raise ManifestError(f'recipe {name!r} cell {key} must name D, W and P (and optionally source_hash or '
                                    'zero_on_source)')
            for field in ('source_hash', 'zero_on_source'):
                bound = entry.get(field)
                if bound is not None and (type(bound) is not str or len(bound) != 16
                                          or any(ch not in '0123456789abcdef' for ch in bound)):
                    raise ManifestError(f'recipe {name!r} cell {key}: {field} must be a 16-hex set-source hash')
            if 'source_hash' in entry and 'zero_on_source' in entry:
                raise ManifestError(f'recipe {name!r} cell {key}: source_hash (unregistered, zero on that source) and '
                                    'zero_on_source (registered, zero on that source) exclude each other')
            if 'zero_on_source' in entry and not any(entry[r] for r in READERS):
                raise ManifestError(f'recipe {name!r} cell {key}: zero_on_source marks a registered writer')
            role = key.split('|')[0]
            for reader in ('D', 'W'):
                if type(entry[reader]) is not bool:
                    raise ManifestError(f'recipe {name!r} cell {key}: {reader} must be true or false')
            if role == 'tail':
                if entry['P'] not in (None, False):
                    raise ManifestError(f'recipe {name!r} cell {key}: P has no tail')
            elif type(entry['P']) is not bool and entry['P'] is not None:
                raise ManifestError(f'recipe {name!r} cell {key}: P must be true, false or unmeasured (null)')
    for row in document.get('inventory', ()):
        _rows(row)
    stored = document.get('citations')
    if stored is not None and stored != citation_index(dict(document, citations=None)):
        raise ManifestError("the stored citations differ from the December recipe's planned witnesses")
    return document


ZERO_KINDS = ('zero', 'unreachable')
GUARD_PREFIX = 'a2_witnesses/guard/'   # guard runs count for D-only anchor coverage only, never for manifest coverage


def _planned_ref(ref):
    """(case, step, seat) of one planned witness reference, or None when malformed. A string reference is
    '<case path>/<step>'; an object reference is {case, step[, seat]}."""
    if type(ref) is str:
        case, _, step = ref.rpartition('/')
        return (case, int(step), None) if case and step.isdigit() else None
    if type(ref) is dict and type(ref.get('case')) is str and ref['case'] and type(ref.get('step')) is int \
            and ref['step'] >= 0 and ref.get('seat', 0) in (0, 1) and type(ref.get('seat', 0)) is int:
        return ref['case'], ref['step'], ref.get('seat')
    return None


def _rows(row):
    """The cells of one inventory row: (recipe, role, kind, column, reader)."""
    if type(row) is not dict:
        raise ManifestError('an inventory row must be an object')
    recipe, role, kind, reader, columns = (row.get(k) for k in ('recipe', 'role', 'kind', 'reader', 'columns'))
    if reader not in READERS:
        raise ManifestError(f'inventory row names unknown reader {reader!r}')
    if role == 'actions':
        roles = ACTIONS
    elif role in TOKENS:
        roles = (role,)
    else:
        raise ManifestError(f'inventory row names unknown role {role!r}')
    if (type(columns) is not list or len(columns) != 2 or any(type(c) is not int for c in columns)
            or columns[0] > columns[1]):
        raise ManifestError('an inventory row needs an explicit [start, end] column range')
    for column in columns:
        _check_cell(roles[0], kind, column)
    evidence = row.get('evidence')
    if evidence is not None:
        if type(evidence) is not dict or evidence.get('kind') not in ZERO_KINDS:
            raise ManifestError('inventory evidence is a zero argument: kind zero or unreachable')
        if type(evidence.get('ref')) is not str or not evidence['ref']:
            raise ManifestError('an unreachable or zero argument must state its boundary kind or named unobservable')
    planned = row.get('planned_witness')
    if planned is not None:
        start, stop = TOKENS[roles[0]][0], TOKENS[roles[-1]][1]
        if type(planned) is not list or not planned or any(_planned_ref(p) is None for p in planned):
            raise ManifestError("planned_witness lists '<case path>/<step>' references (or {case, step[, seat]} objects)")
    if row.get('outstanding') is not None and (type(row['outstanding']) is not str or not row['outstanding']):
        raise ManifestError('an outstanding row states what is missing')
    zos = row.get('zero_on_source')
    if zos is not None and (type(zos) is not dict or type(zos.get('ref')) is not str or not zos['ref']
                            or type(zos.get('source_hash')) is not str or len(zos['source_hash']) != 16
                            or not (row.get('planned_witness') or row.get('outstanding'))):
        raise ManifestError('zero_on_source on a row is {source_hash, ref} beside a planned (or outstanding) witness')
    bound = row.get('source_hash')
    if bound is not None and (type(bound) is not str or len(bound) != 16 or any(ch not in '0123456789abcdef' for ch in bound)):
        raise ManifestError('a row source_hash is a 16-hex set-source hash')
    default = row.get('default', 0)
    if type(default) not in (int, float) or type(default) is bool:
        raise ManifestError('a row default must be a number')
    reads = row.get('set_source_reads', [])
    if type(reads) is not list or any(type(r) is not str or ':' not in r for r in reads):
        raise ManifestError('set_source_reads must be a list of path:line citations')
    return [(recipe, r, kind, c, reader) for r in roles for c in range(columns[0], columns[1] + 1)]


class Manifest:
    """A loaded readout manifest. ``recipe`` defaults to the declared December recipe."""

    def __init__(self, document):
        self.document = _validate(document)
        self.recipe = document['december_recipe']
        self._names = {}
        for name, recipe in document['recipes'].items():
            for cell in recipe.get('cells', ()):
                role, kind = cell.get('role'), cell.get('kind')
                for label in cell.get('names', ()):
                    self._names.setdefault((name, role, kind, label), set()).add(cell.get('column'))

    def _entry(self, role, kind, column, recipe):
        recipe = self.recipe if recipe is None else recipe
        if recipe not in self.document['recipes']:
            raise ManifestError(f'recipe {recipe!r} is not registered')
        _check_cell(role, kind, column)
        return self.document['recipes'][recipe]['registered_writers'][_key(role, kind, column)]

    def _column(self, role, kind, name, recipe):
        if type(name) is int:
            return name
        recipe = self.recipe if recipe is None else recipe
        roles = ACTIONS if role == 'actions' else (role,)
        found = set().union(*(self._names.get((recipe, r, kind, name), set()) for r in roles))
        if len(found) != 1:
            raise ManifestError(f'{kind} name {name!r} resolves to {sorted(found)} columns for role {role!r}')
        return found.pop()

    def writes(self, role, kind, name, reader, *, recipe=None):
        """Whether ``reader`` is registered to write the cell. ``name`` is a column index or a column name;
        ``actions`` is true when either lane type is registered. P on the tail is always false."""
        if role not in ROLES:
            raise ManifestError(f'unknown role {role!r}')
        if reader not in READERS:
            raise ManifestError(f'unknown reader {reader!r}')
        column = self._column(role, kind, name, recipe)
        roles = ACTIONS if role == 'actions' else (role,)
        return any(bool(self._entry(r, kind, column, recipe)[reader]) for r in roles)

    @staticmethod
    def _role(token):
        for role, (start, stop) in TOKENS.items():
            if type(token) is int and start <= token < stop:
                return role
        raise ManifestError(f'token out of range: {token!r}')

    def writes_token(self, token, kind, column, reader, *, recipe=None):
        """``writes`` addressed by token index (0-28)."""
        return self.writes(self._role(token), kind, column, reader, recipe=recipe)

    def source_bound(self, role, kind, column, *, recipe=None):
        """The set-source hash a cell's zero argument rests on, or None for a structural zero (binding everywhere)."""
        return self._entry(role, kind, column, recipe).get('source_hash')

    def zero_on_source(self, role, kind, column, *, recipe=None):
        """The set-source hash on which a REGISTERED cell must stay zero (its writer is reachable only on other
        sources, e.g. a literal-universe witness), or None."""
        return self._entry(role, kind, column, recipe).get('zero_on_source')

    def violations(self, reader, numeric, categorical, *, run_source_hash, recipe=None):
        """Non-zero cells of one view that ``reader`` is not registered to write, as (token, kind, column) triples.
        ``numeric`` and ``categorical`` are nested sequences shaped [tokens][132] and [tokens][41]. A cell whose zero
        rests on a bound set source (``source_hash``) binds only when ``run_source_hash`` is that source; on any other
        source (a literal-universe witness, say) it is not checked. Structural zeros bind on every source. A
        registered cell marked ``zero_on_source`` is a violation when written on that source."""
        if type(run_source_hash) is not str or not run_source_hash:
            raise ManifestError("the run's set-source hash is required")
        found = []
        for kind, rows in (('numeric', numeric), ('categorical', categorical)):
            rows = list(rows)
            limit = P_TOKENS if reader == 'P' else TOKENS['tail'][1]
            if len(rows) > limit:
                raise ManifestError(f'{reader} has at most {limit} tokens')
            for token, values in enumerate(rows):
                values = list(values)
                if len(values) != KINDS[kind]:
                    raise ManifestError(f'{kind} rows must have {KINDS[kind]} columns')
                role = self._role(token)
                for column, value in enumerate(values):
                    if value == 0:
                        continue
                    if not self.writes(role, kind, column, reader, recipe=recipe):
                        bound = self.source_bound(role, kind, column, recipe=recipe)
                        if bound is None or bound == run_source_hash:
                            found.append((token, kind, column))
                    elif self.zero_on_source(role, kind, column, recipe=recipe) == run_source_hash:
                        found.append((token, kind, column))
        return found


def _document(manifest):
    return manifest.document if isinstance(manifest, Manifest) else _validate(manifest)


def _coverage_map(document, recipe):
    """(role, kind, column, reader) -> set of coverage categories for one recipe, from the inventory rows."""
    found = {}
    for row in document.get('inventory', ()):
        if row.get('recipe') != recipe:
            continue
        evidence = row.get('evidence') or {}
        categories = set()
        if row.get('planned_witness'):
            categories.add('planned_witness')
        if evidence.get('kind') in ZERO_KINDS:
            categories.add('source_bound_zero' if row.get('source_hash') else evidence['kind'])
        if row.get('outstanding'):
            categories.add('outstanding')
        for _, role, kind, column, reader in _rows(row):
            found.setdefault((role, kind, column, reader), set()).update(categories)
    return found


def row_zero_on_source(document, recipe, role, kind, column, reader):
    """The zero_on_source argument ({source_hash, ref}) of the planned-witness row covering a registered cell."""
    for row in document.get('inventory', ()):
        if row.get('recipe') == recipe and row.get('planned_witness') and row.get('zero_on_source'):
            if any(r == role and k == kind and c == column and rd == reader for _, r, k, c, rd in _rows(row)):
                return row['zero_on_source']
    return None


def check_freeze_ready(manifest, recipe=None):
    """Pre-run freeze gate. Every (cell, reader) pair of the recipe (each recipe when None) carries exactly ONE of: a
    planned witness (the reader is registered), a structural zero or unreachable argument, or a source-bound zero whose
    source_hash is the registered cell's (the reader is not registered). Any 'outstanding' row refuses, and so does a
    planned witness on a guard run (a2_witnesses/guard/: D-only anchor coverage, never manifest coverage). Observed writes
    are not part of the frozen manifest: the evaluator checks them after the runs (check_observed_coverage)."""
    document = _document(manifest)
    names = document['recipes'] if recipe is None else [recipe]
    problems = []
    for name in names:
        writers, found = document['recipes'][name]['registered_writers'], _coverage_map(document, name)
        for key, entry in writers.items():
            role, kind, column = key.split('|'); column = int(column)
            for reader in READERS:
                got = found.get((role, kind, column, reader), set())
                if 'outstanding' in got:
                    problems.append((name, key, reader, 'outstanding'))
                elif len(got) != 1:
                    problems.append((name, key, reader, 'needs exactly one coverage, has ' + (','.join(sorted(got)) or 'none')))
                elif entry[reader] and got != {'planned_witness'}:
                    problems.append((name, key, reader, 'a registered writer needs a planned witness'))
                elif not entry[reader] and got == {'planned_witness'}:
                    problems.append((name, key, reader, 'an unregistered writer needs a zero argument'))
                elif entry[reader] and entry.get('zero_on_source') and not row_zero_on_source(document, name, role, kind,
                                                                                               column, reader):
                    problems.append((name, key, reader, 'zero_on_source needs its boundary-kind argument on the row'))
                elif got == {'source_bound_zero'} and entry.get('source_hash') is None:
                    problems.append((name, key, reader, 'a source-bound zero needs the cell source_hash'))
        for row in document.get('inventory', ()):
            if row.get('recipe') == name:
                for ref in row.get('planned_witness') or ():
                    case = _planned_ref(ref)[0]
                    if case.startswith(GUARD_PREFIX) or f'/{GUARD_PREFIX}' in case:
                        problems.append((name, f"{row['role']}|{row['kind']}|{row['columns']}", row['reader'],
                                         f'planned witness {case} is a guard run (D-only anchor coverage), not a clean witness'))
    if problems:
        raise ManifestError(f'{len(problems)} (recipe, cell, reader) pairs are not freeze-ready, e.g. {problems[:4]}')
    return True


def planned_witnesses(manifest, recipe=None):
    """(case, step, seat, reader, role, kind, column) for every planned witness of the recipe."""
    document = _document(manifest)
    recipe = document['december_recipe'] if recipe is None else recipe
    out = set()
    for row in document.get('inventory', ()):
        if row.get('recipe') != recipe or not row.get('planned_witness'):
            continue
        cells = _rows(row)
        for ref in row['planned_witness']:
            case, step, seat = _planned_ref(ref)
            out |= {(case, step, seat, reader, role, kind, column) for _, role, kind, column, reader in cells}
    return sorted(out, key=lambda x: (x[0], x[1], -1 if x[2] is None else x[2], x[3], x[4], x[5], x[6]))


def citation_index(manifest, recipe=None):
    """``{'<case>|<step>': [{reader, token_start, token_stop, kind, column, default[, seat]}]}`` from the planned
    witnesses, for the runner's per-row cited cells. A frozen manifest stores the December recipe's index as
    ``citations``; validation refuses a stored copy that differs from this recomputation."""
    document = _document(manifest)
    recipe = document['december_recipe'] if recipe is None else recipe
    defaults = {}
    for row in document.get('inventory', ()):
        if row.get('recipe') == recipe and row.get('planned_witness'):
            for _, role, kind, column, reader in _rows(row):
                defaults[(role, kind, column, reader)] = row.get('default', 0)
    index = {}
    for case, step, seat, reader, role, kind, column in planned_witnesses(document, recipe):
        entry = dict(reader=reader, role=role, token_start=TOKENS[role][0], token_stop=TOKENS[role][1], kind=kind,
                     column=column, default=defaults[(role, kind, column, reader)])
        if seat is not None:
            entry['seat'] = seat
        index.setdefault(f'{case}|{step}', []).append(entry)
    return index


def check_observed_coverage(manifest, activations, recipe=None):
    """Post-run (the evaluator's check). ``activations`` lists the runs' first-activation records, each an object
    {case, step, reader, token, kind, column[, seat]}: the first boundary where that reader's cell left its default.
    Every registered (cell, reader) pair of the recipe must be activated somewhere in the runs. Returns the planned
    witnesses whose own (case, step) saw no activation of that cell (informational; coverage elsewhere still counts)."""
    document = _document(manifest)
    recipe = document['december_recipe'] if recipe is None else recipe
    active, at = set(), set()
    for record in activations:
        if type(record) is not dict or record.get('reader') not in READERS or record.get('kind') not in KINDS:
            raise ManifestError('an activation record is {case, step, reader, token, kind, column[, seat]}')
        role = Manifest._role(record.get('token'))
        _check_cell(role, record['kind'], record.get('column'))
        active.add((role, record['kind'], record['column'], record['reader']))
        at.add((record.get('case'), record.get('step'), role, record['kind'], record['column'], record['reader']))
    missing = sorted((key, reader) for key, entry in document['recipes'][recipe]['registered_writers'].items()
                     for reader in READERS if entry[reader]
                     and (key.split('|')[0], key.split('|')[1], int(key.split('|')[2]), reader) not in active)
    if missing:
        raise ManifestError(f'{len(missing)} registered (cell, reader) pairs were never activated, e.g. {missing[:5]}')
    return [w for w in planned_witnesses(document, recipe) if (w[0], w[1], w[4], w[5], w[6], w[3]) not in at]


def load(path):
    """The manifest at ``path``, validated."""
    with open(path, encoding='utf-8') as stream:
        return Manifest(json.load(stream))


def p_setsource_cells(manifest, recipe=None):
    """Sorted ``<role>:<kind>:<column>`` keys of the cells whose P or W writer reads the bound set source, recomputed
    from the inventory rows alone (never from where readers differ). Lane roles report as ``actions``; the tail is
    excluded, since P writes none of it."""
    document = manifest.document if isinstance(manifest, Manifest) else _validate(manifest)
    recipe = document['december_recipe'] if recipe is None else recipe
    cells = set()
    for row in document.get('inventory', ()):
        if not row.get('set_source_reads'):
            continue
        for row_recipe, role, kind, column, reader in _rows(row):
            if row_recipe != recipe or reader not in ('P', 'W') or role == 'tail':
                continue
            cells.add(f"{'actions' if role in ACTIONS else role}:{kind}:{column}")
    return sorted(cells)


def p_lawdependent_cells(manifest, recipe=None):
    """Sorted ``<role>:<kind>:<column>`` keys of P-scope cells (tokens 0-22) whose D or W writer reads a quantity of the
    set-posterior law's SUPPORT under the recipe, recomputed from the inventory rows' ``law_support``
    ({quantity, reads}): the support-dependent quantity the writer reads (support size, the abilities, items or moves
    over the support, spread bounds over the support, a bucket position ranked over the support, an ability's certainty
    over the support), with its citations. A writer that is merely enabled by the law (e.g. the held bit, written from
    the public item state) carries none. Lane roles report as ``actions``."""
    document = manifest.document if isinstance(manifest, Manifest) else _validate(manifest)
    recipe = document['december_recipe'] if recipe is None else recipe
    cells = set()
    for row in document.get('inventory', ()):
        support = row.get('law_support')
        if not support or row.get('reader') not in ('D', 'W'):
            continue
        if (type(support) is not dict or type(support.get('quantity')) is not str or not support['quantity']
                or type(support.get('reads')) is not list or not support['reads']
                or any(type(r) is not str or ':' not in r for r in support['reads'])):
            raise ManifestError('law_support is {quantity, reads: [path:line, ...]}')
        for row_recipe, role, kind, column, _ in _rows(row):
            if row_recipe == recipe and role != 'tail':
                cells.add(f"{'actions' if role in ACTIONS else role}:{kind}:{column}")
    return sorted(cells)


def check_lawdependent_cells(frozen, manifest):
    """Refuse unless a law-dependent cell list (pokezero.a2.p_lawdependent_cells.v1) equals p_lawdependent_cells."""
    return _check_cell_list(frozen, manifest, LAWDEPENDENT_SCHEMA, p_lawdependent_cells)


def check_setsource_cells(frozen, manifest):
    """Refuse unless the frozen set-source cell file lists exactly the cells ``p_setsource_cells`` recomputes."""
    return _check_cell_list(frozen, manifest, SETSOURCE_SCHEMA, p_setsource_cells)


def _check_cell_list(frozen, manifest, schema, recompute):
    if type(frozen) is not dict or frozen.get('schema') != schema:
        raise ManifestError('a cell list of schema ' + schema + ' is required')
    listed = set()
    for cell in frozen.get('cells', ()):
        role, kind, columns = cell.get('role'), cell.get('kind'), cell.get('columns')
        if role not in ('field', 'own', 'opponent', 'actions', 'stats'):
            raise ManifestError(f'cell lists name unknown role {role!r}')
        if (kind not in KINDS or type(columns) is not list or len(columns) != 2
                or any(type(c) is not int for c in columns) or columns[0] > columns[1]
                or columns[0] < 0 or columns[1] >= KINDS[kind]):
            raise ManifestError('set-source cells need a kind and an explicit [start, end] range')
        if not cell.get('reads'):
            raise ManifestError('every set-source cell cites the read that puts it on the list')
        listed |= {f'{role}:{kind}:{c}' for c in range(columns[0], columns[1] + 1)}
    expected = set(recompute(manifest, frozen.get('recipe')))
    if listed != expected:
        raise ManifestError(f'frozen cells ({schema}) differ from the inventory: missing {sorted(expected - listed)[:5]}, '
                            f'extra {sorted(listed - expected)[:5]}')
    return sorted(listed)
