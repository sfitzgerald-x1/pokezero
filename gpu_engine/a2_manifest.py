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
with its cited writers and, when the writer reads the bound set source, the cited reads (``set_source_reads``).
``p_setsource_cells`` recomputes, from those rows only, the cells skipped for P and W on custom-set witness runs.
"""
import json

SCHEMA = 'pokezero.a2.manifest.v1'
SETSOURCE_SCHEMA = 'pokezero.a2.p_setsource_cells.v1'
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
            if type(entry) is not dict or not set(READERS) <= set(entry) or set(entry) - set(READERS) - {'source_hash'}:
                raise ManifestError(f'recipe {name!r} cell {key} must name D, W and P (and optionally source_hash)')
            bound = entry.get('source_hash')
            if bound is not None and (type(bound) is not str or len(bound) != 16
                                      or any(ch not in '0123456789abcdef' for ch in bound)):
                raise ManifestError(f'recipe {name!r} cell {key}: source_hash must be a 16-hex set-source hash')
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
        raise ManifestError("the stored citations differ from the December recipe's inventory witness evidence")
    return document


FINAL_COVERAGE = ('witness', 'unreachable', 'zero')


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
        if type(evidence) is not dict or evidence.get('kind') not in FINAL_COVERAGE:
            raise ManifestError('inventory evidence must be one of witness, unreachable or zero')
        if evidence['kind'] == 'witness':
            start, stop = TOKENS[roles[0]][0], TOKENS[roles[-1]][1]
            witness = evidence.get('witness')
            if (type(witness) is not list or not witness or any(
                    type(w) is not dict or type(w.get('case')) is not str or not w['case'] or type(w.get('step')) is not int
                    or w.get('reader') != reader or type(w.get('token')) is not int or not start <= w['token'] < stop
                    or type(w.get('column')) is not int or not columns[0] <= w['column'] <= columns[1]
                    or w.get('seat', 0) not in (0, 1) or type(w.get('seat', 0)) is not int for w in witness)):
                raise ManifestError('witness evidence must cite observed writes {case, step, reader, token, column[, seat]} '
                                    "inside the row's reader, tokens and columns (seat: the observer, 0 or 1)")
        elif type(evidence.get('ref')) is not str or not evidence['ref']:
            raise ManifestError('an unreachable or zero argument must state its boundary kind or named unobservable')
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

    def violations(self, reader, numeric, categorical, *, run_source_hash, recipe=None):
        """Non-zero cells of one view that ``reader`` is not registered to write, as (token, kind, column) triples.
        ``numeric`` and ``categorical`` are nested sequences shaped [tokens][132] and [tokens][41]. A cell whose zero
        rests on a bound set source (``source_hash``) binds only when ``run_source_hash`` is that source; on any other
        source (a literal-universe witness, say) it is not checked. Structural zeros bind on every source."""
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
                    if value != 0 and not self.writes(role, kind, column, reader, recipe=recipe):
                        bound = self.source_bound(role, kind, column, recipe=recipe)
                        if bound is None or bound == run_source_hash:
                            found.append((token, kind, column))
        return found


def _document(manifest):
    return manifest.document if isinstance(manifest, Manifest) else _validate(manifest)


def witness_claims(manifest, recipe=None):
    """(case, step, reader, token, kind, column, default, seat) for every observed write an inventory row cites as
    witness evidence; seat is the observer (0 or 1), or None when the evidence names none. A witness row with no cited observed write is refused: a derived argument is not witness evidence."""
    document = _document(manifest)
    recipe = document['december_recipe'] if recipe is None else recipe
    claims = []
    for row in document.get('inventory', ()):
        evidence = row.get('evidence') or {}
        if row.get('recipe') != recipe or evidence.get('kind') != 'witness':
            continue
        claims += [(w['case'], w['step'], w['reader'], w['token'], row['kind'], w['column'], row.get('default', 0),
                    w.get('seat')) for w in evidence['witness']]
    return sorted(set(claims), key=lambda c: (c[0], c[1], c[2], -1 if c[7] is None else c[7], c[3], c[4], c[5]))


def citation_index(manifest, recipe=None):
    """``{'<case>|<step>': [{reader, token, kind, column, default}, ...]}``: the cells each witness boundary must show
    non-default, for the runner's per-row cited cells. A frozen manifest stores the December recipe's index as
    ``citations``; validation refuses a stored copy that differs from this recomputation."""
    index = {}
    for case, step, reader, token, kind, column, default, seat in witness_claims(manifest, recipe):
        entry = dict(reader=reader, token=token, kind=kind, column=column, default=default)
        if seat is not None:
            entry['seat'] = seat
        index.setdefault(f'{case}|{step}', []).append(entry)
    return index


def check_final_coverage(manifest, observed, recipe=None):
    """Refuse unless every cell a reader is registered to write is covered, for that reader, by an inventory row whose
    evidence is final (witness, unreachable or zero; census coverage is discovery only), and every witness claim is among
    ``observed``: (case, step, reader, token, kind, column) tuples of cells non-default in that run's row, or
    (case, step, reader, token, kind, column, seat) tuples; a seated claim needs a seated observation of that seat."""
    document = _document(manifest)
    recipe = document['december_recipe'] if recipe is None else recipe
    covered = set()
    for row in document.get('inventory', ()):
        if (row.get('evidence') or {}).get('kind') in FINAL_COVERAGE:
            covered |= {(r, k, c, reader) for rec, r, k, c, reader in _rows(row) if rec == recipe}
    lacking = sorted((key, reader) for key, writers in document['recipes'][recipe]['registered_writers'].items()
                     for reader in READERS if writers[reader] and tuple(key.split('|')[:2]) + (int(key.split('|')[2]), reader) not in covered)
    if lacking:
        raise ManifestError(f'{len(lacking)} registered (cell, reader) pairs lack final coverage, e.g. {lacking[:5]}')
    seen = {tuple(o) for o in observed}
    def observed_write(claim):
        if claim[7] is not None:
            return claim[:6] + (claim[7],) in seen
        return claim[:6] in seen or any(claim[:6] + (seat,) in seen for seat in (0, 1))
    missing = [c for c in witness_claims(document, recipe) if not observed_write(c)]
    if missing:
        raise ManifestError(f'{len(missing)} witness claims have no observed write, e.g. {missing[:3]}')
    return True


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


def check_setsource_cells(frozen, manifest):
    """Refuse unless the frozen set-source cell file lists exactly the cells ``p_setsource_cells`` recomputes."""
    if type(frozen) is not dict or frozen.get('schema') != SETSOURCE_SCHEMA:
        raise ManifestError('a set-source cell list of schema ' + SETSOURCE_SCHEMA + ' is required')
    listed = set()
    for cell in frozen.get('cells', ()):
        role, kind, columns = cell.get('role'), cell.get('kind'), cell.get('columns')
        if role not in ('field', 'own', 'opponent', 'actions', 'stats'):
            raise ManifestError(f'set-source cells name unknown role {role!r}')
        if (kind not in KINDS or type(columns) is not list or len(columns) != 2
                or any(type(c) is not int for c in columns) or columns[0] > columns[1]
                or columns[0] < 0 or columns[1] >= KINDS[kind]):
            raise ManifestError('set-source cells need a kind and an explicit [start, end] range')
        if not cell.get('reads'):
            raise ManifestError('every set-source cell cites the read that puts it on the list')
        listed |= {f'{role}:{kind}:{c}' for c in range(columns[0], columns[1] + 1)}
    expected = set(p_setsource_cells(manifest, frozen.get('recipe')))
    if listed != expected:
        raise ManifestError(f'frozen set-source cells differ from the inventory: missing {sorted(expected - listed)[:5]}, '
                            f'extra {sorted(listed - expected)[:5]}')
    return sorted(listed)
