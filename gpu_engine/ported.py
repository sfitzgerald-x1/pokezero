"""Fail-closed list of the Gen 3 moves, abilities and items whose mechanics the engine implements (batch B00).

Dependency-free (stdlib only), like ``mechanics_pin``. The list is the union of the fragments
``gpu_engine/ported/*.json`` (read in filename order), one per batch, in schema ``pokezero.ported.fragment.v1``::

    {"schema": "pokezero.ported.fragment.v1", "batch": "R1",
     "moves":     [{"id": "ember", "family": "D13", "source": "data/moves.ts:4713", "test": "tests/..."}],
     "abilities": [...], "items": [...],
     "noop":      {"moves": [...], "abilities": [...], "items": [...]},
     "conditional": [{"id": "brickbreak", "kind": "move", "invalid_with": {"moves": ["reflect", "lightscreen"]},
                      "reason": "..."},
                     {"id": "curse", "kind": "move",
                      "invalid_if_holder": [{"types": ["ghost"]}, {"abilities": ["colorchange"]}], "reason": "..."}],
     "retires": ["<batch>:<conditional id>"]}

Meaning:
- ``moves`` / ``abilities`` / ``items`` and the ``noop`` lists admit an id unconditionally (``noop``: the simulator
  gives it no effect in Gen 3 singles). Each (kind, id) may be admitted by at most one such entry across all fragments.
- A ``conditional`` entry is a refusal rule on one id. If no fragment lists that id, the rule's own entry admits it
  ("ported under a condition"). If a fragment lists the id, the rule only adds a refusal to it (as R4 does for Black
  Glasses). Several fragments may attach rules to the same id; one fragment may attach at most one rule per id.
- ``retires`` names ``<batch>:<id>`` conditionals of OTHER fragments that the retiring batch makes unnecessary. The
  named rule stops refusing; its id stays admitted (a conditional becoming unconditional). An unknown, ambiguous,
  self-retiring or twice-retired name refuses the whole list.
- Rules: ``invalid_with`` is pool-level (refuse when the pool holds the id and any listed id anywhere: teams drawn
  from one pool can meet). ``invalid_if_holder`` is holder-level (refuse a member carrying the id when it matches any
  clause; a clause's named fields must all match: ``species``, ``types`` (any of the holder's types), ``abilities``,
  ``items``, ``moves_any`` (any of the holder's moves)).

The loader refuses an unknown schema or key, a duplicate JSON key in any object, a malformed id, a duplicate batch or
admission, and (``check_vocabulary``, against pool metadata) any id that is not a vocabulary id of its kind; the
lineage-2 shared item id has its own adapter, ``adapt_shared_item_vocabulary``, whose admission form
``admit_lineage2_vocabulary`` also requires the frozen sorted item order ``LINEAGE2_ITEMS``. ``PORTED_DIGEST`` is a sha256 over every
fragment's file name and canonical content, so an admission recorded under one list cannot ride on another.

Enforcement lives in ``gpu_engine.mechanics_guard`` (host admission). The diagnostic harnesses (``move_proof``,
``effect_probe``) do not import this module, so they can still run unported moves.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
from typing import Any, Iterable, Iterator, Mapping, NamedTuple, Sequence


SCHEMA = 'pokezero.ported.fragment.v1'
FRAGMENT_DIR = Path(__file__).resolve().with_name('ported')
KINDS = ('move', 'ability', 'item')
PLURAL = {'move': 'moves', 'ability': 'abilities', 'item': 'items'}
# Vocabulary keys of pool metadata (gpu_engine/generate_teams.cjs:62-68).
VOCABULARY_KEYS = ('moves', 'abilities', 'items', 'species', 'types')
NONE_ID = '_none'

_ID = re.compile(r'[a-z0-9]+\Z')
_FRAGMENT_KEYS = frozenset({'schema', 'batch', 'moves', 'abilities', 'items', 'noop', 'conditional', 'retires'})
_ENTRY_KEYS = frozenset({'id', 'family', 'source', 'test', 'note'})
_CONDITIONAL_KEYS = frozenset({'id', 'kind', 'invalid_with', 'invalid_if_holder', 'reason', 'source', 'test'})
_WITH_KEYS = frozenset(PLURAL.values())
# Clause field -> vocabulary key of its ids.
_HOLDER_FIELDS = {'species': 'species', 'types': 'types', 'abilities': 'abilities', 'items': 'items',
                  'moves_any': 'moves'}


class PortedFragmentError(ValueError):
    """A fragment (or the union of fragments) is malformed or inconsistent; nothing is admitted."""


class Entry(NamedTuple):
    batch: str
    kind: str
    id: str
    noop: bool
    source: str | None


class Clause(NamedTuple):
    """Holder clause; ``None`` = field not named (matches anything)."""
    species: frozenset | None
    types: frozenset | None
    abilities: frozenset | None
    items: frozenset | None
    moves_any: frozenset | None


class Rule(NamedTuple):
    batch: str
    kind: str
    id: str
    invalid_with: tuple            # ((kind, frozenset of ids), ...), sorted by kind
    invalid_if_holder: tuple       # (Clause, ...)
    reason: str


class Member(NamedTuple):
    """One team member as vocabulary indices (the arrays ``transition.state_from_pool`` loads)."""
    team: int
    slot: int
    species: int
    types: tuple
    moves: tuple
    item: int
    ability: int


class Finding(NamedTuple):
    team: int
    slot: int
    kind: str
    id: str
    rule: str


class PortedList(NamedTuple):
    moves: frozenset               # every admitted move id (listed, noop, or admitted by its conditional)
    abilities: frozenset
    items: frozenset
    noop_moves: frozenset
    noop_abilities: frozenset
    noop_items: frozenset
    entries: tuple                 # (Entry, ...)
    rules: tuple                   # active (unretired) rules
    retired: tuple                 # ((batch, id), ...) of retired rules
    batches: tuple                 # fragment batch names in load order
    digest: str

    def admitted(self, kind: str) -> frozenset:
        return {'move': self.moves, 'ability': self.abilities, 'item': self.items}[kind]

    def referenced_ids(self) -> dict:
        """Every id the list names, by vocabulary key (admissions and rule operands)."""
        out = {key: set() for key in VOCABULARY_KEYS}
        for kind in KINDS:
            out[PLURAL[kind]].update(self.admitted(kind))
        for rule in self.rules:
            for kind, ids in rule.invalid_with:
                out[PLURAL[kind]].update(ids)
            for clause in rule.invalid_if_holder:
                for field, key in _HOLDER_FIELDS.items():
                    value = getattr(clause, field)
                    if value is not None:
                        out[key].update(value)
        return {key: frozenset(ids) for key, ids in out.items()}

    def check_vocabulary(self, vocabulary: Mapping) -> None:
        """Refuse any named id that is not a vocabulary id of its kind (vocabulary: pool metadata['vocabulary'])."""
        if not isinstance(vocabulary, Mapping):
            raise PortedFragmentError('pool metadata vocabulary must be a mapping')
        for key, ids in self.referenced_ids().items():
            names = vocabulary.get(key)
            if not isinstance(names, (list, tuple)) or not all(type(n) is str for n in names):
                raise PortedFragmentError(f'pool metadata vocabulary lacks a {key!r} name list')
            missing = sorted(ids - set(names))
            if missing:
                raise PortedFragmentError(f'ported list names {key} that are not vocabulary ids: {missing}')


def _fail(where: str, message: str):
    raise PortedFragmentError(f'{where}: {message}')


def _id(value: Any, where: str) -> str:
    if type(value) is not str or not _ID.match(value):
        _fail(where, f'malformed id {value!r} (lowercase [a-z0-9]+ required)')
    return value


def _ids(value: Any, where: str) -> frozenset:
    if type(value) is not list or not value:
        _fail(where, 'a non-empty list of ids is required')
    ids = [_id(v, where) for v in value]
    if len(set(ids)) != len(ids):
        _fail(where, 'duplicate id in list')
    return frozenset(ids)


def _entry(value: Any, kind: str, batch: str, noop: bool, where: str) -> Entry:
    if type(value) is str:
        return Entry(batch, kind, _id(value, where), noop, None)
    if type(value) is not dict:
        _fail(where, 'entry must be an id string or an object')
    unknown = set(value) - _ENTRY_KEYS
    if unknown:
        _fail(where, f'unknown entry keys {sorted(unknown)}')
    source = value.get('source')
    if source is not None and (type(source) is not str or not source):
        _fail(where, 'source must be a non-empty string')
    for key in ('family', 'test', 'note'):
        if key in value and type(value[key]) is not str:
            _fail(where, f'{key} must be a string')
    return Entry(batch, kind, _id(value.get('id'), where), noop, source)


def _clause(value: Any, where: str) -> Clause:
    if type(value) is not dict or not value:
        _fail(where, 'holder clause must be a non-empty object')
    unknown = set(value) - set(_HOLDER_FIELDS)
    if unknown:
        _fail(where, f'unknown holder clause fields {sorted(unknown)}')
    return Clause(*(_ids(value[f], f'{where}.{f}') if f in value else None for f in Clause._fields))


def _rule(value: Any, batch: str, where: str) -> Rule:
    if type(value) is not dict:
        _fail(where, 'conditional must be an object')
    unknown = set(value) - _CONDITIONAL_KEYS
    if unknown:
        _fail(where, f'unknown conditional keys {sorted(unknown)}')
    kind = value.get('kind')
    if kind not in KINDS:
        _fail(where, f'kind must be one of {KINDS}, got {kind!r}')
    rid = _id(value.get('id'), where)
    reason = value.get('reason')
    if type(reason) is not str or not reason:
        _fail(where, 'a non-empty reason is required')
    with_ = value.get('invalid_with')
    holder = value.get('invalid_if_holder')
    if with_ is None and holder is None:
        _fail(where, 'invalid_with or invalid_if_holder is required')
    invalid_with = ()
    if with_ is not None:
        if type(with_) is not dict or not with_ or set(with_) - _WITH_KEYS:
            _fail(where, f'invalid_with must be a non-empty object with keys among {sorted(_WITH_KEYS)}')
        by_kind = {k: kind_ for kind_, k in PLURAL.items()}
        invalid_with = tuple(sorted((by_kind[k], _ids(v, f'{where}.invalid_with.{k}')) for k, v in with_.items()))
    clauses = ()
    if holder is not None:
        if type(holder) is not list or not holder:
            _fail(where, 'invalid_if_holder must be a non-empty list of clauses')
        clauses = tuple(_clause(c, f'{where}.invalid_if_holder[{i}]') for i, c in enumerate(holder))
    return Rule(batch, kind, rid, invalid_with, clauses, reason)


def _parse(name: str, doc: Any):
    if type(doc) is not dict:
        _fail(name, 'fragment must be a JSON object')
    if doc.get('schema') != SCHEMA:
        _fail(name, f'unknown schema {doc.get("schema")!r} (expected {SCHEMA!r})')
    unknown = set(doc) - _FRAGMENT_KEYS
    if unknown:
        _fail(name, f'unknown fragment keys {sorted(unknown)}')
    batch = doc.get('batch')
    if type(batch) is not str or not batch or ':' in batch:
        _fail(name, 'batch must be a non-empty string without ":"')
    entries = []
    for kind in KINDS:
        listed = doc.get(PLURAL[kind], [])
        if type(listed) is not list:
            _fail(name, f'{PLURAL[kind]} must be a list')
        entries += [_entry(v, kind, batch, False, f'{name}.{PLURAL[kind]}[{i}]') for i, v in enumerate(listed)]
    noop = doc.get('noop', {})
    if type(noop) is not dict or set(noop) - _WITH_KEYS:
        _fail(name, f'noop must be an object with keys among {sorted(_WITH_KEYS)}')
    for kind in KINDS:
        listed = noop.get(PLURAL[kind], [])
        if type(listed) is not list:
            _fail(name, f'noop.{PLURAL[kind]} must be a list')
        entries += [_entry(v, kind, batch, True, f'{name}.noop.{PLURAL[kind]}[{i}]') for i, v in enumerate(listed)]
    conditional = doc.get('conditional', [])
    if type(conditional) is not list:
        _fail(name, 'conditional must be a list')
    rules = [_rule(v, batch, f'{name}.conditional[{i}]') for i, v in enumerate(conditional)]
    seen = set()
    for rule in rules:
        if (rule.kind, rule.id) in seen:
            _fail(name, f'two conditionals for {rule.kind} {rule.id!r} in one fragment')
        seen.add((rule.kind, rule.id))
    retires = doc.get('retires', [])
    if type(retires) is not list:
        _fail(name, 'retires must be a list')
    parsed_retires = []
    for i, value in enumerate(retires):
        if type(value) is not str or value.count(':') != 1:
            _fail(f'{name}.retires[{i}]', f'expected "<batch>:<id>", got {value!r}')
        rbatch, rid = value.split(':')
        if not rbatch:
            _fail(f'{name}.retires[{i}]', 'empty batch')
        parsed_retires.append((rbatch, _id(rid, f'{name}.retires[{i}]')))
    if len(set(parsed_retires)) != len(parsed_retires):
        _fail(name, 'duplicate retires entry')
    return batch, entries, rules, parsed_retires


def build(fragments: Sequence[tuple[str, Any]]) -> PortedList:
    """Validate and union ``(file name, parsed JSON)`` fragments, in the given order."""
    if not fragments:
        raise PortedFragmentError('no ported fragments: nothing would be admitted')
    batches, all_entries, all_rules, all_retires = [], [], [], []
    for name, doc in fragments:
        batch, entries, rules, retires = _parse(name, doc)
        if batch in batches:
            _fail(name, f'batch {batch!r} is declared by two fragments')
        batches.append(batch)
        all_entries += entries
        all_rules += rules
        all_retires += [(batch, r) for r in retires]
    admitted_by = {}
    for entry in all_entries:
        key = (entry.kind, entry.id)
        if key in admitted_by:
            raise PortedFragmentError(
                f'{entry.kind} {entry.id!r} is admitted twice (batches {admitted_by[key]!r} and {entry.batch!r})')
        admitted_by[key] = entry.batch
    retired = set()
    for retiring, (rbatch, rid) in all_retires:
        if rbatch == retiring:
            raise PortedFragmentError(f'batch {retiring!r} retires its own conditional {rid!r}')
        matches = [rule for rule in all_rules if rule.batch == rbatch and rule.id == rid]
        if len(matches) != 1:
            raise PortedFragmentError(
                f'batch {retiring!r} retires {rbatch}:{rid}, which names {len(matches)} conditionals (exactly 1 required)')
        if (rbatch, rid) in retired:
            raise PortedFragmentError(f'{rbatch}:{rid} is retired twice')
        retired.add((rbatch, rid))
    active = tuple(r for r in all_rules if (r.batch, r.id) not in retired)
    admitted = {kind: {e.id for e in all_entries if e.kind == kind} | {r.id for r in all_rules if r.kind == kind}
                for kind in KINDS}
    noop = {kind: frozenset(e.id for e in all_entries if e.kind == kind and e.noop) for kind in KINDS}
    canonical = json.dumps([[SCHEMA, name, doc] for name, doc in fragments], sort_keys=True,
                           separators=(',', ':'), ensure_ascii=True, allow_nan=False)
    return PortedList(
        frozenset(admitted['move']), frozenset(admitted['ability']), frozenset(admitted['item']),
        noop['move'], noop['ability'], noop['item'], tuple(all_entries), active,
        tuple(sorted(retired)), tuple(batches), hashlib.sha256(canonical.encode()).hexdigest())


def _refuse_duplicate_keys(pairs: list) -> dict:
    out = {}
    for key, value in pairs:
        if key in out:
            raise ValueError(f'duplicate JSON key {key!r}')
        out[key] = value
    return out


def loads_fragment(text: str) -> Any:
    """Parse one fragment's JSON text. A key repeated in any object is refused (plain ``json.loads`` would silently
    keep the last value, so a second ``"moves"`` or ``"id"`` could replace the reviewed one)."""
    return json.loads(text, object_pairs_hook=_refuse_duplicate_keys)


def load(directory: str | Path | None = None) -> PortedList:
    """Read every ``*.json`` fragment of ``directory`` (default ``gpu_engine/ported``) in filename order."""
    root = FRAGMENT_DIR if directory is None else Path(directory)
    if not root.is_dir():
        raise PortedFragmentError(f'ported fragment directory is missing: {root.name}')
    fragments = []
    for path in sorted(root.glob('*.json'), key=lambda p: p.name):
        try:
            doc = loads_fragment(path.read_text(encoding='utf-8'))
        except (OSError, ValueError) as exc:
            raise PortedFragmentError(f'{path.name}: unreadable fragment ({type(exc).__name__}: {exc})') from None
        fragments.append((path.name, doc))
    return build(fragments)


def members_from_arrays(arrays: Mapping) -> Iterator[Member]:
    """Members of a pool from its integer arrays (``species`` [N,6], ``types`` [N,6,2], ``moves`` [N,6,4], ``item``
    and ``ability`` [N,6]; numpy arrays or nested lists). Uses ``tolist`` only, so it stays stdlib-only.

    Empty collections are refused, never skipped: a pool with no team, a team with no member, and a member whose
    ``types`` or ``moves`` row is empty."""
    def rows(name):
        if name not in arrays:
            raise PortedFragmentError(f'pool arrays lack {name!r}')
        value = arrays[name]
        return value.tolist() if hasattr(value, 'tolist') else value

    def row(value, where):
        if not isinstance(value, (list, tuple)) or not value:
            raise PortedFragmentError(f'{where} must be a non-empty row')
        return tuple(value)
    species, types, moves, item, ability = (rows(n) for n in ('species', 'types', 'moves', 'item', 'ability'))
    if not (len(species) == len(types) == len(moves) == len(item) == len(ability)):
        raise PortedFragmentError('pool arrays disagree on the team count')
    if not len(species):
        raise PortedFragmentError('pool arrays hold no team (an empty pool is refused)')
    for team in range(len(species)):
        width = len(species[team])
        if not (len(types[team]) == len(moves[team]) == len(item[team]) == len(ability[team]) == width):
            raise PortedFragmentError(f'pool arrays disagree on the member count of team {team}')
        if not width:
            raise PortedFragmentError(f'team {team} holds no member (an empty team is refused)')
        for slot in range(width):
            yield Member(team, slot, species[team][slot], row(types[team][slot], f'team {team} slot {slot} types'),
                         row(moves[team][slot], f'team {team} slot {slot} moves'), item[team][slot],
                         ability[team][slot])


def _namer(vocabulary: Mapping):
    names = {}
    for key in VOCABULARY_KEYS:
        value = vocabulary.get(key) if isinstance(vocabulary, Mapping) else None
        if not isinstance(value, (list, tuple)):
            raise PortedFragmentError(f'vocabulary lacks a {key!r} name list')
        names[key] = value

    def name(key, index):
        if type(index) is bool or not isinstance(index, int) or not 0 <= index < len(names[key]):
            raise PortedFragmentError(f'{key} index {index!r} is outside the vocabulary')
        return names[key][index]
    return name


def _carries(kind: str, rid: str, moves: frozenset, item: str, ability: str) -> bool:
    return rid in moves if kind == 'move' else (rid == item if kind == 'item' else rid == ability)


def _matches(clause: Clause, species: str, types: frozenset, moves: frozenset, item: str, ability: str) -> bool:
    return ((clause.species is None or species in clause.species)
            and (clause.types is None or bool(types & clause.types))
            and (clause.abilities is None or ability in clause.abilities)
            and (clause.items is None or item in clause.items)
            and (clause.moves_any is None or bool(moves & clause.moves_any)))


def unported(member_rows: Iterable[Member], vocabulary: Mapping, *, ported: PortedList | None = None,
             require_complete: bool = False) -> tuple[Finding, ...]:
    """Every (team, slot, kind, id, rule) that the list refuses, sorted; empty when all members are admitted.

    ``rule`` is ``'unported'`` for an id no fragment admits, ``'<batch>:<id>:invalid_with:<kind>:<other>'`` for a
    pool-level rule (the pool also holds ``other``), or ``'<batch>:<id>:invalid_if_holder[<i>]'`` for a holder clause.

    ``require_complete=True`` (every ``mechanics_guard`` admission entry point passes it) refuses, with
    ``PortedFragmentError``, an empty member collection and any member whose species or ability is ``_none`` or whose
    moves are all ``_none`` (``team_pool.pack_stream`` refuses the same members). The default ``False`` is kept only
    for direct rule-semantics tests that build partial members; it is not an admission path.
    """
    plist = PORTED if ported is None else ported
    name = _namer(vocabulary)
    ruled = {}
    for rule in plist.rules:
        ruled.setdefault((rule.kind, rule.id), []).append(rule)
    findings = []
    present = {kind: set() for kind in KINDS}
    holders = []  # decoded members carrying an id that has rules
    count = 0
    for m in member_rows:
        count += 1
        moves = frozenset(n for n in (name('moves', i) for i in m.moves) if n != NONE_ID)
        item, ability = name('items', m.item), name('abilities', m.ability)
        if require_complete:
            where = f'team {m.team} slot {m.slot}'
            if name('species', m.species) == NONE_ID:
                raise PortedFragmentError(f'{where}: member lacks a species')
            if ability == NONE_ID:
                raise PortedFragmentError(f'{where}: member lacks an ability')
            if not moves:
                raise PortedFragmentError(f'{where}: member lacks any move')
        carried = [('move', n) for n in sorted(moves)]
        if item != NONE_ID:
            carried.append(('item', item))
        if ability != NONE_ID:
            carried.append(('ability', ability))
        has_rule = False
        for kind, rid in carried:
            present[kind].add(rid)
            if rid not in plist.admitted(kind):
                findings.append(Finding(m.team, m.slot, kind, rid, 'unported'))
            if (kind, rid) in ruled:
                has_rule = True
        if has_rule:
            holders.append((m, name('species', m.species), frozenset(name('types', t) for t in m.types),
                            moves, item, ability))
    if require_complete and not count:
        raise PortedFragmentError('no member to check (an empty member collection is refused)')
    for m, species, types, moves, item, ability in holders:
        for rule in plist.rules:
            if not _carries(rule.kind, rule.id, moves, item, ability):
                continue
            for kind, others in rule.invalid_with:
                for other in sorted(others & present[kind]):
                    findings.append(Finding(m.team, m.slot, rule.kind, rule.id,
                                            f'{rule.batch}:{rule.id}:invalid_with:{kind}:{other}'))
            for i, clause in enumerate(rule.invalid_if_holder):
                if _matches(clause, species, types, moves, item, ability):
                    findings.append(Finding(m.team, m.slot, rule.kind, rule.id,
                                            f'{rule.batch}:{rule.id}:invalid_if_holder[{i}]'))
    return tuple(sorted(set(findings)))


# Lineage 2 (shared item id). The frozen engine item vocabulary (docs/gen3/g09_item_state.md section 3,
# docs/gen3/WIRE-RULINGS.md ruling 2): 0 = no item, 1 = the ONE shared no-effect item (a real held item), Mail its own
# id, each of the 60 effect items its own id. '#noeffect' is the name id 1 carries in the lineage-2 tests
# (tests/test_gpu_engine_gen3_item_transfer.py, tests/test_gpu_engine_gen3_berries.py).
SHARED_NOEFFECT_ITEM = '#noeffect'
MAIL = 'mail'
# The 54 Gen 3 items with no handler that share id 1 (exactly B00's noop items).
GEN3_NOEFFECT_ITEMS = frozenset((
    'belueberry blukberry clawfossil cornnberry diveball domefossil dragonscale durinberry enigmaberry fastball '
    'firestone friendball greatball grepaberry heavyball helixfossil hondewberry kelpsyberry leafstone levelball '
    'loveball lureball luxuryball magostberry masterball moonball moonstone nanabberry nestball netball nomelberry '
    'oldamber pamtreberry pinapberry pokeball pomegberry premierball qualotberry rabutaberry razzberry repeatball '
    'rootfossil safariball spelonberry sportball sunstone tamatoberry thunderstone timerball ultraball upgrade '
    'waterstone watmelberry wepearberry'
).split())
# The 60 Gen 3 effect items: the full Gen 3 item vocabulary (129 names) minus those 54, Mail, Berry Juice and the 13
# Past items (berry, berserkgene, bitterberry, burntberry, goldberry, iceberry, mintberry, miracleberry, mysteryberry,
# pinkbow, polkadotbow, przcureberry, psncureberry), which stay refused.
GEN3_EFFECT_ITEMS = frozenset((
    'aguavberry apicotberry aspearberry blackbelt blackglasses brightpowder charcoal cheriberry chestoberry '
    'choiceband deepseascale deepseatooth dragonfang figyberry focusband ganlonberry hardstone iapapaberry kingsrock '
    'lansatberry laxincense leftovers leppaberry liechiberry lightball luckypunch lumberry machobrace magnet '
    'magoberry mentalherb metalcoat metalpowder miracleseed mysticwater nevermeltice oranberry pechaberry '
    'persimberry petayaberry poisonbarb quickclaw rawstberry salacberry scopelens seaincense sharpbeak shellbell '
    'silkscarf silverpowder sitrusberry softsand souldew spelltag starfberry stick thickclub twistedspoon whiteherb '
    'wikiberry'
).split())


def adapt_shared_item_vocabulary(vocabulary: Mapping, *, ported: PortedList | None = None) -> dict:
    """ADAPTER for the lineage-2 (mixed run) vocabulary, whose 54 no-effect items share one id. ``check_vocabulary``
    stays strict (it requires every raw name); this is the separate entry point for the shared-id form.

    The caller passes the pool metadata ``vocabulary`` whose ``items`` list is exactly ``['_none', '#noeffect',``
    then Mail and the 60 ``GEN3_EFFECT_ITEMS`` in any order (63 names, each once)``]``, plus the usual ``moves``,
    ``abilities``, ``species`` and ``types`` lists. Anything else is refused with ``PortedFragmentError``: another name
    or position for id 0 or 1, a raw no-effect name (it must be collapsed into id 1), a duplicate, a missing or extra
    effect item, a list that does not admit all 54 as no-op items, a conditional naming one of them (it cannot be
    judged on the shared id), or a referenced id missing from the vocabulary.

    Returns a vocabulary to pass to ``unported`` (with the same pool indices): identical except that id 1 is named by
    one admitted no-op item, so holders of the shared item are admitted exactly as holders of any of the 54 are.
    Do not pass the result to ``check_vocabulary``; this function replaces that check for the shared-id form.
    This function checks the items after id 1 as a set only; admission (``mechanics_guard``) goes through
    ``admit_lineage2_vocabulary``, which also requires the frozen order ``LINEAGE2_ITEMS``.
    """
    plist = PORTED if ported is None else ported
    if not isinstance(vocabulary, Mapping):
        raise PortedFragmentError('shared-id vocabulary must be a mapping')
    adapted = {}
    for key in VOCABULARY_KEYS:
        names = vocabulary.get(key)
        if not isinstance(names, (list, tuple)) or not all(type(n) is str for n in names):
            raise PortedFragmentError(f'shared-id vocabulary lacks a {key!r} name list')
        adapted[key] = list(names)
    items = adapted['items']
    if len(items) < 2 or items[0] != NONE_ID or items[1] != SHARED_NOEFFECT_ITEM:
        raise PortedFragmentError(
            f'shared-id items must start with {NONE_ID!r} (id 0) and {SHARED_NOEFFECT_ITEM!r} (id 1), got {items[:2]!r}')
    rest = items[2:]
    if len(set(rest)) != len(rest):
        raise PortedFragmentError('shared-id items repeat a name')
    collapsed = sorted(GEN3_NOEFFECT_ITEMS & set(rest))
    if collapsed:
        raise PortedFragmentError(f'shared-id items carry raw no-effect names that id 1 replaces: {collapsed}')
    expected = GEN3_EFFECT_ITEMS | {MAIL}
    if set(rest) != expected:
        raise PortedFragmentError(
            f'shared-id items after id 1 must be Mail and the 60 effect items; missing {sorted(expected - set(rest))},'
            f' unexpected {sorted(set(rest) - expected)}')
    not_noop = sorted(GEN3_NOEFFECT_ITEMS - plist.noop_items)
    if not_noop:
        raise PortedFragmentError(f'the shared no-effect id needs all 54 items admitted as no-op; not admitted: {not_noop}')
    for rule in plist.rules:
        named = {rule.id} if rule.kind == 'item' else set()
        named.update(*(ids for kind, ids in rule.invalid_with if kind == 'item'))
        named.update(*(c.items for c in rule.invalid_if_holder if c.items is not None))
        if named & GEN3_NOEFFECT_ITEMS:
            raise PortedFragmentError(
                f'conditional {rule.batch}:{rule.id} names no-effect items {sorted(named & GEN3_NOEFFECT_ITEMS)}, '
                f'which the shared id cannot tell apart')
    items[1] = min(GEN3_NOEFFECT_ITEMS)
    for key, ids in plist.referenced_ids().items():
        needed = ids - GEN3_NOEFFECT_ITEMS if key == 'items' else ids
        missing = sorted(needed - set(adapted[key]))
        if missing:
            raise PortedFragmentError(f'ported list names {key} that are not shared-id vocabulary ids: {missing}')
    return adapted


# B00 amendment: the FROZEN lineage-2 engine item order. Id 0 no item, id 1 the shared no-effect item, then Mail and
# the 60 effect items sorted by Showdown id (Mail sorts among them). Same order as the lineage-2 subsets in
# tests/test_gpu_engine_gen3_item_transfer.py:32-34 and tests/test_gpu_engine_gen3_berries.py:178-180.
LINEAGE2_ITEMS: tuple = (NONE_ID, SHARED_NOEFFECT_ITEM, *sorted(GEN3_EFFECT_ITEMS | {MAIL}))


def is_shared_item_vocabulary(vocabulary: Any) -> bool:
    """True when ``vocabulary`` declares the lineage-2 shared item id: its ``items`` list names id 1
    ``SHARED_NOEFFECT_ITEM``. No legacy vocabulary can name it (it is not a Showdown id: ``#`` is outside
    ``[a-z0-9]``), so this selects lineage 2 explicitly; every other vocabulary keeps the strict ``check_vocabulary``."""
    items = vocabulary.get('items') if isinstance(vocabulary, Mapping) else None
    return isinstance(items, (list, tuple)) and len(items) > 1 and items[1] == SHARED_NOEFFECT_ITEM


def admit_lineage2_vocabulary(vocabulary: Mapping, *, ported: PortedList | None = None) -> dict:
    """Admission form of the lineage-2 adapter (``mechanics_guard`` selects it with ``is_shared_item_vocabulary``).

    Every refusal of ``adapt_shared_item_vocabulary`` applies first. Then the ``items`` list must be exactly
    ``LINEAGE2_ITEMS``, in that order: set equality is not enough, because pool item indices are positions in this
    list, so another order would give the same pool arrays other items. Returns the adapted vocabulary."""
    adapted = adapt_shared_item_vocabulary(vocabulary, ported=ported)
    items = list(vocabulary['items'])
    if items != list(LINEAGE2_ITEMS):
        at = next(i for i, (got, want) in enumerate(zip(items, LINEAGE2_ITEMS)) if got != want)
        raise PortedFragmentError(
            f'lineage-2 items must be the frozen sorted order (ported.LINEAGE2_ITEMS); id {at} is {items[at]!r}, '
            f'expected {LINEAGE2_ITEMS[at]!r}')
    return adapted


PORTED: PortedList = load()
MOVES: frozenset = PORTED.moves
ABILITIES: frozenset = PORTED.abilities
ITEMS: frozenset = PORTED.items
CONDITIONALS: tuple = PORTED.rules
PORTED_DIGEST: str = PORTED.digest
