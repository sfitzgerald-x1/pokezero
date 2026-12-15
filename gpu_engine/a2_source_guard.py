"""A2 source guard: does the declared Gen 3 set source generate only protocol branches on which the own-PP readers of
the launched head equal the simulator, at every boundary?

An ALLOWLIST THAT REFUSES, evaluated by re-simulation. This module holds the checks shared by the evaluation:

1. CENSUS (``a2_source_census``): the source bound to its lineage hashes and validated weights, every variant row
   kept, every generated move, ability and item (and Struggle) resolved to an effect signature in the executed build.
2. ALLOWLIST (``a2_source_guard_allowlist.json``): each signature sha256 is SUPPORTED (with the branches it needs) or
   REFUSED by name; an unknown signature refuses; a signature with unresolved or dynamic dependencies refuses unless
   its entry audits them.
3. Species uniformity, the registered absence inventory and its named reopenings, and the registered impossibilities.
4. The production readers (own_moves and the wire reader over the real move catalog) and the encoder catalog.

The evaluation itself (``a2_source_guard_run``) plays every expected assignment on the bound simulator from its branch
script (``a2_source_guard_scripts``, driver ``a2_source_guard_sim``), against the independently derived population
(``a2_source_guard_expected``), and compares both readers on every boundary, member and real slot. The older
expansion evaluation below (``evaluate``) remains for the diagnostic harness's unit tests only; it never qualifies.

Exit 0 PASS, 2 REFUSE, 3 input refused. guard.json is written in every case.

    python -m gpu_engine.a2_source_guard --set-source sets-24c80eef --root PATH --out DIR --identity-sha256 SHA
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Iterable, Mapping, Sequence

SCHEMA = 'pokezero.a2.source_guard.v2'
PASS, REFUSE, INPUT_REFUSED = 0, 2, 3
MECHANICS_REVISION = '24c80eefdadc02bbcac1d3a3e69c9f89dad244f7'
READERS = ('own_moves', 'wire')
HERE = Path(__file__).resolve().parent
ALLOWLIST = HERE / 'a2_source_guard_allowlist.json'
IMPOSSIBLE = HERE / 'a2_source_guard_impossible.json'
REGISTRATION = HERE / 'a2_source_guard_registration.json'
PREREQUISITES = HERE.parent / 'tests' / 'test_gpu_engine_a2_source_guard_mutations.py'
FROZEN = ('gpu_engine/a2_source_census.py', 'gpu_engine/a2_source_guard.py', 'gpu_engine/a2_source_guard_branches.py',
          'gpu_engine/a2_source_guard_allowlist.json', 'gpu_engine/a2_source_guard_impossible.json',
          'gpu_engine/a2_source_guard_registration.json', 'tests/test_gpu_engine_a2_source_guard_mutations.py')


class GuardInputError(ValueError):
    """The guard cannot judge the input: exit 3."""


def _sha(value: Any) -> str:
    text = value if isinstance(value, str) else json.dumps(value, sort_keys=True, separators=(',', ':'))
    return hashlib.sha256(text.encode()).hexdigest()


def _id(value: Any) -> str:
    return re.sub(r'[^a-z0-9]', '', str(value or '').lower())


def _key(move: str) -> str:
    return 'hiddenpower' if move.startswith('hiddenpower') else move


# ------------------------------------------------------------------------------------------------ allowlist
def load_allowlist(path: Path = ALLOWLIST) -> dict:
    try:
        document = json.loads(path.read_text())
    except (OSError, ValueError) as error:
        raise GuardInputError(f'the allowlist does not load ({type(error).__name__})') from None
    if document.get('schema') != 'pokezero.a2.source_guard_allowlist.v1':
        raise GuardInputError('the allowlist schema is not pokezero.a2.source_guard_allowlist.v1')
    by_sig = {}
    for entry in document.get('entries') or []:
        sig = entry.get('signature_sha256')
        if sig in by_sig:
            raise GuardInputError(f'the allowlist lists signature {sig} twice')
        if entry.get('verdict') not in ('SUPPORTED', 'REFUSED'):
            raise GuardInputError(f'allowlist entry {entry.get("id")!r} has no verdict')
        by_sig[sig] = entry
    return {'document': document, 'by_signature': by_sig, 'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}


def load_impossible(path: Path = IMPOSSIBLE) -> dict:
    try:
        document = json.loads(path.read_text())
    except (OSError, ValueError) as error:
        raise GuardInputError(f'the impossibility list does not load ({type(error).__name__})') from None
    names = {}
    for entry in document.get('entries') or []:
        name = entry.get('name')
        if name not in IMPOSSIBLE_PREDICATES:
            raise GuardInputError(f'impossibility {name!r} has no registered predicate in the checker')
        names[name] = entry
    return {'document': document, 'by_name': names, 'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}


# Every impossibility the registered list may name, as a predicate over (branch name, assignment rows, census).
# A unit is removed from the expected set only when a NAMED entry of the registered list holds for it.
IMPOSSIBLE_PREDICATES: Mapping[str, Callable] = {
    # A Transform user facing itself as the target of its own copied Transform: impossible when both roles are one
    # Pokemon (own and foe are distinct teams), so no unit; kept as an example of the shape.
    'SAME_POKEMON_BOTH_SIDES': lambda branch, rows, census: False,
    # Rock Head nulls recoil from every move but Struggle (24c80eef data/abilities.ts:3906-3910): a Rock Head user can
    # never faint by its own recoil, so INTERRUPT_RECOIL has no unit for it.
    'IMPOSSIBLE_RECOIL_UNDER_ROCK_HEAD': lambda branch, rows, census, assignment=(): (branch == 'INTERRUPT_RECOIL' and bool(rows)
                                                                                      and rows[0]['ability'] == 'rockhead'),
    # A move of positive priority always runs before the foe's Transform (priority 0) in the same turn
    # (24c80eef sim/battle-queue.ts comparePriority: priority before speed; data/moves.ts transform priority 0), and no
    # census Transform user holds Quick Claw (the only Gen 3 way to act first within a bracket does not reorder
    # brackets either): the copy cannot precede our charged move in the same turn.
    'IMPOSSIBLE_SAME_TURN_PRIORITY_MOVE': lambda branch, rows, census, assignment=(): (
        branch == 'ACQUIRED_PRESSURE_SAME_TURN_INTERRUPT'
        and any(role == 'OURS' and move and int((((census['tokens']['moves'].get(move) or {}).get('signature') or {})
                                                 .get('facts') or {}).get('priority') or 0) > 0
                for role, _, move in assignment)),
}


HAZARD_ABILITIES = ('levitate',)


def species_uniformity(census: Mapping) -> tuple[list, dict]:
    """Inputs the readers take PER SPECIES must not vary across a species' variants, or the device (law support) and
    the wire (visible support) can disagree on field hazard exposure:
      - Levitate on all of a species' variants or on none (REFUSE_PARTIAL_LEVITATE);
      - every variant's types equal to its species' types (REFUSE_VARIANT_TYPE_CHANGE; Flying is read per species);
      - no variant with an empty ability (REFUSE_EMPTY_ABILITY_VARIANT; public_hazard_exposure requires one).
    Returns (refusals, evidence by check)."""
    by_species = {}
    for row in census['rows']:
        by_species.setdefault(row['species'], []).append(row)
    partial, types, empty = {}, {}, []
    for species, rows in sorted(by_species.items()):
        counts = {}
        for row in rows:
            counts[row['ability'] or ''] = counts.get(row['ability'] or '', 0) + 1
            if not row['ability']:
                empty.append(f"{species}#{row['index']}")
        # hazard-exposure-relevant abilities in Gen 3: Levitate (grounding); the Flying type is checked per variant below
        for ability in HAZARD_ABILITIES:
            if 0 < counts.get(ability, 0) < len(rows):
                partial[species] = dict(sorted(counts.items()))
        distinct = {tuple(row.get('types') or ()) for row in rows}
        species_types = tuple((census.get('species_types') or {}).get(species) or ())
        if len(distinct) > 1 or (species_types and distinct != {species_types}):
            types[species] = sorted(list(t) for t in distinct)
    refusals = (['REFUSE_PARTIAL_LEVITATE'] if partial else []) + (['REFUSE_VARIANT_TYPE_CHANGE'] if types else []) \
        + (['REFUSE_EMPTY_ABILITY_VARIANT'] if empty else [])
    evidence = {'partial_levitate': partial, 'variant_type_change': types, 'empty_ability': empty,
                'levitate_species': sorted(s for s, rows in by_species.items() if all(r['ability'] == 'levitate' for r in rows))}
    return refusals, evidence


def registration_check(census: Mapping, registration: Mapping | None, table) -> tuple[list, dict]:
    """(refusals, detail): the census identity (rows and every effect signature, handlers included) and the absent-key
    inventory must equal the registered ones exactly."""
    computed = json.loads(json.dumps(table.absent_inventory(census), sort_keys=True))   # as the registered file holds it
    detail = {'census_identity_sha256': (census.get('identity') or {}).get('sha256'), 'absent': computed}
    if registration is None:
        return ['REFUSE_REGISTRATION_MISSING'], detail
    refusals = []
    if detail['census_identity_sha256'] != registration.get('census_identity_sha256'):
        refusals.append('REFUSE_CENSUS_IDENTITY')
    registered = registration.get('absent') or {}
    for name in sorted(set(registered) - set(computed)):
        refusals.append(f'REFUSE_ABSENT_BRANCH_REQUIRED_{name.replace("/", "_")}')
    for name in sorted(set(computed) - set(registered)):
        refusals.append(f'REFUSE_ABSENT_UNREGISTERED_{name.replace("/", "_")}')
    for name in sorted(set(computed) & set(registered)):
        if computed[name] != registered[name]:
            refusals.append(f'REFUSE_ABSENT_EVIDENCE_{name.replace("/", "_")}')
    return refusals, detail


def allowlist_verdicts(census: Mapping, allowlist: Mapping, branch_names: set) -> tuple[list, list, dict]:
    """(refusals, findings, supported branch names by token). Every generated token (rows > 0, and Struggle) must
    resolve to an allowlist entry by signature sha256."""
    refusals, findings, branches_by_token = [], [], {}
    for group, kind in (('moves', 'move'), ('abilities', 'ability'), ('items', 'item')):
        for token, entry in sorted(census['tokens'][group].items()):
            if not entry['rows'] and token != 'struggle':
                continue
            signature = entry.get('signature')
            if signature is None:
                refusals.append('REFUSE_UNKNOWN_SIGNATURE')
                findings.append({'kind': kind, 'id': token, 'refusal': 'REFUSE_UNKNOWN_SIGNATURE', 'why': 'unresolved token'})
                continue
            audited = allowlist['by_signature'].get(signature['sha256'])
            if audited is None:
                refusals.append('REFUSE_UNKNOWN_SIGNATURE')
                findings.append({'kind': kind, 'id': token, 'refusal': 'REFUSE_UNKNOWN_SIGNATURE', 'signature': signature['sha256']})
                continue
            if audited.get('kind') != kind or audited.get('id') != token:
                refusals.append('REFUSE_UNKNOWN_SIGNATURE')
                findings.append({'kind': kind, 'id': token, 'refusal': 'REFUSE_UNKNOWN_SIGNATURE',
                                 'why': f"signature audited as {audited.get('kind')}:{audited.get('id')}"})
                continue
            if (signature['unresolved'] or signature['dynamic_calls']) and not audited.get('dependencies_audited'):
                refusals.append('REFUSE_UNRESOLVED_DEPENDENCY')
                findings.append({'kind': kind, 'id': token, 'refusal': 'REFUSE_UNRESOLVED_DEPENDENCY',
                                 'unresolved': signature['unresolved'], 'dynamic_calls': signature['dynamic_calls']})
                continue
            if audited['verdict'] == 'REFUSED':
                refusals.append(audited['refusal'])
                findings.append({'kind': kind, 'id': token, 'refusal': audited['refusal'], 'rows': entry['rows']})
                continue
            unknown = [b for b in audited.get('branches') or [] if b not in branch_names]
            if unknown:
                refusals.append('REFUSE_UNKNOWN_BRANCH')
                findings.append({'kind': kind, 'id': token, 'refusal': 'REFUSE_UNKNOWN_BRANCH', 'branches': unknown})
                continue
            branches_by_token[(kind, token)] = list(audited.get('branches') or [])
    return refusals, findings, branches_by_token


def coverage_gaps(census: Mapping, branches_by_token: Mapping, fillers_by_branch: Mapping) -> list:
    """Every (row, move) whose supported move lists branches, none of which puts that row in an OWN role (OURS) using
    it: the move's OWN use must be keyed. A row filling a foe role does not cover its own moves (a foe's use is
    another branch's business). A per-token allowlist alone does not establish the interactions."""
    gaps = []
    covered = {}
    for branch, assignments in fillers_by_branch.items():
        rows = set()
        for assignment in assignments:
            for role, rid, move in assignment:
                if not role.startswith('OURS'):
                    continue
                rows.add((rid, move))
                rows.add((rid, None))
        covered[branch] = rows
    for row in census['rows']:
        rid = f"{row['species']}#{row['index']}"
        for move in row['moves']:
            listed = branches_by_token.get(('move', move))
            if not listed:
                continue
            if not any((rid, move) in covered.get(b, ()) or (rid, None) in covered.get(b, ()) for b in listed):
                gaps.append({'row': rid, 'move': move, 'branches': listed})
    return gaps


# ------------------------------------------------------------------------------------------------ expansion
class Unit:
    __slots__ = ('branch', 'context', 'assignment', 'variant', 'lines', 'boundaries', 'members', 'raw_lines')

    def __init__(self, branch, context, assignment, variant, lines, boundaries, members, raw_lines=None):
        self.branch, self.context, self.assignment, self.variant = branch, context, assignment, variant
        self.lines, self.boundaries, self.members = lines, boundaries, members
        self.raw_lines = raw_lines      # the RAW owner channel (nothing dropped), for the production wire


def max_pp_rule(template: Mapping, census: Mapping) -> Callable[[str], int]:
    """The simulator's maximum PP for a move, as the template's own recordings show it: every recorded slot's maxpp
    must equal floor(pp * 8 / 5) of its move (Gen 3 random-battle sets carry 3 PP Ups), or expansion refuses."""
    def pp_of(move):
        sig = (census['tokens']['moves'].get(move) or {}).get('signature') or {}
        return (sig.get('facts') or {}).get('pp')

    for boundary in template['boundaries']:
        for nick, slots in base_truth(boundary).items():
            for move, (pp, maxpp) in slots.items():
                base = pp_of(move)
                if base is not None and maxpp != base * 8 // 5:
                    raise ExpansionDrift(f'{template["branch"]}: {move} maxpp {maxpp} is not floor({base}*8/5)')
    return lambda move: (pp_of(move) or 0) * 8 // 5


class ExpansionDrift(ValueError):
    pass


def base_truth(boundary: Mapping) -> dict:
    """The recorded simulator truth of every own member's BASE (real) slots at one boundary: {nickname: {move:
    [pp, maxpp]}}. Recorded templates carry {p1: {nickname: {base, current, fainted, ...}}, p2_active}; the readers
    state the real set, so the oracle is the base slots."""
    truth = boundary['truth']
    if isinstance(truth, Mapping) and isinstance(truth.get('p1'), Mapping):
        return {nick: {m: list(v) for m, v in (row.get('base') or {}).items()} for nick, row in truth['p1'].items()}
    return {nick: {m: list(v) for m, v in slots.items()} for nick, slots in truth.items()}


def _role_moves(spec):
    return [_id(m) for m in spec['moves']]


def expand(template: Mapping, assignment: Sequence[tuple], rows: Mapping, census: Mapping, effects_name: Callable) -> Unit:
    """Substitute the assignment's census rows into the template's varying roles. Lines change only in the role's
    details (species, level) and, for the MOVE role's holder, the used move's name; requests change in the role's
    rows (details, moves, ability, item) and its active move list; truth moves by slot with the substituted maximum PP.
    Raises ExpansionDrift where a precondition of the recording would not hold (a deficit larger than the PP)."""
    maxpp = max_pp_rule(template, census)
    roles = template['roles']
    move_role = roles.get('MOVE') or {}
    subs = {}
    for role, rid, move in assignment:
        spec = roles[role]
        row = rows[rid]
        old_moves = _role_moves(spec)
        new_moves = list(row['moves'])
        slot_map = {}
        slot_role = _substituted_slot_role(template)
        if move is not None and slot_role.get('holder') == role:
            old_slot = int(slot_role['slot'])
            new_slot = new_moves.index(move)
            slot_map[old_moves[old_slot]] = new_moves[new_slot]
        for old in old_moves:   # a move the substitute also carries keeps its role (the precondition names it)
            if old not in slot_map and old in new_moves and old not in slot_map.values():
                slot_map[old] = old
        subs[spec['nickname']] = dict(role=role, spec=spec, row=row, old=old_moves, new=new_moves, slot_map=slot_map,
                                      move=move)
    lines = []
    for line in template['lines']:
        lines.append(_substitute_line(line, subs, move_role, effects_name))
    boundaries = []
    for boundary in template['boundaries']:
        request = json.loads(json.dumps(boundary['request']))
        truth = {}
        for nick, slots in base_truth(boundary).items():
            sub = subs.get(nick)
            if sub is None:
                truth[nick] = {m: list(v) for m, v in slots.items()}
                continue
            deficits = {_key(m): v[1] - v[0] for m, v in slots.items()}
            empty = {_key(m) for m, v in slots.items() if v[0] == 0}   # a PP boundary: a slot recorded at zero stays at zero
            # A recording that empties EVERY slot but the kept ones (Sleep Talk's zero-PP pick, Struggle) is a PP boundary
            # of the whole set: the substitute's corresponding slots are emptied the same way.
            kept = {_key(o) for o, n in sub['slot_map'].items() if o == n}
            all_empty = bool(empty) and {_key(m) for m in slots} - kept <= empty
            moved = {}
            used_old = [m for m, d in deficits.items() if d]
            for m in sub['new']:
                old = next((o for o, n in sub['slot_map'].items() if n == m), None)
                d = deficits.get(_key(old), 0) if old is not None else 0
                top = maxpp(m)
                if (old is not None and _key(old) in empty) or (all_empty and _key(m) not in kept):
                    moved[m] = [0, top]
                    continue
                if d > top:
                    raise ExpansionDrift(f'{template["branch"]}: deficit {d} exceeds {m} maxpp {top}')
                moved[m] = [top - d, top]
            unmapped = [o for o in used_old if o not in {_key(x) for x in sub['slot_map']} and not (all_empty and o in empty)]
            if unmapped:
                raise ExpansionDrift(f'{template["branch"]}: a charged slot {unmapped} of the recording has no substitute')
            truth[nick] = moved
        if subs:
            _substitute_request(request, subs, truth, effects_name)
            # the simulator's own serialisation (JSON.stringify: insertion order, no spaces)
            lines[boundary['line']] = '|request|' + json.dumps(request, separators=(',', ':'), ensure_ascii=False)
        boundaries.append({'line': boundary['line'], 'raw_line': boundary.get('raw_line'), 'request': request, 'truth': truth})
    members = {nick: list(slots) for nick, slots in boundaries[-1]['truth'].items()} if boundaries else {}
    raw = None
    if template.get('raw_lines') is not None:
        raw = [line if line.startswith('|request|') else _substitute_line(line, subs, move_role, effects_name)
               for line in template['raw_lines']]
    return Unit(template['branch'], template.get('context', '-'), tuple(assignment), None, lines, boundaries, members, raw)


def _substituted_slot_role(template) -> dict:
    """The role whose slot a slot-wise substitution replaces: CALL (the move Sleep Talk calls) where the template names
    it, else MOVE. A Sleep Talk template without CALL names the called move by its '[from] move: Sleep Talk' line."""
    roles = template['roles']
    if 'CALL' in roles:
        return roles['CALL']
    move = roles.get('MOVE') or {}
    if move.get('id') == 'sleeptalk':
        holder = roles[move['holder']]
        ident = f"{holder['side']}a: {holder['nickname']}"
        for line in template['lines']:
            parts = line.split('|')
            if len(parts) > 4 and parts[1] == 'move' and parts[2] == ident and 'Sleep Talk' in '|'.join(parts[4:]):
                called = _id(parts[3])
                names = [_id(m) for m in holder['moves']]
                if called in names:
                    return {'holder': move['holder'], 'slot': names.index(called), 'id': called}
    return move


def _substitute_line(line, subs, move_role, effects_name):
    if line.startswith('|request|'):
        return line
    parts = line.split('|')
    if len(parts) < 3:
        return line
    for nick, sub in subs.items():
        ident = f"{sub['spec']['side']}a: {nick}"
        if len(parts) > 3 and parts[2] == ident and parts[1] in ('switch', 'drag', 'replace', 'detailschange'):
            details = parts[3].split(', ')
            details[0] = sub['row']['display']
            details = [d if not d.startswith('L') or not d[1:].isdigit() else f"L{sub['row']['level']}" for d in details]
            parts[3] = ', '.join(details)
        if (len(parts) > 3 and parts[1] == 'move' and parts[2] == ident and sub['slot_map']
                and _id(parts[3]) in {_id(effects_name(o)) for o in sub['slot_map']}):
            old = next(o for o in sub['slot_map'] if _id(effects_name(o)) == _id(parts[3]))
            parts[3] = effects_name(sub['slot_map'][old])
    return '|'.join(parts)


def _substitute_request(request, subs, truth, effects_name):
    side = (request.get('side') or {})
    for row in side.get('pokemon') or []:
        nick = str(row.get('ident', '')).split(':', 1)[-1].strip()
        sub = subs.get(nick)
        if sub is None:
            continue
        details = str(row.get('details', '')).split(', ')
        details[0] = sub['row']['display']
        details = [d if not d.startswith('L') or not d[1:].isdigit() else f"L{sub['row']['level']}" for d in details]
        row['details'] = ', '.join(details)
        row['moves'] = list(sub['new'])
        row['baseAbility'] = sub['row']['ability']
        row['item'] = sub['row']['item']
        if row.get('active') and request.get('active'):
            moves = request['active'][0].get('moves') or []
            if moves and all('pp' in m for m in moves):
                targets = {G_id: m.get('target', 'normal') for G_id, m in ((x.get('id'), x) for x in moves)}
                request['active'][0]['moves'] = [{'move': effects_name(m), 'id': _key(m), 'pp': truth[nick][m][0],
                                                  'maxpp': truth[nick][m][1],
                                                  'target': targets.get(_key(m), moves[0].get('target', 'normal')),
                                                  'disabled': False} for m in sub['new']]
            elif moves:   # a locked or recharge request names one move without PP: map it by the slot map
                for m in moves:
                    if m.get('id') in sub['slot_map']:
                        new = sub['slot_map'][m['id']]
                        m.update(move=effects_name(new), id=_key(new))


def illegal_roles(template: Mapping, census: Mapping) -> list:
    """Every Pokemon role of a recorded template (both sides, bench included) that no single census row carries:
    same species, ability and item, and exactly that row's moves. A recording is evidence for the source only if every
    Pokemon in it could be generated by the source."""
    rows = {}
    for r in census['rows']:
        rows.setdefault(r['species'], []).append(r)
    out = []
    for name, spec in sorted(template['roles'].items()):
        if not isinstance(spec, Mapping) or 'species' not in spec:
            continue
        species, moves = _id(spec['species']), sorted(_id(m) for m in spec['moves'])
        if not any(r['ability'] == _id(spec.get('ability')) and _id(r.get('item')) == _id(spec.get('item'))
                   and sorted(r['moves']) == moves for r in rows.get(species, ())):
            out.append(name)
    return out


def reproduce_example(template, census, effects_name) -> None:
    """The identity expansion must reproduce the recording byte for byte (lines and requests and truth)."""
    unit = expand(template, (), {}, census, effects_name)
    if unit.lines != list(template['lines']):
        raise ExpansionDrift(f'{template["branch"]}: the identity expansion changes the recorded lines')
    for got, want in zip(unit.boundaries, template['boundaries']):
        if got['truth'] != base_truth(want):
            raise ExpansionDrift(f'{template["branch"]}: the identity expansion changes the recorded truth')


# ------------------------------------------------------------------------------------------------ readers
def history_factory(source):
    """A fresh OwnMoveHistory of the launched head, unconditionally bound to the declared source's always-Pressure
    species and mechanics revision (historical-constructor compatibility lives only in the c2950dbbb fixture)."""
    from pokezero import own_moves
    species = own_moves.pressure_species(source)
    own_moves.OwnMoveHistory(simulator_revision=MECHANICS_REVISION, pressure_species=species)
    return lambda: own_moves.OwnMoveHistory(simulator_revision=MECHANICS_REVISION, pressure_species=species)


def make_own_moves_reader(new_history):
    def own_moves_reader(lines, request, maximum_pp):
        states = new_history().states(lines, request, maximum_pp=maximum_pp)
        return {s.ident: (s.moves, s.pp) for s in states}
    return own_moves_reader


def make_wire_reader(catalog, new_history):
    import numpy as np
    from gpu_engine.private_self_moves import parse_own_moves

    def wire_reader(lines, request, maximum_pp):
        history = new_history()
        parsed = parse_own_moves(request, owner_side=0, catalog=catalog, lines=list(lines), history=history)
        names = catalog.moves.names
        out = {}
        for i, row in enumerate(request['side']['pokemon']):
            identity = row['ident'].split(':', 1)[-1].strip().casefold()
            known = bool(np.asarray(parsed.pp_known)[i])
            ids = [int(m) for m in np.asarray(parsed.moves)[i] if int(m)]
            pps = [int(p) for m, p in zip(np.asarray(parsed.moves)[i], np.asarray(parsed.pp)[i]) if int(m)]
            out[identity] = ([names[m] for m in ids], tuple(pps) if known else None)
        return out
    return wire_reader


def real_catalog(source, mechanics_root: Path, set_root: Path, *, node: str | None = None):
    """The wire reader's move catalog, compiled fresh (never from the path-keyed dex cache) using the verified Node."""
    from gpu_engine import a2_source_census as C
    from gpu_engine import public_belief, public_moves
    from pokezero.dex import load_showdown_dex
    from pokezero.set_source import category_vocabulary
    node_path = node if node is not None else C.resolve_node()[1]
    dex = load_showdown_dex(mechanics_root, node=node_path)
    compiled = public_belief.compile_source(source)
    vocabulary = category_vocabulary(set_root, mechanics_root, dex=dex)
    moves = public_moves.compile_moves(compiled, dex, vocabulary, simulator_revision=MECHANICS_REVISION)
    return SimpleNamespace(moves=moves, device=SimpleNamespace(max_pp=moves.device.max_pp, move_binding=moves.device.binding))


# ------------------------------------------------------------------------------------------------ adapter equivalence
def compile_self_moves_catalog(source, mechanics_root: Path, set_root: Path, *, node: str | None = None):
    """The production encoder catalog with V2 self_moves on, compiled fresh (never from the path-keyed dex cache)
    using the verified Node."""
    from gpu_engine import a2_source_census as C
    from gpu_engine import public_belief, v4_encoder
    from pokezero.dex import load_showdown_dex
    from pokezero.recorded_mirror_roots import CHAMPION_CONTRACT
    from pokezero.set_source import category_vocabulary
    node_path = node if node is not None else C.resolve_node()[1]
    dex = load_showdown_dex(mechanics_root, node=node_path)
    vocabulary = category_vocabulary(set_root, mechanics_root, dex=dex)
    masks = dict(CHAMPION_CONTRACT['feature_masks'], self_moves=True)
    return v4_encoder.compile_encoder(public_belief.compile_source(source), dex, vocabulary, checkpoint_sha256='0' * 64,
                                      feature_masks=masks, simulator_revision=MECHANICS_REVISION)


def adapter_equivalence(units: Sequence[Unit], encoder_catalog, readers: Mapping[str, Callable], maximum_pp) -> dict:
    """For each unit (one per supported branch x context), every boundary: the full JaxRecordedAdapter's own-token
    columns (move count, PP fraction and PP validity per bucket, the move category per bucket) against the same columns
    computed from the guard's own-moves and wire reader outputs. Own token rows are 1..6 in request order."""
    import numpy as np
    from pokezero import showdown as S
    from pokezero.recorded_encoder_runner import JaxRecordedAdapter, literal_history
    pp_cols = [S.v4_numeric_index(S.NUMERIC_OPP_MOVE_PP_OFFSET + i) for i in range(4)]
    valid_cols = [S.v4_numeric_index(S.NUMERIC_OPP_MOVE_PP_VALID_OFFSET + i) for i in range(4)]
    count_col = S.v4_numeric_index(S.NUMERIC_REVEALED_MOVE_COUNT)
    cat_cols = [S.CATEGORY_BELIEF_MOVE_OFFSET + i for i in range(4)]
    moves_catalog = encoder_catalog.self_moves.moves
    tables = encoder_catalog.self_moves.device
    top = np.asarray(tables.max_pp)
    category = np.asarray(tables.category)
    rows_out, differences = [], []
    adapter = JaxRecordedAdapter(encoder_catalog, owner_side=0)    # one adapter (one compile); a fresh stream per unit
    for n, unit in enumerate(units, 1):
      try:
        adapter.reset(stream_id=n, battle_id=f'source-guard-equivalence-{n}')
        if unit.raw_lines is None:
            raise ValueError('the recording carries no raw owner channel (raw_lines): the production wire is fed the '
                             'channel exactly as emitted, never the filtered view')
        raw_requests = ([b['raw_line'] for b in unit.boundaries] if all(b.get('raw_line') is not None for b in unit.boundaries)
                        else [i for i, x in enumerate(unit.raw_lines) if x.startswith('|request|')])
        if len(raw_requests) != len(unit.boundaries):
            raise ValueError(f'raw channel has {len(raw_requests)} requests for {len(unit.boundaries)} boundaries')
        fed = 0
        for index, boundary in enumerate(unit.boundaries):
            line = boundary['line']
            raw_line = raw_requests[index]
            delta = tuple(x for x in unit.raw_lines[fed:raw_line] if not x.startswith('|request|'))
            if delta:
                adapter.feed(delta)
            fed = raw_line + 1
            if boundary['request'].get('wait'):
                continue        # a WAIT request asks for no decision: production encodes no observation for it
            with literal_history(adapter, list(unit.lines[:line + 1])):
                out = adapter.encode(boundary['request'], owner_side=0)
            numeric, categorical = np.asarray(out['numeric_features']), np.asarray(out['categorical_ids'])
            for reader_name, reader in readers.items():
                states = reader(tuple(unit.lines[:line + 1]), boundary['request'], maximum_pp)
                for i, row in enumerate(boundary['request']['side']['pokemon']):
                    ident = row['ident'].split(':', 1)[-1].strip().casefold()
                    moves, pps = states.get(ident, ([], None))
                    order = sorted(range(len(moves)), key=lambda k: moves_catalog.move_id(moves[k]))
                    want_pp, want_valid, want_cat = [0.0] * 4, [0.0] * 4, [0] * 4
                    for bucket, k in enumerate(order):
                        mid = moves_catalog.move_id(moves[k])
                        want_cat[bucket] = int(category[mid])
                        if pps is not None:
                            want_valid[bucket] = 1.0
                            want_pp[bucket] = float(np.float32(min(1.0, max(0, pps[k]) / max(int(top[mid]), 1))))
                    got_pp = [float(x) for x in numeric[1 + i, pp_cols]]
                    got_valid = [float(x) for x in numeric[1 + i, valid_cols]]
                    got_cat = [int(x) for x in categorical[1 + i, cat_cols]]
                    got_count = float(numeric[1 + i, count_col])
                    record = {'unit': f'{unit.branch}/{unit.context}/{unit.variant}', 'boundary': index, 'reader': reader_name,
                              'member': ident, 'pp': got_pp, 'valid': got_valid, 'category': got_cat, 'count': got_count}
                    rows_out.append(record)
                    if (not np.allclose(got_pp, want_pp, atol=0, rtol=0) or got_valid != want_valid or got_cat != want_cat
                            or got_count != float(len(moves))):
                        differences.append(dict(record, expected={'pp': want_pp, 'valid': want_valid, 'category': want_cat,
                                                                  'count': float(len(moves))}))
      except Exception as error:   # noqa: BLE001 - the adapter refusing a recorded unit is a difference, by name
        cause = error.__cause__ or error.__context__
        differences.append({'unit': f'{unit.branch}/{unit.context}/{unit.variant}', 'adapter_error':
                            f'{type(error).__name__}: {error}',
                            'cause': None if cause is None else f'{type(cause).__name__}: {cause}'})
    return {'units': len(units), 'rows': len(rows_out), 'differences': differences[:100], 'difference_count': len(differences),
            'sha256': _sha(rows_out)}


# ------------------------------------------------------------------------------------------------ evaluation
def observe(unit: Unit, readers: Mapping[str, Callable], maximum_pp) -> tuple[list, list, list]:
    """(observed keys with duplicates, value mismatches, reader errors) for one unit. A reader that raises is an
    ERROR (REFUSE_READER_ERROR, with its exception), never a mechanics mismatch."""
    observed, mismatches, errors = [], [], []
    for reader_name, reader in readers.items():
        for index, boundary in enumerate(unit.boundaries):
            prefix = tuple(unit.lines[:boundary['line'] + 1])
            try:
                states = reader(prefix, boundary['request'], maximum_pp)
                if not isinstance(states, Mapping):
                    raise TypeError(f'reader returned {type(states).__name__}, not a mapping of identities')
            except Exception as error:   # noqa: BLE001
                errors.append({'reader': reader_name, 'boundary': index, 'type': type(error).__name__, 'message': str(error)[:300]})
                continue
            for nick, truth in boundary['truth'].items():
                state = states.get(nick.casefold())
                if state is None:
                    continue
                moves, pps = state
                labels = [_key(_id(m)) for m in moves]
                truth_by_key = {_key(m): v for m, v in truth.items()}
                for slot, label in enumerate(labels):
                    observed.append((unit.variant, unit.branch, unit.context, index, reader_name, nick, slot))
                    want = truth_by_key.get(label)
                    got = None if pps is None else pps[slot]
                    if want is None or got != want[0]:
                        mismatches.append({'reader': reader_name, 'boundary': index, 'member': nick, 'slot': slot,
                                           'move': label, 'expected': None if want is None else want[0], 'observed': got})
    return observed, mismatches, errors


def compare_keys(expected: set, observed: list) -> list:
    counts = Counter(observed)
    refusals = []
    if expected - set(counts):
        refusals.append('REFUSE_KEYSET_MISSING')
    if set(counts) - expected:
        refusals.append('REFUSE_KEYSET_EXTRA')
    if any(n > 1 for n in counts.values()):
        refusals.append('REFUSE_KEYSET_DUPLICATE')
    return refusals


# ------------------------------------------------------------------------------------------------ binding
def _file_sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def imported_modules() -> dict:
    out = {}
    for name, module in sorted(sys.modules.items()):
        if not (name.split('.')[0] in ('pokezero', 'gpu_engine')):
            continue
        origin = getattr(getattr(module, '__spec__', None), 'origin', None) or getattr(module, '__file__', None)
        if origin and Path(origin).is_file():
            out[name] = {'origin': str(Path(origin).resolve()), 'sha256': _file_sha(Path(origin))}
    return out


def frozen_files() -> dict:
    root = HERE.parent
    out = {}
    for rel in FROZEN:
        path = root / rel
        out[rel] = _file_sha(path) if path.is_file() else None
    return out


def head() -> str | None:
    try:
        result = subprocess.run(['git', '-C', str(HERE), 'rev-parse', 'HEAD'], capture_output=True, text=True, timeout=20)
        value = result.stdout.strip()
        return value if result.returncode == 0 and re.fullmatch(r'[0-9a-f]{40}', value) else None
    except (OSError, subprocess.SubprocessError):
        return None


# ------------------------------------------------------------------------------------------------ the evaluation core
def evaluate(census: Mapping, allowlist: Mapping, impossible: Mapping, templates: Mapping, readers: Mapping[str, Callable],
             *, drift: Callable[[Mapping], None] | None, effects_name: Callable, maximum_pp: Callable,
             branches=None, results_path: Path | None = None, registration=False) -> dict:
    """Stages 2-8 over an already built census. ``drift(template)`` raises on drift (None only in the diagnostic
    harness, which stamps qualifying: false)."""
    from gpu_engine import a2_source_guard_branches as B
    table = B if branches is None else branches
    refusals = []
    branch_names = {b.name for b in table.BRANCHES}
    allow_refusals, findings, by_token = allowlist_verdicts(census, allowlist, branch_names)
    refusals += allow_refusals
    rows = {B.row_id(r): r for r in census['rows']}
    fillers = {b.name: table.fillers(b, census) for b in table.BRANCHES}
    gaps = coverage_gaps(census, by_token, fillers)
    if gaps:
        refusals.append('REFUSE_UNCOVERED_TOKEN')
    uniform_refusals, uniformity = species_uniformity(census)
    refusals += uniform_refusals
    absence = table.absence_findings(census) if hasattr(table, 'absence_findings') else {}
    for name in absence:
        refusals.append(f'REFUSE_ABSENT_BRANCH_REACHABLE_{name.replace("/", "_")}')
    registration_detail = None
    if registration is not False and hasattr(table, 'absent_inventory'):
        reg_refusals, registration_detail = registration_check(census, registration, table)
        refusals += reg_refusals
    combos, drift_receipts, usable = [], {}, {}
    for branch in table.BRANCHES:
        needed = table.required(branch, census) if hasattr(table, 'required') else (bool(fillers[branch.name]) or not branch.varying)
        for context in branch.contexts:
            name = table.template_name(branch, context)
            combo = {'branch': branch.name, 'context': context, 'template': name, 'status': 'absent', 'refusals': [],
                     'evidence': {'assignments': len(fillers[branch.name]) if branch.varying else 1}, 'check': None}
            combos.append(combo)
            if not needed:
                continue
            template = templates.get(name)
            if template is None:
                combo['refusals'].append('REFUSE_TEMPLATE_MISSING')
                continue
            try:
                receipt = drift(template) if drift is not None else None
                drift_receipts[name] = {'template_sha256': _sha(template), 'drift': receipt}
            except Exception as error:   # noqa: BLE001 - the recorder raises TemplateDrift; anything else also refuses
                combo['refusals'].append('REFUSE_TEMPLATE_DRIFT')
                combo['check'] = {'drift': f'{type(error).__name__}: {error}'}
                continue
            illegal = illegal_roles(template, census)
            if illegal:
                combo['refusals'].append('REFUSE_TEMPLATE_ROLE_ILLEGAL')
                combo['check'] = {'illegal_roles': illegal}
                continue
            try:
                reproduce_example(template, census, effects_name)
            except ExpansionDrift as error:
                combo['refusals'].append('REFUSE_EXPANSION_DRIFT')
                combo['check'] = {'expansion': str(error)}
                continue
            usable[name] = template
    expected = table.expected_keys(census, usable, table.BRANCHES)
    removed = set()
    observed, mismatches_by, representatives = [], {}, {}
    results = [] if results_path is not None else None
    for branch in table.BRANCHES:
        for context in branch.contexts:
            name = table.template_name(branch, context)
            template = usable.get(name)
            if template is None:
                continue
            combo = next(c for c in combos if c['template'] == name)
            failed = 0
            for assignment in fillers[branch.name] if branch.varying else [()]:
                variant = table.variant_key(assignment)
                assigned = [rows[rid] for _, rid, _ in assignment]
                hit = next((n for n in impossible['by_name'] if IMPOSSIBLE_PREDICATES[n](branch.name, assigned, census)), None)
                if hit is not None:
                    removed |= {k for k in expected if k[0] == variant and k[1] == branch.name and k[2] == context}
                    continue
                try:
                    unit = expand(template, assignment, rows, census, effects_name)
                except ExpansionDrift as error:
                    combo['refusals'].append('REFUSE_EXPANSION_DRIFT')
                    combo['check'] = {'expansion': str(error), 'variant': variant}
                    continue
                except Exception as error:   # noqa: BLE001 - a defect in expansion is its own refusal, never a mechanics one
                    combo['refusals'].append('REFUSE_EXPANSION_ERROR')
                    combo['check'] = {'expansion_error': f'{type(error).__name__}: {error}', 'variant': variant}
                    continue
                unit.variant, unit.branch, unit.context = variant, branch.name, context
                representatives.setdefault(name, unit)
                keys, bad, errors = observe(unit, readers, maximum_pp)
                observed += keys
                if errors:
                    if 'REFUSE_READER_ERROR' not in combo['refusals']:
                        combo['refusals'].append('REFUSE_READER_ERROR')
                    combo.setdefault('reader_errors', []).extend(errors[:5])
                if bad:
                    failed += 1
                    if combo['check'] is None:
                        combo['check'] = {'variant': variant, 'mismatches': bad[:20], 'suffix_sha256': _sha('\n'.join(unit.lines))}
                if results is not None:
                    results.append({'branch': branch.name, 'context': context, 'variant': variant,
                                    'suffix_sha256': _sha('\n'.join(unit.lines)), 'keys': len(keys), 'mismatches': bad,
                                    'errors': errors})
            if failed:
                combo['refusals'].append(f'REFUSE_READER_MISMATCH_{branch.name}')
            combo['evidence']['failed_units'] = failed
    expected -= removed
    key_refusals = compare_keys(expected, observed)
    refusals += key_refusals
    for combo in combos:
        combo['refusals'] = sorted(set(combo['refusals']))
        if combo['refusals']:
            combo['status'] = 'refused'
        elif combo['template'] in usable:
            combo['status'] = 'supported'
        refusals += combo['refusals']
    observed_set = set(observed)
    document = {'combinations': combos, 'allowlist_findings': findings, 'coverage_gaps': gaps[:200],
                'absence_findings': absence, 'registration': registration_detail, 'species_uniformity': uniformity,
                'keys': {'expected': len(expected), 'observed': len(observed), 'missing': sorted(expected - observed_set)[:50],
                         'extra': sorted(observed_set - expected)[:50],
                         'duplicates': [k for k, n in Counter(observed).items() if n > 1][:50],
                         'expected_sha256': _sha(sorted(expected)), 'observed_sha256': _sha(sorted(observed_set))},
                'readers_exercised': sorted({k[4] for k in observed_set}), 'drift_receipts': drift_receipts,
                'impossible_removed': len(removed), 'refusals': sorted(set(refusals))}
    if set(document['readers_exercised']) != set(READERS):
        document['refusals'] = sorted(set(document['refusals']) | {'REFUSE_READER_COVERAGE'})
    document['representatives'] = {name: unit for name, unit in representatives.items()
                                   if next(c for c in combos if c['template'] == name)['status'] == 'supported'}
    if results is not None:
        results_path.write_text(''.join(json.dumps(r, sort_keys=True) + '\n' for r in results))
        document['results_sha256'] = _file_sha(results_path)
    return document


def run_prerequisites(harness, source=None, *, mechanics_root: Path | str | None = None) -> dict:
    """The mutation suite and the three historical negatives, loaded by path and run against the frozen checker."""
    if not PREREQUISITES.is_file():
        return {'status': 'missing', 'path': str(PREREQUISITES)}
    spec = importlib.util.spec_from_file_location('a2_guard_prerequisites', PREREQUISITES)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if not hasattr(module, 'run_prerequisites'):
        return {'status': 'missing', 'why': 'no run_prerequisites(harness) in the suite'}
    result = module.run_prerequisites(harness, source=source, mechanics_root=mechanics_root)
    return {'status': 'passed' if result.get('passed') else 'failed', 'result': result}


# ------------------------------------------------------------------------------------------------ the qualifying run
def main(argv: Sequence[str] | None = None) -> int:
    """The qualifying entry point: the re-simulation evaluation (gpu_engine.a2_source_guard_run)."""
    from gpu_engine import a2_source_guard_run as R
    return R.main(argv)


if __name__ == '__main__':
    sys.exit(main())
