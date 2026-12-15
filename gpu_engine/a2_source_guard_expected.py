"""Independent pre-execution derivation of expected A2 source-guard obligations.

Derives every expected (branch, context, assignment) obligation, registered impossibility removal
(with exact affected row identities and proof), and absent branch/effect justification purely from
the bound census, registration, and declarative branch specification (``a2_source_guard_branch_spec.json``).

Standard library and ``json`` only: imports nothing from ``a2_source_guard``,
``a2_source_guard_branches``, ``a2_source_guard_scripts``, or any reader.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

SCHEMA = 'pokezero.a2.source_guard_expected.v1'
SPEC_SCHEMA = 'pokezero.a2.source_guard_branch_spec.v1'
DEFAULT_SPEC_PATH = Path(__file__).resolve().parent / 'a2_source_guard_branch_spec.json'
DEFAULT_READERS = ('own_moves', 'wire')
UNREACHED_BOUNDARY_INDEX = -1
UNREACHED_MEMBER_MARKER = '__UNREACHED_BOUNDARY__'

_NON_ALNUM_RE = re.compile(r'[^a-z0-9]')
_RETURN_POWER_RE = re.compile(r'^return\d+$')
_FRUSTRATION_POWER_RE = re.compile(r'^frustration\d+$')


def load_branch_spec(path: Path = DEFAULT_SPEC_PATH) -> dict:
    """Load and validate the frozen declarative branch specification."""
    spec = json.loads(Path(path).read_text())
    if spec.get('schema') != SPEC_SCHEMA:
        raise ValueError(f'unexpected branch spec schema: {spec.get("schema")!r}')
    return spec


def canonical_real_move_id(move: Any) -> str:
    """Normalize a real move identity for canonical roster comparisons.

    - Preserves typed Hidden Power ids distinctly (e.g. ``hiddenpowerfire`` != ``hiddenpowerice``).
    - Removes resolved power suffixes from Return and Frustration (e.g. ``return102`` -> ``return``).
    """
    token = _NON_ALNUM_RE.sub('', str(move or '').lower())
    if _RETURN_POWER_RE.match(token):
        return 'return'
    if _FRUSTRATION_POWER_RE.match(token):
        return 'frustration'
    return token


def _assignment_sort_key(assignment: Sequence[tuple]) -> tuple:
    return tuple((role, vid, '' if move is None else move, move is not None) for role, vid, move in assignment)


def _obligation_sort_key(item: tuple) -> tuple:
    branch, context, assignment = item
    return (branch, context, _assignment_sort_key(assignment))


def _obligation_key_sort_key(key: tuple) -> tuple:
    assignment, branch, context, boundary, reader, member, real_move_id = key
    return (_assignment_sort_key(assignment), branch, context, boundary, reader, member, real_move_id)


def _sha256_json(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


# ------------------------------------------------------------------------------------------------ signature inspection
def _move_signature(census: Mapping, move: str) -> Mapping:
    moves = (census.get('tokens') or {}).get('moves') or {}
    entry = moves.get(move) or moves.get(canonical_real_move_id(move)) or {}
    return entry.get('signature') or {}


def _pressure_class(signature: Mapping, foe_pressure_targets: frozenset[str]) -> str:
    """Derive pressure target class strictly from raw signature facts (never from signature['classes'])."""
    facts = signature.get('facts') or {}
    flags = facts.get('flags') or {}
    target = facts.get('target')
    if flags.get('mustpressure'):
        return 'mustpressure'
    if target == 'foeSide':
        return 'none(foeSide)'
    if target in foe_pressure_targets:
        return 'target'
    if target is not None:
        return f'none({target})'
    return 'none(None)'


def _signature_classes(signature: Mapping, foe_pressure_targets: frozenset[str]) -> set[str]:
    """Derive semantic classes strictly from raw frozen signature facts, handlers, calls, and dependencies.

    Never reads or seeds from production-computed ``signature['classes']``.
    """
    facts = signature.get('facts') or {}
    flags = facts.get('flags') or {}
    calls = set(signature.get('calls') or ())
    handlers = set(signature.get('handlers') or ())
    direct_deps = signature.get('direct_dependencies') or {}
    out: set[str] = set()
    out.add(f'pressure:{_pressure_class(signature, foe_pressure_targets)}')
    if 'nonGhostTarget' in facts or ('onModifyMove' in handlers and 'retarget' in calls):
        out.add('target:dynamic')
    if flags.get('charge'):
        out.add('request:charge')
    self_data = facts.get('self')
    self_vol = self_data.get('volatileStatus') if isinstance(self_data, Mapping) else None
    if self_vol == 'mustrecharge':
        out.add('request:recharge')
    applied = {facts.get('volatileStatus'), self_vol}
    lockers = 'condition.onLockMove' in handlers or any(
        'onLockMove' in (names or ())
        for dep, names in direct_deps.items()
        if dep.startswith('condition:') and dep.split(':', 1)[1] in applied
    )
    if lockers and not flags.get('charge') and self_vol != 'mustrecharge':
        out.add('request:locked')
    if facts.get('forceSwitch'):
        out.add('exit:force')
    if facts.get('selfSwitch'):
        out.add('exit:self')
    if 'drag' in calls and not facts.get('forceSwitch'):
        out.add('exit:handler')
    if 'use_move' in calls:
        out.add('caller:useMove')
    if calls & {'deduct_pp', 'pp_slot', 'deduct_pp_event'}:
        out.add('pp:handler')
    if calls & {'set_ability', 'skill_swap', 'transform'}:
        out.add('ability:transfer')
    if 'slot_copy' in calls:
        out.add('slots:copy')
    if facts.get('selfdestruct') or 'faint' in calls:
        out.add('interrupt:faint')
    if facts.get('recoil') or facts.get('hasCrashDamage'):
        out.add('interrupt:recoil')
    if 'random_move' in calls and 'use_move' in calls:
        out.add('caller:random')
    if signature.get('unresolved'):
        out.add('unresolved')
    if signature.get('dynamic_calls'):
        out.add('dynamic_calls')
    return out


def _is_foe_paid(row: Mapping, move: str, signature: Mapping, foe_pressure_targets: frozenset[str]) -> bool:
    classes = _signature_classes(signature, foe_pressure_targets)
    if 'target:dynamic' in classes:
        return move == 'curse' and 'Ghost' in (row.get('types') or ())
    return _pressure_class(signature, foe_pressure_targets) in ('target', 'mustpressure')


# ------------------------------------------------------------------------------------------------ declarative matchers
def _match_slot_rule(row: Mapping, move: str, rule: Mapping, census: Mapping,
                     foe_pressure_targets: frozenset[str]) -> bool:
    canonical = canonical_real_move_id(move)
    signature = _move_signature(census, move)
    facts = signature.get('facts') or {}
    flags = facts.get('flags') or {}
    classes = _signature_classes(signature, foe_pressure_targets)
    if 'moves_any' in rule and canonical not in rule['moves_any']:
        return False
    if 'moves_none' in rule and canonical in rule['moves_none']:
        return False
    if 'move_prefixes_any' in rule and not any(canonical.startswith(p) for p in rule['move_prefixes_any']):
        return False
    if 'move_prefixes_none' in rule and any(canonical.startswith(p) for p in rule['move_prefixes_none']):
        return False
    if 'pressure_class' in rule and _pressure_class(signature, foe_pressure_targets) != rule['pressure_class']:
        return False
    if 'flags_all' in rule and not all(bool(flags.get(f)) for f in rule['flags_all']):
        return False
    if 'flags_none' in rule and any(bool(flags.get(f)) for f in rule['flags_none']):
        return False
    if 'classes_all' in rule and not (set(rule['classes_all']) <= classes):
        return False
    if 'classes_none' in rule and bool(set(rule['classes_none']) & classes):
        return False
    if 'foe_paid' in rule and _is_foe_paid(row, canonical, signature, foe_pressure_targets) != bool(rule['foe_paid']):
        return False
    return True


def _match_row_predicate(row: Mapping, predicate: Mapping, census: Mapping, spec: Mapping,
                         foe_pressure_targets: frozenset[str]) -> bool:
    if 'any_of' in predicate:
        if not any(_match_row_predicate(row, sub, census, spec, foe_pressure_targets) for sub in predicate['any_of']):
            return False
    if 'all_of' in predicate:
        if not all(_match_row_predicate(row, sub, census, spec, foe_pressure_targets) for sub in predicate['all_of']):
            return False
    ability = row.get('ability')
    if 'ability' in predicate and ability != predicate['ability']:
        return False
    if 'ability_not' in predicate and ability == predicate['ability_not']:
        return False
    moves = [canonical_real_move_id(m) for m in (row.get('moves') or ())]
    move_set = set(moves)
    if 'moves_any' in predicate and not (move_set & set(predicate['moves_any'])):
        return False
    if 'moves_all' in predicate and not (set(predicate['moves_all']) <= move_set):
        return False
    if 'moves_none' in predicate and bool(move_set & set(predicate['moves_none'])):
        return False
    if 'moves_prefix_any' in predicate:
        prefixes = tuple(predicate['moves_prefix_any'])
        if not any(m.startswith(prefixes) for m in moves):
            return False
    types = set(row.get('types') or ())
    if 'types_any' in predicate and not (types & set(predicate['types_any'])):
        return False
    if 'types_none' in predicate and bool(types & set(predicate['types_none'])):
        return False
    if 'has_move_matching' in predicate:
        slot_rule = spec['slot_rules'][predicate['has_move_matching']]
        if not any(_match_slot_rule(row, raw_move, slot_rule, census, foe_pressure_targets)
                   for raw_move in (row.get('moves') or ())):
            return False
    return True


# ------------------------------------------------------------------------------------------------ absence evidence
def _token_rows(census: Mapping, group: str, token: str) -> int:
    return int((((census.get('tokens') or {}).get(group) or {}).get(token) or {}).get('rows', 0))


def _count_rows(rows: Sequence[Mapping], predicate) -> int:
    return sum(1 for row in rows if predicate(row))


def _row_moves(row: Mapping) -> set[str]:
    return {canonical_real_move_id(m) for m in (row.get('moves') or ())}


def _reachable_moves(rows: Sequence[Mapping]) -> set[str]:
    return {m for row in rows for m in _row_moves(row)}


def _other_ability_transfer_moves(census: Mapping, spec: Mapping,
                                  foe_pressure_targets: frozenset[str]) -> list[str]:
    """Every generated move other than Transform that transfers or sets abilities (named or by signature)."""
    named = set(spec.get('transfer_moves') or ())
    found = set()
    for move, entry in ((census.get('tokens') or {}).get('moves') or {}).items():
        if not entry.get('rows'):
            continue
        canonical = canonical_real_move_id(move)
        if canonical == 'transform':
            continue
        if canonical in named:
            found.add(canonical)
            continue
        sig = entry.get('signature') or {}
        classes = _signature_classes(sig, foe_pressure_targets)
        calls = set(sig.get('calls') or ())
        if 'ability:transfer' in classes or bool(calls & {'set_ability', 'skill_swap'}):
            found.add(canonical)
    # Also scan rows directly so synthetic censuses without complete token tables cannot hide a named transfer move.
    for row in census.get('rows') or ():
        for move in _row_moves(row):
            if move in named:
                found.add(move)
    return sorted(found)


def _caller_hits(census: Mapping, rows: Sequence[Mapping], callers: Sequence[str]) -> list[str]:
    row_moves = _reachable_moves(rows)
    hits = []
    for caller in callers:
        if _token_rows(census, 'moves', caller) > 0 or caller in row_moves:
            hits.append(caller)
    return sorted(hits)


def _matches_block(mapping: Mapping, block: Mapping) -> bool:
    field = block['field']
    if field not in mapping:
        return False
    value = mapping[field]
    if block.get('truthy'):
        return bool(value)
    return value == block.get('value')


def _evaluate_primary_blocked(census: Mapping, rows: Sequence[Mapping], spec: Mapping,
                              rule: Mapping) -> tuple[dict, list[str]]:
    ability = rule['ability']
    block = rule['primary_block']
    fallback_moves = set(rule.get('fallback_moves') or ())
    reach = _reachable_moves(rows)
    inventory = census.get('inventory')
    if inventory is not None:
        primary_hits = sorted(
            m for m in reach
            if _matches_block((inventory.get(m) or {}).get('primary') or {}, block)
        )
        secondary_hits = sorted(
            m for m in reach
            if any(_matches_block(sec or {}, block) for sec in (inventory.get(m) or {}).get('secondaries') or ())
        )
    else:
        primary_hits = sorted(reach & fallback_moves)
        secondary_hits = []
    ability_rows = max(
        _token_rows(census, 'abilities', ability),
        _count_rows(rows, lambda r: r.get('ability') == ability),
    )
    primary_row_count = _count_rows(rows, lambda r: bool(_row_moves(r) & set(primary_hits)))
    callers = list(spec.get('random_callers') or ()) + list(spec.get('extra_move_callers') or ())
    caller_hits = _caller_hits(census, rows, callers)
    caller_row_count = _count_rows(rows, lambda r: bool(_row_moves(r) & set(caller_hits)))
    routes = []
    if primary_hits:
        routes.append(f'primary-blocked move generated for {ability}: {primary_hits}')
    for caller in caller_hits:
        routes.append(f'{caller} can reach a move blocked by {ability}')
    evidence = {
        'fillers': 0,
        'ability_rows': ability_rows,
        'blocked_primary_moves': primary_hits,
        'blocked_primary_rows': primary_row_count,
        'blocked_secondary_only': secondary_hits,
        'random_caller_rows': caller_row_count,
    }
    return evidence, routes


def _evaluate_absence_closure(name: str, closure_spec: Mapping, census: Mapping,
                              rows: Sequence[Mapping], spec: Mapping,
                              foe_pressure_targets: frozenset[str]) -> tuple[dict, list[str]]:
    kind = closure_spec['kind']
    random_callers = list(spec.get('random_callers') or ())
    caller_hits = _caller_hits(census, rows, random_callers)
    caller_rows = _count_rows(rows, lambda r: bool(_row_moves(r) & set(caller_hits)))
    other_transfers = _other_ability_transfer_moves(census, spec, foe_pressure_targets)
    other_transfer_rows = _count_rows(rows, lambda r: bool(_row_moves(r) & set(other_transfers)))

    if kind == 'primary_blocked_ability':
        return _evaluate_primary_blocked(census, rows, spec, closure_spec)

    if kind == 'foeside_without_mustpressure':
        reach = _reachable_moves(rows)
        inventory = census.get('inventory')
        foe_side_moves = []
        without_mp = []
        if inventory is not None:
            for m in sorted(reach):
                inv = inventory.get(m) or {}
                if inv.get('target') == 'foeSide':
                    has_mp = 'mustpressure' in (inv.get('flags') or ())
                    foe_side_moves.append([m, has_mp])
                    if not has_mp:
                        without_mp.append(m)
        else:
            for m in sorted(reach):
                sig = _move_signature(census, m)
                pcls = _pressure_class(sig, foe_pressure_targets)
                if pcls == 'mustpressure':
                    foe_side_moves.append([m, True])
                elif pcls == 'none(foeSide)':
                    foe_side_moves.append([m, False])
                    without_mp.append(m)
        without_rows = _count_rows(rows, lambda r: bool(_row_moves(r) & set(without_mp)))
        routes = [f'foeSide move without mustpressure generated: {without_mp}'] if without_mp else []
        evidence = {
            'fillers': 0,
            'foe_side_moves': foe_side_moves,
            'foe_side_without_mustpressure': without_mp,
            'foe_side_without_mustpressure_rows': without_rows,
        }
        return evidence, routes

    if kind == 'curse_ghost':
        conv = set(closure_spec.get('conversion_moves') or ('conversion', 'conversion2'))
        curse_rows = _count_rows(rows, lambda r: 'curse' in _row_moves(r))
        ghost_rows = _count_rows(rows, lambda r: 'Ghost' in (r.get('types') or ()))
        ghost_with_curse = _count_rows(rows, lambda r: 'Ghost' in (r.get('types') or ()) and 'curse' in _row_moves(r))
        cc_rows = _count_rows(rows, lambda r: r.get('ability') == 'colorchange')
        cc_with_curse = _count_rows(rows, lambda r: r.get('ability') == 'colorchange' and 'curse' in _row_moves(r))
        trace_rows = _count_rows(rows, lambda r: r.get('ability') == 'trace')
        trace_with_curse = _count_rows(rows, lambda r: r.get('ability') == 'trace' and 'curse' in _row_moves(r))
        conv_rows = _count_rows(rows, lambda r: bool(_row_moves(r) & conv))
        conv_with_curse = _count_rows(rows, lambda r: 'curse' in _row_moves(r) and bool(_row_moves(r) & conv))
        transform_rows = _count_rows(rows, lambda r: 'transform' in _row_moves(r))
        routes = []
        if ghost_with_curse:
            routes.append(f'native Ghost with Curse ({ghost_with_curse} rows)')
        if cc_with_curse:
            routes.append(f'Color Change carrier with Curse ({cc_with_curse} rows)')
        if trace_with_curse and cc_rows:
            routes.append(f'Trace carrier with Curse ({trace_with_curse} rows) can copy Color Change ({cc_rows} rows) and turn Ghost')
        if conv_with_curse:
            routes.append(f'Conversion carrier with Curse ({conv_with_curse} rows)')
        if other_transfers and cc_rows and curse_rows:
            routes.append(f'ability-transfer move {other_transfers} can place Color Change on a Curse carrier')
        for caller in caller_hits:
            routes.append(f'{caller} can call Curse')
        evidence = {
            'fillers': 0,
            'curse_rows': curse_rows,
            'ghost_rows': ghost_rows,
            'ghost_with_curse': ghost_with_curse,
            'colorchange_rows': cc_rows,
            'colorchange_with_curse': cc_with_curse,
            'trace_rows': trace_rows,
            'trace_with_curse': trace_with_curse,
            'conversion_rows': conv_rows,
            'conversion_with_curse': conv_with_curse,
            'transform_rows': transform_rows,
            'other_transfer_moves': other_transfers,
            'other_transfer_move_rows': other_transfer_rows,
            'random_caller_rows': caller_rows,
        }
        return evidence, routes

    if kind == 'acquired_pressure_loss_transform':
        pressure_rows = _count_rows(rows, lambda r: r.get('ability') == 'pressure')
        transform_rows = _count_rows(rows, lambda r: 'transform' in _row_moves(r))
        pressure_with_transform = _count_rows(rows, lambda r: r.get('ability') == 'pressure' and 'transform' in _row_moves(r))
        trace_rows = _count_rows(rows, lambda r: r.get('ability') == 'trace')
        trace_with_transform = _count_rows(rows, lambda r: r.get('ability') == 'trace' and 'transform' in _row_moves(r))
        pressure_with_transfer = _count_rows(rows, lambda r: r.get('ability') == 'pressure' and bool(_row_moves(r) & set(other_transfers)))
        routes = []
        if pressure_with_transform:
            routes.append(f'Pressure holder with Transform ({pressure_with_transform} rows)')
        if trace_with_transform and pressure_rows:
            routes.append(f'Trace carrier with Transform ({trace_with_transform} rows) can acquire Pressure ({pressure_rows} rows) and Transform away')
        if pressure_with_transfer:
            routes.append(f'Pressure holder with ability-transfer move ({pressure_with_transfer} rows)')
        elif other_transfers and pressure_rows:
            routes.append(f'ability-transfer move {other_transfers} can remove or reassign Pressure')
        for caller in caller_hits:
            routes.append(f'{caller} can call Transform or an ability-transfer move')
        evidence = {
            'fillers': 0,
            'pressure_rows': pressure_rows,
            'transform_rows': transform_rows,
            'pressure_with_transform': pressure_with_transform,
            'trace_rows': trace_rows,
            'trace_with_transform': trace_with_transform,
            'pressure_with_transfer': pressure_with_transfer,
            'other_transfer_moves': other_transfers,
            'other_transfer_move_rows': other_transfer_rows,
            'random_caller_rows': caller_rows,
        }
        return evidence, routes

    if kind == 'acquired_pressure_forced_exit':
        phazing = set(closure_spec.get('phazing_moves') or ('roar', 'whirlwind'))
        pressure_rows = _count_rows(rows, lambda r: r.get('ability') == 'pressure')
        transform_rows = _count_rows(rows, lambda r: 'transform' in _row_moves(r))
        phazing_rows = _count_rows(rows, lambda r: bool(_row_moves(r) & phazing))
        pressure_with_phazing = _count_rows(rows, lambda r: r.get('ability') == 'pressure' and bool(_row_moves(r) & phazing))
        trace_rows = _count_rows(rows, lambda r: r.get('ability') == 'trace')
        trace_with_phazing = _count_rows(rows, lambda r: r.get('ability') == 'trace' and bool(_row_moves(r) & phazing))
        routes = []
        if transform_rows and pressure_with_phazing:
            routes.append(f'Transform ({transform_rows} rows) copies Pressure holder with phazing ({pressure_with_phazing} rows)')
        if trace_with_phazing and pressure_rows:
            routes.append(f'Trace carrier with phazing ({trace_with_phazing} rows) acquires Pressure ({pressure_rows} rows)')
        if other_transfers and pressure_rows and phazing_rows:
            routes.append(f'ability-transfer move {other_transfers} can place Pressure on a phazer')
        for caller in caller_hits:
            routes.append(f'{caller} can call a phazing or ability-transfer move')
        evidence = {
            'fillers': 0,
            'pressure_rows': pressure_rows,
            'transform_rows': transform_rows,
            'phazing_rows': phazing_rows,
            'pressure_with_phazing': pressure_with_phazing,
            'trace_rows': trace_rows,
            'trace_with_phazing': trace_with_phazing,
            'other_transfer_moves': other_transfers,
            'other_transfer_move_rows': other_transfer_rows,
            'random_caller_rows': caller_rows,
        }
        return evidence, routes

    if kind == 'attract_source_baton_pass':
        cc_rows = _count_rows(rows, lambda r: r.get('ability') == 'cutecharm')
        trace_rows = _count_rows(rows, lambda r: r.get('ability') == 'trace')
        bp_rows = _count_rows(rows, lambda r: 'batonpass' in _row_moves(r))
        cc_with_bp = _count_rows(rows, lambda r: r.get('ability') == 'cutecharm' and 'batonpass' in _row_moves(r))
        trace_with_bp = _count_rows(rows, lambda r: r.get('ability') == 'trace' and 'batonpass' in _row_moves(r))
        attract_rows = max(_token_rows(census, 'moves', 'attract'), _count_rows(rows, lambda r: 'attract' in _row_moves(r)))
        routes = []
        if cc_with_bp:
            routes.append(f'Cute Charm holder carries Baton Pass ({cc_with_bp} rows)')
        if trace_with_bp and cc_rows:
            routes.append(f'Trace holder carries Baton Pass ({trace_with_bp} rows) and can copy Cute Charm ({cc_rows} rows)')
        if attract_rows:
            routes.append(f'Attract is generated ({attract_rows} rows)')
        if other_transfers and cc_rows and bp_rows:
            routes.append(f'ability-transfer move {other_transfers} can place Cute Charm ({cc_rows} rows) onto a Baton Pass holder ({bp_rows} rows)')
        for caller in caller_hits:
            routes.append(f'{caller} can call Baton Pass or Attract')
        evidence = {
            'cutecharm_rows': cc_rows,
            'trace_rows': trace_rows,
            'batonpass_rows': bp_rows,
            'cutecharm_with_batonpass': cc_with_bp,
            'trace_with_batonpass': trace_with_bp,
            'attract_rows': attract_rows,
            'other_transfer_moves': other_transfers,
            'other_transfer_move_rows': other_transfer_rows,
            'random_caller_rows': caller_rows,
        }
        return evidence, routes

    if kind == 'direct_move':
        move = closure_spec['move']
        move_rows = max(_token_rows(census, 'moves', move), _count_rows(rows, lambda r: move in _row_moves(r)))
        routes = []
        if move_rows:
            routes.append(f'{move} is generated ({move_rows} rows)')
        for caller in caller_hits:
            routes.append(f'{caller} can call {move}')
        evidence = {'move_rows': move_rows, 'random_caller_rows': caller_rows}
        return evidence, routes

    raise ValueError(f'unknown absence closure kind {kind!r} for {name!r}')


# ------------------------------------------------------------------------------------------------ impossibility check
def _check_impossible(branch_spec: Mapping, context: str, assignment: tuple,
                      rows_by_vid: Mapping[str, Mapping], census: Mapping, spec: Mapping,
                      foe_pressure_targets: frozenset[str]) -> dict | None:
    branch_name = branch_spec['name']
    by_role = {role: (vid, move) for role, vid, move in assignment}
    preserves = branch_spec.get('preserves_role_ability') or {}
    for rule in spec.get('impossible_rules') or ():
        if rule.get('branch') != branch_name:
            continue
        rule_name = rule.get('name')
        if not rule_name or not rule.get('reason') or not rule.get('cites') or not rule.get('effective_ability_condition'):
            raise ValueError(f'malformed impossibility rule {rule_name!r}: missing proof metadata')
        target_role = rule.get('role')
        if target_role is None:
            raise ValueError(f'impossibility rule {rule_name!r} removes key without naming a role/row')
        if target_role not in by_role:
            raise ValueError(f'impossibility rule {rule_name!r} names role {target_role!r} absent from {branch_name}')
        if rule.get('require_preserved_ability') and not preserves.get(target_role, False):
            continue
        vid, move = by_role[target_role]
        row = rows_by_vid.get(vid)
        if row is None:
            raise ValueError(f'impossibility rule {rule_name!r} references unknown variant_id {vid!r}')
        if not _match_row_predicate(row, rule.get('row_predicate') or {}, census, spec, foe_pressure_targets):
            continue
        if 'moves_any' in rule:
            if move is None or canonical_real_move_id(move) not in rule['moves_any']:
                continue
        if 'moves_none' in rule and move is not None and canonical_real_move_id(move) in rule['moves_none']:
            continue
        move_priority = None
        if 'move_priority_gt' in rule:
            if move is None:
                continue
            sig = _move_signature(census, move)
            move_priority = int(((sig.get('facts') or {}).get('priority')) or 0)
            if not (move_priority > rule['move_priority_gt']):
                continue
        row_ids = [vid]
        if not row_ids:
            raise ValueError(f'impossibility rule {rule_name!r} matched without naming affected row_ids')
        removed_key = (branch_name, context, assignment)
        evidence = {
            'condition': rule['effective_ability_condition'],
            'effective_ability': row.get('ability'),
            'ability_preserved': bool(preserves.get(target_role, False)),
            'role': target_role,
            'move': move,
            'rows': [{
                'variant_id': vid,
                'species': row.get('species'),
                'index': row.get('index'),
                'ability': row.get('ability'),
                'moves': [canonical_real_move_id(m) for m in (row.get('moves') or ())],
            }],
            'reason': rule['reason'],
            'cites': list(rule['cites']),
        }
        if move_priority is not None:
            evidence['move_priority'] = move_priority
        if rule.get('record_transform_user_items'):
            evidence['transform_user_items'] = {
                r['variant_id']: r.get('item')
                for r in sorted(census.get('rows') or (), key=lambda x: x['variant_id'])
                if 'transform' in _row_moves(r)
            }
        return {
            'key': removed_key,
            'assignments': [removed_key],
            'rule': rule_name,
            'row_ids': row_ids,
            'evidence': evidence,
        }
    return None


# ------------------------------------------------------------------------------------------------ expected obligations
def _derive_branch_assignments(branch_spec: Mapping, rows: Sequence[Mapping], census: Mapping,
                               spec: Mapping, foe_pressure_targets: frozenset[str]) -> list[tuple]:
    roles = branch_spec.get('roles') or ()
    if not roles:
        return [()]
    role_choices = []
    for role_spec in roles:
        role_name = role_spec['role']
        predicate = spec['row_predicates'][role_spec['predicate']]
        slot_mode = role_spec.get('slot_mode', 'none')
        slot_rule_name = role_spec.get('slot_rule')
        slot_rule = spec['slot_rules'][slot_rule_name] if slot_rule_name else None
        options = []
        for row in rows:
            if not _match_row_predicate(row, predicate, census, spec, foe_pressure_targets):
                continue
            vid = row['variant_id']
            if slot_mode == 'none':
                options.append((role_name, vid, None))
            elif slot_mode == 'all':
                if slot_rule is None:
                    raise ValueError(f"role {role_name!r} on {branch_spec['name']!r} missing slot_rule")
                seen_moves = set()
                for raw_move in row.get('moves') or ():
                    if _match_slot_rule(row, raw_move, slot_rule, census, foe_pressure_targets):
                        canonical = canonical_real_move_id(raw_move)
                        if canonical not in seen_moves:
                            seen_moves.add(canonical)
                            options.append((role_name, vid, canonical))
            elif slot_mode == 'first':
                if slot_rule is None:
                    raise ValueError(f"role {role_name!r} on {branch_spec['name']!r} missing slot_rule")
                for raw_move in row.get('moves') or ():
                    if _match_slot_rule(row, raw_move, slot_rule, census, foe_pressure_targets):
                        options.append((role_name, vid, canonical_real_move_id(raw_move)))
                        break
            else:
                raise ValueError(f'unknown slot_mode {slot_mode!r} on {branch_spec["name"]!r}')
        role_choices.append(options)
    combined = [()]
    for options in role_choices:
        combined = [prefix + (opt,) for prefix in combined for opt in options]
    return combined


def _fixed_branch_required(branch_name: str, census: Mapping, rows: Sequence[Mapping],
                           spec: Mapping) -> bool:
    rule = (spec.get('fixed_requires') or {}).get(branch_name)
    if rule is None:
        return True
    ability = rule['ability']
    has_ability = (_token_rows(census, 'abilities', ability) > 0
                   or _count_rows(rows, lambda r: r.get('ability') == ability) > 0)
    if not has_ability:
        return False
    _, routes = _evaluate_primary_blocked(census, rows, spec, rule)
    return bool(routes)


def expected_obligations(census: Mapping, registration: Mapping | None, spec: Mapping) -> dict:
    """Derive the independent expected obligation population before execution.

    Returns a dictionary containing:
    - ``assignments``: sorted, duplicate-free list of ``(branch, context, assignment)`` obligations
      that qualification must reach (with validated impossibilities removed);
    - ``impossible``: sorted, duplicate-free list of ``{key, assignments, rule, row_ids, evidence}`` entries
      (``assignments`` lists the exact removed ``(branch, context, assignment)`` identities in the same
      shape as ``obligations['assignments']``), mutually disjoint from ``assignments``;
    - ``absent``: sorted list of absent branch x contexts and branchless absent effects with
      full carrier and intersection row counts;
    - ``absence_reopened``: ``{name: [routes]}`` for any absent branch/effect whose closure failed;
    - ``refusals``: sorted list of derivation/registration/closure refusal codes;
    - ``accounting``: exact disjointness and population totals.
    """
    if spec.get('schema') != SPEC_SCHEMA:
        raise ValueError(f'unexpected branch spec schema: {spec.get("schema")!r}')
    rows = list(census.get('rows') or ())
    rows_by_vid: dict[str, Mapping] = {}
    for row in rows:
        vid = row.get('variant_id')
        if not vid or not isinstance(vid, str):
            raise ValueError(f'census row missing string variant_id: {row!r}')
        if vid in rows_by_vid:
            raise ValueError(f'duplicate variant_id in census: {vid!r}')
        rows_by_vid[vid] = row

    foe_pressure_targets = frozenset(spec.get('foe_pressure_targets') or ())
    refusals: set[str] = set()
    if registration is None:
        refusals.add('REFUSE_REGISTRATION_MISSING')
        registered_absent: Mapping[str, Any] = {}
    else:
        census_id = (census.get('identity') or {}).get('sha256')
        reg_id = registration.get('census_identity_sha256')
        if census_id is not None and reg_id is not None and census_id != reg_id:
            refusals.add('REFUSE_CENSUS_IDENTITY')
        registered_absent = registration.get('absent') or {}

    assignments: list[tuple] = []
    impossible: list[dict] = []
    absent_entries: list[dict] = []
    computed_absent_names: set[str] = set()
    computed_absent_by_name: dict[str, dict] = {}
    absence_reopened: dict[str, list[str]] = {}
    closures = spec.get('absence_closures') or {}

    seen_branches: set[str] = set()
    for branch_spec in spec.get('branches') or ():
        branch_name = branch_spec['name']
        if branch_name in seen_branches:
            raise ValueError(f'duplicate branch in spec: {branch_name!r}')
        seen_branches.add(branch_name)
        contexts = list(branch_spec.get('contexts') or ())
        if len(contexts) != len(set(contexts)):
            raise ValueError(f'duplicate context in branch {branch_name!r}: {contexts!r}')

        if branch_spec.get('roles'):
            branch_assignments = _derive_branch_assignments(branch_spec, rows, census, spec, foe_pressure_targets)
            is_required = bool(branch_assignments)
        else:
            is_required = _fixed_branch_required(branch_name, census, rows, spec)
            branch_assignments = [()] if is_required else []

        if not is_required:
            computed_absent_names.add(branch_name)
            if branch_name in closures:
                evidence, routes = _evaluate_absence_closure(
                    branch_name, closures[branch_name], census, rows, spec, foe_pressure_targets
                )
            else:
                evidence, routes = {'fillers': 0}, []
            evidence_with_ctx = dict(evidence, contexts=list(contexts))
            computed_absent_by_name[branch_name] = evidence_with_ctx
            if routes:
                absence_reopened[branch_name] = routes
                refusals.add(f'REFUSE_ABSENT_BRANCH_REACHABLE_{branch_name.replace("/", "_")}')
            for context in contexts:
                absent_entries.append({
                    'branch': branch_name,
                    'context': context,
                    'kind': 'branch',
                    'evidence': dict(evidence),
                    'closed': not routes,
                    'reopened_routes': list(routes),
                })
            continue

        for context in contexts:
            for assignment in branch_assignments:
                imp = _check_impossible(branch_spec, context, assignment, rows_by_vid, census, spec, foe_pressure_targets)
                if imp is not None:
                    impossible.append(imp)
                else:
                    assignments.append((branch_name, context, assignment))

    for effect_name, effect_spec in sorted((spec.get('absent_effects') or {}).items()):
        evidence, routes = _evaluate_absence_closure(
            effect_name, effect_spec, census, rows, spec, foe_pressure_targets
        )
        if routes:
            absence_reopened[effect_name] = routes
            refusals.add(f'REFUSE_ABSENT_BRANCH_REACHABLE_{effect_name.replace("/", "_")}')
        else:
            computed_absent_names.add(effect_name)
            computed_absent_by_name[effect_name] = evidence
        absent_entries.append({
            'branch': effect_name,
            'context': None,
            'kind': 'effect',
            'evidence': evidence,
            'closed': not routes,
            'reopened_routes': list(routes),
        })

    if registration is not None:
        reg_names = set(registered_absent)
        for name in sorted(reg_names - computed_absent_names):
            if name not in absence_reopened:
                refusals.add(f'REFUSE_ABSENT_BRANCH_REQUIRED_{name.replace("/", "_")}')
        for name in sorted(computed_absent_names - reg_names):
            refusals.add(f'REFUSE_ABSENT_UNREGISTERED_{name.replace("/", "_")}')
        for name in sorted(computed_absent_names & reg_names):
            reg_ev = registered_absent[name]
            comp_ev = computed_absent_by_name[name]
            if isinstance(reg_ev, Mapping):
                for key, reg_val in reg_ev.items():
                    if comp_ev.get(key) != reg_val:
                        refusals.add(f'REFUSE_ABSENT_EVIDENCE_{name.replace("/", "_")}')
                        break

    assignments.sort(key=_obligation_sort_key)
    impossible.sort(key=lambda e: _obligation_sort_key(e['key']))
    absent_entries.sort(key=lambda e: (e['branch'], '' if e['context'] is None else e['context']))

    # Enforce strict duplicate-free, mutually disjoint accounting invariants.
    assignment_set = set(assignments)
    impossible_keys = [k for e in impossible for k in e.get('assignments', ())]
    impossible_set = set(impossible_keys)
    if len(assignment_set) != len(assignments):
        raise ValueError('internal accounting violation: duplicate expected assignments')
    if len(impossible_set) != len(impossible_keys):
        raise ValueError('internal accounting violation: duplicate impossible keys')
    if assignment_set & impossible_set:
        raise ValueError('internal accounting violation: assignments and impossible keys overlap')
    for entry in impossible:
        removed_list = entry.get('assignments')
        if not removed_list or removed_list != [entry.get('key')]:
            raise ValueError(f'impossibility entry missing exact removed assignments list: {entry!r}')
        if not entry.get('row_ids'):
            raise ValueError(f'impossibility entry removes key without row_ids: {entry!r}')
        assigned_vids = {vid for _, vid, _ in entry['key'][2]}
        for rid in entry['row_ids']:
            if rid not in assigned_vids or rid not in rows_by_vid:
                raise ValueError(f'impossibility entry names invalid row_id {rid!r} for key {entry["key"]!r}')

    return {
        'schema': SCHEMA,
        'assignments': assignments,
        'impossible': impossible,
        'absent': absent_entries,
        'absence_reopened': absence_reopened,
        'refusals': sorted(refusals),
        'accounting': {
            'derived_total': len(assignments) + len(impossible),
            'expected_reachable': len(assignments),
            'impossible': len(impossible),
            'absent_entries': len(absent_entries),
            'disjoint': True,
            'duplicate_free': True,
        },
    }


# ------------------------------------------------------------------------------------------------ obligation keys
def _validate_boundaries_mapping(boundaries_by_branch: Mapping) -> None:
    """Enforce the single canonical boundaries_by_branch key shape: (branch, context, assignment)."""
    for key, value in boundaries_by_branch.items():
        if (not isinstance(key, tuple) or len(key) != 3
                or not isinstance(key[0], str) or not isinstance(key[1], str)
                or not isinstance(key[2], tuple)):
            raise TypeError(
                'boundaries_by_branch keys must be 3-tuples (branch, context, assignment) with no (branch, context) fallback; '
                f'got {key!r}'
            )
        if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
            raise TypeError(f'boundaries for {key!r} must be a list of per-boundary member dicts, got {type(value).__name__}')


def obligation_keys(obligations: Mapping, boundaries_by_branch: Mapping, *,
                    readers: Sequence[str] | None = None) -> set[tuple]:
    """Build the exact reader-key set qualification must observe.

    Each key is a 7-tuple:
        ``(assignment, branch, context, boundary, reader, member, real_move_id)``

    ``boundaries_by_branch`` is keyed strictly by ``(branch, context, assignment)`` and maps to a
    list per boundary of ``{member: [canonical real move ids]}``. No ``(branch, context)`` fallback
    is accepted. An expected assignment missing from ``boundaries_by_branch`` (or having zero
    boundaries) still emits unfulfillable sentinel obligations so dropped assignments can never
    disappear from the expected key set.
    """
    _validate_boundaries_mapping(boundaries_by_branch)
    active_readers = tuple(DEFAULT_READERS if readers is None else readers)
    if not active_readers or len(set(active_readers)) != len(active_readers):
        raise ValueError(f'invalid reader roster: {active_readers!r}')

    keys: set[tuple] = set()
    for branch, context, assignment in obligations['assignments']:
        unit_key = (branch, context, assignment)
        unit_boundaries = boundaries_by_branch.get(unit_key)
        if not unit_boundaries:
            # Never silently drop an expected obligation whose execution produced no boundaries.
            assigned_moves = [m for _, _, m in assignment if m is not None]
            marker_moves = assigned_moves if assigned_moves else ['']
            for reader in active_readers:
                for move_marker in marker_moves:
                    keys.add((assignment, branch, context, UNREACHED_BOUNDARY_INDEX, reader,
                              UNREACHED_MEMBER_MARKER, move_marker))
            continue
        for boundary_index, members in enumerate(unit_boundaries):
            if not isinstance(members, Mapping):
                raise TypeError(f'boundary {boundary_index} of {unit_key!r} must be a member->moves mapping')
            for reader in active_readers:
                for member, moves in members.items():
                    seen_real_moves: set[str] = set()
                    for raw_move in moves:
                        real_move_id = canonical_real_move_id(raw_move)
                        if not real_move_id:
                            raise ValueError(f'empty real move id on {unit_key!r} boundary {boundary_index} member {member!r}')
                        if real_move_id in seen_real_moves:
                            raise ValueError(
                                f'duplicate canonical real move {real_move_id!r} on {unit_key!r} '
                                f'boundary {boundary_index} member {member!r}'
                            )
                        seen_real_moves.add(real_move_id)
                        keys.add((assignment, branch, context, boundary_index, reader, member, real_move_id))
    return keys


def compare_keysets(expected: set[tuple], observed: Iterable[tuple]) -> dict:
    """Exact set comparison of expected vs observed obligation keys.

    Returns ``{missing, extra, duplicate, refusals}`` with ``missing``, ``extra``, and ``duplicate``
    as deterministically sorted lists and refusal codes ``REFUSE_KEYSET_MISSING``,
    ``REFUSE_KEYSET_EXTRA``, and ``REFUSE_KEYSET_DUPLICATE``.
    """
    counts = Counter(observed)
    observed_set = set(counts)
    missing = sorted(expected - observed_set, key=_obligation_key_sort_key)
    extra = sorted(observed_set - expected, key=_obligation_key_sort_key)
    duplicate = sorted((k for k, n in counts.items() if n > 1), key=_obligation_key_sort_key)
    refusals = []
    if missing:
        refusals.append('REFUSE_KEYSET_MISSING')
    if extra:
        refusals.append('REFUSE_KEYSET_EXTRA')
    if duplicate:
        refusals.append('REFUSE_KEYSET_DUPLICATE')
    return {
        'missing': missing,
        'extra': extra,
        'duplicate': duplicate,
        'refusals': refusals,
    }


def compare_assignments(obligations: Mapping, reached: Iterable[tuple], *,
                        not_reached: Iterable[tuple] = (), errors: Iterable[tuple] = ()) -> dict:
    """Exact three-outcome accounting check: expected = REACHED union IMPOSSIBLE (disjoint, duplicate-free).

    Any NOT_REACHED or ERROR assignment refuses qualification; there is no registered NOT_REACHED category.
    """
    expected_reachable = set(obligations['assignments'])
    impossible_set = {
        k
        for e in obligations['impossible']
        for k in (e['assignments'] if 'assignments' in e else (e['key'],))
    }
    expected_all = expected_reachable | impossible_set

    reached_counts = Counter(reached)
    reached_set = set(reached_counts)
    not_reached_list = sorted(set(not_reached), key=_obligation_sort_key)
    errors_list = sorted(set(errors), key=_obligation_sort_key)

    missing = sorted(expected_reachable - reached_set, key=_obligation_sort_key)
    extra = sorted(reached_set - expected_reachable, key=_obligation_sort_key)
    duplicate = sorted((k for k, n in reached_counts.items() if n > 1), key=_obligation_sort_key)
    impossible_reached = sorted(reached_set & impossible_set, key=_obligation_sort_key)

    refusals = []
    if missing:
        refusals.append('REFUSE_KEYSET_MISSING')
    if extra:
        refusals.append('REFUSE_KEYSET_EXTRA')
    if duplicate:
        refusals.append('REFUSE_KEYSET_DUPLICATE')
    if impossible_reached:
        refusals.append('REFUSE_IMPOSSIBLE_REACHED')
    if not_reached_list:
        refusals.append('REFUSE_ASSIGNMENT_NOT_REACHED')
    if errors_list:
        refusals.append('REFUSE_ASSIGNMENT_ERROR')

    return {
        'expected_all': len(expected_all),
        'expected_reachable': len(expected_reachable),
        'impossible': len(impossible_set),
        'reached': len(reached_set),
        'missing': missing,
        'extra': extra,
        'duplicate': duplicate,
        'impossible_reached': impossible_reached,
        'not_reached': not_reached_list,
        'errors': errors_list,
        'disjoint': not impossible_reached and not (expected_reachable & impossible_set),
        'exact': (not refusals) and (reached_set | impossible_set == expected_all),
        'refusals': sorted(set(refusals)),
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description='Derive independent expected A2 source-guard obligations.')
    parser.add_argument('--census', required=True, help='path to source_census.json')
    parser.add_argument('--registration', required=True, help='path to a2_source_guard_registration.json')
    parser.add_argument('--spec', default=str(DEFAULT_SPEC_PATH), help='path to a2_source_guard_branch_spec.json')
    args = parser.parse_args(argv)
    census = json.loads(Path(args.census).read_text())
    registration = json.loads(Path(args.registration).read_text())
    spec = load_branch_spec(Path(args.spec))
    obligations = expected_obligations(census, registration, spec)
    by_branch = Counter((b, ctx) for b, ctx, _ in obligations['assignments'])
    summary = {
        'schema': obligations['schema'],
        'accounting': obligations['accounting'],
        'refusals': obligations['refusals'],
        'absence_reopened': obligations['absence_reopened'],
        'assignments_sha256': _sha256_json(obligations['assignments']),
        'impossible_count': len(obligations['impossible']),
        'impossible_rules': dict(Counter(e['rule'] for e in obligations['impossible'])),
        'impossible_row_ids': sorted({rid for e in obligations['impossible'] for rid in e['row_ids']}),
        'absent_count': len(obligations['absent']),
        'by_branch_context': {f'{b}:{ctx}': n for (b, ctx), n in sorted(by_branch.items())},
    }
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0 if not obligations['refusals'] else 2


if __name__ == '__main__':
    raise SystemExit(main())
