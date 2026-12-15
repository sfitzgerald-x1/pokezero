"""Independent allowlist-to-evidence obligation schema, validator, and discharge checker (L5 / F6).

Standard library only: imports nothing from ``a2_source_guard``, ``a2_source_guard_branches``,
``a2_source_guard_scripts``, ``a2_source_guard_run``, or any reader. Raw-fact predicates are
evaluated directly from frozen census signature facts, handlers, calls, and dependencies —
never from production-derived ``signature['classes']``.

Allowlist ``obligations`` Schema
================================

Every ``SUPPORTED`` entry in ``a2_source_guard_allowlist.json`` MUST declare a non-empty
``"obligations"`` array (JSON list of objects). Multiple non-inert obligations on one entry
are a conjunction: EVERY applicable obligation must be discharged. An empty list ``[]`` is
refused (inert effects must declare an explicit audited ``inert`` obligation).

Each obligation object has a required ``"kind"`` field in
``{"slot", "holder", "fixed", "closed", "inert"}`` and exact allowed keys as follows:

1. ``slot`` — slot-bearing or move-predicated branch coverage (``entry["kind"] == "move"`` only)::

       {
         "kind": "slot",
         "branches": ["MOVE_COST_TARGET"],     # non-empty list of unique branch names in branch_spec
         "contexts": ["pressure", "plain"],    # non-empty list of unique contexts declared on EVERY listed branch
         "role": "OURS"                        # active role declared in branch_spec["roles"] on EVERY listed branch
       }

   Semantics:
   - Every census carrier row carrying the move token is evaluated against the listed branches'
     raw-fact row predicates and slot rules (never reading production ``signature['classes']``).
   - No vacuous discharge: every carrier row of a slot-bearing move MUST have at least one
     applicable registered discharge route across its ``slot`` obligations (or be covered by
     an independently closed ``closed`` obligation). In addition, each individual ``slot``
     obligation must match at least one carrier row (unless its route is covered by a ``closed``
     obligation). Excluded raw facts are recorded in the report, never silently collapsing an
     obligation to zero.
   - Each applicable ``(branch, context, assignment)`` unit must be discharged by a verified
     ``role='population'`` receipt carrying exact ``UnitIdentity`` and non-empty ``observed``
     keys, or by a proven registered impossibility entry. Witness-role receipts never discharge
     population obligations.

2. ``holder`` — carrier-role branch coverage for an ability, item, or move-holder token::

       {
         "kind": "holder",
         "branches": ["PRESSURE_FOE_HOLDER"],  # non-empty list of unique branch names in branch_spec
         "contexts": ["-"],                    # non-empty list of unique contexts declared on EVERY listed branch
         "role": "FOE",                        # active participant role in branch_spec["roles"] binding the token
         "mechanism": "active foe Pressure adds +1 PP surcharge to foe-targeted moves",
         "representative": null                # null (exhaustive) OR registered decision object:
                                               #   {"class": "<equivalence class>",
                                               #    "reason": "<why carrier variation does not change PP consequence>",
                                               #    "selection": "first_variant_id" | "pinned:<variant_id>"}
       }

   Semantics:
   - ``role`` MUST be the active participant role declared in ``branch_spec["roles"]`` whose
     ``row_predicate`` actually binds this token at the consequence (NEVER a bench role, and
     NEVER an unrelated active role on the branch). At discharge, the carrier is read strictly
     from the receipt's ``unit.assignment``, never from any bench list.
   - ``representative`` MUST be explicitly present (never omitted):
     * ``null``: exhaustive — EVERY eligible carrier row matching the branch's role predicate
       must be discharged per ``(branch, context)``.
     * registered decision ``{"class", "reason", "selection"}``: permitted ONLY on branches NOT
       in ``EXHAUSTIVE_HOLDER_BRANCHES`` (Pressure / non-Pressure / Trace holder branches and any
       slot-enumerating branch MUST stay exhaustive, ``representative: null``). Selection is
       deterministic over ``census["rows"]`` order and applied before execution
       (``"first_variant_id"`` picks the first eligible carrier in census row order;
       ``"pinned:<variant_id>"`` picks that exact eligible carrier), and recorded in ``guard.json``.
       NO fallback to another carrier is permitted if the selected representative is missing,
       not reached, or fails comparison.

3. ``fixed`` — fixed template / registered semantic-witness coverage::

       {
         "kind": "fixed",
         "template": "PAID_BUT_FAILED/LEVITATE",  # branch name in branch_spec["branches"]
         "context": "levitate",                   # declared context of that branch in branch_spec
         "semantic_witness": "PAID_BUT_FAILED_LEVITATE"  # canonical witness ID = template_of(template, context)
         # optional: "predicates": ["paid_but_failed", ...]  # required semantic predicate tags
       }

   Semantics:
   - Discharged ONLY by verified ``role='population'`` receipt(s) for ``(template, context)``
     (exact ``assignment=()`` on ``roles == []`` branches; all expected reachable population
     units on ``roles != []`` branches where the token is pinned or complemented) with non-empty
     ``observed`` keys AND whose verified ``semantic_witness`` matches the declared
     ``semantic_witness`` (and, if ``predicates`` is declared, whose verified predicate tags
     are a superset of ``predicates``). Witness-role receipts never discharge population
     obligations.
   - A successful fixed template with a different or unverified semantic witness does NOT
     discharge the obligation.

4. ``closed`` — independently verified absence closure::

       {
         "kind": "closed",
         "closure": "PAID_BUT_FAILED/MAGMAARMOR"  # name in branch_spec["absence_closures"] or ["absent_effects"]
       }

   Semantics:
   - Evaluated independently from the census and ``branch_spec`` (and verified against
     ``registration["absent"]`` when supplied).
   - Discharged ONLY when the closure evaluates to closed (zero reopening routes), its evidence
     is complete (carrier counts and intersection counts), and it matches registration.

5. ``inert`` — audited no-PP-relevant-effect disposition (``entry["kind"] in {"ability", "item"}`` only)::

       {
         "kind": "inert",
         "reason": "no PP-relevant effect: handlers onModifyAtk audited; calls none",
         "signature_sha256": "<64-hex sha256 matching entry.signature_sha256 and census signature>",
         "carrier_census": {
           "carrier_count": 14,
           "carrier_variant_ids_sha256": "<64-hex sha256 of canonical JSON of sorted carrier variant_ids>"
           // optional: "census_identity_sha256": "<64-hex sha256 matching census.identity.sha256>"
         }
       }

   Semantics:
   - Must be the sole item in ``obligations`` (cannot be mixed with non-inert items) and is
     forbidden on ``move`` entries.
   - Bound to both ``signature_sha256`` and the exact carrier census (``carrier_count`` and
     ``carrier_variant_ids_sha256``, plus ``census_identity_sha256`` if declared).
   - Refused if the token's own ``calls`` contain any call in ``INERT_FORBIDDEN_CALLS``, or if
     ``dependency_calls`` contain any call in ``INERT_FORBIDDEN_CALLS`` without
     ``dependencies_audited: true`` on the entry.

Validation Refusal Codes
------------------------
- ``REFUSE_ALLOWLIST_OBLIGATIONS_MISSING``: ``SUPPORTED`` entry omits ``obligations`` or it is not a list.
- ``REFUSE_ALLOWLIST_OBLIGATIONS_EMPTY``: ``SUPPORTED`` entry has ``obligations: []``.
- ``REFUSE_ALLOWLIST_OBLIGATIONS_SCHEMA``: unknown kind, missing/extra/wrong-type fields,
  ``slot`` on non-move, ``inert`` on move, ``inert`` mixed with non-inert, or duplicate items.
- ``REFUSE_UNKNOWN_BRANCH``: branch/template name not in ``branch_spec["branches"]``.
- ``REFUSE_UNKNOWN_CLOSURE``: closure name not in ``branch_spec["absence_closures"]`` or ``["absent_effects"]``.
- ``REFUSE_UNKNOWN_CONTEXT``: context not declared on the named branch(es) in ``branch_spec``.
- ``REFUSE_UNKNOWN_ROLE``: role not an active role binding the token on the named branch(es).
- ``REFUSE_ALLOWLIST_FIXED_WITNESS``: ``semantic_witness`` does not match canonical
  ``template_of(template, context)`` or is absent from ``registered_witnesses`` (when supplied).
- ``REFUSE_ALLOWLIST_REPRESENTATIVE_UNSUPPORTED``: non-null ``representative`` on an exhaustive
  holder branch or slot-enumerating branch, or malformed ``{class, reason, selection}`` decision.
- ``REFUSE_ALLOWLIST_INERT_UNAUDITED``: missing/empty reason, missing/mismatched ``signature_sha256``,
  missing/mismatched ``carrier_census``, or unaudited PP-sensitive calls present in census signature.
- ``REFUSE_UNRESOLVED_DEPENDENCY``: census signature has ``unresolved`` or ``dynamic_calls``
  without ``dependencies_audited: true`` on the allowlist entry.
- ``REFUSE_UNKNOWN_SIGNATURE``: generated census token missing from allowlist or signature/kind/id mismatch.
- ``REFUSE_COMPARISON_BINDING``: duplicate receipts for the same ``UnitIdentity`` with conflicting digests.
- ``REFUSE_IMPOSSIBLE_REACHED``: an impossible assignment simultaneously appears in population receipts.
- ``REFUSE_ALLOWLIST_UNDISCHARGED_<token>``: one or more obligations of ``<token>`` not discharged.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

SCHEMA = 'pokezero.a2.source_guard_obligations.v1'
ALLOWLIST_SCHEMAS = frozenset((
    'pokezero.a2.source_guard_allowlist.v1',
    'pokezero.a2.source_guard_allowlist.v2',
))
BRANCH_SPEC_SCHEMA = 'pokezero.a2.source_guard_branch_spec.v1'
DEFAULT_SPEC_PATH = Path(__file__).resolve().parent / 'a2_source_guard_branch_spec.json'

OBLIGATION_KINDS = frozenset(('slot', 'holder', 'fixed', 'closed', 'inert'))

# Holder branches that enumerate Pressure / non-Pressure / Trace carrier inventories must stay exhaustive.
EXHAUSTIVE_HOLDER_BRANCHES = frozenset((
    'PRESSURE_FOE_HOLDER',
    'PRESSURE_FOE_NONHOLDER',
    'ACQUIRED_PRESSURE_GAIN_TRANSFORM',
    'ACQUIRED_PRESSURE_SAME_TURN_INTERRUPT',
    'ACQUIRED_PRESSURE_LOSS_TRANSFORM',
    'ACQUIRED_PRESSURE_FORCED_EXIT',
    'TRACE_PRESSURE',
))

# Calls from a2_source_census.CALLS that indicate a PP- or request-sensitive mechanism.
INERT_FORBIDDEN_CALLS = frozenset((
    'deduct_pp',
    'pp_slot',
    'deduct_pp_event',
    'set_ability',
    'skill_swap',
    'transform',
    'slot_copy',
    'use_move',
    'lock_move',
    'disable',
    'drag',
))

_SLOT_KEYS = frozenset(('kind', 'branches', 'contexts', 'role'))
_HOLDER_KEYS = frozenset(('kind', 'branches', 'contexts', 'role', 'mechanism', 'representative'))
_REPRESENTATIVE_KEYS = frozenset(('class', 'reason', 'selection'))
_FIXED_REQUIRED_KEYS = frozenset(('kind', 'template', 'context', 'semantic_witness'))
_FIXED_ALLOWED_KEYS = _FIXED_REQUIRED_KEYS | frozenset(('predicates',))
_CLOSED_KEYS = frozenset(('kind', 'closure'))
_INERT_KEYS = frozenset(('kind', 'reason', 'signature_sha256', 'carrier_census'))
_CARRIER_CENSUS_REQUIRED_KEYS = frozenset(('carrier_count', 'carrier_variant_ids_sha256'))
_CARRIER_CENSUS_ALLOWED_KEYS = _CARRIER_CENSUS_REQUIRED_KEYS | frozenset(('census_identity_sha256',))

_HEX64_RE = re.compile(r'^[0-9a-f]{64}$')
_NON_ALNUM_RE = re.compile(r'[^a-z0-9]')
_RETURN_POWER_RE = re.compile(r'^return\d+$')
_FRUSTRATION_POWER_RE = re.compile(r'^frustration\d+$')


def canonical_real_move_id(move: Any) -> str:
    """Canonical move id: preserves typed Hidden Power, strips Return/Frustration power suffixes."""
    token = _NON_ALNUM_RE.sub('', str(move or '').lower())
    if _RETURN_POWER_RE.match(token):
        return 'return'
    if _FRUSTRATION_POWER_RE.match(token):
        return 'frustration'
    return token


def template_of(branch: str, context: str) -> str:
    """Canonical template / registered witness name for ``(branch, context)``."""
    base = branch.split('/', 1)[0]
    return base if context == '-' else f'{base}_{context.upper()}'


def template_to_branch_context(branch_spec: Mapping) -> dict[str, tuple[str, str]]:
    """Bijective map from canonical template name to ``(branch, context)``."""
    out: dict[str, tuple[str, str]] = {}
    for b in branch_spec.get('branches') or ():
        name = b['name']
        for ctx in b.get('contexts') or ():
            tname = template_of(name, ctx)
            if tname in out:
                raise ValueError(f'duplicate template name {tname!r} for {out[tname]!r} and {(name, ctx)!r}')
            out[tname] = (name, ctx)
    return out


def carrier_variant_ids_sha256(variant_ids: Iterable[str]) -> str:
    """Deterministic digest of a token's sorted carrier variant_ids."""
    canonical = json.dumps(sorted(str(v) for v in variant_ids), separators=(',', ':'))
    return hashlib.sha256(canonical.encode()).hexdigest()


def _is_nonempty_str(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _is_hex64(value: Any) -> bool:
    return isinstance(value, str) and bool(_HEX64_RE.match(value))


def _is_nonempty_unique_str_list(value: Any) -> bool:
    if not isinstance(value, list) or not value:
        return False
    return all(_is_nonempty_str(x) for x in value) and len(set(value)) == len(value)


def _canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(',', ':'))


def _assignment_str(assignment: Sequence[tuple]) -> str:
    if not assignment:
        return '-'
    return ','.join(f'{r}={v}' + (f':{m}' if m else '') for r, v, m in assignment)


def _normalize_assignment(assignment: Any) -> tuple[tuple[str, str, str | None], ...]:
    if not assignment:
        return ()
    out = []
    for item in assignment:
        if not isinstance(item, (tuple, list)) or len(item) != 3:
            raise ValueError(f'malformed assignment entry: {item!r}')
        role, vid, move = item
        out.append((str(role), str(vid), None if move is None else canonical_real_move_id(move)))
    return tuple(out)


def _token_carrier_rows(census: Mapping, kind: str, token: str) -> list[Mapping]:
    """Return every census row carrying ``(kind, token)`` in deterministic census row order."""
    rows = census.get('rows') or ()
    if kind == 'move':
        return [r for r in rows if token in {canonical_real_move_id(m) for m in (r.get('moves') or ())}]
    if kind == 'ability':
        return [r for r in rows if r.get('ability') == token]
    if kind == 'item':
        return [r for r in rows if r.get('item') == token]
    return []


def _census_token_entry(census: Mapping, kind: str, token: str) -> Mapping | None:
    group = {'move': 'moves', 'ability': 'abilities', 'item': 'items'}.get(kind)
    if group is None:
        return None
    return ((census.get('tokens') or {}).get(group) or {}).get(token)


def _spec_index(branch_spec: Mapping) -> tuple[dict[str, Mapping], set[str]]:
    if branch_spec.get('schema') != BRANCH_SPEC_SCHEMA:
        raise ValueError(f'unexpected branch spec schema: {branch_spec.get("schema")!r}')
    branches: dict[str, Mapping] = {}
    for b in branch_spec.get('branches') or ():
        name = b.get('name')
        if not _is_nonempty_str(name) or name in branches:
            raise ValueError(f'invalid or duplicate branch in spec: {name!r}')
        branches[name] = b
    closures = set(branch_spec.get('absence_closures') or ()) | set(branch_spec.get('absent_effects') or ())
    return branches, closures


def _branch_roles_map(branch_entry: Mapping) -> dict[str, Mapping]:
    return {r['role']: r for r in (branch_entry.get('roles') or ())}


def _valid_selection_rule(selection: Any) -> bool:
    if not _is_nonempty_str(selection):
        return False
    if selection == 'first_variant_id':
        return True
    if selection.startswith('pinned:') and len(selection) > len('pinned:') and selection[len('pinned:'):].strip():
        return True
    return False


def _predicate_binds_token(predicate: Mapping, kind: str, token: str) -> bool:
    """True iff the declarative row_predicate in branch_spec positively binds ``(kind, token)``."""
    if kind == 'ability':
        if predicate.get('ability') == token:
            return True
    elif kind == 'item':
        if predicate.get('item') == token:
            return True
    elif kind == 'move':
        if token in (predicate.get('moves_any') or ()) or token in (predicate.get('moves_all') or ()):
            return True
        if any(token.startswith(p) for p in (predicate.get('moves_prefix_any') or ())):
            return True
    for sub_key in ('all_of', 'any_of'):
        if any(_predicate_binds_token(sub, kind, token) for sub in (predicate.get(sub_key) or ())):
            return True
    return False


# ------------------------------------------------------------------------------------------------ pure raw-fact predicates (F5-safe)
def _move_signature(census: Mapping, move: str) -> Mapping:
    moves = (census.get('tokens') or {}).get('moves') or {}
    entry = moves.get(move) or moves.get(canonical_real_move_id(move)) or {}
    return entry.get('signature') or {}


def _raw_pressure_class(signature: Mapping, foe_pressure_targets: frozenset[str]) -> str:
    """Derive pressure class strictly from raw signature facts (never production signature['classes'])."""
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


def _raw_signature_classes(signature: Mapping, foe_pressure_targets: frozenset[str]) -> set[str]:
    """Derive semantic classes strictly from raw facts/calls/handlers/deps (NEVER reads signature['classes'])."""
    facts = signature.get('facts') or {}
    flags = facts.get('flags') or {}
    calls = set(signature.get('calls') or ())
    handlers = set(signature.get('handlers') or ())
    direct_deps = signature.get('direct_dependencies') or {}
    out: set[str] = {f'pressure:{_raw_pressure_class(signature, foe_pressure_targets)}'}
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


def _raw_is_foe_paid(row: Mapping, move: str, signature: Mapping, foe_pressure_targets: frozenset[str]) -> bool:
    classes = _raw_signature_classes(signature, foe_pressure_targets)
    if 'target:dynamic' in classes:
        return move == 'curse' and 'Ghost' in (row.get('types') or ())
    return _raw_pressure_class(signature, foe_pressure_targets) in ('target', 'mustpressure')


def _explain_slot_rule_mismatch(
    row: Mapping,
    move: str,
    rule: Mapping,
    census: Mapping,
    foe_pressure_targets: frozenset[str],
) -> list[str]:
    """Return concrete raw-fact mismatch reasons for ``(row, move)`` against ``rule`` (empty list = match)."""
    canonical = canonical_real_move_id(move)
    signature = _move_signature(census, move)
    facts = signature.get('facts') or {}
    flags = facts.get('flags') or {}
    pcls = _raw_pressure_class(signature, foe_pressure_targets)
    classes = _raw_signature_classes(signature, foe_pressure_targets)
    reasons: list[str] = []

    if 'moves_any' in rule and canonical not in rule['moves_any']:
        reasons.append(f'move={canonical!r} not in moves_any={list(rule["moves_any"])}')
    if 'moves_none' in rule and canonical in rule['moves_none']:
        reasons.append(f'move={canonical!r} excluded by moves_none')
    if 'move_prefixes_any' in rule and not any(canonical.startswith(p) for p in rule['move_prefixes_any']):
        reasons.append(f'move={canonical!r} lacks prefix in {list(rule["move_prefixes_any"])}')
    if 'move_prefixes_none' in rule and any(canonical.startswith(p) for p in rule['move_prefixes_none']):
        reasons.append(f'move={canonical!r} excluded by move_prefixes_none={list(rule["move_prefixes_none"])}')
    if 'pressure_class' in rule and pcls != rule['pressure_class']:
        reasons.append(
            f'pressure_class={pcls!r} != {rule["pressure_class"]!r} '
            f'(raw target={facts.get("target")!r}, mustpressure={bool(flags.get("mustpressure"))})'
        )
    if 'flags_all' in rule:
        missing_flags = [f for f in rule['flags_all'] if not flags.get(f)]
        if missing_flags:
            reasons.append(f'missing raw flags {missing_flags}')
    if 'flags_none' in rule:
        present_flags = [f for f in rule['flags_none'] if flags.get(f)]
        if present_flags:
            reasons.append(f'forbidden raw flags present {present_flags}')
    if 'classes_all' in rule:
        missing_cls = sorted(set(rule['classes_all']) - classes)
        if missing_cls:
            reasons.append(f'missing raw semantic classes {missing_cls}')
    if 'classes_none' in rule:
        bad_cls = sorted(set(rule['classes_none']) & classes)
        if bad_cls:
            reasons.append(f'excluded raw semantic classes {bad_cls}')
    if 'foe_paid' in rule:
        actual = _raw_is_foe_paid(row, canonical, signature, foe_pressure_targets)
        if actual != bool(rule['foe_paid']):
            reasons.append(f'foe_paid={actual} != {bool(rule["foe_paid"])}')
    return reasons


def _explain_row_predicate_mismatch(
    row: Mapping,
    predicate: Mapping,
    census: Mapping,
    spec: Mapping,
    foe_pressure_targets: frozenset[str],
) -> list[str]:
    """Return concrete raw-fact mismatch reasons for ``row`` against ``predicate`` (empty list = match)."""
    reasons: list[str] = []
    if 'any_of' in predicate:
        sub_results = [
            _explain_row_predicate_mismatch(row, sub, census, spec, foe_pressure_targets)
            for sub in predicate['any_of']
        ]
        if not any(not r for r in sub_results):
            reasons.append(f'none of any_of matched: {sub_results}')
    if 'all_of' in predicate:
        for sub in predicate['all_of']:
            reasons.extend(_explain_row_predicate_mismatch(row, sub, census, spec, foe_pressure_targets))
    ability = row.get('ability')
    if 'ability' in predicate and ability != predicate['ability']:
        reasons.append(f'ability={ability!r} != {predicate["ability"]!r}')
    if 'ability_not' in predicate and ability == predicate['ability_not']:
        reasons.append(f'ability={ability!r} excluded by ability_not={predicate["ability_not"]!r}')
    item = row.get('item')
    if 'item' in predicate and item != predicate['item']:
        reasons.append(f'item={item!r} != {predicate["item"]!r}')
    moves = [canonical_real_move_id(m) for m in (row.get('moves') or ())]
    move_set = set(moves)
    if 'moves_any' in predicate and not (move_set & set(predicate['moves_any'])):
        reasons.append(f'moves={moves} lacks any of {list(predicate["moves_any"])}')
    if 'moves_all' in predicate and not (set(predicate['moves_all']) <= move_set):
        reasons.append(f'moves={moves} lacks all of {list(predicate["moves_all"])}')
    if 'moves_none' in predicate and (move_set & set(predicate['moves_none'])):
        reasons.append(f'moves={moves} carries forbidden {sorted(move_set & set(predicate["moves_none"]))}')
    if 'moves_prefix_any' in predicate:
        prefixes = tuple(predicate['moves_prefix_any'])
        if not any(m.startswith(prefixes) for m in moves):
            reasons.append(f'moves={moves} lacks prefix in {list(prefixes)}')
    types = set(row.get('types') or ())
    if 'types_any' in predicate and not (types & set(predicate['types_any'])):
        reasons.append(f'types={sorted(types)} lacks any of {list(predicate["types_any"])}')
    if 'types_none' in predicate and (types & set(predicate['types_none'])):
        reasons.append(f'types={sorted(types)} carries forbidden {sorted(types & set(predicate["types_none"]))}')
    if 'has_move_matching' in predicate:
        slot_rule = spec['slot_rules'][predicate['has_move_matching']]
        if not any(
            not _explain_slot_rule_mismatch(row, raw_move, slot_rule, census, foe_pressure_targets)
            for raw_move in (row.get('moves') or ())
        ):
            reasons.append(f'no move satisfies slot_rule {predicate["has_move_matching"]!r}')
    return reasons


# ------------------------------------------------------------------------------------------------ schema validator
def _normalize_scope(
    scope: Iterable[tuple[str, str]] | None,
    *,
    qualifying: bool = False,
) -> frozenset[tuple[str, str]] | None:
    """Normalize a diagnostic obligation scope of ``(branch, context)`` pairs.

    Qualifying runs must NEVER pass a scope (``qualifying=True`` with a non-None scope raises ValueError)."""
    if scope is None:
        return None
    if qualifying:
        raise ValueError('allowlist obligation scope is forbidden on qualifying runs')
    out: set[tuple[str, str]] = set()
    for pair in scope:
        if not isinstance(pair, (tuple, list)) or len(pair) != 2:
            raise ValueError(f'scope entries must be (branch, context) pairs, got {pair!r}')
        b, c = pair
        if not _is_nonempty_str(b) or not _is_nonempty_str(c):
            raise ValueError(f'scope entries must be non-empty (branch, context) strings, got {pair!r}')
        out.add((str(b), str(c)))
    if not out:
        raise ValueError('allowlist obligation scope must be non-empty when provided')
    return frozenset(out)


def validate_entry_obligations(
    entry: Mapping,
    branch_spec: Mapping,
    *,
    census: Mapping | None = None,
    registered_witnesses: Mapping | None = None,
    scope: Iterable[tuple[str, str]] | None = None,
) -> tuple[list[str], list[dict]]:
    """Validate one allowlist entry's ``obligations`` declaration against ``branch_spec`` (and optionally ``census``).

    Returns ``(sorted_refusals, findings)``.
    """
    scope_set = _normalize_scope(scope)
    branches_by_name, closure_names = _spec_index(branch_spec)
    row_predicates = branch_spec.get('row_predicates') or {}
    refusals: set[str] = set()
    findings: list[dict] = []

    kind = entry.get('kind')
    token = entry.get('id')
    verdict = entry.get('verdict')
    entry_sig = entry.get('signature_sha256')

    def add_finding(code: str, why: str, **extra: Any) -> None:
        refusals.add(code)
        item = {'kind': kind, 'id': token, 'refusal': code, 'why': why}
        item.update(extra)
        findings.append(item)

    if kind not in ('move', 'ability', 'item') or not _is_nonempty_str(token):
        add_finding('REFUSE_ALLOWLIST_OBLIGATIONS_SCHEMA', 'entry missing valid kind or id')
        return sorted(refusals), findings

    if verdict == 'REFUSED':
        if not _is_nonempty_str(entry.get('refusal')):
            add_finding('REFUSE_ALLOWLIST_OBLIGATIONS_SCHEMA', 'REFUSED entry missing refusal code')
        return sorted(refusals), findings

    if verdict != 'SUPPORTED':
        add_finding('REFUSE_ALLOWLIST_OBLIGATIONS_SCHEMA', f'unknown verdict {verdict!r}')
        return sorted(refusals), findings

    # Unresolved / dynamic dependency audit check when census is supplied.
    census_sig: Mapping | None = None
    if census is not None:
        c_entry = _census_token_entry(census, kind, token)
        if c_entry is not None:
            census_sig = c_entry.get('signature')
            if census_sig is not None:
                if census_sig.get('sha256') != entry_sig:
                    add_finding(
                        'REFUSE_UNKNOWN_SIGNATURE',
                        'entry signature_sha256 does not match census signature',
                        entry_signature=entry_sig,
                        census_signature=census_sig.get('sha256'),
                    )
                if (census_sig.get('unresolved') or census_sig.get('dynamic_calls')) and not entry.get('dependencies_audited'):
                    add_finding(
                        'REFUSE_UNRESOLVED_DEPENDENCY',
                        'signature has unresolved dependencies or dynamic calls without dependencies_audited=true',
                        unresolved=list(census_sig.get('unresolved') or ()),
                        dynamic_calls=list(census_sig.get('dynamic_calls') or ()),
                    )

    if 'obligations' not in entry or entry.get('obligations') is None:
        add_finding('REFUSE_ALLOWLIST_OBLIGATIONS_MISSING', 'SUPPORTED entry missing obligations declaration')
        return sorted(refusals), findings

    obligations = entry.get('obligations')
    if not isinstance(obligations, list):
        add_finding(
            'REFUSE_ALLOWLIST_OBLIGATIONS_MISSING',
            f'obligations must be a list, got {type(obligations).__name__}',
        )
        return sorted(refusals), findings

    if not obligations:
        add_finding(
            'REFUSE_ALLOWLIST_OBLIGATIONS_EMPTY',
            'empty obligations array is forbidden; inert effects require an audited inert obligation',
        )
        return sorted(refusals), findings

    witness_keys: set[str] | None = None
    if registered_witnesses is not None:
        raw_w = registered_witnesses.get('witnesses', registered_witnesses)
        if isinstance(raw_w, Mapping):
            witness_keys = set(raw_w.keys())

    seen_items: set[str] = set()
    kinds_seen: list[str] = []

    for idx, item in enumerate(obligations):
        if not isinstance(item, Mapping):
            add_finding('REFUSE_ALLOWLIST_OBLIGATIONS_SCHEMA', f'obligation[{idx}] must be an object', index=idx)
            continue
        okind = item.get('kind')
        if okind not in OBLIGATION_KINDS:
            add_finding(
                'REFUSE_ALLOWLIST_OBLIGATIONS_SCHEMA',
                f'obligation[{idx}] has unknown kind {okind!r}',
                index=idx,
                obligation_kind=okind,
            )
            continue
        kinds_seen.append(okind)
        canon_key = _canonical_json(dict(item))
        if canon_key in seen_items:
            add_finding('REFUSE_ALLOWLIST_OBLIGATIONS_SCHEMA', f'duplicate obligation at index {idx}', index=idx)
        seen_items.add(canon_key)

        item_keys = set(item.keys())

        if okind == 'slot':
            if kind != 'move':
                add_finding(
                    'REFUSE_ALLOWLIST_OBLIGATIONS_SCHEMA',
                    f'slot obligation is only valid on move entries, not {kind!r}',
                    index=idx,
                )
            if item_keys != _SLOT_KEYS:
                add_finding(
                    'REFUSE_ALLOWLIST_OBLIGATIONS_SCHEMA',
                    f'slot obligation keys must be {sorted(_SLOT_KEYS)}, got {sorted(item_keys)}',
                    index=idx,
                )
                continue
            b_list, c_list, role = item['branches'], item['contexts'], item['role']
            if not _is_nonempty_unique_str_list(b_list):
                add_finding('REFUSE_ALLOWLIST_OBLIGATIONS_SCHEMA', 'slot.branches must be a non-empty unique string list', index=idx)
                continue
            if not _is_nonempty_unique_str_list(c_list):
                add_finding('REFUSE_ALLOWLIST_OBLIGATIONS_SCHEMA', 'slot.contexts must be a non-empty unique string list', index=idx)
                continue
            if not _is_nonempty_str(role):
                add_finding('REFUSE_UNKNOWN_ROLE', 'slot.role must be a non-empty string', index=idx)
                continue
            for bname in b_list:
                bspec = branches_by_name.get(bname)
                if bspec is None:
                    add_finding('REFUSE_UNKNOWN_BRANCH', f'unknown branch {bname!r}', index=idx, branch=bname)
                    continue
                declared_ctx = set(bspec.get('contexts') or ())
                bad_ctx = [c for c in c_list if c not in declared_ctx]
                if bad_ctx:
                    add_finding(
                        'REFUSE_UNKNOWN_CONTEXT',
                        f'branch {bname!r} does not declare context(s) {bad_ctx}',
                        index=idx,
                        branch=bname,
                        contexts=bad_ctx,
                    )
                roles_map = _branch_roles_map(bspec)
                if role not in roles_map:
                    add_finding(
                        'REFUSE_UNKNOWN_ROLE',
                        f'branch {bname!r} does not declare active role {role!r}',
                        index=idx,
                        branch=bname,
                        role=role,
                    )
                else:
                    rspec = roles_map[role]
                    pred = row_predicates.get(rspec.get('predicate'), {})
                    if rspec.get('slot_mode', 'none') == 'none' and not _predicate_binds_token(pred, 'move', token):
                        add_finding(
                            'REFUSE_UNKNOWN_ROLE',
                            f'branch {bname!r} role {role!r} (slot_mode=none) does not bind move {token!r}',
                            index=idx,
                            branch=bname,
                            role=role,
                        )

        elif okind == 'holder':
            if item_keys != _HOLDER_KEYS:
                add_finding(
                    'REFUSE_ALLOWLIST_OBLIGATIONS_SCHEMA',
                    f'holder obligation keys must be {sorted(_HOLDER_KEYS)}, got {sorted(item_keys)}',
                    index=idx,
                )
                continue
            b_list = item['branches']
            c_list = item['contexts']
            role = item['role']
            mechanism = item['mechanism']
            rep = item['representative']
            if not _is_nonempty_unique_str_list(b_list):
                add_finding('REFUSE_ALLOWLIST_OBLIGATIONS_SCHEMA', 'holder.branches must be a non-empty unique string list', index=idx)
                continue
            if not _is_nonempty_unique_str_list(c_list):
                add_finding('REFUSE_ALLOWLIST_OBLIGATIONS_SCHEMA', 'holder.contexts must be a non-empty unique string list', index=idx)
                continue
            if not _is_nonempty_str(role):
                add_finding('REFUSE_UNKNOWN_ROLE', 'holder.role must be a non-empty string', index=idx)
                continue
            if not _is_nonempty_str(mechanism):
                add_finding('REFUSE_ALLOWLIST_OBLIGATIONS_SCHEMA', 'holder.mechanism must be a non-empty string', index=idx)

            slot_enumerating_branch = False
            for bname in b_list:
                bspec = branches_by_name.get(bname)
                if bspec is None:
                    add_finding('REFUSE_UNKNOWN_BRANCH', f'unknown branch {bname!r}', index=idx, branch=bname)
                    continue
                declared_ctx = set(bspec.get('contexts') or ())
                bad_ctx = [c for c in c_list if c not in declared_ctx]
                if bad_ctx:
                    add_finding(
                        'REFUSE_UNKNOWN_CONTEXT',
                        f'branch {bname!r} does not declare context(s) {bad_ctx}',
                        index=idx,
                        branch=bname,
                        contexts=bad_ctx,
                    )
                roles_map = _branch_roles_map(bspec)
                if role not in roles_map:
                    add_finding(
                        'REFUSE_UNKNOWN_ROLE',
                        f'branch {bname!r} does not declare active role {role!r} (benched or undeclared roles are forbidden)',
                        index=idx,
                        branch=bname,
                        role=role,
                    )
                else:
                    rspec = roles_map[role]
                    pred = row_predicates.get(rspec.get('predicate'), {})
                    if not _predicate_binds_token(pred, kind, token):
                        add_finding(
                            'REFUSE_UNKNOWN_ROLE',
                            f'branch {bname!r} role {role!r} predicate {rspec.get("predicate")!r} does not bind {kind}:{token}',
                            index=idx,
                            branch=bname,
                            role=role,
                            predicate=rspec.get('predicate'),
                        )
                    if rspec.get('slot_mode') in ('all', 'first'):
                        slot_enumerating_branch = True

            if rep is not None:
                if not isinstance(rep, Mapping) or set(rep.keys()) != _REPRESENTATIVE_KEYS:
                    add_finding(
                        'REFUSE_ALLOWLIST_REPRESENTATIVE_UNSUPPORTED',
                        f'holder.representative must be null or object with keys {sorted(_REPRESENTATIVE_KEYS)}',
                        index=idx,
                    )
                else:
                    if not _is_nonempty_str(rep.get('class')) or not _is_nonempty_str(rep.get('reason')):
                        add_finding(
                            'REFUSE_ALLOWLIST_REPRESENTATIVE_UNSUPPORTED',
                            'holder.representative requires non-empty class and reason',
                            index=idx,
                        )
                    if not _valid_selection_rule(rep.get('selection')):
                        add_finding(
                            'REFUSE_ALLOWLIST_REPRESENTATIVE_UNSUPPORTED',
                            'holder.representative.selection must be "first_variant_id" or "pinned:<variant_id>"',
                            index=idx,
                            selection=rep.get('selection'),
                        )
                exhaustive_hits = [b for b in b_list if b in EXHAUSTIVE_HOLDER_BRANCHES]
                if exhaustive_hits or slot_enumerating_branch:
                    add_finding(
                        'REFUSE_ALLOWLIST_REPRESENTATIVE_UNSUPPORTED',
                        'representative exemption is forbidden on exhaustive holder or slot-enumerating branches',
                        index=idx,
                        branches=exhaustive_hits or list(b_list),
                    )

        elif okind == 'fixed':
            if not (_FIXED_REQUIRED_KEYS <= item_keys <= _FIXED_ALLOWED_KEYS):
                add_finding(
                    'REFUSE_ALLOWLIST_OBLIGATIONS_SCHEMA',
                    f'fixed obligation keys must be {sorted(_FIXED_REQUIRED_KEYS)} (optional: predicates), got {sorted(item_keys)}',
                    index=idx,
                )
                continue
            tmpl, ctx, witness = item['template'], item['context'], item['semantic_witness']
            if not _is_nonempty_str(tmpl):
                add_finding('REFUSE_UNKNOWN_BRANCH', 'fixed.template must be a non-empty branch name', index=idx)
                continue
            bspec = branches_by_name.get(tmpl)
            if bspec is None:
                add_finding('REFUSE_UNKNOWN_BRANCH', f'unknown fixed template branch {tmpl!r}', index=idx, branch=tmpl)
                continue
            if not _is_nonempty_str(ctx) or ctx not in set(bspec.get('contexts') or ()):
                add_finding(
                    'REFUSE_UNKNOWN_CONTEXT',
                    f'fixed template branch {tmpl!r} does not declare context {ctx!r}',
                    index=idx,
                    branch=tmpl,
                    context=ctx,
                )
                continue
            expected_witness = template_of(tmpl, ctx)
            if not _is_nonempty_str(witness) or witness != expected_witness:
                add_finding(
                    'REFUSE_ALLOWLIST_FIXED_WITNESS',
                    f'fixed.semantic_witness must equal canonical witness {expected_witness!r}, got {witness!r}',
                    index=idx,
                    branch=tmpl,
                    context=ctx,
                    expected_witness=expected_witness,
                    observed_witness=witness,
                )
            elif witness_keys is not None and (scope_set is None or (tmpl, ctx) in scope_set) and witness not in witness_keys:
                add_finding(
                    'REFUSE_ALLOWLIST_FIXED_WITNESS',
                    f'fixed.semantic_witness {witness!r} is not present in registered witnesses',
                    index=idx,
                    branch=tmpl,
                    context=ctx,
                    witness=witness,
                )
            if 'predicates' in item and not _is_nonempty_unique_str_list(item['predicates']):
                add_finding(
                    'REFUSE_ALLOWLIST_OBLIGATIONS_SCHEMA',
                    'fixed.predicates must be a non-empty list of unique non-empty strings',
                    index=idx,
                )

        elif okind == 'closed':
            if item_keys != _CLOSED_KEYS:
                add_finding(
                    'REFUSE_ALLOWLIST_OBLIGATIONS_SCHEMA',
                    f'closed obligation keys must be {sorted(_CLOSED_KEYS)}, got {sorted(item_keys)}',
                    index=idx,
                )
                continue
            cname = item['closure']
            if not _is_nonempty_str(cname) or cname not in closure_names:
                add_finding(
                    'REFUSE_UNKNOWN_CLOSURE',
                    f'unknown absence closure {cname!r}',
                    index=idx,
                    closure=cname,
                )

        elif okind == 'inert':
            if kind == 'move':
                add_finding(
                    'REFUSE_ALLOWLIST_INERT_UNAUDITED',
                    'inert disposition is forbidden on move entries (every move occupies a PP slot)',
                    index=idx,
                )
            if item_keys != _INERT_KEYS:
                add_finding(
                    'REFUSE_ALLOWLIST_INERT_UNAUDITED',
                    f'inert obligation keys must be {sorted(_INERT_KEYS)}, got {sorted(item_keys)}',
                    index=idx,
                )
                continue
            if not _is_nonempty_str(item.get('reason')):
                add_finding('REFUSE_ALLOWLIST_INERT_UNAUDITED', 'inert.reason must be a non-empty audited reason', index=idx)
            sig_sha = item.get('signature_sha256')
            if not _is_hex64(sig_sha) or sig_sha != entry_sig:
                add_finding(
                    'REFUSE_ALLOWLIST_INERT_UNAUDITED',
                    'inert.signature_sha256 must be a 64-hex digest matching entry.signature_sha256',
                    index=idx,
                    inert_signature=sig_sha,
                    entry_signature=entry_sig,
                )
            cc = item.get('carrier_census')
            if not isinstance(cc, Mapping) or not (_CARRIER_CENSUS_REQUIRED_KEYS <= set(cc.keys()) <= _CARRIER_CENSUS_ALLOWED_KEYS):
                add_finding(
                    'REFUSE_ALLOWLIST_INERT_UNAUDITED',
                    f'inert.carrier_census must be an object with keys {sorted(_CARRIER_CENSUS_REQUIRED_KEYS)} '
                    '(optional: census_identity_sha256)',
                    index=idx,
                )
            else:
                count = cc.get('carrier_count')
                vhash = cc.get('carrier_variant_ids_sha256')
                if not isinstance(count, int) or isinstance(count, bool) or count < 0:
                    add_finding('REFUSE_ALLOWLIST_INERT_UNAUDITED', 'inert.carrier_census.carrier_count must be a non-negative int', index=idx)
                if not _is_hex64(vhash):
                    add_finding('REFUSE_ALLOWLIST_INERT_UNAUDITED', 'inert.carrier_census.carrier_variant_ids_sha256 must be a 64-hex sha256', index=idx)
                if 'census_identity_sha256' in cc and not _is_hex64(cc.get('census_identity_sha256')):
                    add_finding('REFUSE_ALLOWLIST_INERT_UNAUDITED', 'inert.carrier_census.census_identity_sha256 must be a 64-hex sha256', index=idx)
                if census is not None and scope_set is None:
                    actual_rows = _token_carrier_rows(census, kind, token)
                    actual_vids = [r['variant_id'] for r in actual_rows]
                    actual_count = len(actual_vids)
                    actual_hash = carrier_variant_ids_sha256(actual_vids)
                    if count != actual_count or vhash != actual_hash:
                        add_finding(
                            'REFUSE_ALLOWLIST_INERT_UNAUDITED',
                            'inert.carrier_census does not match census carrier rows',
                            index=idx,
                            declared_count=count,
                            actual_count=actual_count,
                            declared_sha256=vhash,
                            actual_sha256=actual_hash,
                        )
                    if 'census_identity_sha256' in cc:
                        census_id = (census.get('identity') or {}).get('sha256')
                        if census_id is not None and cc['census_identity_sha256'] != census_id:
                            add_finding(
                                'REFUSE_ALLOWLIST_INERT_UNAUDITED',
                                'inert.carrier_census.census_identity_sha256 does not match census identity',
                                index=idx,
                                declared=cc['census_identity_sha256'],
                                actual=census_id,
                            )
            if census_sig is not None:
                own_bad = sorted(set(census_sig.get('calls') or ()) & INERT_FORBIDDEN_CALLS)
                if own_bad:
                    add_finding(
                        'REFUSE_ALLOWLIST_INERT_UNAUDITED',
                        f'inert token own handlers contain PP-sensitive call(s): {own_bad}',
                        index=idx,
                        calls=own_bad,
                    )
                dep_bad = sorted(set(census_sig.get('dependency_calls') or ()) & INERT_FORBIDDEN_CALLS)
                if dep_bad and not entry.get('dependencies_audited'):
                    add_finding(
                        'REFUSE_ALLOWLIST_INERT_UNAUDITED',
                        f'inert token dependency_calls contain PP-sensitive call(s) without dependencies_audited=true: {dep_bad}',
                        index=idx,
                        dependency_calls=dep_bad,
                    )

    if 'inert' in kinds_seen and len(obligations) > 1:
        add_finding(
            'REFUSE_ALLOWLIST_OBLIGATIONS_SCHEMA',
            'inert obligation must be the sole obligation on an entry (cannot mix inert with non-inert)',
        )

    return sorted(refusals), findings


def validate_allowlist_obligations(
    allowlist_doc: Mapping,
    branch_spec: Mapping,
    *,
    census: Mapping | None = None,
    registered_witnesses: Mapping | None = None,
    scope: Iterable[tuple[str, str]] | None = None,
    qualifying: bool = False,
) -> dict:
    """Validate every entry of an allowlist document against ``branch_spec`` (and optionally ``census``).

    Returns ``{'valid': bool, 'refusals': [...], 'findings': [...]}``.
    """
    scope_set = _normalize_scope(scope, qualifying=qualifying)
    refusals: set[str] = set()
    findings: list[dict] = []

    if allowlist_doc.get('schema') not in ALLOWLIST_SCHEMAS:
        refusals.add('REFUSE_ALLOWLIST_OBLIGATIONS_SCHEMA')
        findings.append({
            'refusal': 'REFUSE_ALLOWLIST_OBLIGATIONS_SCHEMA',
            'why': f'unsupported allowlist schema {allowlist_doc.get("schema")!r}',
        })
        return {'valid': False, 'refusals': sorted(refusals), 'findings': findings}

    entries = allowlist_doc.get('entries')
    if not isinstance(entries, list):
        refusals.add('REFUSE_ALLOWLIST_OBLIGATIONS_SCHEMA')
        findings.append({'refusal': 'REFUSE_ALLOWLIST_OBLIGATIONS_SCHEMA', 'why': 'allowlist entries must be a list'})
        return {'valid': False, 'refusals': sorted(refusals), 'findings': findings}

    by_sig: dict[str, Mapping] = {}
    for entry in entries:
        if not isinstance(entry, Mapping):
            refusals.add('REFUSE_ALLOWLIST_OBLIGATIONS_SCHEMA')
            findings.append({'refusal': 'REFUSE_ALLOWLIST_OBLIGATIONS_SCHEMA', 'why': 'entry must be an object'})
            continue
        sig = entry.get('signature_sha256')
        if not _is_hex64(sig):
            refusals.add('REFUSE_ALLOWLIST_OBLIGATIONS_SCHEMA')
            findings.append({
                'kind': entry.get('kind'),
                'id': entry.get('id'),
                'refusal': 'REFUSE_ALLOWLIST_OBLIGATIONS_SCHEMA',
                'why': f'invalid signature_sha256 {sig!r}',
            })
        elif sig in by_sig:
            refusals.add('REFUSE_ALLOWLIST_OBLIGATIONS_SCHEMA')
            findings.append({
                'kind': entry.get('kind'),
                'id': entry.get('id'),
                'refusal': 'REFUSE_ALLOWLIST_OBLIGATIONS_SCHEMA',
                'why': f'duplicate signature_sha256 {sig}',
            })
        else:
            by_sig[sig] = entry

        e_refusals, e_findings = validate_entry_obligations(
            entry,
            branch_spec,
            census=census,
            registered_witnesses=registered_witnesses,
            scope=scope_set,
        )
        refusals.update(e_refusals)
        findings.extend(e_findings)

    # When census is supplied, verify every generated token (rows > 0, or struggle) resolves to an audited entry.
    if census is not None:
        tokens_map = census.get('tokens') or {}
        for group, kind in (('moves', 'move'), ('abilities', 'ability'), ('items', 'item')):
            for token, c_entry in sorted((tokens_map.get(group) or {}).items()):
                if not c_entry.get('rows') and token != 'struggle':
                    continue
                sig = c_entry.get('signature')
                if sig is None:
                    refusals.add('REFUSE_UNKNOWN_SIGNATURE')
                    findings.append({'kind': kind, 'id': token, 'refusal': 'REFUSE_UNKNOWN_SIGNATURE', 'why': 'unresolved token'})
                    continue
                audited = by_sig.get(sig.get('sha256'))
                if audited is None:
                    refusals.add('REFUSE_UNKNOWN_SIGNATURE')
                    findings.append({
                        'kind': kind,
                        'id': token,
                        'refusal': 'REFUSE_UNKNOWN_SIGNATURE',
                        'signature': sig.get('sha256'),
                        'why': 'no allowlist entry for census signature',
                    })
                    continue
                if audited.get('kind') != kind or audited.get('id') != token:
                    refusals.add('REFUSE_UNKNOWN_SIGNATURE')
                    findings.append({
                        'kind': kind,
                        'id': token,
                        'refusal': 'REFUSE_UNKNOWN_SIGNATURE',
                        'why': f"signature audited as {audited.get('kind')}:{audited.get('id')}",
                    })

    return {
        'valid': not refusals,
        'refusals': sorted(refusals),
        'findings': findings,
    }


# ------------------------------------------------------------------------------------------------ independent absence closures
def _token_rows(census: Mapping, group: str, token: str) -> int:
    return int((((census.get('tokens') or {}).get(group) or {}).get(token) or {}).get('rows', 0))


def _row_moves(row: Mapping) -> set[str]:
    return {canonical_real_move_id(m) for m in (row.get('moves') or ())}


def _count_rows(rows: Sequence[Mapping], predicate) -> int:
    return sum(1 for row in rows if predicate(row))


def _reachable_moves(rows: Sequence[Mapping]) -> set[str]:
    return {m for row in rows for m in _row_moves(row)}


def _other_ability_transfer_moves(
    census: Mapping,
    spec: Mapping,
    foe_pressure_targets: frozenset[str],
) -> list[str]:
    named = set(spec.get('transfer_moves') or ())
    found: set[str] = set()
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
        classes = _raw_signature_classes(sig, foe_pressure_targets)
        calls = set(sig.get('calls') or ())
        if 'ability:transfer' in classes or bool(calls & {'set_ability', 'skill_swap'}):
            found.add(canonical)
    for row in census.get('rows') or ():
        for move in _row_moves(row):
            if move in named:
                found.add(move)
    return sorted(found)


def _caller_hits(census: Mapping, rows: Sequence[Mapping], callers: Sequence[str]) -> list[str]:
    row_moves = _reachable_moves(rows)
    return sorted(c for c in callers if _token_rows(census, 'moves', c) > 0 or c in row_moves)


def _matches_block(mapping: Mapping, block: Mapping) -> bool:
    field = block['field']
    if field not in mapping:
        return False
    value = mapping[field]
    if block.get('truthy'):
        return bool(value)
    return value == block.get('value')


def evaluate_absence_closure(
    name: str,
    census: Mapping,
    spec: Mapping,
    *,
    registration: Mapping | None = None,
) -> dict:
    """Independently evaluate one named closure from ``branch_spec`` against ``census`` (and ``registration``)."""
    rows = list(census.get('rows') or ())
    foe_pressure_targets = frozenset(spec.get('foe_pressure_targets') or ())
    closure_spec = (spec.get('absence_closures') or {}).get(name) or (spec.get('absent_effects') or {}).get(name)
    if closure_spec is None:
        raise ValueError(f'unknown absence closure {name!r}')

    kind = closure_spec['kind']
    random_callers = list(spec.get('random_callers') or ())
    caller_hits = _caller_hits(census, rows, random_callers)
    caller_rows = _count_rows(rows, lambda r: bool(_row_moves(r) & set(caller_hits)))
    other_transfers = _other_ability_transfer_moves(census, spec, foe_pressure_targets)
    other_transfer_rows = _count_rows(rows, lambda r: bool(_row_moves(r) & set(other_transfers)))

    evidence: dict[str, Any]
    routes: list[str] = []

    if kind == 'primary_blocked_ability':
        ability = closure_spec['ability']
        block = closure_spec['primary_block']
        fallback_moves = set(closure_spec.get('fallback_moves') or ())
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
        ability_rows = max(_token_rows(census, 'abilities', ability), _count_rows(rows, lambda r: r.get('ability') == ability))
        primary_row_count = _count_rows(rows, lambda r: bool(_row_moves(r) & set(primary_hits)))
        all_callers = random_callers + list(spec.get('extra_move_callers') or ())
        pb_callers = _caller_hits(census, rows, all_callers)
        pb_caller_rows = _count_rows(rows, lambda r: bool(_row_moves(r) & set(pb_callers)))
        if primary_hits:
            routes.append(f'primary-blocked move generated for {ability}: {primary_hits}')
        for caller in pb_callers:
            routes.append(f'{caller} can reach a move blocked by {ability}')
        evidence = {
            'fillers': 0,
            'ability_rows': ability_rows,
            'blocked_primary_moves': primary_hits,
            'blocked_primary_rows': primary_row_count,
            'blocked_secondary_only': secondary_hits,
            'random_caller_rows': pb_caller_rows,
        }

    elif kind == 'foeside_without_mustpressure':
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
                pcls = _raw_pressure_class(_move_signature(census, m), foe_pressure_targets)
                if pcls == 'mustpressure':
                    foe_side_moves.append([m, True])
                elif pcls == 'none(foeSide)':
                    foe_side_moves.append([m, False])
                    without_mp.append(m)
        without_rows = _count_rows(rows, lambda r: bool(_row_moves(r) & set(without_mp)))
        if without_mp:
            routes.append(f'foeSide move without mustpressure generated: {without_mp}')
        evidence = {
            'fillers': 0,
            'foe_side_moves': foe_side_moves,
            'foe_side_without_mustpressure': without_mp,
            'foe_side_without_mustpressure_rows': without_rows,
        }

    elif kind == 'curse_ghost':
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
        if ghost_with_curse:
            routes.append(f'native Ghost with Curse ({ghost_with_curse} rows)')
        if cc_with_curse:
            routes.append(f'Color Change carrier with Curse ({cc_with_curse} rows)')
        if trace_with_curse and cc_rows:
            routes.append(f'Trace carrier with Curse ({trace_with_curse} rows) can copy Color Change ({cc_rows} rows)')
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

    elif kind == 'acquired_pressure_loss_transform':
        pressure_rows = _count_rows(rows, lambda r: r.get('ability') == 'pressure')
        transform_rows = _count_rows(rows, lambda r: 'transform' in _row_moves(r))
        pressure_with_transform = _count_rows(rows, lambda r: r.get('ability') == 'pressure' and 'transform' in _row_moves(r))
        trace_rows = _count_rows(rows, lambda r: r.get('ability') == 'trace')
        trace_with_transform = _count_rows(rows, lambda r: r.get('ability') == 'trace' and 'transform' in _row_moves(r))
        pressure_with_transfer = _count_rows(rows, lambda r: r.get('ability') == 'pressure' and bool(_row_moves(r) & set(other_transfers)))
        if pressure_with_transform:
            routes.append(f'Pressure holder with Transform ({pressure_with_transform} rows)')
        if trace_with_transform and pressure_rows:
            routes.append(f'Trace carrier with Transform ({trace_with_transform} rows) can acquire Pressure ({pressure_rows} rows)')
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

    elif kind == 'acquired_pressure_forced_exit':
        phazing = set(closure_spec.get('phazing_moves') or ('roar', 'whirlwind'))
        pressure_rows = _count_rows(rows, lambda r: r.get('ability') == 'pressure')
        transform_rows = _count_rows(rows, lambda r: 'transform' in _row_moves(r))
        phazing_rows = _count_rows(rows, lambda r: bool(_row_moves(r) & phazing))
        pressure_with_phazing = _count_rows(rows, lambda r: r.get('ability') == 'pressure' and bool(_row_moves(r) & phazing))
        trace_rows = _count_rows(rows, lambda r: r.get('ability') == 'trace')
        trace_with_phazing = _count_rows(rows, lambda r: r.get('ability') == 'trace' and bool(_row_moves(r) & phazing))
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

    elif kind == 'attract_source_baton_pass':
        cc_rows = _count_rows(rows, lambda r: r.get('ability') == 'cutecharm')
        trace_rows = _count_rows(rows, lambda r: r.get('ability') == 'trace')
        bp_rows = _count_rows(rows, lambda r: 'batonpass' in _row_moves(r))
        cc_with_bp = _count_rows(rows, lambda r: r.get('ability') == 'cutecharm' and 'batonpass' in _row_moves(r))
        trace_with_bp = _count_rows(rows, lambda r: r.get('ability') == 'trace' and 'batonpass' in _row_moves(r))
        attract_rows = max(_token_rows(census, 'moves', 'attract'), _count_rows(rows, lambda r: 'attract' in _row_moves(r)))
        if cc_with_bp:
            routes.append(f'Cute Charm holder carries Baton Pass ({cc_with_bp} rows)')
        if trace_with_bp and cc_rows:
            routes.append(f'Trace holder carries Baton Pass ({trace_with_bp} rows) and can copy Cute Charm ({cc_rows} rows)')
        if attract_rows:
            routes.append(f'Attract is generated ({attract_rows} rows)')
        if other_transfers and cc_rows and bp_rows:
            routes.append(f'ability-transfer move {other_transfers} can place Cute Charm onto a Baton Pass holder')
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

    elif kind == 'direct_move':
        move = closure_spec['move']
        move_rows = max(_token_rows(census, 'moves', move), _count_rows(rows, lambda r: move in _row_moves(r)))
        if move_rows:
            routes.append(f'{move} is generated ({move_rows} rows)')
        for caller in caller_hits:
            routes.append(f'{caller} can call {move}')
        evidence = {'move_rows': move_rows, 'random_caller_rows': caller_rows}

    else:
        raise ValueError(f'unknown absence closure kind {kind!r} for {name!r}')

    # Attach branch contexts if this closure is a branch closure.
    branches_by_name, _ = _spec_index(spec)
    comp_ev = dict(evidence)
    if name in branches_by_name:
        comp_ev['contexts'] = list(branches_by_name[name].get('contexts') or ())

    reg_issues: list[str] = []
    if registration is not None:
        reg_absent = registration.get('absent') or {}
        if name not in reg_absent:
            reg_issues.append(f'closure {name!r} is not present in registration.absent')
        elif isinstance(reg_absent[name], Mapping):
            for k, v in reg_absent[name].items():
                if comp_ev.get(k) != v:
                    reg_issues.append(f'registration evidence mismatch on {k!r}: registered={v!r}, computed={comp_ev.get(k)!r}')

    return {
        'closure': name,
        'closed': (not routes) and (not reg_issues),
        'reopened_routes': routes,
        'evidence': evidence,
        'registration_issues': reg_issues,
    }


# ------------------------------------------------------------------------------------------------ independent branch assignments & impossibility
def _derive_branch_assignments(
    branch_spec: Mapping,
    rows: Sequence[Mapping],
    census: Mapping,
    spec: Mapping,
    foe_pressure_targets: frozenset[str],
) -> list[tuple[tuple[str, str, str | None], ...]]:
    roles = branch_spec.get('roles') or ()
    if not roles:
        return [()]
    role_choices: list[list[tuple[str, str, str | None]]] = []
    for role_spec in roles:
        role_name = role_spec['role']
        predicate = spec['row_predicates'][role_spec['predicate']]
        slot_mode = role_spec.get('slot_mode', 'none')
        slot_rule_name = role_spec.get('slot_rule')
        slot_rule = spec['slot_rules'][slot_rule_name] if slot_rule_name else None
        options: list[tuple[str, str, str | None]] = []
        for row in rows:
            if _explain_row_predicate_mismatch(row, predicate, census, spec, foe_pressure_targets):
                continue
            vid = row['variant_id']
            if slot_mode == 'none':
                options.append((role_name, vid, None))
            elif slot_mode == 'all':
                if slot_rule is None:
                    raise ValueError(f"role {role_name!r} on {branch_spec['name']!r} missing slot_rule")
                seen_moves: set[str] = set()
                for raw_move in row.get('moves') or ():
                    if not _explain_slot_rule_mismatch(row, raw_move, slot_rule, census, foe_pressure_targets):
                        canonical = canonical_real_move_id(raw_move)
                        if canonical not in seen_moves:
                            seen_moves.add(canonical)
                            options.append((role_name, vid, canonical))
            elif slot_mode == 'first':
                if slot_rule is None:
                    raise ValueError(f"role {role_name!r} on {branch_spec['name']!r} missing slot_rule")
                for raw_move in row.get('moves') or ():
                    if not _explain_slot_rule_mismatch(row, raw_move, slot_rule, census, foe_pressure_targets):
                        options.append((role_name, vid, canonical_real_move_id(raw_move)))
                        break
            else:
                raise ValueError(f'unknown slot_mode {slot_mode!r}')
        role_choices.append(options)

    assignments: list[tuple[tuple[str, str, str | None], ...]] = [()]
    for choices in role_choices:
        assignments = [prefix + (choice,) for prefix in assignments for choice in choices]
    return assignments


def _check_impossible(
    branch_spec: Mapping,
    context: str,
    assignment: tuple[tuple[str, str, str | None], ...],
    rows_by_vid: Mapping[str, Mapping],
    census: Mapping,
    spec: Mapping,
    foe_pressure_targets: frozenset[str],
) -> dict | None:
    branch_name = branch_spec['name']
    by_role = {role: (vid, move) for role, vid, move in assignment}
    preserves = branch_spec.get('preserves_role_ability') or {}
    for rule in spec.get('impossible_rules') or ():
        if rule.get('branch') != branch_name:
            continue
        rule_name = rule.get('name')
        target_role = rule.get('role')
        if not rule_name or target_role not in by_role:
            continue
        if rule.get('require_preserved_ability') and not preserves.get(target_role, False):
            continue
        vid, move = by_role[target_role]
        row = rows_by_vid.get(vid)
        if row is None:
            continue
        if _explain_row_predicate_mismatch(row, rule.get('row_predicate') or {}, census, spec, foe_pressure_targets):
            continue
        if 'moves_any' in rule and (move is None or canonical_real_move_id(move) not in rule['moves_any']):
            continue
        if 'moves_none' in rule and move is not None and canonical_real_move_id(move) in rule['moves_none']:
            continue
        if 'move_priority_gt' in rule:
            if move is None:
                continue
            sig = _move_signature(census, move)
            prio = int(((sig.get('facts') or {}).get('priority')) or 0)
            if not (prio > rule['move_priority_gt']):
                continue
        return {
            'rule': rule_name,
            'key': (branch_name, context, assignment),
            'row_ids': [vid],
        }
    return None


# ------------------------------------------------------------------------------------------------ obligation inventory
def derive_obligation_inventory(
    census: Mapping,
    branch_spec: Mapping,
    allowlist_doc: Mapping,
    *,
    registration: Mapping | None = None,
    by_token: Mapping[tuple[str, str], Any] | None = None,
    registered_witnesses: Mapping | None = None,
    scope: Iterable[tuple[str, str]] | None = None,
    qualifying: bool = False,
) -> dict:
    """Derive the independent allowlist obligation inventory from census, branch_spec, and allowlist.

    Evaluates all predicates from raw census facts (never production ``signature['classes']``),
    selects registered representatives deterministically over ``census['rows']`` order before
    execution, evaluates absence closures independently, and refuses vacuous slot/holder discharge.

    When ``scope`` (a collection of ``(branch, context)`` pairs, diagnostic subset runs ONLY) is
    provided, obligations outside ``scope`` are recorded under ``out_of_scope`` (never discharged
    and never counted as missing), and tokens whose obligations are all out of scope are recorded
    under ``out_of_scope_tokens`` rather than refused. ``scope`` is forbidden when ``qualifying=True``.
    """
    scope_set = _normalize_scope(scope, qualifying=qualifying)
    validation = validate_allowlist_obligations(
        allowlist_doc,
        branch_spec,
        census=census,
        registered_witnesses=registered_witnesses,
        scope=scope_set,
        qualifying=qualifying,
    )
    branches_by_name, _ = _spec_index(branch_spec)
    rows = list(census.get('rows') or ())
    rows_by_vid = {r['variant_id']: r for r in rows}
    foe_pressure_targets = frozenset(branch_spec.get('foe_pressure_targets') or ())

    entries_by_sig = {
        e['signature_sha256']: e
        for e in (allowlist_doc.get('entries') or ())
        if isinstance(e, Mapping) and 'signature_sha256' in e
    }

    # Pre-derive branch assignments lazily per branch name.
    branch_assignments_cache: dict[str, list[tuple[tuple[str, str, str | None], ...]]] = {}

    def get_branch_assignments(bname: str) -> list[tuple[tuple[str, str, str | None], ...]]:
        if bname not in branch_assignments_cache:
            branch_assignments_cache[bname] = _derive_branch_assignments(
                branches_by_name[bname], rows, census, branch_spec, foe_pressure_targets
            )
        return branch_assignments_cache[bname]

    expected_units: list[dict] = []
    vacuous: list[dict] = []
    closed_evals: list[dict] = []
    inert_evals: list[dict] = []
    out_of_scope: list[dict] = []
    out_of_scope_tokens: list[list[str]] = []
    representatives: list[dict] = []
    excluded_raw_facts: list[dict] = []
    tokens_checked: list[tuple[str, str]] = []
    extra_refusals: set[str] = set(validation['refusals'])

    # Collect generated supported tokens from census in deterministic order.
    supported_tokens: list[tuple[str, str, Mapping, Mapping]] = []
    tokens_map = census.get('tokens') or {}
    for group, kind in (('moves', 'move'), ('abilities', 'ability'), ('items', 'item')):
        for token, c_entry in sorted((tokens_map.get(group) or {}).items()):
            if not c_entry.get('rows') and token != 'struggle':
                continue
            sig = c_entry.get('signature')
            if not sig:
                continue
            entry = entries_by_sig.get(sig.get('sha256'))
            if entry is None or entry.get('verdict') != 'SUPPORTED':
                continue
            if entry.get('kind') != kind or entry.get('id') != token:
                continue
            supported_tokens.append((kind, token, entry, sig))

    for kind, token, entry, sig in supported_tokens:
        tokens_checked.append((kind, token))
        obligations = entry.get('obligations')
        if not isinstance(obligations, list) or not obligations:
            vacuous.append({
                'id': f'missing_decl:{kind}:{token}',
                'obligation_kind': 'missing',
                'token_kind': kind,
                'token': token,
                'reason': 'SUPPORTED entry has missing or empty obligations declaration',
            })
            continue

        carrier_rows = _token_carrier_rows(census, kind, token)
        carrier_vids = [r['variant_id'] for r in carrier_rows]

        # Pre-evaluate closed obligations for this token so non-vacuity checks know what is closed.
        token_in_scope_count = 0
        token_out_of_scope_count = 0
        token_closed_ok: list[str] = []
        for idx, item in enumerate(obligations):
            if not isinstance(item, Mapping) or item.get('kind') != 'closed':
                continue
            cname = item.get('closure')
            if scope_set is not None and not any(b == cname for b, _ in scope_set):
                out_of_scope.append({
                    'id': f'out_of_scope:closed:{kind}:{token}:{cname}',
                    'obligation_kind': 'closed',
                    'token_kind': kind,
                    'token': token,
                    'closure': cname,
                })
                token_out_of_scope_count += 1
                continue
            token_in_scope_count += 1
            if not _is_nonempty_str(cname) or (
                cname not in (branch_spec.get('absence_closures') or ())
                and cname not in (branch_spec.get('absent_effects') or ())
            ):
                vacuous.append({
                    'id': f'closed:{kind}:{token}:idx{idx}:{cname}',
                    'obligation_kind': 'closed',
                    'token_kind': kind,
                    'token': token,
                    'closure': cname,
                    'reason': f'unknown absence closure {cname!r}',
                })
                continue
            ev = evaluate_absence_closure(cname, census, branch_spec, registration=registration)
            record = {
                'id': f'closed:{kind}:{token}:{cname}',
                'obligation_kind': 'closed',
                'token_kind': kind,
                'token': token,
                **ev,
            }
            closed_evals.append(record)
            if ev['closed']:
                token_closed_ok.append(cname)

        slot_items_present = False
        slot_oos_present = False
        slot_covered_vids: set[str] = set()
        seen_expected_ids: set[str] = set()

        def emit_expected(unit_ob: dict) -> None:
            uid = unit_ob['id']
            if uid not in seen_expected_ids:
                seen_expected_ids.add(uid)
                expected_units.append(unit_ob)

        for idx, item in enumerate(obligations):
            if not isinstance(item, Mapping):
                continue
            okind = item.get('kind')

            if okind == 'slot':
                b_list = item.get('branches') or ()
                c_list = item.get('contexts') or ()
                role_name = item.get('role')
                scoped_c_by_branch: dict[str, list[str]] = {}
                for bname in b_list:
                    in_c = []
                    for ctx in c_list:
                        if scope_set is not None and (bname, ctx) not in scope_set:
                            out_of_scope.append({
                                'id': f'out_of_scope:slot:{kind}:{token}:{bname}:{ctx}',
                                'obligation_kind': 'slot',
                                'token_kind': kind,
                                'token': token,
                                'branch': bname,
                                'context': ctx,
                            })
                            token_out_of_scope_count += 1
                            slot_oos_present = True
                        else:
                            in_c.append(ctx)
                    if in_c:
                        scoped_c_by_branch[bname] = in_c
                if not scoped_c_by_branch:
                    continue
                slot_items_present = True
                token_in_scope_count += sum(len(v) for v in scoped_c_by_branch.values())
                item_matched_count = 0

                for bname in b_list:
                    active_c_list = scoped_c_by_branch.get(bname)
                    if not active_c_list:
                        continue
                    bspec = branches_by_name.get(bname)
                    if bspec is None:
                        continue
                    roles_map = _branch_roles_map(bspec)
                    if role_name not in roles_map:
                        continue
                    rspec = roles_map[role_name]
                    pred = branch_spec['row_predicates'][rspec['predicate']]
                    slot_mode = rspec.get('slot_mode', 'none')
                    slot_rule = branch_spec['slot_rules'].get(rspec.get('slot_rule'))
                    all_branch_assignments = get_branch_assignments(bname)

                    for row in carrier_rows:
                        vid = row['variant_id']
                        row_reasons = _explain_row_predicate_mismatch(row, pred, census, branch_spec, foe_pressure_targets)
                        if row_reasons:
                            excluded_raw_facts.append({
                                'token_kind': kind,
                                'token': token,
                                'obligation_index': idx,
                                'branch': bname,
                                'role': role_name,
                                'variant_id': vid,
                                'reasons': row_reasons,
                            })
                            continue

                        if slot_mode == 'none':
                            if not _predicate_binds_token(pred, 'move', token):
                                excluded_raw_facts.append({
                                    'token_kind': kind,
                                    'token': token,
                                    'obligation_index': idx,
                                    'branch': bname,
                                    'role': role_name,
                                    'variant_id': vid,
                                    'reasons': [f'role {role_name!r} predicate {rspec["predicate"]!r} does not bind move {token!r}'],
                                })
                                continue
                            matching_assignments = [
                                a for a in all_branch_assignments
                                if any(r == role_name and v == vid and m is None for r, v, m in a)
                            ]
                            if not matching_assignments:
                                excluded_raw_facts.append({
                                    'token_kind': kind,
                                    'token': token,
                                    'obligation_index': idx,
                                    'branch': bname,
                                    'role': role_name,
                                    'variant_id': vid,
                                    'reasons': [f'no full branch assignment exists for {bname} with ({role_name}, {vid})'],
                                })
                                continue
                            slot_covered_vids.add(vid)
                            for ctx in active_c_list:
                                if ctx not in set(bspec.get('contexts') or ()):
                                    continue
                                for a in matching_assignments:
                                    item_matched_count += 1
                                    imp = _check_impossible(bspec, ctx, a, rows_by_vid, census, branch_spec, foe_pressure_targets)
                                    emit_expected({
                                        'id': f'slot:{kind}:{token}:{bname}:{ctx}:{_assignment_str(a)}',
                                        'obligation_kind': 'slot',
                                        'token_kind': kind,
                                        'token': token,
                                        'branch': bname,
                                        'context': ctx,
                                        'role': role_name,
                                        'carrier_variant_id': vid,
                                        'move': None,
                                        'assignment': [list(t) for t in a],
                                        'unit_role': 'population',
                                        'expected_impossible': imp,
                                    })

                        elif _predicate_binds_token(pred, 'move', token) and token in set((slot_rule or {}).get('moves_none') or ()):
                            # Caller-slot branch (e.g. CALLER_SLEEPTALK_* where row carries sleeptalk and slot is called move).
                            matching_assignments = [
                                a for a in all_branch_assignments
                                if any(r == role_name and v == vid and m is not None for r, v, m in a)
                            ]
                            if not matching_assignments:
                                excluded_raw_facts.append({
                                    'token_kind': kind,
                                    'token': token,
                                    'obligation_index': idx,
                                    'branch': bname,
                                    'role': role_name,
                                    'variant_id': vid,
                                    'reasons': [f'no called move on {vid} satisfied slot_rule {rspec.get("slot_rule")!r}'],
                                })
                                continue
                            slot_covered_vids.add(vid)
                            for ctx in active_c_list:
                                if ctx not in set(bspec.get('contexts') or ()):
                                    continue
                                for a in matching_assignments:
                                    bound_move = next(m for r, v, m in a if r == role_name and v == vid)
                                    item_matched_count += 1
                                    imp = _check_impossible(bspec, ctx, a, rows_by_vid, census, branch_spec, foe_pressure_targets)
                                    emit_expected({
                                        'id': f'slot:{kind}:{token}:{bname}:{ctx}:{_assignment_str(a)}',
                                        'obligation_kind': 'slot',
                                        'token_kind': kind,
                                        'token': token,
                                        'branch': bname,
                                        'context': ctx,
                                        'role': role_name,
                                        'carrier_variant_id': vid,
                                        'move': bound_move,
                                        'assignment': [list(t) for t in a],
                                        'unit_role': 'population',
                                        'expected_impossible': imp,
                                    })

                        else:
                            # Direct slot-wise branch (MOVE_COST_*, INTERRUPT_RECOIL, etc.): evaluate (row, token) directly.
                            slot_reasons = _explain_slot_rule_mismatch(row, token, slot_rule or {}, census, foe_pressure_targets)
                            if slot_reasons:
                                excluded_raw_facts.append({
                                    'token_kind': kind,
                                    'token': token,
                                    'obligation_index': idx,
                                    'branch': bname,
                                    'role': role_name,
                                    'variant_id': vid,
                                    'move': token,
                                    'reasons': slot_reasons,
                                })
                                continue
                            matching_assignments = [
                                a for a in all_branch_assignments
                                if any(r == role_name and v == vid and m == token for r, v, m in a)
                            ]
                            if not matching_assignments:
                                excluded_raw_facts.append({
                                    'token_kind': kind,
                                    'token': token,
                                    'obligation_index': idx,
                                    'branch': bname,
                                    'role': role_name,
                                    'variant_id': vid,
                                    'move': token,
                                    'reasons': [f'no full branch assignment for {bname} binds ({role_name}, {vid}, {token})'],
                                })
                                continue
                            slot_covered_vids.add(vid)
                            for ctx in active_c_list:
                                if ctx not in set(bspec.get('contexts') or ()):
                                    continue
                                for a in matching_assignments:
                                    item_matched_count += 1
                                    imp = _check_impossible(bspec, ctx, a, rows_by_vid, census, branch_spec, foe_pressure_targets)
                                    emit_expected({
                                        'id': f'slot:{kind}:{token}:{bname}:{ctx}:{_assignment_str(a)}',
                                        'obligation_kind': 'slot',
                                        'token_kind': kind,
                                        'token': token,
                                        'branch': bname,
                                        'context': ctx,
                                        'role': role_name,
                                        'carrier_variant_id': vid,
                                        'move': token,
                                        'assignment': [list(t) for t in a],
                                        'unit_role': 'population',
                                        'expected_impossible': imp,
                                    })

                if item_matched_count == 0:
                    vacuous.append({
                        'id': f'vacuous:slot:{kind}:{token}:idx{idx}',
                        'obligation_kind': 'slot',
                        'token_kind': kind,
                        'token': token,
                        'branches': list(b_list),
                        'contexts': list(c_list),
                        'role': role_name,
                        'reason': (
                            f'vacuous slot discharge refused: 0 of {len(carrier_vids)} carrier(s) satisfied '
                            f'raw-fact predicates for {list(b_list)}'
                        ),
                    })

            elif okind == 'holder':
                b_list = item.get('branches') or ()
                c_list = item.get('contexts') or ()
                role_name = item.get('role')
                mechanism = item.get('mechanism')
                rep = item.get('representative')
                scoped_c_by_branch = {}
                for bname in b_list:
                    in_c = []
                    for ctx in c_list:
                        if scope_set is not None and (bname, ctx) not in scope_set:
                            out_of_scope.append({
                                'id': f'out_of_scope:holder:{kind}:{token}:{bname}:{ctx}',
                                'obligation_kind': 'holder',
                                'token_kind': kind,
                                'token': token,
                                'branch': bname,
                                'context': ctx,
                            })
                            token_out_of_scope_count += 1
                        else:
                            in_c.append(ctx)
                    if in_c:
                        scoped_c_by_branch[bname] = in_c
                if not scoped_c_by_branch:
                    continue
                token_in_scope_count += sum(len(v) for v in scoped_c_by_branch.values())

                for bname in b_list:
                    active_c_list = scoped_c_by_branch.get(bname)
                    if not active_c_list:
                        continue
                    bspec = branches_by_name.get(bname)
                    if bspec is None:
                        continue
                    roles_map = _branch_roles_map(bspec)
                    if role_name not in roles_map:
                        vacuous.append({
                            'id': f'invalid_role:holder:{kind}:{token}:{bname}:{role_name}',
                            'obligation_kind': 'holder',
                            'token_kind': kind,
                            'token': token,
                            'branch': bname,
                            'role': role_name,
                            'reason': f'role {role_name!r} is not an active role declared on {bname!r}',
                        })
                        continue
                    rspec = roles_map[role_name]
                    pred = branch_spec['row_predicates'][rspec['predicate']]
                    if not _predicate_binds_token(pred, kind, token):
                        vacuous.append({
                            'id': f'unbound_role:holder:{kind}:{token}:{bname}:{role_name}',
                            'obligation_kind': 'holder',
                            'token_kind': kind,
                            'token': token,
                            'branch': bname,
                            'role': role_name,
                            'reason': f'role {role_name!r} predicate {rspec["predicate"]!r} does not bind {kind}:{token}',
                        })
                        continue

                    # Deterministic order: iterate carrier_rows in census['rows'] order.
                    eligible_vids: list[str] = []
                    for row in carrier_rows:
                        vid = row['variant_id']
                        row_reasons = _explain_row_predicate_mismatch(row, pred, census, branch_spec, foe_pressure_targets)
                        if row_reasons:
                            excluded_raw_facts.append({
                                'token_kind': kind,
                                'token': token,
                                'obligation_index': idx,
                                'branch': bname,
                                'role': role_name,
                                'variant_id': vid,
                                'reasons': row_reasons,
                            })
                        else:
                            eligible_vids.append(vid)

                    if rep is None:
                        selected_vids = list(eligible_vids)
                    else:
                        sel = rep.get('selection') if isinstance(rep, Mapping) else None
                        selected_vid: str | None = None
                        if sel == 'first_variant_id':
                            selected_vid = eligible_vids[0] if eligible_vids else None
                        elif isinstance(sel, str) and sel.startswith('pinned:'):
                            target_vid = sel[len('pinned:'):]
                            if target_vid in eligible_vids:
                                selected_vid = target_vid
                            else:
                                vacuous.append({
                                    'id': f'pinned_rep_missing:holder:{kind}:{token}:{bname}:{target_vid}',
                                    'obligation_kind': 'holder',
                                    'token_kind': kind,
                                    'token': token,
                                    'branch': bname,
                                    'role': role_name,
                                    'reason': f'pinned representative {target_vid!r} is not an eligible carrier for {bname}/{role_name}',
                                })
                        representatives.append({
                            'token_kind': kind,
                            'token': token,
                            'branch': bname,
                            'role': role_name,
                            'class': rep.get('class') if isinstance(rep, Mapping) else None,
                            'reason': rep.get('reason') if isinstance(rep, Mapping) else None,
                            'selection': sel,
                            'selected_variant_id': selected_vid,
                            'eligible_count': len(eligible_vids),
                        })
                        selected_vids = [selected_vid] if selected_vid is not None else []

                    if not selected_vids:
                        vacuous.append({
                            'id': f'vacuous:holder:{kind}:{token}:{bname}:{role_name}:idx{idx}',
                            'obligation_kind': 'holder',
                            'token_kind': kind,
                            'token': token,
                            'branch': bname,
                            'role': role_name,
                            'reason': f'vacuous holder discharge refused: 0 eligible carriers selected for {bname}/{role_name}',
                        })
                        continue

                    all_branch_assignments = get_branch_assignments(bname)
                    for vid in selected_vids:
                        matching_assignments = [
                            a for a in all_branch_assignments
                            if any(r == role_name and v == vid for r, v, _ in a)
                        ]
                        if not matching_assignments:
                            vacuous.append({
                                'id': f'holder_no_assignment:{kind}:{token}:{bname}:{role_name}:{vid}',
                                'obligation_kind': 'holder',
                                'token_kind': kind,
                                'token': token,
                                'branch': bname,
                                'role': role_name,
                                'carrier_variant_id': vid,
                                'reason': f'no branch assignment exists for {bname} binding ({role_name}, {vid})',
                            })
                            continue
                        for ctx in active_c_list:
                            if ctx not in set(bspec.get('contexts') or ()):
                                continue
                            for a in matching_assignments:
                                imp = _check_impossible(bspec, ctx, a, rows_by_vid, census, branch_spec, foe_pressure_targets)
                                emit_expected({
                                    'id': f'holder:{kind}:{token}:{bname}:{ctx}:{role_name}:{vid}:{_assignment_str(a)}',
                                    'obligation_kind': 'holder',
                                    'token_kind': kind,
                                    'token': token,
                                    'branch': bname,
                                    'context': ctx,
                                    'role': role_name,
                                    'mechanism': mechanism,
                                    'carrier_variant_id': vid,
                                    'representative': dict(rep) if isinstance(rep, Mapping) else None,
                                    'assignment': [list(t) for t in a],
                                    'unit_role': 'population',
                                    'expected_impossible': imp,
                                })

            elif okind == 'fixed':
                tmpl = item.get('template')
                ctx = item.get('context')
                witness = item.get('semantic_witness')
                if scope_set is not None and (tmpl, ctx) not in scope_set:
                    out_of_scope.append({
                        'id': f'out_of_scope:fixed:{kind}:{token}:{tmpl}:{ctx}',
                        'obligation_kind': 'fixed',
                        'token_kind': kind,
                        'token': token,
                        'branch': tmpl,
                        'context': ctx,
                        'semantic_witness': witness,
                    })
                    token_out_of_scope_count += 1
                    continue
                token_in_scope_count += 1
                req_preds = list(item.get('predicates') or ())
                bspec = branches_by_name.get(tmpl)
                if bspec is None or ctx not in set(bspec.get('contexts') or ()):
                    vacuous.append({
                        'id': f'invalid_fixed:{kind}:{token}:idx{idx}:{tmpl}:{ctx}',
                        'obligation_kind': 'fixed',
                        'token_kind': kind,
                        'token': token,
                        'branch': tmpl,
                        'context': ctx,
                        'semantic_witness': witness,
                        'reason': f'unknown fixed template/context {(tmpl, ctx)!r}',
                    })
                    continue

                if not bspec.get('roles'):
                    emit_expected({
                        'id': f'fixed:{kind}:{token}:{tmpl}:{ctx}:{witness}',
                        'obligation_kind': 'fixed',
                        'token_kind': kind,
                        'token': token,
                        'branch': tmpl,
                        'context': ctx,
                        'semantic_witness': witness,
                        'predicates': req_preds,
                        'assignment': [],
                        'unit_role': 'population',
                        'expected_impossible': None,
                    })
                else:
                    # Varying branch referenced as fixed (pinned/complement token): require all population units.
                    all_branch_assignments = get_branch_assignments(tmpl)
                    if not all_branch_assignments:
                        vacuous.append({
                            'id': f'vacuous:fixed:{kind}:{token}:{tmpl}:{ctx}',
                            'obligation_kind': 'fixed',
                            'token_kind': kind,
                            'token': token,
                            'branch': tmpl,
                            'context': ctx,
                            'semantic_witness': witness,
                            'reason': f'fixed obligation on {tmpl}/{ctx} derived 0 population units',
                        })
                        continue
                    for a in all_branch_assignments:
                        imp = _check_impossible(bspec, ctx, a, rows_by_vid, census, branch_spec, foe_pressure_targets)
                        emit_expected({
                            'id': f'fixed:{kind}:{token}:{tmpl}:{ctx}:{witness}:{_assignment_str(a)}',
                            'obligation_kind': 'fixed',
                            'token_kind': kind,
                            'token': token,
                            'branch': tmpl,
                            'context': ctx,
                            'semantic_witness': witness,
                            'predicates': req_preds,
                            'assignment': [list(t) for t in a],
                            'unit_role': 'population',
                            'expected_impossible': imp,
                        })

            elif okind == 'inert':
                if scope_set is not None:
                    out_of_scope.append({
                        'id': f'out_of_scope:inert:{kind}:{token}',
                        'obligation_kind': 'inert',
                        'token_kind': kind,
                        'token': token,
                    })
                    token_out_of_scope_count += 1
                    continue
                token_in_scope_count += 1
                issues: list[str] = []
                if kind == 'move':
                    issues.append('inert disposition forbidden on move token')
                if not _is_nonempty_str(item.get('reason')):
                    issues.append('missing audited reason')
                if item.get('signature_sha256') != sig.get('sha256'):
                    issues.append(
                        f'signature_sha256 mismatch: declared={item.get("signature_sha256")!r}, '
                        f'census={sig.get("sha256")!r}'
                    )
                cc = item.get('carrier_census') if isinstance(item.get('carrier_census'), Mapping) else {}
                actual_count = len(carrier_vids)
                actual_hash = carrier_variant_ids_sha256(carrier_vids)
                if cc.get('carrier_count') != actual_count:
                    issues.append(f'carrier_count mismatch: declared={cc.get("carrier_count")!r}, actual={actual_count}')
                if cc.get('carrier_variant_ids_sha256') != actual_hash:
                    issues.append(
                        f'carrier_variant_ids_sha256 mismatch: declared={cc.get("carrier_variant_ids_sha256")!r}, '
                        f'actual={actual_hash!r}'
                    )
                if 'census_identity_sha256' in cc:
                    cid = (census.get('identity') or {}).get('sha256')
                    if cid is not None and cc['census_identity_sha256'] != cid:
                        issues.append(f'census_identity_sha256 mismatch: declared={cc["census_identity_sha256"]!r}, actual={cid!r}')
                own_bad = sorted(set(sig.get('calls') or ()) & INERT_FORBIDDEN_CALLS)
                if own_bad:
                    issues.append(f'own handlers contain PP-sensitive calls {own_bad}')
                dep_bad = sorted(set(sig.get('dependency_calls') or ()) & INERT_FORBIDDEN_CALLS)
                if dep_bad and not entry.get('dependencies_audited'):
                    issues.append(f'dependency_calls contain unaudited PP-sensitive calls {dep_bad}')
                inert_evals.append({
                    'id': f'inert:{kind}:{token}:{(item.get("signature_sha256") or "")[:12]}',
                    'obligation_kind': 'inert',
                    'token_kind': kind,
                    'token': token,
                    'reason': item.get('reason'),
                    'signature_sha256': item.get('signature_sha256'),
                    'carrier_census': dict(cc),
                    'verified': not issues,
                    'issues': issues,
                })

        # Slot carrier completeness: every carrier row of a slot-bearing move MUST have >= 1 applicable route
        # (when no slot obligations of this token were excluded by a diagnostic scope).
        if slot_items_present and not slot_oos_present and carrier_vids:
            uncovered = [vid for vid in carrier_vids if vid not in slot_covered_vids]
            if uncovered:
                vacuous.append({
                    'id': f'uncovered_carriers:slot:{kind}:{token}',
                    'obligation_kind': 'slot',
                    'token_kind': kind,
                    'token': token,
                    'uncovered_variant_ids': uncovered,
                    'reason': (
                        f'slot-bearing token {token!r} has {len(uncovered)} carrier row(s) with no applicable '
                        f'registered discharge route: {uncovered[:10]}'
                    ),
                })

        if scope_set is not None and token_in_scope_count == 0 and token_out_of_scope_count > 0:
            out_of_scope_tokens.append([kind, token])

    # Cross-check caller-supplied by_token (from allowlist_verdicts) so no supported token can be dropped.
    checked_set = set(tokens_checked)
    if by_token is not None:
        for key in sorted(by_token):
            tkind, tok = key
            if key not in checked_set:
                vacuous.append({
                    'id': f'unaccounted_token:{tkind}:{tok}',
                    'obligation_kind': 'missing',
                    'token_kind': tkind,
                    'token': tok,
                    'reason': f'supported token {tkind}:{tok} from allowlist_verdicts has no derived obligations',
                })
                extra_refusals.add(f'REFUSE_ALLOWLIST_UNDISCHARGED_{tok}')

    return {
        'schema': SCHEMA,
        'validation': validation,
        'scope': (sorted([list(p) for p in scope_set]) if scope_set is not None else None),
        'tokens_checked': [list(t) for t in tokens_checked],
        'expected_units': expected_units,
        'vacuous': vacuous,
        'closed_evaluations': closed_evals,
        'inert_evaluations': inert_evals,
        'out_of_scope': out_of_scope,
        'out_of_scope_tokens': out_of_scope_tokens,
        'representatives': representatives,
        'excluded_raw_facts': excluded_raw_facts,
        'refusals': sorted(extra_refusals),
    }


# ------------------------------------------------------------------------------------------------ receipt normalization & discharge
def _extract_receipt(receipt: Any) -> dict | None:
    """Normalize an F1 ComparisonReceipt object or receipt dict; return None if malformed or unverified."""
    def get_field(obj: Any, name: str, default: Any = None) -> Any:
        if isinstance(obj, Mapping):
            return obj.get(name, default)
        return getattr(obj, name, default)

    if get_field(receipt, 'verified', True) is False:
        return None
    unit = get_field(receipt, 'unit')
    if unit is None:
        return None
    if isinstance(unit, (tuple, list)) and len(unit) == 4:
        urole, branch, context, raw_assignment = unit
    elif isinstance(unit, Mapping):
        urole = unit.get('role')
        branch = unit.get('branch')
        context = unit.get('context')
        raw_assignment = unit.get('assignment')
    else:
        urole = getattr(unit, 'role', None)
        branch = getattr(unit, 'branch', None)
        context = getattr(unit, 'context', None)
        raw_assignment = getattr(unit, 'assignment', None)

    if urole not in ('population', 'witness') or not _is_nonempty_str(branch) or not _is_nonempty_str(context):
        return None
    try:
        assignment = _normalize_assignment(raw_assignment)
    except ValueError:
        return None

    job_sha = get_field(receipt, 'job_sha256')
    rec_sha = get_field(receipt, 'recording_sha256')
    if not _is_nonempty_str(job_sha) or not _is_nonempty_str(rec_sha):
        return None
    observed = get_field(receipt, 'observed')
    if observed is None:
        return None
    observed_count = len(observed) if isinstance(observed, (tuple, list, set, frozenset, Mapping)) else 0
    if observed_count <= 0:
        return None

    sem_witness = get_field(receipt, 'semantic_witness', None)
    predicates = get_field(receipt, 'predicates', None)
    if predicates is not None:
        predicates = frozenset(str(p) for p in predicates)

    return {
        'unit_key': (urole, branch, context, assignment),
        'unit_role': urole,
        'branch': branch,
        'context': context,
        'assignment': assignment,
        'job_sha256': str(job_sha),
        'recording_sha256': str(rec_sha),
        'worker_receipt': get_field(receipt, 'worker_receipt', None),
        'observed_count': observed_count,
        'semantic_witness': sem_witness,
        'predicates': predicates,
    }


def _index_supplied_impossible(impossible: Iterable[Any] | None) -> dict[tuple, str] | None:
    if impossible is None:
        return None
    out: dict[tuple, str] = {}
    for entry in impossible:
        if isinstance(entry, Mapping):
            rule = entry.get('rule')
            items = entry.get('assignments') or ([entry['key']] if 'key' in entry else ())
            for item in items:
                branch, ctx, raw_a = item
                out[(str(branch), str(ctx), _normalize_assignment(raw_a))] = str(rule)
        elif isinstance(entry, (tuple, list)) and len(entry) == 4:
            branch, ctx, raw_a, rule = entry
            out[(str(branch), str(ctx), _normalize_assignment(raw_a))] = str(rule)
    return out


def _normalize_verified_witnesses(verified_witnesses: Mapping[str, Any] | Iterable[str] | None) -> set[str] | None:
    if verified_witnesses is None:
        return None
    if isinstance(verified_witnesses, Mapping):
        return {str(k) for k, v in verified_witnesses.items() if v}
    return {str(k) for k in verified_witnesses}


def check_obligation_discharge(
    inventory: Mapping,
    receipts: Iterable[Any],
    *,
    impossible: Iterable[Any] | None = None,
    verified_witnesses: Mapping[str, Any] | Iterable[str] | None = None,
    by_token: Mapping[tuple[str, str], Any] | None = None,
) -> dict:
    """Reconcile the derived obligation inventory against verified run receipts and proven impossibilities.

    Witness-role receipts never discharge population obligations. Returns a structured report
    containing ``expected``, ``discharged``, ``impossible``, ``closed``, ``inert``, ``missing``,
    ``representatives``, ``excluded_raw_facts``, ``counts``, and ``refusals`` (including
    ``REFUSE_ALLOWLIST_UNDISCHARGED_<token>`` for any undischarged token).
    """
    refusals: set[str] = set(inventory.get('refusals') or ())
    undischarged_tokens: set[str] = set()

    # Index verified population receipts by exact UnitIdentity (witness-role receipts are excluded).
    pop_receipts: dict[tuple, dict] = {}
    conflicted_keys: set[tuple] = set()
    for raw in receipts:
        norm = _extract_receipt(raw)
        if norm is None:
            continue
        if norm['unit_role'] != 'population':
            # Witness-role receipts never discharge population obligations.
            continue
        ukey = norm['unit_key']
        prev = pop_receipts.get(ukey)
        if prev is not None:
            if prev['job_sha256'] != norm['job_sha256'] or prev['recording_sha256'] != norm['recording_sha256']:
                refusals.add('REFUSE_COMPARISON_BINDING')
                conflicted_keys.add(ukey)
            continue
        pop_receipts[ukey] = norm
    for ck in conflicted_keys:
        pop_receipts.pop(ck, None)

    supplied_impossible = _index_supplied_impossible(impossible)
    witness_set = _normalize_verified_witnesses(verified_witnesses)

    expected_report: list[dict] = []
    discharged_report: list[dict] = []
    impossible_report: list[dict] = []
    closed_report: list[dict] = []
    inert_report: list[dict] = []
    missing_report: list[dict] = []

    # 1. Reconcile every expected unit obligation (slot, holder, fixed).
    for ob in inventory.get('expected_units') or ():
        assignment = _normalize_assignment(ob.get('assignment'))
        branch = ob['branch']
        ctx = ob['context']
        token = ob['token']
        okind = ob['obligation_kind']
        ukey = ('population', branch, ctx, assignment)
        imp_key = (branch, ctx, assignment)

        expected_report.append({
            'id': ob['id'],
            'obligation_kind': okind,
            'token_kind': ob['token_kind'],
            'token': token,
            'unit': {
                'role': 'population',
                'branch': branch,
                'context': ctx,
                'assignment': [list(t) for t in assignment],
            },
        })

        exp_imp = ob.get('expected_impossible')
        rec = pop_receipts.get(ukey)

        if exp_imp is not None:
            rule_name = exp_imp['rule']
            if rec is not None:
                refusals.add('REFUSE_IMPOSSIBLE_REACHED')
                undischarged_tokens.add(token)
                missing_report.append({
                    'id': ob['id'],
                    'obligation_kind': okind,
                    'token_kind': ob['token_kind'],
                    'token': token,
                    'reason': f'impossible assignment ({rule_name}) simultaneously credited by a population receipt',
                })
                continue
            if supplied_impossible is not None and supplied_impossible.get(imp_key) != rule_name:
                undischarged_tokens.add(token)
                missing_report.append({
                    'id': ob['id'],
                    'obligation_kind': okind,
                    'token_kind': ob['token_kind'],
                    'token': token,
                    'reason': (
                        f'expected impossible rule {rule_name!r} not proven in run impossible accounting '
                        f'(got {supplied_impossible.get(imp_key)!r})'
                    ),
                })
                continue
            impossible_report.append({
                'id': ob['id'],
                'obligation_kind': okind,
                'token_kind': ob['token_kind'],
                'token': token,
                'rule': rule_name,
                'row_ids': list(exp_imp.get('row_ids') or ()),
                'unit': {
                    'role': 'population',
                    'branch': branch,
                    'context': ctx,
                    'assignment': [list(t) for t in assignment],
                },
            })
            continue

        if rec is None:
            undischarged_tokens.add(token)
            reason = f'missing verified population receipt for ({branch}, {ctx}, {_assignment_str(assignment)})'
            if okind == 'holder' and ob.get('representative'):
                reason += (
                    f' [registered representative {ob["carrier_variant_id"]!r} via '
                    f'{ob["representative"].get("selection")!r}; fallback forbidden]'
                )
            missing_report.append({
                'id': ob['id'],
                'obligation_kind': okind,
                'token_kind': ob['token_kind'],
                'token': token,
                'unit': {
                    'role': 'population',
                    'branch': branch,
                    'context': ctx,
                    'assignment': [list(t) for t in assignment],
                },
                'reason': reason,
            })
            continue

        # Role / consequence binding checks on the matched receipt.
        if okind == 'holder':
            role_name = ob['role']
            carrier_vid = ob['carrier_variant_id']
            if not any(r == role_name and v == carrier_vid for r, v, _ in rec['assignment']):
                undischarged_tokens.add(token)
                missing_report.append({
                    'id': ob['id'],
                    'obligation_kind': okind,
                    'token_kind': ob['token_kind'],
                    'token': token,
                    'reason': f'receipt assignment does not bind carrier {carrier_vid!r} in active role {role_name!r}',
                })
                continue

        elif okind == 'slot':
            role_name = ob['role']
            carrier_vid = ob['carrier_variant_id']
            want_move = ob.get('move')
            if not any(r == role_name and v == carrier_vid and m == want_move for r, v, m in rec['assignment']):
                undischarged_tokens.add(token)
                missing_report.append({
                    'id': ob['id'],
                    'obligation_kind': okind,
                    'token_kind': ob['token_kind'],
                    'token': token,
                    'reason': f'receipt assignment does not bind ({role_name}, {carrier_vid}, {want_move})',
                })
                continue

        elif okind == 'fixed':
            want_witness = ob['semantic_witness']
            got_witness = rec['semantic_witness']
            if got_witness is not None and got_witness != want_witness:
                undischarged_tokens.add(token)
                missing_report.append({
                    'id': ob['id'],
                    'obligation_kind': okind,
                    'token_kind': ob['token_kind'],
                    'token': token,
                    'expected_witness': want_witness,
                    'observed_witness': got_witness,
                    'reason': f'fixed receipt semantic_witness {got_witness!r} != required {want_witness!r}',
                })
                continue
            if witness_set is not None and want_witness not in witness_set:
                undischarged_tokens.add(token)
                missing_report.append({
                    'id': ob['id'],
                    'obligation_kind': okind,
                    'token_kind': ob['token_kind'],
                    'token': token,
                    'expected_witness': want_witness,
                    'reason': f'registered semantic witness {want_witness!r} not verified (missing or drifted)',
                })
                continue
            req_preds = set(ob.get('predicates') or ())
            if req_preds:
                got_preds = rec['predicates'] or frozenset()
                if not (req_preds <= got_preds):
                    undischarged_tokens.add(token)
                    missing_report.append({
                        'id': ob['id'],
                        'obligation_kind': okind,
                        'token_kind': ob['token_kind'],
                        'token': token,
                        'expected_predicates': sorted(req_preds),
                        'observed_predicates': sorted(got_preds),
                        'reason': f'fixed receipt missing required predicate(s) {sorted(req_preds - got_preds)}',
                    })
                    continue

        discharged_report.append({
            'id': ob['id'],
            'obligation_kind': okind,
            'token_kind': ob['token_kind'],
            'token': token,
            'unit': {
                'role': rec['unit_role'],
                'branch': rec['branch'],
                'context': rec['context'],
                'assignment': [list(t) for t in rec['assignment']],
            },
            'job_sha256': rec['job_sha256'],
            'recording_sha256': rec['recording_sha256'],
            'worker_receipt': rec['worker_receipt'],
            'observed_keys': rec['observed_count'],
        })

    # 2. Reconcile closed obligations.
    for ev in inventory.get('closed_evaluations') or ():
        expected_report.append({
            'id': ev['id'],
            'obligation_kind': 'closed',
            'token_kind': ev['token_kind'],
            'token': ev['token'],
            'closure': ev['closure'],
        })
        if ev.get('closed'):
            closed_report.append(ev)
        else:
            undischarged_tokens.add(ev['token'])
            missing_report.append({
                'id': ev['id'],
                'obligation_kind': 'closed',
                'token_kind': ev['token_kind'],
                'token': ev['token'],
                'closure': ev['closure'],
                'reopened_routes': list(ev.get('reopened_routes') or ()),
                'registration_issues': list(ev.get('registration_issues') or ()),
                'reason': f'closure {ev["closure"]!r} is not independently closed/registered',
            })

    # 3. Reconcile audited inert obligations.
    for ev in inventory.get('inert_evaluations') or ():
        expected_report.append({
            'id': ev['id'],
            'obligation_kind': 'inert',
            'token_kind': ev['token_kind'],
            'token': ev['token'],
            'signature_sha256': ev.get('signature_sha256'),
        })
        if ev.get('verified'):
            inert_report.append(ev)
        else:
            undischarged_tokens.add(ev['token'])
            refusals.add('REFUSE_ALLOWLIST_INERT_UNAUDITED')
            missing_report.append({
                'id': ev['id'],
                'obligation_kind': 'inert',
                'token_kind': ev['token_kind'],
                'token': ev['token'],
                'issues': list(ev.get('issues') or ()),
                'reason': f'inert audit failed for {ev["token"]!r}: {ev.get("issues")}',
            })

    # 4. Record all vacuous / uncovered / invalid sentinels as missing.
    for sent in inventory.get('vacuous') or ():
        undischarged_tokens.add(sent['token'])
        expected_report.append({
            'id': sent['id'],
            'obligation_kind': sent.get('obligation_kind', 'missing'),
            'token_kind': sent['token_kind'],
            'token': sent['token'],
        })
        missing_report.append(sent)

    # 5. Cross-check by_token if provided directly to check_obligation_discharge.
    if by_token is not None:
        checked_set = {tuple(t) for t in (inventory.get('tokens_checked') or ())}
        for key in sorted(by_token):
            tkind, tok = key
            if key not in checked_set:
                undischarged_tokens.add(tok)
                missing_report.append({
                    'id': f'unaccounted_token:{tkind}:{tok}',
                    'obligation_kind': 'missing',
                    'token_kind': tkind,
                    'token': tok,
                    'reason': f'supported token {tkind}:{tok} from allowlist_verdicts has no obligations checked',
                })

    for tok in sorted(undischarged_tokens):
        refusals.add(f'REFUSE_ALLOWLIST_UNDISCHARGED_{tok}')

    out_of_scope = list(inventory.get('out_of_scope') or ())
    out_of_scope_tokens = list(inventory.get('out_of_scope_tokens') or ())
    return {
        'schema': SCHEMA,
        'validation': inventory.get('validation'),
        'scope': inventory.get('scope'),
        'expected': expected_report,
        'discharged': discharged_report,
        'impossible': impossible_report,
        'closed': closed_report,
        'inert': inert_report,
        'out_of_scope': out_of_scope,
        'out_of_scope_tokens': out_of_scope_tokens,
        'missing': missing_report,
        'representatives': list(inventory.get('representatives') or ()),
        'excluded_raw_facts': list(inventory.get('excluded_raw_facts') or ()),
        'counts': {
            'expected': len(expected_report),
            'discharged': len(discharged_report),
            'impossible': len(impossible_report),
            'closed': len(closed_report),
            'inert': len(inert_report),
            'out_of_scope': len(out_of_scope),
            'out_of_scope_tokens': len(out_of_scope_tokens),
            'missing': len(missing_report),
            'tokens_checked': len(inventory.get('tokens_checked') or ()),
            'tokens_undischarged': len(undischarged_tokens),
        },
        'refusals': sorted(refusals),
    }


def receipts_from_outcomes(
    units: Sequence[tuple[str, tuple]],
    outcomes: Mapping[int, Mapping],
    branch_spec: Mapping,
    *,
    production_templates: Mapping[str, Sequence[tuple]] | None = None,
    scripts: Mapping[str, Any] | None = None,
) -> list[dict]:
    """Adapt legacy ``(units, outcomes)`` records into verified ``population`` receipt dicts.

    Used until F1's ``ComparisonReceipt`` list is merged into ``a2_source_guard_run._evaluate``;
    when F1's verified ``ComparisonReceipt`` list is passed directly to
    :func:`evaluate_allowlist_obligations`, this adapter is bypassed.
    """
    tmap = template_to_branch_context(branch_spec)
    out: list[dict] = []
    for i, (template, assignment) in enumerate(units):
        o = outcomes.get(i) or {}
        if o.get('outcome') != 'REACHED':
            continue
        c = o.get('compare')
        if not isinstance(c, Mapping):
            continue
        counts = c.get('counts') or {}
        if counts.get('expected', 0) <= 0 or counts.get('observed', 0) <= 0:
            continue
        if any(counts.get(k, 0) for k in ('missing', 'extra', 'duplicate', 'mismatches', 'roster', 'errors', 'effective')):
            continue
        bc = tmap.get(template)
        if bc is None:
            continue
        branch, ctx = bc
        norm_a = _normalize_assignment(assignment)
        # Only population assignments become population receipts; witness-only assignment=() on varying branches stays witness.
        is_pop = (
            production_templates is None
            or norm_a in {_normalize_assignment(a) for a in (production_templates.get(template) or ())}
        )
        urole = 'population' if is_pop else 'witness'
        script_obj = scripts.get(template) if scripts is not None else None
        covers = tuple(getattr(script_obj, 'covers', ()) or ())
        out.append({
            'unit': (urole, branch, ctx, norm_a),
            'job_sha256': o.get('job_sha256') or '',
            'recording_sha256': o.get('recording_sha256') or '',
            'worker_receipt': o.get('worker_receipt'),
            'observed': [('key', counts['observed'])] * int(counts['observed']),
            'semantic_witness': template,
            'predicates': covers if covers else None,
            'verified': True,
        })
    return out


def evaluate_allowlist_obligations(
    census: Mapping,
    branch_spec: Mapping,
    allowlist_doc: Mapping,
    receipts: Iterable[Any],
    *,
    registration: Mapping | None = None,
    impossible: Iterable[Any] | None = None,
    verified_witnesses: Mapping[str, Any] | Iterable[str] | None = None,
    by_token: Mapping[tuple[str, str], Any] | None = None,
    registered_witnesses: Mapping | None = None,
    scope: Iterable[tuple[str, str]] | None = None,
    qualifying: bool = False,
) -> dict:
    """One-stop entry point: derive the obligation inventory and check discharge against verified receipts."""
    inventory = derive_obligation_inventory(
        census,
        branch_spec,
        allowlist_doc,
        registration=registration,
        by_token=by_token,
        registered_witnesses=registered_witnesses,
        scope=scope,
        qualifying=qualifying,
    )
    return check_obligation_discharge(
        inventory,
        receipts,
        impossible=impossible,
        verified_witnesses=verified_witnesses,
        by_token=by_token,
    )
