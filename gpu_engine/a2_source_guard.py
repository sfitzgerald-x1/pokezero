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
(``a2_source_guard_expected``), and compares both readers on every boundary, member and real slot.

Exit 0 PASS, 2 REFUSE, 3 input refused. guard.json is written in every case.

    python -m gpu_engine.a2_source_guard --set-source sets-24c80eef --root PATH --out DIR --identity-sha256 SHA
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import re
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Mapping, Sequence

PASS, REFUSE, INPUT_REFUSED = 0, 2, 3
MECHANICS_REVISION = '24c80eefdadc02bbcac1d3a3e69c9f89dad244f7'
READERS = ('own_moves', 'wire')
HERE = Path(__file__).resolve().parent
ALLOWLIST = HERE / 'a2_source_guard_allowlist.json'
IMPOSSIBLE = HERE / 'a2_source_guard_impossible.json'
REGISTRATION = HERE / 'a2_source_guard_registration.json'
PREREQUISITES = HERE.parent / 'tests' / 'test_gpu_engine_a2_source_guard_mutations.py'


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


def make_wire_reader(catalog, new_history, parse=None):
    """The wire reader: the integrated private_self_moves.parse_own_moves over a fresh own-move ledger, given that
    ledger's own world (its simulator revision and always-Pressure species), as the encoder gives the catalog's. A
    historical negative passes its own era's ``parse`` (which took no world)."""
    import numpy as np
    from gpu_engine.private_self_moves import parse_own_moves

    def wire_reader(lines, request, maximum_pp):
        history = new_history()
        if parse is None:
            parsed = parse_own_moves(request, owner_side=0, catalog=catalog, lines=list(lines), history=history,
                                     simulator_revision=history.simulator_revision,
                                     pressure_species=history.pressure_species)
        else:
            parsed = parse(request, owner_side=0, catalog=catalog, lines=list(lines), history=history)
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
