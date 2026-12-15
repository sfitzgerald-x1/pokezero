"""The source guard's DIAGNOSTIC harness: the guard's evaluation over injected inputs (a census document, an allowlist,
an impossibility list, templates, readers, optionally a branch table). Its documents carry ``qualifying: false`` and
can never qualify a source; the qualifying run is ``gpu_engine.a2_source_guard.run``, which injects nothing.

Used by the nightly tests and by the qualification prerequisites (the mutation suite and the historical negatives).
"""
from __future__ import annotations

from pathlib import Path
from typing import Callable, Mapping

from gpu_engine import a2_source_guard as G

SCHEMA = 'pokezero.a2.source_guard.diagnostic.v1'


def _allowlist(document: Mapping) -> dict:
    by_sig = {}
    for entry in document.get('entries') or []:
        by_sig[entry['signature_sha256']] = entry
    return {'document': document, 'by_signature': by_sig, 'sha256': G._sha(document)}


def _impossible(document: Mapping) -> dict:
    names = {}
    for entry in document.get('entries') or []:
        if entry['name'] not in G.IMPOSSIBLE_PREDICATES:
            raise G.GuardInputError(f"impossibility {entry['name']!r} has no registered predicate")
        names[entry['name']] = entry
    return {'document': document, 'by_name': names, 'sha256': G._sha(document)}


def run(census: Mapping, allowlist: Mapping, impossible: Mapping, templates: Mapping, readers: Mapping[str, Callable],
        branches=None, drift: Callable | None = None, results_path: Path | None = None) -> tuple[int, dict]:
    """(exit code, document) of the guard's evaluation over these inputs. Not qualifying."""
    def name(move):
        if move.startswith('hiddenpower'):
            return 'Hidden Power'
        return (census['tokens']['moves'].get(move) or {}).get('name') or move

    recorded = {}
    for template in templates.values():
        for boundary in template.get('boundaries') or []:
            for slots in G.base_truth(boundary).values():
                for move, (_, top) in slots.items():
                    recorded[G._key(G._id(move))] = int(top)

    def maximum_pp(key):
        for token, entry in census['tokens']['moves'].items():
            if G._key(token) == key:
                return int(((entry.get('signature') or {}).get('facts') or {}).get('pp') or 0) * 8 // 5
        return recorded.get(key, 0)      # a template's own move outside the census (fillers): its recorded maximum
    document = {'schema': SCHEMA, 'qualifying': False, 'error': None}
    try:
        result = G.evaluate(census, _allowlist(allowlist), _impossible(impossible), templates, readers, drift=drift,
                            effects_name=name, maximum_pp=maximum_pp, branches=branches, results_path=results_path)
    except G.GuardInputError as error:
        document.update(error=str(error), refusals=[])
        return G.INPUT_REFUSED, document
    result.pop('representatives', None)
    document.update(result)
    return (G.REFUSE if document['refusals'] else G.PASS), document


# ------------------------------------------------------------------------------------------------ re-simulation (v3)
def run_v3(set_source: str, root: str, out_dir: Path, **inject) -> tuple[int, dict]:
    """(exit code, document) of the re-simulation evaluation with injected parts; never qualifying.

    ``inject`` may carry: census, maximum_pp (move id -> maximum PP; with readers, skips the production catalog
    compile), readers ({'own_moves': f, 'wire': f}, each f(lines, request, maximum_pp) ->
    {member: (labels, pps|None)}), simulate (jobs -> results), expected (an obligations document as
    a2_source_guard_expected.expected_obligations returns), registration, scripts ({template: Script}), adapter
    (units, results, readers, maximum_pp, actionable) -> leg document), prerequisites (a result document),
    witnesses (a registered witness document) and branches (a branch-table module)."""
    from gpu_engine import a2_source_guard_run as R
    inject = dict(inject, _diagnostic=True)
    code, document = R._evaluate(set_source, root, Path(out_dir), identity_sha256=None, workers=inject.pop('workers', None),
                                 record_witnesses=None, log=inject.pop('log', lambda *a: None), inject=inject)
    document.update(schema=SCHEMA_V3, qualifying=False)
    return code, document


SCHEMA_V3 = 'pokezero.a2.source_guard.diagnostic.v3'
