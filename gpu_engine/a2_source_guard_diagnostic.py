"""The source guard's DIAGNOSTIC harness (v3 re-simulation): the guard's evaluation over injected inputs. Its documents
carry ``qualifying: false`` and can never qualify a source; the qualifying run is ``gpu_engine.a2_source_guard_run.run``,
which injects nothing.

Used by the nightly tests and by the qualification prerequisites (the mutation suite and the historical negatives).
"""
from __future__ import annotations

from pathlib import Path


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
