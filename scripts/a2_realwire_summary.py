"""A compact summary of one real-wire run directory on the shared volume (for runs whose bundle is too large to fetch).

Usage: python scripts/a2_realwire_summary.py RUN_DIR [LAW_CELLS_JSON]
Prints: the leg verdict's terms and counts, the P/W difference ledger, the anchor failure breakdown, the cells of the
Sleep Talk caller-Pressure coordinate (81018, opponent Zapdos), the hazard check report if present, the presence of the
constructed-content records, and (with LAW_CELLS_JSON, a2_p_lawdependent_cells.json) every differing cell outside it.
"""
import collections
import json
import sys
from pathlib import Path


def main(run, law=None):
    run = Path(run)
    out = {}
    header = json.loads((run / 'run.json').read_text())
    out['run'] = {k: header.get(k) for k in ('kind', 'diagnostic', 'notes', 'source_tree', 'wall_seconds', 'peak_rss_gib',
                                             'stopped')}
    out['run']['binding'] = (header.get('source_binding') or {}).get('status')
    out['run']['w_constructed'] = bool(header.get('w_constructed')) and 'error' not in (header.get('w_constructed') or {})
    out['run']['p_constructed'] = header.get('p_constructed') is not None and 'error' not in (header.get('p_constructed') or {})
    out['run']['p_runtime'] = header.get('p_runtime') is not None
    verdict_path = run.parent / 'verdict-leg.json'
    if verdict_path.exists():
        v = json.loads(verdict_path.read_text())
        out['terms'] = {k: t['ok'] for k, t in v['terms'].items()}
        out['counts'] = v['counts']
        s = v['terms']['S']
        out['anchor_status'] = s['status_counts']
        out['convention_pending'] = s.get('convention_pending', {}).get('cells')
        out['anchor_failures'] = [dict({k: b[k] for k in ('anchor', 'role', 'reason', 'failed', 'cells', 'cases')},
                                       first={k: b['first'].get(k) for k in ('case', 'step', 'observer', 'side',
                                                                             'physical', 'key', 'expected', 'W', 'P')})
                                  for b in s['failure_breakdown'][:14]]
        out['refusals'] = v['terms']['R']['refusals'][:5]
    rows = [json.loads(line) for line in open(run / 'rows.jsonl')]
    comp = [r for r in rows if r['class'] == 'COMPARED']
    out['pw'] = dict(compared=len(comp), rows_with_diffs=sum(1 for r in comp if r['pw']['n_diffs']),
                     cells=sum(r['pw']['n_diffs'] for r in comp),
                     truncated=sum(1 for r in comp if r['pw']['n_diffs'] > len(r['pw']['first_diffs'])),
                     transcript_fail=sum(1 for r in rows if r.get('transcript_check') == 'fail'))
    if law:
        cells = [(c['role'], c['kind'], c['columns'][0], c['columns'][1]) for c in json.load(open(law))['cells']]
        tokens = {'field': range(0, 1), 'own': range(1, 7), 'opponent': range(7, 13), 'actions': range(13, 22),
                  'stats': range(22, 23)}

        def inside(x):
            kind = {'numeric_features': 'numeric', 'categorical_ids': 'categorical'}.get(x['field'], x['field'])
            return any(k == kind and x['token'] in tokens.get(r, ()) and a <= x['column'] <= b for r, k, a, b in cells)
        outside = collections.Counter()
        for r in comp:
            for x in r['pw']['first_diffs']:
                if not inside(x):
                    outside[(x['field'], x['token'], x['column'])] += 1
        out['outside_law_set'] = dict(cells=sum(outside.values()), columns=sorted(outside.items())[:30])
    pressure = []
    with open(run / 'anchors.jsonl') as f:
        for line in f:
            if '81018' in line and 'sleeptalk' in line:
                a = json.loads(line)
                if a.get('step') in (97, 98, 126) and a.get('anchor', '').startswith('S-PP'):
                    pressure.append({k: a.get(k) for k in ('anchor', 'step', 'observer', 'side', 'physical', 'status',
                                                           'expected', 'W', 'P')})
    out['sleeptalk_81018'] = pressure[:8]
    hz = run.parent / 'hazard_check.json'
    if hz.exists():
        try:
            out['hazard_check'] = json.loads(hz.read_text())['report']
        except ValueError:
            out['hazard_check'] = 'unreadable'
    print(json.dumps(out, indent=1, default=str))


if __name__ == '__main__':
    main(*sys.argv[1:])
