"""Anchor validation against the December simulator itself (A2.4 'anchor validation' as a run step, not tuning).

Plays the PP, item and sleep witness scenarios on the real simulator (gpu_engine/a2_anchor_sim_driver.cjs, the
simulator's own seeded PRNG) and runs the anchors with NO reader facts: every identity the anchors assert about the
simulator (timer delta = previous - u x attempts + refund, skippedTime, the initial timer, the PP charge rule against
the simulator's own unclamped deltas, request PP against battle PP) must hold on every boundary. A failure here
means the extractor is wrong about the simulator and STOPS qualification; it is never adjusted on evidence.
Writes a summary (counts only) to $A2_VALIDATION_OUT/a2_anchor_validation.json when A2_VALIDATION_OUT is set.

Needs Node and the December simulator root (POKEZERO_ENGINE_SHOWDOWN_ROOT with a built dist/); skipped otherwise.
"""
import json
import os
import shutil
import subprocess
import unittest
from collections import Counter
from pathlib import Path

from gpu_engine import a2_anchors as anchors
from gpu_engine import a2_applicability as app
from gpu_engine.a2_records import Boundary, READERS

ROOT = Path(__file__).resolve().parents[1]
PROBE_DIRS = tuple(ROOT / 'gpu_engine' / d for d in ('effect_probes', 'pin_gate_scenarios', 'a2_witnesses'))
FAMILIES = {
    'pp': ('pin_pressure_sleeptalk_', 'pin_n3_pressure_sleeptalk_', 'transform_pressure', 'transform_sleeptalk',
           'a2_pp_'),
    'item': ('pin_knockoff_trick_', 'pin_n4_knockoff_trick_', 'wh_knockoff', 'wh_trick', 'knockoff', 'trick', 'a2_item_'),
    'sleep': ('pin_slp_skipped_time_', 'pin_n1_slp_sleeptalk_switchout', 'sleepclause', 'yawn_sleepclause', 'rest',
              'e1_earlybird_rest', 'a2_slp_'),
}
NO_MARK = {'readers': {r: {'knocked_mark': False} for r in ('D', 'W', 'P')}}


def scenarios():
    out = {}
    for path in sorted(p for d in PROBE_DIRS for p in d.glob('*.json')):
        if path.name.endswith('.a2_expect.json'):
            continue        # authored expectations: never read by the anchors
        data = json.loads(path.read_text())
        if not isinstance(data, dict) or 'teams' not in data or 'script' not in data:
            continue
        for family, prefixes in FAMILIES.items():
            if any(path.stem == p or (p.endswith('_') and path.stem.startswith(p)) for p in prefixes):
                out[f'{path.parent.name}/{path.stem}'] = (family, path)
    return out


def drive(root, node, paths):
    proc = subprocess.run([node, str(ROOT / 'gpu_engine' / 'a2_anchor_sim_driver.cjs'), root, *map(str, paths)],
                          capture_output=True, text=True, check=True, timeout=900)
    by_case = {}
    for line in proc.stdout.splitlines():
        row = json.loads(line)
        by_case.setdefault(row['case'], []).append(row)
    return by_case


@unittest.skipUnless(os.environ.get('POKEZERO_ENGINE_SHOWDOWN_ROOT') and (os.environ.get('A_NODE') or shutil.which('node')),
                     'needs the December simulator root and Node')
class SimulatorIdentityTests(unittest.TestCase):
    def test_anchor_identities_hold_on_the_witness_scenarios(self):
        root = os.environ['POKEZERO_ENGINE_SHOWDOWN_ROOT']
        node = os.environ.get('A_NODE') or shutil.which('node')
        found = scenarios()
        self.assertTrue(found)
        by_case = drive(root, node, [p for _, p in found.values()])
        summary, problems = {}, []
        for case, rows in sorted(by_case.items()):
            name = case.rsplit('/', 1)[0]
            tracker = anchors.AnchorTracker(case, None, own_pp_readers=READERS, capabilities=NO_MARK)
            counts = Counter()
            cursor = 0
            for row in rows:
                step_log = row['battle'].get('log', [])[cursor:]
                cursor = len(row['battle'].get('log', []))
                b = Boundary('witness', case, row['step'], row['battle'], tuple(row['requests']), ((), ()),
                             tuple(tuple(x) for x in row['physical_species']), (False, False), (0, 0), ((), ()), {}, None)
                out = tracker.observe(b)
                for r in out:
                    counts[f"{r['anchor']}:{r['status']}"] += 1
                    if r['status'] == 'fail':
                        problems.append(dict(case=case, step=row['step'], anchor=r['anchor'], key=r['key'],
                                             reason=r['reason'], expected=r['expected'], step_log=step_log[-40:]))
                if row.get('error'):
                    counts['script_choice_replaced'] += 1
                # the evaluator's per-boundary enumeration equals the tracker's incremental one
                incremental = {(c['observer'], c['side'], c['physical'], c['anchor'], c['key'], c['classification'])
                               for c in app.cells(tracker.history, b, NO_MARK, READERS) if c['classification'] != app.ANCHORED}
                alone = {(c['observer'], c['side'], c['physical'], c['anchor'], c['key'], c['reason'])
                         for c in app.enumerate_cells(b, NO_MARK, READERS)}
                if incremental != alone:
                    problems.append(dict(case=case, step=row['step'], reason='ENUMERATION_NOT_PURE'))
            counts.update(tracker.stats)
            summary[case] = dict(family=found[name][0], boundaries=len(rows), identity_failures=tracker.identity_failures,
                                 counts=dict(sorted(counts.items())))
        out_dir = os.environ.get('A2_VALIDATION_OUT')
        if out_dir:
            Path(out_dir, 'a2_anchor_validation.json').write_text(json.dumps(
                dict(cases=summary, problems=problems[:200], problem_count=len(problems)), indent=1, sort_keys=True))
        self.assertEqual(problems, [], json.dumps(problems[:20], indent=1))


if __name__ == '__main__':
    unittest.main()
