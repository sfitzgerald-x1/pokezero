"""Neutrality of the admitted debug literals on the owner wire (diagnostic and nightly check).

The wire reader admits a closed set of exact `|debug|` literals (public_annotations.classify returns 'text' for
them). On every effect-probe witness, each reader that consumes the owner wire is run twice over the same channel:
- present: the channel through the registered witness adaptation (effect_probe_device.wire_lines), with every
  ADMITTED debug literal kept in place;
- removed: the channel through wire_lines alone, which drops every debug line.
At every boundary where the simulator requests the seat, the two views must be identical (every field, every token,
bitwise). A difference, or a refusal in one variant only, is reported with its case, step, seat and reader, and is
explained only by a registered adjacency rule (ADJACENCY) whose message the reader raised; anything else is
unexplained.

Readers: W, the production wire owner backend over the witnesses' literal source with the disclosed uniform literal
law prior; P, the production Python encoder (bound to the production set source). D builds its view from engine
state, not from the wire, and is not run here.

usage: python -m gpu_engine.a2_debug_neutrality --out DIR [--shard I/N]
"""
import argparse
import ast
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]

# Rules under which a line's neighbours, not the line itself, decide admission. (rule, file:line, message fragment)
ADJACENCY = (
    ('held Destiny Bond activation completed only by its user\'s faint as the very next public line',
     'gpu_engine/public_wire.py:154-163, :291', 'held Destiny Bond'),
    ('held Destiny Bond activation across a request (previous-line check)',
     'gpu_engine/public_wire.py:545-555', 'held across'),
)


def admitted_debug_literals():
    """((line, literal), ...) sorted: every '|debug|...' string constant in public_annotations.py."""
    path = ROOT / 'gpu_engine' / 'public_annotations.py'
    tree = ast.parse(path.read_text())
    return tuple(sorted((n.lineno, n.value) for n in ast.walk(tree)
                        if isinstance(n, ast.Constant) and isinstance(n.value, str) and n.value.startswith('|debug|')))


def variants(lines, admitted):
    """(present, removed) channel lines for one boundary delta."""
    from gpu_engine.effect_probe_device import wire_lines
    present = []
    for line in lines:
        present.extend([line] if line in admitted else wire_lines([line]))
    return present, wire_lines(lines)


def _explain(message):
    for rule, where, fragment in ADJACENCY:
        if message and fragment in message:
            return dict(rule=rule, where=where)
    return None


def _same(a, b):
    import numpy as np
    if (a is None) != (b is None):
        return False
    if a is None:
        return True
    return all(np.array_equal(np.asarray(a[k]), np.asarray(b[k])) for k in a) and set(a) == set(b)


def run_scenario(path, sim, wire, python, admitted, report):
    from gpu_engine import effect_probe as ep
    from gpu_engine import a2_python_view as pv
    from gpu_engine.a2_python_pilot import WireOwner
    from gpu_engine.a2_records import sim_seat
    scenario = ep.load_scenario(path); cases = ep.enumerate_cases(scenario)
    prepared = sim.ask(cmd='prepare', teams=scenario['teams'])
    ties = [ep.step_inputs(scenario, c, 0)[1]['initial_tie'] for c in cases]
    started = sim.ask(cmd='start', format=scenario['format'], seed=scenario['seed'], cases=len(cases),
                      sets=prepared['sets'], initial_ties=ties, device=True)
    lanes = []
    for i, case in enumerate(cases):
        name = '%s/%s' % (scenario['move'], case['case_id'])
        lanes.append(dict(name=name, live=not any(e['kind'] in ('INITIAL_RANDOM', 'UNRESOLVED') for e in started['audit']),
                          last=None,
                          W={v: [WireOwner(wire, s, name + ':' + v) for s in (0, 1)] for v in ('present', 'removed')},
                          P={v: [pv.PythonOwner(python, s, name + ':' + v, allow_undeclared=True) for s in (0, 1)] for v in ('present', 'removed')}))

    def boundary(lane, step, channels, requests, ended):
        latest = [None, None]
        for side, text in requests or ():
            latest[side] = text
        for side in (0, 1):
            raw = list(channels[side]) if channels else []
            present, removed = variants(raw, admitted)
            report['debug_lines_kept'] += len(present) - len(removed)
            request = json.loads(latest[side]) if latest[side] else None
            line = '|request|' + json.dumps(request) if request is not None else None
            out = {}
            for v, lines in (('present', present), ('removed', removed)):
                lane['W'][v][side].feed(lines + ([line] if line else []))
                try:
                    lane['P'][v][side].feed(lines, step=step)
                except pv.PRefused:
                    pass
            if ended or request is None or not sim_seat(request)[0]:
                continue
            for reader in ('W', 'P'):
                views, refusals = {}, {}
                for v in ('present', 'removed'):
                    owner = lane[reader][v][side]
                    if reader == 'W':
                        views[v] = owner.view(line)
                        cause = (owner.diagnosis or {}).get('cause') if owner.refusal else None
                        refusals[v] = None if owner.refusal is None else owner.refusal + ('' if not cause else ' | cause: ' + cause)
                    else:
                        try:
                            views[v] = owner.view(request, step=step); refusals[v] = None
                        except pv.PRefused as error:
                            views[v] = None; refusals[v] = error.reason.get('reason')
                if views['present'] is None and views['removed'] is None:
                    report['both_refused'][reader] += 1
                    key = '%s: %s' % (reader, str(refusals['present'])[:160])
                    entry = report['both_refused_reasons'].setdefault(key, dict(views=0, cases=[]))
                    entry['views'] += 1
                    if lane['name'] not in entry['cases']:
                        entry['cases'].append(lane['name'])
                    continue
                report['compared'] += 1
                if _same(views['present'], views['removed']):
                    continue
                row = dict(case=lane['name'], step=step, seat=side, reader=reader, refusal_present=refusals['present'],
                           refusal_removed=refusals['removed'],
                           debug_kept=[x for x in present if x.startswith('|debug|')])
                if views['present'] is not None and views['removed'] is not None:
                    row['first_diffs'] = pv.compare_PW(views['present'], views['removed'])[:8]
                cause = _explain(refusals['present']) or _explain(refusals['removed'])
                (report['explained'] if cause else report['unexplained']).append(dict(row, cause=cause))

    for i, lane in enumerate(lanes):
        if lane['live']:
            boundary(lane, 0, started['channels'][i], started['requests'][i], False)
    pending = [bool(s.get('residual_pending')) for s in started['snapshots']]
    for step, script in enumerate(scenario['script']):
        live = [lane['live'] for lane in lanes]
        if not any(live):
            break
        tapes, choices = [], []
        for i, lane in enumerate(lanes):
            body, aux = ep.step_inputs(scenario, cases[i], step)
            if pending[i] and lane['last'] is not None:
                body, aux = lane['last'][0], dict(lane['last'][1], entry_ties=aux['entry_ties'])
            else:
                lane['last'] = (body, aux)
            tapes.append(dict(schema=ep.TAPE_SCHEMA, nonce='%s:%d:%d' % (scenario['move'], i, step), **body,
                              entry_ties=list(aux['entry_ties']), resuming=bool(pending[i])))
            choices.append(list(script))
        reply = sim.ask(cmd='step', tapes=tapes, choices=choices, live=live)
        for i, lane in enumerate(lanes):
            if not live[i]:
                continue
            res = reply['results'][i]
            if res['error'] or any(e['kind'] == 'UNRESOLVED' for e in res['audit']):
                lane['live'] = False
                continue
            ended = bool(res['snapshot']['ended'])
            boundary(lane, step + 1, res['channels'], reply['requests'][i], ended)
            pending[i] = bool(res['snapshot'].get('residual_pending'))
            if ended:
                lane['live'] = False
    for lane in lanes:
        for owners in lane['P'].values():
            for owner in owners:
                owner.close()
    report['cases'] += len(lanes)


def batches(paths, sim, limit=64):
    """Scenario batches whose literal sources stay within `limit` authored sets per species (the literal source's
    bound): [(paths, literal_sets)], greedily in path order. Each batch's W compiles over its own literal source."""
    from gpu_engine import effect_probe as ep
    from gpu_engine.effect_probe_device import _norm
    out, current, sets, variants = [], [], [], {}
    for path in paths:
        prepared = sim.ask(cmd='prepare', teams=ep.load_scenario(path)['teams'])['sets']
        mine = {}
        for team in prepared:
            for s in team:
                mine.setdefault(_norm(s['species']), set()).add((tuple(s['moves']), s['ability'] or '', s['item'] or '', int(s['level'])))
        if current and any(len(variants.get(k, set()) | v) > limit for k, v in mine.items()):
            out.append((current, sets)); current, sets, variants = [], [], {}
        current.append(path); sets.append(prepared)
        for k, v in mine.items():
            variants.setdefault(k, set()).update(v)
    if current:
        out.append((current, sets))
    return out


def run(shard='0/1', out=None, deadline=None, only=None):
    from gpu_engine.a2_python_pilot import Simulator, readers
    start = time.monotonic()
    index, count = (int(x) for x in shard.split('/'))
    paths = [p for p in sorted((ROOT / 'gpu_engine/effect_probes').glob('*.json'))
             if not p.name.endswith('.a2_expect.json') and (only is None or p.name in only)][index::count]
    node = os.environ.get('A_NODE', 'node')
    sim = Simulator(node, os.environ['POKEZERO_ENGINE_SHOWDOWN_ROOT'])
    root = os.environ['POKEZERO_SHOWDOWN_ROOT']
    python = readers(root, 3, True)
    admitted = frozenset(text for _, text in admitted_debug_literals())
    report = dict(schema='pokezero.a2.debug_neutrality.v1', shard=shard, admitted=len(admitted),
                  python_binding=python.binding, wire_bindings=[], cases=0, compared=0,
                  debug_lines_kept=0, both_refused=dict(W=0, P=0), both_refused_reasons={}, explained=[], unexplained=[],
                  scenario_errors=[], scenarios=len(paths))
    for group, literal_sets in batches(paths, sim):
        wire = readers(root, 3, True, literal_sets)
        report['wire_bindings'].append(dict(wire.binding, scenarios=len(group)))
        for path in group:
            if deadline is not None and time.monotonic() - start > deadline:
                report['scenario_errors'].append(dict(scenario=path.name, error='DEADLINE'))
                continue
            try:
                run_scenario(path, sim, wire, python, admitted, report)
            except Exception as error:
                report['scenario_errors'].append(dict(scenario=path.name, error='%s: %s' % (type(error).__name__, str(error)[:400])))
                try:
                    sim.close()
                except Exception:
                    pass
                sim = Simulator(node, os.environ['POKEZERO_ENGINE_SHOWDOWN_ROOT'])
    report['seconds'] = time.monotonic() - start
    if out:
        Path(out).mkdir(parents=True, exist_ok=True)
        (Path(out) / ('debug_neutrality-%d.json' % index)).write_text(json.dumps(report, indent=1, sort_keys=True, default=str))
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True)
    parser.add_argument('--shard', default='0/1')
    parser.add_argument('--deadline', type=float, default=None)
    parser.add_argument('--only', action='append', default=None, help='scenario file name (repeatable)')
    args = parser.parse_args(argv)
    report = run(args.shard, args.out, args.deadline, None if args.only is None else frozenset(args.only))
    print(json.dumps({k: (len(v) if isinstance(v, list) else v) for k, v in report.items()}, sort_keys=True, default=str))
    return 1 if report['unexplained'] or report['scenario_errors'] else 0


if __name__ == '__main__':
    sys.exit(main())
