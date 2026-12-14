"""Diagnostic: the Python view's copied-slot facts against the simulator on effect-probe witnesses.

The simulator decides copied slots: a Pokemon's current move slots that are not its base move slots (Transform's
copies). At every boundary where a seat is requested, facts_P is built for that seat and every Pokemon's
`copied_slots` is checked against the simulator's copies for that Pokemon. A move declared as copied that the
simulator does not hold as a copy fails (the anchors' READER_OVER_DECLARES_COPIED rule).

usage: python -m gpu_engine.a2_python_copied_check --out DIR --pattern NAME [--pattern NAME ...]
"""
import argparse
import json
import os
from pathlib import Path
import sys
import traceback

ROOT = Path(__file__).resolve().parents[1]


def _toid(name):
    return ''.join(ch for ch in str(name or '').lower() if ch.isalnum())


def sim_copies(snapshot, side, ever):
    """{physical: set(move ids that are or were simulator copies)}, as the anchors decide them
    (a2_applicability.Mon.slots and History.copied): every current slot of a transformed Pokemon, every other
    current slot that is not a base slot (a virtual copy), plus every copy seen earlier in the game (`ever`, updated)."""
    out = {}
    for physical, mon in enumerate(snapshot['sides'][side]['mons']):
        current = set(mon['moves'])
        now = current if mon['transform']['transformed'] else current - set(mon['transform']['base_moves'])
        ever.setdefault((side, physical), set()).update(now)
        out[physical] = set(ever[(side, physical)])
    return out


def run_case(path, sim, r, rows):
    from gpu_engine import effect_probe as ep
    from gpu_engine import a2_python_view as pv, a2_facts as F
    from gpu_engine.a2_records import sim_seat
    scenario = ep.load_scenario(path); cases = ep.enumerate_cases(scenario)
    prepared = sim.ask(cmd='prepare', teams=scenario['teams'])
    physical = tuple(tuple(_toid(s['species']) for s in team) for team in prepared['sets'])
    ties = [ep.step_inputs(scenario, c, 0)[1]['initial_tie'] for c in cases]
    started = sim.ask(cmd='start', format=scenario['format'], seed=scenario['seed'], cases=len(cases),
                      sets=prepared['sets'], initial_ties=ties, device=True)
    lanes = [dict(name='%s/%s' % (scenario['move'], c['case_id']), live=True, last=None,
                  P=[pv.PythonOwner(r, s, '%s/%s' % (scenario['move'], c['case_id']), allow_undeclared=True) for s in (0, 1)],
                  base=[{}, {}], ever={}) for c in cases]

    def boundary(lane, step, channels, requests, snapshot):
        latest = [None, None]
        for side, text in requests or ():
            latest[side] = text
        for side in (0, 1):
            owner = lane['P'][side]
            try:
                owner.feed(list(channels[side]) if channels else [], step=step)
            except pv.PRefused:
                pass
            request = json.loads(latest[side]) if latest[side] else None
            if request is not None:
                F.first_request_moves(lane['base'][side], request, side, physical)
            if snapshot['ended'] or request is None or not sim_seat(request)[0]:
                continue
            try:
                view = owner.view(request, step=step)
            except pv.PRefused as error:
                rows.append(dict(case=lane['name'], step=step, seat=side, status='P_REFUSED', reason=error.reason))
                continue
            facts = pv.facts_P(owner, view, physical, r.catalog, item_held_written=False, request=request,
                               base_moves=lane['base'][side])
            for mon_side, mons in ((1 - side, facts.opponent), (side, facts.own)):
                truth = sim_copies(snapshot, mon_side, lane['ever'])
                for mon in mons:
                    if mon is None or not 0 <= mon.physical < 6:
                        continue
                    declared = set(mon.copied_slots)
                    copies = truth.get(mon.physical, set())
                    if not declared and not copies:
                        continue
                    over = sorted(declared - copies)
                    rows.append(dict(case=lane['name'], step=step, seat=side, side=mon_side, physical=mon.physical,
                                     species=mon.species, declared=sorted(declared), simulator=sorted(copies),
                                     over_declared=over, status='FAIL' if over else 'PASS'))

    for i, lane in enumerate(lanes):
        boundary(lane, 0, started['channels'][i], started['requests'][i], started['snapshots'][i])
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
            boundary(lane, step + 1, res['channels'], reply['requests'][i], res['snapshot'])
            pending[i] = bool(res['snapshot'].get('residual_pending'))
            if res['snapshot']['ended']:
                lane['live'] = False


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True)
    parser.add_argument('--pattern', action='append', required=True)
    parser.add_argument('--case', action='append', default=None, help='keep only these case ids (scenario/case)')
    args = parser.parse_args(argv)
    from gpu_engine.a2_python_pilot import Simulator, readers
    r = readers(os.environ['POKEZERO_SHOWDOWN_ROOT'], 3, True)
    sim = Simulator(os.environ.get('A_NODE', 'node'), os.environ['POKEZERO_ENGINE_SHOWDOWN_ROOT'])
    rows, errors = [], []
    for name in args.pattern:
        path = ROOT / 'gpu_engine/effect_probes' / (name + '.json')
        try:
            run_case(path, sim, r, rows)
        except Exception as error:
            errors.append(dict(scenario=name, error='%s: %s' % (type(error).__name__, error), trace=traceback.format_exc()[-1500:]))
    if args.case:
        rows = [x for x in rows if x['case'] in args.case]
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    summary = dict(rows=len(rows), passed=sum(x['status'] == 'PASS' for x in rows),
                   failed=sum(x['status'] == 'FAIL' for x in rows), refused=sum(x['status'] == 'P_REFUSED' for x in rows),
                   errors=errors)
    (out / 'copied_check.json').write_text(json.dumps(dict(summary=summary, rows=rows), indent=1, sort_keys=True, default=str))
    print(json.dumps(summary, sort_keys=True, default=str))
    return 0 if not errors else 1


if __name__ == '__main__':
    sys.exit(main())
