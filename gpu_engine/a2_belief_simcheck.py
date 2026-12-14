"""Check the authored December belief expectations (A2 extension 4) against the December simulator (stdlib only).

The belief facts hold for one declared catalog universe (gpu_engine/a2_registration/a2_belief_universe.json): the
literal source of the authored sets of exactly the listed witness scenarios, each species' variants being its distinct
(moves, ability, item, level) tuples in sorted order (the lane order). For every authored belief fact this computes,
from the simulator alone:

- the hard mask: the variants consistent with every public reveal (a move, ability or item named on a line about the
  Pokemon) and every registered exclusion that fired (Intimidate not activating at a switch-in; the shown level);
  an empty mask falls back to the whole pool (reason 2, not a conflict);
- each strike's incoming set and counts: the Pokemon's damaging move followed by an untagged -damage on the
  observer's own active; the case is re-run with the attacker's set replaced by each variant (the used move kept in
  its slot) under the recorded tape, and under each of the 16 damage rolls, and the defender's exact HP drop is read
  from its owner's channel;
- the pin (first non-empty incoming set activates it, later sets intersect, a disjoint set keeps it and counts a
  conflict), the effective set, and the law-3 tail under the uniform literal prior: support = hard ∩ evidence,
  integer scores = sum of LOG_Q[count], weights exp(max(score - top, -FLOOR) / Q) normalised (constants as registered in
  src/pokezero/set_posterior_law.py, restated here, not imported).

It imports no fold, hook, encoder, law or engine module.

usage: python -m gpu_engine.a2_belief_simcheck --out DIR [--dump]
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
from pathlib import Path
import re
import sys

from gpu_engine import a2_expect_simrun as base

ROOT = Path(__file__).resolve().parents[1]
UNIVERSE = ROOT / 'gpu_engine/a2_registration/a2_belief_universe.json'
BELIEF_FIELDS = ('belief_hard', 'visible_hard', 'belief_pin', 'visible_pin', 'belief_conflicts', 'belief_effective',
                 'law_posterior')
# Registered law constants (src/pokezero/set_posterior_law.py), restated.
Q = 65536
FLOOR = 20 * Q
LOG_Q = (None, -181704, -136278, -109706, -90852, -76228, -64280, -54177, -45426, -37707, -30802, -24556, -18854,
         -13608, -8751, -4230, 0)
TAIL_TOKEN0 = 23


def toid(text):
    return re.sub(r'[^a-z0-9]', '', (text or '').lower())


def catalog(sd, universe):
    rows = {}
    for name in universe['scenarios']:
        scenario = json.loads((ROOT / 'gpu_engine/a2_witnesses' / f'{name}.json').read_text())
        path = ROOT / 'gpu_engine/a2_witnesses' / f'{name}.a2_expect.json'
        doc = json.loads(path.read_text()) if path.exists() else dict(case_id='base', facts=[])
        authored = [f for f in doc['facts'] if f['field'] in BELIEF_FIELDS]
        probe_facts = list(authored)
        if args.dump:
            probe_facts += [dict(step=k, seat_observer=o, side=1 - o, physical=p, field='belief_hard', value=None)
                            for k in range(len(scenario['script']) + 1) for o in (0, 1) for p in range(6)]
        assignment = dict(base.enumerate_cases(scenario))[doc['case_id']]
        computed = evaluate(sd, cat, dict(doc, facts=probe_facts), scenario, assignment)
        rows = []
        for f in authored:
            sim = computed[(f['step'], f['seat_observer'], f['side'], f['physical'])][f['field']]
            ok = same(sim, f['value'])
            counts['MATCH' if ok else 'DIFF'] += 1
            rows.append(dict(step=f['step'], seat_observer=f['seat_observer'], side=f['side'], physical=f['physical'],
                             field=f['field'], expected=f['value'], sim=sim, verdict='MATCH' if ok else 'DIFF'))
        dump = {f'{k[0]}:{k[1]}:{k[2]}:{k[3]}': v for k, v in computed.items()
                if v['law_posterior']['token'] >= TAIL_TOKEN0} if args.dump else {}
        results.append(dict(scenario=name, facts=rows, computed=dump))
    sd.close()
    summary = dict(schema='pokezero.a2.belief_simcheck.v1', simulator='24c80eef', counts=counts,
                   catalog={k: [list(v[0]) + list(v[1:]) for v in vs] for k, vs in cat.items()
                            if k in universe.get('species', {})})
    (args.out / 'a2_belief_simcheck.json').write_text(json.dumps(dict(summary=summary, results=results), indent=1,
                                                                 default=str))
    print(json.dumps(dict(counts=counts)))
    return 0 if counts['DIFF'] == 0 else 1


if __name__ == '__main__':
    sys.exit(main())
