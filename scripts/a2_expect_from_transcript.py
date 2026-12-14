"""Write A2 PP expectations for legal witnesses from the simulator's own per-boundary record (no reader, no engine).

Input: a transcript written by gpu_engine.a2_witness_transcript (one JSONL row per case and request boundary, the
December simulator's snapshot of every Pokemon's move ids and current PP). For each named scenario and each of the
observed side's six Pokemon (stable physical index) at every boundary, this writes:

- pp.remaining: the simulator's current PP per move slot, at that boundary;
- pp.max: the simulator's PP per move slot at boundary 0 (battle start, before any use).

With --sleep, for both sides and both observers at every boundary, it also writes the Sleep Clause facts
(sleep_clause_holder: the stable index of the living Pokemon on that side asleep from a foe, else -1; and
sleep_clause_victims: six flags marking each such Pokemon), with sleep taken from the simulator's status and its origin
(Rest or induced) from the simulator's own |-status| line; and, for each Pokemon asleep at a boundary, status,
wake_known (0: induced sleep has a random duration the observer cannot know) and, for its own side only, sleep.timer
(the simulator's remaining timer).

moves.charged is NOT written: it is the public raw charge an observer can attribute from the lines, not simulator
state. Move slots are keyed by the authored move id; the simulator's slot id must equal it (a Hidden Power slot,
which the simulator stores as 'hiddenpower', must be the authored hiddenpower<type> in the same slot).

usage: python scripts/a2_expect_from_transcript.py TRANSCRIPT.jsonl --side 0 SCENARIO.json [...]
Writes gpu_engine/a2_expect/<dir>/<scenario>.a2_expect.json next to the other expectations; refuses a case with a
simulator error, an unresolved boundary, or a scenario with axes (single-case legal witnesses only).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
CITE_REMAINING = ('simulator snapshot at this boundary (24c80eef, its moveSlots pp); sim/battle-actions.ts:339 (runMove: '
                  'one PP per declaration); sim/pokemon.ts:909-922 (deductPP)')
CITE_CLAUSE = ('simulator snapshot status at this boundary and the simulator\'s own |-status| line for its origin '
               '(24c80eef); data/mods/gen3/conditions.ts:11-12 (induced sleep), data/moves.ts:14990-14992 (Rest)')
CITE_TIMER = 'simulator snapshot statusState.time at this boundary (24c80eef); data/mods/gen3/conditions.ts:25-34'
CITE_WAKE = 'data/mods/gen3/conditions.ts:11-12 (induced sleep: random duration, never wake-known)'
CITE_MAX = ('simulator snapshot at boundary 0 (24c80eef, full PP before any use); sim/pokemon.ts:382-383, '
            'sim/battle.ts:2407-2411 (maxpp)')


def slot_ids(authored, simulated, where):
    if len(authored) != len(simulated):
        raise SystemExit(f'{where}: {len(simulated)} simulator slots for {len(authored)} authored moves')
    for a, s in zip(authored, simulated):
        if not (a == s or (s == 'hiddenpower' and a.startswith('hiddenpower'))):
            raise SystemExit(f'{where}: simulator slot {s} is not the authored {a}')
    return list(authored)


def sleep_facts(scenario, rows):
    names = [[m['species'] for m in team] for team in scenario['teams']]
    origin = [[None] * 6 for _ in range(2)]                    # 'rest' or 'induced' while asleep
    facts = []
    for r in rows:
        for line in r['lines']:
            parts = line.split('|')
            if len(parts) > 3 and parts[1] == '-status' and parts[3] == 'slp':
                side = int(parts[2][1]) - 1
                name = parts[2].split(': ', 1)[1]
                phys = names[side].index(name) if name in names[side] else [n.split('-')[0] for n in names[side]].index(name)
                origin[side][phys] = 'rest' if '[from] move: Rest' in line else 'induced'
        for side in (0, 1):
            mons = r['sides'][side]['mons']
            asleep = [m['status'] == 'slp' and not m['fainted'] and m['hp'] > 0 for m in mons]
            victims = [asleep[i] and origin[side][i] == 'induced' for i in range(6)]
            holder = victims.index(True) if any(victims) else -1
            for obs in (0, 1):
                facts.append(dict(step=r['step'], seat_observer=obs, side=side, physical=None, family='sleep',
                                  field='sleep_clause_holder', value=holder, citation=CITE_CLAUSE))
                facts.append(dict(step=r['step'], seat_observer=obs, side=side, physical=None, family='sleep',
                                  field='sleep_clause_victims', value=victims, citation=CITE_CLAUSE))
                for i, m in enumerate(mons):
                    if not asleep[i]:
                        continue
                    facts.append(dict(step=r['step'], seat_observer=obs, side=side, physical=i, family='sleep',
                                      field='status', value='slp', citation=CITE_CLAUSE))
                    if origin[side][i] == 'induced':
                        facts.append(dict(step=r['step'], seat_observer=obs, side=side, physical=i, family='sleep',
                                          field='wake_known', value=0, citation=CITE_WAKE))
                    if obs == side:
                        facts.append(dict(step=r['step'], seat_observer=obs, side=side, physical=i, family='sleep',
                                          field='sleep.timer', value=m['status_time'], citation=CITE_TIMER))
    return facts


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('transcript', type=Path)
    ap.add_argument('--side', type=int, default=0)
    ap.add_argument('--sleep', action='store_true', help='also write Sleep Clause, sleep status and timer facts')
    ap.add_argument('scenarios', nargs='+', type=Path)
    args = ap.parse_args(argv)
    rows = [json.loads(line) for line in args.transcript.read_text().splitlines() if line.strip()]
    for path in args.scenarios:
        path = path if path.is_absolute() else ROOT / path
        scenario = json.loads(path.read_text())
        if scenario.get('axes'):
            raise SystemExit(f'{path.name}: a legal witness has one case')
        mine = sorted((r for r in rows if r['scenario'] == scenario['move']), key=lambda r: r['step'])
        if not mine or [r['step'] for r in mine] != list(range(len(mine))):
            raise SystemExit(f'{path.name}: boundaries {[r["step"] for r in mine]} are not 0..n')
        bad = [r['step'] for r in mine if r.get('error')]
        if bad:
            raise SystemExit(f'{path.name}: simulator error at boundaries {bad}')
        team = scenario['teams'][args.side]
        start = mine[0]['sides'][args.side]['mons']
        facts = []
        for r in mine:
            mons = r['sides'][args.side]['mons']
            for phys, (member, mon) in enumerate(zip(team, mons)):
                where = f'{path.name} step {r["step"]} side {args.side} physical {phys}'
                ids = slot_ids(member['moves'], mon['moves'], where)
                facts.append(dict(step=r['step'], seat_observer=args.side, side=args.side, physical=phys, family='pp',
                                  field='pp.remaining', value=dict(zip(ids, mon['pp'])), citation=CITE_REMAINING))
                facts.append(dict(step=r['step'], seat_observer=args.side, side=args.side, physical=phys, family='pp',
                                  field='pp.max', value=dict(zip(ids, start[phys]['pp'])), citation=CITE_MAX))
        if args.sleep:
            facts += sleep_facts(scenario, mine)
        facts = [f for f in facts if f['step'] <= len(scenario['script'])]
        doc = dict(schema='pokezero.a2.expect.v1', dir=path.parent.name, scenario=scenario['move'], case_id='base',
                   simulator='24c80eef', randbat_variants=scenario['randbat_variants'],
                   authored_by='hand-authored from simulator source', facts=facts)
        out = ROOT / 'gpu_engine' / 'a2_expect' / path.parent.name / f"{scenario['move']}.a2_expect.json"
        out.write_text(json.dumps(doc, indent=1) + '\n')
        print(out.relative_to(ROOT), len(facts), 'facts')
    return 0


if __name__ == '__main__':
    sys.exit(main())
