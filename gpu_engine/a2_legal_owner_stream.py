"""Legal owner-stream games for the source guard's PP keys: what the December simulator does in each game (stdlib only).

A legal owner-stream game is an effect-probe scenario whose two teams are exact variants of the bound December set
source (scripts/check_a2_legality.py) and whose script fires one or more source-guard branch keys with no state edit.
Its top-level ``a2_guard_keys`` names every key it fires: branch, context, firing_step, side, physical (the owner
member), move, and ``require``: the recorded template's required protocol lines (gpu_engine/a2_witnesses/guard/
<template>.json, guard_source.require), with the template's nicknames replaced by the game's own identities.

For every game this drives the scenario through the December simulator (gpu_engine/effect_probe.cjs, the probe's own
semantic chance tape, as gpu_engine.a2_expect_simrun does) and reports, from the simulator alone:

- per boundary: turn, each side's active member, every member's HP, status and per-move PP, the owner's request
  (move mask or forced switch) and the owner's protocol lines new at that boundary;
- per key: FIRED when its required lines (``require``) occur in order on the owner's channel, searched from the lines
  new at boundary ``firing_step - span`` (``span`` 0 by default: all within the firing step), the last of them among
  the lines new at boundary ``firing_step``, and the owner has a request at that boundary (the battle has not ended);
  else the first unmet condition;
- ``--write-expect``: PP facts for each key's owner member at its firing boundary and the boundary before it, written
  as gpu_engine/a2_expect/<dir>/<game>.a2_expect.json with the game's matched variant ids. Each value is the simulator
  snapshot's own, cited to it and to the simulator source lines that charge it. Nothing here reads a reader, and
  nothing here checks legality (scripts/check_a2_legality.py is the one checker). A game tagged ENCORE_NONPP also
  gets the encored member's encore_turns and encore_state from its Encore's start to its firing step.

usage: python -m gpu_engine.a2_legal_owner_stream --out DIR [--write-expect] [--variants LEGALITY_RECEIPT] FILES ...
Exit 0 when every key of every game fires.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import sys

from gpu_engine import a2_expect_simrun as S

ROOT = Path(__file__).resolve().parents[1]


def owner_lines(case, k):
    """The owner's (p1) channel lines new at boundary k."""
    b = case['boundaries']
    before = len(b[k - 1]['channels'][0]) if k > 0 else 0
    return b[k]['channels'][0][before:]


def owner_requested(snap):
    if snap.get('ended'):
        return False
    return any(snap['sides'][0]['mask'])


def check_key(case, key):
    b = case['boundaries']
    k = key['firing_step']
    if k >= len(b):
        return dict(verdict='NO_BOUNDARY', detail=f'{len(b)} boundaries')
    chan = b[k]['channels'][0]
    start_new = len(b[k - 1]['channels'][0]) if k > 0 else 0
    # the required lines are searched from the start of boundary (firing_step - span)'s new lines: span 0 means all
    # of them belong to the firing step itself
    first = k - int(key.get('span') or 0)
    pos = len(b[first - 1]['channels'][0]) if first > 0 else 0
    hits = []
    for rx in key['require']:
        pat = re.compile(rx)
        while pos < len(chan) and not pat.search(chan[pos]):
            pos += 1
        if pos >= len(chan):
            return dict(verdict='MISSING_LINE', detail=rx, hits=hits)
        hits.append(pos)
        pos += 1
    if hits and hits[-1] < start_new:
        return dict(verdict='EARLY', detail=f'last required line at {hits[-1]}, boundary {k} starts at {start_new}',
                    hits=hits)
    if not owner_requested(b[k]['snapshot']):
        return dict(verdict='NO_OWNER_REQUEST', detail='battle ended or owner not requested', hits=hits)
    return dict(verdict='FIRED', hits=hits, lines=[chan[i] for i in hits])


def boundary_view(case, k):
    snap = case['boundaries'][k]['snapshot']
    sides = []
    for s, sd in enumerate(snap['sides']):
        sides.append(dict(active=sd['active'], spikes=sd['spikes'], mons=[
            dict(i=i, hp=f"{m['hp']}/{m['maxhp']}", status=m['status'], pp=dict(zip(m['moves'], m['pp'])),
                 encore=m['volatiles']['encore'], choicelock=m['volatiles']['choicelock'], item=m['item'],
                 **({'stats': m['transform']['stats'], 'species': m['transform']['species']} if k == 0 else {}))
            for i, m in enumerate(sd['mons'])]))
    return dict(k=k, turn=snap['turn'], ended=snap['ended'], winner=snap['winner'],
                owner_mask=snap['sides'][0]['mask'], foe_mask=snap['sides'][1]['mask'], sides=sides,
                new_owner_lines=owner_lines(case, k), error=case['boundaries'][k].get('error'))


AUTHORED_BY = 'hand-authored from simulator source'   # the expectation schema's fixed value (tests/test_a2_witness_expectations.py)
PP_CITE = ('simulator snapshot at this boundary (24c80eef, its moveSlots pp); sim/battle-actions.ts:339 (runMove: one PP '
           'per declaration); sim/pokemon.ts:909-922 (deductPP)')
PRESSURE_CITE = ('; data/mods/gen3/scripts.ts:196-209 (useMove: the Pressure extra from each pressure target), '
                 'data/mods/gen4/abilities.ts:374-380 (Pressure: +1, never against itself); sim/pokemon.ts:812-868 '
                 '(getMoveTargets: a foe-targeted move has the foe as pressure target, a self-targeted move only the '
                 'user, mustpressure uses all foes)')


def _line(root, rel, pattern, after=None, within=200):
    """'rel:N' for the first line matching pattern (after the line matching ``after``, within ``within`` lines)."""
    lines = (Path(root) / rel).read_text().splitlines()
    start = 0
    end = len(lines)
    if after is not None:
        start = next(i for i, l in enumerate(lines) if re.search(after, l))
        end = min(len(lines), start + within)
    for i in range(start, end):
        if re.search(pattern, lines[i]):
            return i + 1
    raise LookupError(f'{rel}: no line matching {pattern!r}')


def encore_cites(root):
    start = _line(root, 'data/moves.ts', r"'-start', target, 'Encore'", after=r'^\tencore: \{')
    end = _line(root, 'data/moves.ts', r"'-end', target, 'Encore'", after=r'^\tencore: \{')
    head = _line(root, 'data/moves.ts', r'^\tencore: \{')
    gen3 = _line(root, 'data/mods/gen3/moves.ts', r'^\tencore: \{')
    turn = _line(root, 'sim/battle.ts', r"this\.add\('turn', this\.turn\)")
    return dict(
        turns=(f"the owner's own protocol channel up to this boundary (24c80eef): Encore begins at data/moves.ts:{start} "
               f"(-start Encore) and ends at data/moves.ts:{end} (-end Encore); each sim/battle.ts:{turn} (|turn|) "
               f"since the start is one elapsed turn"),
        state=(f"simulator snapshot at this boundary (24c80eef, the encored member's volatiles.encore move and duration); "
               f"data/moves.ts:{head} (Encore), data/mods/gen3/moves.ts:{gen3} (Gen 3 Encore)"))


def facts_for(scenario, case, root=None):
    """PP facts for each key's owner member at its firing boundary and the one before, read from the simulator
    snapshot (the values) and cited to the simulator source lines that charge them; for an ENCORE_NONPP game, the
    encored member's Encore facts at every boundary from the Encore's start to its firing step."""
    facts, seen = [], set()
    b = case['boundaries']
    for key in scenario.get('a2_guard_keys', []):
        side, phys, k = key['side'], key['physical'], key['firing_step']
        for step in (k - 1, k):
            if step < 0 or step >= len(b) or (step, side, phys) in seen:
                continue
            seen.add((step, side, phys))
            mon = b[step]['snapshot']['sides'][side]['mons'][phys]
            cite = PP_CITE + (PRESSURE_CITE if key['context'] == 'pressure' else '')
            facts.append(dict(step=step, seat_observer=side, side=side, physical=phys, family='pp',
                              field='pp.remaining', value=dict(zip(mon['moves'], mon['pp'])), citation=cite))
    sem = [x for x in scenario.get('a2_semantic_keys') or [] if isinstance(x, dict) and x.get('id') == 'ENCORE_NONPP']
    if sem:
        cites = encore_cites(root)
        enc_keys = [x for x in scenario.get('a2_guard_keys', []) if x['branch'] == 'ENCORED']
        for x in sem:
            for key in enc_keys:
                side, phys = key['side'], key['physical']
                for step in range(max(0, x['firing_step'] - 1), key['firing_step'] + 1):
                    mon = b[step]['snapshot']['sides'][side]['mons'][phys]
                    enc = mon['volatiles']['encore']
                    turns, _ = S.sim_value(dict(seat_observer=side, side=side, physical=phys, field='encore_turns'),
                                           case, step)
                    facts.append(dict(step=step, seat_observer=side, side=side, physical=phys, family='encore',
                                      field='encore_turns', value=turns, citation=cites['turns']))
                    facts.append(dict(step=step, seat_observer=side, side=side, physical=phys, family='encore',
                                      field='encore_state',
                                      value=None if enc is None else dict(move=enc['move'], duration=enc['duration']),
                                      citation=cites['state']))
    return facts


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--out', type=Path, default=Path(os.environ.get('HELD_OUT', '.')))
    ap.add_argument('--showdown-root', default=os.environ.get('POKEZERO_ENGINE_SHOWDOWN_ROOT'))
    ap.add_argument('--node', default=os.environ.get('A_NODE', 'node'))
    ap.add_argument('--write-expect', action='store_true')
    ap.add_argument('--variants', type=Path, default=None, help='legality receipt: matched variant ids per member')
    ap.add_argument('files', nargs='+', type=Path)
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    matched = {}
    if args.variants:
        for entry in json.loads(args.variants.read_text())['scenarios']:
            teams = [[], []]
            for m in entry['members']:
                teams[m['side']].append(m['matches'][0] if len(m['matches']) == 1 else None)
            matched[Path(entry['scenario']).stem] = teams
    sd = S.Showdown(args.node, args.showdown_root)
    report, all_fired = [], True
    for path in args.files:
        scenario = json.loads(path.read_text())
        name = scenario['move']
        entry = dict(game=name, path=str(path))
        try:
            case = S.run_case(sd, scenario, 'base', {})
        except Exception as exc:
            entry['error'] = str(exc)[:2000]
            all_fired = False
            report.append(entry)
            continue
        entry['errors'] = case['errors']
        entry['boundaries'] = [boundary_view(case, k) for k in range(len(case['boundaries']))]
        entry['keys'] = []
        for key in scenario.get('a2_guard_keys', []):
            res = check_key(case, key)
            entry['keys'].append(dict({x: key[x] for x in ('branch', 'context', 'firing_step', 'physical', 'move')},
                                      **res))
            all_fired &= res['verdict'] == 'FIRED'
        all_fired &= not case['errors']
        if args.write_expect:
            facts = facts_for(scenario, case, args.showdown_root)
            rel = path.resolve().parent.relative_to(ROOT / 'gpu_engine')
            doc = dict(schema='pokezero.a2.expect.v1', dir=rel.as_posix(), scenario=name, case_id='base',
                       simulator='24c80eef', authored_by=AUTHORED_BY,
                       randbat_variants=scenario.get('randbat_variants') or matched.get(name), facts=facts)
            target = args.out / 'a2_expect' / rel / f'{name}.a2_expect.json'
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(json.dumps(doc, indent=1) + '\n')
            entry['facts_written'] = len(facts)
        report.append(entry)
    sd.close()
    summary = [dict(game=e['game'], error=e.get('error'), errors=len(e.get('errors') or []),
                    steps=len(e.get('boundaries') or []) - 1,
                    keys={f"{k['branch']}/{k['context']}": k['verdict'] for k in e.get('keys', [])}) for e in report]
    (args.out / 'a2_legal_owner_stream.json').write_text(json.dumps(dict(
        schema='pokezero.a2.legal_owner_stream.v1', simulator='24c80eef', summary=summary, games=report), indent=1))
    print(json.dumps(summary, indent=1))
    return 0 if all_fired else 1


if __name__ == '__main__':
    sys.exit(main())
