#!/usr/bin/env python3
"""Expected duplicate-species refusal events of the directed witnesses, from SIMULATOR TRUTH (stdlib only).

Registered rule (A2 extension 5 d-e, regenerated under the arrival rule, ruled 2026-12-14 18:43Z):
  - a stream is (case, owner seat). One event per refusing stream: its FIRST refusal; a refused stream is sticky.
  - The repeating owner (its team repeats a species) refuses at the first boundary at which ANY member of a repeated
    species has publicly arrived (a switch, drag or replace line naming it): the owner's wire must then identify that
    species among its own request rows, which two rows share. Reason: 'own species must identify one request row without
    ambiguity'.
  - The opponent of a repeating side refuses at the first boundary at which TWO DISTINCT members of one repeated species
    of that side have both arrived (its public fold then sees the species twice). Reason: 'JAX public fold refused
    boundary'.
  - When both seats repeat species, each stream keeps only its earliest event.
Source: the witness harness's own simulator transcript (per-boundary simulator snapshot and new protocol lines),
independent of every reader, refusal and comparator. Nothing here reads rows, facts or refusals.

Step convention: the index of the request decided at the boundary (initial = 0), as the transcript's 'step'.
Case key: '<dir>/<scenario>/<case_id>'.

usage: a2_expected_dup_species_arrivals.py --transcript T.jsonl [--transcript T2.jsonl] --scenario-dir DIR ...
         --out a2_expected_dup_species.json [--sample]
"""
import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

SCHEMA = 'pokezero.a2.expected_dup_species.v2'
# Verbatim from stored rows (runs/held/N73/20261214T180631Z/out/folds/fold_refusals-0.json), where they appear as
# 'feed: ValueError: <reason>'.
OWNER_REASON = 'own species must identify one request row without ambiguity'
OPPONENT_REASON = 'JAX public fold refused boundary'
ARRIVAL = re.compile(r'^\|(switch|drag|replace)\|p([12])a: ([^|]+)\|')


def toid(text):
    return re.sub(r'[^a-z0-9]', '', str(text or '').lower())


def nicknamed(team):
    """The witness harness's nicknames (effect_probe.cjs nicknamed): a repeated species' second and later members are
    named '<Species><n>'; the first keeps the species name."""
    seen, out = {}, []
    for member in team:
        species = member['species']
        seen[species] = seen.get(species, 0) + 1
        out.append((species if seen[species] == 1 else f'{species}{seen[species]}', toid(species)))
    return out


def repeated(team):
    ids = [toid(m['species']) for m in team]
    return {x for x in ids if ids.count(x) > 1}


def load_scenarios(dirs):
    out = {}
    for d in dirs:
        for path in sorted(Path(d).glob('*.json')):
            try:
                data = json.loads(path.read_text())
            except ValueError:
                continue
            if not isinstance(data, dict) or 'teams' not in data or 'script' not in data:
                continue
            out[(Path(d).name, path.stem)] = (path, data, hashlib.sha256(path.read_bytes()).hexdigest())
    return out


def scenario_key(row, scenarios, prefer=None):
    """(dir, stem) of a transcript row: by its scenario path or name; a name present in several directories takes the
    transcript's declared directory (``prefer``), else effect_probes (the harness's one-per-move-id choice)."""
    name = row.get('scenario') or ''
    p = Path(name)
    if p.suffix == '.json' and p.parent.name:
        return (p.parent.name, p.stem)
    matches = [k for k in scenarios if k[1] == p.stem or scenarios[k][1].get('move') == name]
    if len(matches) > 1:
        chosen = [k for k in matches if k[0] == (prefer or 'effect_probes')]
        return chosen[0] if len(chosen) == 1 else None
    return matches[0] if matches else None


def derive(rows_by_case, scenarios):
    """Arrivals are tracked by PHYSICAL index (the stable team order of the snapshot's mons; the harness can give two
    members of one species the same name), from simulator facts only: the active index at every boundary, any member
    newly fainted since the last boundary (in singles only an active member faints), and the switch/drag/replace lines
    between boundaries. A line names a species; when that species is unique on its seat the member is known. When it
    repeats, the arriving member is the unique member of that species that is neither the seat's current active nor
    fainted; if that is not unique the line still proves an arrival of the species (enough for the owner rule), and the
    second distinct member is established only by boundary facts (never guessed)."""
    events, unresolved = [], []
    for (key, case_id), rows in sorted(rows_by_case.items()):
        path, data, _ = scenarios[key]
        teams = data['teams']
        reps = [repeated(t) for t in teams]
        if not any(reps):
            continue
        species = [[toid(m['species']) for m in t] for t in teams]
        arrived = [set(), set()]           # physical indices known to have arrived
        species_seen = [set(), set()]      # species ids proved to have arrived (any member)
        active = [None, None]
        fainted = [set(), set()]
        first = {}                         # owner seat -> (step, reason)
        for row in sorted(rows, key=lambda r: r['step']):
            for line in row.get('lines') or ():
                m = ARRIVAL.match(line)
                if not m:
                    continue
                seat = int(m.group(2)) - 1
                parts = line.split('|')
                sp = toid(parts[3].split(',')[0]) if len(parts) > 3 else ''
                if sp not in species[seat]:
                    unresolved.append({'case': f'{key[0]}/{key[1]}/{case_id}', 'line': line})
                    continue
                species_seen[seat].add(sp)
                candidates = [i for i, x in enumerate(species[seat]) if x == sp and i != active[seat] and i not in fainted[seat]]
                if len(candidates) == 1:
                    arrived[seat].add(candidates[0])
                    active[seat] = candidates[0]
                else:
                    active[seat] = None
            for seat in range(2):
                side = (row.get('sides') or [None, None])[seat] or {}
                mons = side.get('mons') or []
                if isinstance(side.get('active'), int) and 0 <= side['active'] < len(mons):
                    active[seat] = side['active']
                    arrived[seat].add(side['active'])
                    species_seen[seat].add(species[seat][side['active']])
                for i, mon in enumerate(mons):
                    if mon.get('fainted') and i not in fainted[seat]:
                        fainted[seat].add(i)
                        arrived[seat].add(i)
                        species_seen[seat].add(species[seat][i])
            for seat in range(2):
                if reps[seat] and seat not in first and species_seen[seat] & reps[seat]:
                    first[seat] = (row['step'], OWNER_REASON)
            for seat in range(2):
                other = 1 - seat
                for sp in reps[other]:
                    members = {a for a in arrived[other] if species[other][a] == sp}
                    if len(members) >= 2 and (seat not in first or row['step'] < first[seat][0]):
                        first[seat] = (row['step'], OPPONENT_REASON)
        for seat, (step, reason) in sorted(first.items()):
            events.append({'case': f'{key[0]}/{key[1]}/{case_id}', 'owner': seat, 'first_step': step, 'reason': reason,
                           'species': sorted(reps[seat] if reason == OWNER_REASON else reps[1 - seat]),
                           'scenario': f'{key[0]}/{path.name}'})
    return events, unresolved


def positives(events, scenarios):
    for event in events:
        d, stem, case_id = event['case'].split('/', 2)
        twin = scenarios.get((d, f'twin_{stem}')) or scenarios.get((d, f'{stem}_distinct'))
        ok = twin is not None and not any(repeated(t) for t in twin[1]['teams'])
        event['admitted_positive'] = f'{d}/{twin[0].stem}/{case_id}' if ok else None
    return [e for e in events if e['admitted_positive'] is None]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--transcript', action='append', required=True, help='PATH, or PATH=DIR for a transcript whose rows all belong to DIR')
    ap.add_argument('--scenario-dir', action='append', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--sample', action='store_true', help='print one row structure (keys, a lines sample) and exit')
    args = ap.parse_args(argv)
    scenarios = load_scenarios(args.scenario_dir)
    rows_by_case, transcripts, unknown = {}, [], set()
    for spec in args.transcript:
        t, _, prefer = spec.partition('=')
        transcripts.append({'path': t, 'sha256': hashlib.sha256(Path(t).read_bytes()).hexdigest()})
        with open(t) as fh:
            for line in fh:
                row = json.loads(line)
                if args.sample:
                    print(json.dumps({k: (v if k != 'snapshot' else list(v)[:12]) for k, v in row.items()})[:3000])
                    return 0
                key = scenario_key(row, scenarios, prefer or None)
                if key is None:
                    unknown.add(row.get('scenario'))
                    continue
                rows_by_case.setdefault((key, row.get('case_id') or 'base'), []).append(row)
    events, unresolved = derive(rows_by_case, scenarios)
    missing = positives(events, scenarios)
    repeating = sorted(f'{k[0]}/{k[1]}' for k, v in scenarios.items() if any(repeated(t) for t in v[1]['teams']))
    covered = sorted({e['scenario'].rsplit('.json', 1)[0] for e in events})
    listing = sorted([f'{k[0]}/{v[0].name}', v[2]] for k, v in scenarios.items())
    out = {'schema': SCHEMA, 'rule': __doc__.split('Registered rule')[1].split('Step convention')[0].strip(),
           'reasons': {'owner': OWNER_REASON, 'opponent': OPPONENT_REASON}, 'source_transcripts': transcripts,
           'authored_from': listing, 'authored_from_sha256': hashlib.sha256(json.dumps(listing, separators=(',', ':')).encode()).hexdigest(),
           'event_count': len(events), 'events': events, 'missing_positive': missing,
           'repeating_scenarios_without_rows': sorted(set(repeating) - set(covered)),
           'unresolved_arrivals': unresolved[:50], 'unknown_transcript_scenarios': sorted(x for x in unknown if x)}
    Path(args.out).write_text(json.dumps(out, indent=1, sort_keys=True) + '\n')
    print(json.dumps({'events': len(events), 'missing_positive': len(missing), 'repeating_without_rows':
                      len(out['repeating_scenarios_without_rows']), 'unresolved': len(unresolved), 'unknown': len(unknown)}))
    return 0


if __name__ == '__main__':
    sys.exit(main())
