#!/usr/bin/env python3
"""Enumerate the expected duplicate-species wire exceptions of the directed witnesses (stdlib only; reads no run).

A2 extension 5 (d-e): before any evidence, the set of (case, owner side, first refusal boundary step, reason) is
enumerated independently from the authored witness teams and requests, and the observed set of wire refusals for this
reason must equal it exactly. Every exception names an equivalent admitted positive witness.

Rule, from the authored scenario files alone:
  - a case's owner side `s` is an exception when its authored team repeats a species (identity: the species name
    normalised to lowercase alphanumerics, as the simulator's request `details` spells it);
  - the owning wire parses the whole own team from every own request (`side.pokemon`, all six members whether or not
    they have arrived), and refuses when two request rows share a species
    (gpu_engine/public_sleep.py parse_own_status: 'own species must identify one request row without ambiguity');
  - in Gen 3 singles both seats receive a request at the battle's start (Custom Game has no team preview), so the
    first refusal boundary is the initial boundary, step 0 (step convention: initial = 0); the refusal is sticky, so
    every later step of that owner is refused for the same first reason;
  - every case of a scenario (its axes' Cartesian product, case id 'base' without axes) and both owners are
    enumerated separately, so an earlier refusal of another kind cannot hide an expected one;
  - a case key is '<dir>/<scenario>/<case_id>', dir being the witness directory's basename.
The equivalent positive (`admitted_positive`, a case key) is the case of the scenario `<name>_distinct` or
`twin_<name>` in the same directory (the same script with the repeated member replaced by a distinct species), with the
same case id (else its first case), when exactly one such scenario exists and it repeats no species; otherwise it is null and the scenario is listed in
`missing_positive`. A positive's admission (compared at every step, no refusal) is checked by the run.

usage: a2_expected_dup_species.py --scenario-dir gpu_engine/effect_probes --scenario-dir gpu_engine/pin_gate_scenarios
         --scenario-dir gpu_engine/a2_witnesses --out gpu_engine/a2_registration/a2_expected_dup_species.json
"""
import argparse
import hashlib
import itertools
import json
import re
from pathlib import Path

SCHEMA = 'pokezero.a2.expected_dup_species.v1'
REASON = 'ambiguous own species'


def toid(text):
    return re.sub(r'[^a-z0-9]', '', str(text or '').lower())


def case_ids(scenario):
    axes = scenario.get('axes', [])
    out = []
    for values in itertools.product(*(axis['values'] for axis in axes)):
        label = ','.join(f'{axis["name"]}={value}' for axis, value in zip(axes, values)) or 'base'
        out.append(label)
    return out


def repeated(team):
    ids = [toid(member['species']) for member in team]
    return sorted({x for x in ids if ids.count(x) > 1})


def load(dirs):
    scenarios = {}
    for d in dirs:
        for path in sorted(Path(d).glob('*.json')):
            if path.name.endswith('.a2_expect.json'):
                continue
            data = json.loads(path.read_text())
            if not isinstance(data, dict) or 'teams' not in data or 'script' not in data:
                continue
            scenarios.setdefault(data['move'], []).append((path, data, hashlib.sha256(path.read_bytes()).hexdigest()))
    return scenarios


def enumerate_expected(scenarios):
    events, missing = [], []
    for name, versions in sorted(scenarios.items()):
      for path, data, sha in versions:
        for owner, team in enumerate(data['teams']):
            species = repeated(team)
            if not species:
                continue
            twins = [t for twin_name in (name + '_distinct', 'twin_' + name) for t in scenarios.get(twin_name) or []
                     if t[0].parent.name == path.parent.name]
            twin = twins[0] if len(twins) == 1 else None
            twin_ok = twin is not None and not any(repeated(t) for t in twin[1]['teams'])
            twin_cases = case_ids(twin[1]) if twin_ok else []
            if not twin_ok:
                missing.append(dict(scenario=f'{path.parent.name}/{name}', owner=owner, species=species))
            for case_id in case_ids(data):
                positive = None
                if twin_ok:
                    positive = (f'{twin[0].parent.name}/{twin[1]["move"]}/'
                                f'{case_id if case_id in twin_cases else twin_cases[0]}')
                events.append(dict(case=f'{path.parent.name}/{name}/{case_id}', owner=owner, first_step=0, reason=REASON,
                                   admitted_positive=positive, species=species,
                                   scenario=f'{path.parent.name}/{path.name}'))
    return events, missing


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--scenario-dir', action='append', required=True)
    ap.add_argument('--out', required=True)
    args = ap.parse_args(argv)
    scenarios = load(args.scenario_dir)
    events, missing = enumerate_expected(scenarios)
    listing = sorted([f'{p.parent.name}/{p.name}', s] for versions in scenarios.values() for p, _, s in versions)
    collisions = sorted(name for name, versions in scenarios.items()
                        if len({p.parent.name for p, _, _ in versions}) < len(versions))
    out = dict(schema=SCHEMA, reason=REASON,
               rule=__doc__.split('Rule, from the authored scenario files alone:')[1].split('usage:')[0].strip(),
               authored_from=listing,
               authored_from_sha256=hashlib.sha256(json.dumps(listing, separators=(',', ':')).encode()).hexdigest(),
               event_count=len(events), events=events, missing_positive=missing,
               name_collisions=collisions)
    Path(args.out).write_text(json.dumps(out, indent=1, sort_keys=True) + '\n')
    print(json.dumps(dict(scenarios=len(listing), events=len(events), missing_positive=len(missing),
                          name_collisions=len(collisions))))


if __name__ == '__main__':
    main()
