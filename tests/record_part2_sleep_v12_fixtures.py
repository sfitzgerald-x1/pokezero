"""Record all four Part-2 sleep_skipped_time_refund v12 witness fixtures from real Showdown checkouts.

Writes (or byte-compares with --check) into ``tests/fixtures/kernel_witness/``:
1. ``sleep_projection_showdown.json`` — Site 4 (@revision_invariant_projection_witness):
   Rest -> Sleep Talk -> switch-out (departure, differing hidden {time, skippedTime})
   -> switch-in (re-entry) -> Sleep Talk (nonzero skipped & refunded).
2. ``sleep_projection_showdown_control.json`` — Site 4 changed-attempt control:
   Rest -> Sleep Talk -> Sleep Talk -> switch-out -> switch-in -> Sleep Talk.
3. ``sleep_wire_phase_d_origin.json`` — Site 1 (@wire_fold_witness route mode):
   Rest -> Sleep Talk -> switch-out public lines & raw simulator truth.
4. ``sleep_guarded_reference_sleep.json`` — Site 3 (@april_only_guarded_witness):
   Real 6v6 gen3randombattle choices producing a benched Rest+SleepTalk sleeper for both
   opt-ins (reference_rest_sleep, reference_joint_sleep) x all 4 revision combinations.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

from pokezero import replay_rules as rr
from pokezero.local_showdown import checkout_simulator_revision
from pokezero.randbat import load_gen3_randbat_source_cached

ROOT = Path(__file__).resolve().parents[1]
SCENARIO_DIR = ROOT / 'tests' / 'fixtures' / 'kernel_witness'
FIELD = 'sleep_skipped_time_refund'

NODE_PROGRAM = r"""
const {createRequire} = await import('node:module');
const require = createRequire(import.meta.url);
const root = process.argv[1];
const spec = JSON.parse(process.argv[2]);
const {Battle} = require(root + '/dist/sim');

function runSequence(turns) {
  const b = new Battle({formatid: 'gen3customgame', seed: [1, 2, 3, 4]});
  b.setPlayer('p1', {team: [
    {species: 'Snorlax', ability: 'Thick Fat', moves: ['rest', 'sleeptalk', 'tackle'], level: 80, gender: 'M'},
    {species: 'Gardevoir', ability: 'Synchronize', moves: ['tackle'], level: 80, gender: 'F'},
  ]});
  b.setPlayer('p2', {team: [
    {species: 'Absol', ability: 'Super Luck', moves: ['aerialace'], level: 80, gender: 'M'},
  ]});
  b.p1.active[0].hp -= 1;
  const snorlaxState = () => {
    const s = b.p1.pokemon.find(p => p.species.id === 'snorlax').statusState;
    return {time: s.time, skippedTime: s.skippedTime, startTime: s.startTime};
  };
  const publicLog = () => {
    const out = [];
    for (let i = 0; i < b.log.length; i++) {
      const line = b.log[i];
      if (line.startsWith('|t:|')) continue;
      if (line.startsWith('|split|')) {
        out.push(b.log[i + 2]);
        i += 2;
      } else {
        out.push(line);
      }
    }
    return out;
  };
  const snapshots = {};
  for (const step of turns) {
    b.makeChoices(step.p1, step.p2);
    if (step.label) {
      snapshots[step.label] = {
        statusState: snorlaxState(),
        lines: publicLog(),
      };
    }
  }
  return snapshots;
}

const out = {};
for (const [name, turns] of Object.entries(spec)) {
  out[name] = runSequence(turns);
}
process.stdout.write(JSON.stringify(out));
"""

SEQUENCES = {
    'projection_main': [
        {'p1': 'move rest', 'p2': 'move aerialace'},
        {'p1': 'move sleeptalk', 'p2': 'move aerialace'},
        {'p1': 'switch 2', 'p2': 'move aerialace', 'label': 'departure'},
        {'p1': 'switch 2', 'p2': 'move aerialace', 'label': 'reentry'},
        {'p1': 'move sleeptalk', 'p2': 'move aerialace', 'label': 'final'},
    ],
    'projection_control': [
        {'p1': 'move rest', 'p2': 'move aerialace'},
        {'p1': 'move sleeptalk', 'p2': 'move aerialace'},
        {'p1': 'move sleeptalk', 'p2': 'move aerialace'},
        {'p1': 'switch 2', 'p2': 'move aerialace', 'label': 'departure'},
        {'p1': 'switch 2', 'p2': 'move aerialace', 'label': 'reentry'},
        {'p1': 'move sleeptalk', 'p2': 'move aerialace', 'label': 'final'},
    ],
}

_KEPT = ('switch', 'drag', '-status', 'cant', 'move', 'upkeep', 'turn', '-curestatus', 'faint')


def _public_chronology(lines: list[str]) -> list[list]:
    out = []
    for line in lines:
        parts = line.split('|')
        kind = parts[1] if len(parts) > 1 else ''
        if kind not in _KEPT:
            continue
        if kind == 'upkeep':
            out.append([kind])
        elif kind == 'turn':
            out.append([kind, parts[2]])
        elif kind in ('switch', 'drag'):
            out.append([kind, parts[2], parts[3].split(',')[0]])
        elif kind == 'move':
            out.append([kind, parts[2], '[from]' in line, parts[3] if '[from]' not in line else ''])
        elif kind in ('-status', 'cant', '-curestatus'):
            out.append([kind, parts[2], parts[3]])
        else:
            out.append([kind, parts[2]])
    return out


def _run_showdown(node: str, sd_root: str) -> dict:
    res = subprocess.run(
        [node, '--input-type=module', '--eval', NODE_PROGRAM, str(sd_root), json.dumps(SEQUENCES)],
        check=True,
        capture_output=True,
        text=True,
        timeout=60,
    )
    return json.loads(res.stdout)


def _select_valid_randbat_6v6(apr_root: str) -> dict:
    """Pick deterministic 6v6 valid Gen 3 randbat teams where p1[0] knows Rest + Sleep Talk and p2[0] has a damaging move."""
    source = load_gen3_randbat_source_cached(apr_root)
    rest_st_mon = None
    damager_mon = None
    fillers = []
    for species_id in sorted(source.universes):
        uni = source.universes[species_id]
        for v in uni.variants:
            moves_low = tuple(m.lower().replace(' ', '').replace('-', '') for m in v.moves)
            row = {
                'species': uni.species,
                'level': int(v.level),
                'ability': str(v.ability),
                'item': str(v.item or ''),
                'moves': list(v.moves),
            }
            if rest_st_mon is None and 'rest' in moves_low and 'sleeptalk' in moves_low and uni.species.lower() == 'snorlax':
                rest_st_mon = row
                break
            if damager_mon is None and any(m in moves_low for m in ('nightshade', 'seismictoss', 'bodyslam', 'return', 'tackle', 'surf', 'psychic')):
                if uni.species.lower() not in ('snorlax', 'slaking', 'slakoth', 'ditto', 'castform'):
                    damager_mon = row
                    break
            if len(fillers) < 20 and uni.species.lower() not in ('snorlax', 'slaking', 'slakoth', 'ditto', 'castform'):
                fillers.append(row)
                break
    if rest_st_mon is None or damager_mon is None:
        raise RuntimeError('could not locate Snorlax Rest+SleepTalk and damager in Gen3 randbat source')
    used = {rest_st_mon['species'], damager_mon['species']}
    p1_rest = []
    p2_rest = []
    for f in fillers:
        if f['species'] in used:
            continue
        used.add(f['species'])
        if len(p1_rest) < 5:
            p1_rest.append(f)
        elif len(p2_rest) < 5:
            p2_rest.append(f)
        if len(p1_rest) == 5 and len(p2_rest) == 5:
            break
    return {
        'p1': [rest_st_mon, *p1_rest],
        'p2': [damager_mon, *p2_rest],
    }


def _provenance(revision: str, seq_name: str) -> dict:
    return {
        'tool': 'tests/record_part2_sleep_v12_fixtures.py',
        'simulator': 'pokemon-showdown',
        'revision': revision,
        'format': 'gen3customgame',
        'seed': [1, 2, 3, 4],
        'sequence': seq_name,
    }


def generate_all(*, node: str, apr_root: str, dec_root: str) -> dict[str, bytes]:
    roots = {
        rr.CHAMPION_REVISION: apr_root,
        rr.SUCCESSOR_REVISION: dec_root,
    }
    for expected_rev, sd_root in roots.items():
        observed = checkout_simulator_revision(sd_root)
        if observed != expected_rev:
            raise RuntimeError(f'Showdown at {sd_root!r} is {observed!r}, expected {expected_rev!r}')

    played = {rev: _run_showdown(node, sd_root) for rev, sd_root in roots.items()}

    # 1. Site 4: revision-invariant projection scenario (departure + reentry + post-reentry ST)
    proj_records = {}
    for rev in (rr.CHAMPION_REVISION, rr.SUCCESSOR_REVISION):
        pm = played[rev]['projection_main']
        proj_records[rev] = {
            'provenance': _provenance(rev, 'projection_main'),
            'sleeper': 'p1:snorlax',
            'public_chronology': _public_chronology(pm['final']['lines']),
            'departure': True,
            'reentry': True,
            'hidden': {
                'time': pm['departure']['statusState']['time'],
                'skippedTime': pm['departure']['statusState']['skippedTime'],
            },
            'inputs': {
                'lines': pm['final']['lines'],
                'simulator_revision': rev,
            },
        }
    projection_doc = {
        'field': FIELD,
        'records': proj_records,
    }

    # 2. Site 4: changed-attempt control (2 Sleep Talks before departure -> refunded=2 instead of 1)
    pc_dec = played[rr.SUCCESSOR_REVISION]['projection_control']
    projection_control_doc = {
        'field': FIELD,
        'control': {
            'provenance': _provenance(rr.SUCCESSOR_REVISION, 'projection_control'),
            'inputs': {
                'lines': pc_dec['final']['lines'],
                'simulator_revision': rr.SUCCESSOR_REVISION,
            },
            'raw': {
                'departure': pc_dec['departure']['statusState'],
                'reentry': pc_dec['reentry']['statusState'],
                'final': pc_dec['final']['statusState'],
            },
        },
    }

    # 3. Site 1: route-mode shared inputs (benched Rest+SleepTalk departure lines)
    dep_apr = played[rr.CHAMPION_REVISION]['projection_main']['departure']
    dep_dec = played[rr.SUCCESSOR_REVISION]['projection_main']['departure']
    phase_d_doc = {
        'field': FIELD,
        'provenance': _provenance(rr.SUCCESSOR_REVISION, 'projection_main:departure'),
        'inputs': {
            'sleeper': 'snorlax',
            'side': 'p1',
            'lines': dep_dec['lines'],
        },
        'raw_by_revision': {
            rr.CHAMPION_REVISION: dep_apr['statusState'],
            rr.SUCCESSOR_REVISION: dep_dec['statusState'],
        },
    }

    # 4. Site 3: April-only guarded routes (both opt-ins x all 4 revision combinations)
    teams_6v6 = _select_valid_randbat_6v6(apr_root)
    base_case = {
        'teams': teams_6v6,
        'seed': 17,
        'factory_rng_seed': 7,
    }
    combos = ('april_april', 'server_mismatch', 'source_mismatch', 'both_mismatch')
    guarded_doc = {
        'field': FIELD,
        'provenance': {
            'tool': 'tests/record_part2_sleep_v12_fixtures.py',
            'simulator': 'pokemon-showdown',
            'revisions': [rr.CHAMPION_REVISION, rr.SUCCESSOR_REVISION],
            'format': 'gen3randombattle',
        },
        'cases': {
            opt: {combo: dict(base_case, combo=combo, opt_in=opt) for combo in combos}
            for opt in ('reference_rest_sleep', 'reference_joint_sleep')
        },
    }

    docs = {
        'sleep_projection_showdown.json': projection_doc,
        'sleep_projection_showdown_control.json': projection_control_doc,
        'sleep_wire_phase_d_origin.json': phase_d_doc,
        'sleep_guarded_reference_sleep.json': guarded_doc,
    }
    return {
        fname: (json.dumps(doc, indent=2, sort_keys=True) + '\n').encode('utf-8')
        for fname, doc in docs.items()
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--check', action='store_true')
    mode.add_argument('--write', action='store_true')
    parser.add_argument('--out-dir', default=str(SCENARIO_DIR))
    parser.add_argument('--node', default=os.environ.get('A_NODE') or os.environ.get('NODE') or shutil.which('node'))
    parser.add_argument('--apr-root', default=os.environ.get('POKEZERO_SHOWDOWN_ROOT'))
    parser.add_argument('--dec-root', default=os.environ.get('POKEZERO_ENGINE_SHOWDOWN_ROOT'))
    args = parser.parse_args(argv)
    rendered = generate_all(node=args.node, apr_root=args.apr_root, dec_root=args.dec_root)
    out_dir = Path(args.out_dir)
    if args.write:
        out_dir.mkdir(parents=True, exist_ok=True)
        for fname, payload in sorted(rendered.items()):
            (out_dir / fname).write_bytes(payload)
            print(f'WROTE {fname} sha256={hashlib.sha256(payload).hexdigest()}')
        return 0
    for fname, payload in sorted(rendered.items()):
        committed = (out_dir / fname).read_bytes()
        if committed != payload:
            print(f'MISMATCH {fname}', file=sys.stderr)
            return 1
        print(f'EXACT {fname} sha256={hashlib.sha256(payload).hexdigest()}')
    print(f'REGEN_COMPARE_OK: {len(rendered)}/{len(rendered)} exact byte match')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
