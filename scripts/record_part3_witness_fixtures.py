"""Record, or byte-compare, part 3's witness fixtures in tests/fixtures/kernel_witness.

usage (from the repository root, with both verified simulator checkouts and Node):
    POKEZERO_SHOWDOWN_ROOT=<April checkout> POKEZERO_ENGINE_SHOWDOWN_ROOT=<December checkout> \
        python scripts/record_part3_witness_fixtures.py --check      # regenerate into a temporary folder, compare bytes
    ... python scripts/record_part3_witness_fixtures.py --write      # regenerate in place

--check fails on any missing, extra or changed byte. One field is masked: the wall-clock '|t:|' line (MASKED_PREFIXES).

- Kernel scenarios for pursuit_faint_order, truant_state and hazard_ko_source_cleanup, and one control per rule (a
  recorded December probe of the same rule where it does not fire): gpu_engine.effect_probe.run_scenario of the named
  effect probe's first case against the December checkout. The inputs are the probe case and the rows the simulator
  prepared; the outcome is tests.part3_kernel_engine.consequences of the simulator's own snapshots.
- phazing_switch_in's observation control: one December recording of a drag case (phazing_switch_in.control.json);
- phazing_switch_in's coincident cases and controls: every drag/Roar/Whirlwind effect probe case, run on BOTH
  checkouts with the same inputs; each file holds one outcome per revision. The controls are the drag cases another
  rule (hazard_ko_source_cleanup) separates.
- The two infatuation clean-up sites' invariance record: tests/truant_two_state_witness.cjs on both checkouts, plus
  two controls derived from the December record.
- The Truant protocol-world wire-fold record: Showdown's BattleStream owning wire for a repeat-copy Truant battle on
  both checkouts, at the Turn 5 decision where the opposing holder's phase is determined at April and unknown at
  December.
- The admitted December set list (data/random-battles/gen3/sets.json), copied byte for byte.
"""
import argparse
import copy
import filecmp
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'src')]
from gpu_engine import effect_probe as probe, team_pool  # noqa: E402
from pokezero import replay_rules as rr  # noqa: E402
from tests import part3_kernel_engine as K  # noqa: E402

FIXTURES = ROOT / 'tests/fixtures/kernel_witness'
APRIL, DECEMBER = rr.CHAMPION_REVISION, rr.SUCCESSOR_REVISION
SCRIPT = 'scripts/record_part3_witness_fixtures.py'
TOOL = f'gpu_engine.effect_probe.run_scenario against the verified simulator checkout ({SCRIPT})'
POOL_SEED = 650000000
KERNEL = {
    'pursuit_faint_order': ('pin_n12_pursuit_dbond_lastmon_no_spikes', 'pin_n12_pursuit_without_dbond_no_spikes'),
    'truant_state': ('pin_n11_truant_repeat_residual_faint', 'pin_n11_truant_first_trace'),
    'hazard_ko_source_cleanup': ('pin_attract_switch_spikes_ko_source_returns', 'pin_attract_spikes_control_last_survives'),
}
DRAG_CONTROLS = {'pin_attract_drag_spikes_ko_source_returns': 'hazard_ko_source_cleanup',
                 'pin_attract_drag_spikes_ko_source_returns_first_seat': 'hazard_ko_source_cleanup'}
PHAZING_CONTROL = ('natcure_drag', 0)   # a December drag case whose actives differ from the first coincident case
DRAG_SKIP = {'pin_n4_knockoff_trick_drag_and_baton'}   # differs only in protocol line order, not on the compared keys
SCENARIOS = 'tests/fixtures/truant_two_state/scenarios.json'
DISCRIMINATING = 'attract_switch_spikes_ko_source_returns'
HOLDER, SOURCE = [1, 0], [0, 0]
# The one masked field: the simulator's wall-clock '|t:|<unix seconds>' protocol line, which differs on every run and
# which no witness reads. Every other line of the recorded log is kept verbatim.
MASKED_PREFIXES = ('|t:|',)


class Recording:
    """The simulator bridge, keeping every reply (the prepared rows, the start snapshot and each step)."""

    def __init__(self, inner):
        self.inner, self.replies = inner, []

    def ask(self, **command):
        reply = self.inner.ask(**command)
        self.replies.append((command.get('cmd'), copy.deepcopy(reply)))
        return reply


def write(out, name, data):
    (out / name).write_text(json.dumps(data, indent=1, sort_keys=True) + '\n')


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _bench(revision, root, node):
    """The probe engine and simulator bridge at one checkout (a two-team pool from a fixed seed, for the tables)."""
    with tempfile.TemporaryDirectory() as tmp:
        pool = Path(tmp) / 'pool.npz'
        team_pool.generate(pool, teams=2, seed_start=POOL_SEED, node=node, showdown_root=root, source_commit_label=revision)
        metadata, _ = probe.load_pool(pool, None)
    vocabulary_sha = hashlib.sha256(json.dumps(metadata['vocabulary'], sort_keys=True).encode()).hexdigest()
    return metadata, vocabulary_sha, probe.Engine(metadata, lanes=1), probe.Showdown(node, root)


def _one_case(name, index):
    path = f'gpu_engine/effect_probes/{name}.json'
    source = probe.load_scenario(str(ROOT / path))
    case = probe.enumerate_cases(source)[index]
    one = copy.deepcopy(source)
    one['axes'] = [dict(axis, values=[case['assignment'][axis['name']]]) for axis in source.get('axes', [])]
    return path, case, one


def _run(one, case, engine, showdown, metadata, vocabulary_sha):
    rec = Recording(showdown)
    result = probe.run_scenario(one, engine, rec, metadata)
    prepared = next(r for c, r in rec.replies if c == 'prepare')
    started = next(r for c, r in rec.replies if c == 'start')
    steps = [r['results'][0] for c, r in rec.replies if c == 'step']
    log = list(started['detectors'][0]['log']) + [line for s in steps for line in (s.get('detector') or {}).get('log', [])]
    log = [line for line in log if not line.startswith(MASKED_PREFIXES)]
    projected = [K.project_snapshot(s['snapshot']) for s in steps]
    end = next((i for i, p in enumerate(projected) if p['ended']), len(projected) - 1)
    pp_lengths = [len(started['snapshots'][0]['sides'][s]['mons'][0]['pp']) for s in range(2)]
    inputs = dict(args=[], kwargs=dict(probe=one, case=dict(case_id=case['case_id'], assignment=case['assignment']),
                                       rows=prepared['rows'], genders=prepared.get('genders'),
                                       vocabulary_sha256=vocabulary_sha, pp_lengths=pp_lengths))
    return dict(status=result['results'][0]['status'], log=log, inputs=inputs,
                outcome=K.consequences(projected[:end + 1], pp_lengths))


def kernel(out, node, roots):
    metadata, vocabulary_sha, engine, showdown = _bench(DECEMBER, roots[DECEMBER], node)
    try:
        for field, names in KERNEL.items():
            for role, name in zip(('witness', 'control'), names):
                path, case, one = _one_case(name, 0)
                got = _run(one, case, engine, showdown, metadata, vocabulary_sha)
                if got['status'] != 'EXACT':
                    raise SystemExit(f'{name}: the December probe is {got["status"]}, not EXACT')
                scenario = dict(
                    field=field, value=getattr(rr.described_rules(DECEMBER), field), revision=DECEMBER,
                    provenance=dict(revision=DECEMBER, tool=TOOL, source_probe=path, source_probe_sha256=_sha(ROOT / path),
                                    case=case, probe_status_at_recording=got['status'], role=role),
                    inputs=got['inputs'], log=got['log'], outcome=got['outcome'])
                write(out, f'{field}.json' if role == 'witness' else f'{field}.control.json', scenario)
        # phazing_switch_in's observation control: one December recording of a drag case, with its own outcome on
        # every compared key, so the runner and extractor must reproduce it (the coincident cases record both
        # revisions and cannot serve as that control).
        name, index = PHAZING_CONTROL
        path, case, one = _one_case(name, index)
        got = _run(one, case, engine, showdown, metadata, vocabulary_sha)
        if got['status'] != 'EXACT':
            raise SystemExit(f'{name}: the December probe is {got["status"]}, not EXACT')
        write(out, 'phazing_switch_in.control.json', dict(
            field='phazing_switch_in', revision=DECEMBER,
            provenance=dict(revision=DECEMBER, tool=TOOL, source_probe=path, source_probe_sha256=_sha(ROOT / path),
                            case=case, probe_status_at_recording=got['status'], role='observation control'),
            inputs=got['inputs'], log=got['log'], outcome=got['outcome']))
    finally:
        showdown.close()


def coincident(out, node, roots):
    names = sorted(p.stem for p in (ROOT / 'gpu_engine/effect_probes').glob('*.json')
                   if any(k in p.stem for k in ('drag', 'roar', 'phaze', 'whirlwind')) and p.stem not in DRAG_SKIP)
    runs = {}
    for revision in (DECEMBER, APRIL):
        metadata, vocabulary_sha, engine, showdown = _bench(revision, roots[revision], node)
        try:
            for name in names:
                cases = probe.enumerate_cases(probe.load_scenario(str(ROOT / f'gpu_engine/effect_probes/{name}.json')))
                for index in range(len(cases)):
                    path, case, one = _one_case(name, index)
                    runs[revision, name, index] = _run(one, case, engine, showdown, metadata, vocabulary_sha)
        finally:
            showdown.close()
    for (revision, name, index), dec in sorted(runs.items()):
        if revision != DECEMBER:
            continue
        apr = runs[APRIL, name, index]
        path = f'gpu_engine/effect_probes/{name}.json'
        role = 'control' if name in DRAG_CONTROLS else 'case'
        records = {r: dict(provenance=dict(revision=r, tool=TOOL, source_probe=path, source_probe_sha256=_sha(ROOT / path),
                                           probe_status_at_recording=x['status']), outcome=x['outcome'])
                   for r, x in ((DECEMBER, dec), (APRIL, apr))}
        write(out, f'phazing_{role}.{name}.{index}.json',
              dict(field=DRAG_CONTROLS.get(name, 'phazing_switch_in'), inputs=dec['inputs'], records=records))


def invariance(out, node, roots):
    records = {}
    for revision in (APRIL, DECEMBER):
        done = subprocess.run([node, 'tests/truant_two_state_witness.cjs', roots[revision], SCENARIOS], cwd=ROOT,
                              capture_output=True, text=True, check=True, timeout=600)
        run = next(r for r in json.loads(done.stdout)['scenarios'] if r['name'] == DISCRIMINATING)
        raw = [[[s, k, list(m['attract_source'])] for s in (0, 1) for k, m in enumerate(b['sides'][s]['mons'])
                if m['attract_source'] is not None] for b in run['boundaries']]
        boundary = next(b for b in run['boundaries']
                        if list(b['sides'][HOLDER[0]]['mons'][HOLDER[1]]['attract_source'] or ()) == SOURCE)
        inputs = dict(active=[int(boundary['sides'][s]['active']) for s in (0, 1)],
                      hp=[[int(m['hp']) for m in boundary['sides'][s]['mons']] + [0] * (6 - len(boundary['sides'][s]['mons']))
                          for s in (0, 1)],
                      holder=HOLDER)
        records[revision] = dict(provenance=dict(revision=revision, scenario=DISCRIMINATING,
                                                 tool=f'tests/truant_two_state_witness.cjs at the verified checkout ({SCRIPT})'),
                                 raw=raw, inputs=inputs)
    write(out, 'attract_sites.invariance.json', dict(field='hazard_ko_source_cleanup', records=records))
    base = records[DECEMBER]['inputs']
    other = copy.deepcopy(base)
    other['active'][0] = 2                         # a different, living opposing active
    fainted = copy.deepcopy(base)
    fainted['hp'][HOLDER[0]][HOLDER[1]] = 0        # the holder fainted
    tool = dict(revision=DECEMBER, tool=f'derived from the December record of {DISCRIMINATING} ({SCRIPT})')
    write(out, 'attract_sites.control.other_active.json', dict(field='hazard_ko_source_cleanup', control=dict(
        provenance=dict(tool, change='opposing active is party slot 2'), inputs=other)))
    write(out, 'attract_sites.control.holder_fainted.json', dict(field='hazard_ko_source_cleanup', control=dict(
        provenance=dict(tool, change='holder hp 0'), inputs=fainted)))


WIRE_FOLD_FILE = 'truant_protocol_world.wire_fold.json'
WIRE_FOLD_TEAMS = (
    ('tyranitar', 'gardevoir', 'shedinja', 'starmie', 'skarmory', 'swampert'),
    ('slaking', 'blissey', 'metagross', 'snorlax', 'zapdos', 'gengar'),
)
WIRE_FOLD_SCRIPT = (
    ('switch Gardevoir', 'move earthquake'),
    ('move calmmind', 'move earthquake'),
    ('switch Shedinja', 'move earthquake'),
    ('switch Gardevoir', ''),
    ('move calmmind', 'switch Blissey'),
)
WIRE_FOLD_SEED = [1, 2, 3, 4]
WIRE_FOLD_JS = r"""
const path = require("node:path");
const root = process.argv[1];
const cfg = JSON.parse(process.argv[2]);
const {BattleStream, getPlayerStreams} = require(path.join(root, "dist/sim/index.js"));
(async () => {
  const bs = new BattleStream();
  const streams = getPlayerStreams(bs);
  const p2Lines = [];
  const p1Reqs = [], p2Reqs = [];
  let done = false;
  const waiters = [];
  const notify = () => { while (waiters.length) waiters.shift()(); };
  const readStream = async (name, stream) => {
    for await (const chunk of stream) {
      for (const line of chunk.split("\n")) {
        if (!line) continue;
        if (name === "p2") p2Lines.push(line);
        if (line.startsWith("|request|")) {
          const req = JSON.parse(line.slice(9));
          if (name === "p1") p1Reqs.push(req);
          if (name === "p2") p2Reqs.push(req);
          notify();
        }
      }
    }
    done = true;
    notify();
  };
  readStream("p1", streams.p1);
  readStream("p2", streams.p2);
  await streams.omniscient.write(
    `>start ${JSON.stringify({formatid: "gen3randombattle", seed: cfg.seed, strictChoices: true})}\n` +
    `>player p1 ${JSON.stringify({name: "p1", team: cfg.p1})}\n` +
    `>player p2 ${JSON.stringify({name: "p2", team: cfg.p2})}`
  );
  const waitFor = async (pred) => {
    while (!pred() && !done) await new Promise(res => waiters.push(res));
  };
  let i1 = 0, i2 = 0;
  for (const [c1, c2] of cfg.script) {
    await waitFor(() => p1Reqs.length > i1 && p2Reqs.length > i2);
    const req1 = p1Reqs[i1++], req2 = p2Reqs[i2++];
    if (!req1.wait) await streams.p1.write(c1);
    if (!req2.wait) await streams.p2.write(c2);
  }
  await waitFor(() => p2Reqs.length > i2);
  let count = 0, cut = p2Lines.length;
  for (let k = 0; k < p2Lines.length; k++) {
    if (p2Lines[k].startsWith("|request|")) {
      if (count === i2) { cut = k + 1; break; }
      count++;
    }
  }
  // Exit only once the write has flushed: process.exit() right after write() truncates a piped stdout.
  process.stdout.write(JSON.stringify({turn: bs.battle.turn, lines: p2Lines.slice(0, cut)}) + "\n", () => process.exit(0));
})().catch(e => { console.error(e); process.exit(1); });
"""


def _pack_first_variants(raw, species_list):
    from pokezero.determinization import _fixture_from_variant_payload
    from pokezero.showdown_fixture import pack_team
    fixtures = []
    for sp in species_list:
        variant = raw.universe_for(sp).variants[0]
        gender = raw.species_metadata[sp].get('gender') or 'M'
        fixtures.append(_fixture_from_variant_payload(
            variant.to_summary(), fallback_species=sp, set_source=raw, gender=gender))
    return pack_team(fixtures)


def wire_fold(out, node, roots):
    from pokezero.randbat import load_gen3_randbat_source_cached
    records = {}
    for revision in (APRIL, DECEMBER):
        raw = load_gen3_randbat_source_cached(roots[revision])
        cfg = dict(
            seed=WIRE_FOLD_SEED,
            p1=_pack_first_variants(raw, WIRE_FOLD_TEAMS[0]),
            p2=_pack_first_variants(raw, WIRE_FOLD_TEAMS[1]),
            script=[list(step) for step in WIRE_FOLD_SCRIPT],
        )
        done = subprocess.run([node, '-e', WIRE_FOLD_JS, roots[revision], json.dumps(cfg)], cwd=ROOT,
                              capture_output=True, text=True, check=True, timeout=600)
        rec = json.loads(done.stdout)
        lines = [line for line in rec['lines'] if not line.startswith(MASKED_PREFIXES)]
        records[revision] = dict(
            provenance=dict(
                revision=revision,
                battle='truant_repeat_residual_faint_randbat',
                owner='p2',
                turn=int(rec['turn']),
                tool=f'Showdown BattleStream (gen3randombattle) at the verified checkout ({SCRIPT})',
            ),
            inputs=dict(
                revision=revision,
                owner=1,
                battle_id='truant-wire-fold',
                stream_id=1,
                decision_index=4,
                seed=7,
                lines=lines,
            ),
        )
    write(out, WIRE_FOLD_FILE, dict(field='truant_state', records=records))


def record(out):
    roots = {APRIL: os.environ['POKEZERO_SHOWDOWN_ROOT'], DECEMBER: os.environ['POKEZERO_ENGINE_SHOWDOWN_ROOT']}
    node = os.environ.get('A_NODE') or shutil.which('node') or 'node'
    shutil.copyfile(Path(roots[DECEMBER]) / 'data/random-battles/gen3/sets.json', out / 'gen3-sets-24c80eef.json')
    invariance(out, node, roots)
    wire_fold(out, node, roots)
    kernel(out, node, roots)
    coincident(out, node, roots)


HAND_WRITTEN = ('gen3-sets-grudge-positive.json',)   # the census query's positive control; the proof (.md) is hand-written too


def generated(folder):
    """Every JSON file in ``folder`` except the hand-written ones (the generator's own output folder)."""
    return sorted(p.name for p in Path(folder).iterdir()
                  if p.is_file() and p.suffix == '.json' and p.name not in HAND_WRITTEN)


def owned(folder, made):
    """The files this script owns in the shared fixture folder: the ones it produces, and any other that names it
    (a stale output of this script). Other parts' witness fixtures in the same folder are never touched or checked."""
    return sorted(name for name in generated(folder)
                  if name in made or SCRIPT in (Path(folder) / name).read_text(encoding='utf-8', errors='replace'))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--check', action='store_true', help='regenerate into a temporary folder and compare bytes')
    mode.add_argument('--write', action='store_true', help='regenerate tests/fixtures/kernel_witness in place')
    args = parser.parse_args(argv)
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp)
        record(out)
        made = generated(out)
        if args.write:
            for name in owned(FIXTURES, made):
                (FIXTURES / name).unlink()
            for name in made:
                shutil.copyfile(out / name, FIXTURES / name)
            print(json.dumps({name: _sha(FIXTURES / name) for name in made}, indent=1))
            return 0
        kept = owned(FIXTURES, made)
        problems = [f'missing from the tree: {n}' for n in sorted(set(made) - set(kept))]
        problems += [f'not produced by the generator: {n}' for n in sorted(set(kept) - set(made))]
        problems += [f'bytes differ: {n}' for n in sorted(set(made) & set(kept))
                     if not filecmp.cmp(out / n, FIXTURES / n, shallow=False)]
        print(json.dumps(dict(files=len(made), identical=not problems, problems=problems), indent=1))
        return 1 if problems else 0


if __name__ == '__main__':
    sys.exit(main())
