"""Run part 1's December-verified effect probes (and their near misses) on the engine and the December simulator; dump every simulator reply,
the engine's per-step arrays (case 0) and the run's statuses, for building the part-1 kernel-witness fixtures.
Usage (repository root): SRC_COMMIT=<40-hex tree commit> PYTHONPATH=src:. python tests/kernel_witness_tools/record_part1.py <December Showdown root> <out dir>"""
import hashlib, json, os, subprocess, sys, tempfile
from pathlib import Path
import numpy as np
from gpu_engine import effect_probe as ep, team_pool, source_provenance

root, out = sys.argv[1], Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
PROBES = {'pressure_extra_pp': 'gpu_engine/effect_probes/pin_n3_pressure_sleeptalk_targets.json',
          'encore_without_queued_move': 'gpu_engine/effect_probes/pin_n2_encore_slower_moved.json',
          'encore_without_queued_move__near_miss': 'gpu_engine/effect_probes/pin_n2_encore_faster_queued.json',
          'pressure_extra_pp__near_miss': 'gpu_engine/effect_probes/pin_n3_pressure_sleeptalk_self_and_nonpressure.json',
          'knocked_off_item': 'gpu_engine/effect_probes/pin_n4_knockoff_trick_p1_to_p2.json',
          'knocked_off_item__near_miss': 'gpu_engine/effect_probes/trick.json'}
def plain(v):
    if hasattr(v, '_asdict'): return {k: plain(x) for k, x in v._asdict().items()}
    if isinstance(v, dict): return {str(k): plain(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)): return [plain(x) for x in v]
    if hasattr(v, 'shape') or isinstance(v, np.generic): return np.asarray(v).tolist()
    return v
tmp = Path(tempfile.mkdtemp())
team_pool.generate(tmp / 'teams.npz', teams=2, seed_start=1, node='node', showdown_root=root, source_commit_label=os.environ['SRC_COMMIT'])
metadata = source_provenance.load_constructor_pool(tmp / 'teams.npz').metadata()
canon = lambda v: json.dumps(v, sort_keys=True, separators=(',', ':'))
meta_sha = hashlib.sha256(canon(metadata).encode()).hexdigest()
(out / 'metadata_sha256.txt').write_text(meta_sha + '\n')
(out / 'metadata.json').write_text(canon(metadata))

class Recording(ep.Showdown):
    def __init__(self, *a):
        super().__init__(*a); self.replies = []
    def ask(self, **command):
        reply = super().ask(**command); self.replies.append(dict(command=command, reply=reply)); return reply

class Capturing(ep.Engine):
    def __init__(self, *a):
        super().__init__(*a); self.states = []; self.inputs = dict(rows=None, initial_ties=None, steps=[])
    def start(self, rows, initial_ties=None):
        self.inputs.update(rows=plain(rows), initial_ties=plain(initial_ties))
        s = super().start(rows, initial_ties); self.states.append(self._view(s)); return s
    def advance(self, state, actions, tapes, auxes):
        self.inputs['steps'].append(dict(actions=plain(actions), tapes=plain(tapes), auxes=plain(auxes)))
        r = super().advance(state, actions, tapes, auxes); self.states.append(self._view(r.state)); return r
    def _view(self, state):
        return {n: np.asarray(getattr(state, n)).tolist() for n in state._fields}

head = subprocess.run(['git', '-C', root, 'rev-parse', 'HEAD'], capture_output=True, text=True).stdout.strip()
for field, path in PROBES.items():
    scenario = ep.load_scenario(path)
    cases = ep.enumerate_cases(scenario)
    showdown = Recording('node', root)
    engine = Capturing(metadata, max(2, len(cases)))
    try:
        result = ep.run_scenario(scenario, engine, showdown, metadata)
    finally:
        showdown.close()
    dump = dict(key=field, field=field.split('__')[0], probe=path, probe_sha256=hashlib.sha256(Path(path).read_bytes()).hexdigest(), root_head=head,
                metadata_sha256=meta_sha, status_counts=result['status_counts'], expectation_met=result['expectation_met'],
                cases=[c['case_id'] for c in cases], replies=showdown.replies, engine_states=engine.states,
                engine_inputs=engine.inputs, statuses=[r.get('status') for r in result.get('results', [])])
    dump['assignments'] = [c['assignment'] for c in cases]
    (out / f'{field}.json').write_text(json.dumps(dump, default=str))
    print(field, result['status_counts'], result['expectation_met'], flush=True)
