"""Build part 1's kernel-witness fixtures from the December recording (tests/kernel_witness_tools/record_part1.py's output).

Usage (repository root): python tests/kernel_witness_tools/build_part1.py <recording dir> tests/test_replay_rule_part1_kernel_witness.py tests/fixtures/kernel_witness
Each scenario's log and outcome are the simulator's own (the recorded detector log and state snapshot); its inputs are
the engine inputs the harness gave the engine on the same battle. The activation predicates come from the witness module
(the part above its registration marker), so the fixtures and the test use the same predicates."""
import hashlib, json, sys
from pathlib import Path

rec, module, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
out.mkdir(parents=True, exist_ok=True)
text = module.read_text()
ns = {}
body = text.split('# ---- registration')[0].replace('from tests import replay_rule_witness as rw\n', '')
exec(compile(body, str(module), 'exec'), ns)
REVISION = '24c80eefdadc02bbcac1d3a3e69c9f89dad244f7'
VALUES = {'pressure_extra_pp': 'charged_to_pp_bearing_caller', 'encore_without_queued_move': 'no_extra_turn',
          'knocked_off_item': 'stripped_on_switch_in'}
canon = lambda v: json.dumps(v, sort_keys=True, separators=(',', ':'))

meta_bytes = (rec / 'metadata.json').read_bytes()
META = 'part1_pool_metadata.json'
(out / META).write_bytes(meta_bytes)
META_SHA = hashlib.sha256(meta_bytes).hexdigest()


DETECTOR_LOG_REQUIRED = ('DETECTOR_LOG_REQUIRED: the recording {key} has no simulator detector log (the effect probe\'s '
                         '"detectors" reply). The fixtures are built from the full simulator log, which the effect probe '
                         'reports only on a tree that includes the pin gate\'s detector-observed trigger counting; '
                         'regenerate on such a tree.')


def load(key):
    r = json.loads((rec / f'{key}.json').read_text())
    replies = r.get('replies') or []
    if len(replies) < 2 or 'detectors' not in (replies[1].get('reply') or {}):
        sys.exit(DETECTOR_LOG_REQUIRED.format(key=key))
    return r


def log_of(r, case, through):
    lines = list(r['replies'][1]['reply']['detectors'][case]['log'])
    for step in range(through + 1):
        lines += r['replies'][2 + step]['reply']['results'][case]['detector']['log']
    return lines


def snapshot(r, case, step):
    return r['replies'][2 + step]['reply']['results'][case]['snapshot']


def outcome(field, snap):
    sides = snap['sides']
    if field == 'pressure_extra_pp':
        return {'pp': [[list(m['pp']) + [0] * (4 - len(m['pp'])) for m in s['mons']] for s in sides]}
    if field == 'encore_without_queued_move':
        out_ = []
        for s in sides:
            enc = s['mons'][s['active']]['volatiles']['encore'] or {}
            out_.append([enc.get('duration') or 0, enc.get('move') or ''])
        return {'encore': out_}
    return {'item': [[m['item'] for m in s['mons']] for s in sides],
            'item_knocked': [[bool(m['item_knocked']) for m in s['mons']] for s in sides]}


def scenario(field, r, case, step, role, *, with_inputs=True):
    inputs = r['engine_inputs']
    record = dict(field=field, value=VALUES[field], revision=REVISION,
                  provenance=dict(revision=REVISION, tool='tests/kernel_witness_tools/record_part1.py, tests/kernel_witness_tools/build_part1.py',
                                  probe=r['probe'], probe_sha256=hashlib.sha256(Path(r['probe']).read_bytes()).hexdigest(),
                                  recorded_with_probe_sha256=r['probe_sha256'], simulator_head=r['root_head'],
                                  case=r['cases'][case], step=step, role=role, status_counts=r['status_counts']),
                  log=log_of(r, case, step))
    if with_inputs:
        record['inputs'] = dict(args=[], kwargs=dict(
            rows=inputs['rows'], genders=r['replies'][0]['reply']['genders'], initial_ties=inputs['initial_ties'],
            steps=inputs['steps'][:step + 1], lane=case, metadata=META, metadata_sha256=META_SHA))
        record['outcome'] = outcome(field, snapshot(r, case, step))
    return record


def write(name, record):
    data = (json.dumps(record, sort_keys=True, separators=(',', ':')) + '\n').encode()
    (out / name).write_bytes(data)
    return [name, hashlib.sha256(data).hexdigest()]


PRED = {'pressure_extra_pp': ns['pressure_called_through_sleep_talk'],
        'encore_without_queued_move': ns['encore_after_target_moved'],
        'knocked_off_item': ns['trick_onto_knocked_off_holder']}
# (witness case, witness step, control case, control step, near-miss case, near-miss last step)
PLAN = {'pressure_extra_pp': (0, 2, 2, 2, 0, 2),       # Body Slam called into Zapdos; control: Rest called; near miss before Suicune
        'encore_without_queued_move': (0, 0, 1, 0, 0, None),   # Encore after Raichu moved; control: another roll
        'knocked_off_item': (0, 4, 0, 3, 0, None)}     # Snorlax switches back in; control: the step before (on the bench)
index = {}
for field, (wc, ws, cc, cs, nc, ns_last) in PLAN.items():
    r, near = load(field), load(field + '__near_miss')
    pred = PRED[field]
    first = next(k for k in range(len(r['replies']) - 2) if pred(log_of(r, wc, k)))
    assert first <= ws, (field, first, ws)
    w = scenario(field, r, wc, ws, 'witness')
    c = scenario(field, r, cc, cs, 'observation control')
    assert w['outcome'] != c['outcome'], field
    nl = (len(near['replies']) - 3) if ns_last is None else ns_last
    n = scenario(field, near, nc, nl, 'near-miss activation control', with_inputs=False)
    assert pred(w['log']) is True and pred(n['log']) is False and pred([]) is False, field
    index[field] = dict(witness=write(f'part1_{field}_witness.json', w), control=write(f'part1_{field}_control.json', c),
                        near_miss=write(f'part1_{field}_near_miss.json', n), first_active_step=first,
                        mons=[len(s['mons']) for s in snapshot(r, wc, ws)['sides']])
    print(field, index[field])
print('metadata', META_SHA)
