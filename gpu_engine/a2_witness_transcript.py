"""Record the simulator side of an effect-probe run, for checking hand-authored witness expectations.

Runs gpu_engine.effect_probe unchanged and, for every Showdown 'start' and 'step' reply, writes one JSONL row per case
with the simulator's own facts: per Pokemon status, sleep timer, move ids and PP, item and knocked-off mark, the
active index and request mask, and the protocol lines new since the previous boundary. Nothing is read from the engine
or from any public fold; the rows are what the simulator itself reports.

With A2_TRANSCRIPT_FULL=1 each row also carries the probe's whole simulator snapshot at that boundary (every compared
field, the side conditions, field state and the request masks), and a scenario that the probe cannot run (a malformed
file, too many cases for the lanes, an engine refusal) is recorded as a PROBE_ERROR row instead of stopping the run.

usage: python -m gpu_engine.a2_witness_transcript TRANSCRIPT.jsonl -- <effect_probe arguments>
"""
import json
import os
import sys
import traceback

from gpu_engine import effect_probe as ep


def _mon(m):
    out = {k: m.get(k) for k in ('status', 'status_time', 'fainted', 'hp', 'maxhp', 'moves', 'pp', 'item', 'item_knocked')}
    v = m.get('volatiles') or {}
    out['attract'] = v.get('attract')
    out['attract_source'] = v.get('attract_source')   # present where the probe's snapshot records it
    return out


def _new_lines(previous, tail):
    """The lines of `tail` after its longest overlap with the end of `previous` (log_tail is the last 40 lines)."""
    if not previous:
        return list(tail)
    for k in range(min(len(previous), len(tail)), 0, -1):
        if previous[-k:] == tail[:k]:
            return list(tail[k:])
    return list(tail)


FULL = os.environ.get('A2_TRANSCRIPT_FULL') == '1'


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if '--' not in argv:
        raise SystemExit(__doc__)
    split = argv.index('--')
    path, probe_args = argv[0], argv[split + 1:]
    out = open(path, 'w')
    state = {'scenario': None, 'step': None, 'tails': {}}
    original = ep.Showdown.ask

    def ask(self, **command):
        reply = original(self, **command)
        if command.get('cmd') == 'prepare':
            state['teams'] = command['teams']
        elif command.get('cmd') == 'start':
            state['step'] = 0
            state['tails'] = {}
            for i, snap in enumerate(reply['snapshots']):
                _write(i, snap, None)
        elif command.get('cmd') == 'step':
            state['step'] += 1
            for i, result in enumerate(reply['results']):
                if result is not None:
                    _write(i, result['snapshot'], command['choices'][i], error=result.get('error'))
        return reply

    def _write(case, snap, choices, error=None):
        tail = snap.get('log_tail', [])
        lines = _new_lines(state['tails'].get(case), tail)
        state['tails'][case] = tail
        row = dict(scenario=state['scenario'], case=case, case_id=state['cases'][case], step=state['step'], choices=choices, error=error,
                   turn=snap.get('turn'), ended=snap.get('ended'),
                   sides=[dict(active=s.get('active'), mask=s.get('mask'), mons=[_mon(m) for m in s['mons']])
                          for s in snap['sides']],
                   lines=lines)
        if FULL:
            row['snapshot'] = {k: v for k, v in snap.items() if k != 'log_tail'}
        out.write(json.dumps(row, sort_keys=True) + '\n')
        out.flush()

    original_run = ep.run_scenario

    def run_scenario(scenario, *args, **kwargs):
        state['scenario'] = scenario['move']
        state['cases'] = [c['case_id'] for c in ep.enumerate_cases(scenario)]
        if not FULL:
            return original_run(scenario, *args, **kwargs)
        try:
            return original_run(scenario, *args, **kwargs)
        except Exception as error:   # one bad scenario must not stop a full-set transcript
            out.write(json.dumps(dict(scenario=scenario['move'], step=None, error='PROBE_ERROR: ' + repr(error)[:2000],
                                      trace=traceback.format_exc()[-4000:])) + '\n')
            out.flush()
            return dict(cases=0, status_counts={'PROBE_ERROR': 1}, expectation_met=False,
                        expectation_detail=repr(error)[:500], results=[])

    ep.Showdown.ask = ask
    ep.run_scenario = run_scenario
    try:
        return ep.main(probe_args)
    finally:
        out.close()


if __name__ == '__main__':
    sys.exit(main())
