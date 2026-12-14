"""Child process for the sleep_shared agreement test: install the fault (or none), then read the three readers'
(net sleep attempts, stored skipped run) for the benched sleeper of the departure-refund witness
(tests/sleep_refund_witness.py: Rest, a plain sleeping attempt, a Sleep Talk attempt, a switch-out), all at the
engine's December revision. usage: python tests/a2_faults_sleep_child.py sleep_shared|none"""
import json
import sys
from pathlib import Path
from types import SimpleNamespace as NS

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'src'), str(ROOT / 'tests')]
name = sys.argv[1]
record = None
if name != 'none':
    from gpu_engine import a2_faults
    record = a2_faults.install(name)

import jax.numpy as j
import sleep_refund_witness as witness
from gpu_engine import engine_device_public_hooks as h
from pokezero import showdown as reference
from pokezero.belief import PublicBattleBeliefEngine
from test_gpu_engine_device_public_hooks import tables as hooks_tables
from test_gpu_engine_device_public_round_counters import raw_state, value as tracker_value
import test_gpu_engine_public_sleep as sleep_tests

DEC = witness.DECEMBER


def python_ledger():
    engine = PublicBattleBeliefEngine(format_id='gen3randombattle', simulator_revision=DEC)
    for line in witness.WITNESS_LINES:engine.ingest_event(reference._public_event_from_line(line))
    m = next(v for v in engine.snapshot().side('p1') if v.species == witness.SLEEPER)
    return [m.sleep_turns, m.sleep_skipped_turns]


def wire_fold():
    class Fold(sleep_tests.PublicSleepDecemberTests):
        def compare(self, *args, **kwargs):return None   # the ledger comparison is the clean test's job, not this one's
    Fold.setUpClass();fold = Fold()
    state, _, _, _ = fold.prefixes(witness.WITNESS_LINES[2:])
    return list(fold.at(state)[:2])


def device_hooks():
    s = raw_state();c = h.initialize(s, hooks_tables());use = j.ones(1, bool)
    value = lambda name: int(tracker_value(c, name)[0])
    s = s._replace(status=s.status.at[:, 0, 0].set(5));h.observe(c, s, use)               # Rest (turn 1)
    h.turn_end(c, s, s, j.zeros(1, bool), upkeep=use);h.public_turn(c, s, use, j.full(1, 2, j.int32))
    result = NS(status=j.full(1, 5, j.int32), can_act=use, confusion_self_hit=j.zeros(1, bool))
    h.before_move(c, s, 0, result, use, sleep_usable=False)                                     # plain attempt
    h.turn_end(c, s, s, j.zeros(1, bool), upkeep=use);h.public_turn(c, s, use, j.full(1, 3, j.int32))
    h.before_move(c, s, 0, result, use, sleep_usable=True)                                      # Sleep Talk attempt
    h.move(c, s, 0, j.full(1, 2, j.int32), use, pp_use=True);h.move(c, s, 0, j.full(1, 3, j.int32), use, original=False)
    h.turn_end(c, s, s, j.zeros(1, bool), upkeep=use);h.public_turn(c, s, use, j.full(1, 4, j.int32))
    away = s._replace(active=s.active.at[:, 0].set(1));h.install(c, away, 0, use)             # the switch-out
    return [value('sleep_turns'), value('sleep_skipped_turns')]


print(json.dumps(dict(record=record, D=device_hooks(), W=wire_fold(), P=python_ledger(),
                      april=list(witness.expected_counters(witness.APRIL, 'bench')),
                      december=list(witness.expected_counters(DEC, 'bench')))))
