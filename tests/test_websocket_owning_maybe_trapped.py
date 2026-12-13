"""The maybe-trapped state of the websocket transport, scenario by scenario (tests/websocket_owning_battery.py): each
runs through the client's real loop and must meet its expectation and the invariants I1..I5. Plus the review's
reproduction with the REAL DepthN live actor, whose policy holds each choice until it is acknowledged: a decision the
transport does not send (superseded, or replaced by its default) is released through `abandon_choice`."""
from dataclasses import replace
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest import mock

import tests.websocket_owning_battery as B
from tests.websocket_owning_battery import T, F, TURN, WIN, OPP_WARN, TRAPPED, mt, treq, ch


class ScenarioTests(unittest.TestCase):
    def test_every_scenario_meets_its_expectation_and_the_invariants(self):
        for name, spec in B.SCENARIOS.items():
            for flag in spec['flags']:
                with self.subTest(scenario=name, flag=flag):
                    result = B.run_one(name, flag)
                    self.assertIsNone(result['error'], result['error'])
                    self.assertEqual(result['violations'], [], spec['note'])
                    self.assertEqual(result['mismatch'], [], spec['note'])


TIMING = {'drain_time_capped', 'notices_after_decision_start', 'late_sends', 'notice_timeouts'}


def stable(fp):
    """The part of a scenario's trace that does not depend on timing: what was sent, each record's status, cause,
    close receipt, terminal, winner, counters (those that do not count time-dependent events) and sends, the order of
    the actor's begin/decide/retry/confirm/abandon/close calls, and the client's stop cause."""
    return dict(sent=fp['sent'],
                records=[dict(status=r['status'], cause=r['cause'], close=r['close'], terminal=r['terminal'],
                              winner=r['winner'], counts={k: v for k, v in r['counts'].items() if k not in TIMING and v},
                              sends=r['sends'])
                         for r in fp['records']],
                calls=[c[0] for c in fp['calls'] if c[0] in ('begin', 'confirm', 'abandon', 'retry', 'close', 'decide')],
                stop=fp['stop'])


class GoldenTraceTests(unittest.TestCase):
    """Every scenario's stable trace equals the recorded one (tests/data/websocket_owning_battery_golden.json), so a
    change in any counter, record field or actor call shows; regenerate it only for an intended change."""

    def test_every_scenario_matches_its_recorded_trace(self):
        golden = json.loads((Path(__file__).resolve().parent / 'data' / 'websocket_owning_battery_golden.json').read_text())
        seen = set()
        for name, spec in B.SCENARIOS.items():
            for flag in spec['flags']:
                key = f"{name}/{'on' if flag else 'off'}"
                seen.add(key)
                with self.subTest(scenario=key):
                    self.assertEqual(stable(B.run_one(name, flag)['fingerprint']), golden[key])
        self.assertEqual(seen, set(golden))


class ActorAbandonTests(unittest.TestCase):
    """LiveProtocolActor.abandon_choice, called directly: what the transport relies on."""

    def test_abandon_choice(self):
        for result in B.actor_checks():
            with self.subTest(check=result['name']):
                self.assertIsNone(result['error'], result['error'])
                self.assertEqual(result['mismatch'], [])


def depthn_actor(directory, name, *, flag, arm='RAW', action=0):
    from pokezero import depthn_live_actor as live
    import tests.test_depthn_live_actor as DT
    calls = []
    raw = replace(DT.raw_factory(calls, action=action), allow_maybe_trapped_switches=flag)
    client = None if arm == 'RAW' else DT.fake_client(calls, lambda request: DT.complete(request, action=action, q=.25))
    path = Path(directory) / f'{name}.jsonl'
    with mock.patch.object(live, 'require_actor_factory', side_effect=lambda c, f: f):
        factory = live.factory(NS(), raw_factory=raw, client=client, telemetry_path=path, arm=arm, cell=DT.CELL)
    return factory.actor((None, None, None)), path


def late_gate(d):
    jumped = []
    def ready():
        if not d.decider.done.is_set():
            return False
        if not jumped:
            jumped.append(1)
            d.clock.advance(30)
        return True
    return T.Gate(ready, F(OPP_WARN))


def depthn_scenarios(d):
    return dict(
        ordinary=(lambda: T.opened(d, F(T.request(1)), d.after(1, F(*TURN(2)), F(T.request(2))), d.after(2, F(*WIN))),
                  [ch('move 1', 1), ch('move 1', 2)], {}),
        superseded=(lambda: (*T.opened(d, F(T.request(1)), d.when(d.decider.started, F(*TURN(2)), F(T.request(2))),
                                       d.after(1, F(*WIN))), T.EOF),
                    [ch('move 1', 2)], dict(decider=dict(sleep=.15))),
        late_default=(lambda: (*T.opened(d, F(T.request(1)), late_gate(d), d.after(1, F(*TURN(2)), F(T.request(2))),
                                         d.after(2, F(*WIN))), T.EOF),
                      [ch('move 1', 1), ch('move 1', 2)], {}),
        refused_then_retry=(lambda: T.opened(d, F(mt(1)), d.after(1, F(TRAPPED), F(treq(2))),
                                              d.after(2, F(*TURN(3)), F(T.request(3))), d.after(3, F(*WIN))),
                            [ch('switch 2', 1), ch('move 1', 2), ch('switch 2', 3)], dict(action=4)),
        wait_kills_the_decision=(lambda: (*T.opened(d, F(T.request(1)), d.when(d.decider.started, F(*TURN(2)),
                                                                           F(T.request(2, wait=True)), F(*TURN(3)),
                                                                           F(T.request(3))),
                                                   d.after(1, F(*WIN))), T.EOF),
                                 [ch('move 1', 3)], dict(decider=dict(sleep=.15))),
    )


class RealDepthNActorTests(unittest.TestCase):
    def test_the_depthn_actor_plays_every_path_with_and_without_maybe_trapped_switches(self):
        with tempfile.TemporaryDirectory() as directory:
            for arm in ('RAW', 'DN2W8'):
                for flag in (True, False):
                    for name in ('ordinary', 'refused_then_retry', 'superseded', 'late_default', 'wait_kills_the_decision'):
                        if name == 'refused_then_retry' and not flag:
                            continue   # with the setting off the switch is not offered
                        with self.subTest(arm=arm, flag=flag, scenario=name):
                            options = dict(depthn_scenarios(NS(decider=None, clock=None))[name][2])
                            actor, path = depthn_actor(directory, f'{arm}-{flag}-{name}', flag=flag, arm=arm,
                                                       action=options.pop('action', 0))
                            d = B.BDriver(flag=flag, actor=actor, **options)
                            build, should, _ = depthn_scenarios(d)[name]
                            d.run(*build())
                            r = d.records[0]
                            self.assertEqual(d.socket.chooses(), should)
                            self.assertEqual((r.status, r.cause), ('COMPLETE', None))
                            self.assertEqual(len(path.read_bytes().splitlines()), 2)   # one telemetry row per decision
                            if flag and name in ('superseded', 'late_default', 'wait_kills_the_decision'):
                                self.assertEqual(r.counts['abandoned_choices'], 1)


if __name__ == '__main__':
    unittest.main()
