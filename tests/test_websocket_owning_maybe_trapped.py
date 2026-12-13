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
                calls=[c[0] for c in fp['calls'] if c[0] in ('begin', 'confirm', 'abandon', 'retry', 'accept_rejection', 'close', 'decide')],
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


class DepthNHeldRowTests(unittest.TestCase):
    """The real DepthN policy with maybe-trapped switches on holds each decision's row until its acknowledgement. A
    confirmed row is emitted unchanged; an unacknowledged one is marked (`acknowledgement`); and a failed final write
    at close still closes the fallback, the search executor and the telemetry writer, the failure staying in the
    actor's close receipt."""

    def build(self, directory, *, arm='DN2W8'):
        import threading
        from pokezero import depthn_live_actor as live
        from pokezero.live_protocol_actor import RawPolicy
        from pokezero.live_protocol_bridge import OwningActorFactory
        import tests.test_depthn_live_actor as DT
        calls = []

        class Fallback(RawPolicy):
            def close(self):
                calls.append('fallback_close')
                super().close()

        def select(observation, *, rng):
            legal = observation.legal_action_mask
            return T.PolicyDecision(legal.index(True), 'champion-raw', action_probability=1., value_estimate=.1)
        raw = OwningActorFactory('jax-owning', T.ActorContract.champion(), lambda c, **kw: DT.Backend(c),
                                 lambda c, **kw: Fallback(c, select, lambda: None), allow_maybe_trapped_switches=True)
        client = None if arm == 'RAW' else DT.fake_client(calls, lambda request: DT.complete(request, action=0, q=.25))
        path = Path(directory) / f'{arm}.jsonl'
        with mock.patch.object(live, 'require_actor_factory', side_effect=lambda c, f: f):
            factory = live.factory(NS(), raw_factory=raw, client=client, telemetry_path=path, arm=arm, cell=DT.CELL)
        a = factory.actor((None, None, None))
        a.begin_game(battle_id='literal', owner='p1', seed=9, stream_id=1)
        return a, path, calls, DT, threading

    def decide(self, a, DT, turn):
        import random
        DT.fixture.feed(a, (f'|turn|{turn}', DT.fixture.request()))
        s = a.snapshot_boundary()
        a.decide(s, rng=random.Random(4))
        return s

    def rows(self, path):
        return [json.loads(line) for line in path.read_text().splitlines()]

    def test_confirmed_rows_are_unchanged_and_unacknowledged_rows_are_marked(self):
        with tempfile.TemporaryDirectory() as directory:
            for arm in ('RAW', 'DN2W8'):
                with self.subTest(arm=arm):
                    a, path, calls, DT, _ = self.build(directory, arm=arm)
                    s = self.decide(a, DT, 1)
                    a.confirm_choice(a.choice(s))
                    self.decide(a, DT, 2)
                    a.abandon_choice()
                    self.decide(a, DT, 3)
                    receipt = a.close_game()
                    rows = self.rows(path)
                    self.assertEqual([r.get('acknowledgement', 'confirmed') for r in rows], ['confirmed', 'abandoned', 'closed'])
                    self.assertNotIn('acknowledgement', rows[0])   # a confirmed row carries no new field
                    self.assertEqual(receipt['status'], 'ABORTED_UNQUALIFIED')

    def test_a_failed_final_write_still_closes_everything_and_stays_in_the_receipt(self):
        import shutil
        import time
        with tempfile.TemporaryDirectory() as directory:
            for arm in ('RAW', 'DN2W8'):
                with self.subTest(arm=arm):
                    a, path, calls, DT, threading = self.build(directory, arm=arm)
                    self.decide(a, DT, 1)                  # its row is held: no acknowledgement yet
                    path.unlink()
                    path.mkdir()                           # the final write now raises
                    receipt = a.close_game()
                    self.assertEqual(receipt['status'], 'FAILED_CLOSED')
                    self.assertEqual(calls.count('fallback_close'), 1)
                    for _ in range(100):
                        alive = [t.name for t in threading.enumerate() if t.name.startswith(('depthn-search', 'deadline-telemetry'))]
                        if not alive:
                            break
                        time.sleep(.02)
                    self.assertEqual(alive, [])
                    shutil.rmtree(path)


if __name__ == '__main__':
    unittest.main()
