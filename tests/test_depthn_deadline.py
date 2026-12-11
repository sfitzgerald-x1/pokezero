"""Timer admission and actor cut-over with event-controlled client faults."""
import json
import os
import queue
from pathlib import Path
import random
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from pokezero.depthn_deadline import Budget, DeadlineSearch, TimerState, TelemetryWriter
from pokezero import depthn_live_actor as live
from tests import test_depthn_live_actor as fixtures


def notice(turn=150, bank=150):
    return f'|inactive|Time left: {turn} sec this turn | {bank} sec total'


def request(rqid=1, **fields):
    return '|request|'+json.dumps(dict(rqid=rqid,**fields))


class TimerTests(unittest.TestCase):
    def test_receipt_clock_bank_and_delivery_reserve(self):
        timer = TimerState(True)
        timer.feed([request(), notice(9, 40)], now=100.)
        budget = timer.budget(now=103., turn=150)
        self.assertEqual(budget.remaining, 6.)
        self.assertEqual(budget.allowance, 5.)
        self.assertEqual(budget.deadline, 108.)
        self.assertIsNone(budget.cause)

    def test_forced_switch_cannot_reset_or_reuse_bank(self):
        timer = TimerState()
        timer.feed([request(),notice(2, 2)], now=100.)
        self.assertTrue(timer.enabled)
        self.assertEqual(timer.budget(now=102., turn=1).cause, 'timer_exhausted')
        timer.feed([request(2,forceSwitch=[True])], now=103.)
        self.assertEqual(timer.budget(now=103., turn=1).cause, 'timer_unavailable')
        timer.feed([notice(1, 1)], now=104.)
        self.assertEqual(timer.budget(now=104., turn=1).allowance, 0.)

    def test_coalesced_chunks_preserve_request_notice_order(self):
        for lines in ([notice(), request()],
                      [request(), notice(), request()]):
            timer=TimerState(True);timer.feed(lines,now=1.)
            self.assertEqual(timer.budget(now=1.,turn=1).cause,'timer_unavailable')
        timer=TimerState(True);timer.feed([request(),notice()],now=1.)
        self.assertIsNone(timer.budget(now=1.,turn=1).cause)

    def test_missing_malformed_opponent_and_off_notices_fail_closed(self):
        timer = TimerState(True)
        for line in ('|inactive|Other has 150 seconds left.',
                     '|inactive|Time left: NaN sec this turn | 150 sec total',
                     '|inactiveoff|Battle timer is now OFF.'):
            timer.feed([line], now=1.)
            self.assertEqual(timer.budget(now=1., turn=1).cause, 'timer_unavailable')
        timer.feed([notice(150, 150)], now=1.)
        timer.feed([request()], now=2.)
        self.assertEqual(timer.budget(now=2., turn=1).cause, 'timer_unavailable')

    def test_emergency_bank_survives_consecutive_search_faults(self):
        timer = TimerState(True)
        timer.feed([request(),notice(20,20)], now=0.)
        self.assertEqual(timer.budget(now=0., turn=30).allowance,0.)
        timer.feed([request(2),notice(21,21)], now=0.)
        self.assertEqual(timer.budget(now=0., turn=30).allowance,1.)

    def test_timer_display_is_passive_but_only_exact_notices_grant_budget(self):
        from gpu_engine.public_annotations import classify
        from gpu_engine.public_refresh_stream import family,NOOP
        lines=(notice(), "|inactive|Battle timer is ON: inactive players will automatically lose when time's up.",
               '|inactiveoff|Battle timer is now OFF.',
               '|inactive|Time left: NaN sec this turn | 25 sec total',
               '|inactive|', '|inactiveoff|', '|inactive|unknown host display text')
        for line in lines:
            self.assertEqual(classify(line),'text')
            self.assertEqual(family(line),NOOP)
        from types import SimpleNamespace
        from gpu_engine.public_items import project_line
        from pokezero.showdown import _public_event_from_line
        from pokezero.belief import _confirmed_ability_from_event
        items=SimpleNamespace(device=SimpleNamespace(binding=[0]),item_id=lambda name: 1)
        for line in lines:
            self.assertEqual(project_line(line,items=items).facts,())
            self.assertEqual(_confirmed_ability_from_event(_public_event_from_line(line)),(None,None))
        for kind in ('inactive','inactiveoff'):
            for text in ('p1a: A|[from] item: Leftovers',
                         'p1a: A|[from] ability: Pressure|[of] p2a: B'):
                line=f'|{kind}|{text}'
                self.assertIsNone(classify(line))
                with self.assertRaises(ValueError):family(line)
        timer=TimerState(required=True)
        timer.feed([request(),lines[3]],now=0.)
        self.assertEqual(timer.budget(now=1.,turn=1).cause,'timer_unavailable')
        self.assertIsNone(classify('|unrecognized|Time left: 25 sec this turn | 25 sec total'))
        self.assertIsNone(classify('|inactive|text\n|-damage|p1a: A|0 fnt'))

    def test_duplicate_old_and_updated_requests_cannot_grant_time(self):
        timer=TimerState(True);timer.feed([request(4),notice()],now=1.)
        anchor=timer.notice
        timer.feed([notice()],now=10.)
        self.assertEqual(timer.notice,anchor)
        self.assertEqual(timer.budget(now=10.,turn=1).remaining,141.)
        for value in (request(4),request(3),request(5,update=True)):
            timer.feed([value,notice()],now=11.)
            self.assertEqual(timer.budget(now=11.,turn=1).cause,'timer_unavailable')
        timer.feed([request(6),notice()],now=12.)
        timer.feed([request(7),notice()],now=11.)
        self.assertEqual(timer.budget(now=12.,turn=1).cause,'timer_unavailable')

    def test_invalid_receipt_consumes_notice_admission_across_chunks(self):
        for invalid in (99., None, float('nan'), float('inf'), True, '100'):
            with self.subTest(clock=invalid):
                timer = TimerState(True)
                timer.feed([request(1)], now=100.)
                timer.feed([notice()], now=invalid)
                timer.feed([notice()], now=110.)
                self.assertFalse(timer.accept_notice)
                self.assertEqual(timer.budget(now=110., turn=1).cause, 'timer_unavailable')
                timer.feed([request(2)], now=111.)
                timer.feed([notice()], now=112.)
                self.assertIsNone(timer.budget(now=112., turn=1).cause)

    def test_bank_policy_and_grace(self):
        timer = TimerState(True)
        timer.feed([request(),notice()], now=0.)
        self.assertEqual([timer.budget(now=0., turn=t).allowance for t in (1, 101, 201)], [23., 18., 15.5])
        timer.feed([request(2), '|inactive|Time left: 5 sec this turn | 2 sec total | 3 sec grace'], now=1.)
        self.assertEqual(timer.budget(now=1., turn=1).remaining, 5.)


class CutoverTests(unittest.TestCase):
    def test_stuck_client_cannot_block_deadline_or_grow_workers(self):
        release = threading.Event()
        started = threading.Event()
        runner = DeadlineSearch()
        def blocked():
            started.set()
            release.wait(5.)
            return 'late'
        try:
            begin = time.monotonic()
            self.assertEqual(runner.run(blocked, begin + .05), (None, 'hard_deadline'))
            self.assertTrue(started.is_set())
            self.assertLess(time.monotonic() - begin, .5)
            task = runner.task
            for _ in range(100):
                self.assertEqual(runner.run(lambda: 'wrong', time.monotonic() + 1.), (None, 'search_busy'))
                self.assertIs(runner.task, task)
        finally:
            release.set()

    def test_local_runner_failures_keep_raw_and_close_descriptors(self):
        import os
        for target in ('os.pipe','threading.Thread.start','select.select'):
            with self.subTest(target=target):
                with patch('pokezero.depthn_deadline.'+target,side_effect=OSError('authored failure')):
                    self.assertEqual(DeadlineSearch().run(lambda:1,time.monotonic()+1.),(None,'search_local_error'))
        reader,writer=os.pipe()
        with patch('pokezero.depthn_deadline.os.pipe',return_value=(reader,writer)),patch('threading.Thread.start',side_effect=RuntimeError()):
            self.assertEqual(DeadlineSearch().run(lambda:1,time.monotonic()+1.),(None,'search_local_error'))
        for fd in (reader,writer):
            with self.assertRaises(OSError):os.fstat(fd)

    def test_cleanup_errors_cannot_override_cutover_or_setup_failure(self):
        # No real worker is needed: control the pipe wait and fail close itself.
        for failure in ('pipe', 'start', 'select', 'deadline'):
            with self.subTest(failure=failure):
                reader, writer = os.pipe()
                attempted = []
                def bad_close(fd):
                    attempted.append(fd)
                    raise OSError('authored close failure')
                try:
                    with patch('pokezero.depthn_deadline.os.pipe',
                               side_effect=OSError('pipe') if failure == 'pipe' else None,
                               return_value=(reader, writer)), \
                            patch('pokezero.depthn_deadline.threading.Thread.start',
                                  side_effect=RuntimeError('start') if failure == 'start' else None), \
                            patch('pokezero.depthn_deadline.select.select',
                                  side_effect=OSError('select') if failure == 'select' else None,
                                  return_value=([], [], [])), \
                            patch('pokezero.depthn_deadline.os.close', side_effect=bad_close):
                        runner = DeadlineSearch()
                        self.assertEqual(runner.run(lambda: 1, time.monotonic()+1.),
                                         (None, 'hard_deadline' if failure == 'deadline' else 'search_local_error'))
                        if failure == 'start':
                            self.assertEqual(attempted, [writer, reader])
                        elif failure == 'pipe':
                            self.assertEqual(attempted, [])
                        else:
                            self.assertEqual(attempted, [reader])
                            self.assertIsNone(runner.task.reader)
                            runner.task.close()
                            self.assertEqual(attempted, [reader])
                finally:
                    os.close(reader); os.close(writer)

    def test_late_result_is_discarded_before_next_request(self):
        release=threading.Event();finished=threading.Event();runner=DeadlineSearch()
        def old():
            release.wait(2.);finished.set();return 'old'
        first=runner.run(old,time.monotonic()+.02)
        self.assertEqual(first,(None,'hard_deadline'))
        release.set();self.assertTrue(finished.wait(1.))
        # The worker publishes done after returning its value; wait on its pipe
        # is deliberately not part of the action path.
        for _ in range(1000):
            if runner.task.done:break
            threading.Event().wait(.001)
        self.assertEqual(runner.run(lambda:'new',time.monotonic()+1.),('new',None))
        self.assertEqual(first,(None,'hard_deadline'))

    def test_full_telemetry_queue_close_is_retryable(self):
        release=threading.Event();started=threading.Event()
        def write(blob):started.set();release.wait(2.)
        writer=TelemetryWriter(write,capacity=1);writer.submit(b'one');self.assertTrue(started.wait(1.))
        writer.submit(b'two');self.assertFalse(writer.close(timeout=.01));self.assertTrue(writer.closed)
        release.set();writer.pending.join()
        self.assertTrue(writer.close());self.assertTrue(writer.status()['complete'])
        self.assertFalse(writer.thread.is_alive())

    def test_telemetry_shutdown_rechecks_after_empty_and_counts_every_row(self):
        empty = threading.Event(); release = threading.Event(); rows = []
        class PausedEmpty(queue.Queue):
            first = True
            def get(self, block=True, timeout=None):
                if self.first:
                    self.first = False
                    empty.set()
                    if not release.wait(2.):
                        raise RuntimeError('test did not release empty result')
                    raise queue.Empty
                return super().get(block, timeout)
        with patch('pokezero.depthn_deadline.queue.Queue', PausedEmpty):
            writer = TelemetryWriter(rows.append)
        try:
            self.assertTrue(empty.wait(1.))
            writer.submit(b'accepted-after-empty')
            self.assertFalse(writer.close(timeout=0.))
            self.assertFalse(writer.status()['complete'])
            release.set()
            self.assertTrue(writer.close())
            self.assertEqual(rows, [b'accepted-after-empty'])
            self.assertEqual(writer.status(), dict(complete=True, accepted=1, written=1, dropped=0, error=None))
        finally:
            release.set(); writer.close()

    def test_telemetry_inflight_submission_is_fenced_before_shutdown(self):
        entered = threading.Event(); release = threading.Event(); rows = []
        writer = TelemetryWriter(rows.append)
        put = writer.pending.put_nowait
        def paused_put(blob):
            entered.set()
            if not release.wait(2.):raise RuntimeError('test did not release submit')
            put(blob)
        publisher = threading.Thread(target=lambda: writer.submit(b'inflight'))
        closer = threading.Thread(target=writer.close)
        try:
            with patch.object(writer.pending, 'put_nowait', paused_put):
                publisher.start(); self.assertTrue(entered.wait(1.)); closer.start()
                self.assertFalse(writer.stopping.is_set())
                self.assertFalse(writer.status()['complete'])
                release.set(); publisher.join(1.); closer.join(1.)
            self.assertFalse(publisher.is_alive()); self.assertFalse(closer.is_alive())
            self.assertTrue(writer.close()); self.assertEqual(rows, [b'inflight'])
            writer.submit(b'after-close')
            self.assertFalse(writer.status()['complete'])
            self.assertEqual(writer.status()['dropped'], 1)
        finally:
            release.set(); publisher.join(1.)
            if closer.ident is not None:closer.join(1.)
            writer.close()

    def test_telemetry_write_error_never_claims_completeness(self):
        def broken(blob):raise OSError('write failed')
        writer = TelemetryWriter(broken)
        writer.submit(b'one')
        self.assertFalse(writer.close())
        self.assertEqual(writer.status(), dict(complete=False, accepted=1, written=0, dropped=0, error='OSError'))

    def test_success_error_and_expired_admission(self):
        runner = DeadlineSearch()
        self.assertEqual(runner.run(lambda: 'search', time.monotonic() + 1.), ('search', None))
        self.assertEqual(DeadlineSearch().run(lambda: 1/0, time.monotonic() + 1.), (None, 'server_error'))
        self.assertEqual(runner.run(lambda: self.fail('must not run'), time.monotonic() - 1.), (None, 'hard_deadline'))

    def test_filesystem_stall_never_blocks_publication(self):
        release = threading.Event()
        writer = TelemetryWriter(lambda blob: release.wait(5.))
        try:
            begin = time.monotonic()
            for _ in range(50): writer.submit(b'fallback')
            self.assertLess(time.monotonic() - begin, .5)
        finally:
            release.set()
            self.assertTrue(writer.close())


class ActorTests(unittest.TestCase):
    def play(self, request, *, missing=False, block_write=False):
        calls = []
        client = live.Client.for_ladder('127.0.0.1', 1, rung='DN2W8')
        def invoke(snapshot, **kwargs):
            calls.append('search')
            self.assertIn('greedy', calls)
            return request(dict(request_id='f'*32, rung='DN2W8'))
        client.request = invoke
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        path = Path(directory.name)/'rows.jsonl'
        with patch.object(live, 'require_actor_factory', side_effect=lambda c,f:f):
            factory = live.factory(SimpleNamespace(), raw_factory=fixtures.raw_factory(calls), client=client,
                                   telemetry_path=path, arm='DN2W8')
        actor = factory.actor((None,None,None))
        actor.begin_game(battle_id='literal', owner='p1', seed=9, stream_id=1)
        rows = ['|turn|1', fixtures.fixture.request()]
        if not missing: rows.append(notice(2,2))
        actor.accept_owner_stream(battle_id=actor.battle_id,owner=actor.owner,generation=actor.generation,
                                  prefix_sha256=actor.prefix_sha256,lines=tuple(rows),received_at=time.monotonic())
        # Exercise the real actor path with a short, injected available budget.
        budget = lambda *a,**kw: Budget(time.monotonic()+.05, None, 1., .05, 1.)
        context = patch.object(TimerState, 'budget', budget) if not missing else patch.object(time, 'monotonic', time.monotonic)
        begin = time.monotonic()
        with context:
            decision = actor.decide(actor.snapshot_boundary(), rng=random.Random(4))
        elapsed = time.monotonic()-begin
        actor.close_game()
        return decision, json.loads(path.read_text().splitlines()[0]), calls, elapsed

    def test_raw_is_ready_before_search_and_healthy_result_is_used(self):
        decision, row, calls, _ = self.play(fixtures.complete)
        self.assertEqual(calls, ['greedy','search'])
        self.assertEqual(row['source'], 'search')
        self.assertEqual(decision.action_index, 4)
        self.assertIn('timer', row)

    def test_client_ignoring_socket_deadline_plays_raw_without_join(self):
        release = threading.Event()
        def blocked(request):
            release.wait(5.)
            return fixtures.complete(request)
        try:
            decision,row,calls,elapsed = self.play(blocked)
            self.assertEqual((decision.action_index,row['source'],row['cause']), (0,'greedy_fallback','hard_deadline'))
            self.assertLess(elapsed,.5)
        finally:
            release.set()

    def test_unknown_timer_never_calls_search(self):
        decision,row,calls,_ = self.play(lambda r:self.fail('search called'),missing=True)
        self.assertEqual(calls,['greedy'])
        self.assertEqual(row['cause'],'timer_unavailable')
        from pokezero.depthn_live_panel import decisions
        summary=decisions([row],deadline=150.,worlds=8)
        self.assertEqual(summary['fallback_by_cause']['timer_unavailable']['count'],1)

    def test_panel_accepts_local_and_response_bearing_cutovers(self):
        from pokezero.depthn_live_panel import decisions
        _,row,_,_=self.play(lambda r:self.fail('search called'),missing=True)
        for cause in ('server_error','hard_deadline'):
            for search in (None,fixtures.refused(dict(request_id='f'*32,rung='DN2W8'),'server_error'),
                           fixtures.complete(dict(request_id='f'*32,rung='DN2W8'))):
                changed=dict(row,cause=cause,search=search)
                summary=decisions([changed],deadline=150.,worlds=8)
                self.assertEqual(summary['fallback_by_cause'][cause]['count'],1)

    def test_timed_switch_reselection_preserves_counted_cutoff_without_response(self):
        from dataclasses import replace
        from pokezero.depthn_live_panel import decisions
        causes = ('hard_deadline', 'timer_unavailable', 'timer_exhausted', 'timer_bank_reserve',
                  'search_busy', 'server_error', 'search_local_error', 'raw_deadline_miss')
        for cause in causes:
            with self.subTest(cause=cause), tempfile.TemporaryDirectory() as directory:
                calls = []
                raw = replace(fixtures.raw_factory(calls, action=4), allow_maybe_trapped_switches=True)
                client = live.Client.for_ladder('127.0.0.1', 1, rung='DN2W8')
                path = Path(directory)/'rows.jsonl'
                with patch.object(live, 'require_actor_factory', side_effect=lambda c,f:f):
                    factory = live.factory(SimpleNamespace(), raw_factory=raw, client=client,
                                           telemetry_path=path, arm='DN2W8')
                actor = factory.actor((None, None, None))
                actor.begin_game(battle_id='literal', owner='p1', seed=9, stream_id=1)
                try:
                    req = json.loads(fixtures.fixture.request().removeprefix('|request|'))
                    req['active'][0]['maybeTrapped'] = True
                    fixtures.fixture.feed(actor, ('|turn|1', '|request|'+json.dumps(req)))
                    snapshot = actor.snapshot_boundary()
                    budget = Budget(time.monotonic()+10., None, 11., 10., 1.)
                    with patch.object(TimerState, 'budget', return_value=budget), \
                            patch.object(client.deadline_search, 'run', return_value=(None, cause)):
                        self.assertEqual(actor.decide(snapshot, rng=random.Random(4)).action_index, 4)
                    self.assertEqual(path.read_bytes(), b'')
                    self.assertEqual(actor.retry_trapped_switch(snapshot, rng=random.Random(4)).action_index, 0)
                    self.assertEqual(path.read_bytes(), b'')
                    actor.confirm_choice('move 1')
                finally:
                    actor.close_game()
                row, = [json.loads(line) for line in path.read_bytes().splitlines()]
                self.assertEqual((row['cause'], row['pre_reselection_cause']), ('trapped_switch', cause))
                self.assertEqual((row['attempted_action_index'], row['played_action_index']), (4, 0))
                self.assertIsNone(row['search'])
                summary = decisions([row], deadline=150., worlds=8)
                self.assertEqual(summary['fallback_by_cause']['trapped_switch']['count'], 1)
                self.assertEqual(summary['pre_reselection_by_cause'], {cause: 1})
                changed = dict(row); changed.pop('pre_reselection_cause')
                with self.assertRaises(ValueError):decisions([changed], deadline=150.)
                for previous in ('bogus', 'trapped_switch'):
                    with self.assertRaises(ValueError):
                        decisions([dict(row, pre_reselection_cause=previous)], deadline=150.)

    def test_refusal_and_transport_error_keep_counted_raw(self):
        for answer,cause in ((lambda r:fixtures.refused(r,'constructor_refused'),'constructor_refused'),
                             (lambda r:(_ for _ in ()).throw(ConnectionError()),'server_error')):
            decision,row,_,_ = self.play(answer)
            self.assertEqual(row['cause'],cause)
            self.assertEqual(decision.action_index,0)


if __name__ == '__main__':
    unittest.main()
