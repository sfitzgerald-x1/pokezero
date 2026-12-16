"""The V2 owning actor's per-game backend seam (v5_live_protocol.with_backend) and the Foul Play search arm's backend
(v5_live_search) over the literal owning wire, the original device encoder and a fake tiny raw head (the
test_gpu_engine_v5_live_protocol fixture); the search server is a local framed fake. No checkpoint, model, simulator or GPU."""
import json
import random
import re
import socket
import struct
import tempfile
import threading
import time
from types import SimpleNamespace
from unittest.mock import patch
import unittest
from pathlib import Path

import jax

from gpu_engine import v5_live_protocol as p
from gpu_engine import v5_live_search as search
from gpu_engine.mechanics_guard import EngineMechanicsMismatch
from gpu_engine.mechanics_pin import ENGINE_MECHANICS_REVISION
from pokezero import depthn_live_actor as live_actor
from pokezero import phase_d_search_server as wire
from pokezero.live_protocol_actor import ActorContract


class _Server:
    def __init__(self, answer):
        self.answer, self.requests = answer, []
        self.sock = socket.socket()
        self.sock.bind(('127.0.0.1', 0))
        self.sock.listen(8)
        self.port = self.sock.getsockname()[1]
        threading.Thread(target=self._serve, daemon=True).start()

    def _serve(self):
        while True:
            try:
                conn, _ = self.sock.accept()
            except OSError:
                return
            with conn:
                n = struct.unpack('!I', conn.recv(4))[0]
                body = b''
                while len(body) < n:
                    body += conn.recv(n - len(body))
                request = json.loads(body)
                self.requests.append(request)
                conn.sendall(wire.encode(self.answer(request)))

    def close(self):
        self.sock.close()


class V5LiveSearchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from test_gpu_engine_v5_live_protocol import V5LiveProtocolTests as base
        base.setUpClass()
        cls.addClassCleanup(base.doClassCleanups)   # the fixture's patched fake head is undone with this class
        cls.base = base

    def setUp(self):
        # Cold CPU compilation can exceed the live 60s learner budget. Patch only
        # v5_live_protocol's module-local time clock; search deadlines and elapsed-time
        # assertions stay on real time.monotonic().
        self.enterContext(patch.object(p, 'time', SimpleNamespace(monotonic=lambda: 100.0)))

    @staticmethod
    def _guard_pattern():
        return (
            r'^v5_live_search\.search_factory: GPU engine implements '
            rf'December mechanics revision {re.escape(ENGINE_MECHANICS_REVISION)} only, '
            r'but received an undeclared mechanics revision'
        )

    def _assert_april_search_factory_refused(self, factory, *, client, telemetry_path, cell):
        with patch.object(p, 'with_backend') as mock_bind:
            with self.assertRaisesRegex(EngineMechanicsMismatch, self._guard_pattern()) as caught:
                search.search_factory(factory, client=client, telemetry_path=telemetry_path, cell=cell)
            self.assertIs(type(caught.exception), EngineMechanicsMismatch)
            mock_bind.assert_not_called()
        self.assertFalse(Path(telemetry_path).exists())

    def _isolated_search_factory(self, base_factory, *, client, telemetry_path, cell):
        """Capture the real bound SearchBackend class at v5.with_backend using a genuinely
        December-declared ActorContract stand-in, then bind it to the raw April fixture.
        Mechanics guard is never patched and policy_id construction is never duplicated."""
        dec_standin = SimpleNamespace(
            contract=ActorContract.for_set_source('sets-24c80eef', ENGINE_MECHANICS_REVISION),
            allow_maybe_trapped_switches=base_factory.allow_maybe_trapped_switches,
        )
        captured = []
        orig_with_backend = p.with_backend
        def capture_backend(_factory, backend_cls):
            self.assertIs(_factory, dec_standin)
            captured.append(backend_cls)
            return orig_with_backend(base_factory, backend_cls)
        with patch.object(p, 'with_backend', side_effect=capture_backend):
            wrapped = search.search_factory(dec_standin, client=client, telemetry_path=telemetry_path, cell=cell)
        self.assertEqual(len(captured), 1)
        return wrapped

    def actor(self, factory, *, battle, stream):
        actor = factory.create_actor()
        actor.begin_game(battle_id=battle, owner='p1', seed=42, stream_id=stream)
        request = self.base.f.fixture.request(0)
        lines = tuple(self.base.f.fixture.public.prefix) + ('|turn|1', '|request|' + json.dumps(request))
        actor.accept_owner_stream(battle_id=actor.battle_id, owner=actor.owner, generation=actor.generation,
                                  prefix_sha256=actor.prefix_sha256, lines=lines, received_at=time.monotonic())
        return actor

    def test_with_backend_plays_the_raw_decision_on_the_same_compiled_functions(self):
        seen = []

        class Recording(p._Backend):
            def select_action(self, routing, *, rng):
                decision = super().select_action(routing, rng=rng)
                seen.append(decision.action_index)
                return decision
        from pokezero.owning_worker_runtime import _ENCODERS
        with jax.default_matmul_precision('highest'):
            wrapped = p.with_backend(self.base.factory, Recording)
            self.assertIs(_ENCODERS[wrapped], _ENCODERS[self.base.factory])
            for name in ('encoder', 'forward', 'append', 'params', 'catalog'):
                self.assertIs(getattr(wrapped, name), getattr(self.base.factory, name))
            out = []
            for factory, battle, stream in ((self.base.factory, 'plain', 41), (wrapped, 'wrapped', 42)):
                actor = self.actor(factory, battle=battle, stream=stream)
                decision = actor.decide(actor.snapshot_boundary(), rng=random.Random(13))
                self.assertIs(type(actor._backend), Recording if factory is wrapped else p._Backend)
                out.append((decision.action_index, decision.action_probability, decision.value_estimate))
                actor.close_game()
        self.assertEqual(out[0], out[1])
        self.assertEqual(seen, [out[1][0]])
        with self.assertRaises(ValueError):
            p.with_backend(self.base.factory, object)

    def test_timed_backend_cuts_over_to_prepared_raw_and_records_cause(self):
        from pokezero.depthn_deadline import Budget, TimerState
        release=threading.Event();entered=threading.Event()
        with jax.default_matmul_precision('highest'):
            raw=self.actor(self.base.factory,battle='warm-timed',stream=61)
            expected=raw.decide(raw.snapshot_boundary(),rng=random.Random(13)).action_index
            raw.close_game()
            client=live_actor.Client.for_ladder('127.0.0.1',1,rung='DN2W32')
            def blocked(*args,**kwargs):
                entered.set();release.wait(5.)
                raise ConnectionResetError()
            client.request=blocked
            with tempfile.TemporaryDirectory() as directory:
                refused_telemetry=Path(directory)/'refused.jsonl'
                self._assert_april_search_factory_refused(self.base.factory,client=client,telemetry_path=refused_telemetry,cell=None)
                self.assertFalse(entered.is_set())
                telemetry=Path(directory)/'timed.jsonl'
                factory=self._isolated_search_factory(self.base.factory,client=client,telemetry_path=telemetry,cell=None)
                actor=self.actor(factory,battle='timed',stream=62)
                budget=lambda *a,**kw:Budget(time.monotonic()+.2,None,1.,.2,1.)
                try:
                    begin=time.monotonic()
                    with patch.object(TimerState,'budget',budget):
                        decision=actor.decide(actor.snapshot_boundary(),rng=random.Random(13))
                    self.assertLess(time.monotonic()-begin,2.)
                    self.assertTrue(entered.is_set())
                    self.assertEqual(decision.action_index,expected)
                    self.assertEqual(decision.metadata['depthn_live']['cause'],'hard_deadline')
                    actor.close_game()
                    row=json.loads(telemetry.read_text().splitlines()[0])
                    self.assertEqual(row['cause'],'hard_deadline')
                finally:release.set()

    def test_search_backend_sends_the_mode_and_battle_tag_and_records_them(self):
        def answer(request):
            return dict(schema=wire.SCHEMA, request_id=request['request_id'], rung=request['rung'], status='COMPLETE', cause=None,
                        action_index=self.greedy, q_values=[0.] * 9, effect_guard=dict(tripped=False), archive_sha256='b' * 64,
                        search_depth=request['search_depth'], reply_model=request['reply_model'])
        with jax.default_matmul_precision('highest'):
            raw = self.actor(self.base.factory, battle='greedy', stream=51)
            self.greedy = raw.decide(raw.snapshot_boundary(), rng=random.Random(13)).action_index
            raw.close_game()
            server = _Server(answer)
            client = live_actor.Client('127.0.0.1', server.port, rung='DN2W32', deadline_seconds=6., reserve_seconds=.15,
                                       retry_on_timeout=True, search_depth=1, reply_model='H', battle_tag='E_D1h.a0')
            tmp_dir = Path(tempfile.mkdtemp())
            self._assert_april_search_factory_refused(self.base.factory, client=client,
                                                      telemetry_path=tmp_dir / 'refused.jsonl', cell=dict(pair_ordinal=0))
            self.assertEqual(server.requests, [])
            telemetry = tmp_dir / 't.jsonl'
            factory = self._isolated_search_factory(self.base.factory, client=client, telemetry_path=telemetry, cell=dict(pair_ordinal=0))
            actor = self.actor(factory, battle='searched', stream=52)
            decision = actor.decide(actor.snapshot_boundary(), rng=random.Random(13))
            actor.close_game()
            server.close()
        row = json.loads(telemetry.read_text().splitlines()[0])
        sent = server.requests[0]
        self.assertEqual((sent['search_depth'], sent['reply_model'], sent['battle_id']), (1, 'H', 'searched~E_D1h.a0'))
        self.assertEqual((row['search_depth'], row['reply_model'], row['sent_battle_id']), (1, 'H', 'searched~E_D1h.a0'))
        self.assertEqual((row['source'], row['policy_id'], row['archive_source']), ('search', 'v2-depthn-DN2W32-d1-H', 'server'))
        self.assertEqual(decision.action_index, self.greedy)
        self.assertEqual(decision.metadata['depthn_live']['source'], 'search')


    def test_websocket_search_factory_refuses_the_real_enabled_v5_factory_before_any_client_or_file(self):
        """The reviewer's True/True row: the real v5 factory with maybe-trapped switches enabled, which the transport
        would accept with its own flag True, never becomes a search arm on the websocket path. Nothing is built: no
        connection to the search server and no telemetry file. Undeclared April factories are refused by the December
        mechanics guard; false-flag websocket delegation and generic enabled-flag forwarding are verified as isolated controls."""
        from pokezero import websocket_owning as ws
        from dataclasses import replace
        connections = []
        server = _Server(lambda request: connections.append(request))
        tmp = Path(tempfile.mkdtemp())
        try:
            # Every factory check below (create_actor, the websocket and generic search factories) reads the live precision pin.
            with jax.default_matmul_precision('highest'):
                enabled = self.base.make_factory(deterministic=False, allow_maybe_trapped_switches=True)
                self.assertIs(enabled.allow_maybe_trapped_switches, True)
                self.assertIs(enabled.create_actor().allow_maybe_trapped_switches, True)   # what the transport would see
                cases = [('real enabled v5 factory', enabled)] + [
                    (f'flag {flag!r}', replace(self.base.factory, allow_maybe_trapped_switches=flag)) for flag in (1, 'yes', None)]
                for label, factory in cases:
                    with self.subTest(label):
                        out = tmp / f'{len(label)}-{label.replace(" ", "_")}.jsonl'
                        with self.assertRaises(ws.Refused) as refused:
                            ws.search_factory(factory, host='127.0.0.1', port=server.port, rung='DN2W32', telemetry_path=out,
                                              search_tables='sets-24c80eef', search_depth=2, reply_model='H', reply_scope='tree')
                        self.assertEqual(refused.exception.cause, 'maybe_trapped_search')
                        self.assertFalse(out.exists())
                self.assertEqual(list(tmp.iterdir()), [])
                self.assertEqual((connections, server.requests), ([], []))
                # Real April calls on both paths are refused by the December mechanics guard with no connection/request or telemetry.
                refused_ws_out = tmp / 'refused-ws-off.jsonl'
                with patch.object(p, 'with_backend') as mock_bind:
                    with self.assertRaisesRegex(EngineMechanicsMismatch, self._guard_pattern()) as caught:
                        ws.search_factory(self.base.factory, host='127.0.0.1', port=server.port, rung='DN2W32',
                                          telemetry_path=refused_ws_out)
                    self.assertIs(type(caught.exception), EngineMechanicsMismatch)
                    mock_bind.assert_not_called()
                self.assertFalse(refused_ws_out.exists())
                self.assertEqual((connections, server.requests), ([], []))
                client = live_actor.Client('127.0.0.1', server.port, rung='DN2W32', deadline_seconds=6., reserve_seconds=.15)
                self._assert_april_search_factory_refused(enabled, client=client,
                                                          telemetry_path=tmp / 'refused-generic.jsonl', cell=None)
                self.assertEqual((connections, server.requests), ([], []))
                # Isolated false-flag websocket delegation control (real guard on genuinely December-declared stand-in).
                dec_off = SimpleNamespace(
                    contract=ActorContract.for_set_source('sets-24c80eef', ENGINE_MECHANICS_REVISION),
                    allow_maybe_trapped_switches=False,
                )
                out = tmp / 'off.jsonl'
                ws_captured = []
                orig_with_backend = p.with_backend
                def capture_ws_backend(_f, cls):
                    self.assertIs(_f, dec_off)
                    ws_captured.append(cls)
                    return orig_with_backend(self.base.factory, cls)
                with patch.object(p, 'with_backend', side_effect=capture_ws_backend):
                    bound = ws.search_factory(dec_off, host='127.0.0.1', port=server.port, rung='DN2W32', telemetry_path=out)
                self.assertEqual(len(ws_captured), 1)
                self.assertIs(bound.allow_maybe_trapped_switches, False)
                # Isolated generic enabled-flag forwarding control (only the websocket path refuses maybe-trapped).
                generic = self._isolated_search_factory(enabled, client=client, telemetry_path=tmp / 'generic.jsonl', cell=None)
                self.assertIs(generic.allow_maybe_trapped_switches, True)
        finally:
            server.close()


if __name__ == '__main__':
    unittest.main()
