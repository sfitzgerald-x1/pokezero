"""The Foul Play panel's V2 client: per-request search modes and battle tags on the search client, the r5b W32 retry policy,
and the V2 arm loader's archive declarations (set-posterior law, v5 calculator, self_moves). No model, JAX program or GPU."""
import json
import socket
import struct
import tempfile
import threading
import unittest
from pathlib import Path

import numpy as np

from pokezero import depthn_live_actor as live
from pokezero import phase_d_search_server as wire
from pokezero import posterior_law_flag as law_flag
from pokezero import v2_foulplay_arms as arms


class _Snapshot:
    battle_id = 'battle-gen3randombattle-controlled-2103400000'
    owner = 'p1'
    stream_id = 1
    generation = 3
    prefix_sha256 = '0' * 64
    lines = ('|start', '|turn|1')
    own_request_line = '|request|{}'


class _Server:
    """Framed fake server: records requests and answers each with `answer(request)`."""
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


def _complete(request, **override):
    return dict(dict(schema=wire.SCHEMA, request_id=request['request_id'], rung=request['rung'], status='COMPLETE', cause=None,
                     action_index=0, q_values=[0.1, 0.2], effect_guard=dict(tripped=False), archive_sha256='a' * 64,
                     search_depth=request.get('search_depth'), reply_model=request.get('reply_model')), **override)


def _w32(**kwargs):
    return dict(rung='DN2W32', deadline_seconds=6., reserve_seconds=.15, retry_on_timeout=True, **kwargs)


class ClientModeTests(unittest.TestCase):
    def test_mode_and_battle_tag_ride_on_every_request(self):
        server = _Server(_complete)
        client = live.Client('127.0.0.1', server.port, **_w32(search_depth=1, reply_model='H', battle_tag='E_D1h.a0'))
        response = client.request(_Snapshot(), decision_index=0, started=live.clock())
        server.close()
        sent = server.requests[0]
        self.assertEqual((response['status'], response['client_refused']), ('COMPLETE', False))
        self.assertEqual((sent['search_depth'], sent['reply_model']), (1, 'H'))
        self.assertEqual((sent['battle_id'], sent['stream_id'], sent['owner']), (_Snapshot.battle_id + '~E_D1h.a0', 1, 'p1'))
        self.assertEqual(client.battles, [(_Snapshot.battle_id + '~E_D1h.a0', 'p1')])
        self.assertLessEqual(sent['budget_seconds'], 3.)   # the r5b wire budget under the 6 s attempt deadline

    def test_a_response_of_another_mode_is_never_played(self):
        server = _Server(lambda r: _complete(r, search_depth=2, reply_model='O'))
        client = live.Client('127.0.0.1', server.port, **_w32(search_depth=1, reply_model='H'))
        response = client.request(_Snapshot(), decision_index=0, started=live.clock())
        server.close()
        self.assertEqual((response['status'], response['cause'], response['client_refused']), ('REFUSED', 'server_error', True))
        self.assertIn('search_depth', response['refusal'])
        self.assertEqual((response['search_depth'], response['reply_model']), (1, 'H'))

    def test_without_a_mode_the_request_is_unchanged(self):
        server = _Server(_complete)
        client = live.Client('127.0.0.1', server.port, rung='DN2W32', deadline_seconds=3., reserve_seconds=.15)
        client.request(_Snapshot(), decision_index=0, started=live.clock())
        server.close()
        sent = server.requests[0]
        self.assertNotIn('search_depth', sent)
        self.assertNotIn('reply_model', sent)
        self.assertEqual(sent['battle_id'], _Snapshot.battle_id)

    def test_bad_modes_and_tags_refuse_at_construction(self):
        for kwargs in (dict(search_depth=1), dict(reply_model='H'), dict(search_depth=3, reply_model='H'),
                       dict(search_depth=True, reply_model='H'), dict(search_depth=2, reply_model=''),
                       dict(battle_tag='a b'), dict(battle_tag='x~y'), dict(battle_tag='')):
            with self.subTest(**{k: repr(v) for k, v in kwargs.items()}), self.assertRaises(ValueError):
                live.Client('127.0.0.1', 1, **_w32(**kwargs))

    def test_the_w32_retry_needs_its_declared_policy(self):
        with self.assertRaises(ValueError):
            live.Client('127.0.0.1', 1, rung='DN2W16', deadline_seconds=6., reserve_seconds=.15, retry_on_timeout=True)
        with self.assertRaises(ValueError):
            live.Client('127.0.0.1', 1, rung='DN2W32', deadline_seconds=3., reserve_seconds=.15, retry_on_timeout=True)


class ArchiveDeclarationTests(unittest.TestCase):
    def archive(self, metadata):
        path = Path(tempfile.mkdtemp()) / 'a.npz'
        np.savez(path, metadata_json=np.frombuffer(json.dumps(metadata).encode(), dtype=np.uint8))
        return path

    def test_archive_declarations(self):
        self.assertEqual(arms.archive_declarations(self.archive({})), dict(
            set_posterior_law=None, set_posterior_law_sha256=None, v5_calc=False, damage_calc_v1=False, self_moves=False))
        version, law_sha = law_flag.run_declaration(3)
        self.assertEqual(arms.archive_declarations(self.archive({'set_posterior_law': version, 'set_posterior_law_sha256': law_sha,
                                                                 'v5_calc': {'calc': {}}, 'self_moves': True})), dict(
            set_posterior_law=3, set_posterior_law_sha256=law_sha, v5_calc=True, damage_calc_v1=False, self_moves=True))
        with self.assertRaises(ValueError):   # a declared law needs its hash
            arms.archive_declarations(self.archive({'set_posterior_law': 3}))


if __name__ == '__main__':
    unittest.main()
