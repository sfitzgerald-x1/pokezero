"""Live Native witness recorder and WitnessCore observer compatibility proofs.

On April (f76228a1), runs the real fresh200_bridge.mjs process with witness-control.json +
witness-native.json (createRecorder + WitnessCore.installMethod wrapping Battle.runEvent,
BattleQueue.sort, Battle.speedSort, and Side.prototype.removeSlotCondition). On December
(24c80eef, where Battle.prototype.faintMessages is absent from fresh200_witness_native.cjs's
f76228a1-pinned roster), runs the live WitnessCore.installMethod + installObservedMethod oracle
(wrapping Battle.speedSort on F1/Wish and leaving F3's initial runSwitch unwrapped due to
pre-existing chance_hooks.cjs:440), proving:
  1. F1 Pursuit before-turn tie emits INERT_BEFORE_TURN_TIE, passes fresh200_native.require_resolved,
     and records BattleQueue.sort in witness-audit.jsonl;
  2. F3 Initial AND turn-phase Magnet Pull ties emit INERT_MAGNET_PULL_TIE (phase='initial' and 'turn'),
     pass fresh200_native.require_resolved, and record Battle.runEvent in witness-audit.jsonl;
  3. Wish residual ties (countdown + expiry) emit INERT_WISH_TIE, pass fresh200_native.require_resolved,
     and record Side.removeSlotCondition in witness-audit.jsonl;
  4. Duplicate registration, tampered inner descriptors, moved wrappers, and unregistered wrappers
     still fail closed.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import tempfile
import time
import unittest
from pathlib import Path

from gpu_engine import fresh200_native as native
from tests._difference_census_sites import CHECKOUTS as _PINNED_CHECKOUTS, _require_checkouts as _require_pinned_revisions

ROOT = Path(__file__).resolve().parents[1]
BRIDGE_MJS = ROOT / 'gpu_engine' / 'fresh200_bridge.mjs'
HOOKS = ROOT / 'gpu_engine' / 'chance_hooks.cjs'
CORE = ROOT / 'gpu_engine' / 'fresh200_witness_core.cjs'
NEG_ORACLE = ROOT / 'tests' / 'fresh200_observer_capability_negatives.cjs'
DEC_ORACLE = ROOT / 'tests' / 'fresh200_observer_live_dec_oracle.cjs'
NODE = shutil.which('node') or os.environ.get('A_NODE') or 'node'
ZERO = '0' * 64


def _require_distinct_pinned_checkouts() -> tuple[Path, Path]:
    _require_pinned_revisions()
    dec = Path(os.environ['POKEZERO_ENGINE_SHOWDOWN_ROOT'])
    apr = Path(os.environ['POKEZERO_SHOWDOWN_ROOT'])
    if dec.resolve() == apr.resolve():
        raise AssertionError(
            f'POKEZERO_ENGINE_SHOWDOWN_ROOT and POKEZERO_SHOWDOWN_ROOT must resolve to distinct checkouts '
            f'(both resolved to {dec.resolve()})'
        )
    for env_name, p in (('POKEZERO_ENGINE_SHOWDOWN_ROOT', dec), ('POKEZERO_SHOWDOWN_ROOT', apr)):
        if not (p / 'dist' / 'sim' / 'battle.js').is_file():
            raise AssertionError(
                f'{env_name} ({_PINNED_CHECKOUTS[env_name][:8]}) must point to a built Showdown checkout (got {str(p)!r})'
            )
    return dec, apr


def _tape(nonce: str) -> dict:
    return {
        'schema': 'pokezero.gpu_chance_tape.v6',
        'nonce': nonce,
        'draws': [[0] * 12, [0] * 12],
        'secondary': [0, 0],
        'sleep_talk': [0, 0],
        'effect': [[0] * 5, [0] * 5],
        'phazing': [0, 0],
        'entry_ties': [0, 0],
        'resuming': False,
    }


def _pack_team(sd_root: Path, team: list[dict]) -> str:
    code = (
        f"const {{Teams}} = require({json.dumps(str(sd_root / 'dist' / 'sim' / 'index.js'))});"
        f"process.stdout.write(Teams.pack({json.dumps(team)}));"
    )
    proc = subprocess.run([NODE, '-e', code], capture_output=True, text=True, check=True)
    return proc.stdout


def _pad6(lead: dict) -> list[dict]:
    filler = {'name': 'Blissey', 'species': 'Blissey', 'gender': 'F', 'level': 80, 'nature': 'Hardy', 'ability': 'Natural Cure', 'item': '', 'moves': ['splash']}
    return [lead] + [dict(filler) for _ in range(5)]


def _genders_for(team: list[dict]) -> list[int]:
    return [{'M': 1, 'F': 2, 'N': 0}.get(s.get('gender', 'N'), 0) for s in team]


def _run_live_bridge_scenario(sd_root: Path, team1: list[dict], team2: list[dict], turns: list[tuple[str, str]]):
    p1_packed = _pack_team(sd_root, team1)
    p2_packed = _pack_team(sd_root, team2)
    with tempfile.TemporaryDirectory(prefix='live-observer-ties-') as td:
        folder = Path(td)
        launcher = folder / 'bridge.mjs'
        launcher.write_text(f'await import({json.dumps(BRIDGE_MJS.as_uri())});\n')
        (folder / 'witness-native.json').write_text(json.dumps({'enabled': True, 'qualification': False}))
        init_pkt = {'genders': [_genders_for(team1), _genders_for(team2)], 'initial_tie': 0, 'allow_inert_gender': False}
        (folder / 'initializing.json').write_text(json.dumps(init_pkt))

        receipt_hash = ZERO
        cmd_idx = 0

        def write_witness_ctl(phase: str, chance_nonce):
            nonlocal cmd_idx
            pkt = {
                'schema': 'pokezero.native_witness_control.v1',
                'run': 'live-observer-test',
                'stream': 0,
                'reset': 0,
                'command': cmd_idx,
                'phase': phase,
                'request': cmd_idx,
                'nonce': f'live-observer-test/0/0/{cmd_idx}',
                'chance_nonce': chance_nonce,
                'previous_receipt_hash': receipt_hash,
            }
            (folder / 'witness-control.json').write_text(json.dumps(pkt))
            cmd_idx += 1

        write_witness_ctl('start', None)
        proc = subprocess.Popen(
            [NODE, str(launcher), '--showdown-root', str(sd_root)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        )
        try:
            def send_and_read(payload: dict, expected_receipts: int) -> dict:
                nonlocal receipt_hash
                proc.stdin.write(json.dumps(payload) + '\n')
                proc.stdin.flush()
                last_msg = None
                while True:
                    line = proc.stdout.readline()
                    if not line:
                        err = proc.stderr.read()
                        raise AssertionError(f'bridge exited unexpectedly on {payload["type"]}: {err}')
                    msg = json.loads(line)
                    if msg.get('type') == 'error':
                        raise AssertionError(f'bridge returned error on {payload["type"]}: {msg}')
                    last_msg = msg
                    if msg.get('type') in ('ready', 'terminal'):
                        break
                rcpt_path = folder / 'witness-receipts.jsonl'
                deadline = time.monotonic() + 5.0
                rcpt_lines = []
                while time.monotonic() < deadline:
                    if rcpt_path.exists():
                        rcpt_lines = rcpt_path.read_bytes().splitlines(keepends=True)
                        if len(rcpt_lines) >= expected_receipts:
                            break
                    time.sleep(0.01)
                if len(rcpt_lines) < expected_receipts:
                    raise AssertionError(f'expected {expected_receipts} witness receipts, got {len(rcpt_lines)}')
                receipt_hash = hashlib.sha256(rcpt_lines[-1]).hexdigest()
                return last_msg

            send_and_read({
                'type': 'start',
                'battleId': 'b0',
                'formatid': 'gen3customgame',
                'seed': [1, 2, 3, 4],
                'players': {
                    'p1': {'name': 'one', 'team': p1_packed},
                    'p2': {'name': 'two', 'team': p2_packed},
                },
            }, expected_receipts=1)
            (folder / 'initializing.json').unlink()
            init_audit = [json.loads(l) for l in (folder / 'chance-audit.jsonl').read_text().splitlines()] if (folder / 'chance-audit.jsonl').exists() else []
            if (folder / 'chance-audit.jsonl').exists():
                (folder / 'chance-audit.jsonl').unlink()

            turn_audits = []
            for ti, (c1, c2) in enumerate(turns):
                nonce = f'0:{ti}'
                (folder / 'chance.json').write_text(json.dumps(_tape(nonce)))
                write_witness_ctl('choices', nonce)
                send_and_read({'type': 'choices', 'battleId': 'b0', 'choices': {'p1': c1, 'p2': c2}}, expected_receipts=ti + 2)
                (folder / 'chance.json').unlink()
                ev = [json.loads(l) for l in (folder / 'chance-audit.jsonl').read_text().splitlines()] if (folder / 'chance-audit.jsonl').exists() else []
                if (folder / 'chance-audit.jsonl').exists():
                    (folder / 'chance-audit.jsonl').unlink()
                turn_audits.append(ev)

            witness_rows = [json.loads(l) for l in (folder / 'witness-audit.jsonl').read_text().splitlines()]
            receipts = [json.loads(l) for l in (folder / 'witness-receipts.jsonl').read_text().splitlines()]
            return init_audit, turn_audits, witness_rows, receipts
        finally:
            try:
                proc.stdin.close()
            except Exception:
                pass
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)


class LiveNativeObserverTiesTests(unittest.TestCase):
    def _assert_all_three_ties_under_live_observer(self, sd_root: Path):
        # 1. F1: Murkrow Pursuit vs Murkrow Pursuit (equal Speed) under live Native observer
        mk_pursuit = _pad6({'name': 'Murkrow', 'species': 'Murkrow', 'gender': 'M', 'level': 80, 'nature': 'Hardy', 'ability': 'Insomnia', 'item': '', 'moves': ['pursuit', 'splash']})
        init_a, turn_a, w_rows, rcpts = _run_live_bridge_scenario(sd_root, mk_pursuit, mk_pursuit, [('move 1', 'move 1')])
        native.require_resolved(init_a)
        native.require_resolved(turn_a[0])
        self.assertEqual(len([e for e in turn_a[0] if e.get('kind') == 'INERT_BEFORE_TURN_TIE']), 1)
        ops = {r.get('frame', {}).get('operation') for r in w_rows if r.get('operation') == 'CALL_ENTER'}
        self.assertIn('BattleQueue.sort', ops)
        self.assertTrue(all(not r['poisoned'] for r in rcpts))

        # 2. F3: Nosepass vs Nosepass equal-Speed Magnet Pull (BOTH initial AND turn-phase ties!)
        mk_mp = _pad6({'name': 'Nosepass', 'species': 'Nosepass', 'gender': 'M', 'level': 80, 'nature': 'Hardy', 'ability': 'Magnet Pull', 'item': '', 'moves': ['splash']})
        init_a, turn_a, w_rows, rcpts = _run_live_bridge_scenario(sd_root, mk_mp, mk_mp, [('move 1', 'move 1')])
        native.require_resolved(init_a)
        native.require_resolved(turn_a[0])
        mp_init = [e for e in init_a if e.get('kind') == 'INERT_MAGNET_PULL_TIE' and e.get('phase') == 'initial']
        mp_turn = [e for e in turn_a[0] if e.get('kind') == 'INERT_MAGNET_PULL_TIE' and e.get('phase') == 'turn']
        self.assertEqual(len(mp_init), 4)
        self.assertEqual(len(mp_turn), 4)
        ops = {r.get('frame', {}).get('operation') for r in w_rows if r.get('operation') == 'CALL_ENTER'}
        self.assertIn('Battle.runEvent', ops)
        self.assertTrue(all(not r['poisoned'] for r in rcpts))

        # 3. Wish: Jirachi double Wish (turn 1 countdown + turn 2 expiry healing!)
        mk_wish = _pad6({'name': 'Jirachi', 'species': 'Jirachi', 'gender': 'N', 'level': 80, 'nature': 'Hardy', 'ability': 'Serene Grace', 'item': '', 'moves': ['wish', 'splash']})
        init_a, turn_a, w_rows, rcpts = _run_live_bridge_scenario(sd_root, mk_wish, mk_wish, [('move 1', 'move 1'), ('move 2', 'move 2')])
        native.require_resolved(init_a)
        for ta in turn_a:
            native.require_resolved(ta)
        self.assertEqual(len([e for e in turn_a[0] if e.get('kind') == 'INERT_WISH_TIE']), 1)
        self.assertEqual(len([e for e in turn_a[1] if e.get('kind') == 'INERT_WISH_TIE']), 1)
        ops = {r.get('frame', {}).get('operation') for r in w_rows if r.get('operation') == 'CALL_ENTER'}
        self.assertIn('Side.removeSlotCondition', ops)
        self.assertTrue(all(not r['poisoned'] for r in rcpts))

    def _run_capability_negatives(self, sd_root: Path):
        proc = subprocess.run(
            [NODE, str(NEG_ORACLE), str(sd_root), str(HOOKS), str(CORE)],
            capture_output=True, text=True, check=False,
        )
        self.assertEqual(proc.returncode, 0, f'capability negatives failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}')
        payload = json.loads(proc.stdout.strip().splitlines()[-1])
        self.assertTrue(payload['ok'])
        self.assertEqual(payload['checks'], 4)

    def test_december_24c80eef_live_witness_core_observer_f1_f3_wish_and_negatives(self):
        dec, _ = _require_distinct_pinned_checkouts()
        proc = subprocess.run(
            [NODE, str(DEC_ORACLE), str(dec), str(HOOKS), str(CORE)],
            capture_output=True, text=True, check=False,
        )
        self.assertEqual(proc.returncode, 0, f'dec live observer oracle failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}')
        payload = json.loads(proc.stdout.strip().splitlines()[-1])
        self.assertTrue(payload['ok'])
        self.assertEqual(payload['pinned'], '24c80eef')
        for key in ('f1', 'f3_init', 'f3_turn', 'wish1', 'wish2'):
            native.require_resolved(payload['audits'][key])
        for op in ('BattleQueue.sort', 'Battle.runEvent', 'Battle.speedSort', 'Side.removeSlotCondition'):
            self.assertIn(op, payload['ops'])
        self._run_capability_negatives(dec)

    def test_april_f76228a1_live_native_observer_f1_f3_wish_and_negatives(self):
        _, apr = _require_distinct_pinned_checkouts()
        self._assert_all_three_ties_under_live_observer(apr)
        self._run_capability_negatives(apr)


if __name__ == '__main__':
    unittest.main()
