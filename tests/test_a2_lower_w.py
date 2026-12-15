"""Tests for Hβ: effect_probe.cjs a2 captured streams, contract-free per-request LowerReference,
per-owner ingestion ledger, boundary request reconciliation, and required negatives.

Runs in a cluster pod. Optional env `A2_LEGAL_WITNESS_DIR` points to a directory of
corrected legal witness scenario JSON files for the held on/off sweep and real JAX lower-W tests.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
from pathlib import Path
import shutil
import types
import unittest

import numpy as np

from gpu_engine import a2_lower_w as LW
from gpu_engine import a2_schema as S

ROOT = Path(__file__).resolve().parents[1]


def _req(owner, rqid=1, *, wait=False, update=False, hp='100/100'):
    pkt = {
        'rqid': rqid,
        'side': {
            'name': owner,
            'id': owner,
            'pokemon': [
                {
                    'ident': f'{owner}: Snorlax',
                    'details': 'Snorlax, L71, M',
                    'condition': hp,
                    'active': True,
                    'stats': {'atk': 200, 'def': 150, 'spa': 120, 'spd': 200, 'spe': 80},
                    'moves': ['bodyslam', 'earthquake', 'curse', 'rest'],
                    'baseAbility': 'immunity',
                    'item': 'leftovers',
                }
            ],
        },
    }
    if wait:
        pkt['wait'] = True
    else:
        pkt['active'] = [{'moves': [{'move': 'Body Slam', 'id': 'bodyslam', 'pp': 24, 'maxpp': 24, 'target': 'normal', 'disabled': False}]}]
    if update:
        pkt['update'] = True
    return pkt


def _req_line(pkt):
    return '|request|' + json.dumps(pkt, separators=(',', ':'))


class _FakeEncoder:
    def __init__(self):
        self.parsed = []

    def parse_own_requests(self, catalog, packets, owner_sides):
        self.parsed.append((list(packets), list(owner_sides)))
        return types.SimpleNamespace(actions=types.SimpleNamespace(request=packets))


class _FakeAdapter:
    """Minimal fake JaxRecordedAdapter for deterministic segmentation & lifecycle tests."""

    def __init__(self, owner_side, *, fail_on_kind=None):
        self.owner_side = owner_side
        self.catalog = types.SimpleNamespace(
            binding=np.array([1, 2, 3], dtype=np.uint32),
            masks=types.SimpleNamespace(set_posterior_law=None),
        )
        self.compiled_functions = None
        self.encoder = _FakeEncoder()
        self.host = types.SimpleNamespace(deferred_activation=None)
        self.state = {'carry_step': 0}
        self.fed = []
        self.fail_on_kind = fail_on_kind

    def _check_compiled_functions(self):
        return None

    def feed(self, lines):
        assert isinstance(lines, tuple)
        for line in lines:
            assert not line.startswith('|request|'), 'request must never enter adapter.feed'
            if line.startswith('|win|') or line == '|tie' or line.startswith('|tie|'):
                raise ValueError(f'wire refused kind={line.split("|")[1]} terminal entered fold')
            if self.fail_on_kind and line.startswith(f'|{self.fail_on_kind}|'):
                raise ValueError(f'wire refused kind={self.fail_on_kind}')
            if 'move: Destiny Bond' in line:
                self.host.deferred_activation = ('destinybond', line)
            elif line.startswith('|faint|') and self.host.deferred_activation is not None:
                self.host.deferred_activation = None
        self.fed.append(lines)
        self.state = {'carry_step': self.state['carry_step'] + len(lines), 'last_segment': lines}


class _FakeCapture:
    def __init__(self, catalog):
        self.catalog = catalog
        self.calls = 0
        self.captured = None


class LowerReferenceUnitTests(unittest.TestCase):
    def _make(self, owner_side=0, fail_on_kind=None):
        adapter = _FakeAdapter(owner_side, fail_on_kind=fail_on_kind)
        capture = _FakeCapture(adapter.catalog)
        adapter.compiled_functions = capture
        return LW.LowerReference(adapter, capture, append=lambda *a: None, owner_side=owner_side), adapter

    def test_flushes_at_every_request_not_collapsed(self):
        ref, adapter = self._make(0)
        r1, r2 = _req('p1', rqid=1), _req('p1', rqid=2)
        lines = ['|turn|1', _req_line(r1), '|-heal|p1a: Snorlax|100/100', _req_line(r2), '|turn|2']
        self.assertIsNone(ref.feed(lines))
        # Must flush 3 distinct public segments around the 2 requests (never collapsed into 1).
        self.assertEqual(adapter.fed, [('|turn|1',), ('|-heal|p1a: Snorlax|100/100',), ('|turn|2',)])
        self.assertEqual(ref.segments, [3])
        self.assertEqual(ref.total_segments, 3)
        self.assertEqual(len(adapter.encoder.parsed), 2)
        self.assertEqual(ref.request, r2)
        self.assertEqual(ref.request_line, _req_line(r2))
        ing = ref.row_ingest()
        S.check(S._READER['ingest'], ing, 'ingest')
        self.assertEqual(ing['lines'], 5)
        self.assertEqual(ing['requests'], 2)
        self.assertEqual(ing['request_positions'], [1, 3])
        self.assertEqual(ing['source'], 'captured_stream')

    def test_held_destiny_bond_refuses_before_request_even_when_faint_follows(self):
        # Old device_protocol_reference.py:104-125 stripped |request| and fed Destiny Bond + faint together;
        # LowerReference flushes at |request| and refuses the unclosed held transaction.
        ref, adapter = self._make(0)
        r1 = _req('p1', rqid=1)
        err = ref.feed(['|-activate|p1a: Gengar|move: Destiny Bond', _req_line(r1), '|faint|p1a: Gengar'])
        self.assertIsNotNone(err)
        self.assertIn('Destiny Bond', err['reason'])
        self.assertIn('request', err['reason'])
        self.assertTrue(ref.held_public_line)
        # Refusal is sticky: later feed and view return the same refusal.
        self.assertEqual(ref.feed(['|turn|2']), err)
        arr, v_err = ref.view()
        self.assertIsNone(arr)
        self.assertEqual(v_err, err)

    def test_held_destiny_bond_refuses_before_terminal(self):
        ref, _ = self._make(0)
        err = ref.feed(['|-activate|p1a: Gengar|move: Destiny Bond', '|win|p1'])
        self.assertIsNotNone(err)
        self.assertIn('Destiny Bond', err['reason'])
        self.assertIn('terminal', err['reason'])

    def test_held_destiny_bond_completed_by_faint_before_request_passes(self):
        ref, adapter = self._make(0)
        r1 = _req('p1', rqid=1)
        self.assertIsNone(ref.feed(['|-activate|p1a: Gengar|move: Destiny Bond', '|faint|p1a: Gengar', _req_line(r1)]))
        self.assertFalse(ref.held_public_line)
        self.assertEqual(adapter.fed, [('|-activate|p1a: Gengar|move: Destiny Bond', '|faint|p1a: Gengar')])

    def test_packet_and_owner_validation_refuses_stickily(self):
        # Wrong owner (p2 packet on p1 stream)
        ref, _ = self._make(0)
        err = ref.feed(['|turn|1', _req_line(_req('p2', rqid=1))])
        self.assertIsNotNone(err)
        self.assertEqual(err['kind'], 'request')
        self.assertIn('owning request identity', err['reason'])
        self.assertEqual(ref.feed(['|turn|2']), err)

        # Duplicate JSON key
        ref2, _ = self._make(0)
        err2 = ref2.feed(['|request|{"rqid":1,"rqid":2,"side":{"id":"p1","pokemon":[]}}'])
        self.assertIsNotNone(err2)
        self.assertEqual(err2['kind'], 'request')
        self.assertIn('duplicate request key', err2['reason'])

        # NaN in request
        ref3, _ = self._make(0)
        err3 = ref3.feed(['|request|{"rqid":NaN,"side":{"id":"p1","pokemon":[]}}'])
        self.assertIsNotNone(err3)
        self.assertEqual(err3['kind'], 'request')

        # Non-boolean wait
        ref4, _ = self._make(0)
        err4 = ref4.feed(['|request|{"wait":1,"side":{"id":"p1","pokemon":[]}}'])
        self.assertIsNotNone(err4)
        self.assertEqual(err4['kind'], 'request')

    def test_terminal_win_and_tie_outside_fold_and_final_carry_retained(self):
        ref, adapter = self._make(0)
        r1 = _req('p1', rqid=1)
        self.assertIsNone(ref.feed(['|turn|1', _req_line(r1)]))
        # Terminal chunk: public faint + |win|p1 + trailing bare pipe
        self.assertIsNone(ref.feed(['|faint|p2a: Qwilfish', '|win|p1', '|']))
        self.assertEqual(ref.terminal_line, '|win|p1')
        # |win|p1 was consumed outside adapter.feed; final carry retains the faint before |win|.
        self.assertEqual(adapter.fed, [('|turn|1',), ('|faint|p2a: Qwilfish',)])
        self.assertEqual(adapter.state['carry_step'], 2)
        self.assertEqual(adapter.state['last_segment'], ('|faint|p2a: Qwilfish',))
        # Encoding after terminal refuses.
        arr, verr = ref.view()
        self.assertIsNone(arr)
        self.assertIn('terminal', verr['reason'])

        # Tie + subsequent feed refuses
        ref_tie, adapter_tie = self._make(1)
        self.assertIsNone(ref_tie.feed(['|turn|1', '|tie']))
        self.assertEqual(ref_tie.terminal_line, '|tie')
        self.assertEqual(adapter_tie.fed, [('|turn|1',)])
        err_after = ref_tie.feed([])
        self.assertIsNotNone(err_after)
        self.assertIn('already terminal', err_after['reason'])

        # Non-pipe post-terminal line in same chunk refuses
        ref_bad, _ = self._make(0)
        err_post = ref_bad.feed(['|turn|1', '|win|p1', '|turn|2'])
        self.assertIsNotNone(err_post)
        self.assertIn('postterminal', err_post['reason'])

        # Malformed |tie|extra refuses
        ref_bad_tie, _ = self._make(0)
        err_tie = ref_bad_tie.feed(['|turn|1', '|tie|extra'])
        self.assertIsNotNone(err_tie)

    def test_catalog_binding_drift_refused(self):
        ref, adapter = self._make(0)
        adapter.catalog.binding[0] ^= 1
        err = ref.feed(['|turn|1'])
        self.assertIsNotNone(err)
        self.assertIn('drift', err['reason'])


class LedgerAndReconciliationTests(unittest.TestCase):
    def test_row_ingest_matches_frozen_a2_schema(self):
        led = LW.OwnerIngestLedger(0)
        r1 = _req('p1', rqid=1)
        led.record(['|start', '|turn|1', _req_line(r1)])
        ing = LW.row_ingest(led)
        S.check(S._READER['ingest'], ing, 'ingest')
        self.assertEqual(set(ing), {'prefix_sha256', 'lines', 'requests', 'request_positions', 'source'})
        self.assertEqual(ing['lines'], 3)
        self.assertEqual(ing['requests'], 1)
        self.assertEqual(ing['request_positions'], [2])
        self.assertEqual(ing['source'], 'captured_stream')
        # Invalid source must fail frozen schema check.
        bad = dict(ing, source='log_projection')
        with self.assertRaises(S.SchemaError) as ctx:
            S.check(S._READER['ingest'], bad, 'ingest')
        self.assertEqual(ctx.exception.code, 'ENUM')

    def test_negative_repeated_identical_request_second_occurrence_skipped_fails(self):
        """Required negative: a repeated identical request whose second occurrence is skipped MUST FAIL,
        even though the last-request digest is identical."""
        r_same = _req('p1', rqid=1)
        r_line = _req_line(r_same)
        r_p2 = _req('p2', rqid=1, wait=True)
        r_p2_line = _req_line(r_p2)

        # Projected captured stream: boundary 0 has r_same; boundary 1 has public event + IDENTICAL r_same.
        cap = [LW.OwnerIngestLedger(0), LW.OwnerIngestLedger(1)]
        w_ok = [LW.OwnerIngestLedger(0), LW.OwnerIngestLedger(1)]
        p_buggy = [LW.OwnerIngestLedger(0), LW.OwnerIngestLedger(1)]

        # Boundary 0: both W and P ingest normally.
        b0_p1 = ['|start', '|turn|1', r_line]
        b0_p2 = ['|start', '|turn|1', r_p2_line]
        for target in (cap, w_ok, p_buggy):
            target[0].record(b0_p1)
            target[1].record(b0_p2)
        rec0 = LW.ledger_record(
            cap, [r_same, r_p2], request_source='side.activeRequest',
            reader_ingests={'W': w_ok, 'P': p_buggy},
        )
        self.assertTrue(rec0['ok'], rec0)

        # Boundary 1: public event + IDENTICAL request line r_line again.
        b1_p1 = ['|-heal|p1a: Snorlax|100/100', r_line]
        b1_p2 = ['|-heal|p1a: Snorlax|100/100', r_p2_line]
        cap[0].record(b1_p1); cap[1].record(b1_p2)
        w_ok[0].record(b1_p1); w_ok[1].record(b1_p2)
        # Buggy reader (old P duplicate suppression: `if line != self.request_line:`) SKIPS the second r_line!
        p_buggy[0].record(['|-heal|p1a: Snorlax|100/100'])
        p_buggy[1].record(b1_p2)

        # Verify the last-request digest IS unchanged on p_buggy[0] vs cap[0]!
        self.assertEqual(p_buggy[0].request_sha256s[-1], cap[0].request_sha256s[-1])
        self.assertEqual(p_buggy[0].request_sha256s[-1], hashlib.sha256(r_line.encode()).hexdigest())

        # Yet reconciliation MUST FAIL with exact ingest mismatch codes!
        rec1 = LW.ledger_record(
            cap, [r_same, r_p2], request_source='side.activeRequest',
            reader_ingests={'W': w_ok, 'P': p_buggy},
        )
        self.assertFalse(rec1['ok'])
        p0_codes = set(rec1['seats'][0]['readers']['P']['codes'])
        self.assertIn('INGEST_REQUEST_COUNT_MISMATCH', p0_codes)
        self.assertIn('INGEST_REQUEST_POSITIONS_MISMATCH', p0_codes)
        self.assertIn('INGEST_LINE_COUNT_MISMATCH', p0_codes)
        self.assertIn('INGEST_PREFIX_MISMATCH', p0_codes)
        # W (which ingested both occurrences) passes!
        self.assertTrue(rec1['seats'][0]['readers']['W']['ok'])
        self.assertEqual(w_ok[0].row_ingest()['requests'], 2)
        self.assertEqual(w_ok[0].row_ingest()['request_positions'], [2, 4])

    def test_negative_unreconciled_corrected_choice_refuses(self):
        """Required negative: a corrected choice that isn't reconciled MUST refuse."""
        r_corr = _req('p1', rqid=2, update=True)
        r_final = _req('p1', rqid=3)
        r_p2 = _req('p2', rqid=3)
        err_line = "|error|[Unavailable choice] Can't switch: The active Pok\u00e9mon is trapped"

        cap = [LW.OwnerIngestLedger(0), LW.OwnerIngestLedger(1)]
        cap[0].record([err_line, _req_line(r_corr), '|turn|2', _req_line(r_final)])
        cap[1].record(['|turn|2', _req_line(r_p2)])

        # 1. No choice_events -> MUST REFUSE.
        rec_unrec = LW.ledger_record(cap, [r_final, r_p2], request_source='side.activeRequest')
        self.assertFalse(rec_unrec['ok'])
        self.assertEqual(rec_unrec['seats'][0]['correction_status'], 'refused')
        self.assertIn('UNRECONCILED_CORRECTION', rec_unrec['seats'][0]['codes'])

        # 2. Wrong choice_events counts -> MUST REFUSE.
        rec_bad = LW.ledger_record(
            cap, [r_final, r_p2], request_source='side.activeRequest',
            choice_events=[dict(submitted=1, rejected=0, corrected=1), None],
        )
        self.assertFalse(rec_bad['ok'])
        self.assertIn('UNRECONCILED_CORRECTION', rec_bad['seats'][0]['codes'])

        # 3. Explicitly reconciled choice_events -> PASSES (when allow_corrections=True).
        rec_ok = LW.ledger_record(
            cap, [r_final, r_p2], request_source='side.activeRequest',
            choice_events=[dict(submitted=2, rejected=1, corrected=1), None],
        )
        self.assertTrue(rec_ok['ok'], rec_ok)
        self.assertEqual(rec_ok['seats'][0]['correction_status'], 'reconciled')
        self.assertEqual(len(rec_ok['seats'][0]['superseded_requests']), 1)

        # 4. When route disallows corrections -> REFUSES with UNSUPPORTED_CORRECTION.
        rec_disallowed = LW.ledger_record(
            cap, [r_final, r_p2], request_source='side.activeRequest',
            choice_events=[dict(submitted=2, rejected=1, corrected=1), None],
            allow_corrections=False,
        )
        self.assertFalse(rec_disallowed['ok'])
        self.assertIn('UNSUPPORTED_CORRECTION', rec_disallowed['seats'][0]['codes'])

        # 5. Silently merged two ordinary requests in one chunk (no correction recorded) -> MUST REFUSE.
        cap_merge = [LW.OwnerIngestLedger(0), LW.OwnerIngestLedger(1)]
        cap_merge[0].record([_req_line(_req('p1', rqid=1)), '|turn|2', _req_line(_req('p1', rqid=2))])
        cap_merge[1].record(['|turn|2', _req_line(_req('p2', rqid=2))])
        rec_merge = LW.ledger_record(cap_merge, [_req('p1', rqid=2), _req('p2', rqid=2)], request_source='side.activeRequest')
        self.assertFalse(rec_merge['ok'])
        self.assertIn('UNRECONCILED_SUPERSEDED_REQUEST', rec_merge['seats'][0]['codes'])
        self.assertIn('UNRECONCILED_CORRECTION', rec_merge['seats'][0]['codes'])

    def test_absent_absent_explicit_and_stale_last_request_reuse_forbidden(self):
        r1 = _req('p1', rqid=1)
        r2 = _req('p2', rqid=1)
        cap = [LW.OwnerIngestLedger(0), LW.OwnerIngestLedger(1)]
        cap[0].record(['|turn|1', _req_line(r1)])
        cap[1].record(['|turn|1', _req_line(r2)])
        self.assertTrue(LW.ledger_record(cap, [r1, r2], request_source='side.activeRequest')['ok'])

        # Terminal boundary: no request in chunk AND no simulator boundary request -> explicit absent_absent.
        cap[0].record(['|win|p1'])
        cap[1].record(['|win|p1'])
        rec_term = LW.ledger_record(cap, [None, None], request_source='side.activeRequest')
        self.assertTrue(rec_term['ok'], rec_term)
        for s in (0, 1):
            self.assertEqual(rec_term['seats'][s]['status'], 'absent_absent')
            self.assertIsNone(rec_term['seats'][s]['request_position'])
            self.assertIsNone(rec_term['seats'][s]['request_sha256'])

        # Stale last-request reuse forbidden: chunk has NO request, but simulator has r1 (same as boundary 0).
        rec_stale = LW.ledger_record(cap, [r1, None], request_source='side.activeRequest')
        self.assertFalse(rec_stale['ok'])
        self.assertEqual(rec_stale['seats'][0]['status'], 'absent_present')
        self.assertIn('REQUEST_OWNERSHIP_DIFF', rec_stale['seats'][0]['codes'])

    def test_waiting_seat_mismatch_and_non_independent_source_refused(self):
        r1 = _req('p1', rqid=2)
        r2_wait = _req('p2', rqid=2, wait=True)
        r2_other = _req('p2', rqid=99, wait=True)
        cap = [LW.OwnerIngestLedger(0), LW.OwnerIngestLedger(1)]
        cap[0].record(['|turn|2', _req_line(r1)])
        cap[1].record(['|turn|2', _req_line(r2_wait)])

        # Waiting seat content mismatch must fail.
        rec_wait = LW.ledger_record(cap, [r1, r2_other], request_source='side.activeRequest')
        self.assertFalse(rec_wait['ok'])
        self.assertEqual(rec_wait['seats'][1]['status'], 'content_diff')
        self.assertIn('REQUEST_CONTENT_DIFF', rec_wait['seats'][1]['codes'])

        # Non-independent request source (stream-cache fallback) must refuse.
        rec_src = LW.ledger_record(cap, [r1, r2_wait], request_source='stream_cache')
        self.assertFalse(rec_src['ok'])
        self.assertIn('REQUEST_SOURCE_NOT_INDEPENDENT', rec_src['codes'])


def _showdown_root():
    for key in ('POKEZERO_ENGINE_SHOWDOWN_ROOT', 'POKEZERO_SHOWDOWN_ROOT', 'SHOWDOWN_ROOT'):
        val = os.environ.get(key)
        if val and Path(val).is_dir():
            return val
    return None


def _node_binary():
    return os.environ.get('NODE_BINARY') or shutil.which('node')


def _simple_trapped_scenario():
    """Minimal Gen 3 Arena Trap scenario where p1 is maybeTrapped and switching triggers a real
    Showdown choice rejection (|error| + |request|{update:true})."""
    snorlax = {'species': 'Snorlax', 'level': 71, 'ability': 'Immunity', 'item': 'Leftovers',
               'moves': ['bodyslam', 'earthquake', 'curse', 'rest'], 'gender': 'M'}
    swampert = {'species': 'Swampert', 'level': 78, 'ability': 'Torrent', 'item': 'Leftovers',
                'moves': ['earthquake', 'surf', 'icebeam', 'protect'], 'gender': 'M'}
    dugtrio = {'species': 'Dugtrio', 'level': 80, 'ability': 'Arena Trap', 'item': 'Choice Band',
               'moves': ['earthquake', 'rockslide', 'aerialace', 'hiddenpowerbug'], 'gender': 'M'}
    filler1 = [
        {'species': sp, 'level': 80, 'ability': ab, 'item': 'Leftovers', 'moves': ['tackle'], 'gender': 'M'}
        for sp, ab in [('Zapdos', 'Pressure'), ('Gengar', 'Levitate'), ('Starmie', 'Natural Cure'), ('Skarmory', 'Keen Eye')]
    ]
    filler2 = [
        {'species': sp, 'level': 80, 'ability': ab, 'item': 'Leftovers', 'moves': ['tackle'], 'gender': 'M'}
        for sp, ab in [('Blissey', 'Natural Cure'), ('Milotic', 'Marvel Scale'), ('Metagross', 'Clear Body'), ('Salamence', 'Intimidate')]
    ]
    return {
        'schema': 'pokezero.effect_probe.scenario.v1',
        'move': 'a2_hbeta_trap_correction',
        'format': 'gen3customgame@@@sleepclausemod',
        'seed': [1, 2, 3, 4],
        'teams': [[snorlax, swampert] + filler1, [dugtrio, copy.deepcopy(swampert)] + filler2],
        'script': [['move 1', 'move 1']],
        'axes': [],
    }


@unittest.skipUnless(_showdown_root() and _node_binary(), 'Showdown root and node required')
class EffectProbeA2StreamCaptureTests(unittest.TestCase):
    def setUp(self):
        self.root = _showdown_root()
        self.node = _node_binary()

    def test_initial_request_captured_before_setplayer_and_per_seat_split(self):
        from gpu_engine import effect_probe as EP

        sc = _simple_trapped_scenario()
        sd = EP.Showdown(self.node, self.root)
        try:
            prep = sd.ask(cmd='prepare', teams=sc['teams'])
            started = sd.ask(
                cmd='start', format=sc['format'], seed=sc['seed'], cases=1,
                sets=prep['sets'], initial_ties=[0], device=True, a2=True,
            )
            self.assertEqual(started['request_source'], 'side.activeRequest')
            self.assertIn('streams', started)
            p1_stream, p2_stream = started['streams'][0]
            # Initial |request| captured on BOTH seats before setPlayer completed.
            p1_reqs = [x for x in p1_stream if x.startswith('|request|')]
            p2_reqs = [x for x in p2_stream if x.startswith('|request|')]
            self.assertEqual(len(p1_reqs), 1)
            self.assertEqual(len(p2_reqs), 1)
            # Log projection check matches captured non-request lines exactly.
            self.assertEqual([x for x in p1_stream if not x.startswith('|request|')], started['channels'][0][0])
            self.assertEqual([x for x in p2_stream if not x.startswith('|request|')], started['channels'][0][1])
            # Reconciles cleanly against independent side.activeRequest.
            ledgers = [LW.OwnerIngestLedger(0), LW.OwnerIngestLedger(1)]
            ledgers[0].record(p1_stream)
            ledgers[1].record(p2_stream)
            rec = LW.ledger_record(ledgers, started['requests'][0], request_source=started['request_source'])
            self.assertTrue(rec['ok'], rec)
            self.assertEqual(rec['seats'][0]['status'], 'matched')
            self.assertEqual(rec['seats'][1]['status'], 'matched')
            # Finalize drain is idempotent when already drained.
            fin = sd.ask(cmd='finalize')
            self.assertEqual(fin['streams'][0], [[], []])
        finally:
            sd.close()

    def test_battle_instance_scoped_callbacks_and_cursors(self):
        from gpu_engine import effect_probe as EP

        sc = _simple_trapped_scenario()
        sd = EP.Showdown(self.node, self.root)
        try:
            prep = sd.ask(cmd='prepare', teams=sc['teams'])
            started = sd.ask(
                cmd='start', format=sc['format'], seed=sc['seed'], cases=2,
                sets=prep['sets'], initial_ties=[0, 1], device=True, a2=True,
            )
            self.assertEqual(len(started['streams']), 2)
            for idx in (0, 1):
                for s in (0, 1):
                    self.assertTrue(any(x.startswith('|request|') for x in started['streams'][idx][s]))
            tape0 = dict(schema=EP.TAPE_SCHEMA, nonce='iso:0:0', **copy.deepcopy(EP.DEFAULT_TAPE),
                         entry_ties=[0, 0], resuming=False)
            tape1 = dict(schema=EP.TAPE_SCHEMA, nonce='iso:1:0', **copy.deepcopy(EP.DEFAULT_TAPE),
                         entry_ties=[0, 0], resuming=False)
            # Step ONLY battle 0; battle 1's buffer/cursor must remain untouched until stepped.
            r0 = sd.ask(cmd='step', tapes=[tape0, tape1], choices=[['move 1', 'move 1'], ['move 1', 'move 1']],
                        live=[True, False])['results']
            self.assertIsNotNone(r0[0])
            self.assertIsNone(r0[0]['error'], r0[0]['error'])
            self.assertIsNone(r0[1])
            self.assertTrue(any('|turn|2' == x for x in r0[0]['streams'][0]))
            r1 = sd.ask(cmd='step', tapes=[tape0, tape1], choices=[['move 1', 'move 1'], ['move 1', 'move 1']],
                        live=[False, True])['results']
            self.assertIsNone(r1[0])
            self.assertIsNotNone(r1[1])
            self.assertIsNone(r1[1]['error'], r1[1]['error'])
            self.assertTrue(any('|turn|2' == x for x in r1[1]['streams'][0]))
            self.assertEqual(
                [x for x in r1[1]['streams'][0] if not x.startswith('|request|')],
                r1[1]['channels'][0],
            )
        finally:
            sd.close()

    def test_real_showdown_trapped_choice_correction_and_unreconciled_refusal(self):
        from gpu_engine import effect_probe as EP

        sc = _simple_trapped_scenario()
        sd = EP.Showdown(self.node, self.root)
        try:
            prep = sd.ask(cmd='prepare', teams=sc['teams'])
            started = sd.ask(
                cmd='start', format=sc['format'], seed=sc['seed'], cases=1,
                sets=prep['sets'], initial_ties=[0], device=True, a2=True,
            )
            ledgers = [LW.OwnerIngestLedger(0), LW.OwnerIngestLedger(1)]
            ledgers[0].record(started['streams'][0][0])
            ledgers[1].record(started['streams'][0][1])

            # Submit trapped switch on p1 -> Showdown emits |error| + |request|{update:true} via sideupdate.
            rej = sd.ask(cmd='choose', case=0, side=0, choice='switch 2')
            self.assertFalse(rej['accepted'])
            p1_corr_lines, p2_corr_lines = rej['streams']
            self.assertTrue(any(x.startswith('|error|') and 'trapped' in x for x in p1_corr_lines), p1_corr_lines)
            self.assertTrue(any(x.startswith('|request|') and '"update":true' in x for x in p1_corr_lines), p1_corr_lines)
            self.assertEqual(p2_corr_lines, [])

            ledgers[0].record(p1_corr_lines)
            ledgers[1].record(p2_corr_lines)
            # Unreconciled correction MUST REFUSE!
            rec_unrec = LW.ledger_record(
                ledgers, [rej['requests'][0], None], request_source=rej['request_source'],
            )
            self.assertFalse(rec_unrec['ok'])
            self.assertIn('UNRECONCILED_CORRECTION', rec_unrec['seats'][0]['codes'])

            # Explicitly reconciled correction PASSES!
            rec_ok = LW.ledger_record(
                ledgers, [rej['requests'][0], None], request_source=rej['request_source'],
                choice_events=[dict(submitted=1, rejected=1, corrected=1), None],
            )
            self.assertTrue(rec_ok['ok'], rec_ok)
            self.assertEqual(rec_ok['seats'][0]['correction_status'], 'reconciled')

            # Submit corrected choice for p1 and ordinary choice for p2 -> turn resolves and drains cleanly.
            tape = dict(schema=EP.TAPE_SCHEMA, nonce='corr:1', **copy.deepcopy(EP.DEFAULT_TAPE),
                        entry_ties=[0, 0], resuming=False)
            c1 = sd.ask(cmd='choose', case=0, side=0, choice='move 1', tape=tape)
            self.assertTrue(c1['accepted'])
            c2 = sd.ask(cmd='choose', case=0, side=1, choice='move 1', tape=tape)
            self.assertTrue(c2['accepted'])
            for s in (0, 1):
                ledgers[s].record(c2['streams'][s])
            rec_next = LW.ledger_record(ledgers, c2['requests'], request_source=c2['request_source'])
            self.assertTrue(rec_next['ok'], rec_next)
        finally:
            sd.close()

    def test_on_off_equality_and_real_lower_w_on_witnesses(self):
        witness_dir = os.environ.get('A2_LEGAL_WITNESS_DIR')
        if witness_dir and Path(witness_dir).is_dir():
            paths = sorted(Path(witness_dir).glob('a2_*.json'))
        else:
            paths = sorted((ROOT / 'gpu_engine' / 'effect_probes').glob('*.json'))[:5]
        self.assertTrue(paths, 'no witness scenarios found')
        limit = int(os.environ.get('A2_ON_OFF_LIMIT', '10'))
        selected = paths if limit <= 0 else paths[:limit]
        report = LW.verify_witness_capture_on_off(self.root, self.node, selected)
        print(json.dumps(dict(on_off_check=report), sort_keys=True), flush=True)
        self.assertTrue(report['ok'], report)
        self.assertGreater(report['boundaries'], 0)


@unittest.skipUnless(
    _showdown_root() and _node_binary() and os.environ.get('A2_RUN_REAL_JAX') == '1',
    'Set A2_RUN_REAL_JAX=1 in a cluster pod with Showdown root and node',
)
class RealJaxLowerWAndPTests(unittest.TestCase):
    """End-to-end real JAX + real Showdown + real P verification of LowerReference vs BackendReference
    and CapturedPythonOwner over captured a2 witness streams (including Destiny Bond and terminal)."""

    def test_lower_w_matches_backend_w_and_p_reconciles_on_real_witnesses(self):
        from collections import Counter
        from dataclasses import replace
        import jax

        jax.config.update('jax_enable_x64', False)
        jax.config.update('jax_default_matmul_precision', 'highest')

        from gpu_engine import (
            a2_digest,
            a2_python_view,
            a2_records,
            device_protocol_reference,
            device_set_posterior,
            effect_probe as EP,
            observation_parity_gate as G,
            public_belief,
            v4_encoder,
            v5_observation,
        )
        from pokezero import live_protocol_actor as live, set_source as SS
        from pokezero.dex import load_showdown_dex
        from pokezero.local_showdown import DeclaredSourceConfig
        from pokezero.observation import ObservationFeatureMasks
        from pokezero.showdown import V4_REPLAY_OBSERVATION_SPEC
        from pokezero.v5_contract import LabelVocabulary
        from pokezero.v5_model import V5ModelConfig
        from pokezero.v5_phasec import category_binding

        root = _showdown_root()
        node = _node_binary()
        pin = 'sets-24c80eef'
        rev = '24c80eefdadc02bbcac1d3a3e69c9f89dad244f7'
        dex = load_showdown_dex(root)
        declared_tables = SS.load(pin, set_source_root=root, mechanics_root=root, dex=dex)
        real_source = declared_tables.world.source
        device_set_posterior.register_source(real_source)
        vocabulary = declared_tables.category_vocabulary
        base_contract = live.ActorContract.for_set_source(pin, rev)
        contract = replace(base_contract, self_moves=True, set_posterior_law=3)
        catalog = v4_encoder.compile_encoder(
            public_belief.compile_source(real_source),
            dex,
            vocabulary,
            checkpoint_sha256=contract.checkpoint_sha256,
            feature_masks=contract.encoder_masks(),
            simulator_revision=rev,
        )
        v4_encoder.check_catalog(catalog)
        labels_vocab = LabelVocabulary.from_public_source(
            real_source,
            move_ids=tuple(catalog.moves.names[1:]),
            expected_source_hash=real_source.metadata.source_hash,
        )
        model_config = V5ModelConfig(
            category_vocab_size=vocabulary.size,
            category_vocabulary_sha256=category_binding(vocabulary),
            label_vocabulary=labels_vocab,
        )
        pub_adapter = v5_observation.compile_adapter(catalog, model_config=model_config, law_prior=None)
        # Contract-free factory for LowerReference vs production-contract factory for BackendReference.
        factory_lower = device_protocol_reference.Factory(catalog, pub_adapter, law_prior=None, contract=None)
        factory_backend = device_protocol_reference.Factory(catalog, pub_adapter, law_prior=None, contract=contract)

        masks_dict = dict(catalog.masks.__dict__)
        masks_dict['opponent_tendency_stats_block'] = masks_dict.pop('stats_block')
        p_cfg = DeclaredSourceConfig(
            showdown_root=root,
            node_binary=node,
            observation_spec=V4_REPLAY_OBSERVATION_SPEC,
            feature_masks=ObservationFeatureMasks(**masks_dict),
            category_vocab=catalog.vocabulary,
            set_belief_source=True,
            set_source=pin,
            set_source_tables=declared_tables,
        )

        witness_dir = Path(os.environ.get('A2_LEGAL_WITNESS_DIR', str(ROOT / 'gpu_engine' / 'effect_probes')))
        preferred = [
            'a2_rb_res_destinybond.json',
            'a2_rb_cc_terminal.json',
            'a2_rb_pp_struggle_drain.json',
            'a2_rb_item_knockoff_strip_dragin.json',
            'a2_legal_y_lock.json',
            'a2_rb_g2b_own_trace_then_foe_transform.json',
        ]
        chosen = [witness_dir / name for name in preferred if (witness_dir / name).is_file()]
        if not chosen:
            chosen = sorted(witness_dir.glob('*.json'))[:3]
        self.assertTrue(chosen, 'no witness scenarios found for real JAX test')

        sd = EP.Showdown(node, root)
        stream_counter = 0
        total_views = 0
        total_terminals = 0
        destiny_bond_seen = False
        try:
            for path in chosen:
                scenario = EP.load_scenario(path)
                case = EP.enumerate_cases(scenario)[0]
                run = LW._run_witness_probe(sd, scenario, case, a2=True, capture=True)
                unit = f"{scenario['move']}/{case['case_id']}"

                w_lower, w_back, p_cap, cap_ledgers = [], [], [], []
                for seat in (0, 1):
                    stream_counter += 1
                    bid = f'{unit}/p{seat + 1}'
                    w_lower.append(LW.lower_game(factory_lower, owner_side=seat, stream_id=stream_counter, battle_id=bid))
                    w_back.append(factory_backend.backend_game(owner_side=seat, stream_id=stream_counter, battle_id=bid))
                    p_owner = a2_python_view.PythonOwner(contract, seat, unit, python_config=p_cfg)
                    p_cap.append(LW.CapturedPythonOwner(p_owner))
                    cap_ledgers.append(LW.OwnerIngestLedger(seat))

                removed = Counter()
                boundaries = [
                    (0, run['started']['streams'][0], run['started']['requests'][0], run['started']['request_source'])
                ] + [
                    (idx, st['streams'], st['requests'], st['request_source'])
                    for idx, st in enumerate(run['steps'], 1)
                ]
                for step_idx, streams, requests, req_src in boundaries:
                    for seat in (0, 1):
                        proj = G.project_channel(list(streams[seat]), removed)
                        if any('move: Destiny Bond' in x for x in proj):
                            destiny_bond_seen = True
                        cap_ledgers[seat].record(proj)
                        rl = w_lower[seat].feed(proj)
                        rb = w_back[seat].feed(proj)
                        self.assertEqual(rl, rb, f'{unit} step {step_idx} seat {seat} feed refusal mismatch')
                        self.assertIsNone(rl, f'{unit} step {step_idx} seat {seat} unexpected W refusal: {rl}')
                        p_cap[seat].feed(proj, step=step_idx)
                        # Carry byte-identity after every boundary (including retained post-terminal carry!).
                        self.assertEqual(
                            a2_digest.tree_digest(w_lower[seat].adapter.state),
                            a2_digest.tree_digest(w_back[seat].adapter.state),
                            f'{unit} step {step_idx} seat {seat} carry mismatch',
                        )
                        self.assertEqual(w_lower[seat].terminal_line, w_back[seat].terminal_line)
                        if w_lower[seat].terminal_line is not None:
                            total_terminals += 1
                            carry_before = a2_digest.tree_digest(w_lower[seat].adapter.state)
                            tv, te = w_lower[seat].view()
                            self.assertIsNone(tv)
                            self.assertIn('terminal', te['reason'])
                            self.assertEqual(carry_before, a2_digest.tree_digest(w_lower[seat].adapter.state))
                        if a2_records.sim_seat(requests[seat])[0]:
                            vl, el = w_lower[seat].view()
                            vb, eb = w_back[seat].view()
                            self.assertIsNone(el, f'{unit} step {step_idx} seat {seat} lower view error: {el}')
                            self.assertEqual(el, eb)
                            for field in S.VIEW_FIELDS + ('admitted',):
                                self.assertEqual(
                                    np.asarray(vl[field]).tobytes(),
                                    np.asarray(vb[field]).tobytes(),
                                    f'{unit} step {step_idx} seat {seat} view field {field} differs',
                                )
                            vp = p_cap[seat].view(step=step_idx)
                            self.assertTrue(vp['admitted'])
                            total_views += 1
                        # Exact schema check on both W and P row_ingest().
                        S.check(S._READER['ingest'], LW.row_ingest(w_lower[seat]), 'W.ingest')
                        S.check(S._READER['ingest'], LW.row_ingest(p_cap[seat]), 'P.ingest')

                    rec = LW.ledger_record(
                        cap_ledgers,
                        requests,
                        request_source=req_src,
                        reader_ingests={'W': w_lower, 'P': p_cap},
                    )
                    self.assertTrue(rec['ok'], f'{unit} step {step_idx} reconcile failed: {rec}')

                for p_owner in p_cap:
                    p_owner.close()

            print(json.dumps(dict(
                real_jax_lower_w=dict(
                    witnesses=[p.name for p in chosen],
                    total_views=total_views,
                    total_terminals=total_terminals,
                    destiny_bond_seen=destiny_bond_seen,
                )
            ), sort_keys=True), flush=True)
            self.assertGreater(total_views, 0)
            self.assertGreater(total_terminals, 0, 'expected at least one terminal boundary with |win|/|tie|')
            if (witness_dir / 'a2_rb_res_destinybond.json').is_file():
                self.assertTrue(destiny_bond_seen, 'expected Destiny Bond activation in witness stream')
        finally:
            sd.close()


if __name__ == '__main__':
    unittest.main()
