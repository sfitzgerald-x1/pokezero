"""Unit tests for the fainted-slot ability exclusion wrapper (gpu_engine/effect_probe_faint_ability.py)."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from gpu_engine import effect_probe as probe
from gpu_engine import effect_probe_faint_ability as wrapper


class _FakeHP:
    def __init__(self, values):
        self._values = values

    def __getitem__(self, key):
        return self._values[key]


class FaintAbilityExclusionTests(unittest.TestCase):
    def _stub_reviewed(self, fields):
        def _reviewed(view, mon, vocab, side, slot):
            return dict(fields)
        return _reviewed

    def test_excludes_only_ability_when_both_sides_are_fainted(self):
        base = {'ability': ('trace', 'pressure'), 'transformed': (False, False), 'types': (('psychic',), ('psychic',))}
        # Both fainted, differing ability -> excluded and counted as differing; other Transform fields stay.
        counts = {'excluded_cells': 0, 'excluded_differing': 0}
        out = wrapper.transform_fields({'hp': _FakeHP({(0, 1): 0})}, {'fainted': True}, None, 0, 1,
                                       _reviewed=self._stub_reviewed(base), counts=counts)
        self.assertNotIn('ability', out)
        self.assertEqual(set(out), {'transformed', 'types'})
        self.assertEqual(counts, {'excluded_cells': 1, 'excluded_differing': 1})

        # Both fainted, matching ability -> excluded, differing stays 1.
        same = dict(base, ability=('trace', 'trace'))
        out = wrapper.transform_fields({'hp': _FakeHP({(0, 1): 0})}, {'fainted': True}, None, 0, 1,
                                       _reviewed=self._stub_reviewed(same), counts=counts)
        self.assertNotIn('ability', out)
        self.assertEqual(counts, {'excluded_cells': 2, 'excluded_differing': 1})

        # Alive, or fainted on only one side -> ability is NOT excluded.
        for hp, sim_fainted in ((10, False), (10, True), (0, False)):
            before = dict(counts)
            out = wrapper.transform_fields({'hp': _FakeHP({(0, 1): hp})}, {'fainted': sim_fainted}, None, 0, 1,
                                           _reviewed=self._stub_reviewed(base), counts=counts)
            self.assertIn('ability', out)
            self.assertEqual(counts, before)

    def test_existing_out_refusal_never_overwrites_receipt_and_restores_hook(self):
        original = probe.transform_fields
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / 'existing'
            out.mkdir()
            receipt = out / wrapper.RECEIPT
            sentinel = json.dumps({'excluded_cells': 4, 'excluded_differing': 1, 'sentinel': 'keep'}) + '\n'
            receipt.write_text(sentinel)
            with self.assertRaises(FileExistsError):
                wrapper.main(['--out', str(out), '--team-pool', 'unused', '--expected-pool-sha', '0' * 64,
                              '--showdown-root', 'unused', 'unused.json'])
            self.assertEqual(receipt.read_text(), sentinel)
            self.assertIs(probe.transform_fields, original)
            # Argument failure before probe.main reaches out.exists() also leaves the receipt intact.
            with self.assertRaises(SystemExit):
                wrapper.main(['--out', str(out)])
            self.assertEqual(receipt.read_text(), sentinel)
            self.assertIs(probe.transform_fields, original)

    def test_refuses_to_overwrite_existing_receipt_even_if_probe_returns(self):
        original = probe.transform_fields
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / 'existing'
            out.mkdir()
            receipt = out / wrapper.RECEIPT
            sentinel = '{"keep": true}\n'
            receipt.write_text(sentinel)
            with mock.patch.object(probe, 'main', return_value=0):
                with self.assertRaises(FileExistsError):
                    wrapper.main(['--out', str(out)])
            self.assertEqual(receipt.read_text(), sentinel)
            self.assertIs(probe.transform_fields, original)

    def test_failed_run_creates_no_out_dir_and_restores_hook(self):
        original = probe.transform_fields
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / 'never-created'
            with mock.patch.object(probe, 'main', side_effect=RuntimeError('boom')):
                with self.assertRaises(RuntimeError):
                    wrapper.main(['--out', str(out)])
            self.assertFalse(out.exists())
            self.assertIs(probe.transform_fields, original)

    def test_counters_reset_and_hook_restored_across_invocations(self):
        original = probe.transform_fields
        calls = []

        def fake_main(argv):
            out = wrapper._out_dir(argv)
            out.mkdir(parents=True)
            # Invoke the installed wrapper directly with a stubbed inner transform_fields.
            n = 3 if out.name == 'first' else 1
            for i in range(n):
                probe.transform_fields(
                    {'hp': _FakeHP({(0, 0): 0})}, {'fainted': True}, None, 0, 0)
            calls.append(out.name)
            return 0

        stub = self._stub_reviewed({'ability': ('trace', 'pressure'), 'transformed': (False, False)})
        with tempfile.TemporaryDirectory() as tmp:
            first, second = Path(tmp) / 'first', Path(tmp) / 'second'
            with mock.patch.object(probe, 'transform_fields', stub), mock.patch.object(probe, 'main', fake_main):
                self.assertEqual(wrapper.main(['--out', str(first)]), 0)
                self.assertIs(probe.transform_fields, stub)
                self.assertEqual(wrapper.main(['--out=' + str(second)]), 0)
                self.assertIs(probe.transform_fields, stub)
            self.assertEqual(calls, ['first', 'second'])
            r1 = json.loads((first / wrapper.RECEIPT).read_text())
            r2 = json.loads((second / wrapper.RECEIPT).read_text())
            self.assertEqual((r1['excluded_cells'], r1['excluded_differing']), (3, 3))
            self.assertEqual((r2['excluded_cells'], r2['excluded_differing']), (1, 1))
        self.assertIs(probe.transform_fields, original)


if __name__ == '__main__':
    unittest.main()
