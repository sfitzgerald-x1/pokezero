"""Kernel witnesses for two engine-step rules of part 3 (KERNEL_WITNESSES in tests/replay_rule_enrolment.py).

pursuit_faint_order: the engine step against the December simulator on the directed Pursuit + Destiny Bond probe
(the opponent's last Pokemon falls while ours switches out). The probe's expectation is the simulator's own record:
every case's engine state equals the simulator's snapshot at every step (expect exact). Nothing here re-derives the
order; the probe file is pinned by sha256 so a changed probe is a reviewed change.

grudge_source: a census-absence witness. Over the whole December set census, zero-weight rows included, no set can
carry Grudge, so no Grudge source can be reached and the rule has no reachable input to witness. The census is run
live against the verified December checkout and bound to the committed census record; a set list that reaches Grudge
fails here and is refused by name in the source guard.

Both run where the December checkout and Node are present (the held runner); a missing checkout fails, never skips.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
DECEMBER = '24c80eefdadc02bbcac1d3a3e69c9f89dad244f7'
NODE = os.environ.get('A_NODE') or shutil.which('node')

PURSUIT_PROBE = ROOT / 'gpu_engine/effect_probes/pin_n12_pursuit_dbond_lastmon_no_spikes.json'
PURSUIT_PROBE_SHA256 = '05c7f65abd944d6a45e146fae55a7ee123f4b5ddcfe6ed989f5568cbfc797dce'

GRUDGE_CENSUS = ROOT / 'gpu_engine/pin_gate_scenarios/grudge_census_24c80eef.json'
GRUDGE_CENSUS_RECEIPT = ROOT / 'gpu_engine/pin_gate_scenarios/grudge_census_24c80eef.receipt.json'
GRUDGE_CENSUS_SHA256 = 'b4aad96345e47d86a232db36445b3b16c20cfa10d5e75a6c60c28e72010ae78c'
# The source guard's refusal by name when a set list reaches a Grudge source (its GRUDGE_SOURCE absence closure reopens
# on any row carrying grudge, whatever its weight, or on a random caller): gpu_engine/a2_source_guard_branches.py
# ABSENT_EFFECTS['GRUDGE_SOURCE'], tested there (test_gpu_engine_a2_source_guard_v3.GrudgeSourceTests).
GUARD_REFUSAL = 'REFUSE_ABSENT_BRANCH_REACHABLE_GRUDGE_SOURCE'


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def december_root():
    """The verified December checkout; fails (never skips) when absent or at another revision."""
    from tests._showdown_root import engine_showdown_root
    from pokezero.local_showdown import checkout_simulator_revision
    root = engine_showdown_root()
    if checkout_simulator_revision(root) != DECEMBER:
        raise AssertionError(f'{root} is not the December ({DECEMBER[:8]}) checkout')
    return root


class PursuitFaintOrderKernelWitness(unittest.TestCase):
    """pursuit_faint_order (bench_entry_first at December): the engine step equals the simulator's record."""

    def test_probe_is_pinned(self):
        self.assertEqual(_sha256(PURSUIT_PROBE), PURSUIT_PROBE_SHA256)

    def test_engine_step_equals_the_december_simulator_on_the_pursuit_destiny_bond_probe(self):
        from gpu_engine import effect_probe as probe, team_pool
        self.assertIsNotNone(NODE, 'the witness needs Node')
        self.assertEqual(_sha256(PURSUIT_PROBE), PURSUIT_PROBE_SHA256)
        scenario = probe.load_scenario(PURSUIT_PROBE)
        self.assertEqual(scenario.get('expect'), {'exact': True})     # the simulator's record is the expectation
        root = december_root()
        cases = probe.enumerate_cases(scenario)
        with tempfile.TemporaryDirectory(prefix='pursuit-witness-') as tmp:
            pool = Path(tmp) / 'pool.npz'
            team_pool.generate(pool, teams=2, seed_start=650000000, node=NODE, showdown_root=root,
                               source_commit_label=DECEMBER)
            metadata, _ = probe.load_pool(pool, None)
            engine = probe.Engine(metadata, lanes=len(cases))
            showdown = probe.Showdown(NODE, str(root))
            try:
                result = probe.run_scenario(scenario, engine, showdown, metadata)
            finally:
                showdown.close()
        self.assertEqual(result['cases'], len(cases))
        self.assertEqual(result['status_counts'], {'EXACT': len(cases)}, result['expectation_detail'])
        self.assertTrue(result['expectation_met'], result['expectation_detail'])


class GrudgeSourceCensusWitness(unittest.TestCase):
    """grudge_source: no December set, zero-weight rows included, reaches a Grudge source."""

    def test_committed_census_is_bound_to_its_receipt(self):
        receipt = json.loads(GRUDGE_CENSUS_RECEIPT.read_text())
        self.assertEqual(_sha256(GRUDGE_CENSUS), GRUDGE_CENSUS_SHA256)
        self.assertEqual(receipt['census_sha256'], GRUDGE_CENSUS_SHA256)
        self.assertEqual(receipt['showdown_commit'], DECEMBER)
        self.assertEqual((receipt['conclusion'], receipt['grudge_sets']), ('NO_SET_CARRIES_GRUDGE', 0))

    def test_no_december_set_reaches_a_grudge_source(self):
        from gpu_engine import pin_gate
        root = december_root()
        census = pin_gate.run_grudge_census(root)                      # live, against the verified checkout
        committed = json.loads(GRUDGE_CENSUS.read_text())
        # The live census is the committed one: same generator files, same set universe.
        self.assertEqual(census['showdown_commit'], DECEMBER)
        self.assertEqual(census['generator_files'], committed['generator_files'])
        for key in ('species_count', 'roles_count', 'movepool_slots_count', 'unique_moves', 'variant_port_check'):
            self.assertEqual(census[key], committed[key], key)
        # Every role's whole movepool, the generator's code, and every enumerated variant: no Grudge.
        self.assertEqual(census['grudge_hits'], [])
        self.assertEqual((census['grudge_mentions_in_teams_ts'], census['grudge_mentions_in_teams_js']), (0, 0))
        check = census['variant_port_check']
        self.assertTrue(check['checked'], check)
        self.assertEqual((check['grudge_variants'], check['pin']), (0, 'sets-24c80eef'))
        self.assertNotIn('grudge', census['unique_moves'])
        self.assertEqual(census['conclusion'], 'NO_SET_CARRIES_GRUDGE')

    def test_zero_weight_rows_are_inside_the_checked_census(self):
        # The generator's weight table names every row it can draw, with weight 0 where a context never draws it.
        # Each of those rows, zero-weight ones included, is a variant the census checked for Grudge.
        from pokezero.search_tables import load_source, pack_payload
        root = december_root()
        source = load_source('sets-24c80eef', root)
        checked = {(species, v.variant_id): tuple(v.moves) for species, universe in source.universes.items()
                   for v in universe.variants}
        weights = pack_payload('sets-24c80eef', 'generator_weights')
        rows = zero = 0
        for species, row in weights['species'].items():
            for index, variant in enumerate(row['variant_ids']):
                rows += 1
                self.assertIn((species, variant), checked, (species, variant))
                self.assertNotIn('grudge', checked[(species, variant)])
                if all(int(context[index]) == 0 for context in row['contexts'].values()):
                    zero += 1
        self.assertGreater(rows, 0)
        self.assertEqual(rows, len(checked))                           # the census's variants are exactly the rows
        print(f'grudge census: {rows} weighted rows checked, {zero} of them zero-weight in every context')

    @unittest.skipUnless((ROOT / 'gpu_engine/a2_source_guard_branches.py').is_file(),
                         'the source guard lands at integration; its own tests cover the refusal there')
    def test_the_source_guard_reopens_grudge_source_by_name(self):
        from gpu_engine import a2_source_guard_branches as branches
        closure = branches.ABSENT_EFFECTS['GRUDGE_SOURCE']
        self.assertTrue(GUARD_REFUSAL.endswith('_GRUDGE_SOURCE'))
        self.assertEqual(closure({'tokens': {'moves': {}}}), [])
        self.assertTrue(closure({'tokens': {'moves': {'grudge': {'rows': 1}}}}))   # any Grudge row, whatever its weight


if __name__ == '__main__':
    unittest.main()
