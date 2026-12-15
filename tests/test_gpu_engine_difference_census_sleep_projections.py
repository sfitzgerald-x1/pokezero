"""Wire-fold difference census, group 4 of 4: Showdown public Rest projection, reference sleep guard, negatives, and partition check (S7, S8)."""
from __future__ import annotations

import copy
import importlib
import os
import unittest
from unittest import mock

from tests import _difference_census_sites as census_sites, replay_rule_witness as rw

SITES = (census_sites.S7, census_sites.S8)


class SleepProjectionsCensusTests(census_sites.DifferenceCensusGroupMixin, unittest.TestCase):
    SITES = SITES

    def test_site_seven_projected_view_is_identical_at_both_revisions(self):
        self.assertEqual(self.errors, {}, 'a census worker failed')
        site = self.census[census_sites.S7]
        self.assertIn('projected_view_diffs', site)
        self.assertEqual(site['projected_view_diffs'], [])

    def test_a_corrupted_site_census_is_refused(self):
        self.assertEqual(self.errors, {}, 'a census worker failed')
        group_specs = {site: census_sites.ADMITTED_8_SITE_SPECS[site] for site in self.SITES}
        for name, corrupt in (
            ('an unadmitted input difference', lambda c: c[census_sites.S7]['input_diffs'].append({'path': ['unadmitted', 'leaf'], 'kind': 'value_diff'})),
            ('a missing site', lambda c: c.pop(census_sites.S8)),
            ('a worker error', lambda c: c[census_sites.S8].update(error_rc=1, error='worker failed')),
            ('a projected view difference at site seven', lambda c: c[census_sites.S7]['projected_view_diffs'].append({'path': ['public_view'], 'kind': 'value_diff'})),
        ):
            with self.subTest(corruption=name):
                census = copy.deepcopy(self.census)
                corrupt(census)
                with self.assertRaises(rw.WitnessError):
                    rw.check_difference_census(self.SITES, census, group_specs)

    def test_missing_checkout_is_refused_not_skipped(self):
        for var in census_sites.CHECKOUTS:
            with self.subTest(missing=var), mock.patch.dict(os.environ, {var: ''}):
                with self.assertRaises(AssertionError):
                    census_sites._require_checkouts()

    def test_split_modules_partition_all_eight_sites_exactly_once(self):
        seen = []
        for mod_name, expected_sites in census_sites.SITE_GROUPS:
            mod = importlib.import_module(mod_name)
            self.assertEqual(tuple(mod.SITES), tuple(expected_sites))
            self.assertTrue(mod.SITES)
            seen.extend(mod.SITES)
        self.assertEqual(len(seen), len(set(seen)), 'duplicate site across split census modules')
        self.assertEqual(seen, list(census_sites.ALL_8))


if __name__ == '__main__':
    unittest.main()
