"""Wire-fold difference census, group 3 of 4: Phase D sleep support and public context sleep tables (S5, S6)."""
from __future__ import annotations

import unittest

from tests import _difference_census_sites as census_sites

SITES = (census_sites.S5, census_sites.S6)


class SleepFoldsCensusTests(census_sites.DifferenceCensusGroupMixin, unittest.TestCase):
    SITES = SITES


if __name__ == '__main__':
    unittest.main()
