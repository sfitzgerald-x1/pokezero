"""Wire-fold difference census, group 1 of 4: knocked-off item device observation and belief features (S1, S2)."""
from __future__ import annotations

import unittest

from tests import _difference_census_sites as census_sites

SITES = (census_sites.S1, census_sites.S2)


class KnockedItemACensusTests(census_sites.DifferenceCensusGroupMixin, unittest.TestCase):
    SITES = SITES


if __name__ == '__main__':
    unittest.main()
