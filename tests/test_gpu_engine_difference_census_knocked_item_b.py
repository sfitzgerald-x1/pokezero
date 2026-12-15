"""Wire-fold difference census, group 2 of 4: knocked-off item encoder and Transform Pressure folds (S3, S4)."""
from __future__ import annotations

import unittest

from tests import _difference_census_sites as census_sites

SITES = (census_sites.S3, census_sites.S4)


class KnockedItemBCensusTests(census_sites.DifferenceCensusGroupMixin, unittest.TestCase):
    SITES = SITES


if __name__ == '__main__':
    unittest.main()
