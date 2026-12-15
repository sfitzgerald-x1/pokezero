"""An undeclared evaluation compares its actor contract's revision with the Showdown checkout it measures.

The catalog of an undeclared evaluation is compiled for the contract's revision, so its label proves nothing about the
checkout by itself. These tests give the comparison the reviewer's smallest negative: a runtime naming another checkout,
with that checkout's own compiled-tree digest and the original belief source."""
import unittest

from pokezero import rulesets
from pokezero.live_protocol_actor import ActorContract
from pokezero.v5_evaluation import _require_undeclared_checkout

APRIL = rulesets.of(None, None)
DECEMBER_TREE = '291c46c77cf9b43193ee5888861bdc7193f2b58e91fb4b65cf07a14ef9e1c059'   # the December rule set's pin
DECEMBER = '24c80eefdadc02bbcac1d3a3e69c9f89dad244f7'


def runtime(commit):
    return dict(showdown=dict(root='/unit/showdown', commit=commit, compiled_tree_sha256='0' * 64, node={}))


class UndeclaredEvaluationCheckoutTests(unittest.TestCase):
    def setUp(self):
        self.contract = ActorContract.for_set_source(None, None)

    def test_the_contract_checkout_and_its_pinned_compiled_tree_are_admitted(self):
        _require_undeclared_checkout(runtime(self.contract.showdown_revision), self.contract,
                                     APRIL.simulator_compiled_tree_sha256, set_source=None, mechanics=None)

    def test_a_runtime_naming_another_checkout_with_that_checkouts_own_compiled_tree_is_refused(self):
        # The reviewer's smallest negative: another checkout, its matching compiled-tree digest, the original source.
        with self.assertRaisesRegex(ValueError, f'checkout is at {DECEMBER}.*replays {self.contract.showdown_revision}'):
            _require_undeclared_checkout(runtime(DECEMBER), self.contract, DECEMBER_TREE, set_source=None,
                                         mechanics=None)

    def test_a_runtime_claiming_the_contract_revision_over_another_compiled_tree_is_refused(self):
        # The staged CPU route has no .git to read: the measured compiled tree is the independent check.
        with self.assertRaisesRegex(ValueError, f"compiled tree is {DECEMBER_TREE}, not the "
                                                f"{APRIL.simulator_compiled_tree_sha256}"):
            _require_undeclared_checkout(runtime(self.contract.showdown_revision), self.contract, DECEMBER_TREE,
                                         set_source=None, mechanics=None)

    def test_the_champion_contract_is_the_april_checkout(self):
        self.assertNotEqual(self.contract.showdown_revision, DECEMBER)
        self.assertNotEqual(APRIL.simulator_compiled_tree_sha256, DECEMBER_TREE)


if __name__ == '__main__':
    unittest.main()
