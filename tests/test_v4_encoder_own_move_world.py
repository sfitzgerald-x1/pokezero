"""The self-move reader takes its own-PP world from the encoder catalog it encodes for.

v4_encoder.parse_own_requests with self_moves on and own_lines, but without move_histories, is the documented
nonincremental path: it builds the own-PP ledger itself. The ledger's simulator revision and always-Pressure species
come from the authenticated catalog (its one admitted rules record and its bound set source), never from a caller.
A supplied history must have been built with exactly those, or it is refused rather than replaying another world.
"""
import importlib.util
import os
import unittest
from unittest import mock

from test_self_moves_encoders import APRIL, EXPECTED, SHOWDOWN, fixture, history

DECEMBER = '24c80eefdadc02bbcac1d3a3e69c9f89dad244f7'


@SHOWDOWN
@unittest.skipUnless(importlib.util.find_spec('jax'), 'requires isolated JAX')
class OwnMoveWorldTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import numpy as np
        from gpu_engine import public_belief, v4_encoder
        from pokezero.recorded_mirror_roots import CHAMPION_CONTRACT
        f = fixture()
        cls.np, cls.e = np, v4_encoder
        masks = dict(CHAMPION_CONTRACT['feature_masks'], self_moves=True)
        compiled = public_belief.compile_source(f['source'])
        with mock.patch.dict(os.environ, {'OBS_SELF_MOVES': ''}):
            cls.catalogs = {revision: v4_encoder.compile_encoder(compiled, f['dex'], f['vocab'], checkpoint_sha256='a' * 64,
                feature_masks=masks, simulator_revision=revision) for revision in (APRIL, DECEMBER)}
        cls.lines, cls.final = history()

    def parse(self, revision, **kwargs):
        return self.e.parse_own_requests(self.catalogs[revision], [self.final], owner_sides=[0],
                                         own_lines=[self.lines], **kwargs)

    def history_for(self, revision, species=None):
        from pokezero.own_moves import OwnMoveHistory, pressure_species
        return OwnMoveHistory(simulator_revision=revision,
                              pressure_species=pressure_species(self.catalogs[revision].source) if species is None
                              else species)

    def test_the_nonincremental_path_builds_its_ledger_from_the_catalog_at_each_revision(self):
        # No move_histories: the path that raised TypeError before any Pressure event was needed.
        for revision in (APRIL, DECEMBER):
            with self.subTest(revision=revision[:8]):
                own = self.parse(revision).self_moves
                supplied = self.parse(revision, move_histories=[self.history_for(revision)]).self_moves
                for name in ('present', 'moves', 'pp', 'pp_known'):
                    self.assertTrue(self.np.array_equal(self.np.asarray(getattr(own, name)),
                                                        self.np.asarray(getattr(supplied, name))), name)
                if revision != APRIL:
                    continue   # EXPECTED is the April fixture's ledger (test_self_moves_encoders)
                pp, known = self.np.asarray(own.pp)[0], self.np.asarray(own.pp_known)[0]
                for slot, _, values in EXPECTED:
                    self.assertTrue(known[slot])
                    self.assertEqual(tuple(int(v) for v in pp[slot][:len(values)]), tuple(r for r, _ in values))

    def test_a_supplied_history_of_another_revision_is_refused(self):
        for revision, other in ((APRIL, DECEMBER), (DECEMBER, APRIL)):
            with self.subTest(catalog=revision[:8], history=other[:8]):
                wrong = self.history_for(other)
                wrong.pressure_species = self.history_for(revision).pressure_species
                with self.assertRaisesRegex(ValueError, f'replays simulator revision .{other}.*catalog.s .{revision}'):
                    self.parse(revision, move_histories=[wrong])

    def test_a_supplied_history_without_a_revision_is_refused(self):
        from pokezero.own_moves import OwnMoveHistory, pressure_species
        unbound = OwnMoveHistory(simulator_revision=None, pressure_species=pressure_species(self.catalogs[APRIL].source))
        with self.assertRaisesRegex(ValueError, 'replays simulator revision None'):
            self.parse(APRIL, move_histories=[unbound])

    def test_a_supplied_history_of_another_set_source_is_refused(self):
        for revision in (APRIL, DECEMBER):
            with self.subTest(revision=revision[:8]):
                own_species = self.history_for(revision).pressure_species
                self.assertIn('absol', own_species)    # the fixture's foe is a Pressure species of this source
                with self.assertRaisesRegex(ValueError, 'another set source'):
                    self.parse(revision, move_histories=[self.history_for(revision, frozenset())])


if __name__ == '__main__':
    unittest.main()
