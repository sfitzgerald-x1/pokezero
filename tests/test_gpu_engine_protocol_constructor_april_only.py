"""The protocol constructor's load_inputs is an intentional April-only refusal, by name, kept as it is.

load_inputs serves the April-trained champion: it requires the clean champion Showdown checkout and compiles its catalog at
that revision, refusing any other checkout by name (ChampionShowdownRequired). The catalog it compiles is April's, and the
route's device tables refuse an April catalog by name (public_moves.SimulatorRevisionMismatch), so the route admits neither
revision's world. These tests pin both refusals by exact type, never by a raw error.
"""
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

from gpu_engine import constructor_worlds as cw
from gpu_engine.mechanics_pin import ENGINE_MECHANICS_REVISION
from pokezero.live_protocol_actor import CHAMPION_SHOWDOWN_REVISION

APRIL, DECEMBER = CHAMPION_SHOWDOWN_REVISION, ENGINE_MECHANICS_REVISION


class ProtocolConstructorAprilOnlyTests(unittest.TestCase):
    """phase_d_protocol_constructor.load_inputs is an intentional April-only refusal, kept: it requires the clean champion
    Showdown and compiles its catalog at that revision; the route's device tables refuse that April catalog by name."""

    def args(self):
        return NS(showdown_root='/data/showdown', vocabulary='v.json', expected_vocabulary_sha256='0' * 64, metadata='m.json',
                  expected_metadata_sha256='0' * 64, node_binary='node')

    def load(self, head, dirty=''):
        from gpu_engine import phase_d_protocol_constructor as pdpc
        def check_output(command, text=True):
            return head + '\n' if 'rev-parse' in command else dirty
        class Reached(Exception):pass
        with patch('subprocess.check_output', check_output), patch.object(pdpc, 'read_bound', side_effect=Reached):
            try:pdpc.load_inputs(self.args())
            except Reached:return 'past the revision check'
        raise AssertionError('load_inputs neither refused nor read its inputs')

    def test_load_inputs_refuses_every_checkout_but_the_clean_champion_by_name(self):
        from gpu_engine.phase_d_protocol_constructor import ChampionShowdownRequired
        self.assertTrue(issubclass(ChampionShowdownRequired, ValueError))
        for head, dirty in ((DECEMBER, ''), ('0' * 40, ''), (APRIL, ' M data/moves.ts\n')):
            with self.subTest(head=head[:8], dirty=bool(dirty)):
                with self.assertRaises(ValueError) as caught:self.load(head, dirty)
                self.assertIs(type(caught.exception), ChampionShowdownRequired)
        self.assertEqual(self.load(APRIL), 'past the revision check')   # not relaxed, and not widened: April passes this check

    def test_the_april_catalog_it_compiles_is_refused_by_name_by_the_routes_tables(self):
        import test_gpu_engine_device_observation as observation
        import test_gpu_engine_v4_encoder as encoder
        from gpu_engine import v4_encoder
        from gpu_engine.public_moves import SimulatorRevisionMismatch
        encoder.V4EncoderTests.setUpClass();observation.DeviceObservationTests.setUpClass()
        f = encoder.V4EncoderTests;metadata = observation.DeviceObservationTests.metadata
        compile = lambda revision: v4_encoder.compile_encoder(f.source, f.inputdex, f.vocab, checkpoint_sha256='a' * 64,
                                                              feature_masks=f.masks, simulator_revision=revision)
        self.assertEqual({revision: cw.catalog_simulator_revision(compile(revision)) for revision in (APRIL, DECEMBER)},
                         {APRIL: APRIL, DECEMBER: DECEMBER})
        with self.assertRaises(ValueError) as caught:cw.carry_tables(metadata, compile(APRIL))
        self.assertIs(type(caught.exception), SimulatorRevisionMismatch)
        self.assertIn(repr(APRIL), str(caught.exception))
        december = cw.carry_tables(metadata, compile(DECEMBER))
        self.assertIs(type(december.simulator_revision), str)
        self.assertEqual(december.simulator_revision, DECEMBER)   # the carry follows its catalog's revision


if __name__ == '__main__':
    unittest.main()
