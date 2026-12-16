"""Protocol constructor load_inputs contract/checkout refusal order and direct catalog revision checks.

Under the December mechanics guard, phase_d_protocol_constructor.load_inputs refuses undeclared/April contracts
before inspecting the Showdown checkout (EngineMechanicsMismatch). For a declared December contract, it verifies
the checkout metadata via require_contract_simulator_revision (SimulatorRevisionError on wrong or unreadable
checkout) and then verifies clean matching git HEAD/status (ChampionShowdownRequired on a dirty checkout or a
subsequent git HEAD mismatch). The route's device tables independently refuse a directly compiled April catalog
by name (public_moves.SimulatorRevisionMismatch) while admitting a December catalog.
"""
from pathlib import Path
import re
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

from gpu_engine import constructor_worlds as cw
from gpu_engine.mechanics_guard import EngineMechanicsMismatch
from gpu_engine.mechanics_pin import ENGINE_MECHANICS_REVISION
from pokezero.belief import SimulatorRevisionError
from pokezero.live_protocol_actor import CHAMPION_SHOWDOWN_REVISION

APRIL, DECEMBER = CHAMPION_SHOWDOWN_REVISION, ENGINE_MECHANICS_REVISION
DEC_SET_SOURCE = 'sets-24c80eef'


class ProtocolConstructorAprilOnlyTests(unittest.TestCase):
    """Exact refusal order for phase_d_protocol_constructor.load_inputs and direct carry_tables revision checks."""

    def args(self, showdown_root='/data/showdown', *, declared=False):
        extra = dict(set_source=DEC_SET_SOURCE, mechanics_revision=DECEMBER) if declared else {}
        return NS(showdown_root=str(showdown_root), vocabulary='v.json', expected_vocabulary_sha256='0' * 64,
                  metadata='m.json', expected_metadata_sha256='0' * 64, node_binary='node', **extra)

    def _make_git_dir(self, parent: Path, name: str, head_text: str | None) -> Path:
        root = parent / name
        root.mkdir(parents=True, exist_ok=True)
        if head_text is not None:
            git_dir = root / '.git'
            git_dir.mkdir(exist_ok=True)
            (git_dir / 'HEAD').write_text(head_text + '\n', encoding='utf-8')
        return root

    def test_load_inputs_refuses_undeclared_contracts_and_enforces_december_checkout_checks(self):
        from gpu_engine import phase_d_protocol_constructor as pdpc
        from gpu_engine.phase_d_protocol_constructor import ChampionShowdownRequired
        from pokezero import local_showdown

        self.assertTrue(issubclass(ChampionShowdownRequired, ValueError))
        guard_pattern = (
            r'^phase_d_protocol_constructor\.load_inputs: GPU engine implements '
            rf'December mechanics revision {re.escape(DECEMBER)} only, '
            r'but received an undeclared mechanics revision'
        )

        # 1. Undeclared contract (including clean April): exact EngineMechanicsMismatch before checkout reader,
        #    subprocess, or read_bound.
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            for label, head, dirty in (
                ('december_clean', DECEMBER, ''),
                ('zeros_clean', '0' * 40, ''),
                ('april_dirty', APRIL, ' M data/moves.ts\n'),
                ('april_clean', APRIL, ''),
            ):
                root = self._make_git_dir(base, f'undeclared-{label}', head)
                with self.subTest(case='undeclared', label=label):
                    with (patch.object(local_showdown, 'checkout_simulator_revision',
                                       wraps=local_showdown.checkout_simulator_revision) as mock_reader,
                          patch('subprocess.check_output') as mock_subproc,
                          patch.object(pdpc, 'read_bound') as mock_read):
                        with self.assertRaisesRegex(EngineMechanicsMismatch, guard_pattern) as caught:
                            pdpc.load_inputs(self.args(root, declared=False))
                        self.assertIs(type(caught.exception), EngineMechanicsMismatch)
                        mock_reader.assert_not_called()
                        mock_subproc.assert_not_called()
                        mock_read.assert_not_called()

            # 2. Declared December with April or all-zero checkout metadata: real checkout_simulator_revision reader
            #    raises exact SimulatorRevisionError naming expected December and actual revision; no subprocess or read_bound.
            for label, head in (('april', APRIL), ('zeros', '0' * 40)):
                root = self._make_git_dir(base, f'dec-wrong-{label}', head)
                with self.subTest(case='declared_wrong_revision', label=label):
                    with (patch('subprocess.check_output') as mock_subproc,
                          patch.object(pdpc, 'read_bound') as mock_read):
                        with self.assertRaises(SimulatorRevisionError) as caught:
                            pdpc.load_inputs(self.args(root, declared=True))
                        self.assertIs(type(caught.exception), SimulatorRevisionError)
                        msg = str(caught.exception)
                        self.assertIn(DECEMBER, msg)
                        self.assertIn(repr(head), msg)
                        mock_subproc.assert_not_called()
                        mock_read.assert_not_called()

            # 3. Declared December with unreadable checkout (no .git metadata): real reader derives None -> exact
            #    SimulatorRevisionError naming expected December and None; no subprocess or read_bound.
            unreadable_root = self._make_git_dir(base, 'dec-unreadable', None)
            with self.subTest(case='declared_unreadable'):
                with (patch('subprocess.check_output') as mock_subproc,
                      patch.object(pdpc, 'read_bound') as mock_read):
                    with self.assertRaises(SimulatorRevisionError) as caught:
                        pdpc.load_inputs(self.args(unreadable_root, declared=True))
                    self.assertIs(type(caught.exception), SimulatorRevisionError)
                    msg = str(caught.exception)
                    self.assertIn(DECEMBER, msg)
                    self.assertIn('None', msg)
                    mock_subproc.assert_not_called()
                    mock_read.assert_not_called()

            dec_root = self._make_git_dir(base, 'dec-matching', DECEMBER)

            # 4. Declared December with matching metadata but dirty git status: exact ChampionShowdownRequired,
            #    no read_bound.
            with self.subTest(case='declared_dirty'):
                def dirty_check_output(command, text=True):
                    return DECEMBER + '\n' if 'rev-parse' in command else ' M data/moves.ts\n'
                with (patch('subprocess.check_output', side_effect=dirty_check_output),
                      patch.object(pdpc, 'read_bound') as mock_read):
                    with self.assertRaisesRegex(ChampionShowdownRequired,
                                                r'^original clean pinned Showdown required$') as caught:
                        pdpc.load_inputs(self.args(dec_root, declared=True))
                    self.assertIs(type(caught.exception), ChampionShowdownRequired)
                    mock_read.assert_not_called()

            # 5. Declared December with matching clean checkout: reaches read_bound sentinel.
            with self.subTest(case='declared_clean'):
                class Reached(Exception):
                    pass
                def clean_check_output(command, text=True):
                    return DECEMBER + '\n' if 'rev-parse' in command else ''
                with (patch('subprocess.check_output', side_effect=clean_check_output),
                      patch.object(pdpc, 'read_bound', side_effect=Reached)):
                    with self.assertRaises(Reached):
                        pdpc.load_inputs(self.args(dec_root, declared=True))

            # 6. Declared December where .git/HEAD metadata says December, but subsequent git rev-parse HEAD differs:
            #    independent second check refuses with exact ChampionShowdownRequired, no read_bound.
            for label, subproc_head in (('april', APRIL), ('zeros', '0' * 40)):
                with self.subTest(case='declared_subsequent_git_head_differs', label=label):
                    def drifted_check_output(command, text=True, *, _h=subproc_head):
                        return _h + '\n' if 'rev-parse' in command else ''
                    with (patch('subprocess.check_output', side_effect=drifted_check_output),
                          patch.object(pdpc, 'read_bound') as mock_read):
                        with self.assertRaisesRegex(ChampionShowdownRequired,
                                                    r'^original clean pinned Showdown required$') as caught:
                            pdpc.load_inputs(self.args(dec_root, declared=True))
                        self.assertIs(type(caught.exception), ChampionShowdownRequired)
                        mock_read.assert_not_called()

    def test_directly_compiled_april_catalog_is_refused_by_routes_tables_and_december_passes(self):
        """Direct v4_encoder.compile_encoder check (not through load_inputs): carry_tables refuses April and admits December."""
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
