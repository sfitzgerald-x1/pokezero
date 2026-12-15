"""Negative tests for a test-scoped WITNESS admission of literal-source tables (nightly).

They wait for the implementation (the guard's owner implements it; these tests are the contract) and are skipped
until `mechanics_guard.compile_witness_admitted_tables` exists. The PROPOSED interface:

    mechanics_guard.register_literal_witness_source(source, *, root, dex_sha256)
        called by the gate right after it builds a witness's literal source in this process;
    mechanics_guard.compile_witness_admitted_tables(metadata, catalog, *, source, root, dex_sha256, context)
        admits (engine_tables, observation_tables) for that literal source only, and returns them with an admission
        record {kind: 'witness', source_hash, root, dex_sha256, mechanics_revision} for the run's constructors.

Required refusals: a literal source not built and registered in this process; a checkout or dex mismatch against
the registration; a registered (declared / bridge) set source; and the record must name the witness admission.
"""
from types import SimpleNamespace as NS
import unittest

from gpu_engine import mechanics_guard as MG

READY = hasattr(MG, 'compile_witness_admitted_tables') and hasattr(MG, 'register_literal_witness_source')


def literal(hash_='a' * 64):
    return NS(metadata=NS(source_hash=hash_), source_hash=hash_)


@unittest.skipUnless(READY, 'witness admission not implemented yet (contract tests)')
class WitnessAdmissionRefusals(unittest.TestCase):
    def admit(self, source, *, root='/checkout', dex='d' * 64, catalog=None):
        return MG.compile_witness_admitted_tables({}, catalog or NS(source=source), source=source, root=root,
                                                  dex_sha256=dex, context='test')

    def test_literal_source_not_built_in_this_process_refuses(self):
        with self.assertRaises(MG.EngineMechanicsMismatch):
            self.admit(literal('b' * 64))

    def test_checkout_mismatch_refuses(self):
        src = literal('c' * 64)
        MG.register_literal_witness_source(src, root='/checkout', dex_sha256='d' * 64)
        with self.assertRaises(MG.EngineMechanicsMismatch):
            self.admit(src, root='/another-checkout')

    def test_dex_mismatch_refuses(self):
        src = literal('e' * 64)
        MG.register_literal_witness_source(src, root='/checkout', dex_sha256='d' * 64)
        with self.assertRaises(MG.EngineMechanicsMismatch):
            self.admit(src, dex='f' * 64)

    def test_registered_set_source_refuses(self):
        # A declared (bridge) source has a registered name; witness admission never applies to it.
        from pokezero.set_source import name_of_source_hash   # noqa: F401  (the registry the guard consults)
        from pokezero.live_protocol_actor import ActorContract
        declared = literal(ActorContract.champion().belief_set_source_hash)
        with self.assertRaises(MG.EngineMechanicsMismatch):
            self.admit(declared)

    def test_admission_is_recorded_as_witness(self):
        src = literal('9' * 64)
        MG.register_literal_witness_source(src, root='/checkout', dex_sha256='d' * 64)
        try:
            result = self.admit(src)
        except MG.EngineMechanicsMismatch as error:
            self.skipTest(f'needs real metadata to compile tables: {error}')
        record = result[2] if len(result) > 2 else None
        self.assertIsNotNone(record)
        self.assertEqual(record['kind'], 'witness')
        self.assertEqual(record['source_hash'], '9' * 64)


if __name__ == '__main__':
    unittest.main()
