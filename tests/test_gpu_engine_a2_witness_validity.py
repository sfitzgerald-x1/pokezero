"""The witness pressure-validity precondition (standard library only; nightly)."""
import importlib.util
import unittest
from pathlib import Path

_spec = importlib.util.spec_from_file_location('a2_witness_validity_by_path',
                                               Path(__file__).resolve().parents[1] / 'gpu_engine' / 'a2_witness_validity.py')
V = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(V)


def pressure_species(source):
    """The reader's rule on a source shaped like a set source: every set of the species has Pressure."""
    return frozenset(V.normalize_id(k) for k, u in source.universes.items()
                     if u.variants and all(V.normalize_id(v.ability or '') == 'pressure' for v in u.variants))


def team(*members):
    return [[dict(species=s, ability=a) for s, a in members], [dict(species='Snorlax', ability='Thick Fat')]]


BOUND = frozenset({'absol', 'zapdos'})


class ValidityTests(unittest.TestCase):
    def test_agreeing_witnesses_pass(self):
        results = V.check({'effect_probes/a': team(('Absol', 'Pressure')), 'effect_probes/b': team(('Zapdos', 'Pressure'))},
                          BOUND, pressure_species)
        self.assertEqual({k: r['status'] for k, r in results.items()}, {'effect_probes/a': 'PASS', 'effect_probes/b': 'PASS'})

    def test_witness_scope_failures(self):
        results = V.check({'effect_probes/a': team(('Absol', 'Super Luck')), 'effect_probes/b': team(('Aerodactyl', 'Pressure'))},
                          BOUND, pressure_species)
        self.assertEqual(results['effect_probes/a']['failures'][0], dict(species='absol', bound=True, witness=False, scope='witness'))
        self.assertEqual(results['effect_probes/b']['failures'][0]['species'], 'aerodactyl')

    def test_registered_set_scope_failure(self):
        results = V.check({'effect_probes/a': team(('Absol', 'Pressure')), 'effect_probes/b': team(('Absol', 'Super Luck'))},
                          BOUND, pressure_species)
        self.assertEqual(results['effect_probes/a']['failures'][0]['scope'], 'registered set')
        self.assertEqual(results['effect_probes/b']['failures'][0]['scope'], 'witness')

    def test_declared_universe_witnesses_use_their_own_universe(self):
        universe = dict(schema='pokezero.a2.belief_universe.v1', scenarios=['law3'],
                        species={'absol': [dict(ability='Pressure')], 'kangaskhan': [dict(ability='Early Bird')]})
        witnesses = {'a2_witnesses/law3': team(('Absol', 'Super Luck')),       # authored set differs; the universe rules
                     'effect_probes/a': team(('Absol', 'Pressure'))}
        results = V.check(witnesses, BOUND, pressure_species, dict(u=universe))
        self.assertEqual(results['a2_witnesses/law3']['status'], 'PASS')
        self.assertEqual(results['effect_probes/a']['status'], 'PASS')      # not pooled with the declared one
        universe['species']['absol'] = [dict(ability='Super Luck')]
        self.assertEqual(V.check(witnesses, BOUND, pressure_species, dict(u=universe))['a2_witnesses/law3']['failures'][0]['scope'],
                         'declared universe u')
        with self.assertRaises(ValueError):
            V.check(witnesses, BOUND, pressure_species, dict(u=universe, v=universe))

    def test_evaluator_gate_and_bound_type(self):
        doc = V.document({'effect_probes/a': team(('Absol', 'Pressure'))}, BOUND, pressure_species, source_hash='0' * 16, head='h')
        self.assertTrue(V.refuse_unless_pass(doc, 'effect_probes/a'))
        with self.assertRaises(ValueError):
            V.refuse_unless_pass(doc, 'effect_probes/missing')
        with self.assertRaises(TypeError):
            V.check({}, set(BOUND), pressure_species)


if __name__ == '__main__':
    unittest.main()
