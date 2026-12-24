"""Reachability and source checks for two replay rules, run against the registered Showdown checkouts.

Needs built checkouts of both registered simulator revisions: POKEZERO_SHOWDOWN_ROOT (f76228a1, the default
search-table pin) and POKEZERO_SEARCH_TABLES_ROOT_24C80EEF (24c80eef, the second pin and the engine's mechanics
revision; POKEZERO_ENGINE_SHOWDOWN_ROOT names the same commit). Each monthly pin also needs its PIN_ROOT_ENV checkout.
A missing checkout FAILS, never skips: a
reachability proof that did not run proves nothing.

1. Intimidate's deferred December trigger. The public ledgers resolve a queued "no Intimidate on switch-in" at the
   next public boundary (belief.py _resolve_pending_switches_as_no_trigger / _is_pending_switch_boundary, the device
   mirror public_switch_evidence.resolve, driven by public_context at every observation boundary). At 24c80eef a
   replacement's Intimidate can print only after the other side's later switch/faint lines, so that rule would rule
   Intimidate out wrongly for a holder with a second possible ability. It is unreachable while no admitted source gives
   any species Intimidate plus another possible ability: the Python queue predicate
   (_can_queue_intimidate_non_trigger) and the device exclusion (intimidate & other) both need one. Every reveal state
   narrows a species to a subset of its variants, and the off-script fallback widens it to all of them, so checking the
   union of every species' variant abilities covers every belief state. The test runs over every registered
   search-table pin, every registered generator-rules version on every registered checkout, and the device source
   catalog compiled from each; a source or pin admitted later that makes the combination reachable fails it.
2. Castform's observed formes (engine_world._apply_forecast_types): the forme-to-type table is the dex's on both
   revisions.
"""
from __future__ import annotations

import importlib.util
import os
import tempfile
import unittest
from pathlib import Path

PIN_ROOT_ENV = {
    'pinned': 'POKEZERO_SHOWDOWN_ROOT',
    'sets-24c80eef': 'POKEZERO_SEARCH_TABLES_ROOT_24C80EEF',
    'sets-1d8968ac': 'POKEZERO_SEARCH_TABLES_ROOT_1D8968AC',
    'sets-a83c88b8': 'POKEZERO_SEARCH_TABLES_ROOT_A83C88B8',
    'sets-2079c747': 'POKEZERO_SEARCH_TABLES_ROOT_2079C747',
    'sets-636de89d': 'POKEZERO_SEARCH_TABLES_ROOT_636DE89D',
    'sets-db93869d': 'POKEZERO_SEARCH_TABLES_ROOT_DB93869D',
    'sets-0490edb4': 'POKEZERO_SEARCH_TABLES_ROOT_0490EDB4',
    'sets-c211813a': 'POKEZERO_SEARCH_TABLES_ROOT_C211813A',
    'sets-51d66c40': 'POKEZERO_SEARCH_TABLES_ROOT_51D66C40',
}
DECEMBER_REVISION = '24c80eefdadc02bbcac1d3a3e69c9f89dad244f7'
REVISION_ROOT_ENV = {'f76228a1354b5d0f307ca2d16101294ad3a2308b': 'POKEZERO_SHOWDOWN_ROOT',
                     DECEMBER_REVISION: 'POKEZERO_SEARCH_TABLES_ROOT_24C80EEF'}
# The Intimidate holders of the registered sets.json files (one ability each).
INTIMIDATE_HOLDERS = frozenset({'arbok', 'arcanine', 'tauros', 'gyarados', 'granbull', 'stantler', 'hitmontop',
                                'mightyena', 'masquerain', 'mawile', 'salamence'})


def _root(env: str) -> Path:
    raw = os.environ.get(env, '').strip()
    if not raw:
        raise AssertionError(f'{env} must name a built Showdown checkout (this check fails closed, never skips)')
    root = Path(raw).expanduser().resolve()
    if not (root / 'data').is_dir() or not (root / 'dist' / 'sim' / 'dex.js').is_file():
        raise AssertionError(f'{env}={root} is not a built Showdown checkout')
    return root


def _norm(name) -> str:
    from pokezero.dex import normalize_id
    return normalize_id(str(name or ''))


def intimidate_plus_another(abilities_by_species):
    """{species: sorted abilities} of every species whose possible abilities hold Intimidate and another ability."""
    out = {}
    for species, abilities in abilities_by_species.items():
        names = {_norm(a) for a in abilities if _norm(a)}
        if 'intimidate' in names and names != {'intimidate'}:
            out[species] = sorted(names)
    return out


def source_abilities(source):
    return {key: tuple(v.ability for v in universe.variants) for key, universe in source.universes.items()}


def catalog_abilities(tables):
    """The device source catalog's own per-species variant abilities, read as compile_switch_evidence reads them."""
    return {name: tuple(v.ability for v in variants) for name, variants in zip(tables.species_names, tables.variants) if name}


class IntimidateDeferredTriggerReachabilityTest(unittest.TestCase):
    sources: dict = {}

    @classmethod
    def setUpClass(cls):
        cls.cache = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.cache.cleanup)

    def _pin_source(self, name):
        from pokezero.search_tables import load_source
        if name not in self.sources:
            self.sources[name] = load_source(name, _root(PIN_ROOT_ENV[name]), cache_dir=self.cache.name)
        return self.sources[name]

    def test_the_checker_detects_intimidate_plus_another_ability(self):
        self.assertEqual(intimidate_plus_another({'a': ('Intimidate',), 'b': ('Pressure',), 'c': ('Intimidate', 'Pressure'),
                                                  'd': ('Intimidate', 'intimidate', ''), 'e': ('Hyper Cutter', 'Intimidate')}),
                         {'c': ['intimidate', 'pressure'], 'e': ['hypercutter', 'intimidate']})

    def test_every_registered_pin_and_revision_has_a_checkout_named_here(self):
        from pokezero.belief import REGISTERED_SIMULATOR_REVISIONS
        from pokezero.search_tables import SEARCH_TABLE_PINS
        self.assertEqual(sorted(SEARCH_TABLE_PINS), sorted(PIN_ROOT_ENV),
                         'a search-table pin was added or removed: name its checkout here and rerun the reachability proof')
        self.assertEqual(tuple(REVISION_ROOT_ENV), REGISTERED_SIMULATOR_REVISIONS,
                         'a simulator revision was registered or removed: name its checkout here and rerun the proof')
        for name, pin in SEARCH_TABLE_PINS.items():
            # A monthly pin selects sets only: its commit need not be a registered simulator revision.
            if pin.showdown_commit in REVISION_ROOT_ENV:
                self.assertEqual(REVISION_ROOT_ENV[pin.showdown_commit], PIN_ROOT_ENV[name])

    def test_no_admitted_source_or_catalog_has_intimidate_plus_another_possible_ability(self):
        from pokezero.randbat import GEN3_RULES, Gen3RandbatSource
        from pokezero.search_tables import SEARCH_TABLE_PINS
        checked = []
        for name in SEARCH_TABLE_PINS:
            with self.subTest(pin=name):
                source = self._pin_source(name)
                self.assertEqual(intimidate_plus_another(source_abilities(source)), {})
                holders = {k for k, abilities in source_abilities(source).items() if 'intimidate' in {_norm(a) for a in abilities}}
                self.assertEqual(holders, INTIMIDATE_HOLDERS)   # non-vacuous: the holders were enumerated
                checked.append(('pin', name))
        # Every generator-rules version on every registered checkout, admitted or not by a pin today.
        for revision, env in REVISION_ROOT_ENV.items():
            for rules in GEN3_RULES:
                with self.subTest(revision=revision, rules=rules):
                    source = Gen3RandbatSource.from_showdown_root(_root(env), rules=rules, cache_dir=self.cache.name)
                    self.assertEqual(intimidate_plus_another(source_abilities(source)), {})
                    checked.append(('rules', revision, rules))
        self.assertEqual(len(checked), len(SEARCH_TABLE_PINS) + len(REVISION_ROOT_ENV) * len(GEN3_RULES))

    @unittest.skipUnless(importlib.util.find_spec('jax'), 'the device source catalog needs JAX')
    def test_no_device_source_catalog_has_intimidate_plus_another_variant_ability(self):
        from gpu_engine.public_belief import compile_source
        from pokezero.search_tables import SEARCH_TABLE_PINS
        for name in SEARCH_TABLE_PINS:
            with self.subTest(pin=name):
                tables = compile_source(self._pin_source(name))
                self.assertEqual(intimidate_plus_another(catalog_abilities(tables)), {})
                self.assertEqual(len(catalog_abilities(tables)), len(self._pin_source(name).universes))

    def test_the_python_queue_predicate_never_queues_on_any_admitted_belief_state(self):
        from pokezero.belief import PublicBattleBeliefEngine, RevealedPokemonBelief
        from pokezero.search_tables import SEARCH_TABLE_PINS
        for name, pin in SEARCH_TABLE_PINS.items():
            source = self._pin_source(name)
            # Monthly snapshots select sets only. All declared formats use December mechanics.
            revision = pin.showdown_commit if pin.name == 'pinned' else DECEMBER_REVISION
            engine = PublicBattleBeliefEngine(format_id=source.metadata.format_id, set_source=source,
                                              simulator_revision=revision)
            for key, universe in source.universes.items():
                for moves in ((), ('notarealmove',)):   # an ordinary state, then the off-script whole-pool fallback
                    summary = source.summarize(format_id=source.metadata.format_id, species=universe.species, revealed_moves=moves)
                    with self.subTest(pin=name, species=key, moves=moves):
                        self.assertEqual(summary.inconsistent, bool(moves))
                        belief = RevealedPokemonBelief(showdown_slot='p2', species=universe.species,
                                                       possible_abilities=summary.possible_abilities)
                        self.assertFalse(engine._can_queue_intimidate_non_trigger(belief))


class CastformObservedFormeDexTest(unittest.TestCase):
    def test_observed_forme_types_are_the_dex_types_on_both_revisions(self):
        from pokezero.dex import load_showdown_dex
        from pokezero.engine_world import _CASTFORM_FORME_TYPES
        for revision, env in REVISION_ROOT_ENV.items():
            with self.subTest(revision=revision):
                dex = load_showdown_dex(_root(env))
                formes = {key for key in dex.species if key.startswith('castform') and key != 'castform'}
                self.assertEqual(formes, set(_CASTFORM_FORME_TYPES))
                for forme, type_name in _CASTFORM_FORME_TYPES.items():
                    self.assertEqual(tuple(_norm(t) for t in dex.species_info(forme).types), (_norm(type_name),))
                self.assertEqual(tuple(_norm(t) for t in dex.species_info('castform').types), ('normal',))


if __name__ == '__main__':
    unittest.main()
