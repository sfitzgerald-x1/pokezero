"""A search world gives a borrowed (copied) ability only to the opposing ACTIVE Pokemon.

A Pokemon that leaves the field reverts to its own ability, a Trace holder's copy or a Transformed Pokemon's copy alike,
and Showdown prints nothing. The host fold (B2) can still hold a Trace copy on the benched Pokemon's slot, and a world
built from it (the legacy Phase D route) passed that copy to the builder. The device trackers' readout already masks
off-field copies, so device-generated roots never carry one. The world builder (device_public_world_state._materialize)
now writes a borrowed ability into the world's physical ability array only for the opposing active; every benched
member keeps its sampled ability. These tests inject the borrowed value into the root snapshot directly (the B2 shape,
bypassing the device readout) and pin that, and why it matters: the entering Pokemon's ability drives entry.enter
(Spikes grounding, Trace, Intimidate), so a stale copy on the bench would change what happens when that Pokemon comes
in during a rollout, for that stint.
"""
from dataclasses import replace
from types import SimpleNamespace
import unittest

import jax.numpy as j
import numpy as np

from pokezero import v5_contract, v5_gumbel
from pokezero.dex import normalize_id
from pokezero.randbat import Gen3RandbatSource, Gen3RandbatSpeciesUniverse, Gen3RandbatVariant, RandbatSourceMetadata
from gpu_engine import device_public_worlds as plans
from gpu_engine import device_public_world_state as mapping
from gpu_engine import entry
from gpu_engine.engine_device_public_hooks import initialize
from gpu_engine.state import empty_state
from gpu_engine.v5_device_rollout import RootContext

ABILITIES = ['', 'insomnia', 'pressure', 'trace', 'levitate', 'intimidate', 'immunity', 'limber']
# Alpha: the opposing active. Beta: a Trace holder. Gamma: a Transform user whose own ability is Limber.
OWN = {'alpha': 'pressure', 'beta': 'trace', 'gamma': 'limber'}


def fixture():
    universes = {}
    for name in ('Alpha', 'Beta', 'Gamma', 'Delta', 'Epsilon', 'Zeta', 'Eta'):
        ability = OWN.get(name.lower(), 'insomnia')
        universes[name.lower()] = Gen3RandbatSpeciesUniverse(name, 80, tuple(Gen3RandbatVariant(
            f'{name}-{v}', 'source', name, 'synthetic', 80, ('tackle', 'surf', 'rest', 'protect'), ability,
            'leftovers') for v in range(2)))
    raw = Gen3RandbatSource(RandbatSourceMetadata('gen3randombattle', 3, None, None, None, 'synthetic-source'), universes,
        move_metadata={'tackle': {'type': 'Normal', 'category': 'Physical'}},
        species_metadata={name: {'gender': 'N', 'baseStats': {k: 100 for k in ('hp', 'atk', 'def', 'spa', 'spd', 'spe')},
                                 'types': ['Normal']} for name in universes})
    metadata = {'vocabulary': {'species': ['', *[u.species for u in universes.values()]],
                               'moves': ['', 'tackle', 'surf', 'rest', 'protect', 'spikes'],
                               'abilities': list(ABILITIES), 'items': ['', 'leftovers'],
                               'types': ['', 'Normal', 'Flying', 'Ground']},
                'moves': [None, *[{'pp': 10} for _ in range(5)]]}
    source = plans.compile_source(raw, metadata, expected_source_hash='synthetic-source',
        expected_source_rows_sha256=v5_contract.source_variant_census(raw)['source_rows_sha256'])
    # Owner side 0: its active (physical 0) holds Immunity. Foe side 1: Alpha active, Beta and Gamma revealed on the bench.
    state = empty_state(1)._replace(
        species=j.asarray([[[1, 2, 3, 4, 5, 6], [1, 2, 3, 4, 5, 6]]], j.int32),
        hp=j.full((1, 2, 6), 100, j.int32), max_hp=j.full((1, 2, 6), 100, j.int32),
        stats=j.full((1, 2, 6, 6), 100, j.int32), level=j.full((1, 2, 6), 80, j.int32),
        types=j.asarray([[[[1, 0]] * 6] * 2], j.int32), base_types=j.asarray([[[[1, 0]] * 6] * 2], j.int32),
        moves=j.broadcast_to(j.arange(1, 5, dtype=j.int32), (1, 2, 6, 4)), pp=j.full((1, 2, 6, 4), 10, j.int32),
        gender=j.zeros((1, 2, 6), j.int32), active=j.zeros((1, 2), j.int32), entry_pending=j.zeros((1, 2), bool),
        done=j.asarray([False]),
        ability=j.zeros((1, 2, 6), j.int32).at[0, 0, 0].set(ABILITIES.index('immunity')),
        base_ability=j.zeros((1, 2, 6), j.int32).at[0, 0, 0].set(ABILITIES.index('immunity')))
    belief = SimpleNamespace(species_initial_mask=j.tile(j.asarray([[3, 0]], j.uint32), (8, 1)),
        species_types=j.tile(j.asarray([[1, 0]], j.int32), (8, 1)),
        ability_mask=j.zeros((8, len(ABILITIES), 2), j.uint32), item_mask=j.zeros((8, 3, 2), j.uint32))
    context = RootContext(state, initialize(state, belief).trackers, j.asarray([81], j.int32), j.asarray([2], j.int32))
    root = plans.detach_root(context, source, row=0, owner=0, enable_device_worlds=True)
    return root, source, metadata


def reveal_bench(root, borrowed, active=0):
    """The root's public view with Beta (public slot 1) and Gamma (public slot 2) revealed, alive, the opposing active at
    public slot `active`, and the given borrowed abilities per public slot."""
    view = {k: (np.array(v, copy=True) if isinstance(v, np.ndarray) else v) for k, v in root.view.items()}
    for slot, species in ((1, 2), (2, 3)):
        view['present'][0, slot] = True
        view['species'][0, slot] = species
        view['level'][0, slot] = 80
        view['hp_percent'][0, slot] = 100
        view['hp_fraction'][0, slot] = 1.0
        view['belief_mask'][0, slot] = view['belief_mask'][0, 0]   # both source variants still possible
    view['active'] = np.zeros_like(view['active']); view['active'][0, active] = 1
    view['borrowed_ability'] = np.asarray([[ABILITIES.index(x) if x else 0 for x in borrowed]], np.int32)
    return replace(root, view=plans._freeze(view))


class WorldBorrowedAbilityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root, cls.source, cls.metadata = fixture()
        cls.tables = mapping.compile_tables(cls.source, cls.metadata)
        cls.recipe = next(v5_gumbel.Recipe(seed) for seed in range(100) if v5_gumbel.Recipe(seed).selected(cls.root.address))
        # entry's table names types in lower case; the same type order as the world's vocabulary.
        lower = {**cls.metadata['vocabulary'], 'types': [t.lower() for t in cls.metadata['vocabulary']['types']]}
        cls.entry_table = entry.from_metadata({**cls.metadata, 'vocabulary': lower})

    def world(self, borrowed, active=0):
        root = reveal_bench(self.root, borrowed, active)
        starts = plans.plan_starts(root, self.source, self.recipe)
        world = mapping.materialize(root, starts.starts[0], self.tables, self.recipe)
        self.assertFalse(world.refusals, world.refusals)
        return world, starts.starts[0]

    def physical(self, state, species):
        names = [normalize_id(x) for x in self.metadata['vocabulary']['species']]
        slots = [p for p in range(6) if names[int(state.species[0, 1, p])] == species]
        self.assertEqual(len(slots), 1)
        return slots[0]

    def ability(self, state, p):
        return ABILITIES[int(state.ability[0, 1, p])]

    def test_only_the_opposing_active_takes_a_borrowed_ability(self):
        # Active Alpha runs a copied Intimidate; benched Beta (a tracer) and Gamma (a Transformed switch-out) hold
        # stale copies on the public carry.
        world, _ = self.world(['intimidate', 'levitate', 'immunity', '', '', ''])
        state = world.state
        self.assertEqual(int(state.active[0, 1]), self.physical(state, 'alpha'))
        self.assertEqual(self.ability(state, self.physical(state, 'alpha')), 'intimidate')
        self.assertEqual(self.ability(state, self.physical(state, 'beta')), 'trace')
        self.assertEqual(self.ability(state, self.physical(state, 'gamma')), 'limber')
        # No copy anywhere: every member keeps its sampled ability.
        plain, _ = self.world(['', '', '', '', '', ''])
        for species, own in OWN.items():
            self.assertEqual(self.ability(plain.state, self.physical(plain.state, species)), own)

    def test_the_copy_follows_the_active_slot_not_a_fixed_slot(self):
        # Beta (public slot 1) is the active and runs its copied Levitate; Alpha (public slot 0) is benched with a stale copy.
        world, _ = self.world(['intimidate', 'levitate', '', '', '', ''], active=1)
        state = world.state
        self.assertEqual(int(state.active[0, 1]), self.physical(state, 'beta'))
        self.assertEqual(self.ability(state, self.physical(state, 'beta')), 'levitate')
        self.assertEqual(self.ability(state, self.physical(state, 'alpha')), 'pressure')

    def test_entering_tracer_re_traces_and_takes_spikes(self):
        """The reviewer's case on a built world: the benched tracer enters over one Spikes layer against our Immunity."""
        world, _ = self.world(['', 'levitate', '', '', '', ''])
        p = self.physical(world.state, 'beta')
        before = world.state._replace(active=world.state.active.at[0, 1].set(p), spikes=world.state.spikes.at[0, 1].set(1))
        hp, maximum = int(before.hp[0, 1, p]), int(before.max_hp[0, 1, p])
        after, _ = entry.enter(before, 1, self.entry_table, eligible=j.asarray([True]))
        self.assertEqual(int(after.hp[0, 1, p]), hp - max(1, maximum // 8))      # grounded: Spikes hits
        self.assertEqual(ABILITIES[int(after.ability[0, 1, p])], 'immunity')       # Trace copies our active's Immunity
        # The stale world the builder used to make: the copy on the bench, so it floats over Spikes and never re-traces.
        stale = before._replace(ability=before.ability.at[0, 1, p].set(ABILITIES.index('levitate')))
        out, _ = entry.enter(stale, 1, self.entry_table, eligible=j.asarray([True]))
        self.assertEqual(int(out.hp[0, 1, p]), hp)
        self.assertEqual(ABILITIES[int(out.ability[0, 1, p])], 'levitate')

    def test_entering_tracer_with_a_stale_intimidate_does_not_lower_attack(self):
        world, _ = self.world(['', 'intimidate', '', '', '', ''])
        p = self.physical(world.state, 'beta')
        before = world.state._replace(active=world.state.active.at[0, 1].set(p))
        after, _ = entry.enter(before, 1, self.entry_table, eligible=j.asarray([True]))
        self.assertEqual(int(after.boosts[0, 0, 0, 0]), 0)                         # our active's Attack is untouched
        self.assertEqual(ABILITIES[int(after.ability[0, 1, p])], 'immunity')
        stale = before._replace(ability=before.ability.at[0, 1, p].set(ABILITIES.index('intimidate')))
        out, _ = entry.enter(stale, 1, self.entry_table, eligible=j.asarray([True]))
        self.assertEqual(int(out.boosts[0, 0, 0, 0]), -1)

    def test_transformed_switch_out_keeps_its_own_ability(self):
        world, _ = self.world(['', '', 'immunity', '', '', ''])
        p = self.physical(world.state, 'gamma')
        self.assertEqual(self.ability(world.state, p), 'limber')
        self.assertEqual(ABILITIES[int(world.state.base_ability[0, 1, p])], 'limber')


if __name__ == '__main__':
    unittest.main()
