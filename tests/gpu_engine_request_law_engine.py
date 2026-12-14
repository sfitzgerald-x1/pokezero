"""A small engine fixture for the request-law tests: one move table, and the five boundaries of the truth table.

The boundaries are reached with the engine's own step where the engine can reach them (one-sided
knock-out, Baton pause), and written directly only where a direct write is the boundary itself
(ordinary, double knock-out, terminal).
"""
from __future__ import annotations

import numpy as np

NAMES = ['_none', 'batonpass', 'pursuit', 'splash', 'struggle', 'tackle']
TYPES = ['_none', 'normal', 'fighting', 'flying', 'poison', 'ground', 'rock', 'bug', 'ghost', 'steel', 'fire',
         'water', 'grass', 'electric', 'psychic', 'ice', 'dragon', 'dark']


class Engine:
    def __init__(self):
        import jax.numpy as j
        from gpu_engine import baton, combat, effects, entry, items, pursuit, transition
        from gpu_engine.state import empty_state
        self.j, self.tr, self.empty = j, transition, empty_state
        meta = {'vocabulary': {'moves': NAMES, 'types': TYPES, 'abilities': ['_none'], 'items': ['_none'],
                               'species': ['_none']}}
        n = len(NAMES)
        self.table = transition.MoveTable(j.array([0, 0, 40, 0, 50, 400]), j.array([0, 1, 17, 1, 0, 1]),
            j.zeros(n, bool), j.full(n, 100), j.ones(n, bool), j.zeros(n, j.int32), j.ones((18, 18), j.int32),
            j.ones((18, 18), j.int32), j.array(4), effects=effects.from_metadata(meta), entry=entry.from_metadata(meta),
            items=items.from_metadata(meta), combat=combat.from_metadata(meta), pursuit=pursuit.from_metadata(meta),
            baton=baton.from_metadata(meta))

    def state(self, own='splash', foe='splash', hp=1000):
        j = self.j
        s = self.empty(1, seed=91)
        return s._replace(hp=j.full_like(s.hp, hp), max_hp=j.full_like(s.hp, 1000),
            stats=j.full_like(s.stats, 200).at[:, 0, :, 5].set(300), level=j.full_like(s.level, 73),
            pp=j.full_like(s.pp, 10),
            moves=j.full_like(s.moves, 3).at[:, 0, 0, 0].set(NAMES.index(own)).at[:, 1, 0, 0].set(NAMES.index(foe)),
            types=s.types.at[..., 0].set(1), done=j.zeros_like(s.done))

    def step(self, s, actions):
        return self.tr.step(s, self.j.array(actions, self.j.int32), self.table).state

    def boundaries(self):
        """name -> engine state at that boundary (batch of one)."""
        out = {'ordinary': self.state()}
        s = self.state()
        out['double_ko'] = s._replace(hp=s.hp.at[0, :, 0].set(0))
        s = self.state(foe='tackle', hp=1)
        s = s._replace(stats=s.stats.at[:, 1, :, 5].set(400))
        out['one_sided_ko'] = self.step(s, [[0, 0]])
        out['baton_pivot'] = self.step(self.state(own='batonpass', foe='pursuit'), [[0, 0]])
        s = self.state()
        out['terminal'] = s._replace(hp=s.hp.at[0, 0, 0].set(0), done=self.j.ones_like(s.done))
        return out

    def mask(self, s):
        """The raw production request mask (what the collectors pass to the encoder)."""
        return np.asarray(self.tr.action_mask(s, self.table))


def host(s):
    """The fields the request law reads, as host arrays."""
    return type('HostState', (), {k: np.asarray(getattr(s, k)) for k in ('hp', 'active', 'forced_switch', 'done')})
