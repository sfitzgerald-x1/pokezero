"""Named witnesses for the request law's surrogate: what the simulator requests, and what this engine does.

The law's raw forced flag (a pending forced switch, or a fainted active) stands in for the simulator's
switch flag at an engine boundary. The witnesses below hold it to the simulator's own rules (by source,
at both pins) and to this engine's boundaries (by stepping the engine):

* the switch flag is raised only for a side that can switch (successor pin), or for every fainted
  active (champion pin);
* a fainted active whose switch-out is already queued is not requested (successor pin only);
* a replacement chain re-requests the same side;
* a pause for a replacement keeps the other side's already-chosen action, so the waiting seat's input
  is ignored;
* a double knock-out requests both sides;
* a side with no Pokemon left ends the battle, and nothing is requested.
"""
from __future__ import annotations

import importlib.util
import os
from pathlib import Path
import re
import subprocess
import unittest

import numpy as np

from gpu_engine import request_law as law
from pokezero import replay_rules as rr


def _normalised(text):
    return re.sub(r'\s+', ' ', text)


# (revision, path, text, present)
SOURCE = (
    (rr.CHAMPION_REVISION, 'sim/battle.ts',
     'checkFainted() { for (const side of this.sides) { for (const pokemon of side.active) { if (pokemon.fainted) {', True),
    (rr.CHAMPION_REVISION, 'data/mods/gen3/scripts.ts', 'checkFainted()', False),
    (rr.SUCCESSOR_REVISION, 'sim/battle.ts',
     'checkFainted() { for (const side of this.sides) { if (!this.canSwitch(side)) continue;', True),
    (rr.SUCCESSOR_REVISION, 'data/mods/gen3/scripts.ts',
     '.filter(side => this.canSwitch(side)) .map(side => side.active.filter(pokemon => pokemon.fainted '
     '&& !queuedSwitchOuts.includes(pokemon)))', True),
    (rr.SUCCESSOR_REVISION, 'data/mods/gen3/scripts.ts',
     '// Gen 3 requests replacements one at a time when only one side has fainted pokemon', True),
)


def _roots():
    roots = {}
    for variable in ('POKEZERO_SHOWDOWN_ROOT', 'POKEZERO_ENGINE_SHOWDOWN_ROOT'):
        root = os.environ.get(variable)
        if not root or not Path(root).is_dir():
            continue
        try:
            head = subprocess.run(['git', '-C', root, 'rev-parse', 'HEAD'], check=True, capture_output=True,
                                  text=True, timeout=60).stdout.strip()
        except Exception:
            continue
        roots[head] = Path(root)
    return roots


class SimulatorSourceWitnesses(unittest.TestCase):
    def test_switch_flag_sources_at_both_pins(self):
        roots = _roots()
        checked = 0
        for revision, path, text, present in SOURCE:
            root = roots.get(revision)
            if root is None:
                continue
            body = _normalised((root / path).read_text())
            self.assertEqual(_normalised(text) in body, present, f'{revision[:8]} {path}: {text!r}')
            checked += 1
        if not checked:
            self.skipTest('no Showdown checkout at a described revision')


@unittest.skipUnless(importlib.util.find_spec('jax'), 'requires JAX')
class EngineBoundaryWitnesses(unittest.TestCase):
    def setUp(self):
        import jax.numpy as j
        from gpu_engine import baton, combat, effects, entry, items, pursuit, transition
        from gpu_engine.state import empty_state
        self.j, self.tr, self.empty = j, transition, empty_state
        self.names = ['_none', 'batonpass', 'pursuit', 'splash', 'struggle', 'tackle']
        types = ['_none', 'normal', 'fighting', 'flying', 'poison', 'ground', 'rock', 'bug', 'ghost', 'steel', 'fire',
                 'water', 'grass', 'electric', 'psychic', 'ice', 'dragon', 'dark']
        meta = {'vocabulary': {'moves': self.names, 'types': types, 'abilities': ['_none'],
                               'items': ['_none'], 'species': ['_none']}}
        n = len(self.names)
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
            moves=j.full_like(s.moves, 3).at[:, 0, 0, 0].set(self.names.index(own)).at[:, 1, 0, 0].set(self.names.index(foe)),
            types=s.types.at[..., 0].set(1), done=j.zeros_like(s.done))

    def step(self, s, actions):
        return self.tr.step(s, self.j.array(actions, self.j.int32), self.table).state

    def law(self, s):
        # Every field of the stepped state, so the law sees what the step left (including a suspended replacement).
        host = type('S', (), {k: np.asarray(v) for k, v in s._asdict().items() if k != 'keys'})
        requests = law.seat_requests(host, done=host.done, xp=np)
        mask = np.asarray(self.tr.action_mask(s, self.table))
        if not bool(host.done[0]):
            law.check_boundary(requests, mask, live=~host.done, xp=np)
        return requests

    def test_ordinary_boundary_requests_both(self):
        r = self.law(self.state())
        self.assertEqual((r.requested[0].tolist(), r.waiting[0].tolist()), ([True, True], [False, False]))

    def test_double_knock_out_requests_both_sides(self):
        s = self.state()
        s = s._replace(hp=s.hp.at[0, :, 0].set(0))
        r = self.law(s)
        self.assertEqual((r.requested[0].tolist(), r.forced[0].tolist()), ([True, True], [True, True]))

    def test_baton_pause_requests_the_passer_and_keeps_the_waiting_sides_chosen_action(self):
        paused = self.step(self.state(own='batonpass', foe='pursuit'), [[0, 0]])
        r = self.law(paused)
        self.assertEqual((r.requested[0].tolist(), r.waiting[0].tolist()), ([True, False], [False, True]))
        self.assertEqual(int(paused.queued_actor[0]), 1)
        # The waiting seat's input is not a decision: any action there gives the same resumed battle.
        a = self.step(paused, [[4, 0]])
        b = self.step(paused, [[4, 3]])
        for name in ('hp', 'pp', 'active', 'forced_switch', 'turn', 'keys'):
            np.testing.assert_array_equal(np.asarray(getattr(a, name)), np.asarray(getattr(b, name)), name)
        self.assertEqual(int(a.pp[0, 1, 0, 0]), 9)        # the foe's chosen Pursuit ran on resumption

    def test_one_sided_knock_out_requests_only_the_fainted_side(self):
        s = self.state(foe='tackle', hp=1)
        s = s._replace(stats=s.stats.at[:, 1, :, 5].set(400))      # the foe moves first and knocks out
        after = self.step(s, [[0, 0]])
        r = self.law(after)
        self.assertTrue(bool(np.asarray(after.hp)[0, 0, 0] <= 0))
        self.assertEqual((r.requested[0].tolist(), r.waiting[0].tolist()), ([True, False], [False, True]))

    def test_replacement_chain_requests_the_same_side_again(self):
        s = self.state()
        # The first side's active has fainted; its next entrant has 1 HP into one layer of Spikes.
        s = s._replace(hp=s.hp.at[0, 0, 0].set(0).at[0, 0, 1].set(1), spikes=s.spikes.at[0, 0].set(1))
        r = self.law(s)
        self.assertEqual(r.requested[0].tolist(), [True, False])
        after = self.step(s, [[4, 0]])                     # switch to party slot 1, which Spikes knocks out
        self.assertEqual(int(np.asarray(after.active)[0, 0]), 1)
        self.assertLessEqual(int(np.asarray(after.hp)[0, 0, 1]), 0)
        r = self.law(after)
        self.assertEqual((r.requested[0].tolist(), r.waiting[0].tolist()), ([True, False], [False, True]))

    def test_a_side_with_nothing_left_ends_the_battle_and_nothing_is_requested(self):
        s = self.state()
        s = s._replace(hp=s.hp.at[0, 0, :].set(0).at[0, 0, 1].set(1), spikes=s.spikes.at[0, 0].set(1))
        after = self.step(s, [[4, 0]])                     # the last Pokemon enters into Spikes and faints
        self.assertTrue(bool(np.asarray(after.done)[0]))
        r = self.law(after)
        self.assertEqual((r.requested[0].tolist(), r.waiting[0].tolist(), r.forced[0].tolist()),
                         ([False, False], [False, False], [False, False]))


if __name__ == '__main__':
    unittest.main()
