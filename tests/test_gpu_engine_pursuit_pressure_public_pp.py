"""Pursuit interception Pressure PP parity between physical PP and device-public PP.

Exercises the real transition step (transition.initialize_with_public and transition.step_with_public)
with real December-revision belief tables (engine_device_observation.compile_tables) and compares
physical PP and the Pressure holder's observer public PP ledger against live December Showdown
battles on the same teams and choices:
- (a) Pursuit interception KO of a switching, low-HP Pressure holder: both physical and public PP = 2.
- (b) Same Pursuit interception without a KO (high HP): both physical and public PP = 2.
- (c) Control against a non-Pressure target (both KO and non-KO): both physical and public PP = 1.
Also checks that tagged-line last-move semantics (no public last_moves update, no public Choice lock)
and Transformed pursuer copied_pp_used accounting are preserved, and checks JIT parity.
"""
from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import unittest

import numpy as np

from _showdown_root import engine_showdown_root
from gpu_engine.mechanics_pin import ENGINE_MECHANICS_REVISION

ROOT = Path(__file__).resolve().parents[1]
NODE = os.environ.get('A_NODE') or os.environ.get('NODE') or shutil.which('node')

# Evaluate generate_teams.cjs's static Gen 3 metadata block without its team-generation loop.
METADATA_SCRIPT = (
    r"""const fs=require('fs'),vm=require('vm'),s=fs.readFileSync(process.argv[1],'utf8'),"""
    r"""start=s.indexOf('async function generate('),"""
    r"""body=s.slice(s.indexOf('{',start)+1,s.indexOf('  async function emit(',start)).split('\n')"""
    r""".filter(x=>!x.includes("const {Teams}")&&!x.includes('const rngPackage')).join('\n');"""
    r"""const code=s.slice(0,start)+'\nfunction metadata(root){'+body+"return {format:'gen3randombattle',"""
    r"""vocabulary,moves,type_chart:chart,stats_order:STATS};}\nJSON.stringify(metadata(ROOT))";"""
    r"""process.stdout.write(vm.runInNewContext(code,{require,ROOT:process.argv[2]}));"""
)

# Play seeded Gen 3 custom-game Pursuit interception battles on the December Showdown checkout,
# returning p1's physical PP drop, p2's post-turn HP/active state, p2's channel log lines,
# and each member's engine pool row (gpu_engine/team_rows.cjs).
BATTLE_SCRIPT = r"""
const path = require('node:path');
const [root, repo] = process.argv.slice(1);
const {Battle, extractChannelMessages} = require(path.join(root, 'dist/sim/battle.js'));
const rows = require(path.join(repo, 'gpu_engine/team_rows.cjs'));
const pool = rows.load(root);
const specs = JSON.parse(require('node:fs').readFileSync(0, 'utf8'));
const out = specs.map(spec => {
  const b = new Battle({formatid: 'gen3customgame', seed: spec.seed});
  spec.teams.forEach((team, s) => b.setPlayer('p' + (s + 1), {name: 'p' + (s + 1), team: team.map(x => ({...x}))}));
  if (spec.lead_hp != null) b.p2.active[0].hp = spec.lead_hp;
  const ppBefore = b.p1.active[0].moveSlots[0].pp;
  const p2Lead = b.p2.active[0];
  b.makeChoices('move 1', 'switch 2');
  const req1 = b.p1.activeRequest;
  const ppAfter = req1 && req1.active ? req1.active[0].moves[0].pp : b.p1.active[0].moveSlots[0].pp;
  const log = b.log.filter(l => !l.startsWith('|t:|'));
  const ch = extractChannelMessages(log.join('\n'), [1, 2]);
  const res = {
    name: spec.name,
    used_pp: ppBefore - ppAfter,
    target_hp: p2Lead.hp,
    target_fainted: !!p2Lead.fainted,
    p2_active: b.p2.active[0].species.id,
    p2_channel: ch[2],
    rows: spec.teams.map(team => team.map(set => rows.memberRow(pool.dex, pool.id, set))),
  };
  b.destroy();
  return res;
});
process.stdout.write(JSON.stringify(out));
"""


def _mon(species, ability, moves, *, item=''):
    return dict(
        species=species, name=species, ability=ability, moves=list(moves),
        level=100, evs={}, gender='M',
        ivs={'hp': 31, 'atk': 31, 'def': 31, 'spa': 31, 'spd': 31, 'spe': 31},
        nature='Serious', item=item,
    )


def _bench():
    return [
        _mon('Swampert', 'Torrent', ['Splash']),
        _mon('Starmie', 'Natural Cure', ['Splash']),
        _mon('Metagross', 'Clear Body', ['Splash']),
        _mon('Hariyama', 'Thick Fat', ['Splash']),
        _mon('Blissey', 'Natural Cure', ['Splash']),
    ]


SPECS = (
    dict(
        name='pressure_ko',
        seed=[1, 3, 5, 101],
        lead_hp=1,
        teams=[
            [_mon('Houndoom', 'Flash Fire', ['Pursuit', 'Splash'])] + _bench(),
            [_mon('Suicune', 'Pressure', ['Splash'])] + _bench(),
        ],
    ),
    dict(
        name='pressure_non_ko',
        seed=[2, 10, 18, 102],
        lead_hp=None,
        teams=[
            [_mon('Houndoom', 'Flash Fire', ['Pursuit', 'Splash'])] + _bench(),
            [_mon('Suicune', 'Pressure', ['Splash'])] + _bench(),
        ],
    ),
    dict(
        name='non_pressure_ko',
        seed=[3, 17, 31, 103],
        lead_hp=1,
        teams=[
            [_mon('Houndoom', 'Flash Fire', ['Pursuit', 'Splash'])] + _bench(),
            [_mon('Snorlax', 'Immunity', ['Splash'])] + _bench(),
        ],
    ),
    dict(
        name='non_pressure_non_ko',
        seed=[4, 24, 44, 104],
        lead_hp=None,
        teams=[
            [_mon('Houndoom', 'Flash Fire', ['Pursuit', 'Splash'])] + _bench(),
            [_mon('Snorlax', 'Immunity', ['Splash'])] + _bench(),
        ],
    ),
)


def _neutral_chance(j, batch):
    from gpu_engine import transition
    return transition.ChanceInputs(
        draws=j.zeros((batch, 2, 12), j.int32).at[:, :, 4].set(1).at[:, :, 5].set(7),
        phazing=j.zeros((batch, 2), j.int32),
        secondary=j.full((batch, 2), 99, j.int32),
        sleep_talk=j.zeros((batch, 2), j.int32),
        initial_tie=j.zeros((batch,), j.int32),
        entry_ties=j.zeros((batch, 2), j.int32),
        effect=j.zeros((batch, 2, 5), j.int32).at[:, :, 0].set(1).at[:, :, 1].set(7),
        shed_skin=j.full((batch, 2), 99, j.int32),
    )


@unittest.skipUnless(importlib.util.find_spec('jax') and NODE, 'requires JAX and Node')
class PursuitPressurePublicPPTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import jax
        import jax.numpy as j
        from pokezero import replay_rules
        from pokezero.dex import load_showdown_dex_cached
        from pokezero.randbat import Gen3RandbatSource, RandbatSourceMetadata, load_gen3_randbat_source_cached
        from pokezero.randbat_vocab import gen3_category_vocabulary
        from pokezero.recorded_mirror_roots import CHAMPION_CONTRACT
        from gpu_engine import (
            engine_device_observation as obs,
            engine_device_trackers as tr,
            public_belief,
            public_moves,
            transition,
            v4_encoder,
        )

        cls.jax, cls.j, cls.tr, cls.transition = jax, j, tr, transition
        root = engine_showdown_root()
        assert replay_rules.engine_rules().revision == ENGINE_MECHANICS_REVISION
        assert public_moves.checkout_simulator_revision(root) == ENGINE_MECHANICS_REVISION

        cls.metadata = json.loads(subprocess.check_output(
            [NODE, '-e', METADATA_SCRIPT, str(ROOT / 'gpu_engine/generate_teams.cjs'), str(root)],
            text=True,
        ))
        real = load_gen3_randbat_source_cached(root)
        kept = sorted({'houndoom', 'suicune', 'snorlax', 'swampert', 'starmie', 'metagross', 'hariyama', 'blissey'})
        cls.source = Gen3RandbatSource(
            RandbatSourceMetadata('gen3randombattle', 3, None, None, None, 'pursuit-pp-' + real.metadata.source_hash),
            {k: real.universes[k] for k in kept},
            move_metadata=real.move_metadata,
            species_metadata=real.species_metadata,
        )
        cls.catalog = v4_encoder.compile_encoder(
            public_belief.compile_source(cls.source),
            load_showdown_dex_cached(root),
            gen3_category_vocabulary(root, include_feature_pack_v4=True),
            checkpoint_sha256='a' * 64,
            feature_masks=CHAMPION_CONTRACT['feature_masks'],
            simulator_revision=ENGINE_MECHANICS_REVISION,
        )
        cls.obs_tables = obs.compile_tables(cls.metadata, catalog=cls.catalog)
        cls.belief_tables = cls.obs_tables.belief
        cls.full_table = transition.tables_from_metadata(cls.metadata)
        cls.pursuit_engine_id = cls.metadata['vocabulary']['moves'].index('pursuit')
        cls.pursuit_public_id = int(np.asarray(cls.belief_tables.public_move)[cls.pursuit_engine_id])

        # Play all four cases on the verified December Showdown checkout.
        cls.played = json.loads(subprocess.check_output(
            [NODE, '-e', BATTLE_SCRIPT, str(root), str(ROOT)],
            input=json.dumps(list(SPECS)),
            text=True,
        ))
        cls.by_name = {item['name']: (idx, item) for idx, item in enumerate(cls.played)}

        # Build the batched real-engine input from the exact same teams and step it through
        # transition.initialize_with_public + transition.step_with_public with full real tables
        # and December belief tables.
        rows = [team for item in cls.played for team in item['rows']]
        pool = {
            k: np.asarray([[m[k] for m in team] for team in rows])
            for k in ('species', 'level', 'types', 'stats', 'moves', 'pp', 'item', 'ability',
                      'hidden_power_type', 'hidden_power_power')
        }
        b = len(SPECS) + 2
        # Lanes 0..3 mirror the 4 December Showdown battles; lane 4 adds Choice Band on the pursuer
        # (for tagged Choice-lock parity) and lane 5 marks the pursuer Transformed (copied_pp_used).
        pair_indices = np.vstack([
            np.arange(len(rows)).reshape(len(SPECS), 2),
            np.array([[0, 1], [0, 1]]),
        ])
        state = transition.state_from_pool(pool, pair_indices, seed=0)
        hp = state.hp
        for idx, spec in enumerate(SPECS):
            if spec['lead_hp'] is not None:
                hp = hp.at[idx, 1, 0].set(spec['lead_hp'])
        hp = hp.at[4, 1, 0].set(1).at[5, 1, 0].set(1)
        band_id = cls.metadata['vocabulary']['items'].index('choiceband')
        item = state.item.at[4, 0, 0].set(band_id)
        state = state._replace(hp=hp, item=item)
        cls.initial_pp = np.asarray(state.pp)[:, 0, 0, 0].copy()

        actions = j.tile(j.asarray([[0, 4]], j.int32), (b, 1))
        chance = _neutral_chance(j, b)
        with jax.disable_jit():
            init = transition.initialize_with_public(state, cls.full_table, belief_tables=cls.belief_tables)
            tk = init.trackers._replace(transformed=init.trackers.transformed.at[5, 0, 0].set(True))
            cls.out = transition.step_with_public(
                init.state, actions, cls.full_table, tk,
                belief_tables=cls.belief_tables, chance_inputs=chance,
            )
        cls.final_state = cls.out.step.state
        cls.final_trackers = cls.out.trackers
        # Observer seat 1 knows its own active ability (including owner-only Pressure).
        cls.p2_view = tr.readout(cls.final_trackers, j.ones(b, j.int32))
        cls.p1_view = tr.readout(cls.final_trackers, j.zeros(b, j.int32))

    def _public_pursuit_uses(self, lane):
        moves = np.asarray(self.p2_view.revealed_moves)[lane, 0].tolist()
        uses = np.asarray(self.p2_view.move_pp_used)[lane, 0].tolist()
        self.assertIn(self.pursuit_public_id, moves)
        return uses[moves.index(self.pursuit_public_id)]

    def test_pursuit_interception_ko_against_pressure_charges_two_physical_and_public_pp(self):
        lane, sim = self.by_name['pressure_ko']
        # December Showdown simulator ground truth.
        self.assertTrue(sim['target_fainted'])
        self.assertEqual(sim['target_hp'], 0)
        self.assertEqual(sim['p2_active'], 'swampert')
        self.assertEqual(sim['used_pp'], 2)
        self.assertTrue(any(
            l.startswith('|move|p1a: Houndoom|Pursuit|p2a: Suicune|') and '[from]' in l and 'Pursuit' in l
            for l in sim['p2_channel']
        ))
        self.assertTrue(any(l.startswith('|faint|p2a: Suicune') for l in sim['p2_channel']))

        # Real engine step: physical PP and Pressure-owner's device-public PP both drop by 2.
        self.assertEqual(int(self.final_state.hp[lane, 1, 0]), 0)
        self.assertEqual(int(self.final_state.active[lane, 1]), 1)
        phys_used = int(self.initial_pp[lane]) - int(self.final_state.pp[lane, 0, 0, 0])
        self.assertEqual(phys_used, 2)
        self.assertEqual(phys_used, sim['used_pp'])
        self.assertEqual(self._public_pursuit_uses(lane), 2)
        # Tagged-line last-move semantics stay intact and Pressure is never publicly leaked to p1.
        self.assertEqual(int(self.p2_view.last_moves[lane, 0]), -1)
        self.assertEqual(int(self.p1_view.ability[lane, 0]), 0)

    def test_pursuit_interception_non_ko_against_pressure_charges_two_physical_and_public_pp(self):
        lane, sim = self.by_name['pressure_non_ko']
        self.assertFalse(sim['target_fainted'])
        self.assertGreater(sim['target_hp'], 0)
        self.assertEqual(sim['p2_active'], 'swampert')
        self.assertEqual(sim['used_pp'], 2)

        self.assertGreater(int(self.final_state.hp[lane, 1, 0]), 0)
        self.assertEqual(int(self.final_state.active[lane, 1]), 1)
        phys_used = int(self.initial_pp[lane]) - int(self.final_state.pp[lane, 0, 0, 0])
        self.assertEqual(phys_used, 2)
        self.assertEqual(phys_used, sim['used_pp'])
        self.assertEqual(self._public_pursuit_uses(lane), 2)
        self.assertEqual(int(self.p2_view.last_moves[lane, 0]), -1)
        self.assertEqual(int(self.p1_view.ability[lane, 0]), 0)

    def test_pursuit_interception_against_non_pressure_charges_one_physical_and_public_pp(self):
        for name, expect_ko in (('non_pressure_ko', True), ('non_pressure_non_ko', False)):
            with self.subTest(case=name):
                lane, sim = self.by_name[name]
                self.assertEqual(sim['target_fainted'], expect_ko)
                self.assertEqual(sim['p2_active'], 'swampert')
                self.assertEqual(sim['used_pp'], 1)

                if expect_ko:
                    self.assertEqual(int(self.final_state.hp[lane, 1, 0]), 0)
                else:
                    self.assertGreater(int(self.final_state.hp[lane, 1, 0]), 0)
                self.assertEqual(int(self.final_state.active[lane, 1]), 1)
                phys_used = int(self.initial_pp[lane]) - int(self.final_state.pp[lane, 0, 0, 0])
                self.assertEqual(phys_used, 1)
                self.assertEqual(phys_used, sim['used_pp'])
                self.assertEqual(self._public_pursuit_uses(lane), 1)
                self.assertEqual(int(self.p2_view.last_moves[lane, 0]), -1)

    def test_step_with_public_choice_band_and_transformed_pursuer(self):
        """Full-table step_with_public preserves tagged Choice lock (physical locks, public does not)
        and charges 2 copied_pp_used when a Transformed pursuer KOs a low-HP Pressure switcher."""
        # Lane 4: Choice Band pursuer KO vs 1-HP switching Pressure holder.
        self.assertEqual(int(self.final_state.hp[4, 1, 0]), 0)
        self.assertEqual(int(self.initial_pp[4]) - int(self.final_state.pp[4, 0, 0, 0]), 2)
        self.assertEqual(self._public_pursuit_uses(4), 2)
        self.assertEqual(int(self.p2_view.last_moves[4, 0]), -1)
        self.assertEqual(int(self.final_state.choice_move[4, 0, 0]), self.pursuit_engine_id)
        self.assertEqual(int(self.final_trackers.mon_features['choice_locked'][4, 0, 0]), 0)

        # Lane 5: Transformed pursuer KO vs 1-HP switching Pressure holder -> copied_pp_used = 2, pp_used = 0.
        self.assertEqual(int(self.final_state.hp[5, 1, 0]), 0)
        self.assertEqual(int(self.initial_pp[5]) - int(self.final_state.pp[5, 0, 0, 0]), 2)
        self.assertEqual(int(self.p2_view.move_pp_used[5, 0, 0]), 0)
        self.assertEqual(int(self.final_trackers.copied_pp_used[5, 0, 0]), 2)
        self.assertEqual(int(self.p2_view.last_moves[5, 0]), -1)

    def test_jitted_move_hook_target_hp_and_zero_control(self):
        """JIT-compiled move hook honours pre-hit target_hp on a post-KO state and rejects target_hp=0."""
        from gpu_engine import engine_device_public_hooks as h
        from gpu_engine.state import empty_state

        j = self.j
        pressure_id = self.metadata['vocabulary']['abilities'].index('pressure')
        houndoom_id = self.metadata['vocabulary']['species'].index('houndoom')
        suicune_id = self.metadata['vocabulary']['species'].index('suicune')
        s = empty_state(2)._replace(
            done=j.zeros(2, bool),
            species=j.zeros((2, 2, 6), j.int32).at[:, 0, 0].set(houndoom_id).at[:, 1, 0].set(suicune_id),
            level=j.full((2, 2, 6), 100, j.int32),
            hp=j.zeros((2, 2, 6), j.int32).at[:, 0, 0].set(200),
            max_hp=j.full((2, 2, 6), 200, j.int32),
            ability=j.zeros((2, 2, 6), j.int32).at[:, 1, 0].set(pressure_id),
        )
        # Post-hit state has foe HP = 0 on both lanes; lane 0 passes pre-hit target_hp = 1, lane 1 passes 0.
        @self.jax.jit
        def run(state, pre_hp):
            c = h.initialize(state, self.belief_tables)
            h.move(
                c, state, 0, j.full(2, self.pursuit_engine_id, j.int32), j.ones(2, bool),
                pp_use=True, from_tag=True, target_hp=pre_hp,
            )
            return self.tr.readout(c.trackers, j.ones(2, j.int32))

        view = run(s, j.asarray([1, 0], j.int32))
        self.assertEqual(np.asarray(view.move_pp_used)[:, 0, 0].tolist(), [2, 1])
        self.assertEqual(np.asarray(view.last_moves)[:, 0].tolist(), [-1, -1])


if __name__ == '__main__':
    unittest.main()
