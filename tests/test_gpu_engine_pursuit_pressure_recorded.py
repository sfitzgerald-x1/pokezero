"""Recorded December-simulator kernel witness for Pursuit interception Pressure PP.

Replays the seeded recordings committed under tests/fixtures/pursuit_pressure/
(recorded by tests/fixtures/pursuit_pressure/generate.cjs on the verified December
Showdown checkout) through the real transition.initialize_with_public and
transition.step_with_public with real December belief tables. Compares BOTH
physical PP and the Pressure-holder observer's device-public PP ledger against
the recorded simulator values, plus near-miss non-Pressure controls (1 PP) and
byte-identical generator reproducibility.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import unittest

import numpy as np

from _showdown_root import engine_showdown_root
from gpu_engine.mechanics_pin import ENGINE_MECHANICS_REVISION

ROOT = Path(__file__).resolve().parents[1]
FIXTURE_DIR = Path(__file__).resolve().parent / 'fixtures' / 'pursuit_pressure'
GENERATOR = FIXTURE_DIR / 'generate.cjs'
FIXTURE_PATH = FIXTURE_DIR / 'pursuit_pressure_showdown.json'
POOL_METADATA_PATH = Path(__file__).resolve().parent / 'fixtures' / 'kernel_witness' / 'part1_pool_metadata.json'
POOL_METADATA_SHA256 = 'a0fb8906cfe15f15f6dd574be41745eb57b6b074ad197ef35667648f15c5813f'
NODE = os.environ.get('A_NODE') or os.environ.get('NODE') or shutil.which('node')
CASE_ORDER = ('pressure_ko', 'pressure_non_ko', 'non_pressure_ko', 'non_pressure_non_ko')


def _split(line):
    return line.split('|')[1:] if line.startswith('|') else []


def _pursuit_interception_fired(lines):
    """True when the recorded log carries a tagged [from] Pursuit interception move line."""
    for line in lines:
        parts = _split(line)
        if (len(parts) > 3 and parts[0] == 'move' and parts[2] == 'Pursuit'
                and any(re.search(r'\[from\]\s*(move:\s*)?Pursuit$', p) for p in parts[3:])):
            return True
    return False


def _pursuit_interception_ko_against_pressure(lines):
    """True when a tagged Pursuit interception KOs an opposing active whose owner channel announced Pressure."""
    pressure, intercepted_target = set(), None
    for line in lines:
        parts = _split(line)
        if not parts:
            continue
        if parts[0] == '-ability' and len(parts) > 2 and parts[2] == 'Pressure':
            pressure.add(parts[1])
        elif (len(parts) > 3 and parts[0] == 'move' and parts[2] == 'Pursuit'
                and any(re.search(r'\[from\]\s*(move:\s*)?Pursuit$', p) for p in parts[3:])):
            if parts[3] in pressure:
                intercepted_target = parts[3]
        elif parts[0] == 'faint' and len(parts) > 1 and parts[1] == intercepted_target:
            return True
    return False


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


@unittest.skipUnless(importlib.util.find_spec('jax'), 'requires JAX')
class PursuitPressureRecordedWitnessTests(unittest.TestCase):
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

        cls.jax, cls.j, cls.tr = jax, j, tr
        assert replay_rules.engine_rules().revision == ENGINE_MECHANICS_REVISION

        # Load and validate the committed December simulator fixture and pinned pool metadata.
        cls.fixture_bytes = FIXTURE_PATH.read_bytes()
        cls.fixture = json.loads(cls.fixture_bytes.decode('utf-8'))
        assert cls.fixture.get('schema') == 'pokezero.pursuit_pressure_witness.v1'
        assert ENGINE_MECHANICS_REVISION in cls.fixture.get('revisions', {})
        cls.rev_record = cls.fixture['revisions'][ENGINE_MECHANICS_REVISION]
        cls.cases = cls.rev_record['cases']
        assert tuple(cls.cases.keys()) == CASE_ORDER

        meta_bytes = POOL_METADATA_PATH.read_bytes()
        assert hashlib.sha256(meta_bytes).hexdigest() == POOL_METADATA_SHA256
        cls.metadata = json.loads(meta_bytes.decode('utf-8'))

        root = engine_showdown_root()
        assert public_moves.checkout_simulator_revision(root) == ENGINE_MECHANICS_REVISION
        real = load_gen3_randbat_source_cached(root)
        kept = sorted({'houndoom', 'suicune', 'snorlax', 'swampert', 'starmie', 'metagross', 'hariyama', 'blissey'})
        source = Gen3RandbatSource(
            RandbatSourceMetadata('gen3randombattle', 3, None, None, None, 'pursuit-rec-' + real.metadata.source_hash),
            {k: real.universes[k] for k in kept},
            move_metadata=real.move_metadata,
            species_metadata=real.species_metadata,
        )
        catalog = v4_encoder.compile_encoder(
            public_belief.compile_source(source),
            load_showdown_dex_cached(root),
            gen3_category_vocabulary(root, include_feature_pack_v4=True),
            checkpoint_sha256='a' * 64,
            feature_masks=CHAMPION_CONTRACT['feature_masks'],
            simulator_revision=ENGINE_MECHANICS_REVISION,
        )
        cls.belief_tables = obs.compile_tables(cls.metadata, catalog=catalog).belief
        cls.full_table = transition.tables_from_metadata(cls.metadata)
        cls.pursuit_engine_id = cls.metadata['vocabulary']['moves'].index('pursuit')
        cls.pursuit_public_id = int(np.asarray(cls.belief_tables.public_move)[cls.pursuit_engine_id])

        # Replay every recorded case's inputs through the real transition step in one batched call.
        b = len(CASE_ORDER)
        rows = [team for name in CASE_ORDER for team in cls.cases[name]['inputs']['rows']]
        pool = {
            k: np.asarray([[m[k] for m in team] for team in rows])
            for k in ('species', 'level', 'types', 'stats', 'moves', 'pp', 'item', 'ability',
                      'hidden_power_type', 'hidden_power_power')
        }
        state = transition.state_from_pool(pool, np.arange(len(rows)).reshape(b, 2), seed=0)
        hp = state.hp
        for lane, name in enumerate(CASE_ORDER):
            lead_hp = cls.cases[name]['inputs']['lead_hp']
            if lead_hp is not None:
                hp = hp.at[lane, 1, 0].set(lead_hp)
        state = state._replace(hp=hp)
        cls.initial_pp = np.asarray(state.pp)[:, 0, 0, 0].copy()

        actions = j.asarray([cls.cases[name]['inputs']['actions'] for name in CASE_ORDER], j.int32)
        chance = _neutral_chance(j, b)
        with jax.disable_jit():
            init = transition.initialize_with_public(state, cls.full_table, belief_tables=cls.belief_tables)
            cls.out = transition.step_with_public(
                init.state, actions, cls.full_table, init.trackers,
                belief_tables=cls.belief_tables, chance_inputs=chance,
            )
        cls.final_state = cls.out.step.state
        cls.final_trackers = cls.out.trackers
        cls.p2_view = tr.readout(cls.final_trackers, j.ones(b, j.int32))
        cls.p1_view = tr.readout(cls.final_trackers, j.zeros(b, j.int32))

    def _public_pursuit_uses(self, lane):
        moves = np.asarray(self.p2_view.revealed_moves)[lane, 0].tolist()
        uses = np.asarray(self.p2_view.move_pp_used)[lane, 0].tolist()
        self.assertIn(self.pursuit_public_id, moves)
        return uses[moves.index(self.pursuit_public_id)]

    def test_fixture_provenance_and_log_activation_predicates(self):
        prov = self.rev_record['provenance']
        self.assertEqual(prov['revision'], ENGINE_MECHANICS_REVISION)
        self.assertEqual(prov['root_head'], ENGINE_MECHANICS_REVISION)
        self.assertEqual(prov['tool'], 'tests/fixtures/pursuit_pressure/generate.cjs')
        self.assertTrue(prov['invocation'])
        self.assertFalse(_pursuit_interception_fired([]))
        self.assertFalse(_pursuit_interception_ko_against_pressure([]))

        for name in CASE_ORDER:
            case = self.cases[name]
            with self.subTest(case=name):
                cprov = case['provenance']
                self.assertEqual(cprov['revision'], ENGINE_MECHANICS_REVISION)
                self.assertEqual(cprov['root_head'], ENGINE_MECHANICS_REVISION)
                self.assertEqual(cprov['tool'], prov['tool'])
                self.assertEqual(cprov['seed'], case['seed'])
                self.assertTrue(_pursuit_interception_fired(case['lines']['p2']))
                self.assertEqual(
                    _pursuit_interception_ko_against_pressure(case['lines']['p2']),
                    name == 'pressure_ko',
                )

    def test_recorded_pursuit_cases_match_engine_physical_and_public_pp(self):
        """For every recorded case, both physical PP and p2's device-public PP ledger match the recorded simulator."""
        species_vocab = self.metadata['vocabulary']['species']
        for lane, name in enumerate(CASE_ORDER):
            case = self.cases[name]
            outcome = case['outcome']
            with self.subTest(case=name):
                # Physical PP remaining and PP spent match the recorded simulator's own request and moveSlot.
                recorded_pp_after = outcome['p1_request_pp']['pursuit']
                self.assertEqual(recorded_pp_after, outcome['p1_move_slot']['pp'])
                recorded_used = outcome['pursuer_used_pp']
                self.assertEqual(outcome['p1_move_slot']['maxpp'] - recorded_pp_after, recorded_used)

                engine_pp_after = int(self.final_state.pp[lane, 0, 0, 0])
                engine_phys_used = int(self.initial_pp[lane]) - engine_pp_after
                engine_pub_used = self._public_pursuit_uses(lane)

                self.assertEqual(engine_pp_after, recorded_pp_after)
                self.assertEqual(engine_phys_used, recorded_used)
                self.assertEqual(engine_pub_used, recorded_used)

                # Target faint/survival and incoming active match the recorded simulator.
                self.assertEqual(int(self.final_state.hp[lane, 1, 0]) == 0, outcome['target_fainted'])
                active_slot = int(self.final_state.active[lane, 1])
                active_species = species_vocab[int(self.final_state.species[lane, 1, active_slot])]
                self.assertEqual(active_species, outcome['p2_request_active'])

                # Tagged-line last-move semantics stay intact and owner-only Pressure is never leaked to p1.
                self.assertEqual(int(self.p2_view.last_moves[lane, 0]), -1)
                self.assertEqual(int(self.p1_view.ability[lane, 0]), 0)

    def test_near_miss_non_pressure_controls_read_one_and_discriminate_from_pressure_ko(self):
        """Near-miss non-Pressure controls (KO and non-KO) read 1 PP and discriminate from Pressure KO."""
        pressure_ko_used = self.cases['pressure_ko']['outcome']['pursuer_used_pp']
        for name in ('non_pressure_ko', 'non_pressure_non_ko'):
            lane = CASE_ORDER.index(name)
            outcome = self.cases[name]['outcome']
            with self.subTest(case=name):
                self.assertFalse(outcome['p2_channel_has_pressure_start'])
                self.assertEqual(outcome['pursuer_used_pp'], 1)
                self.assertNotEqual(outcome['pursuer_used_pp'], pressure_ko_used)
                self.assertEqual(int(self.initial_pp[lane]) - int(self.final_state.pp[lane, 0, 0, 0]), 1)
                self.assertEqual(self._public_pursuit_uses(lane), 1)

    @unittest.skipUnless(NODE, 'requires Node and verified December checkout')
    def test_generator_reproduces_committed_fixture_byte_identically(self):
        root = engine_showdown_root()
        regenerated = subprocess.run(
            [NODE, str(GENERATOR), str(root)],
            check=True,
            capture_output=True,
        ).stdout
        self.assertEqual(regenerated, self.fixture_bytes)


if __name__ == '__main__':
    unittest.main()
