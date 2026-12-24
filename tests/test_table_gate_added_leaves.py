"""Added-leaf snapshot schema identity, trusted historical fixture admission, path-bound extension digests, negative
controls, and immutable-record validator / introspective adversary tests for ``gpu_engine.table_gate``.

Separated from ``tests/test_table_gate.py`` so snapshot-compatibility and extension-digest coverage stays independent
of the job-binding / comparator tests. Needs no Showdown checkout.
"""
from __future__ import annotations

from collections import UserString, namedtuple
import json
from pathlib import Path
import tempfile
from types import MappingProxyType
import unittest
from unittest import mock

import numpy as np

from gpu_engine import table_gate as G
from gpu_engine.table_gate_world import World, discrete_snapshot_digest


def _encode_identity(obj):
    return np.frombuffer(json.dumps(obj, sort_keys=True).encode(), np.uint8)


_REGISTRY_ATTRS = (
    '_PRESCRIBED_ADDED_LEAVES',
    '_PRESCRIBED_SNAPSHOT_SCHEMAS',
    '_PRESCRIBED_TRUSTED_HISTORICAL_FIXTURES',
    'ADDED_LEAVES',
    'SNAPSHOT_SCHEMAS',
    'TRUSTED_HISTORICAL_FIXTURES',
    'LEGACY_SNAPSHOT_SCHEMA',
    'V2_SNAPSHOT_SCHEMA',
    'V3_SNAPSHOT_SCHEMA',
    'V4_SNAPSHOT_SCHEMA',
    'V5_SNAPSHOT_SCHEMA',
    'V6_SNAPSHOT_SCHEMA',
    'V7_SNAPSHOT_SCHEMA',
    'V8_SNAPSHOT_SCHEMA',
    'V9_SNAPSHOT_SCHEMA',
    'V10_SNAPSHOT_SCHEMA',
    'V11_SNAPSHOT_SCHEMA',
    'V12_SNAPSHOT_SCHEMA',
    'V13_SNAPSHOT_SCHEMA',
    'V14_SNAPSHOT_SCHEMA',
    'V15_SNAPSHOT_SCHEMA',
    'V16_SNAPSHOT_SCHEMA',
    'CURRENT_SNAPSHOT_SCHEMA',
)
_ORIGINAL_REGISTRY_OBJECTS = {attr: getattr(G, attr) for attr in _REGISTRY_ATTRS}


def _assert_registry_identities_restored():
    """Verify every registry global and prescription in ``gpu_engine.table_gate`` holds its exact original object."""
    for attr, orig in _ORIGINAL_REGISTRY_OBJECTS.items():
        cur = getattr(G, attr)
        if cur is not orig:
            raise AssertionError(
                f'gpu_engine.table_gate.{attr} was not restored to its original object identity '
                f'(got id={id(cur)}, expected id={id(orig)})'
            )
    G.validate_added_leaves(G.ADDED_LEAVES)
    G.validate_snapshot_schemas(G.SNAPSHOT_SCHEMAS, G.ADDED_LEAVES)
    G.validate_trusted_historical_fixtures(
        G.TRUSTED_HISTORICAL_FIXTURES, G.SNAPSHOT_SCHEMAS, G.ADDED_LEAVES)


def setUpModule():
    _assert_registry_identities_restored()
    unittest.addModuleCleanup(_assert_registry_identities_restored)


def tearDownModule():
    unittest.doModuleCleanups()


def _frozen(a):
    a.setflags(write=False)
    return a


NEUTRAL_SOURCE = _frozen(np.full((2, 2, 6), -1, np.int32))

# Independent spelling of the schema generations (not read back from the module under test).
V1 = 'pokezero.table_gate.snapshot.v1'
V2 = 'pokezero.table_gate.snapshot.v2'
V3 = 'pokezero.table_gate.snapshot.v3'
V4 = 'pokezero.table_gate.snapshot.v4'
V5 = 'pokezero.table_gate.snapshot.v5'
V6 = 'pokezero.table_gate.snapshot.v6'
V7 = 'pokezero.table_gate.snapshot.v7'
V8 = 'pokezero.table_gate.snapshot.v8'
V9 = 'pokezero.table_gate.snapshot.v9'
V10 = 'pokezero.table_gate.snapshot.v10'
V11 = 'pokezero.table_gate.snapshot.v11'
V12 = 'pokezero.table_gate.snapshot.v12'
V13 = 'pokezero.table_gate.snapshot.v13'
V14 = 'pokezero.table_gate.snapshot.v14'
V15 = 'pokezero.table_gate.snapshot.v15'
V16 = 'pokezero.table_gate.snapshot.v16'
V17 = 'pokezero.table_gate.snapshot.v17'
PR_LEAVES = ('state.queued_switch_target', 'state.queued_run_switch', 'state.attract_source')
# Gen 3 wave-1 state leaves (gpu_engine/state.py, after attract_source), in BattleState field order: (path, suffix).
# Every one is int32 with neutral fill 0.
WAVE1_LEAVES = (
    ('state.reflect_counter', (2,)),
    ('state.light_screen_counter', (2,)),
    ('state.safeguard_counter', (2,)),
    ('state.mist_counter', (2,)),
    ('state.random_power_draws', (2,)),
    ('state.residual_tie_draws', (8,)),
)
WAVE1_PATHS = tuple(path for path, _ in WAVE1_LEAVES)
WAVE1_FIELDS = tuple(path.split('.', 1)[1] for path in WAVE1_PATHS)
# Gen 3 wave-2 state leaf (gpu_engine/state.py, after residual_tie_draws): (path, suffix). int32 with neutral fill 0.
WAVE2_LEAVES = (
    ('state.multihit_draws', (2, 20)),
)
WAVE2_PATHS = tuple(path for path, _ in WAVE2_LEAVES)
WAVE2_FIELDS = tuple(path.split('.', 1)[1] for path in WAVE2_PATHS)
# Gen 3 wave-3 state leaves (gpu_engine/state.py, after multihit_draws; W08's five, then W12's one), in BattleState field
# order: (path, neutral fill). Every one is int32 with suffix (2,); only future_source has a non-zero neutral fill.
WAVE3_LEAVES = (
    ('state.future_counter', 0),
    ('state.future_move', 0),
    ('state.future_damage', 0),
    ('state.future_source', -1),
    ('state.delayed_accuracy_draws', 0),
    ('state.active_move_actions', 0),
)
WAVE3_PATHS = tuple(path for path, _ in WAVE3_LEAVES)
WAVE3_FIELDS = tuple(path.split('.', 1)[1] for path in WAVE3_PATHS)
# Gen 3 wave-4 state leaf (batch W16; gpu_engine/state.py, after active_move_actions). int32 with neutral fill 0.
WAVE4_LEAVES = (
    ('state.stockpile_layers', (2, 6)),
)
WAVE4_PATHS = tuple(path for path, _ in WAVE4_LEAVES)
WAVE4_FIELDS = tuple(path.split('.', 1)[1] for path in WAVE4_PATHS)
# Gen 3 wave-5 state leaves (batch W06; gpu_engine/state.py, after stockpile_layers), in BattleState field order:
# (path, suffix, neutral fill). All int32; bide_source's neutral is -1, every other leaf's 0.
W06_LEAVES = (
    ('state.locked_move', (2, 6, 5), 0),
    ('state.locked_counter', (2, 6, 5), 0),
    ('state.locked_aux', (2, 6, 5), 0),
    ('state.bide_damage', (2, 6), 0),
    ('state.bide_source', (2, 6), -1),
    ('state.locked_stamp', (2, 6, 5), 0),
    ('state.lock_clock', (2, 6), 0),
    ('state.charge_stamp', (2, 6), 0),
    ('state.recharge_stamp', (2, 6), 0),
    ('state.lock_fatigue_draws', (2,), 0),
)
W06_PATHS = tuple(path for path, _, _ in W06_LEAVES)
W06_FIELDS = tuple(path.split('.', 1)[1] for path in W06_PATHS)
# Gen 3 wave-6 (W19) state leaves (gpu_engine/state.py, after lock_fatigue_draws), in BattleState field order:
# the immutable constructor nature and the saved item_pick copy. Both int32 with neutral fill 0.
W19_LEAVES = (
    ('state.nature', (2, 6)),
    ('state.item_pick_draws', (2,)),
)
W19_PATHS = tuple(path for path, _ in W19_LEAVES)
W19_FIELDS = tuple(path.split('.', 1)[1] for path in W19_PATHS)
# Gen 3 wave-7 state leaves (gpu_engine/state.py, after item_pick_draws), in BattleState field order:
# W10 restrictions (3 leaves, fill 0), then W11 Lock-On (2 leaves, fills 0 and -1).
W10_LEAVES = (
    ('state.taunt_counter', (2, 6), 0),
    ('state.disable_counter', (2, 6), 0),
    ('state.disable_move', (2, 6), 0),
)
W10_PATHS = tuple(path for path, _, _ in W10_LEAVES)
W10_FIELDS = tuple(path.split('.', 1)[1] for path in W10_PATHS)
W11_LEAVES = (
    ('state.lock_on_counter', (2, 6), 0),
    ('state.lock_on_target', (2, 6), -1),
)
W11_PATHS = tuple(path for path, _, _ in W11_LEAVES)
W11_FIELDS = tuple(path.split('.', 1)[1] for path in W11_PATHS)
WAVE7_LEAVES = W10_LEAVES + W11_LEAVES
WAVE7_PATHS = W10_PATHS + W11_PATHS
WAVE7_FIELDS = W10_FIELDS + W11_FIELDS
# Gen 3 batch W17 state leaves (gpu_engine/state.py, after lock_on_target): (path, suffix), all int32. The two Fury Cutter
# leaves have neutral fill 0. party_order's fill is -1: an explicit UNAVAILABLE row, never the identity order.
W17_LEAVES = (
    ('state.fury_cutter_mult', (2, 6)),
    ('state.fury_cutter_turns', (2, 6)),
    ('state.party_order', (2, 6)),
)
W17_FILLS = {'state.fury_cutter_mult': 0, 'state.fury_cutter_turns': 0, 'state.party_order': -1}
W17_PATHS = tuple(path for path, _ in W17_LEAVES)
W17_FIELDS = tuple(path.split('.', 1)[1] for path in W17_PATHS)
# Gen 3 batch W21 state leaves (gpu_engine/state.py, after party_order): (path, suffix, fill), all int32.
W21_LEAVES = (
    ('state.quick_claw_draw', (), -1),
    ('state.held_extra_draws', (2, 15), 0),
)
W21_PATHS = tuple(path for path, _, _ in W21_LEAVES)
W21_FIELDS = tuple(path.split('.', 1)[1] for path in W21_PATHS)
# Gen 3 batch W18 state leaf (gpu_engine/state.py, after held_extra_draws): (path, suffix), int32 fill 0.
W18_LEAVES = (('state.crit_third_draws', (2, 6)),)
W18_PATHS = tuple(path for path, _ in W18_LEAVES)
W18_FIELDS = tuple(path.split('.', 1)[1] for path in W18_PATHS)
# Gen 3 batch W24 state leaf (gpu_engine/state.py, after crit_third_draws): persistent last_item, int32 fill 0.
W24_LEAVES = (('state.last_item', (2,)),)
W24_PATHS = tuple(path for path, _ in W24_LEAVES)
W24_FIELDS = tuple(path.split('.', 1)[1] for path in W24_PATHS)
# Gen 3 batch W26 state leaves (gpu_engine/state.py, after last_item): (path, suffix, dtype, fill).
W26_LEAVES = (
    ('state.mimic_restore', (2, 6, 4), 'int8', -1),
    ('state.pp_ups', (2, 6, 4), 'int8', 0),
    ('state.last_used_move', (2, 6), 'int32', 0),
    ('state.last_used_type', (2, 6), 'int8', 0),
    ('state.conversion_type_draws', (2,), 'int32', 0),
)
W26_PATHS = tuple(path for path, _, _, _ in W26_LEAVES)
W26_FIELDS = tuple(path.split('.', 1)[1] for path in W26_PATHS)
# Gen 3 batch W27 state leaf (gpu_engine/state.py, after conversion_type_draws): saved bounce_accuracy copy.
W27_LEAVES = (('state.bounce_accuracy_draws', (2,)),)
W27_PATHS = tuple(path for path, _ in W27_LEAVES)
W27_FIELDS = tuple(path.split('.', 1)[1] for path in W27_PATHS)
# Gen 3 batch W25 state leaves (gpu_engine/state.py, after bounce_accuracy_draws): attackedBy record + caller streams.
W25_LEAVES = (
    ('state.last_attacked_move', (2, 6), 'int32', 0),
    ('state.last_attacker', (2, 6), 'int32', -1),
    ('state.prev_attacked_move', (2, 6), 'int32', 0),
    ('state.prev_attacker', (2, 6), 'int32', -1),
    ('state.caller_pick_draws', (2,), 'int32', 0),
    ('state.metronome_draws', (2,), 'int32', 0),
)
W25_PATHS = tuple(path for path, _, _, _ in W25_LEAVES)
W25_FIELDS = tuple(path.split('.', 1)[1] for path in W25_PATHS)
# Gen 3 batch W24 (ruling C1): synthetic historical snapshots carry no turn/entry_pending/done, so zero eat/use history
# provenance is supplied by binding identity.metadata_sha256 to a vocabulary with no eaten or used item.
NO_EATEN_METADATA = {'vocabulary': {'items': ['_none', 'leftovers']}}
NO_EATEN_SHA = G.metadata_digest(NO_EATEN_METADATA)
# Omission sets of the historical generations on this head (each also omits every leaf added after it).
V16_OMITTED = tuple(sorted(W25_PATHS))
V15_OMITTED = tuple(sorted(W27_PATHS + V16_OMITTED))
V14_OMITTED = tuple(sorted(W26_PATHS + V15_OMITTED))
V13_OMITTED = tuple(sorted(W24_PATHS + V14_OMITTED))
V12_OMITTED = tuple(sorted(W18_PATHS + V13_OMITTED))
V11_OMITTED = tuple(sorted(W21_PATHS + V12_OMITTED))
V10_OMITTED = tuple(sorted(W17_PATHS + V11_OMITTED))
V9_OMITTED = tuple(sorted(W11_PATHS + V10_OMITTED))
V8_OMITTED = tuple(sorted(W10_PATHS + V9_OMITTED))
V7_OMITTED = tuple(sorted(W19_PATHS + V8_OMITTED))
V6_OMITTED = tuple(sorted(W06_PATHS + V7_OMITTED))
V5_OMITTED = tuple(sorted(WAVE4_PATHS + V6_OMITTED))
V4_OMITTED = tuple(sorted(WAVE3_PATHS + V5_OMITTED))
V3_OMITTED = tuple(sorted(WAVE2_PATHS + V4_OMITTED))
V2_OMITTED = tuple(sorted(WAVE1_PATHS + V3_OMITTED))
V1_OMITTED = tuple(sorted(PR_LEAVES + V2_OMITTED))
# Historical literals: the v1..v7 omission sets as the wave-6 head declared them (before wave 7's leaves).
WAVE6_HEAD_V1_OMITTED = tuple(sorted(PR_LEAVES + WAVE1_PATHS + WAVE2_PATHS + WAVE3_PATHS + WAVE4_PATHS + W06_PATHS + W19_PATHS))
WAVE6_HEAD_V2_OMITTED = tuple(sorted(WAVE1_PATHS + WAVE2_PATHS + WAVE3_PATHS + WAVE4_PATHS + W06_PATHS + W19_PATHS))
WAVE6_HEAD_V3_OMITTED = tuple(sorted(WAVE2_PATHS + WAVE3_PATHS + WAVE4_PATHS + W06_PATHS + W19_PATHS))
WAVE6_HEAD_V4_OMITTED = tuple(sorted(WAVE3_PATHS + WAVE4_PATHS + W06_PATHS + W19_PATHS))
WAVE6_HEAD_V5_OMITTED = tuple(sorted(WAVE4_PATHS + W06_PATHS + W19_PATHS))
WAVE6_HEAD_V6_OMITTED = tuple(sorted(W06_PATHS + W19_PATHS))
WAVE6_HEAD_V7_OMITTED = tuple(sorted(W19_PATHS))
# Historical literals: the v1..v6 omission sets as the wave-5 head declared them (before W19's leaves).
WAVE5_HEAD_V1_OMITTED = tuple(sorted(PR_LEAVES + WAVE1_PATHS + WAVE2_PATHS + WAVE3_PATHS + WAVE4_PATHS + W06_PATHS))
WAVE5_HEAD_V2_OMITTED = tuple(sorted(WAVE1_PATHS + WAVE2_PATHS + WAVE3_PATHS + WAVE4_PATHS + W06_PATHS))
WAVE5_HEAD_V3_OMITTED = tuple(sorted(WAVE2_PATHS + WAVE3_PATHS + WAVE4_PATHS + W06_PATHS))
WAVE5_HEAD_V4_OMITTED = tuple(sorted(WAVE3_PATHS + WAVE4_PATHS + W06_PATHS))
WAVE5_HEAD_V5_OMITTED = tuple(sorted(WAVE4_PATHS + W06_PATHS))
WAVE5_HEAD_V6_OMITTED = tuple(sorted(W06_PATHS))
# Historical literals: the v1..v4 omission sets as the wave-3 head declared them (before the wave-4 leaf).
WAVE3_HEAD_V1_OMITTED = tuple(sorted(PR_LEAVES + WAVE1_PATHS + WAVE2_PATHS + WAVE3_PATHS))
WAVE3_HEAD_V2_OMITTED = tuple(sorted(WAVE1_PATHS + WAVE2_PATHS + WAVE3_PATHS))
WAVE3_HEAD_V3_OMITTED = tuple(sorted(WAVE2_PATHS + WAVE3_PATHS))
WAVE3_HEAD_V4_OMITTED = tuple(sorted(WAVE3_PATHS))
# Historical literals: the v1..v5 omission sets as the wave-4 head declared them (before W06's lock leaves).
WAVE4_HEAD_V1_OMITTED = tuple(sorted(PR_LEAVES + WAVE1_PATHS + WAVE2_PATHS + WAVE3_PATHS + WAVE4_PATHS))
WAVE4_HEAD_V2_OMITTED = tuple(sorted(WAVE1_PATHS + WAVE2_PATHS + WAVE3_PATHS + WAVE4_PATHS))
WAVE4_HEAD_V3_OMITTED = tuple(sorted(WAVE2_PATHS + WAVE3_PATHS + WAVE4_PATHS))
WAVE4_HEAD_V4_OMITTED = tuple(sorted(WAVE3_PATHS + WAVE4_PATHS))
WAVE4_HEAD_V5_OMITTED = tuple(sorted(WAVE4_PATHS))
# Historical literals: the v1 and v2 omission sets as the wave-1 head declared them (before the wave-2 leaf existed).
WAVE1_HEAD_V1_OMITTED = tuple(sorted(PR_LEAVES + WAVE1_PATHS))
WAVE1_HEAD_V2_OMITTED = tuple(sorted(WAVE1_PATHS))
# Historical literals: the v1, v2 and v3 omission sets as the wave-2 head declared them (before the wave-3 leaves).
WAVE2_HEAD_V1_OMITTED = tuple(sorted(PR_LEAVES + WAVE1_PATHS + WAVE2_PATHS))
WAVE2_HEAD_V2_OMITTED = tuple(sorted(WAVE1_PATHS + WAVE2_PATHS))
WAVE2_HEAD_V3_OMITTED = tuple(sorted(WAVE2_PATHS))


def _wave1_arrays(batch=2):
    """Neutral (all-zero int32) wave-1 leaves for a ``batch``-row state, in field order."""
    return tuple(_frozen(np.zeros((batch,) + suffix, np.int32)) for _, suffix in WAVE1_LEAVES)


def _wave1_stored(step=0, batch=2):
    """Neutral wave-1 leaves as stored npz entries of one snapshot step."""
    return {f'{step}/{path}': np.zeros((batch,) + suffix, np.int32) for path, suffix in WAVE1_LEAVES}


def _wave2_arrays(batch=2):
    """Neutral (all-zero int32) wave-2 leaves for a ``batch``-row state, in field order."""
    return tuple(_frozen(np.zeros((batch,) + suffix, np.int32)) for _, suffix in WAVE2_LEAVES)


def _wave2_stored(step=0, batch=2):
    """Neutral wave-2 leaves as stored npz entries of one snapshot step."""
    return {f'{step}/{path}': np.zeros((batch,) + suffix, np.int32) for path, suffix in WAVE2_LEAVES}


def _wave3_arrays(batch=2):
    """Neutral wave-3 leaves (future_source -1, the others 0) for a ``batch``-row state, in field order."""
    return tuple(_frozen(np.full((batch, 2), fill, np.int32)) for _, fill in WAVE3_LEAVES)


def _wave3_stored(step=0, batch=2):
    """Neutral wave-3 leaves as stored npz entries of one snapshot step."""
    return {f'{step}/{path}': np.full((batch, 2), fill, np.int32) for path, fill in WAVE3_LEAVES}


def _wave4_arrays(batch=2):
    """Neutral (all-zero int32) wave-4 leaf for a ``batch``-row state, in field order."""
    return tuple(_frozen(np.zeros((batch,) + suffix, np.int32)) for _, suffix in WAVE4_LEAVES)


def _wave4_stored(step=0, batch=2):
    """Neutral wave-4 leaf as stored npz entries of one snapshot step."""
    return {f'{step}/{path}': np.zeros((batch,) + suffix, np.int32) for path, suffix in WAVE4_LEAVES}


def _w06_arrays(batch=2):
    """Neutral W06 leaves for a ``batch``-row state, in field order."""
    return tuple(_frozen(np.full((batch,) + suffix, fill, np.int32)) for _, suffix, fill in W06_LEAVES)


def _w06_stored(step=0, batch=2):
    """Neutral W06 leaves as stored npz entries of one snapshot step."""
    return {f'{step}/{path}': np.full((batch,) + suffix, fill, np.int32) for path, suffix, fill in W06_LEAVES}


def _w19_arrays(batch=2):
    """Neutral (all-zero int32) W19 leaves for a ``batch``-row state, in field order."""
    return tuple(_frozen(np.zeros((batch,) + suffix, np.int32)) for _, suffix in W19_LEAVES)


def _w19_stored(step=0, batch=2):
    """Neutral W19 leaves as stored npz entries of one snapshot step (present from v8 on)."""
    return {f'{step}/{path}': np.zeros((batch,) + suffix, np.int32) for path, suffix in W19_LEAVES}


def _w10_arrays(batch=2):
    """Neutral (all-zero int32) W10 leaves for a ``batch``-row state, in field order."""
    return tuple(_frozen(np.full((batch,) + suffix, fill, np.int32)) for _, suffix, fill in W10_LEAVES)


def _w10_stored(step=0, batch=2):
    """Neutral W10 leaves as stored npz entries of one snapshot step (present from v9 on)."""
    return {f'{step}/{path}': np.full((batch,) + suffix, fill, np.int32) for path, suffix, fill in W10_LEAVES}


def _w11_arrays(batch=2):
    """Neutral W11 Lock-On leaves for a ``batch``-row state, in field order (0 and -1)."""
    return tuple(_frozen(np.full((batch,) + suffix, fill, np.int32)) for _, suffix, fill in W11_LEAVES)


def _w11_stored(step=0, batch=2):
    """Neutral W11 leaves as stored npz entries of one snapshot step (present in current v10 only)."""
    return {f'{step}/{path}': np.full((batch,) + suffix, fill, np.int32) for path, suffix, fill in W11_LEAVES}


def _wave7_arrays(batch=2):
    return _w10_arrays(batch) + _w11_arrays(batch)


def _wave7_stored(step=0, batch=2):
    return {**_w10_stored(step, batch), **_w11_stored(step, batch)}


def _w17_arrays(batch=2):
    """The W17 leaves at their registered fills for a ``batch``-row state, in field order."""
    return tuple(_frozen(np.full((batch,) + suffix, W17_FILLS[path], np.int32)) for path, suffix in W17_LEAVES)


def _w17_stored(step=0, batch=2):
    """The W17 leaves at their registered fills as stored npz entries of one snapshot step."""
    return {f'{step}/{path}': np.full((batch,) + suffix, W17_FILLS[path], np.int32) for path, suffix in W17_LEAVES}


def _w21_arrays(batch=2):
    """The W21 leaves at their registered fills for a ``batch``-row state, in field order."""
    return tuple(_frozen(np.full((batch,) + suffix, fill, np.int32)) for _, suffix, fill in W21_LEAVES)


def _w21_stored(step=0, batch=2):
    """The W21 leaves at their registered fills as stored npz entries of one snapshot step."""
    return {f'{step}/{path}': np.full((batch,) + suffix, fill, np.int32) for path, suffix, fill in W21_LEAVES}


def _w18_arrays(batch=2):
    """The W18 leaf at its registered fill (0) for a batch-row state, in field order."""
    return tuple(_frozen(np.zeros((batch,) + suffix, np.int32)) for _, suffix in W18_LEAVES)


def _w18_stored(step=0, batch=2):
    """The W18 leaf at its registered fill (0) as stored npz entries of one snapshot step."""
    return {f'{step}/{path}': np.zeros((batch,) + suffix, np.int32) for path, suffix in W18_LEAVES}


def _w24_arrays(batch=2):
    """The W24 leaf at its registered fill (0) for a batch-row state, in field order."""
    return tuple(_frozen(np.zeros((batch,) + suffix, np.int32)) for _, suffix in W24_LEAVES)


def _w24_stored(step=0, batch=2):
    """The W24 leaf at its registered fill (0) as stored npz entries of one snapshot step."""
    return {f'{step}/{path}': np.zeros((batch,) + suffix, np.int32) for path, suffix in W24_LEAVES}


def _w26_arrays(batch=2):
    """The five W26 leaves at their registered fills for a batch-row state, in field order."""
    return tuple(_frozen(np.full((batch,) + suffix, fill, np.dtype(dtype))) for _, suffix, dtype, fill in W26_LEAVES)


def _w26_stored(step=0, batch=2):
    """The five W26 leaves at their registered fills as stored npz entries of one snapshot step."""
    return {f'{step}/{path}': np.full((batch,) + suffix, fill, np.dtype(dtype)) for path, suffix, dtype, fill in W26_LEAVES}


def _w27_arrays(batch=2):
    """The W27 bounce_accuracy_draws leaf at its registered fill 0 for a batch-row state."""
    return tuple(_frozen(np.zeros((batch,) + suffix, np.int32)) for _, suffix in W27_LEAVES)


def _w27_stored(step=0, batch=2):
    """The W27 bounce_accuracy_draws leaf at its registered fill 0 as a stored npz entry."""
    return {f'{step}/{path}': np.zeros((batch,) + suffix, np.int32) for path, suffix in W27_LEAVES}


def _w25_arrays(batch=2):
    return tuple(_frozen(np.full((batch,) + suffix, fill, np.dtype(dtype))) for _, suffix, dtype, fill in W25_LEAVES)


def _w25_stored(step=0, batch=2):
    return {f'{step}/{path}': np.full((batch,) + suffix, fill, np.dtype(dtype)) for path, suffix, dtype, fill in W25_LEAVES}


class SnapshotAddedLeavesTests(unittest.TestCase):
    """Snapshot schema identity (``SNAPSHOT_SCHEMAS``), trusted historical admission (``TRUSTED_HISTORICAL_FIXTURES``),
    full-path domain-separated extension digests (``_digest``, ``snapshot_digest``, ``discrete_snapshot_digest``),
    negative controls, and immutable-record validation for ``AddedLeaf``/``ADDED_LEAVES``,
    ``SnapshotSchema``/``SNAPSHOT_SCHEMAS``, and ``TrustedHistoricalFixture``/``TRUSTED_HISTORICAL_FIXTURES``."""

    def _templates(self):
        # attract_source (PR 3) and the Gen 3 wave-1, wave-2 and wave-3 leaves default to their neutral values so the
        # PR 2 cases below keep their three-leaf spelling.
        S = namedtuple('S', ('hp', 'queued_switch_target', 'queued_run_switch', 'attract_source') + WAVE1_FIELDS
                       + WAVE2_FIELDS + WAVE3_FIELDS + WAVE4_FIELDS + W06_FIELDS + W19_FIELDS + WAVE7_FIELDS + W17_FIELDS + W21_FIELDS + W18_FIELDS + W24_FIELDS + W26_FIELDS + W27_FIELDS + W25_FIELDS,
                       defaults=(NEUTRAL_SOURCE,) + _wave1_arrays(2) + _wave2_arrays(2) + _wave3_arrays(2)
                       + _wave4_arrays(2) + _w06_arrays(2) + _w19_arrays(2) + _wave7_arrays(2) + _w17_arrays(2) + _w21_arrays(2) + _w18_arrays(2) + _w24_arrays(2) + _w26_arrays(2) + _w27_arrays(2) + _w25_arrays(2))
        P = namedtuple('P', 'turn')
        state = S(np.ones((2, 2), np.int32), np.full((2, 2), -1, np.int32), np.zeros((2, 2), np.bool_))
        public = P(np.ones((2,), np.int32))
        return S, P, state, public

    def _historical_arrays(self, identity=None):
        header = {'schema': G.SCHEMA} if identity is None else identity
        return dict(
            steps=np.zeros(1, np.int32),
            requested=np.zeros((1, 2, 2), np.bool_),
            identity=_encode_identity(header),
            **{'0/state.hp': np.full((2, 2), 7, np.int32), '0/public.turn': np.full((2,), 3, np.int32)},
        )

    def test_historical_v1_loads_only_under_trusted_fixture_or_explicit_expected_schema(self):
        """Historical v1 loading is permitted ONLY under an externally established ``expected_schema`` or a trusted
        historical fixture whose byte-complete stored digest matches ``TRUSTED_HISTORICAL_FIXTURES``. General/unpinned
        calls require ``CURRENT_SNAPSHOT_SCHEMA`` by default."""
        _, _, state, public = self._templates()
        # 1. Explicit expected_schema=v1 admits both legacy header and explicit v1 stamp.
        for label, header in (
            ('legacy_header_only', {'schema': G.SCHEMA, 'games': 2, 'metadata_sha256': NO_EATEN_SHA}),
            ('explicit_v1', {'schema': G.SCHEMA, 'snapshot_schema': 'pokezero.table_gate.snapshot.v1', 'games': 2, 'metadata_sha256': NO_EATEN_SHA}),
        ):
            with self.subTest(label=label), tempfile.TemporaryDirectory() as d:
                path = Path(d) / f'{label}.npz'
                np.savez(path, **self._historical_arrays(header))
                with self.assertRaisesRegex(G.Refused, G.HISTORICAL_LAST_ITEM_REFUSAL):
                    G.load_snapshot(path, state, public, expected_schema='pokezero.table_gate.snapshot.v1')
                snap, ident = G.load_snapshot(path, state, public, expected_schema='pokezero.table_gate.snapshot.v1',
                                              world_metadata=NO_EATEN_METADATA)
                self.assertEqual(ident, header)
                self.assertEqual(snap.states[0].hp.tolist(), [[7, 7], [7, 7]])
                self.assertEqual(snap.states[0].queued_switch_target.dtype, np.dtype('int32'))
                self.assertEqual(snap.states[0].queued_switch_target.shape, (2, 2))
                self.assertEqual(snap.states[0].queued_switch_target.tolist(), [[-1, -1], [-1, -1]])
                self.assertEqual(snap.states[0].queued_run_switch.dtype, np.dtype('bool'))
                self.assertEqual(snap.states[0].queued_run_switch.shape, (2, 2))
                self.assertEqual(snap.states[0].queued_run_switch.tolist(), [[False, False], [False, False]])
                self.assertEqual(snap.publics[0].turn.tolist(), [3, 3])
        # 2. A file whose computed byte-complete digest is registered in TRUSTED_HISTORICAL_FIXTURES loads with default
        #    expected_schema=None without trusting its header alone.
        with tempfile.TemporaryDirectory() as d:
            arrays = self._historical_arrays({'schema': G.SCHEMA, 'games': 2, 'metadata_sha256': NO_EATEN_SHA})
            path = Path(d) / 'trusted_hist.npz'
            np.savez(path, **arrays)
            with np.load(path, allow_pickle=False) as loaded_npz:
                sha = G._stored_fixture_digest({k: loaded_npz[k] for k in loaded_npz.files})
            trusted_prescribed = ((sha, G.LEGACY_SNAPSHOT_SCHEMA),)
            trusted_reg = MappingProxyType({
                sha: G.make_trusted_historical_fixture(sha, G.LEGACY_SNAPSHOT_SCHEMA),
            })
            with mock.patch.multiple(
                G,
                _PRESCRIBED_TRUSTED_HISTORICAL_FIXTURES=trusted_prescribed,
                TRUSTED_HISTORICAL_FIXTURES=trusted_reg,
            ):
                snap, ident = G.load_snapshot(path, state, public, world_metadata=NO_EATEN_METADATA)
            _assert_registry_identities_restored()
            self.assertEqual(snap.states[0].queued_switch_target.tolist(), [[-1, -1], [-1, -1]])
            self.assertEqual(snap.states[0].queued_run_switch.tolist(), [[False, False], [False, False]])

    def test_downgrading_current_snapshot_to_historical_or_null_refuses(self):
        """Finding A negative controls: downgrading a current v2 snapshot (a) by deleting ``snapshot_schema`` AND ALL
        extension leaves, or (b) by substituting an explicit historical ``snapshot_schema`` (with or without deleting
        extension leaves), or (c) by writing explicit ``snapshot_schema: null``, MUST be refused against the default
        and against explicit ``expected_schema=CURRENT_SNAPSHOT_SCHEMA`` (and explicit ``null`` refuses even under
        ``expected_schema=LEGACY_SNAPSHOT_SCHEMA``)."""
        S, P, state_tpl, public_tpl = self._templates()
        live_state = S(
            np.full((2, 2), 9, np.int32),
            np.array([[2, -1], [-1, 4]], np.int32),
            np.array([[True, False], [False, True]], np.bool_),
        )
        live_public = P(np.full((2,), 5, np.int32))
        snap = G.Snapshot(np.zeros(1, np.int32), np.zeros((1, 2, 2), np.bool_), [live_state], [live_public])
        with tempfile.TemporaryDirectory() as d:
            cur_path = Path(d) / 'current.npz'
            G.save_snapshot(cur_path, snap, schema=G.SCHEMA, games=2)
            with np.load(cur_path, allow_pickle=False) as data:
                full = {k: data[k] for k in data.files}
            ext_keys = tuple(f'0/{p}' for p in PR_LEAVES + WAVE1_PATHS + WAVE2_PATHS + WAVE3_PATHS + WAVE4_PATHS + W06_PATHS + W19_PATHS + WAVE7_PATHS + W17_PATHS + W21_PATHS + W18_PATHS + W24_PATHS + W26_PATHS + W27_PATHS + W25_PATHS)
            for key in ext_keys:
                self.assertIn(key, full)
            stripped_arrays = {k: v for k, v in full.items() if k not in ext_keys}
            wave1_keys = tuple(f'0/{p}' for p in WAVE1_PATHS + WAVE2_PATHS + WAVE3_PATHS + WAVE4_PATHS + W06_PATHS + W19_PATHS + WAVE7_PATHS + W17_PATHS + W21_PATHS + W18_PATHS + W24_PATHS + W26_PATHS + W27_PATHS + W25_PATHS)
            v2_layout = {k: v for k, v in full.items() if k not in wave1_keys}
            wave2_keys = tuple(f'0/{p}' for p in WAVE2_PATHS + WAVE3_PATHS + WAVE4_PATHS + W06_PATHS + W19_PATHS + WAVE7_PATHS + W17_PATHS + W21_PATHS + W18_PATHS + W24_PATHS + W26_PATHS + W27_PATHS + W25_PATHS)
            v3_layout = {k: v for k, v in full.items() if k not in wave2_keys}
            wave3_keys = tuple(f'0/{p}' for p in WAVE3_PATHS + WAVE4_PATHS + W06_PATHS + W19_PATHS + WAVE7_PATHS + W17_PATHS + W21_PATHS + W18_PATHS + W24_PATHS + W26_PATHS + W27_PATHS + W25_PATHS)
            v4_layout = {k: v for k, v in full.items() if k not in wave3_keys}
            wave4_keys = tuple(f'0/{p}' for p in WAVE4_PATHS + W06_PATHS + W19_PATHS + WAVE7_PATHS + W17_PATHS + W21_PATHS + W18_PATHS + W24_PATHS + W26_PATHS + W27_PATHS + W25_PATHS)
            v5_layout = {k: v for k, v in full.items() if k not in wave4_keys}
            w06_keys = tuple(f'0/{p}' for p in W06_PATHS + W19_PATHS + WAVE7_PATHS + W17_PATHS + W21_PATHS + W18_PATHS + W24_PATHS + W26_PATHS + W27_PATHS + W25_PATHS)
            v6_layout = {k: v for k, v in full.items() if k not in w06_keys}
            w19_keys = tuple(f'0/{p}' for p in W19_PATHS + WAVE7_PATHS + W17_PATHS + W21_PATHS + W18_PATHS + W24_PATHS + W26_PATHS + W27_PATHS + W25_PATHS)
            v7_layout = {k: v for k, v in full.items() if k not in w19_keys}
            wave7_keys = tuple(f'0/{p}' for p in WAVE7_PATHS + W17_PATHS + W21_PATHS + W18_PATHS + W24_PATHS + W26_PATHS + W27_PATHS + W25_PATHS)
            v8_layout = {k: v for k, v in full.items() if k not in wave7_keys}
            w11_keys = tuple(f'0/{p}' for p in W11_PATHS + W17_PATHS + W21_PATHS + W18_PATHS + W24_PATHS + W26_PATHS + W27_PATHS + W25_PATHS)
            v9_layout = {k: v for k, v in full.items() if k not in w11_keys}
            w17_keys = tuple(f'0/{p}' for p in W17_PATHS + W21_PATHS + W18_PATHS + W24_PATHS + W26_PATHS + W27_PATHS + W25_PATHS)
            v10_layout = {k: v for k, v in full.items() if k not in w17_keys}
            w21_keys = tuple(f'0/{p}' for p in W21_PATHS + W18_PATHS + W24_PATHS + W26_PATHS + W27_PATHS + W25_PATHS)
            v11_layout = {k: v for k, v in full.items() if k not in w21_keys}
            w18_keys = tuple(f'0/{p}' for p in W18_PATHS + W24_PATHS + W26_PATHS + W27_PATHS + W25_PATHS)
            v12_layout = {k: v for k, v in full.items() if k not in w18_keys}
            w24_keys = tuple(f'0/{p}' for p in W24_PATHS + W26_PATHS + W27_PATHS + W25_PATHS)
            v13_layout = {k: v for k, v in full.items() if k not in w24_keys}
            w26_keys = tuple(f'0/{p}' for p in W26_PATHS + W27_PATHS + W25_PATHS)
            v14_layout = {k: v for k, v in full.items() if k not in w26_keys}
            w27_keys = tuple(f'0/{p}' for p in W27_PATHS + W25_PATHS)
            v15_layout = {k: v for k, v in full.items() if k not in w27_keys}
            w25_keys = tuple(f'0/{p}' for p in W25_PATHS)
            v16_layout = {k: v for k, v in full.items() if k not in w25_keys}

            # (d) Relabel a current snapshot as the preserved v2 generation (later leaves stripped, or retained)
            #     -> refused by default and by explicit expected_schema=v3..v9 (historical) or v10 (current).
            for label, base_map in (('explicit_v2_stripped', v2_layout), ('explicit_v2_with_leaves', full)):
                tampered = dict(base_map, identity=_encode_identity({
                    'schema': G.SCHEMA, 'games': 2, 'snapshot_schema': V2}))
                p_sub = Path(d) / f'{label}.npz'
                np.savez(p_sub, **tampered)
                for kw in ({}, {'expected_schema': V3}, {'expected_schema': V4}, {'expected_schema': V5},
                           {'expected_schema': V6}, {'expected_schema': V7}, {'expected_schema': V8},
                           {'expected_schema': V9}, {'expected_schema': V10}, {'expected_schema': V11}, {'expected_schema': V12}, {'expected_schema': V13}, {'expected_schema': V14}, {'expected_schema': V15}, {'expected_schema': V16}, {'expected_schema': V17}):
                    with self.subTest(attack=label, kw=kw):
                        with self.assertRaises(G.Refused) as caught:
                            G.load_snapshot(p_sub, state_tpl, public_tpl, **kw)
                        self.assertIn('historical downgrade refused', str(caught.exception))

            # (e) Relabel a current v17 snapshot as a preserved historical generation v3..v16
            #     (later leaves stripped, or retained) -> refused by default and by explicit expected_schema=v17.
            for label, base_map, claimed in (
                ('explicit_v3_stripped', v3_layout, V3), ('explicit_v3_with_leaf', full, V3),
                ('explicit_v4_stripped', v4_layout, V4), ('explicit_v4_with_leaves', full, V4),
                ('explicit_v5_stripped', v5_layout, V5), ('explicit_v5_with_leaves', full, V5),
                ('explicit_v6_stripped', v6_layout, V6), ('explicit_v6_with_leaves', full, V6),
                ('explicit_v7_stripped', v7_layout, V7), ('explicit_v7_with_leaves', full, V7),
                ('explicit_v8_stripped', v8_layout, V8), ('explicit_v8_with_leaves', full, V8),
                ('explicit_v9_stripped', v9_layout, V9), ('explicit_v9_with_leaves', full, V9),
                ('explicit_v10_stripped', v10_layout, V10), ('explicit_v10_with_leaves', full, V10),
                ('explicit_v11_stripped', v11_layout, V11), ('explicit_v11_with_leaves', full, V11),
                ('explicit_v12_stripped', v12_layout, V12), ('explicit_v12_with_leaves', full, V12),
                ('explicit_v13_stripped', v13_layout, V13), ('explicit_v13_with_leaves', full, V13),
                ('explicit_v14_stripped', v14_layout, V14), ('explicit_v14_with_leaves', full, V14),
                ('explicit_v15_stripped', v15_layout, V15), ('explicit_v15_with_leaves', full, V15),
                ('explicit_v16_stripped', v16_layout, V16), ('explicit_v16_with_leaves', full, V16),
            ):
                tampered = dict(base_map, identity=_encode_identity({
                    'schema': G.SCHEMA, 'games': 2, 'snapshot_schema': claimed}))
                p_sub = Path(d) / f'{label}.npz'
                np.savez(p_sub, **tampered)
                for kw in ({}, {'expected_schema': V17}):
                    with self.subTest(attack=label, kw=kw):
                        with self.assertRaises(G.Refused) as caught:
                            G.load_snapshot(p_sub, state_tpl, public_tpl, **kw)
                        self.assertIn('historical downgrade refused', str(caught.exception))

            # (a) Delete snapshot_schema stamp AND all extension leaves -> refused by default & explicit v3.
            downgrade_stripped = dict(stripped_arrays, identity=_encode_identity({'schema': G.SCHEMA, 'games': 2}))
            p_stripped = Path(d) / 'downgrade_stripped.npz'
            np.savez(p_stripped, **downgrade_stripped)
            for kw in ({}, {'expected_schema': G.CURRENT_SNAPSHOT_SCHEMA}):
                with self.subTest(attack='strip_stamp_and_all_ext', kw=kw):
                    with self.assertRaises(G.Refused) as caught:
                        G.load_snapshot(p_stripped, state_tpl, public_tpl, **kw)
                    self.assertIn('missing snapshot_schema stamp', str(caught.exception))

            # (b) Substitute explicit historical v1 stamp (both with leaves stripped and with leaves retained) -> refused.
            for label, base_map in (('explicit_v1_stripped', stripped_arrays), ('explicit_v1_with_leaves', full)):
                tampered = dict(base_map, identity=_encode_identity({
                    'schema': G.SCHEMA, 'games': 2, 'snapshot_schema': G.LEGACY_SNAPSHOT_SCHEMA}))
                p_sub = Path(d) / f'{label}.npz'
                np.savez(p_sub, **tampered)
                for kw in ({}, {'expected_schema': G.CURRENT_SNAPSHOT_SCHEMA}):
                    with self.subTest(attack=label, kw=kw):
                        with self.assertRaises(G.Refused) as caught:
                            G.load_snapshot(p_sub, state_tpl, public_tpl, **kw)
                        self.assertIn('historical downgrade refused', str(caught.exception))

            # (c) Explicit null snapshot_schema is distinct from missing stamp and ALWAYS refused, even under v1.
            for label, base_map in (('null_with_leaves', full), ('null_stripped', stripped_arrays)):
                tampered = dict(base_map, identity=_encode_identity({
                    'schema': G.SCHEMA, 'games': 2, 'snapshot_schema': None}))
                p_null = Path(d) / f'{label}.npz'
                np.savez(p_null, **tampered)
                for kw in ({}, {'expected_schema': G.CURRENT_SNAPSHOT_SCHEMA},
                           {'expected_schema': G.LEGACY_SNAPSHOT_SCHEMA}):
                    with self.subTest(attack=label, kw=kw):
                        with self.assertRaises(G.Refused) as caught:
                            G.load_snapshot(p_null, state_tpl, public_tpl, **kw)
                        self.assertIn('explicit null is refused', str(caught.exception))

    def test_save_snapshot_stamps_current_schema_and_round_trips(self):
        """``save_snapshot`` stamps ``CURRENT_SNAPSHOT_SCHEMA``, refuses non-current/malformed ``snapshot_schema``,
        and round-trips non-neutral values through ``load_snapshot`` and ``World.mismatches``."""
        S, P, state_tpl, public_tpl = self._templates()
        live_state = S(
            np.full((2, 2), 9, np.int32),
            np.array([[2, -1], [-1, 4]], np.int32),
            np.array([[True, False], [False, True]], np.bool_),
        )
        live_public = P(np.full((2,), 5, np.int32))
        snap = G.Snapshot(np.zeros(1, np.int32), np.zeros((1, 2, 2), np.bool_), [live_state], [live_public])
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'current.npz'
            G.save_snapshot(path, snap, schema=G.SCHEMA, games=2)
            with np.load(path, allow_pickle=False) as raw_data:
                raw_ident = json.loads(raw_data['identity'].tobytes())
            self.assertEqual(raw_ident.get('snapshot_schema'), V17)
            self.assertNotEqual(raw_ident.get('snapshot_schema'), V13)
            loaded, ident = G.load_snapshot(path, state_tpl, public_tpl)
            self.assertEqual(ident['snapshot_schema'], V17)
            self.assertEqual(ident['schema'], G.SCHEMA)
            self.assertEqual(loaded.states[0].hp.tolist(), [[9, 9], [9, 9]])
            self.assertEqual(loaded.states[0].queued_switch_target.tolist(), [[2, -1], [-1, 4]])
            self.assertEqual(loaded.states[0].queued_run_switch.tolist(), [[True, False], [False, True]])
            self.assertEqual(loaded.publics[0].turn.tolist(), [5, 5])
            with mock.patch.object(World, 'identity', classmethod(lambda cls: {'schema': G.SCHEMA, 'games': 2})):
                self.assertEqual(World.mismatches(ident), [])
            for field in WAVE1_FIELDS + WAVE2_FIELDS + WAVE4_FIELDS:
                self.assertEqual(getattr(loaded.states[0], field).dtype, np.dtype('int32'))
                self.assertFalse(getattr(loaded.states[0], field).any())
            for (_, fill), field in zip(WAVE3_LEAVES, WAVE3_FIELDS):
                self.assertEqual(getattr(loaded.states[0], field).dtype, np.dtype('int32'))
                self.assertEqual(getattr(loaded.states[0], field).tolist(), [[fill, fill], [fill, fill]])
            for (_, _, fill), field in zip(W06_LEAVES, W06_FIELDS):
                self.assertEqual(getattr(loaded.states[0], field).dtype, np.dtype('int32'))
                self.assertTrue((getattr(loaded.states[0], field) == fill).all(), field)
            for (_, suffix), field in zip(W19_LEAVES, W19_FIELDS):
                self.assertEqual(getattr(loaded.states[0], field).dtype, np.dtype('int32'))
                self.assertFalse(getattr(loaded.states[0], field).any(), field)
            for (_, suffix, fill), field in zip(WAVE7_LEAVES, WAVE7_FIELDS):
                self.assertEqual(getattr(loaded.states[0], field).dtype, np.dtype('int32'))
                self.assertTrue((getattr(loaded.states[0], field) == fill).all(), field)
            for path_w17, field in zip(W17_PATHS, W17_FIELDS):
                self.assertEqual(getattr(loaded.states[0], field).dtype, np.dtype('int32'))
                self.assertTrue((getattr(loaded.states[0], field) == W17_FILLS[path_w17]).all())
            for (_, suffix), field in zip(W18_LEAVES, W18_FIELDS):
                self.assertTrue((getattr(loaded.states[0], field) == 0).all())
            for (_, _, fill), field in zip(W21_LEAVES, W21_FIELDS):
                self.assertEqual(getattr(loaded.states[0], field).dtype, np.dtype('int32'))
                self.assertTrue((getattr(loaded.states[0], field) == fill).all(), field)
            for bad in (V1, V2, V3, V4, V5, V6, V7, V8, V9, V10, V11, V12, V13, V14, V15, V16, 'pokezero.table_gate.snapshot.unknown',
                        UserString(V12), UserString(V13), UserString(V14), UserString(V15), UserString(V16), UserString(V17), 2, None):
                with self.subTest(bad_schema=bad):
                    with self.assertRaises(G.Refused) as caught:
                        G.save_snapshot(Path(d) / 'bad.npz', snap, snapshot_schema=bad)
                    self.assertIn('snapshot_schema must be', str(caught.exception))

    def test_fixture_identity_compares_exact_primitive_types(self):
        """Rule 2b: World.mismatches compares each decoded identity field with exact keys and recursively exact
        primitive types before equality. A boolean for an integer, an integral float for an integer and an extra null
        key are mismatches; the exact header matches."""
        mine = {'schema': G.SCHEMA, 'games': 2, 'teams': [1, 23], 'metadata_sha256': 'a' * 64}
        with mock.patch.object(World, 'identity', classmethod(lambda cls: dict(mine))):
            self.assertEqual(World.mismatches(dict(mine)), [])
            self.assertEqual(World.mismatches(dict(mine, teams=[True, 23])), ['teams'])
            self.assertEqual(World.mismatches(dict(mine, teams=[1, 23.0])), ['teams'])
            self.assertEqual(World.mismatches(dict(mine, games=2.0)), ['games'])
            self.assertEqual(World.mismatches(dict(mine, games=True)), ['games'])
            self.assertEqual(World.mismatches(dict(mine, extra=None)), ['extra'])
            self.assertEqual(World.mismatches(dict(mine, teams=(1, 23))), ['teams'])
            missing = dict(mine); del missing['games']
            self.assertEqual(World.mismatches(missing), ['games'])

    def test_deleted_live_leaf_in_current_schema_snapshot_refuses(self):
        """Deleting any live leaf (extension or core) from a current-schema snapshot refuses."""
        S, P, state_tpl, public_tpl = self._templates()
        snap = G.Snapshot(
            np.zeros(1, np.int32),
            np.zeros((1, 2, 2), np.bool_),
            [S(np.full((2, 2), 7, np.int32), np.array([[1, -1], [-1, 3]], np.int32),
               np.array([[True, False], [False, False]], np.bool_))],
            [P(np.full((2,), 3, np.int32))],
        )
        with tempfile.TemporaryDirectory() as d:
            base_path = Path(d) / 'full.npz'
            G.save_snapshot(base_path, snap, schema=G.SCHEMA)
            with np.load(base_path, allow_pickle=False) as data:
                full = {k: data[k] for k in data.files}
            for deleted in (
                ('0/state.queued_switch_target',),
                ('0/state.queued_run_switch',),
                ('0/state.queued_switch_target', '0/state.queued_run_switch'),
                ('0/state.hp',),
                ('0/public.turn',),
                *((f'0/{p}',) for p in WAVE1_PATHS),
                tuple(f'0/{p}' for p in WAVE1_PATHS),
                *((f'0/{p}',) for p in WAVE2_PATHS),
                *((f'0/{p}',) for p in WAVE3_PATHS),
                *((f'0/{p}',) for p in WAVE4_PATHS),
                *((f'0/{p}',) for p in W06_PATHS),
                *((f'0/{p}',) for p in W19_PATHS),
                *((f'0/{p}',) for p in WAVE7_PATHS),
                *((f'0/{p}',) for p in W17_PATHS),
                *((f'0/{p}',) for p in W21_PATHS),
                *((f'0/{p}',) for p in W18_PATHS),
                *((f'0/{p}',) for p in W24_PATHS),
                *((f'0/{p}',) for p in W26_PATHS),
                *((f'0/{p}',) for p in W27_PATHS),
                *((f'0/{p}',) for p in W25_PATHS),
                tuple(f'0/{p}' for p in WAVE1_PATHS + WAVE2_PATHS + WAVE3_PATHS + WAVE4_PATHS + W06_PATHS + W19_PATHS + WAVE7_PATHS + W17_PATHS + W21_PATHS + W18_PATHS + W24_PATHS + W26_PATHS + W27_PATHS + W25_PATHS),
            ):
                with self.subTest(deleted=deleted):
                    tampered = {k: v for k, v in full.items() if k not in deleted}
                    out = Path(d) / f'del_{len(deleted)}_{deleted[0].replace("/", "_")}.npz'
                    np.savez(out, **tampered)
                    with self.assertRaises(G.Refused) as caught:
                        G.load_snapshot(out, state_tpl, public_tpl)
                    self.assertIn('missing required leaf', str(caught.exception))
                    self.assertIn(V17, str(caught.exception))
            # Core leaf deletion under explicit historical v1 also refuses.
            for missing_key in ('0/state.hp', '0/public.turn'):
                with self.subTest(v1_missing=missing_key):
                    arrays = self._historical_arrays()
                    del arrays[missing_key]
                    out = Path(d) / f'v1_del_{missing_key.replace("/", "_")}.npz'
                    np.savez(out, **arrays)
                    with self.assertRaises(G.Refused) as caught:
                        G.load_snapshot(out, state_tpl, public_tpl, expected_schema=G.LEGACY_SNAPSHOT_SCHEMA)
                    self.assertIn('missing required leaf', str(caught.exception))

    def test_partial_current_layout_and_unrecognised_schema_refuse(self):
        """A partial layout (one extension leaf present, another omitted) refuses under every schema, as do v2 leaves
        present under v1, mixed-step layouts, missing/unknown schema headers, extra leaves, and mismatched templates."""
        _, _, state_tpl, public_tpl = self._templates()
        one_qst = {'0/state.queued_switch_target': np.full((2, 2), -1, np.int32)}
        one_qrs = {'0/state.queued_run_switch': np.zeros((2, 2), np.bool_)}
        both = dict(one_qst, **one_qrs)
        src = {'0/state.attract_source': np.full((2, 2, 6), -1, np.int32)}
        w1 = _wave1_stored()
        w1_but_ties = {k: v for k, v in w1.items() if k != '0/state.residual_tie_draws'}
        one_reflect = {'0/state.reflect_counter': np.zeros((2, 2), np.int32)}
        w2 = _wave2_stored()
        w3 = _wave3_stored()
        w3_but_actions = {k: v for k, v in w3.items() if k != '0/state.active_move_actions'}
        one_future_source = {'0/state.future_source': np.full((2, 2), -1, np.int32)}
        w4 = _wave4_stored()
        w5 = _w06_stored()
        w5_but_fatigue = {k: v for k, v in w5.items() if k != '0/state.lock_fatigue_draws'}
        w6 = _w19_stored()
        w6_but_pick = {k: v for k, v in w6.items() if k != '0/state.item_pick_draws'}
        w7_10 = _w10_stored()
        w7_11 = _w11_stored()
        w7 = {**w7_10, **w7_11}
        w7_but_lock_on = {k: v for k, v in w7.items() if k != '0/state.lock_on_target'}
        w17 = _w17_stored()
        w17_but_order = {k: v for k, v in w17.items() if k != '0/state.party_order'}
        w21 = _w21_stored()
        w18 = _w18_stored()
        w24 = _w24_stored()
        w26 = _w26_stored()
        w27 = _w27_stored()
        w25 = _w25_stored()
        w21_but_held = {k: v for k, v in w21.items() if k != '0/state.held_extra_draws'}
        cases = [
            # The wave-1 generation v3 is historical on this head: its cases load only under explicit expected_schema.
            ('v3_only_qst', {'schema': G.SCHEMA, 'snapshot_schema': V3},
             dict(one_qst, **src, **w1), {'expected_schema': V3}, 'missing required leaf 0/state.queued_run_switch'),
            ('v3_only_qrs', {'schema': G.SCHEMA, 'snapshot_schema': V3},
             dict(one_qrs, **src, **w1), {'expected_schema': V3}, 'missing required leaf 0/state.queued_switch_target'),
            ('v3_without_wave1', {'schema': G.SCHEMA, 'snapshot_schema': V3},
             dict(both, **src), {'expected_schema': V3}, 'missing required leaf 0/state.light_screen_counter'),
            ('v3_without_residual_ties', {'schema': G.SCHEMA, 'snapshot_schema': V3},
             dict(both, **src, **w1_but_ties), {'expected_schema': V3}, 'missing required leaf 0/state.residual_tie_draws'),
            ('v3_by_default', {'schema': G.SCHEMA, 'snapshot_schema': V3},
             dict(both, **src, **w1), {}, 'historical downgrade refused'),
            ('v3_with_multihit', {'schema': G.SCHEMA, 'snapshot_schema': V3},
             dict(both, **src, **w1, **w2), {'expected_schema': V3}, 'partial or mismatched layout'),
            # The wave-2 generation v4 is historical on this head too.
            ('v4_only_qst', {'schema': G.SCHEMA, 'snapshot_schema': V4},
             dict(one_qst, **src, **w1, **w2), {'expected_schema': V4}, 'missing required leaf 0/state.queued_run_switch'),
            ('v4_only_qrs', {'schema': G.SCHEMA, 'snapshot_schema': V4},
             dict(one_qrs, **src, **w1, **w2), {'expected_schema': V4}, 'missing required leaf 0/state.queued_switch_target'),
            ('v4_without_wave1', {'schema': G.SCHEMA, 'snapshot_schema': V4},
             dict(both, **src, **w2), {'expected_schema': V4}, 'missing required leaf 0/state.light_screen_counter'),
            ('v4_without_residual_ties', {'schema': G.SCHEMA, 'snapshot_schema': V4},
             dict(both, **src, **w1_but_ties, **w2), {'expected_schema': V4},
             'missing required leaf 0/state.residual_tie_draws'),
            ('v4_without_multihit', {'schema': G.SCHEMA, 'snapshot_schema': V4},
             dict(both, **src, **w1), {'expected_schema': V4}, 'missing required leaf 0/state.multihit_draws'),
            ('v4_by_default', {'schema': G.SCHEMA, 'snapshot_schema': V4},
             dict(both, **src, **w1, **w2), {}, 'historical downgrade refused'),
            ('v4_with_one_wave3_leaf', {'schema': G.SCHEMA, 'snapshot_schema': V4},
             dict(both, **src, **w1, **w2, **one_future_source), {'expected_schema': V4}, 'partial or mismatched layout'),
            ('v4_with_all_wave3_leaves', {'schema': G.SCHEMA, 'snapshot_schema': V4},
             dict(both, **src, **w1, **w2, **w3), {'expected_schema': V4}, 'partial or mismatched layout'),
            # The wave-3 generation v5 is historical on this head too.
            ('v5_by_default', {'schema': G.SCHEMA, 'snapshot_schema': V5},
             dict(both, **src, **w1, **w2, **w3), {}, 'historical downgrade refused'),
            ('v5_without_actions_explicit', {'schema': G.SCHEMA, 'snapshot_schema': V5},
             dict(both, **src, **w1, **w2, **w3_but_actions), {'expected_schema': V5},
             'missing required leaf 0/state.active_move_actions'),
            ('v5_with_stockpile', {'schema': G.SCHEMA, 'snapshot_schema': V5},
             dict(both, **src, **w1, **w2, **w3, **w4), {'expected_schema': V5}, 'partial or mismatched layout'),
            # The wave-4 generation v6 is historical on this head too.
            ('v6_by_default', {'schema': G.SCHEMA, 'snapshot_schema': V6},
             dict(both, **src, **w1, **w2, **w3, **w4), {}, 'historical downgrade refused'),
            ('v6_without_stockpile_explicit', {'schema': G.SCHEMA, 'snapshot_schema': V6},
             dict(both, **src, **w1, **w2, **w3), {'expected_schema': V6},
             'missing required leaf 0/state.stockpile_layers'),
            ('v6_with_w06', {'schema': G.SCHEMA, 'snapshot_schema': V6},
             dict(both, **src, **w1, **w2, **w3, **w4, **w5), {'expected_schema': V6}, 'partial or mismatched layout'),
            # The wave-5 generation v7 is historical on this head too.
            ('v7_by_default', {'schema': G.SCHEMA, 'snapshot_schema': V7},
             dict(both, **src, **w1, **w2, **w3, **w4, **w5), {}, 'historical downgrade refused'),
            ('v7_without_lock_fatigue_explicit', {'schema': G.SCHEMA, 'snapshot_schema': V7},
             dict(both, **src, **w1, **w2, **w3, **w4, **w5_but_fatigue), {'expected_schema': V7},
             'missing required leaf 0/state.lock_fatigue_draws'),
            ('v7_with_w19', {'schema': G.SCHEMA, 'snapshot_schema': V7},
             dict(both, **src, **w1, **w2, **w3, **w4, **w5, **w6), {'expected_schema': V7}, 'partial or mismatched layout'),
            # The wave-6 generation v8 and W10 generation v9 are historical on this head too.
            ('v8_by_default', {'schema': G.SCHEMA, 'snapshot_schema': V8},
             dict(both, **src, **w1, **w2, **w3, **w4, **w5, **w6), {}, 'historical downgrade refused'),
            ('v8_without_item_pick_explicit', {'schema': G.SCHEMA, 'snapshot_schema': V8},
             dict(both, **src, **w1, **w2, **w3, **w4, **w5, **w6_but_pick), {'expected_schema': V8},
             'missing required leaf 0/state.item_pick_draws'),
            ('v8_with_w10', {'schema': G.SCHEMA, 'snapshot_schema': V8},
             dict(both, **src, **w1, **w2, **w3, **w4, **w5, **w6, **w7_10), {'expected_schema': V8},
             'partial or mismatched layout'),
            ('v9_by_default', {'schema': G.SCHEMA, 'snapshot_schema': V9},
             dict(both, **src, **w1, **w2, **w3, **w4, **w5, **w6, **w7_10), {}, 'historical downgrade refused'),
            ('v9_with_w11', {'schema': G.SCHEMA, 'snapshot_schema': V9},
             dict(both, **src, **w1, **w2, **w3, **w4, **w5, **w6, **w7), {'expected_schema': V9},
             'partial or mismatched layout'),
            # The wave-7 generation v10 is historical on this head.
            ('v10_by_default', {'schema': G.SCHEMA, 'snapshot_schema': V10},
             dict(both, **src, **w1, **w2, **w3, **w4, **w5, **w6, **w7), {}, 'historical downgrade refused'),
            ('v10_with_w17', {'schema': G.SCHEMA, 'snapshot_schema': V10},
             dict(both, **src, **w1, **w2, **w3, **w4, **w5, **w6, **w7, **w17), {'expected_schema': V10},
             'partial or mismatched layout'),
            # The W17 generation v11 is historical on this head.
            ('v11_by_default', {'schema': G.SCHEMA, 'snapshot_schema': V11},
             dict(both, **src, **w1, **w2, **w3, **w4, **w5, **w6, **w7, **w17), {}, 'historical downgrade refused'),
            ('v11_with_w21', {'schema': G.SCHEMA, 'snapshot_schema': V11},
             dict(both, **src, **w1, **w2, **w3, **w4, **w5, **w6, **w7, **w17, **w21), {'expected_schema': V11},
             'partial or mismatched layout'),
            # The W21 generation v12 is historical on this head.
            ('v12_by_default', {'schema': G.SCHEMA, 'snapshot_schema': V12},
             dict(both, **src, **w1, **w2, **w3, **w4, **w5, **w6, **w7, **w17, **w21), {}, 'historical downgrade refused'),
            ('v12_with_w18', {'schema': G.SCHEMA, 'snapshot_schema': V12},
             dict(both, **src, **w1, **w2, **w3, **w4, **w5, **w6, **w7, **w17, **w21, **w18), {'expected_schema': V12},
             '0/state.crit_third_draws is present (partial or mismatched layout)'),
            # The W18 generation v13 is historical on this head.
            ('v13_by_default', {'schema': G.SCHEMA, 'snapshot_schema': V13},
             dict(both, **src, **w1, **w2, **w3, **w4, **w5, **w6, **w7, **w17, **w21, **w18), {}, 'historical downgrade refused'),
            ('v13_with_w24', {'schema': G.SCHEMA, 'snapshot_schema': V13},
             dict(both, **src, **w1, **w2, **w3, **w4, **w5, **w6, **w7, **w17, **w21, **w18, **w24), {'expected_schema': V13},
             'partial or mismatched layout'),
            # The W24 generation v14 is historical on this head.
            ('v14_by_default', {'schema': G.SCHEMA, 'snapshot_schema': V14},
             dict(both, **src, **w1, **w2, **w3, **w4, **w5, **w6, **w7, **w17, **w21, **w18, **w24), {}, 'historical downgrade refused'),
            ('v14_with_w26', {'schema': G.SCHEMA, 'snapshot_schema': V14},
             dict(both, **src, **w1, **w2, **w3, **w4, **w5, **w6, **w7, **w17, **w21, **w18, **w24, **w26), {'expected_schema': V14},
             'partial or mismatched layout'),
            # The W26 generation v15 is historical on this head.
            ('v15_by_default', {'schema': G.SCHEMA, 'snapshot_schema': V15},
             dict(both, **src, **w1, **w2, **w3, **w4, **w5, **w6, **w7, **w17, **w21, **w18, **w24, **w26), {}, 'historical downgrade refused'),
            ('v15_with_w27', {'schema': G.SCHEMA, 'snapshot_schema': V15},
             dict(both, **src, **w1, **w2, **w3, **w4, **w5, **w6, **w7, **w17, **w21, **w18, **w24, **w26, **w27), {'expected_schema': V15},
             'partial or mismatched layout'),
            # The W27 generation v16 is historical on this head.
            ('v16_by_default', {'schema': G.SCHEMA, 'snapshot_schema': V16},
             dict(both, **src, **w1, **w2, **w3, **w4, **w5, **w6, **w7, **w17, **w21, **w18, **w24, **w26, **w27), {}, 'historical downgrade refused'),
            ('v16_with_w25', {'schema': G.SCHEMA, 'snapshot_schema': V16},
             dict(both, **src, **w1, **w2, **w3, **w4, **w5, **w6, **w7, **w17, **w21, **w18, **w24, **w26, **w27, **w25), {'expected_schema': V16},
             'partial or mismatched layout'),
            # The current generation v17.
            ('v17_only_qst', {'schema': G.SCHEMA, 'snapshot_schema': V17},
             dict(one_qst, **src, **w1, **w2, **w3, **w4, **w5, **w6, **w7, **w17, **w21, **w18, **w24, **w26, **w27, **w25), {}, 'missing required leaf 0/state.queued_run_switch'),
            ('v17_only_qrs', {'schema': G.SCHEMA, 'snapshot_schema': V17},
             dict(one_qrs, **src, **w1, **w2, **w3, **w4, **w5, **w6, **w7, **w17, **w21, **w18, **w24, **w26, **w27, **w25), {}, 'missing required leaf 0/state.queued_switch_target'),
            ('v17_without_wave1', {'schema': G.SCHEMA, 'snapshot_schema': V17},
             dict(both, **src, **w2, **w3, **w4, **w5, **w6, **w7, **w17, **w21, **w18, **w24, **w26, **w27, **w25), {}, 'missing required leaf 0/state.light_screen_counter'),
            ('v17_without_residual_ties', {'schema': G.SCHEMA, 'snapshot_schema': V17},
             dict(both, **src, **w1_but_ties, **w2, **w3, **w4, **w5, **w6, **w7, **w17, **w21, **w18, **w24, **w26, **w27, **w25), {}, 'missing required leaf 0/state.residual_tie_draws'),
            ('v17_without_multihit', {'schema': G.SCHEMA, 'snapshot_schema': V17},
             dict(both, **src, **w1, **w3, **w4, **w5, **w6, **w7, **w17, **w21, **w18, **w24, **w26, **w27, **w25), {}, 'missing required leaf 0/state.multihit_draws'),
            ('v17_without_actions', {'schema': G.SCHEMA, 'snapshot_schema': V17},
             dict(both, **src, **w1, **w2, **w3_but_actions, **w4, **w5, **w6, **w7, **w17, **w21, **w18, **w24, **w26, **w27, **w25), {}, 'missing required leaf 0/state.active_move_actions'),
            ('v17_without_stockpile', {'schema': G.SCHEMA, 'snapshot_schema': V17},
             dict(both, **src, **w1, **w2, **w3, **w5, **w6, **w7, **w17, **w21, **w18, **w24, **w26, **w27, **w25), {}, 'missing required leaf 0/state.stockpile_layers'),
            ('v17_without_lock_fatigue', {'schema': G.SCHEMA, 'snapshot_schema': V17},
             dict(both, **src, **w1, **w2, **w3, **w4, **w5_but_fatigue, **w6, **w7, **w17, **w21, **w18, **w24, **w26, **w27, **w25), {}, 'missing required leaf 0/state.lock_fatigue_draws'),
            ('v17_without_item_pick', {'schema': G.SCHEMA, 'snapshot_schema': V17},
             dict(both, **src, **w1, **w2, **w3, **w4, **w5, **w6_but_pick, **w7, **w17, **w21, **w18, **w24, **w26, **w27, **w25), {}, 'missing required leaf 0/state.item_pick_draws'),
            ('v17_without_lock_on', {'schema': G.SCHEMA, 'snapshot_schema': V17},
             dict(both, **src, **w1, **w2, **w3, **w4, **w5, **w6, **w7_but_lock_on, **w17, **w21, **w18, **w24, **w26, **w27, **w25), {}, 'missing required leaf 0/state.lock_on_target'),
            ('v17_without_party_order', {'schema': G.SCHEMA, 'snapshot_schema': V17},
             dict(both, **src, **w1, **w2, **w3, **w4, **w5, **w6, **w7, **w17_but_order, **w21, **w18, **w24, **w26, **w27, **w25), {}, 'missing required leaf 0/state.party_order'),
            ('v17_without_held_extra', {'schema': G.SCHEMA, 'snapshot_schema': V17},
             dict(both, **src, **w1, **w2, **w3, **w4, **w5, **w6, **w7, **w17, **w21_but_held, **w18, **w24, **w26, **w27, **w25), {}, 'missing required leaf 0/state.held_extra_draws'),
            ('v17_without_w21', {'schema': G.SCHEMA, 'snapshot_schema': V17},
             dict(both, **src, **w1, **w2, **w3, **w4, **w5, **w6, **w7, **w17, **w18, **w24, **w26, **w27, **w25), {'expected_schema': V17}, 'missing required leaf 0/state.held_extra_draws'),
            ('v17_without_w18', {'schema': G.SCHEMA, 'snapshot_schema': V17},
             dict(both, **src, **w1, **w2, **w3, **w4, **w5, **w6, **w7, **w17, **w21, **w24, **w26, **w27, **w25), {'expected_schema': V17}, 'missing required leaf 0/state.crit_third_draws'),
            ('v17_without_w24', {'schema': G.SCHEMA, 'snapshot_schema': V17},
             dict(both, **src, **w1, **w2, **w3, **w4, **w5, **w6, **w7, **w17, **w21, **w18, **w26, **w27, **w25), {'expected_schema': V17}, 'missing required leaf 0/state.last_item'),
            ('v17_without_w26', {'schema': G.SCHEMA, 'snapshot_schema': V17},
             dict(both, **src, **w1, **w2, **w3, **w4, **w5, **w6, **w7, **w17, **w21, **w18, **w24, **w27, **w25), {'expected_schema': V17}, 'missing required leaf 0/state.conversion_type_draws'),
            ('v17_without_w27', {'schema': G.SCHEMA, 'snapshot_schema': V17},
             dict(both, **src, **w1, **w2, **w3, **w4, **w5, **w6, **w7, **w17, **w21, **w18, **w24, **w26, **w25), {'expected_schema': V17}, 'missing required leaf 0/state.bounce_accuracy_draws'),
            ('v17_without_w25', {'schema': G.SCHEMA, 'snapshot_schema': V17},
             dict(both, **src, **w1, **w2, **w3, **w4, **w5, **w6, **w7, **w17, **w21, **w18, **w24, **w26, **w27), {'expected_schema': V17}, 'missing required leaf 0/state.caller_pick_draws'),
            ('v3_with_one_wave3_leaf', {'schema': G.SCHEMA, 'snapshot_schema': V3},
             dict(both, **src, **w1, **one_future_source), {'expected_schema': V3}, 'partial or mismatched layout'),
            ('v1_legacy_only_future_source', {'schema': G.SCHEMA}, one_future_source,
             {'expected_schema': G.LEGACY_SNAPSHOT_SCHEMA}, 'partial or mismatched layout'),
            ('v2_with_multihit', {'schema': G.SCHEMA, 'snapshot_schema': V2},
             dict(both, **src, **w2), {'expected_schema': V2}, 'partial or mismatched layout'),
            ('v1_legacy_only_multihit', {'schema': G.SCHEMA}, w2,
             {'expected_schema': G.LEGACY_SNAPSHOT_SCHEMA}, 'partial or mismatched layout'),
            ('v2_only_qst', {'schema': G.SCHEMA, 'snapshot_schema': V2},
             dict(one_qst, **src), {'expected_schema': V2}, 'missing required leaf 0/state.queued_run_switch'),
            ('v2_with_one_wave1_leaf', {'schema': G.SCHEMA, 'snapshot_schema': V2},
             dict(both, **src, **one_reflect), {'expected_schema': V2}, 'partial or mismatched layout'),
            ('v2_with_all_wave1_leaves', {'schema': G.SCHEMA, 'snapshot_schema': V2},
             dict(both, **src, **w1), {'expected_schema': V2}, 'partial or mismatched layout'),
            ('v1_legacy_only_wave1', {'schema': G.SCHEMA}, one_reflect,
             {'expected_schema': G.LEGACY_SNAPSHOT_SCHEMA}, 'partial or mismatched layout'),
            ('v1_legacy_only_qst', {'schema': G.SCHEMA}, one_qst,
             {'expected_schema': G.LEGACY_SNAPSHOT_SCHEMA}, 'partial or mismatched layout'),
            ('v1_legacy_only_qrs', {'schema': G.SCHEMA}, one_qrs,
             {'expected_schema': G.LEGACY_SNAPSHOT_SCHEMA}, 'partial or mismatched layout'),
            ('v1_explicit_only_qst', {'snapshot_schema': 'pokezero.table_gate.snapshot.v1'}, one_qst,
             {'expected_schema': G.LEGACY_SNAPSHOT_SCHEMA}, 'partial or mismatched layout'),
            ('v1_legacy_with_both', {'schema': G.SCHEMA}, both,
             {'expected_schema': G.LEGACY_SNAPSHOT_SCHEMA}, 'partial or mismatched layout'),
            ('empty_identity_default', {}, {}, {}, 'missing snapshot_schema stamp'),
            ('empty_identity_v1', {}, {}, {'expected_schema': G.LEGACY_SNAPSHOT_SCHEMA},
             'declares neither snapshot_schema'),
            ('unknown_schema_header_v1', {'schema': 'pokezero.table_gate.v99'}, {},
             {'expected_schema': G.LEGACY_SNAPSHOT_SCHEMA}, 'declares neither snapshot_schema'),
            ('unknown_snapshot_schema', {'snapshot_schema': 'pokezero.table_gate.snapshot.v99'},
             both, {}, 'unrecognised snapshot_schema'),
            ('non_str_snapshot_schema', {'snapshot_schema': 2}, both, {}, 'expected exact str'),
            ('extra_leaf', {'snapshot_schema': V3},
             dict(both, **src, **w1, **{'0/state.extra': np.zeros((2, 2), np.int32)}), {'expected_schema': V3},
             'leaves the template lacks'),
            ('extra_leaf_v4', {'snapshot_schema': V4},
             dict(both, **src, **w1, **w2, **{'0/state.extra': np.zeros((2, 2), np.int32)}), {'expected_schema': V4},
             'leaves the template lacks'),
            ('extra_leaf_v5', {'snapshot_schema': V5},
             dict(both, **src, **w1, **w2, **w3, **{'0/state.extra': np.zeros((2, 2), np.int32)}), {'expected_schema': V5},
             'leaves the template lacks'),
            ('extra_leaf_v6', {'snapshot_schema': V6},
             dict(both, **src, **w1, **w2, **w3, **w4, **{'0/state.extra': np.zeros((2, 2), np.int32)}), {'expected_schema': V6},
             'leaves the template lacks'),
            ('extra_leaf_v7', {'snapshot_schema': V7},
             dict(both, **src, **w1, **w2, **w3, **w4, **w5, **{'0/state.extra': np.zeros((2, 2), np.int32)}), {'expected_schema': V7},
             'leaves the template lacks'),
            ('extra_leaf_v8', {'snapshot_schema': V8},
             dict(both, **src, **w1, **w2, **w3, **w4, **w5, **w6, **{'0/state.extra': np.zeros((2, 2), np.int32)}), {'expected_schema': V8},
             'leaves the template lacks'),
            ('extra_leaf_v9', {'snapshot_schema': V9},
             dict(both, **src, **w1, **w2, **w3, **w4, **w5, **w6, **w7_10, **{'0/state.extra': np.zeros((2, 2), np.int32)}), {'expected_schema': V9},
             'leaves the template lacks'),
            ('extra_leaf_v10', {'snapshot_schema': V10},
             dict(both, **src, **w1, **w2, **w3, **w4, **w5, **w6, **w7, **{'0/state.extra': np.zeros((2, 2), np.int32)}), {'expected_schema': V10},
             'leaves the template lacks'),
            ('extra_leaf_v11', {'snapshot_schema': V11},
             dict(both, **src, **w1, **w2, **w3, **w4, **w5, **w6, **w7, **w17, **{'0/state.extra': np.zeros((2, 2), np.int32)}), {'expected_schema': V11},
             'leaves the template lacks'),
            ('extra_leaf_v12', {'snapshot_schema': V12},
             dict(both, **src, **w1, **w2, **w3, **w4, **w5, **w6, **w7, **w17, **w21, **{'0/state.extra': np.zeros((2, 2), np.int32)}), {'expected_schema': V12},
             'leaves the template lacks'),
        ]
        for label, header, extra, kw, msg in cases:
            with self.subTest(case=label), tempfile.TemporaryDirectory() as d:
                arrays = self._historical_arrays(header)
                arrays.update(extra)
                path = Path(d) / f'{label}.npz'
                np.savez(path, **arrays)
                with self.assertRaises(G.Refused) as caught:
                    G.load_snapshot(path, state_tpl, public_tpl, **kw)
                self.assertIn(msg, str(caught.exception))
        # Multi-step snapshot: step 0 matches v1, step 1 sneaks in a v2 leaf -> refuses even under expected_schema=v1.
        with tempfile.TemporaryDirectory() as d:
            arrays = dict(
                steps=np.array([0, 1], np.int32),
                requested=np.zeros((2, 2, 2), np.bool_),
                identity=_encode_identity({'schema': G.SCHEMA}),
                **{
                    '0/state.hp': np.full((2, 2), 7, np.int32),
                    '0/public.turn': np.full((2,), 3, np.int32),
                    '1/state.hp': np.full((2, 2), 8, np.int32),
                    '1/public.turn': np.full((2,), 4, np.int32),
                    '1/state.queued_switch_target': np.full((2, 2), 2, np.int32),
                },
            )
            path = Path(d) / 'mixed_steps.npz'
            np.savez(path, **arrays)
            with self.assertRaises(G.Refused) as caught:
                G.load_snapshot(path, state_tpl, public_tpl, expected_schema=G.LEGACY_SNAPSHOT_SCHEMA)
            self.assertIn('partial or mismatched layout', str(caught.exception))
        # Template lacking a leaf that the historical schema declares omitted -> refuses.
        S_short = namedtuple('S_short', 'hp queued_switch_target')
        short_tpl = S_short(np.ones((2, 2), np.int32), np.full((2, 2), -1, np.int32))
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'short_tpl.npz'
            np.savez(path, **self._historical_arrays())
            with self.assertRaises(G.Refused) as caught:
                G.load_snapshot(path, short_tpl, public_tpl, expected_schema=G.LEGACY_SNAPSHOT_SCHEMA)
            self.assertIn('template lacks registered extension leaf', str(caught.exception))
            self.assertIn('state.queued_run_switch', str(caught.exception))

    def test_missing_stored_leaf_and_missing_template_leaf_together_refuses(self):
        """Completeness negative control: deleting a stored extension leaf from a current-stamped snapshot AND passing
        a template whose field is ``None`` (a supported historical representation in ``gpu_engine/state.py``) or absent
        MUST refuse; passing an incomplete template against an intact current or historical snapshot MUST also refuse."""
        S, P, state_tpl, public_tpl = self._templates()
        S_old = namedtuple('S_old', 'hp')
        live_state = S(
            np.full((2, 2), 9, np.int32),
            np.array([[2, -1], [-1, 4]], np.int32),
            np.array([[True, False], [False, True]], np.bool_),
        )
        live_public = P(np.full((2,), 5, np.int32))
        snap = G.Snapshot(np.zeros(1, np.int32), np.zeros((1, 2, 2), np.bool_), [live_state], [live_public])
        with tempfile.TemporaryDirectory() as d:
            cur_path = Path(d) / 'current.npz'
            G.save_snapshot(cur_path, snap, schema=G.SCHEMA, games=2)
            with np.load(cur_path, allow_pickle=False) as data:
                full = {k: data[k] for k in data.files}
            # 1. Missing stored leaf AND missing (None or absent) template leaf together under current v2 schema.
            combined_cases = (
                ('delete_qst_and_none_tpl', ('0/state.queued_switch_target',),
                 state_tpl._replace(queued_switch_target=None), 'state.queued_switch_target'),
                ('delete_qrs_and_none_tpl', ('0/state.queued_run_switch',),
                 state_tpl._replace(queued_run_switch=None), 'state.queued_run_switch'),
                ('delete_both_and_both_none_tpl', ('0/state.queued_switch_target', '0/state.queued_run_switch'),
                 state_tpl._replace(queued_switch_target=None, queued_run_switch=None), 'state.queued_run_switch'),
                ('delete_qst_and_legacy_tpl', ('0/state.queued_switch_target',),
                 S_old(state_tpl.hp), 'state.queued_switch_target'),
                ('delete_both_and_legacy_tpl', ('0/state.queued_switch_target', '0/state.queued_run_switch'),
                 S_old(state_tpl.hp), 'state.queued_switch_target'),
            )
            for label, deleted, bad_tpl, expected_leaf in combined_cases:
                with self.subTest(case=label):
                    tampered = {k: v for k, v in full.items() if k not in deleted}
                    p = Path(d) / f'{label}.npz'
                    np.savez(p, **tampered)
                    with self.assertRaises(G.Refused) as caught:
                        G.load_snapshot(p, bad_tpl, public_tpl)
                    self.assertIn('template lacks registered extension leaf', str(caught.exception))
                    self.assertIn(expected_leaf, str(caught.exception))
            # 2. Intact current v2 file loaded with a template missing any registered extension leaf refuses.
            for label, bad_tpl, expected_leaf in (
                ('intact_v2_none_qst_tpl', state_tpl._replace(queued_switch_target=None), 'state.queued_switch_target'),
                ('intact_v2_none_qrs_tpl', state_tpl._replace(queued_run_switch=None), 'state.queued_run_switch'),
                ('intact_v2_legacy_tpl', S_old(state_tpl.hp), 'state.queued_switch_target'),
                ('intact_v3_none_reflect_tpl', state_tpl._replace(reflect_counter=None), 'state.reflect_counter'),
                ('intact_v3_none_ties_tpl', state_tpl._replace(residual_tie_draws=None), 'state.residual_tie_draws'),
                ('intact_v4_none_multihit_tpl', state_tpl._replace(multihit_draws=None), 'state.multihit_draws'),
                ('intact_v5_none_future_source_tpl', state_tpl._replace(future_source=None), 'state.future_source'),
                ('intact_v5_none_actions_tpl', state_tpl._replace(active_move_actions=None), 'state.active_move_actions'),
            ):
                with self.subTest(case=label):
                    with self.assertRaises(G.Refused) as caught:
                        G.load_snapshot(cur_path, bad_tpl, public_tpl)
                    self.assertIn('template lacks registered extension leaf', str(caught.exception))
                    self.assertIn(expected_leaf, str(caught.exception))
            # 3. Historical v1 file loaded with a template whose extension field is None or absent refuses.
            v1_path = Path(d) / 'v1.npz'
            np.savez(v1_path, **self._historical_arrays())
            for label, bad_tpl, expected_leaf in (
                ('v1_none_qst_tpl', state_tpl._replace(queued_switch_target=None), 'state.queued_switch_target'),
                ('v1_none_qrs_tpl', state_tpl._replace(queued_run_switch=None), 'state.queued_run_switch'),
                ('v1_legacy_tpl', S_old(state_tpl.hp), 'state.queued_switch_target'),
            ):
                with self.subTest(case=label):
                    with self.assertRaises(G.Refused) as caught:
                        G.load_snapshot(v1_path, bad_tpl, public_tpl, expected_schema=G.LEGACY_SNAPSHOT_SCHEMA)
                    self.assertIn('template lacks registered extension leaf', str(caught.exception))
                    self.assertIn(expected_leaf, str(caught.exception))
            # 4. Multi-step v2 snapshot: step 0 complete, step 1 missing an extension leaf -> refuses.
            snap2 = G.Snapshot(
                np.array([0, 1], np.int32),
                np.zeros((2, 2, 2), np.bool_),
                [live_state, live_state],
                [live_public, live_public],
            )
            p2 = Path(d) / 'two_steps.npz'
            G.save_snapshot(p2, snap2, schema=G.SCHEMA, games=2)
            with np.load(p2, allow_pickle=False) as d2:
                arr2 = {k: d2[k] for k in d2.files}
            del arr2['1/state.queued_switch_target']
            p2_bad = Path(d) / 'two_steps_missing_s1.npz'
            np.savez(p2_bad, **arr2)
            with self.assertRaises(G.Refused) as caught:
                G.load_snapshot(p2_bad, state_tpl, public_tpl)
            self.assertIn('missing required leaf 1/state.queued_switch_target', str(caught.exception))

    def test_incomplete_or_malformed_current_writer_input_refuses(self):
        """Writer completeness negative control: ``save_snapshot`` must verify that every step carries the complete
        current registered extension-leaf set with declared shapes, dtypes and positive consistent batch dimensions
        BEFORE stamping or creating the output file."""
        S, P, state_tpl, public_tpl = self._templates()
        S_old = namedtuple('S_old', 'hp')
        steps = np.zeros(1, np.int32)
        req = np.zeros((1, 2, 2), np.bool_)
        hp = np.full((2, 2), 7, np.int32)
        turn = np.full((2,), 3, np.int32)
        good_state = S(hp, np.full((2, 2), -1, np.int32), np.zeros((2, 2), np.bool_))
        good_pub = P(turn)
        cases = [
            ('none_qst', G.Snapshot(steps, req, [good_state._replace(queued_switch_target=None)], [good_pub]),
             'missing required extension leaf'),
            ('none_qrs', G.Snapshot(steps, req, [good_state._replace(queued_run_switch=None)], [good_pub]),
             'missing required extension leaf'),
            ('both_none', G.Snapshot(steps, req, [S(hp, None, None)], [good_pub]),
             'missing required extension leaf'),
            ('legacy_tree_omitting_ext', G.Snapshot(steps, req, [S_old(hp)], [good_pub]),
             'missing required extension leaf'),
            ('step1_missing_ext', G.Snapshot(
                np.array([0, 1], np.int32), np.zeros((2, 2, 2), np.bool_),
                [good_state, good_state._replace(queued_run_switch=None)], [good_pub, good_pub]),
             'step 1 is missing required extension leaf'),
            ('wrong_dtype_int64', G.Snapshot(
                steps, req, [S(hp, np.full((2, 2), -1, np.int64), np.zeros((2, 2), np.bool_))], [good_pub]),
             'expected registered dtype'),
            ('wrong_dtype_float32', G.Snapshot(
                steps, req, [S(hp, np.full((2, 2), -1.0, np.float32), np.zeros((2, 2), np.bool_))], [good_pub]),
             'expected registered dtype'),
            ('wrong_dtype_int32_for_bool', G.Snapshot(
                steps, req, [S(hp, np.full((2, 2), -1, np.int32), np.zeros((2, 2), np.int32))], [good_pub]),
             'expected registered dtype'),
            ('wrong_shape_suffix', G.Snapshot(
                steps, req, [S(hp, np.full((2, 3), -1, np.int32), np.zeros((2, 2), np.bool_))], [good_pub]),
             'expected shape'),
            ('inconsistent_batch', G.Snapshot(
                steps, req, [S(hp, np.full((3, 2), -1, np.int32), np.zeros((2, 2), np.bool_))], [good_pub]),
             'disagrees with surrounding batch'),
            ('empty_batch_ext_only', G.Snapshot(
                steps, req, [S(hp, np.empty((0, 2), np.int32), np.zeros((2, 2), np.bool_))], [good_pub]),
             'batch dimension must be positive'),
            ('empty_batch_everywhere', G.Snapshot(
                steps, np.zeros((1, 0, 2), np.bool_),
                [S(np.empty((0, 2), np.int32), np.empty((0, 2), np.int32), np.empty((0, 2), np.bool_), np.empty((0, 2, 6), np.int32),
                   *_wave1_arrays(0), *_wave2_arrays(0), *_wave3_arrays(0), *_wave4_arrays(0), *_w06_arrays(0), *_w19_arrays(0), *_wave7_arrays(0), *_w17_arrays(0), *_w21_arrays(0), *_w18_arrays(0))],
                [P(np.empty((0,), np.int32))]),
             'batch dimension must be positive'),
            ('none_multihit', G.Snapshot(steps, req, [good_state._replace(multihit_draws=None)], [good_pub]),
             'missing required extension leaf'),
            ('multihit_int64', G.Snapshot(
                steps, req, [good_state._replace(multihit_draws=np.zeros((2, 2, 20), np.int64))], [good_pub]),
             'expected registered dtype'),
            ('multihit_bool', G.Snapshot(
                steps, req, [good_state._replace(multihit_draws=np.zeros((2, 2, 20), np.bool_))], [good_pub]),
             'expected registered dtype'),
            ('multihit_wrong_suffix_20', G.Snapshot(
                steps, req, [good_state._replace(multihit_draws=np.zeros((2, 20), np.int32))], [good_pub]),
             'expected shape'),
            ('multihit_wrong_suffix_2_8', G.Snapshot(
                steps, req, [good_state._replace(multihit_draws=np.zeros((2, 2, 8), np.int32))], [good_pub]),
             'expected shape'),
            ('multihit_inconsistent_batch', G.Snapshot(
                steps, req, [good_state._replace(multihit_draws=np.zeros((3, 2, 20), np.int32))], [good_pub]),
             'disagrees with surrounding batch'),
            *((f'none_{field}', G.Snapshot(steps, req, [good_state._replace(**{field: None})], [good_pub]),
               'missing required extension leaf') for field in WAVE3_FIELDS),
            ('future_source_int64', G.Snapshot(
                steps, req, [good_state._replace(future_source=np.full((2, 2), -1, np.int64))], [good_pub]),
             'expected registered dtype'),
            ('future_damage_wrong_suffix_6', G.Snapshot(
                steps, req, [good_state._replace(future_damage=np.zeros((2, 6), np.int32))], [good_pub]),
             'expected shape'),
            ('actions_inconsistent_batch', G.Snapshot(
                steps, req, [good_state._replace(active_move_actions=np.zeros((3, 2), np.int32))], [good_pub]),
             'disagrees with surrounding batch'),
            ('none_reflect', G.Snapshot(steps, req, [good_state._replace(reflect_counter=None)], [good_pub]),
             'missing required extension leaf'),
            ('none_residual_ties', G.Snapshot(steps, req, [good_state._replace(residual_tie_draws=None)], [good_pub]),
             'missing required extension leaf'),
            ('reflect_int64', G.Snapshot(
                steps, req, [good_state._replace(reflect_counter=np.zeros((2, 2), np.int64))], [good_pub]),
             'expected registered dtype'),
            ('random_power_bool', G.Snapshot(
                steps, req, [good_state._replace(random_power_draws=np.zeros((2, 2), np.bool_))], [good_pub]),
             'expected registered dtype'),
            ('residual_ties_wrong_suffix', G.Snapshot(
                steps, req, [good_state._replace(residual_tie_draws=np.zeros((2, 2), np.int32))], [good_pub]),
             'expected shape'),
            ('mist_wrong_suffix_8', G.Snapshot(
                steps, req, [good_state._replace(mist_counter=np.zeros((2, 8), np.int32))], [good_pub]),
             'expected shape'),
            ('safeguard_inconsistent_batch', G.Snapshot(
                steps, req, [good_state._replace(safeguard_counter=np.zeros((3, 2), np.int32))], [good_pub]),
             'disagrees with surrounding batch'),
            ('empty_steps', G.Snapshot(np.zeros(0, np.int32), np.zeros((0, 2, 2), np.bool_), [], []),
             'non-empty 1-D array'),
            ('step_count_mismatch', G.Snapshot(np.array([0, 1], np.int32), np.zeros((2, 2, 2), np.bool_),
                                               [good_state], [good_pub]),
             'must match 2 step'),
        ]
        with tempfile.TemporaryDirectory() as d:
            for label, bad_snap, msg in cases:
                with self.subTest(writer_case=label):
                    out = Path(d) / f'{label}.npz'
                    with self.assertRaises(G.Refused) as caught:
                        G.save_snapshot(out, bad_snap, schema=G.SCHEMA)
                    self.assertIn(msg, str(caught.exception))
                    self.assertFalse(out.exists(), f'refused save_snapshot must not write {out}')

    def test_present_extension_with_agreeing_malformed_template_and_stored_array_refuses(self):
        """Declaration-vs-template negative control: a present extension leaf whose malformed stored array AND
        caller-supplied template AGREE (wrong dtype, wrong shape suffix, inconsistent batch, or empty batch) MUST still
        refuse against the ``ADDED_LEAVES`` declaration."""
        S, P, state_tpl, public_tpl = self._templates()
        base_current = self._historical_arrays({'schema': G.SCHEMA, 'snapshot_schema': V17})
        base_current['0/state.queued_switch_target'] = np.full((2, 2), -1, np.int32)
        base_current['0/state.queued_run_switch'] = np.zeros((2, 2), np.bool_)
        base_current['0/state.attract_source'] = np.full((2, 2, 6), -1, np.int32)
        base_current.update(_wave1_stored())
        base_current.update(_wave2_stored())
        base_current.update(_wave3_stored())
        base_current.update(_wave4_stored())
        base_current.update(_w06_stored())
        base_current.update(_w19_stored())
        base_current.update(_wave7_stored())
        base_current.update(_w17_stored())
        base_current.update(_w21_stored())
        base_current.update(_w18_stored()); base_current.update(_w24_stored()); base_current.update(_w26_stored()); base_current.update(_w27_stored()); base_current.update(_w25_stored())
        # The preserved wave-1 generation v3 (no later leaf), loaded only under explicit expected_schema=v3.
        base_v3 = {k: v for k, v in base_current.items()
                   if k not in tuple(f'0/{p}' for p in WAVE2_PATHS + WAVE3_PATHS + WAVE4_PATHS + W06_PATHS + W19_PATHS + WAVE7_PATHS + W17_PATHS + W21_PATHS + W18_PATHS + W24_PATHS + W26_PATHS + W27_PATHS + W25_PATHS)}
        base_v3['identity'] = _encode_identity({'schema': G.SCHEMA, 'snapshot_schema': V3})
        agreeing_cases = (
            ('future_source_int64', '0/state.future_source', 'future_source',
             np.full((2, 2), -1, np.int64), 'expected registered dtype'),
            ('future_damage_wrong_suffix', '0/state.future_damage', 'future_damage',
             np.zeros((2, 6), np.int32), 'expected shape'),
            ('delayed_accuracy_inconsistent_batch', '0/state.delayed_accuracy_draws', 'delayed_accuracy_draws',
             np.zeros((3, 2), np.int32), 'disagrees with surrounding batch'),
            ('actions_empty_batch', '0/state.active_move_actions', 'active_move_actions',
             np.empty((0, 2), np.int32), 'batch dimension must be positive'),
            ('multihit_int64', '0/state.multihit_draws', 'multihit_draws',
             np.zeros((2, 2, 20), np.int64), 'expected registered dtype'),
            ('multihit_wrong_suffix', '0/state.multihit_draws', 'multihit_draws',
             np.zeros((2, 20, 2), np.int32), 'expected shape'),
            ('multihit_inconsistent_batch', '0/state.multihit_draws', 'multihit_draws',
             np.zeros((3, 2, 20), np.int32), 'disagrees with surrounding batch'),
            ('multihit_empty_batch', '0/state.multihit_draws', 'multihit_draws',
             np.empty((0, 2, 20), np.int32), 'batch dimension must be positive'),
            ('reflect_int64', '0/state.reflect_counter', 'reflect_counter',
             np.zeros((2, 2), np.int64), 'expected registered dtype'),
            ('light_screen_float32', '0/state.light_screen_counter', 'light_screen_counter',
             np.zeros((2, 2), np.float32), 'expected registered dtype'),
            ('residual_ties_wrong_suffix', '0/state.residual_tie_draws', 'residual_tie_draws',
             np.zeros((2, 2), np.int32), 'expected shape'),
            ('random_power_wrong_rank', '0/state.random_power_draws', 'random_power_draws',
             np.zeros((2, 2, 1), np.int32), 'expected shape'),
            ('mist_inconsistent_batch', '0/state.mist_counter', 'mist_counter',
             np.zeros((3, 2), np.int32), 'disagrees with surrounding batch'),
            ('safeguard_empty_batch', '0/state.safeguard_counter', 'safeguard_counter',
             np.empty((0, 2), np.int32), 'batch dimension must be positive'),
            ('qst_int64', '0/state.queued_switch_target', 'queued_switch_target',
             np.full((2, 2), -1, np.int64), 'expected registered dtype'),
            ('qst_float32', '0/state.queued_switch_target', 'queued_switch_target',
             np.full((2, 2), -1.0, np.float32), 'expected registered dtype'),
            ('qst_bool', '0/state.queued_switch_target', 'queued_switch_target',
             np.zeros((2, 2), np.bool_), 'expected registered dtype'),
            ('qrs_int32', '0/state.queued_run_switch', 'queued_run_switch',
             np.zeros((2, 2), np.int32), 'expected registered dtype'),
            ('qst_wrong_suffix', '0/state.queued_switch_target', 'queued_switch_target',
             np.full((2, 3), -1, np.int32), 'expected shape'),
            ('qrs_wrong_rank', '0/state.queued_run_switch', 'queued_run_switch',
             np.zeros((2, 2, 1), np.bool_), 'expected shape'),
            ('qst_inconsistent_batch', '0/state.queued_switch_target', 'queued_switch_target',
             np.full((3, 2), -1, np.int32), 'disagrees with surrounding batch'),
            ('qrs_inconsistent_batch', '0/state.queued_run_switch', 'queued_run_switch',
             np.zeros((3, 2), np.bool_), 'disagrees with surrounding batch'),
            ('qst_empty_batch', '0/state.queued_switch_target', 'queued_switch_target',
             np.empty((0, 2), np.int32), 'batch dimension must be positive'),
        )
        with tempfile.TemporaryDirectory() as d:
            for label, stored_key, field_name, bad_arr, msg in agreeing_cases:
                with self.subTest(agreeing=label):
                    arrays = dict(base_current)
                    arrays[stored_key] = bad_arr
                    bad_tpl = state_tpl._replace(**{field_name: bad_arr})
                    path = Path(d) / f'{label}.npz'
                    np.savez(path, **arrays)
                    with self.assertRaises(G.Refused) as caught:
                        G.load_snapshot(path, bad_tpl, public_tpl)
                    self.assertIn(msg, str(caught.exception))
            # The same agreeing malformations on a wave-1 leaf of a preserved v3 file refuse under expected_schema=v3.
            for label, stored_key, field_name, bad_arr, msg in agreeing_cases:
                if field_name not in WAVE1_FIELDS:
                    continue
                with self.subTest(agreeing_v3=label):
                    arrays = dict(base_v3)
                    arrays[stored_key] = bad_arr
                    bad_tpl = state_tpl._replace(**{field_name: bad_arr})
                    path = Path(d) / f'v3_{label}.npz'
                    np.savez(path, **arrays)
                    with self.assertRaises(G.Refused) as caught:
                        G.load_snapshot(path, bad_tpl, public_tpl, expected_schema=V3)
                    self.assertIn(msg, str(caught.exception))
            # Empty batch (B=0) agreeing across EVERY array (requested, hp, turn, and every extension leaf).
            with self.subTest(agreeing='all_empty_batch'):
                empty_arrays = dict(
                    steps=np.zeros(1, np.int32),
                    requested=np.zeros((1, 0, 2), np.bool_),
                    identity=_encode_identity({'schema': G.SCHEMA, 'snapshot_schema': V17}),
                    **{
                        '0/state.hp': np.empty((0, 2), np.int32),
                        '0/state.queued_switch_target': np.empty((0, 2), np.int32),
                        '0/state.queued_run_switch': np.empty((0, 2), np.bool_),
                        '0/state.attract_source': np.empty((0, 2, 6), np.int32),
                        '0/public.turn': np.empty((0,), np.int32),
                    },
                    **_wave1_stored(batch=0),
                    **_wave2_stored(batch=0),
                    **_wave3_stored(batch=0),
                    **_wave4_stored(batch=0),
                    **_w06_stored(batch=0),
                    **_w19_stored(batch=0),
                    **_wave7_stored(batch=0),
                    **_w17_stored(batch=0),
                    **_w21_stored(batch=0),
                    **_w18_stored(batch=0),
                    **_w24_stored(batch=0),
                    **_w26_stored(batch=0),
                    **_w27_stored(batch=0),
                    **_w25_stored(batch=0),
                )
                empty_st_tpl = S(np.empty((0, 2), np.int32), np.empty((0, 2), np.int32), np.empty((0, 2), np.bool_), np.empty((0, 2, 6), np.int32),
                                 *_wave1_arrays(0), *_wave2_arrays(0), *_wave3_arrays(0), *_wave4_arrays(0), *_w06_arrays(0), *_w19_arrays(0), *_wave7_arrays(0), *_w17_arrays(0), *_w21_arrays(0), *_w18_arrays(0))
                empty_pub_tpl = P(np.empty((0,), np.int32))
                p_empty = Path(d) / 'all_empty.npz'
                np.savez(p_empty, **empty_arrays)
                with self.assertRaises(G.Refused) as caught:
                    G.load_snapshot(p_empty, empty_st_tpl, empty_pub_tpl)
                self.assertIn('batch dimension must be positive', str(caught.exception))
            # Historical v1 load where template extension leaf has wrong dtype, wrong shape, inconsistent or empty batch.
            v1_path = Path(d) / 'v1.npz'
            np.savez(v1_path, **self._historical_arrays())
            for label, bad_tpl, msg in (
                ('v1_tpl_int64', state_tpl._replace(queued_switch_target=np.full((2, 2), -1, np.int64)),
                 'expected registered dtype'),
                ('v1_tpl_wrong_suffix', state_tpl._replace(queued_switch_target=np.full((2, 3), -1, np.int32)),
                 'expected shape'),
                ('v1_tpl_inconsistent_batch', state_tpl._replace(queued_switch_target=np.full((3, 2), -1, np.int32)),
                 'disagrees with surrounding batch'),
                ('v1_tpl_empty_batch', state_tpl._replace(queued_switch_target=np.empty((0, 2), np.int32)),
                 'batch dimension must be positive'),
            ):
                with self.subTest(v1_malformed_tpl=label):
                    with self.assertRaises(G.Refused) as caught:
                        G.load_snapshot(v1_path, bad_tpl, public_tpl, expected_schema=G.LEGACY_SNAPSHOT_SCHEMA)
                    self.assertIn(msg, str(caught.exception))

    def test_present_added_leaf_with_wrong_dtype_or_shape_refuses(self):
        _, _, state_tpl, public_tpl = self._templates()
        base_current = self._historical_arrays({'schema': G.SCHEMA, 'snapshot_schema': V17})
        base_current['0/state.queued_switch_target'] = np.full((2, 2), -1, np.int32)
        base_current['0/state.queued_run_switch'] = np.zeros((2, 2), np.bool_)
        base_current['0/state.attract_source'] = np.full((2, 2, 6), -1, np.int32)
        base_current.update(_wave1_stored())
        base_current.update(_wave2_stored())
        base_current.update(_wave3_stored())
        base_current.update(_wave4_stored())
        base_current.update(_w06_stored())
        base_current.update(_w19_stored())
        base_current.update(_wave7_stored())
        base_current.update(_w17_stored())
        base_current.update(_w21_stored())
        base_current.update(_w18_stored()); base_current.update(_w24_stored()); base_current.update(_w26_stored()); base_current.update(_w27_stored()); base_current.update(_w25_stored())
        cases = (
            ('0/state.stockpile_layers', np.zeros((2, 2, 6), np.int64), 'expected registered dtype'),
            ('0/state.stockpile_layers', np.zeros((2, 2, 5), np.int32), 'expected shape'),
            *((f'0/{path}', np.full((2, 2), fill, np.int64), 'expected registered dtype') for path, fill in WAVE3_LEAVES),
            *((f'0/{path}', np.full((2, 6), fill, np.int32), 'expected shape') for path, fill in WAVE3_LEAVES),
            ('0/state.multihit_draws', np.zeros((2, 2, 20), np.int64), 'expected registered dtype'),
            ('0/state.multihit_draws', np.zeros((2, 2, 20), np.uint32), 'expected registered dtype'),
            ('0/state.multihit_draws', np.zeros((2, 2, 20), np.float32), 'expected registered dtype'),
            ('0/state.multihit_draws', np.zeros((2, 20), np.int32), 'expected shape'),
            ('0/state.multihit_draws', np.zeros((2, 2, 19), np.int32), 'expected shape'),
            ('0/state.multihit_draws', np.zeros((2, 8), np.int32), 'expected shape'),
            ('0/state.reflect_counter', np.zeros((2, 2), np.int64), 'expected registered dtype'),
            ('0/state.light_screen_counter', np.zeros((2, 2), np.uint32), 'expected registered dtype'),
            ('0/state.safeguard_counter', np.zeros((2, 2), np.bool_), 'expected registered dtype'),
            ('0/state.mist_counter', np.zeros((2, 3), np.int32), 'expected shape'),
            ('0/state.random_power_draws', np.zeros((2, 8), np.int32), 'expected shape'),
            ('0/state.residual_tie_draws', np.zeros((2, 2), np.int32), 'expected shape'),
            ('0/state.residual_tie_draws', np.zeros((2, 8), np.int16), 'expected registered dtype'),
            ('0/state.queued_switch_target', np.full((2, 2), -1, np.int64), 'expected registered dtype'),
            ('0/state.queued_switch_target', np.full((2, 2), False, np.bool_), 'expected registered dtype'),
            ('0/state.queued_switch_target', np.full((2, 3), -1, np.int32), 'expected shape'),
            ('0/state.queued_run_switch', np.zeros((2, 2), np.int32), 'expected registered dtype'),
            ('0/state.queued_run_switch', np.zeros((2, 2), np.uint8), 'expected registered dtype'),
            ('0/state.queued_run_switch', np.zeros((2, 3), np.bool_), 'expected shape'),
            ('0/state.hp', np.full((2, 2), 7, np.int64), 'differs from the template'),
        )
        for key, bad, msg in cases:
            with self.subTest(key=key, shape=bad.shape, dtype=str(bad.dtype)), tempfile.TemporaryDirectory() as d:
                arrays = dict(base_current)
                arrays[key] = bad
                path = Path(d) / 'bad.npz'
                np.savez(path, **arrays)
                with self.assertRaises(G.Refused) as caught:
                    G.load_snapshot(path, state_tpl, public_tpl)
                self.assertIn(msg, str(caught.exception))
        # Historical v1 load against a template whose added leaf disagrees with ADDED_LEAVES also refuses.
        S = type(state_tpl)
        bad_tpl = S(state_tpl.hp, np.full((2, 2), -1, np.int64), state_tpl.queued_run_switch)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'v1.npz'
            np.savez(path, **self._historical_arrays())
            with self.assertRaises(G.Refused) as caught:
                G.load_snapshot(path, bad_tpl, public_tpl, expected_schema=G.LEGACY_SNAPSHOT_SCHEMA)
            self.assertIn('ADDED_LEAVES', str(caught.exception))
            self.assertIn('expected registered dtype', str(caught.exception))

    def test_digests_omit_only_neutral_added_leaves_and_refuse_malformed_extensions(self):
        """Finding C checks:
        - Legacy stream preserved identically for neutral extension leaves (fill -1 int32, False bool).
        - Integer 0 (both partial and all-zeros) in a leaf registered with fill -1 is LIVE and hashed.
        - Changed public carry changes snapshot_digest and discrete_snapshot_digest.
        - Wrong dtype (including float32!), wrong shape suffix, empty batch (0, 2), and inconsistent batch size all
          REFUSE (``Refused``) in ``_digest``, ``snapshot_digest``, and ``discrete_snapshot_digest``."""
        S_old = namedtuple('S_old', 'hp')
        S_new, P, _, _ = self._templates()
        hp = np.full((2, 2), 7, np.int32)
        turn = np.full((2,), 3, np.int32)
        steps, req = np.zeros(1, np.int32), np.zeros((1, 2, 2), np.bool_)
        old_state = S_old(hp)
        none_state = S_new(hp, None, None)
        neutral_state = S_new(hp, np.full((2, 2), -1, np.int32), np.zeros((2, 2), np.bool_))
        old_snap = G.Snapshot(steps, req, [old_state], [P(turn)])
        none_snap = G.Snapshot(steps, req, [none_state], [P(turn)])
        neutral_snap = G.Snapshot(steps, req, [neutral_state], [P(turn)])
        # Legacy stream preserved identically for neutral extension leaves (and None representation) across all three digests.
        self.assertEqual(G.snapshot_digest(neutral_snap), G.snapshot_digest(old_snap))
        self.assertEqual(G._digest(neutral_state), G._digest(old_state))
        self.assertEqual(discrete_snapshot_digest(neutral_snap), discrete_snapshot_digest(old_snap))
        self.assertEqual(G.snapshot_digest(none_snap), G.snapshot_digest(old_snap))
        self.assertEqual(G._digest(none_state), G._digest(old_state))
        self.assertEqual(discrete_snapshot_digest(none_snap), discrete_snapshot_digest(old_snap))
        # Integer 0 in a fill=-1 leaf (both single 0 and all-zeros!) and True in bool leaf are LIVE and hashed.
        single_zero_qst = S_new(hp, np.array([[0, -1], [-1, -1]], np.int32), np.zeros((2, 2), np.bool_))
        all_zero_qst = S_new(hp, np.zeros((2, 2), np.int32), np.zeros((2, 2), np.bool_))
        non_neutral_qrs = S_new(hp, np.full((2, 2), -1, np.int32), np.array([[True, False], [False, False]], np.bool_))
        for label, changed in (('single_zero_in_minus1_leaf', single_zero_qst),
                               ('all_zeros_in_minus1_leaf', all_zero_qst),
                               ('true_in_bool_leaf', non_neutral_qrs)):
            with self.subTest(live=label):
                changed_snap = G.Snapshot(steps, req, [changed], [P(turn)])
                self.assertNotEqual(G.snapshot_digest(changed_snap), G.snapshot_digest(old_snap))
                self.assertNotEqual(G._digest(changed), G._digest(old_state))
                self.assertNotEqual(discrete_snapshot_digest(changed_snap), discrete_snapshot_digest(old_snap))
        # Changed public carry changes snapshot_digest and discrete_snapshot_digest.
        changed_pub = G.Snapshot(steps, req, [neutral_state], [P(np.array([3, 4], np.int32))])
        self.assertNotEqual(G.snapshot_digest(changed_pub), G.snapshot_digest(neutral_snap))
        self.assertNotEqual(discrete_snapshot_digest(changed_pub), discrete_snapshot_digest(neutral_snap))
        # Wrong dtype (including float32!), wrong shape suffix, empty batch, and inconsistent batch ALL REFUSE.
        bad_states = [
            ('float32_dtype', S_new(hp, np.full((2, 2), -1.0, np.float32), np.zeros((2, 2), np.bool_)), 'expected registered dtype'),
            ('int64_dtype', S_new(hp, np.full((2, 2), -1, np.int64), np.zeros((2, 2), np.bool_)), 'expected registered dtype'),
            ('bool_for_int32', S_new(hp, np.zeros((2, 2), np.bool_), np.zeros((2, 2), np.bool_)), 'expected registered dtype'),
            ('int32_for_bool', S_new(hp, np.full((2, 2), -1, np.int32), np.zeros((2, 2), np.int32)), 'expected registered dtype'),
            ('wrong_suffix', S_new(hp, np.full((2, 3), -1, np.int32), np.zeros((2, 2), np.bool_)), 'expected shape'),
            ('empty_batch', S_new(hp, np.empty((0, 2), np.int32), np.zeros((2, 2), np.bool_)), 'batch dimension must be positive'),
            ('inconsistent_batch', S_new(hp, np.full((3, 2), -1, np.int32), np.zeros((2, 2), np.bool_)), 'disagrees with surrounding batch'),
        ]
        for label, bad_st, msg in bad_states:
            bad_snap = G.Snapshot(steps, req, [bad_st], [P(turn)])
            with self.subTest(bad_ext=label):
                with self.assertRaises(G.Refused) as c1:
                    G._digest(bad_st)
                self.assertIn(msg, str(c1.exception))
                with self.assertRaises(G.Refused) as c2:
                    G.snapshot_digest(bad_snap)
                self.assertIn(msg, str(c2.exception))
                with self.assertRaises(G.Refused) as c3:
                    discrete_snapshot_digest(bad_snap)
                self.assertIn(msg, str(c3.exception))
        # Empty batch on EVERY leaf (including requested=(1, 0, 2)) also refuses.
        empty_st = S_new(np.empty((0, 2), np.int32), np.empty((0, 2), np.int32), np.empty((0, 2), np.bool_), np.empty((0, 2, 6), np.int32),
                         *_wave1_arrays(0), *_wave2_arrays(0), *_wave3_arrays(0), *_wave4_arrays(0), *_w06_arrays(0))
        empty_snap = G.Snapshot(steps, np.zeros((1, 0, 2), np.bool_), [empty_st], [P(np.empty((0,), np.int32))])
        for fn, arg in ((G._digest, empty_st), (G.snapshot_digest, empty_snap), (discrete_snapshot_digest, empty_snap)):
            with self.assertRaises(G.Refused) as caught:
                fn(arg)
            self.assertIn('batch dimension must be positive', str(caught.exception))

    def test_attract_source_leaf_is_required_neutral_filled_historically_and_hashed_when_live(self):
        """PR 3's infatuation source: registered with neutral -1 (shape (2, 6), int32); a historical v1 snapshot loads it
        neutral; a current snapshot without it, partial, None, wrong dtype or shape, or an inconsistent batch refuses;
        one non-neutral source moves both digests; a slot swap and a removal are each caught. The digest's neutral
        omission is not a validator of the source-bit relation (tested in the engine and the comparators)."""
        self.assertEqual(tuple(G.ADDED_LEAVES['state.attract_source']), ('state.attract_source', (2, 6), 'int32', -1))
        self.assertIn('state.attract_source', G.SNAPSHOT_SCHEMAS[G.LEGACY_SNAPSHOT_SCHEMA].omitted_leaves)
        self.assertNotIn('state.attract_source', G.SNAPSHOT_SCHEMAS[V2].omitted_leaves)
        self.assertNotIn('state.attract_source', G.SNAPSHOT_SCHEMAS[V3].omitted_leaves)
        self.assertNotIn('state.attract_source', G.SNAPSHOT_SCHEMAS[G.CURRENT_SNAPSHOT_SCHEMA].omitted_leaves)
        S, P, state_tpl, public_tpl = self._templates()
        hp = np.full((2, 2), 7, np.int32); qst = np.full((2, 2), -1, np.int32); qrs = np.zeros((2, 2), np.bool_)
        steps, req, pub = np.zeros(1, np.int32), np.zeros((1, 2, 2), np.bool_), P(np.full((2,), 3, np.int32))
        def snap(source):
            return G.Snapshot(steps, req, [S(hp, qst, qrs, source)], [pub])
        neutral = np.full((2, 2, 6), -1, np.int32)
        live = neutral.copy(); live[1, 0, 2] = 4
        swapped = neutral.copy(); swapped[1, 0, 3] = 4
        other = neutral.copy(); other[1, 0, 2] = 5
        digests = {}
        for label, source in (('neutral', neutral), ('live', live), ('swapped', swapped), ('other', other)):
            digests[label] = (G.snapshot_digest(snap(source)), discrete_snapshot_digest(snap(source)))
        for label in ('live', 'swapped', 'other'):
            with self.subTest(changed=label):
                self.assertNotEqual(digests[label][0], digests['neutral'][0])
                self.assertNotEqual(digests[label][1], digests['neutral'][1])
        self.assertNotEqual(digests['live'][0], digests['swapped'][0]); self.assertNotEqual(digests['live'][1], digests['swapped'][1])
        self.assertNotEqual(digests['live'][0], digests['other'][0]); self.assertNotEqual(digests['live'][1], digests['other'][1])
        # removal: the live source back to neutral equals the neutral digest, distinct from the live one (caught)
        self.assertEqual(G.snapshot_digest(snap(neutral.copy())), digests['neutral'][0])
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'live.npz'
            G.save_snapshot(path, snap(live), schema=G.SCHEMA, games=2)
            loaded, _ = G.load_snapshot(path, state_tpl, public_tpl)
            self.assertEqual(loaded.states[0].attract_source.dtype, np.dtype('int32'))
            self.assertEqual(loaded.states[0].attract_source.tolist(), live.tolist())
            with np.load(path, allow_pickle=False) as data:
                full = {k: data[k] for k in data.files}
            stripped = {k: v for k, v in full.items() if k != '0/state.attract_source'}
            out = Path(d) / 'stripped.npz'; np.savez(out, **stripped)
            with self.assertRaises(G.Refused) as caught:
                G.load_snapshot(out, state_tpl, public_tpl)
            self.assertIn('missing required leaf 0/state.attract_source', str(caught.exception))
            for label, bad, msg in (('int64', live.astype(np.int64), 'expected registered dtype'),
                                    ('wrong_suffix', np.full((2, 2), -1, np.int32), 'expected shape'),
                                    ('inconsistent_batch', np.full((3, 2, 6), -1, np.int32), 'disagrees with surrounding batch')):
                with self.subTest(bad=label):
                    tampered = dict(full); tampered['0/state.attract_source'] = bad
                    out = Path(d) / f'bad_{label}.npz'; np.savez(out, **tampered)
                    with self.assertRaises(G.Refused) as caught:
                        G.load_snapshot(out, state_tpl, public_tpl)
            with self.assertRaises(G.Refused):
                G.save_snapshot(Path(d) / 'none.npz', snap(None), schema=G.SCHEMA, games=2)
            # Historical v1 (no attract_source anywhere): neutral -1 fill.
            hist = Path(d) / 'hist.npz'; np.savez(hist, **self._historical_arrays({'schema': G.SCHEMA, 'games': 2, 'metadata_sha256': NO_EATEN_SHA}))
            old, _ = G.load_snapshot(hist, state_tpl, public_tpl, expected_schema=G.LEGACY_SNAPSHOT_SCHEMA, world_metadata=NO_EATEN_METADATA)
            self.assertEqual(old.states[0].attract_source.dtype, np.dtype('int32'))
            self.assertEqual(old.states[0].attract_source.tolist(), neutral.tolist())

    # ------------------------------------------------------------------ Gen 3 wave-1 enrolment (table-gate ruling)

    def test_wave1_registry_and_schema_generations_are_exact(self):
        """The six Gen 3 wave-1 state leaves are registered by exact full path with suffix, int32 and neutral 0;
        near-miss names are NOT registered; v1 omits every registered leaf, the preserved v2, v3 and v4 omit exactly the
        leaves added after them, v5 is complete and current, and the trusted historical fixture stays bound to v1."""
        canon_sha = 'c754f58c164c8eaa0b76ee853e49f2b52886b78021ffc52f05698a607398ced9'
        for path, suffix in WAVE1_LEAVES:
            with self.subTest(leaf=path):
                rec = G.ADDED_LEAVES[path]
                self.assertEqual(tuple(rec), (path, suffix, 'int32', 0))
                self.assertIs(type(rec.fill), int)
                self.assertEqual(G.get_added_leaf(path), G.make_added_leaf(path, suffix, 'int32', 0))
        # The wave-1 head registered exactly the three PR leaves and the six wave-1 leaves; later heads add the
        # wave-2, wave-3 and wave-4 leaves on top of them.
        self.assertEqual(set(G.ADDED_LEAVES) - set(WAVE2_PATHS + WAVE3_PATHS + WAVE4_PATHS + W06_PATHS + W19_PATHS + WAVE7_PATHS + W17_PATHS + W21_PATHS + W18_PATHS + W24_PATHS + W26_PATHS + W27_PATHS + W25_PATHS),
                         set(PR_LEAVES) | set(WAVE1_PATHS))
        self.assertEqual(set(G.ADDED_LEAVES),
                         set(PR_LEAVES) | set(WAVE1_PATHS) | set(WAVE2_PATHS) | set(WAVE3_PATHS) | set(WAVE4_PATHS)
                         | set(W06_PATHS) | set(W19_PATHS) | set(WAVE7_PATHS) | set(W17_PATHS) | set(W21_PATHS) | set(W18_PATHS) | set(W24_PATHS) | set(W26_PATHS) | set(W27_PATHS) | set(W25_PATHS))
        for absent in ('state.reflect', 'state.residual_ties', 'public.reflect_counter', 'reflect_counter'):
            with self.subTest(absent=absent):
                self.assertNotIn(absent, G.ADDED_LEAVES)
                with self.assertRaises(G.Refused):
                    G.get_added_leaf(absent)
        self.assertEqual(G.LEGACY_SNAPSHOT_SCHEMA, V1)
        self.assertEqual(G.V2_SNAPSHOT_SCHEMA, V2)
        # v3..v9 were the earlier generations; they are preserved here.
        self.assertEqual(G.V3_SNAPSHOT_SCHEMA, V3)
        self.assertEqual(G.V4_SNAPSHOT_SCHEMA, V4)
        self.assertEqual(G.V5_SNAPSHOT_SCHEMA, V5)
        self.assertEqual(G.V6_SNAPSHOT_SCHEMA, V6)
        self.assertEqual(G.V7_SNAPSHOT_SCHEMA, V7)
        self.assertEqual(G.V8_SNAPSHOT_SCHEMA, V8)
        self.assertEqual(G.V9_SNAPSHOT_SCHEMA, V9)
        self.assertEqual(G.V10_SNAPSHOT_SCHEMA, V10)
        self.assertEqual(G.V11_SNAPSHOT_SCHEMA, V11)
        self.assertEqual(G.V12_SNAPSHOT_SCHEMA, V12)
        self.assertEqual(G.V13_SNAPSHOT_SCHEMA, V13)
        self.assertEqual(G.V14_SNAPSHOT_SCHEMA, V14)
        self.assertEqual(G.V15_SNAPSHOT_SCHEMA, V15)
        self.assertEqual(G.V16_SNAPSHOT_SCHEMA, V16)
        self.assertEqual(G.CURRENT_SNAPSHOT_SCHEMA, V17)
        self.assertEqual(G.SNAPSHOT_SCHEMAS[V1].omitted_leaves, V1_OMITTED)
        self.assertEqual(G.SNAPSHOT_SCHEMAS[V2].omitted_leaves, V2_OMITTED)
        self.assertEqual(G.SNAPSHOT_SCHEMAS[V3].omitted_leaves, V3_OMITTED)
        self.assertEqual(G.SNAPSHOT_SCHEMAS[V4].omitted_leaves, V4_OMITTED)
        self.assertEqual(G.SNAPSHOT_SCHEMAS[V5].omitted_leaves, V5_OMITTED)
        self.assertEqual(G.SNAPSHOT_SCHEMAS[V6].omitted_leaves, V6_OMITTED)
        self.assertEqual(G.SNAPSHOT_SCHEMAS[V7].omitted_leaves, V7_OMITTED)
        self.assertEqual(G.SNAPSHOT_SCHEMAS[V8].omitted_leaves, V8_OMITTED)
        self.assertEqual(G.SNAPSHOT_SCHEMAS[V9].omitted_leaves, V9_OMITTED)
        self.assertEqual(G.SNAPSHOT_SCHEMAS[V10].omitted_leaves, V10_OMITTED)
        self.assertEqual(G.SNAPSHOT_SCHEMAS[V11].omitted_leaves, V11_OMITTED)
        self.assertEqual(G.SNAPSHOT_SCHEMAS[V12].omitted_leaves, V12_OMITTED)
        self.assertEqual(G.SNAPSHOT_SCHEMAS[V13].omitted_leaves, V13_OMITTED)
        self.assertEqual(G.SNAPSHOT_SCHEMAS[V14].omitted_leaves, V14_OMITTED)
        self.assertEqual(G.SNAPSHOT_SCHEMAS[V15].omitted_leaves, V15_OMITTED)
        self.assertEqual(G.SNAPSHOT_SCHEMAS[V16].omitted_leaves, V16_OMITTED)
        self.assertEqual(G.SNAPSHOT_SCHEMAS[V17].omitted_leaves, ())
        self.assertEqual(set(V1_OMITTED) - set(V2_OMITTED), set(PR_LEAVES))
        # The wave-1 head's v1/v2 omission sets differ from this head's by exactly the wave-2..8 leaves.
        self.assertEqual(set(V1_OMITTED) - set(WAVE1_HEAD_V1_OMITTED),
                         set(WAVE2_PATHS + WAVE3_PATHS + WAVE4_PATHS + W06_PATHS + W19_PATHS + WAVE7_PATHS + W17_PATHS + W21_PATHS + W18_PATHS + W24_PATHS + W26_PATHS + W27_PATHS + W25_PATHS))
        self.assertEqual(set(V2_OMITTED) - set(WAVE1_HEAD_V2_OMITTED),
                         set(WAVE2_PATHS + WAVE3_PATHS + WAVE4_PATHS + W06_PATHS + W19_PATHS + WAVE7_PATHS + W17_PATHS + W21_PATHS + W18_PATHS + W24_PATHS + W26_PATHS + W27_PATHS + W25_PATHS))
        self.assertEqual(G.get_trusted_historical_fixture(canon_sha).schema_name, V1)

    def test_wave1_engine_state_projection_reproduces_pre_w04_digest(self):
        """On a real ``BattleState`` (``empty_state``): the six wave-1 fields follow ``attract_source`` in field order,
        and the wave-2 field then the wave-3 fields follow them (the wave-3 values have their own test); the wave-1 and
        wave-2 fields are int32 with the registered suffix and all zero, and the unmodified
        ``_digest`` equals the digest of the projection onto the pre-W04 field set. A single non-neutral element on any
        wave-1 or wave-2 field moves the digest."""
        from gpu_engine.state import BattleState, empty_state
        fields = BattleState._fields
        self.assertIn('attract_source', fields)
        self.assertEqual(fields[fields.index('attract_source') + 1:],
                         WAVE1_FIELDS + WAVE2_FIELDS + WAVE3_FIELDS + WAVE4_FIELDS + W06_FIELDS + W19_FIELDS + WAVE7_FIELDS + W17_FIELDS + W21_FIELDS + W18_FIELDS + W24_FIELDS + W26_FIELDS + W27_FIELDS + W25_FIELDS,
                         'every BattleState field after attract_source must be enrolled in ADDED_LEAVES')
        state = BattleState(*(np.asarray(leaf) for leaf in empty_state(2, seed=3)))
        # empty_state holds W17's identity order, a live value here: only the unavailable row (-1) is omitted.
        neutral = state._replace(party_order=np.full((2, 2, 6), -1, np.int32))
        self.assertNotEqual(G._digest(state), G._digest(neutral))
        state = neutral
        for (path, suffix), field in zip(WAVE1_LEAVES + WAVE2_LEAVES, WAVE1_FIELDS + WAVE2_FIELDS):
            a = np.asarray(getattr(state, field))
            self.assertEqual((a.shape, a.dtype), ((2,) + suffix, np.dtype('int32')), field)
            self.assertFalse(a.any(), field)
        Pre = namedtuple('Pre', fields[:fields.index('attract_source') + 1])
        projected = Pre(*(getattr(state, f) for f in Pre._fields))
        self.assertEqual(G._digest(state), G._digest(projected))
        base = G._digest(state)
        for (path, suffix), field in zip(WAVE1_LEAVES + WAVE2_LEAVES, WAVE1_FIELDS + WAVE2_FIELDS):
            with self.subTest(leaf=path):
                arr = np.zeros((2,) + suffix, np.int32); arr[1, 0] = 1
                self.assertNotEqual(G._digest(state._replace(**{field: arr})), base)

    def test_wave1_non_neutral_values_move_every_digest_and_neutral_preserves_legacy_stream(self):
        """Neutral wave-1 leaves leave ``_digest``, ``snapshot_digest`` and ``discrete_snapshot_digest`` equal to the
        pre-W04 layout's; every single non-neutral mutation (positive, negative, last column, whole leaf) on each of the
        six leaves moves all three; the same value on two same-shaped wave-1 leaves, or at two steps, is distinguished;
        a nested or dict impostor named like a wave-1 leaf is never omitted."""
        S, P, _, _ = self._templates()
        S_pre = namedtuple('S_pre', 'hp queued_switch_target queued_run_switch attract_source')
        hp = np.full((2, 2), 7, np.int32)
        qst = np.array([[1, -1], [-1, -1]], np.int32)
        qrs = np.zeros((2, 2), np.bool_)
        steps, req, pub = np.zeros(1, np.int32), np.zeros((1, 2, 2), np.bool_), P(np.full((2,), 3, np.int32))

        def snap(st):
            return G.Snapshot(steps, req, [st], [pub])

        def digests(st):
            return G._digest(st), G.snapshot_digest(snap(st)), discrete_snapshot_digest(snap(st))

        pre = S_pre(hp, qst, qrs, NEUTRAL_SOURCE)
        neutral = S(hp, qst, qrs, NEUTRAL_SOURCE)
        base = digests(pre)
        self.assertEqual(digests(neutral), base)
        seen = {}
        for (path, suffix), field in zip(WAVE1_LEAVES, WAVE1_FIELDS):
            for label, where, value in (('row0_col0_pos', (0, 0), 5), ('row1_last_col', (1, suffix[0] - 1), 1),
                                        ('row0_col1_neg', (0, 1), -1), ('whole_leaf', None, 1)):
                arr = np.zeros((2,) + suffix, np.int32)
                if where is None:
                    arr[...] = value
                else:
                    arr[where] = value
                got = digests(neutral._replace(**{field: arr}))
                with self.subTest(leaf=path, mutation=label):
                    for g, b in zip(got, base):
                        self.assertNotEqual(g, b)
                    self.assertNotIn(got, list(seen.values()))
                seen[(path, label)] = got
                # Restoring neutral restores the legacy digest exactly.
                self.assertEqual(digests(neutral._replace(**{field: np.zeros((2,) + suffix, np.int32)})), base)
        # Same-shaped swapped-path controls: one value on each (2,)-suffix wave-1 leaf, pairwise distinct.
        side_fields = [f for (_, suffix), f in zip(WAVE1_LEAVES, WAVE1_FIELDS) if suffix == (2,)]
        value = np.array([[4, 0], [0, 0]], np.int32)
        per_field = {f: digests(neutral._replace(**{f: value})) for f in side_fields}
        for i, a in enumerate(side_fields):
            for b in side_fields[i + 1:]:
                with self.subTest(swapped=(a, b)):
                    for x, y in zip(per_field[a], per_field[b]):
                        self.assertNotEqual(x, y)
        # Step binding: the same live reflect value at step 0 versus step 1.
        steps2, req2 = np.array([0, 1], np.int32), np.zeros((2, 2, 2), np.bool_)
        live = neutral._replace(reflect_counter=value)
        at0 = G.Snapshot(steps2, req2, [live, neutral], [pub, pub])
        at1 = G.Snapshot(steps2, req2, [neutral, live], [pub, pub])
        self.assertNotEqual(G.snapshot_digest(at0), G.snapshot_digest(at1))
        self.assertNotEqual(discrete_snapshot_digest(at0), discrete_snapshot_digest(at1))
        # Full-path matching only: nested / dict impostors with a wave-1 name are hashed, not omitted.
        S_old = namedtuple('S_old', 'hp')
        Sub = namedtuple('Sub', 'reflect_counter')
        S_nested = namedtuple('S_nested', 'hp sub')
        zeros_s = np.zeros((2, 2), np.int32)
        self.assertNotEqual(G._digest(S_nested(hp, Sub(zeros_s))), G._digest(S_old(hp)))
        self.assertNotEqual(G._digest({'hp': hp, 'residual_tie_draws': np.zeros((2, 8), np.int32)}), G._digest({'hp': hp}))

    def test_wave1_malformed_dtype_shape_batch_refuse_in_every_digest(self):
        """For each wave-1 leaf, a wrong dtype (int64, int16, uint32, bool, float32), the other wave-1 suffix, an extra
        axis, a missing batch axis, an inconsistent batch, or an empty batch REFUSES in ``_digest``,
        ``snapshot_digest`` and ``discrete_snapshot_digest`` (never silently omitted or hashed)."""
        S, P, _, _ = self._templates()
        hp = np.full((2, 2), 7, np.int32)
        steps, req, pub = np.zeros(1, np.int32), np.zeros((1, 2, 2), np.bool_), P(np.full((2,), 3, np.int32))
        neutral = S(hp, np.full((2, 2), -1, np.int32), np.zeros((2, 2), np.bool_))
        for (path, suffix), field in zip(WAVE1_LEAVES, WAVE1_FIELDS):
            other = (8,) if suffix == (2,) else (2,)
            for label, bad, msg in (
                ('int64', np.zeros((2,) + suffix, np.int64), 'expected registered dtype'),
                ('int16', np.zeros((2,) + suffix, np.int16), 'expected registered dtype'),
                ('uint32', np.zeros((2,) + suffix, np.uint32), 'expected registered dtype'),
                ('bool', np.zeros((2,) + suffix, np.bool_), 'expected registered dtype'),
                ('float32', np.zeros((2,) + suffix, np.float32), 'expected registered dtype'),
                ('other_wave1_suffix', np.zeros((2,) + other, np.int32), 'expected shape'),
                ('extra_axis', np.zeros((2,) + suffix + (6,), np.int32), 'expected shape'),
                ('unbatched', np.zeros(suffix, np.int32), 'expected shape'),
                ('inconsistent_batch', np.zeros((3,) + suffix, np.int32), 'disagrees with surrounding batch'),
                ('empty_batch', np.zeros((0,) + suffix, np.int32), 'batch dimension must be positive'),
            ):
                bad_state = neutral._replace(**{field: bad})
                bad_snap = G.Snapshot(steps, req, [bad_state], [pub])
                for fn, arg in ((G._digest, bad_state), (G.snapshot_digest, bad_snap),
                                (discrete_snapshot_digest, bad_snap)):
                    with self.subTest(leaf=path, case=label, fn=fn.__name__):
                        with self.assertRaises(G.Refused) as caught:
                            fn(arg)
                        self.assertIn(msg, str(caught.exception))

    def test_wave1_historical_restoration_and_current_schema_round_trip(self):
        """v1 restores all nine registered leaves neutral; the preserved v2 generation restores exactly the six wave-1
        leaves neutral and keeps its own three; each restored snapshot digests exactly as its historical layout. v2
        loads only under an explicit ``expected_schema`` (never by default, never as v1, never unstamped, never with a
        wave-1 leaf present). A v3 snapshot with non-neutral wave-1 values round-trips byte- and digest-exactly; it is
        refused as v2; swapping two same-shaped stored wave-1 leaves is distinguished by the digest."""
        S, P, state_tpl, public_tpl = self._templates()
        S_old = namedtuple('S_old', 'hp')
        S_pre = namedtuple('S_pre', 'hp queued_switch_target queued_run_switch attract_source')
        hp = np.full((2, 2), 7, np.int32)
        turn = np.full((2,), 3, np.int32)
        steps, req = np.zeros(1, np.int32), np.zeros((1, 2, 2), np.bool_)
        qst = np.array([[2, -1], [-1, 4]], np.int32)
        qrs = np.array([[True, False], [False, True]], np.bool_)
        src = NEUTRAL_SOURCE.copy(); src[1, 0, 2] = 4
        with tempfile.TemporaryDirectory() as d:
            # v1: every registered leaf neutral-filled; digest equals the v1 layout's own.
            v1_path = Path(d) / 'v1.npz'
            np.savez(v1_path, **self._historical_arrays({'schema': G.SCHEMA, 'games': 2, 'metadata_sha256': NO_EATEN_SHA}))
            old, _ = G.load_snapshot(v1_path, state_tpl, public_tpl, expected_schema=V1, world_metadata=NO_EATEN_METADATA)
            for (path, suffix), field in zip(WAVE1_LEAVES, WAVE1_FIELDS):
                a = getattr(old.states[0], field)
                self.assertEqual((a.shape, a.dtype), ((2,) + suffix, np.dtype('int32')), field)
                self.assertFalse(a.any(), field)
            v1_layout = G.Snapshot(steps, req, [S_old(hp)], [P(turn)])
            self.assertEqual(G.snapshot_digest(old), G.snapshot_digest(v1_layout))
            self.assertEqual(discrete_snapshot_digest(old), discrete_snapshot_digest(v1_layout))

            # v2: its three leaves kept (non-neutral), the six wave-1 leaves neutral-filled.
            v2_arrays = self._historical_arrays({'schema': G.SCHEMA, 'games': 2, 'snapshot_schema': V2, 'metadata_sha256': NO_EATEN_SHA})
            v2_arrays.update({'0/state.queued_switch_target': qst, '0/state.queued_run_switch': qrs,
                              '0/state.attract_source': src})
            v2_path = Path(d) / 'v2.npz'
            np.savez(v2_path, **v2_arrays)
            restored, ident = G.load_snapshot(v2_path, state_tpl, public_tpl, expected_schema=V2, world_metadata=NO_EATEN_METADATA)
            self.assertEqual(ident['snapshot_schema'], V2)
            st = restored.states[0]
            self.assertEqual(st.queued_switch_target.tolist(), qst.tolist())
            self.assertEqual(st.queued_run_switch.tolist(), qrs.tolist())
            self.assertEqual(st.attract_source.tolist(), src.tolist())
            for (path, suffix), field in zip(WAVE1_LEAVES, WAVE1_FIELDS):
                a = getattr(st, field)
                self.assertEqual((a.shape, a.dtype), ((2,) + suffix, np.dtype('int32')), field)
                self.assertFalse(a.any(), field)
            v2_layout = G.Snapshot(steps, req, [S_pre(hp, qst, qrs, src)], [P(turn)])
            self.assertEqual(G.snapshot_digest(restored), G.snapshot_digest(v2_layout))
            self.assertEqual(discrete_snapshot_digest(restored), discrete_snapshot_digest(v2_layout))
            for kw in ({}, {'expected_schema': V3}, {'expected_schema': V1}):
                with self.subTest(v2_refused=kw):
                    with self.assertRaises(G.Refused) as caught:
                        G.load_snapshot(v2_path, state_tpl, public_tpl, **kw)
                    self.assertIn('historical downgrade refused', str(caught.exception))
            unstamped = dict(v2_arrays, identity=_encode_identity({'schema': G.SCHEMA, 'games': 2}))
            unstamped_path = Path(d) / 'v2_unstamped.npz'
            np.savez(unstamped_path, **unstamped)
            with self.assertRaises(G.Refused) as caught:
                G.load_snapshot(unstamped_path, state_tpl, public_tpl, expected_schema=V2)
            self.assertIn('missing snapshot_schema stamp', str(caught.exception))
            for path in WAVE1_PATHS:
                with self.subTest(v2_with_wave1_leaf=path):
                    suffix = dict(WAVE1_LEAVES)[path]
                    partial = dict(v2_arrays, **{f'0/{path}': np.zeros((2,) + suffix, np.int32)})
                    partial_path = Path(d) / f'v2_partial_{path}.npz'
                    np.savez(partial_path, **partial)
                    with self.assertRaises(G.Refused) as caught:
                        G.load_snapshot(partial_path, state_tpl, public_tpl, expected_schema=V2)
                    self.assertIn('partial or mismatched layout', str(caught.exception))

            # Current-generation round trip with distinct non-neutral values on every wave-1 leaf (the later leaves stay
            # neutral here; they have their own round trips). This head stamps v5, the wave-1 head stamped v3.
            live_values = tuple(
                (np.arange(2 * suffix[0], dtype=np.int32).reshape((2,) + suffix) + 1 + 10 * k)
                for k, (_, suffix) in enumerate(WAVE1_LEAVES))
            live = S(hp, qst, qrs, src, *live_values)
            snap_live = G.Snapshot(steps, req, [live], [P(turn)])
            cur = Path(d) / 'v3.npz'
            G.save_snapshot(cur, snap_live, schema=G.SCHEMA, games=2)
            with np.load(cur, allow_pickle=False) as data:
                stored = {k: data[k] for k in data.files}
            for path in WAVE1_PATHS + WAVE2_PATHS + WAVE3_PATHS + WAVE4_PATHS + W06_PATHS:
                self.assertIn(f'0/{path}', stored)
            loaded, ident = G.load_snapshot(cur, state_tpl, public_tpl)
            self.assertEqual(ident['snapshot_schema'], V17)
            for field, want in zip(WAVE1_FIELDS, live_values):
                got = getattr(loaded.states[0], field)
                self.assertEqual(got.dtype, np.dtype('int32'))
                self.assertTrue(np.array_equal(got, want), field)
            self.assertEqual(G.snapshot_digest(loaded), G.snapshot_digest(snap_live))
            self.assertEqual(discrete_snapshot_digest(loaded), discrete_snapshot_digest(snap_live))
            self.assertNotEqual(G.snapshot_digest(loaded), G.snapshot_digest(v2_layout))
            with self.assertRaises(G.Refused):
                G.load_snapshot(cur, state_tpl, public_tpl, expected_schema=V2)
            swapped = dict(stored)
            swapped['0/state.reflect_counter'] = stored['0/state.light_screen_counter']
            swapped['0/state.light_screen_counter'] = stored['0/state.reflect_counter']
            swapped_path = Path(d) / 'v3_swapped.npz'
            np.savez(swapped_path, **swapped)
            swapped_loaded, _ = G.load_snapshot(swapped_path, state_tpl, public_tpl)
            self.assertNotEqual(G.snapshot_digest(swapped_loaded), G.snapshot_digest(loaded))
            self.assertNotEqual(discrete_snapshot_digest(swapped_loaded), discrete_snapshot_digest(loaded))

    # ------------------------------------------------------------------ Gen 3 wave-2 enrolment (multihit_draws)

    def test_wave2_registry_and_schema_generations_are_exact(self):
        """The Gen 3 wave-2 leaf is registered by exact full path ``state.multihit_draws`` with suffix (2, 20), int32
        and neutral 0, and no other path names it; v1, v2 and the preserved wave-1 generation v3 omit it, the preserved
        wave-2 generation v4 has it, v3 and v4 resolve only when explicitly expected, and the trusted historical fixture
        stays bound to v1."""
        canon_sha = 'c754f58c164c8eaa0b76ee853e49f2b52886b78021ffc52f05698a607398ced9'
        for path, suffix in WAVE2_LEAVES:
            with self.subTest(leaf=path):
                rec = G.ADDED_LEAVES[path]
                self.assertEqual(tuple(rec), (path, suffix, 'int32', 0))
                self.assertIs(type(rec.fill), int)
                self.assertEqual(G.get_added_leaf(path), G.make_added_leaf(path, suffix, 'int32', 0))
        self.assertEqual(tuple(G.ADDED_LEAVES['state.multihit_draws']), ('state.multihit_draws', (2, 20), 'int32', 0))
        for absent in ('public.multihit_draws', 'state.multihit', 'state.multihit_draws.bank', 'state.multihit_twin',
                       'multihit_draws'):
            with self.subTest(absent=absent):
                self.assertNotIn(absent, G.ADDED_LEAVES)
                with self.assertRaises(G.Refused):
                    G.get_added_leaf(absent)
        self.assertEqual(G.V3_SNAPSHOT_SCHEMA, V3)
        self.assertEqual(set(G.SNAPSHOT_SCHEMAS), {V1, V2, V3, V4, V5, V6, V7, V8, V9, V10, V11, V12, V13, V14, V15, V16, V17})
        # The wave-2 head's v3 omission set was the one wave-2 leaf; here v3 also omits the wave-3..8 leaves.
        self.assertEqual(WAVE2_HEAD_V3_OMITTED, ('state.multihit_draws',))
        self.assertEqual(set(G.SNAPSHOT_SCHEMAS[V3].omitted_leaves) - set(WAVE3_PATHS + WAVE4_PATHS + W06_PATHS + W19_PATHS + WAVE7_PATHS + W17_PATHS + W21_PATHS + W18_PATHS + W24_PATHS + W26_PATHS + W27_PATHS + W25_PATHS),
                         set(WAVE2_HEAD_V3_OMITTED))
        for name in (V1, V2, V3):
            with self.subTest(historical=name):
                self.assertIn('state.multihit_draws', G.SNAPSHOT_SCHEMAS[name].omitted_leaves)
        self.assertNotIn('state.multihit_draws', G.SNAPSHOT_SCHEMAS[V4].omitted_leaves)
        self.assertEqual(G.get_snapshot_schema(V3), G.make_snapshot_schema(V3, V3_OMITTED))
        self.assertEqual(G.resolve_snapshot_schema({'snapshot_schema': V4}, expected_schema=V4),
                         G.make_snapshot_schema(V4, V4_OMITTED))
        self.assertEqual(G.resolve_snapshot_schema({'snapshot_schema': V3}, expected_schema=V3),
                         G.make_snapshot_schema(V3, V3_OMITTED))
        for kw in ({}, {'expected_schema': V4}, {'expected_schema': V2}):
            with self.subTest(v3_resolve_refused=kw):
                with self.assertRaises(G.Refused) as caught:
                    G.resolve_snapshot_schema({'snapshot_schema': V3}, **kw)
                self.assertIn('historical downgrade refused', str(caught.exception))
        with self.assertRaises(G.Refused) as caught:
            G.resolve_snapshot_schema({'snapshot_schema': V4}, expected_schema=V3)
        self.assertIn('historical downgrade refused', str(caught.exception))
        self.assertEqual(G.get_trusted_historical_fixture(canon_sha).schema_name, V1)

    def test_wave2_engine_state_projection_reproduces_wave1_digest(self):
        """On a real ``BattleState`` (``empty_state``): ``multihit_draws`` directly follows ``residual_tie_draws`` and
        only the wave-3 fields follow it; it is int32 (B, 2, 20) and all zero; the unmodified ``_digest`` equals the digest of the projection
        onto the wave-1 field set (every field up to ``residual_tie_draws``), the layout the wave-1 head digested. Every
        single non-neutral mutation of the wave-2 leaf (positive, negative, last column, whole leaf) moves the digest,
        each to a distinct value, and restoring zero restores it."""
        from gpu_engine.state import BattleState, empty_state
        fields = BattleState._fields
        self.assertIn('residual_tie_draws', fields)
        self.assertEqual(fields[fields.index('residual_tie_draws') + 1:],
                         WAVE2_FIELDS + WAVE3_FIELDS + WAVE4_FIELDS + W06_FIELDS + W19_FIELDS + WAVE7_FIELDS + W17_FIELDS + W21_FIELDS + W18_FIELDS + W24_FIELDS + W26_FIELDS + W27_FIELDS + W25_FIELDS,
                         'every BattleState field after residual_tie_draws must be enrolled in ADDED_LEAVES')
        state = BattleState(*(np.asarray(leaf) for leaf in empty_state(2, seed=3)))
        neutral = state._replace(party_order=np.full((2, 2, 6), -1, np.int32))
        self.assertNotEqual(G._digest(state), G._digest(neutral))
        state = neutral
        for (path, suffix), field in zip(WAVE2_LEAVES, WAVE2_FIELDS):
            a = np.asarray(getattr(state, field))
            self.assertEqual((a.shape, a.dtype), ((2,) + suffix, np.dtype('int32')), field)
            self.assertFalse(a.any(), field)
        Wave1 = namedtuple('Wave1', fields[:fields.index('residual_tie_draws') + 1])
        projected = Wave1(*(getattr(state, f) for f in Wave1._fields))
        base = G._digest(state)
        self.assertEqual(base, G._digest(projected))
        seen = []
        for label, where, value in (('lane0_seat0_col0_pos', (0, 0, 0), 5), ('lane1_seat1_last_col', (1, 1, 19), 1),
                                    ('lane0_seat1_col3_neg', (0, 1, 3), -1), ('whole_leaf', None, 1)):
            arr = np.zeros((2, 2, 20), np.int32)
            if where is None:
                arr[...] = value
            else:
                arr[where] = value
            with self.subTest(mutation=label):
                got = G._digest(state._replace(multihit_draws=arr))
                self.assertNotEqual(got, base)
                self.assertNotIn(got, seen)
                seen.append(got)
        self.assertEqual(G._digest(state._replace(multihit_draws=np.zeros((2, 2, 20), np.int32))), base)

    def test_wave2_non_neutral_values_move_every_digest_and_neutral_preserves_wave1_stream(self):
        """A neutral wave-2 leaf leaves ``_digest``, ``snapshot_digest`` and ``discrete_snapshot_digest`` equal to the
        wave-1 layout's (with neutral and with live wave-1 values); every single non-neutral mutation (positive,
        negative, last column of the (2, 20) bank, whole leaf) moves all three, each to a distinct value; the same value
        on the wave-2 leaf and on another added leaf, a byte-identical bank under a same-shaped second registered path,
        or the same bank at two steps, is distinguished; a nested or dict impostor named like the leaf is never omitted."""
        S, P, _, _ = self._templates()
        S_w1 = namedtuple('S_w1', ('hp', 'queued_switch_target', 'queued_run_switch', 'attract_source') + WAVE1_FIELDS)
        hp = np.full((2, 2), 7, np.int32)
        qst = np.array([[1, -1], [-1, -1]], np.int32)
        qrs = np.zeros((2, 2), np.bool_)
        steps, req, pub = np.zeros(1, np.int32), np.zeros((1, 2, 2), np.bool_), P(np.full((2,), 3, np.int32))

        def snap(st):
            return G.Snapshot(steps, req, [st], [pub])

        def digests(st):
            return G._digest(st), G.snapshot_digest(snap(st)), discrete_snapshot_digest(snap(st))

        wave1_layout = S_w1(hp, qst, qrs, NEUTRAL_SOURCE, *_wave1_arrays(2))
        neutral = S(hp, qst, qrs, NEUTRAL_SOURCE)
        base = digests(wave1_layout)
        self.assertEqual(digests(neutral), base)
        live_reflect = np.array([[3, 0], [0, 2]], np.int32)
        live_ties = np.zeros((2, 8), np.int32); live_ties[1, 7] = 9
        self.assertEqual(digests(neutral._replace(reflect_counter=live_reflect, residual_tie_draws=live_ties)),
                         digests(wave1_layout._replace(reflect_counter=live_reflect, residual_tie_draws=live_ties)))
        seen = {}
        for label, where, value in (('lane0_seat0_col0_pos', (0, 0, 0), 5), ('lane1_seat1_last_col', (1, 1, 19), 1),
                                    ('lane0_seat1_col1_neg', (0, 1, 1), -1), ('lane1_seat0_last_col_neg', (1, 0, 19), -3),
                                    ('whole_leaf', None, 1)):
            arr = np.zeros((2, 2, 20), np.int32)
            if where is None:
                arr[...] = value
            else:
                arr[where] = value
            got = digests(neutral._replace(multihit_draws=arr))
            with self.subTest(mutation=label):
                for g, b in zip(got, base):
                    self.assertNotEqual(g, b)
                self.assertNotIn(got, list(seen.values()))
            seen[label] = got
            # Restoring neutral restores the wave-1 layout's digests exactly.
            self.assertEqual(digests(neutral._replace(multihit_draws=np.zeros((2, 2, 20), np.int32))), base)
        # The same value 4 on the wave-2 leaf and on two other added leaves, pairwise distinct in all three digests.
        on_multihit = np.zeros((2, 2, 20), np.int32); on_multihit[0, 0, 0] = 4
        on_ties = np.zeros((2, 8), np.int32); on_ties[0, 0] = 4
        on_reflect = np.zeros((2, 2), np.int32); on_reflect[0, 0] = 4
        per_leaf = {
            'multihit_draws': digests(neutral._replace(multihit_draws=on_multihit)),
            'residual_tie_draws': digests(neutral._replace(residual_tie_draws=on_ties)),
            'reflect_counter': digests(neutral._replace(reflect_counter=on_reflect)),
        }
        names = sorted(per_leaf)
        for i, a in enumerate(names):
            for b in names[i + 1:]:
                with self.subTest(same_value=(a, b)):
                    for x, y in zip(per_leaf[a], per_leaf[b]):
                        self.assertNotEqual(x, y)
        # Step binding: the same live bank at step 0 versus step 1.
        steps2, req2 = np.array([0, 1], np.int32), np.zeros((2, 2, 2), np.bool_)
        live = neutral._replace(multihit_draws=on_multihit)
        at0 = G.Snapshot(steps2, req2, [live, neutral], [pub, pub])
        at1 = G.Snapshot(steps2, req2, [neutral, live], [pub, pub])
        self.assertNotEqual(G.snapshot_digest(at0), G.snapshot_digest(at1))
        self.assertNotEqual(discrete_snapshot_digest(at0), discrete_snapshot_digest(at1))
        # Byte-identical bank under a same-shaped second registered path (a patched registry): the path binds the bytes.
        S_twin = namedtuple('S_twin', 'hp multihit_draws multihit_twin')
        twin_prescribed = (
            ('state.multihit_draws', (2, 20), 'int32', 0),
            ('state.multihit_twin', (2, 20), 'int32', 0),
        )
        twin_leaves = MappingProxyType({
            'state.multihit_draws': G.make_added_leaf('state.multihit_draws', (2, 20), 'int32', 0),
            'state.multihit_twin': G.make_added_leaf('state.multihit_twin', (2, 20), 'int32', 0),
        })
        zeros_b = np.zeros((2, 2, 20), np.int32)
        with mock.patch.multiple(G, _PRESCRIBED_ADDED_LEAVES=twin_prescribed, ADDED_LEAVES=twin_leaves):
            on_first = S_twin(hp, on_multihit, zeros_b)
            on_second = S_twin(hp, zeros_b, on_multihit)
            self.assertNotEqual(G._digest(on_first), G._digest(on_second))
            self.assertNotEqual(G.snapshot_digest(snap(on_first)), G.snapshot_digest(snap(on_second)))
            self.assertNotEqual(discrete_snapshot_digest(snap(on_first)), discrete_snapshot_digest(snap(on_second)))
        _assert_registry_identities_restored()
        # Full-path matching only: nested / dict impostors with the wave-2 name are hashed, not omitted.
        S_old = namedtuple('S_old', 'hp')
        Sub = namedtuple('Sub', 'multihit_draws')
        S_nested = namedtuple('S_nested', 'hp sub')
        self.assertNotEqual(G._digest(S_nested(hp, Sub(zeros_b))), G._digest(S_old(hp)))
        self.assertNotEqual(G._digest({'hp': hp, 'multihit_draws': zeros_b}), G._digest({'hp': hp}))

    def test_wave2_malformed_dtype_shape_batch_refuse_in_every_digest(self):
        """For the wave-2 leaf, a wrong dtype (int64, int16, uint32, bool, float32), a wrong suffix ((20,), (20, 2),
        (2, 19), a wave-1 suffix), an extra axis, an inconsistent batch, or an empty batch REFUSES in ``_digest``,
        ``snapshot_digest`` and ``discrete_snapshot_digest`` (never silently omitted or hashed)."""
        S, P, _, _ = self._templates()
        hp = np.full((2, 2), 7, np.int32)
        steps, req, pub = np.zeros(1, np.int32), np.zeros((1, 2, 2), np.bool_), P(np.full((2,), 3, np.int32))
        neutral = S(hp, np.full((2, 2), -1, np.int32), np.zeros((2, 2), np.bool_))
        for label, bad, msg in (
            ('int64', np.zeros((2, 2, 20), np.int64), 'expected registered dtype'),
            ('int16', np.zeros((2, 2, 20), np.int16), 'expected registered dtype'),
            ('uint32', np.zeros((2, 2, 20), np.uint32), 'expected registered dtype'),
            ('bool', np.zeros((2, 2, 20), np.bool_), 'expected registered dtype'),
            ('float32', np.zeros((2, 2, 20), np.float32), 'expected registered dtype'),
            ('suffix_20', np.zeros((2, 20), np.int32), 'expected shape'),
            ('suffix_20_2', np.zeros((2, 20, 2), np.int32), 'expected shape'),
            ('suffix_2_19', np.zeros((2, 2, 19), np.int32), 'expected shape'),
            ('wave1_ties_suffix', np.zeros((2, 8), np.int32), 'expected shape'),
            ('extra_axis', np.zeros((2, 2, 20, 1), np.int32), 'expected shape'),
            ('inconsistent_batch', np.zeros((3, 2, 20), np.int32), 'disagrees with surrounding batch'),
            ('empty_batch', np.zeros((0, 2, 20), np.int32), 'batch dimension must be positive'),
        ):
            bad_state = neutral._replace(multihit_draws=bad)
            bad_snap = G.Snapshot(steps, req, [bad_state], [pub])
            for fn, arg in ((G._digest, bad_state), (G.snapshot_digest, bad_snap),
                            (discrete_snapshot_digest, bad_snap)):
                with self.subTest(case=label, fn=fn.__name__):
                    with self.assertRaises(G.Refused) as caught:
                        fn(arg)
                    self.assertIn(msg, str(caught.exception))

    def test_wave2_historical_v3_restoration_and_current_round_trip(self):
        """Exact predecessor reconstruction: a snapshot written at the wave-1 layout (v3 stamp, the six wave-1 leaves
        live, no later leaf) loads under an explicit ``expected_schema`` v3 with the wave-2 leaf neutral-filled and
        digests exactly as the wave-1 layout. Omission negatives: v3 never loads by default, as v4 or v5, unstamped, or
        with the wave-2 leaf present (neutral or live); a file claiming v4 that omits the wave-2 leaf refuses. A current
        snapshot with a non-neutral bank round-trips byte- and digest-exactly, is refused as any historical generation,
        and a one-cell change in its stored bank moves both digests."""
        S, P, state_tpl, public_tpl = self._templates()
        S_w1 = namedtuple('S_w1', ('hp', 'queued_switch_target', 'queued_run_switch', 'attract_source') + WAVE1_FIELDS)
        hp = np.full((2, 2), 7, np.int32)
        turn = np.full((2,), 3, np.int32)
        steps, req = np.zeros(1, np.int32), np.zeros((1, 2, 2), np.bool_)
        qst = np.array([[2, -1], [-1, 4]], np.int32)
        qrs = np.array([[True, False], [False, True]], np.bool_)
        src = NEUTRAL_SOURCE.copy(); src[1, 0, 2] = 4
        w1_live = tuple(
            (np.arange(2 * suffix[0], dtype=np.int32).reshape((2,) + suffix) + 1 + 10 * k)
            for k, (_, suffix) in enumerate(WAVE1_LEAVES))
        wave1_layout = G.Snapshot(steps, req, [S_w1(hp, qst, qrs, src, *w1_live)], [P(turn)])
        with tempfile.TemporaryDirectory() as d:
            # A file at the wave-1 layout, written independently of save_snapshot (which writes only the current one).
            v3_arrays = self._historical_arrays({'schema': G.SCHEMA, 'games': 2, 'snapshot_schema': V3, 'metadata_sha256': NO_EATEN_SHA})
            v3_arrays.update({'0/state.queued_switch_target': qst, '0/state.queued_run_switch': qrs,
                              '0/state.attract_source': src})
            v3_arrays.update({f'0/{path}': value for path, value in zip(WAVE1_PATHS, w1_live)})
            for path in WAVE2_PATHS:
                self.assertNotIn(f'0/{path}', v3_arrays)
            v3_path = Path(d) / 'v3.npz'
            np.savez(v3_path, **v3_arrays)
            restored, ident = G.load_snapshot(v3_path, state_tpl, public_tpl, expected_schema=V3, world_metadata=NO_EATEN_METADATA)
            self.assertEqual(ident['snapshot_schema'], V3)
            st = restored.states[0]
            self.assertEqual(st.hp.tolist(), hp.tolist())
            self.assertEqual(st.queued_switch_target.tolist(), qst.tolist())
            self.assertEqual(st.queued_run_switch.tolist(), qrs.tolist())
            self.assertEqual(st.attract_source.tolist(), src.tolist())
            for field, want in zip(WAVE1_FIELDS, w1_live):
                got = getattr(st, field)
                self.assertEqual(got.dtype, np.dtype('int32'))
                self.assertTrue(np.array_equal(got, want), field)
            for (path, suffix), field in zip(WAVE2_LEAVES, WAVE2_FIELDS):
                a = getattr(st, field)
                self.assertEqual((a.shape, a.dtype), ((2,) + suffix, np.dtype('int32')), field)
                self.assertFalse(a.any(), field)
            self.assertEqual(G.snapshot_digest(restored), G.snapshot_digest(wave1_layout))
            self.assertEqual(discrete_snapshot_digest(restored), discrete_snapshot_digest(wave1_layout))
            self.assertEqual(G._digest(st), G._digest(wave1_layout.states[0]))

            # Omission negatives on the historical side.
            for kw in ({}, {'expected_schema': V17}, {'expected_schema': V16}, {'expected_schema': V15}, {'expected_schema': V14}, {'expected_schema': V13}, {'expected_schema': V12}, {'expected_schema': V11}, {'expected_schema': V10}, {'expected_schema': V9}, {'expected_schema': V8},
                       {'expected_schema': V7}, {'expected_schema': V6}, {'expected_schema': V5}, {'expected_schema': V4},
                       {'expected_schema': V2}, {'expected_schema': V1}):
                with self.subTest(v3_refused=kw):
                    with self.assertRaises(G.Refused) as caught:
                        G.load_snapshot(v3_path, state_tpl, public_tpl, **kw)
                    self.assertIn('historical downgrade refused', str(caught.exception))
            unstamped = dict(v3_arrays, identity=_encode_identity({'schema': G.SCHEMA, 'games': 2}))
            unstamped_path = Path(d) / 'v3_unstamped.npz'
            np.savez(unstamped_path, **unstamped)
            with self.assertRaises(G.Refused) as caught:
                G.load_snapshot(unstamped_path, state_tpl, public_tpl, expected_schema=V3)
            self.assertIn('missing snapshot_schema stamp', str(caught.exception))
            live_bank = np.zeros((2, 2, 20), np.int32); live_bank[1, 1, 19] = 2
            for label, bank in (('neutral_bank', np.zeros((2, 2, 20), np.int32)), ('live_bank', live_bank)):
                with self.subTest(v3_with_wave2_leaf=label):
                    partial = dict(v3_arrays, **{'0/state.multihit_draws': bank})
                    partial_path = Path(d) / f'v3_with_{label}.npz'
                    np.savez(partial_path, **partial)
                    with self.assertRaises(G.Refused) as caught:
                        G.load_snapshot(partial_path, state_tpl, public_tpl, expected_schema=V3)
                    self.assertIn('partial or mismatched layout', str(caught.exception))
            # Omission negative on the wave-2 side: a file claiming v4 that omits the wave-2 leaf.
            claims_v4 = dict(v3_arrays, identity=_encode_identity({'schema': G.SCHEMA, 'games': 2,
                                                                    'snapshot_schema': V4}))
            claims_v4_path = Path(d) / 'claims_v4_without_multihit.npz'
            np.savez(claims_v4_path, **claims_v4)
            with self.assertRaises(G.Refused) as caught:
                G.load_snapshot(claims_v4_path, state_tpl, public_tpl, expected_schema=V4)
            self.assertIn('missing required leaf 0/state.multihit_draws', str(caught.exception))
            self.assertIn(V4, str(caught.exception))
            with self.assertRaises(G.Refused) as caught:
                G.load_snapshot(claims_v4_path, state_tpl, public_tpl)
            self.assertIn('historical downgrade refused', str(caught.exception))

            # Current v5 round trip with a non-neutral bank on the wave-2 leaf (the wave-3 leaves stay neutral).
            bank = (np.arange(2 * 2 * 20, dtype=np.int32).reshape((2, 2, 20)) % 7) + 1
            live = S(hp, qst, qrs, src, *w1_live, bank)
            snap_live = G.Snapshot(steps, req, [live], [P(turn)])
            cur = Path(d) / 'v5.npz'
            G.save_snapshot(cur, snap_live, schema=G.SCHEMA, games=2)
            with np.load(cur, allow_pickle=False) as data:
                stored = {k: data[k] for k in data.files}
            self.assertEqual(json.loads(stored['identity'].tobytes()).get('snapshot_schema'), V17)
            self.assertIn('0/state.multihit_draws', stored)
            self.assertTrue(np.array_equal(stored['0/state.multihit_draws'], bank))
            loaded, ident = G.load_snapshot(cur, state_tpl, public_tpl)
            self.assertEqual(ident['snapshot_schema'], V17)
            got = loaded.states[0].multihit_draws
            self.assertEqual(got.dtype, np.dtype('int32'))
            self.assertTrue(np.array_equal(got, bank))
            self.assertEqual(G.snapshot_digest(loaded), G.snapshot_digest(snap_live))
            self.assertEqual(discrete_snapshot_digest(loaded), discrete_snapshot_digest(snap_live))
            self.assertNotEqual(G.snapshot_digest(loaded), G.snapshot_digest(wave1_layout))
            self.assertNotEqual(discrete_snapshot_digest(loaded), discrete_snapshot_digest(wave1_layout))
            for kw in ({'expected_schema': V5}, {'expected_schema': V4}, {'expected_schema': V3}, {'expected_schema': V2},
                       {'expected_schema': V1}):
                with self.subTest(v5_refused=kw):
                    with self.assertRaises(G.Refused) as caught:
                        G.load_snapshot(cur, state_tpl, public_tpl, **kw)
                    self.assertIn('historical downgrade refused', str(caught.exception))
            # A one-cell change in the stored bank (last column) is caught by both digests.
            tampered = dict(stored)
            changed = stored['0/state.multihit_draws'].copy(); changed[1, 1, 19] += 1
            tampered['0/state.multihit_draws'] = changed
            tampered_path = Path(d) / 'v5_one_cell.npz'
            np.savez(tampered_path, **tampered)
            tampered_loaded, _ = G.load_snapshot(tampered_path, state_tpl, public_tpl)
            self.assertNotEqual(G.snapshot_digest(tampered_loaded), G.snapshot_digest(loaded))
            self.assertNotEqual(discrete_snapshot_digest(tampered_loaded), discrete_snapshot_digest(loaded))
            # Stripping the bank from the v5 file refuses.
            stripped = {k: v for k, v in stored.items() if k != '0/state.multihit_draws'}
            stripped_path = Path(d) / 'v5_stripped.npz'
            np.savez(stripped_path, **stripped)
            with self.assertRaises(G.Refused) as caught:
                G.load_snapshot(stripped_path, state_tpl, public_tpl)
            self.assertIn('missing required leaf 0/state.multihit_draws', str(caught.exception))

    # ------------------------------------------------------------------ Gen 3 wave-3 enrolment (W08's five, W12's one)

    def test_wave3_registry_and_schema_generations_are_exact(self):
        """The six Gen 3 wave-3 leaves are registered by exact full path with suffix (2,), int32 and neutral 0, except
        ``state.future_source`` whose neutral is -1 (no slot); the preserved wave-2 generation v4 omits exactly them, v5
        is complete and current, and v4 resolves only when explicitly expected."""
        for path, fill in WAVE3_LEAVES:
            with self.subTest(leaf=path):
                rec = G.ADDED_LEAVES[path]
                self.assertEqual(tuple(rec), (path, (2,), 'int32', fill))
                self.assertIs(type(rec.fill), int)
        for absent in ('public.future_counter', 'state.future_slot', 'state.delayed_accuracy', 'active_move_actions'):
            with self.subTest(absent=absent):
                self.assertNotIn(absent, G.ADDED_LEAVES)
                with self.assertRaises(G.Refused):
                    G.get_added_leaf(absent)
        self.assertEqual(G.V4_SNAPSHOT_SCHEMA, V4)
        self.assertEqual(G.V5_SNAPSHOT_SCHEMA, V5)
        self.assertEqual(G.V6_SNAPSHOT_SCHEMA, V6)
        self.assertEqual(G.V7_SNAPSHOT_SCHEMA, V7)
        self.assertEqual(G.V8_SNAPSHOT_SCHEMA, V8)
        self.assertEqual(G.V9_SNAPSHOT_SCHEMA, V9)
        self.assertEqual(G.V10_SNAPSHOT_SCHEMA, V10)
        self.assertEqual(G.V11_SNAPSHOT_SCHEMA, V11)
        self.assertEqual(G.V12_SNAPSHOT_SCHEMA, V12)
        self.assertEqual(G.V13_SNAPSHOT_SCHEMA, V13)
        self.assertEqual(G.V14_SNAPSHOT_SCHEMA, V14)
        self.assertEqual(G.CURRENT_SNAPSHOT_SCHEMA, V17)
        self.assertEqual(G.SNAPSHOT_SCHEMAS[V4].omitted_leaves, V4_OMITTED)
        self.assertEqual(G.SNAPSHOT_SCHEMAS[V5].omitted_leaves, V5_OMITTED)
        self.assertEqual(G.SNAPSHOT_SCHEMAS[V6].omitted_leaves, V6_OMITTED)
        self.assertEqual(G.SNAPSHOT_SCHEMAS[V7].omitted_leaves, V7_OMITTED)
        self.assertEqual(G.SNAPSHOT_SCHEMAS[V8].omitted_leaves, V8_OMITTED)
        self.assertEqual(G.SNAPSHOT_SCHEMAS[V9].omitted_leaves, V9_OMITTED)
        self.assertEqual(G.SNAPSHOT_SCHEMAS[V10].omitted_leaves, V10_OMITTED)
        self.assertEqual(G.SNAPSHOT_SCHEMAS[V11].omitted_leaves, V11_OMITTED)
        self.assertEqual(G.SNAPSHOT_SCHEMAS[V12].omitted_leaves, V12_OMITTED)
        self.assertEqual(G.SNAPSHOT_SCHEMAS[V13].omitted_leaves, V13_OMITTED)
        self.assertEqual(G.resolve_snapshot_schema({'snapshot_schema': V17}), G.make_snapshot_schema(V17, ()))
        self.assertEqual(G.resolve_snapshot_schema({'snapshot_schema': V9}, expected_schema=V9),
                         G.make_snapshot_schema(V9, V9_OMITTED))
        self.assertEqual(G.resolve_snapshot_schema({'snapshot_schema': V8}, expected_schema=V8),
                         G.make_snapshot_schema(V8, V8_OMITTED))
        self.assertEqual(G.resolve_snapshot_schema({'snapshot_schema': V7}, expected_schema=V7),
                         G.make_snapshot_schema(V7, V7_OMITTED))
        self.assertEqual(G.resolve_snapshot_schema({'snapshot_schema': V6}, expected_schema=V6),
                         G.make_snapshot_schema(V6, V6_OMITTED))
        self.assertEqual(G.resolve_snapshot_schema({'snapshot_schema': V5}, expected_schema=V5),
                         G.make_snapshot_schema(V5, V5_OMITTED))
        for name, wave2_head in ((V1, WAVE2_HEAD_V1_OMITTED), (V2, WAVE2_HEAD_V2_OMITTED), (V3, WAVE2_HEAD_V3_OMITTED),
                                 (V4, ())):
            with self.subTest(historical=name):
                omitted = G.SNAPSHOT_SCHEMAS[name].omitted_leaves
                self.assertEqual(set(omitted) - set(wave2_head),
                                 set(WAVE3_PATHS + WAVE4_PATHS + W06_PATHS + W19_PATHS + WAVE7_PATHS + W17_PATHS + W21_PATHS + W18_PATHS + W24_PATHS + W26_PATHS + W27_PATHS + W25_PATHS))
                self.assertEqual(set(wave2_head) - set(omitted), set())
        for kw in ({}, {'expected_schema': V17}, {'expected_schema': V16}, {'expected_schema': V15}, {'expected_schema': V14}, {'expected_schema': V13}, {'expected_schema': V12}, {'expected_schema': V11}, {'expected_schema': V10}, {'expected_schema': V9}, {'expected_schema': V8},
                   {'expected_schema': V7}, {'expected_schema': V6}, {'expected_schema': V5}, {'expected_schema': V3}):
            with self.subTest(v4_resolve_refused=kw):
                with self.assertRaises(G.Refused) as caught:
                    G.resolve_snapshot_schema({'snapshot_schema': V4}, **kw)
                self.assertIn('historical downgrade refused', str(caught.exception))

    def test_wave3_engine_state_projection_reproduces_wave2_digest(self):
        """On a real ``BattleState`` (``empty_state``): the six wave-3 fields are the last fields, in registered order,
        each int32 (B, 2) at its registered fill, and ``_digest`` equals the digest of the projection onto the wave-2
        field set. One changed cell on any wave-3 field moves the digest to a distinct value; for ``future_source`` the
        value 0 (party slot 0) is live, not neutral."""
        from gpu_engine.state import BattleState, empty_state
        fields = BattleState._fields
        self.assertEqual(fields[fields.index('multihit_draws') + 1:],
                         WAVE3_FIELDS + WAVE4_FIELDS + W06_FIELDS + W19_FIELDS + WAVE7_FIELDS + W17_FIELDS + W21_FIELDS + W18_FIELDS + W24_FIELDS + W26_FIELDS + W27_FIELDS + W25_FIELDS)
        state = BattleState(*(np.asarray(leaf) for leaf in empty_state(2, seed=3)))
        neutral = state._replace(party_order=np.full((2, 2, 6), -1, np.int32))
        self.assertNotEqual(G._digest(state), G._digest(neutral))
        state = neutral
        Wave2 = namedtuple('Wave2', fields[:fields.index('multihit_draws') + 1])
        base = G._digest(state)
        self.assertEqual(base, G._digest(Wave2(*(getattr(state, f) for f in Wave2._fields))))
        seen = [base]
        for (path, fill), field in zip(WAVE3_LEAVES, WAVE3_FIELDS):
            with self.subTest(leaf=path):
                a = np.asarray(getattr(state, field))
                self.assertEqual((a.shape, a.dtype), ((2, 2), np.dtype('int32')))
                self.assertEqual(a.tolist(), [[fill, fill], [fill, fill]])
                arr = np.full((2, 2), fill, np.int32); arr[1, 0] = fill + 1
                got = G._digest(state._replace(**{field: arr}))
                self.assertNotIn(got, seen)
                seen.append(got)

    def test_wave3_values_are_digested_and_a_v4_file_restores_neutral(self):
        """Neutral wave-3 leaves preserve all three digests of the wave-2 layout and one live cell on each leaf moves all
        three, pairwise distinct. A file at the wave-2 layout (v4 stamp, live bank) loads only under an explicit
        ``expected_schema`` v4, with every wave-3 leaf at its registered fill, and digests as the wave-2 layout. A current
        file with live wave-3 values round-trips exactly, and swapping two stored wave-3 leaves is caught."""
        S, P, state_tpl, public_tpl = self._templates()
        S_w2 = namedtuple('S_w2', S._fields[:S._fields.index('multihit_draws') + 1])
        hp = np.full((2, 2), 7, np.int32)
        qst, qrs = np.full((2, 2), -1, np.int32), np.zeros((2, 2), np.bool_)
        steps, req, pub = np.zeros(1, np.int32), np.zeros((1, 2, 2), np.bool_), P(np.full((2,), 3, np.int32))
        bank = np.zeros((2, 2, 20), np.int32); bank[1, 0, 2] = 3

        def snap(st):
            return G.Snapshot(steps, req, [st], [pub])

        def digests(st):
            return G._digest(st), G.snapshot_digest(snap(st)), discrete_snapshot_digest(snap(st))

        wave2_layout = S_w2(hp, qst, qrs, NEUTRAL_SOURCE, *_wave1_arrays(2), bank)
        neutral = S(hp, qst, qrs, NEUTRAL_SOURCE, *_wave1_arrays(2), bank)
        base = digests(wave2_layout)
        self.assertEqual(digests(neutral), base)
        seen = [base]
        for (path, fill), field in zip(WAVE3_LEAVES, WAVE3_FIELDS):
            arr = np.full((2, 2), fill, np.int32); arr[0, 1] = 4
            got = digests(neutral._replace(**{field: arr}))
            with self.subTest(live=path):
                for earlier in seen:
                    for x, y in zip(got, earlier):
                        self.assertNotEqual(x, y)
            seen.append(got)
        with tempfile.TemporaryDirectory() as d:
            v4_arrays = self._historical_arrays({'schema': G.SCHEMA, 'games': 2, 'snapshot_schema': V4, 'metadata_sha256': NO_EATEN_SHA})
            v4_arrays.update({'0/state.queued_switch_target': qst, '0/state.queued_run_switch': qrs,
                              '0/state.attract_source': np.array(NEUTRAL_SOURCE), '0/state.multihit_draws': bank})
            v4_arrays.update(_wave1_stored())
            v4_path = Path(d) / 'v4.npz'
            np.savez(v4_path, **v4_arrays)
            restored, _ = G.load_snapshot(v4_path, state_tpl, public_tpl, expected_schema=V4, world_metadata=NO_EATEN_METADATA)
            for (path, fill), field in zip(WAVE3_LEAVES, WAVE3_FIELDS):
                a = getattr(restored.states[0], field)
                self.assertEqual((a.dtype, a.tolist()), (np.dtype('int32'), [[fill, fill], [fill, fill]]), field)
            self.assertTrue(np.array_equal(restored.states[0].multihit_draws, bank))
            self.assertEqual(digests(restored.states[0]), base)
            for kw in ({}, {'expected_schema': V17}, {'expected_schema': V16}, {'expected_schema': V15}, {'expected_schema': V14}, {'expected_schema': V13}, {'expected_schema': V12}, {'expected_schema': V11}, {'expected_schema': V10}, {'expected_schema': V9}, {'expected_schema': V8},
                       {'expected_schema': V7}, {'expected_schema': V6}, {'expected_schema': V5}, {'expected_schema': V3}):
                with self.subTest(v4_refused=kw):
                    with self.assertRaises(G.Refused) as caught:
                        G.load_snapshot(v4_path, state_tpl, public_tpl, **kw)
                    self.assertIn('historical downgrade refused', str(caught.exception))
            live_values = tuple(np.arange(4, dtype=np.int32).reshape((2, 2)) + 1 + 10 * k for k in range(len(WAVE3_LEAVES)))
            live = snap(neutral._replace(**dict(zip(WAVE3_FIELDS, live_values))))
            cur = Path(d) / 'v7.npz'
            G.save_snapshot(cur, live, schema=G.SCHEMA, games=2)
            loaded, ident = G.load_snapshot(cur, state_tpl, public_tpl)
            self.assertEqual(ident['snapshot_schema'], V17)
            for field, want in zip(WAVE3_FIELDS, live_values):
                self.assertTrue(np.array_equal(getattr(loaded.states[0], field), want), field)
            self.assertEqual(G.snapshot_digest(loaded), G.snapshot_digest(live))
            with np.load(cur, allow_pickle=False) as data:
                stored = {k: data[k] for k in data.files}
            swapped = dict(stored)
            swapped['0/state.future_move'] = stored['0/state.future_damage']
            swapped['0/state.future_damage'] = stored['0/state.future_move']
            swapped_path = Path(d) / 'v5_swapped.npz'
            np.savez(swapped_path, **swapped)
            swapped_loaded, _ = G.load_snapshot(swapped_path, state_tpl, public_tpl)
            self.assertNotEqual(G.snapshot_digest(swapped_loaded), G.snapshot_digest(loaded))
            self.assertNotEqual(discrete_snapshot_digest(swapped_loaded), discrete_snapshot_digest(loaded))

    def test_w06_historical_v6_restoration_and_current_v7_round_trip(self):
        """Exact predecessor reconstruction: a snapshot written at the complete Wave 4 layout (v6 stamp, no W06 lock
        leaf) loads under an explicit ``expected_schema`` v6 with exactly the ten W06 leaves neutral-filled (bide_source
        -1) and digests as its own layout. v6 never loads by default, as another generation, or with any W06 leaf
        present. A v7 snapshot with distinct live values on every W06 leaf round-trips byte- and digest-exactly, and
        moving any one of them to neutral moves both digests."""
        S, P, state_tpl, public_tpl = self._templates()
        S_v6 = namedtuple('S_v6', ('hp', 'queued_switch_target', 'queued_run_switch', 'attract_source') + WAVE1_FIELDS
                          + WAVE2_FIELDS + WAVE3_FIELDS + WAVE4_FIELDS)
        hp, turn = np.full((2, 2), 7, np.int32), np.full((2,), 3, np.int32)
        steps, req = np.zeros(1, np.int32), np.zeros((1, 2, 2), np.bool_)
        qst = np.array([[2, -1], [-1, 4]], np.int32)
        qrs = np.array([[True, False], [False, True]], np.bool_)
        src = NEUTRAL_SOURCE.copy(); src[1, 0, 2] = 4
        w1_live = tuple((np.arange(2 * suffix[0], dtype=np.int32).reshape((2,) + suffix) + 1 + 10 * k)
                        for k, (_, suffix) in enumerate(WAVE1_LEAVES))
        bank = (np.arange(2 * 2 * 20, dtype=np.int32).reshape((2, 2, 20)) % 7) + 1
        w3_live = _wave3_arrays(2)
        w4_live = _wave4_arrays(2)
        w4_layout = G.Snapshot(steps, req, [S_v6(hp, qst, qrs, src, *w1_live, bank, *w3_live, *w4_live)], [P(turn)])
        with tempfile.TemporaryDirectory() as d:
            v6_arrays = self._historical_arrays({'schema': G.SCHEMA, 'games': 2, 'snapshot_schema': V6, 'metadata_sha256': NO_EATEN_SHA})
            v6_arrays.update({'0/state.queued_switch_target': qst, '0/state.queued_run_switch': qrs,
                              '0/state.attract_source': src, '0/state.multihit_draws': bank,
                              **_wave3_stored(), **_wave4_stored()})
            v6_arrays.update({f'0/{path}': value for path, value in zip(WAVE1_PATHS, w1_live)})
            v6_path = Path(d) / 'v6.npz'
            np.savez(v6_path, **v6_arrays)
            restored, ident = G.load_snapshot(v6_path, state_tpl, public_tpl, expected_schema=V6, world_metadata=NO_EATEN_METADATA)
            self.assertEqual(ident['snapshot_schema'], V6)
            st = restored.states[0]
            for field, want in zip(WAVE1_FIELDS + WAVE2_FIELDS, w1_live + (bank,)):
                self.assertTrue(np.array_equal(getattr(st, field), want), field)
            for (path, suffix, fill), field in zip(W06_LEAVES, W06_FIELDS):
                a = getattr(st, field)
                self.assertEqual((a.shape, a.dtype), ((2,) + suffix, np.dtype('int32')), field)
                self.assertTrue((a == fill).all(), field)
            self.assertEqual(G.snapshot_digest(restored), G.snapshot_digest(w4_layout))
            self.assertEqual(discrete_snapshot_digest(restored), discrete_snapshot_digest(w4_layout))
            for kw in ({}, {'expected_schema': V17}, {'expected_schema': V16}, {'expected_schema': V15}, {'expected_schema': V14}, {'expected_schema': V13}, {'expected_schema': V12}, {'expected_schema': V11}, {'expected_schema': V10}, {'expected_schema': V9}, {'expected_schema': V8},
                       {'expected_schema': V7}, {'expected_schema': V5}, {'expected_schema': V4}, {'expected_schema': V2}):
                with self.subTest(v6_refused=kw):
                    with self.assertRaises(G.Refused) as caught:
                        G.load_snapshot(v6_path, state_tpl, public_tpl, **kw)
                    self.assertIn('historical downgrade refused', str(caught.exception))
            for path, suffix, fill in W06_LEAVES:
                with self.subTest(v6_with_w06_leaf=path):
                    partial = dict(v6_arrays, **{f'0/{path}': np.full((2,) + suffix, fill, np.int32)})
                    partial_path = Path(d) / f'v6_partial_{path}.npz'
                    np.savez(partial_path, **partial)
                    with self.assertRaises(G.Refused) as caught:
                        G.load_snapshot(partial_path, state_tpl, public_tpl, expected_schema=V6)
                    self.assertIn('partial or mismatched layout', str(caught.exception))
            w06_live = tuple(np.arange(2 * int(np.prod(suffix)), dtype=np.int32).reshape((2,) + suffix) + 1 + 100 * k
                             for k, (_, suffix, _) in enumerate(W06_LEAVES))
            live = S(hp, qst, qrs, src, *w1_live, bank, *w3_live, *w4_live, *w06_live)
            snap_live = G.Snapshot(steps, req, [live], [P(turn)])
            cur = Path(d) / 'v8.npz'
            G.save_snapshot(cur, snap_live, schema=G.SCHEMA, games=2)
            loaded, ident = G.load_snapshot(cur, state_tpl, public_tpl)
            self.assertEqual(ident['snapshot_schema'], V17)
            for field, want in zip(W06_FIELDS, w06_live):
                self.assertTrue(np.array_equal(getattr(loaded.states[0], field), want), field)
            self.assertEqual(G.snapshot_digest(loaded), G.snapshot_digest(snap_live))
            self.assertEqual(discrete_snapshot_digest(loaded), discrete_snapshot_digest(snap_live))
            for (path, suffix, fill), field in zip(W06_LEAVES, W06_FIELDS):
                with self.subTest(neutralised=path):
                    changed = G.Snapshot(steps, req, [live._replace(**{field: np.full((2,) + suffix, fill, np.int32)})],
                                         [P(turn)])
                    self.assertNotEqual(G.snapshot_digest(changed), G.snapshot_digest(snap_live))
                    self.assertNotEqual(discrete_snapshot_digest(changed), discrete_snapshot_digest(snap_live))

    def test_w06_historical_lock_order_refuses_only_where_zero_stamps_cannot_order(self):
        """A pre-v7 snapshot gains the ten W06 leaves neutral. That is exact where each mon has at most one getLockedMove
        answerer; a live charge_move AND recharge_counter on ONE mon has no recorded insertion order and refuses by name
        (from v3, v4, v5 and v6). Live charge and recharge on different mons load; a current v7 snapshot (stamps
        recorded) is never refused for it."""
        names = (('hp', 'charge_move', 'recharge_counter', 'queued_switch_target', 'queued_run_switch', 'attract_source')
                 + WAVE1_FIELDS + WAVE2_FIELDS + WAVE3_FIELDS + WAVE4_FIELDS + W06_FIELDS + W19_FIELDS + WAVE7_FIELDS + W17_FIELDS + W21_FIELDS + W18_FIELDS + W24_FIELDS + W26_FIELDS + W27_FIELDS + W25_FIELDS)
        S2 = namedtuple('S2', names, defaults=(np.full((2, 2), -1, np.int32), np.zeros((2, 2), np.bool_), NEUTRAL_SOURCE)
                        + _wave1_arrays(2) + _wave2_arrays(2) + _wave3_arrays(2) + _wave4_arrays(2) + _w06_arrays(2) + _w19_arrays(2) + _wave7_arrays(2) + _w17_arrays(2) + _w21_arrays(2) + _w18_arrays(2) + _w24_arrays(2) + _w26_arrays(2) + _w27_arrays(2) + _w25_arrays(2))
        P = namedtuple('P', 'turn')
        hp = np.full((2, 2), 7, np.int32); zeros = np.zeros((2, 2, 6), np.int32)
        tpl = S2(hp, zeros, zeros); pub = P(np.full((2,), 3, np.int32))
        same = zeros.copy(); same[1, 0, 2] = 1
        other = zeros.copy(); other[1, 1, 2] = 1
        charge = zeros.copy(); charge[1, 0, 2] = 9
        with tempfile.TemporaryDirectory() as d:
            def old_file(label, recharge, schema):
                arrays = self._historical_arrays({'schema': G.SCHEMA, 'games': 2, 'snapshot_schema': schema, 'metadata_sha256': NO_EATEN_SHA})
                arrays.update({'0/state.charge_move': charge, '0/state.recharge_counter': recharge,
                               '0/state.queued_switch_target': np.full((2, 2), -1, np.int32),
                               '0/state.queued_run_switch': np.zeros((2, 2), np.bool_),
                               '0/state.attract_source': np.full((2, 2, 6), -1, np.int32), **_wave1_stored()})
                if schema in (V4, V5, V6):
                    arrays.update(_wave2_stored())
                if schema in (V5, V6):
                    arrays.update(_wave3_stored())
                if schema == V6:
                    arrays.update(_wave4_stored())
                path = Path(d) / f'{label}_{schema.rsplit(".", 1)[1]}.npz'; np.savez(path, **arrays)
                return path
            for schema in (V3, V4, V5, V6):
                with self.subTest(schema=schema):
                    with self.assertRaises(G.Refused) as caught:
                        G.load_snapshot(old_file('same_mon', same, schema), tpl, pub, expected_schema=schema)
                    self.assertIn('ambiguous historical lock order', str(caught.exception))
                    loaded, _ = G.load_snapshot(old_file('other_mon', other, schema), tpl, pub, expected_schema=schema, world_metadata=NO_EATEN_METADATA)
                    self.assertEqual(loaded.states[0].charge_stamp.tolist(), zeros.tolist())
                    self.assertEqual(loaded.states[0].bide_source.tolist(), np.full((2, 2, 6), -1).tolist())
            live = G.Snapshot(np.zeros(1, np.int32), np.zeros((1, 2, 2), np.bool_), [S2(hp, charge, same)], [pub])
            cur = Path(d) / 'v13.npz'
            G.save_snapshot(cur, live, schema=G.SCHEMA, games=2)
            current, ident = G.load_snapshot(cur, tpl, pub)
            self.assertEqual(ident['snapshot_schema'], V17)
            self.assertEqual(current.states[0].recharge_counter.tolist(), same.tolist())

    def test_w19_registry_is_exact(self):
        """Gen 3 batch W19 (wave 6) and wave 7 (W10 + W11): the W19 leaves are registered after W06's ten, followed by
        W10's three and W11's two, with v7/v8/v9 kept as historical generations and v10 as CURRENT_SNAPSHOT_SCHEMA."""
        self.assertEqual(G.V7_SNAPSHOT_SCHEMA, V7)
        self.assertEqual(G.V8_SNAPSHOT_SCHEMA, V8)
        self.assertEqual(G.V9_SNAPSHOT_SCHEMA, V9)
        self.assertEqual(G.V10_SNAPSHOT_SCHEMA, V10)
        self.assertEqual(G.V11_SNAPSHOT_SCHEMA, V11)
        self.assertEqual(G.V12_SNAPSHOT_SCHEMA, V12)
        self.assertEqual(G.V13_SNAPSHOT_SCHEMA, V13)
        self.assertEqual(G.V14_SNAPSHOT_SCHEMA, V14)
        self.assertEqual(G.CURRENT_SNAPSHOT_SCHEMA, V17)
        self.assertEqual(G.SNAPSHOT_SCHEMAS[V7].omitted_leaves, V7_OMITTED)
        self.assertEqual(G.SNAPSHOT_SCHEMAS[V8].omitted_leaves, V8_OMITTED)
        self.assertEqual(G.SNAPSHOT_SCHEMAS[V9].omitted_leaves, V9_OMITTED)
        self.assertEqual(G.SNAPSHOT_SCHEMAS[V10].omitted_leaves, V10_OMITTED)
        self.assertEqual(G.SNAPSHOT_SCHEMAS[V11].omitted_leaves, V11_OMITTED)
        self.assertEqual(G.SNAPSHOT_SCHEMAS[V12].omitted_leaves, V12_OMITTED)
        self.assertEqual(G.SNAPSHOT_SCHEMAS[V13].omitted_leaves, V13_OMITTED)
        self.assertEqual(G.SNAPSHOT_SCHEMAS[V14].omitted_leaves, V14_OMITTED)
        self.assertEqual(G.SNAPSHOT_SCHEMAS[V17].omitted_leaves, ())
        for path, suffix in W19_LEAVES:
            leaf = G.ADDED_LEAVES[path]
            self.assertEqual((leaf.path, leaf.shape_suffix, leaf.dtype, leaf.fill), (path, suffix, 'int32', 0))
        for path, suffix, fill in WAVE7_LEAVES:
            leaf = G.ADDED_LEAVES[path]
            self.assertEqual((leaf.path, leaf.shape_suffix, leaf.dtype, leaf.fill), (path, suffix, 'int32', fill))

    def test_w19_historical_v7_restoration_and_current_v17_round_trip(self):
        """Gen 3 batch W19: a historical v7 snapshot holding an I2 berry refuses via refuse_missing_i2_nature
        (HISTORICAL_I2_NATURE_REFUSAL), while one without any I2 berry restores with neutral nature / item_pick_draws,
        and a current v17 snapshot round-trips live nature and item_pick_draws."""
        S, P, state_tpl, public_tpl = self._templates()
        I2Table = namedtuple('I2Table', 'i2_heal i2_flavour')
        i2_table = I2Table(np.array([0, 0, 10, 0], np.int32), np.array([0, 0, 0, 1], np.int32))
        S_item = namedtuple('S_item', ('hp', 'item', 'queued_switch_target', 'queued_run_switch', 'attract_source')
                            + WAVE1_FIELDS + WAVE2_FIELDS + WAVE3_FIELDS + WAVE4_FIELDS + W06_FIELDS + W19_FIELDS + WAVE7_FIELDS + W17_FIELDS + W21_FIELDS + W18_FIELDS + W24_FIELDS + W26_FIELDS + W27_FIELDS + W25_FIELDS,
                            defaults=(NEUTRAL_SOURCE,) + _wave1_arrays(2) + _wave2_arrays(2) + _wave3_arrays(2)
                            + _wave4_arrays(2) + _w06_arrays(2) + _w19_arrays(2) + _wave7_arrays(2) + _w17_arrays(2) + _w21_arrays(2) + _w18_arrays(2) + _w24_arrays(2) + _w26_arrays(2) + _w27_arrays(2) + _w25_arrays(2))
        tpl_item = S_item(np.ones((2, 2), np.int32), np.zeros((2, 2, 6), np.int32),
                          np.full((2, 2), -1, np.int32), np.zeros((2, 2), np.bool_))
        with tempfile.TemporaryDirectory() as d:
            for label, item_id, should_refuse in (('no_i2', 1, False), ('oranberry', 2, True), ('figyberry', 3, True)):
                item_arr = np.zeros((2, 2, 6), np.int32)
                item_arr[0, 0, 0] = item_id
                v7_arrays = {
                    'steps': np.array([0], np.int32),
                    'requested': np.zeros((1, 2, 2), np.bool_),
                    '0/state.hp': np.full((2, 2), 9, np.int32),
                    '0/state.item': item_arr,
                    '0/public.turn': np.full((2,), 5, np.int32),
                    '0/state.queued_switch_target': np.full((2, 2), -1, np.int32),
                    '0/state.queued_run_switch': np.zeros((2, 2), np.bool_),
                    '0/state.attract_source': np.full((2, 2, 6), -1, np.int32),
                    **_wave1_stored(), **_wave2_stored(), **_wave3_stored(), **_wave4_stored(), **_w06_stored(),
                    'identity': _encode_identity({'schema': G.SCHEMA, 'games': 2, 'snapshot_schema': V7, 'metadata_sha256': NO_EATEN_SHA}),
                }
                p = Path(d) / f'v7_{label}.npz'
                np.savez(p, **v7_arrays)
                loaded, ident = G.load_snapshot(p, tpl_item, public_tpl, expected_schema=V7, world_metadata=NO_EATEN_METADATA)
                self.assertEqual(ident['snapshot_schema'], V7)
                for field in W19_FIELDS:
                    self.assertFalse(getattr(loaded.states[0], field).any(), field)
                if should_refuse:
                    with self.assertRaises(G.Refused) as caught:
                        G.refuse_missing_i2_nature(loaded.states, i2_table)
                    self.assertIn(G.HISTORICAL_I2_NATURE_REFUSAL, str(caught.exception))
                else:
                    G.refuse_missing_i2_nature(loaded.states, i2_table)
            live = S_item(
                np.full((2, 2), 9, np.int32), np.full((2, 2, 6), 2, np.int32),
                np.array([[2, -1], [-1, 4]], np.int32), np.array([[True, False], [False, True]], np.bool_),
                nature=np.arange(1, 25, dtype=np.int32).reshape(2, 2, 6),
                item_pick_draws=np.array([[17, 59], [0, 42]], np.int32),
            )
            p_cur = Path(d) / 'v17_i2.npz'
            G.save_snapshot(p_cur, G.Snapshot(np.array([0], np.int32), np.zeros((1, 2, 2), np.bool_), [live],
                                             [P(np.full((2,), 5, np.int32))]), schema=G.SCHEMA, games=2)
            loaded_cur, ident_cur = G.load_snapshot(p_cur, tpl_item, public_tpl)
            self.assertEqual(ident_cur['snapshot_schema'], V17)
            np.testing.assert_array_equal(loaded_cur.states[0].nature, live.nature)
            np.testing.assert_array_equal(loaded_cur.states[0].item_pick_draws, live.item_pick_draws)
            G.refuse_missing_i2_nature(loaded_cur.states, i2_table)

            # Snapshots that store nature (v8 through v17) through load_snapshot(item_table=...).
            # Battle 0 holds Figy on side 0's lead; battle 1 holds no I2 berry and keeps nature 0 throughout. The nature
            # bound is the table's own column where it has one, else the 25 Gen 3 natures.
            with_column = namedtuple('WithColumn', 'i2_heal i2_flavour nature_minus')(*i2_table, np.zeros(26, np.int32))
            held = np.zeros((2, 2, 6), np.int32); held[0, 0, 0] = 3
            known = np.zeros((2, 2, 6), np.int32); known[0] = np.arange(1, 13).reshape(2, 6)

            def load(label, item, nature, table, schema):
                path = Path(d) / f'{schema.rsplit(".", 1)[1]}_{label}.npz'
                state = live._replace(item=item, nature=nature.astype(np.int32))
                G.save_snapshot(path, G.Snapshot(np.array([0], np.int32), np.zeros((1, 2, 2), np.bool_), [state],
                                                 [P(np.full((2,), 5, np.int32))]), schema=G.SCHEMA, games=2)
                if schema == V17:
                    return G.load_snapshot(path, tpl_item, public_tpl, item_table=table)[0].states[0]
                with np.load(path) as data:
                    arrays = {key: data[key] for key in data.files}
                for leaf in G.SNAPSHOT_SCHEMAS[schema].omitted_leaves:
                    del arrays[f'0/{leaf}']
                arrays['identity'] = _encode_identity({'schema': G.SCHEMA, 'games': 2, 'snapshot_schema': schema,
                                                       'metadata_sha256': NO_EATEN_SHA})
                np.savez(path, **arrays)
                return G.load_snapshot(path, tpl_item, public_tpl, expected_schema=schema, item_table=table,
                                       world_metadata=NO_EATEN_METADATA)[0].states[0]

            for schema in (V17, V16, V15, V14, V13, V12, V11, V10, V9, V8):
                for tname, table in (('fallback', i2_table), ('column', with_column)):
                    for value in range(1, 26):
                        nature = known.copy(); nature[0] = value
                        np.testing.assert_array_equal(load('known', held, nature, table, schema).nature, nature)
                    # The holder, a bench ally and both opposing potential Trick recipients (active and bench).
                    for side, mon in ((0, 0), (0, 4), (1, 0), (1, 5)):
                        for bad in (0, -1, 26, 99):
                            with self.subTest(schema=schema, table=tname, side=side, mon=mon, nature=bad):
                                nature = known.copy(); nature[0, side, mon] = bad
                                with self.assertRaisesRegex(G.Refused, G.HISTORICAL_I2_NATURE_REFUSAL):
                                    load('bad', held, nature, table, schema)
                                load('no_table', held, nature, None, schema)               # no item table: not checked
                    # No I2 berry (item 1): unset natures stay accepted.
                    load('no_i2', np.ones((2, 2, 6), np.int32), np.zeros((2, 2, 6), np.int32), table, schema)

    # ------------------------------------------------------------------ Gen 3 batch W21 enrolment (I4 held items)

    def test_w21_leaves_hash_when_live_and_v11_restores_the_no_roll_sentinel(self):
        """The two W21 leaves: neutral values (-1 for quick_claw_draw, 0 for held_extra_draws) keep the W17 layout's
        digests; a stored winning roll 0 is LIVE for quick_claw_draw; every bank mutation moves all three digests; a
        file at the W17 layout loads only under explicit v11, with quick_claw_draw filled -1 (no roll), never 0; a
        current v17 snapshot with live values round-trips exactly."""
        from gpu_engine.state import BattleState
        self.assertEqual(BattleState._fields[-16:-14], W21_FIELDS)
        self.assertEqual(BattleState._fields[-14:-13], W18_FIELDS)
        self.assertEqual(BattleState._fields[-13:-12], W24_FIELDS)
        self.assertEqual(BattleState._fields[-12:-7], W26_FIELDS)
        self.assertEqual(BattleState._fields[-7:-6], W27_FIELDS)
        self.assertEqual(BattleState._fields[-6:], W25_FIELDS)
        S, P, state_tpl, public_tpl = self._templates()
        w17_fields = (('hp', 'queued_switch_target', 'queued_run_switch', 'attract_source') + WAVE1_FIELDS + WAVE2_FIELDS
                      + WAVE3_FIELDS + WAVE4_FIELDS + W06_FIELDS + W19_FIELDS + WAVE7_FIELDS + W17_FIELDS)
        S_w17 = namedtuple('S_w17', w17_fields, defaults=(NEUTRAL_SOURCE,) + _wave1_arrays(2) + _wave2_arrays(2)
                           + _wave3_arrays(2) + _wave4_arrays(2) + _w06_arrays(2) + _w19_arrays(2) + _wave7_arrays(2)
                           + _w17_arrays(2))
        hp = np.full((2, 2), 7, np.int32)
        qst, qrs = np.array([[2, -1], [-1, 4]], np.int32), np.zeros((2, 2), np.bool_)
        steps, req, pub = np.zeros(1, np.int32), np.zeros((1, 2, 2), np.bool_), P(np.full((2,), 3, np.int32))
        neutral = S(hp, qst, qrs)
        w17 = S_w17(hp, qst, qrs)

        def digests(st):
            snap = G.Snapshot(steps, req, [st], [pub])
            return G._digest(st), G.snapshot_digest(snap), discrete_snapshot_digest(snap)

        base = digests(w17)
        self.assertEqual(digests(neutral), base)
        seen = [base]
        for label, field, value in (
                ('winning_roll', 'quick_claw_draw', np.array([0, -1], np.int32)),
                ('losing_roll', 'quick_claw_draw', np.array([4, -1], np.int32)),
                ('other_lane', 'quick_claw_draw', np.array([-1, 0], np.int32)),
                ('all_zero', 'quick_claw_draw', np.zeros((2,), np.int32)),
                ('kings_rock_cell', 'held_extra_draws', np.eye(1, 60, 0, np.int32).reshape(2, 2, 15)),
                ('last_cell', 'held_extra_draws', np.eye(1, 60, 59, np.int32).reshape(2, 2, 15))):
            with self.subTest(live=label):
                got = digests(neutral._replace(**{field: value}))
                for earlier in seen:
                    for x, y in zip(got, earlier):
                        self.assertNotEqual(x, y)
                seen.append(got)
        with tempfile.TemporaryDirectory() as d:
            arrays = self._historical_arrays({'schema': G.SCHEMA, 'games': 2, 'snapshot_schema': V11, 'metadata_sha256': NO_EATEN_SHA})
            arrays.update({'0/state.queued_switch_target': qst, '0/state.queued_run_switch': qrs,
                           '0/state.attract_source': NEUTRAL_SOURCE}, **_wave1_stored(), **_wave2_stored(),
                          **_wave3_stored(), **_wave4_stored(), **_w06_stored(), **_w19_stored(),
                          **_wave7_stored(), **_w17_stored())
            path = Path(d) / 'w17.npz'
            np.savez(path, **arrays)
            old, _ = G.load_snapshot(path, state_tpl, public_tpl, expected_schema=V11, world_metadata=NO_EATEN_METADATA)
            st = old.states[0]
            self.assertEqual((st.quick_claw_draw.dtype, st.quick_claw_draw.tolist()), (np.dtype('int32'), [-1, -1]))
            self.assertEqual((st.held_extra_draws.shape, st.held_extra_draws.any()), ((2, 2, 15), False))
            self.assertEqual(digests(st), base)
            for kw in ({}, {'expected_schema': V17}, {'expected_schema': V16}, {'expected_schema': V15}, {'expected_schema': V14}, {'expected_schema': V13}, {'expected_schema': V12}, {'expected_schema': V10}):
                with self.subTest(v11_refused=kw), self.assertRaises(G.Refused) as caught:
                    G.load_snapshot(path, state_tpl, public_tpl, **kw)
                self.assertIn('historical downgrade refused', str(caught.exception))
            held = np.arange(60, dtype=np.int32).reshape(2, 2, 15) % 10
            live = neutral._replace(quick_claw_draw=np.array([0, 3], np.int32), held_extra_draws=held)
            cur = Path(d) / 'w21.npz'
            G.save_snapshot(cur, G.Snapshot(steps, req, [live], [pub]), schema=G.SCHEMA, games=2)
            loaded, ident = G.load_snapshot(cur, state_tpl, public_tpl)
            self.assertEqual(ident['snapshot_schema'], V17)
            self.assertEqual(loaded.states[0].quick_claw_draw.tolist(), [0, 3])
            self.assertEqual(loaded.states[0].held_extra_draws.tolist(), held.tolist())
            self.assertEqual(digests(loaded.states[0]), digests(live))

    def test_swapped_same_shape_extension_leaves_produce_distinct_digests(self):
        """Negative control: two registered extension leaves of identical shape and dtype (e.g. reflect_turns and
        light_screen_turns, both int32 (2,) fill 0) MUST produce distinct digests when their non-neutral value moves
        from one leaf to the other, in ``_digest``, ``snapshot_digest`` and ``discrete_snapshot_digest``."""
        S_old = namedtuple('S_old', 'hp')
        S_ext = namedtuple('S_ext', 'hp reflect_turns light_screen_turns')
        P_old = namedtuple('P_old', 'turn')
        P_ext = namedtuple('P_ext', 'turn side_screens')
        custom_prescribed = (
            ('state.reflect_turns', (2,), 'int32', 0),
            ('state.light_screen_turns', (2,), 'int32', 0),
            ('public.side_screens', (2, 2), 'int32', 0),
        )
        custom_leaves = MappingProxyType({
            'state.reflect_turns': G.make_added_leaf('state.reflect_turns', (2,), 'int32', 0),
            'state.light_screen_turns': G.make_added_leaf('state.light_screen_turns', (2,), 'int32', 0),
            'public.side_screens': G.make_added_leaf('public.side_screens', (2, 2), 'int32', 0),
        })
        hp = np.full((2, 2), 7, np.int32)
        turn = np.full((2,), 3, np.int32)
        zeros_s = np.zeros((2, 2), np.int32)
        active_s = np.array([[4, 0], [0, 0]], np.int32)
        zeros_p = np.zeros((2, 2, 2), np.int32)
        active_p = np.zeros((2, 2, 2), np.int32)
        active_p[0, 0, 0] = 4
        steps, req = np.zeros(1, np.int32), np.zeros((1, 2, 2), np.bool_)
        with mock.patch.multiple(G, _PRESCRIBED_ADDED_LEAVES=custom_prescribed, ADDED_LEAVES=custom_leaves):
            old_snap = G.Snapshot(steps, req, [S_old(hp)], [P_old(turn)])
            neutral_snap = G.Snapshot(steps, req, [S_ext(hp, zeros_s, zeros_s)], [P_ext(turn, zeros_p)])
            self.assertEqual(G.snapshot_digest(neutral_snap), G.snapshot_digest(old_snap))
            self.assertEqual(G._digest(S_ext(hp, zeros_s, zeros_s)), G._digest(S_old(hp)))
            self.assertEqual(discrete_snapshot_digest(neutral_snap), discrete_snapshot_digest(old_snap))
            state_reflect = S_ext(hp, active_s, zeros_s)
            state_screen = S_ext(hp, zeros_s, active_s)
            snap_reflect = G.Snapshot(steps, req, [state_reflect], [P_ext(turn, zeros_p)])
            snap_screen = G.Snapshot(steps, req, [state_screen], [P_ext(turn, zeros_p)])
            self.assertNotEqual(G._digest(state_reflect), G._digest(state_screen))
            self.assertNotEqual(G.snapshot_digest(snap_reflect), G.snapshot_digest(snap_screen))
            self.assertNotEqual(discrete_snapshot_digest(snap_reflect), discrete_snapshot_digest(snap_screen))
            snap_pub = G.Snapshot(steps, req, [S_ext(hp, zeros_s, zeros_s)], [P_ext(turn, active_p)])
            self.assertNotEqual(G.snapshot_digest(snap_pub), G.snapshot_digest(old_snap))
            self.assertNotEqual(discrete_snapshot_digest(snap_pub), discrete_snapshot_digest(old_snap))
            self.assertNotEqual(G._digest(P_ext(turn, active_p)), G._digest(P_old(turn)))
            # Step-index binding even with zero legacy leaves.
            S_only = namedtuple('S_only', 'reflect_turns')
            P_empty = namedtuple('P_empty', ())
            steps2, req2 = np.array([0, 1], np.int32), np.zeros((2, 2, 2), np.bool_)
            snap_step0 = G.Snapshot(steps2, req2, [S_only(active_s), S_only(zeros_s)], [P_empty(), P_empty()])
            snap_step1 = G.Snapshot(steps2, req2, [S_only(zeros_s), S_only(active_s)], [P_empty(), P_empty()])
            self.assertNotEqual(G.snapshot_digest(snap_step0), G.snapshot_digest(snap_step1))
            self.assertNotEqual(discrete_snapshot_digest(snap_step0), discrete_snapshot_digest(snap_step1))
        _assert_registry_identities_restored()
        # Ambiguous bare untyped tree refuses when both state.dup and public.dup exist, while snapshots resolve by prefix.
        dup_prescribed = (('state.dup', (2,), 'int32', 0), ('public.dup', (2,), 'int32', 0))
        dup_leaves = MappingProxyType({
            'state.dup': G.make_added_leaf('state.dup', (2,), 'int32', 0),
            'public.dup': G.make_added_leaf('public.dup', (2,), 'int32', 0),
        })
        T_dup = namedtuple('T_dup', 'dup')
        with mock.patch.multiple(G, _PRESCRIBED_ADDED_LEAVES=dup_prescribed, ADDED_LEAVES=dup_leaves):
            with self.assertRaises(G.Refused) as caught:
                G._digest(T_dup(zeros_s))
            self.assertIn('ambiguous added leaf path', str(caught.exception))
            s_a = G.Snapshot(steps, req, [T_dup(active_s)], [T_dup(zeros_s)])
            s_b = G.Snapshot(steps, req, [T_dup(zeros_s)], [T_dup(active_s)])
            self.assertNotEqual(G.snapshot_digest(s_a), G.snapshot_digest(s_b))
            self.assertNotEqual(discrete_snapshot_digest(s_a), discrete_snapshot_digest(s_b))
        _assert_registry_identities_restored()

    def test_nested_and_cross_prefix_same_name_impostors_never_match(self):
        """Full-path matching only: a nested field with the same attribute name, a dict entry with the same key, and
        a cross-prefix leaf (a ``state.*`` leaf inside ``public`` or a ``public.*`` leaf inside ``state``) must NEVER
        be skipped as neutral added leaves."""
        S_old = namedtuple('S_old', 'hp')
        Sub = namedtuple('Sub', 'queued_switch_target')
        S_nested = namedtuple('S_nested', 'hp sub')
        P_plain = namedtuple('P_plain', 'turn')
        P_impostor = namedtuple('P_impostor', 'turn queued_switch_target')
        hp = np.full((2, 2), 7, np.int32)
        turn = np.full((2,), 3, np.int32)
        neutral_qst = np.full((2, 2), -1, np.int32)
        steps, req = np.zeros(1, np.int32), np.zeros((1, 2, 2), np.bool_)
        base_state = S_old(hp)
        nested_state = S_nested(hp, Sub(neutral_qst))
        base_snap = G.Snapshot(steps, req, [base_state], [P_plain(turn)])
        nested_snap = G.Snapshot(steps, req, [nested_state], [P_plain(turn)])
        self.assertNotEqual(G._digest(nested_state), G._digest(base_state))
        self.assertNotEqual(G.snapshot_digest(nested_snap), G.snapshot_digest(base_snap))
        self.assertNotEqual(discrete_snapshot_digest(nested_snap), discrete_snapshot_digest(base_snap))
        self.assertNotEqual(G._digest({'hp': hp, 'queued_switch_target': neutral_qst}), G._digest({'hp': hp}))
        cross_pub_snap = G.Snapshot(steps, req, [base_state], [P_impostor(turn, neutral_qst)])
        self.assertNotEqual(G.snapshot_digest(cross_pub_snap), G.snapshot_digest(base_snap))
        self.assertNotEqual(discrete_snapshot_digest(cross_pub_snap), discrete_snapshot_digest(base_snap))
        S_cross = namedtuple('S_cross', 'hp side_screens')
        custom_prescribed = (('public.side_screens', (2, 2), 'int32', 0),)
        custom_leaves = MappingProxyType({
            'public.side_screens': G.make_added_leaf('public.side_screens', (2, 2), 'int32', 0),
        })
        with mock.patch.multiple(G, _PRESCRIBED_ADDED_LEAVES=custom_prescribed, ADDED_LEAVES=custom_leaves):
            cross_state_snap = G.Snapshot(steps, req, [S_cross(hp, np.zeros((2, 2, 2), np.int32))], [P_plain(turn)])
            self.assertNotEqual(G.snapshot_digest(cross_state_snap), G.snapshot_digest(base_snap))
            self.assertNotEqual(discrete_snapshot_digest(cross_state_snap), discrete_snapshot_digest(base_snap))
        _assert_registry_identities_restored()

    def test_no_reachable_mutable_backing_dict_and_prescribed_registry_negatives(self):
        """Finding B checks: no reachable mutable backing dict in ``gpu_engine.table_gate``, and missing-key,
        extra-key, changed-fill, changed-dtype, changed-shape, changed-omission-set, key/path disagreement, and
        retained-name substitution ALL refuse."""
        # 1. No module global in gpu_engine.table_gate is a mutable dict containing any registered leaf/schema/fixture key.
        registered_keys = set(G.ADDED_LEAVES) | set(G.SNAPSHOT_SCHEMAS) | set(G.TRUSTED_HISTORICAL_FIXTURES)
        for attr, val in vars(G).items():
            if type(val) is dict:
                self.assertFalse(registered_keys & set(val),
                                 f'module global {attr} is a reachable mutable dict holding registered keys')
        # 2. Prescribed ADDED_LEAVES negatives (exact keys + field-by-field values).
        qst = G.make_added_leaf('state.queued_switch_target', (2,), 'int32', -1)
        qrs = G.make_added_leaf('state.queued_run_switch', (2,), 'bool', False)
        leaf_negatives = [
            ('missing_key', MappingProxyType({'state.queued_switch_target': qst})),
            ('extra_key', MappingProxyType({
                'state.queued_switch_target': qst,
                'state.queued_run_switch': qrs,
                'state.extra_leaf': G.make_added_leaf('state.extra_leaf', (2,), 'int32', 0),
            })),
            ('changed_fill_retained_name', MappingProxyType({
                'state.queued_switch_target': G.make_added_leaf('state.queued_switch_target', (2,), 'int32', 4),
                'state.queued_run_switch': qrs,
            })),
            ('changed_bool_fill_retained_name', MappingProxyType({
                'state.queued_switch_target': qst,
                'state.queued_run_switch': G.make_added_leaf('state.queued_run_switch', (2,), 'bool', True),
            })),
            ('changed_dtype', MappingProxyType({
                'state.queued_switch_target': G.make_added_leaf('state.queued_switch_target', (2,), 'int64', -1),
                'state.queued_run_switch': qrs,
            })),
            ('changed_shape', MappingProxyType({
                'state.queued_switch_target': G.make_added_leaf('state.queued_switch_target', (3,), 'int32', -1),
                'state.queued_run_switch': qrs,
            })),
            ('key_path_disagreement', MappingProxyType({
                'state.queued_switch_target': qrs,
                'state.queued_run_switch': qst,
            })),
        ]
        # Single-change negatives against the complete registry (nine leaves on the wave-1 head, ten on the wave-2 head,
        # sixteen here; every other entry exact), so each case isolates one wave-1, wave-2 or wave-3 declaration: a
        # dropped leaf, a changed fill / dtype / suffix, or a path swap.
        full_leaves = dict(G.ADDED_LEAVES)
        self.assertIs(type(G.validate_added_leaves(MappingProxyType(dict(full_leaves)))), MappingProxyType)

        def _with(**changes):
            reg = dict(full_leaves)
            for path, rec in changes.items():
                if rec is None:
                    del reg[path.replace('__', '.')]
                else:
                    reg[path.replace('__', '.')] = rec
            return MappingProxyType(reg)

        for path in WAVE1_PATHS:
            leaf_negatives.append((f'missing_{path}', _with(**{path.replace('.', '__'): None})))
        leaf_negatives += [
            ('reflect_fill_minus1', _with(state__reflect_counter=G.make_added_leaf('state.reflect_counter', (2,), 'int32', -1))),
            ('mist_dtype_int16', _with(state__mist_counter=G.make_added_leaf('state.mist_counter', (2,), 'int16', 0))),
            ('random_power_suffix_8', _with(
                state__random_power_draws=G.make_added_leaf('state.random_power_draws', (8,), 'int32', 0))),
            ('residual_ties_suffix_2', _with(
                state__residual_tie_draws=G.make_added_leaf('state.residual_tie_draws', (2,), 'int32', 0))),
            ('residual_ties_suffix_2_8', _with(
                state__residual_tie_draws=G.make_added_leaf('state.residual_tie_draws', (2, 8), 'int32', 0))),
            ('reflect_light_screen_records_swapped', _with(
                state__reflect_counter=full_leaves['state.light_screen_counter'],
                state__light_screen_counter=full_leaves['state.reflect_counter'])),
            ('public_prefix_impostor', MappingProxyType(dict(
                {k: v for k, v in full_leaves.items() if k != 'state.safeguard_counter'},
                **{'public.safeguard_counter': G.make_added_leaf('public.safeguard_counter', (2,), 'int32', 0)}))),
        ]
        for path, fill in WAVE3_LEAVES:
            key = path.replace('.', '__')
            leaf_negatives += [
                (f'missing_{path}', _with(**{key: None})),
                (f'wrong_fill_{path}', _with(**{key: G.make_added_leaf(path, (2,), 'int32', -1 - fill)})),
                (f'wrong_dtype_{path}', _with(**{key: G.make_added_leaf(path, (2,), 'int64', fill)})),
                (f'wrong_suffix_{path}', _with(**{key: G.make_added_leaf(path, (2, 6), 'int32', fill)})),
            ]
        leaf_negatives += [
            ('future_move_damage_records_swapped', _with(
                state__future_move=full_leaves['state.future_damage'],
                state__future_damage=full_leaves['state.future_move'])),
            ('extra_future_slot', _with(
                state__future_slot=G.make_added_leaf('state.future_slot', (2,), 'int32', 0))),
        ]
        for path in WAVE2_PATHS:
            leaf_negatives.append((f'missing_{path}', _with(**{path.replace('.', '__'): None})))
        leaf_negatives += [
            ('multihit_fill_minus1', _with(
                state__multihit_draws=G.make_added_leaf('state.multihit_draws', (2, 20), 'int32', -1))),
            ('multihit_fill_one', _with(
                state__multihit_draws=G.make_added_leaf('state.multihit_draws', (2, 20), 'int32', 1))),
            ('multihit_dtype_int16', _with(
                state__multihit_draws=G.make_added_leaf('state.multihit_draws', (2, 20), 'int16', 0))),
            ('multihit_dtype_int64', _with(
                state__multihit_draws=G.make_added_leaf('state.multihit_draws', (2, 20), 'int64', 0))),
            ('multihit_suffix_20', _with(
                state__multihit_draws=G.make_added_leaf('state.multihit_draws', (20,), 'int32', 0))),
            ('multihit_suffix_20_2', _with(
                state__multihit_draws=G.make_added_leaf('state.multihit_draws', (20, 2), 'int32', 0))),
            ('multihit_suffix_2_19', _with(
                state__multihit_draws=G.make_added_leaf('state.multihit_draws', (2, 19), 'int32', 0))),
            ('multihit_residual_ties_records_swapped', _with(
                state__multihit_draws=full_leaves['state.residual_tie_draws'],
                state__residual_tie_draws=full_leaves['state.multihit_draws'])),
            ('multihit_public_prefix_impostor', MappingProxyType(dict(
                {k: v for k, v in full_leaves.items() if k != 'state.multihit_draws'},
                **{'public.multihit_draws': G.make_added_leaf('public.multihit_draws', (2, 20), 'int32', 0)}))),
            ('extra_multihit_twin', _with(
                state__multihit_twin=G.make_added_leaf('state.multihit_twin', (2, 20), 'int32', 0))),
        ]
        for label, bad_reg in leaf_negatives:
            with self.subTest(leaf_registry=label):
                with self.assertRaises(G.Refused):
                    G.validate_added_leaves(bad_reg)
        # 3. Prescribed SNAPSHOT_SCHEMAS negatives (missing/extra key, changed omission set on v1, v2, v3 or v4).
        v1 = G.make_snapshot_schema(V1, V1_OMITTED)
        v2 = G.make_snapshot_schema(V2, V2_OMITTED)
        v3 = G.make_snapshot_schema(V3, V3_OMITTED)
        v4 = G.make_snapshot_schema(V4, V4_OMITTED)
        v5 = G.make_snapshot_schema(V5, V5_OMITTED)
        v6 = G.make_snapshot_schema(V6, V6_OMITTED)
        v7 = G.make_snapshot_schema(V7, V7_OMITTED)
        v8 = G.make_snapshot_schema(V8, V8_OMITTED)
        v9 = G.make_snapshot_schema(V9, V9_OMITTED)
        v10 = G.make_snapshot_schema(V10, V10_OMITTED)
        v11 = G.make_snapshot_schema(V11, V11_OMITTED)
        v12 = G.make_snapshot_schema(V12, V12_OMITTED)
        v13 = G.make_snapshot_schema(V13, V13_OMITTED)
        v14 = G.make_snapshot_schema(V14, V14_OMITTED)
        v15 = G.make_snapshot_schema(V15, V15_OMITTED)
        v16 = G.make_snapshot_schema(V16, V16_OMITTED)
        v17 = G.make_snapshot_schema(V17, ())
        exact = {v1.name: v1, v2.name: v2, v3.name: v3, v4.name: v4, v5.name: v5, v6.name: v6, v7.name: v7, v8.name: v8,
                 v9.name: v9, v10.name: v10, v11.name: v11, v12.name: v12, v13.name: v13, v14.name: v14, v15.name: v15, v16.name: v16, v17.name: v17}
        self.assertIs(type(G.validate_snapshot_schemas(MappingProxyType(dict(exact)))), MappingProxyType)

        def _without(name):
            return MappingProxyType({k: v for k, v in exact.items() if k != name})

        def _omitting(name, omitted):
            return MappingProxyType({**exact, name: G.make_snapshot_schema(name, omitted)})

        v1_without_ties = tuple(p for p in V1_OMITTED if p != 'state.residual_tie_draws')
        v2_without_mist = tuple(p for p in V2_OMITTED if p != 'state.mist_counter')
        v2_with_source = tuple(sorted(V2_OMITTED + ('state.attract_source',)))
        v3_with_reflect = tuple(sorted(V3_OMITTED + ('state.reflect_counter',)))
        schema_negatives = [
            # Every single-change negative keeps the other generations exact (``exact`` above), so it isolates one cause.
            ('missing_v1', _without(V1)),
            ('missing_preserved_v2', _without(V2)),
            # v3 / v4 were the current generations on the wave-1 / wave-2 heads; here both are preserved generations.
            ('missing_preserved_v3', _without(V3)),
            ('missing_preserved_v4', _without(V4)),
            ('missing_preserved_v5', _without(V5)),
            ('missing_preserved_v6', _without(V6)),
            ('missing_preserved_v7', _without(V7)),
            ('missing_preserved_v8', _without(V8)),
            ('missing_preserved_v9', _without(V9)),
            ('missing_preserved_v10', _without(V10)),
            ('missing_preserved_v11', _without(V11)),
            ('missing_preserved_v12', _without(V12)),
            ('missing_preserved_v13', _without(V13)),
            ('missing_preserved_v14', _without(V14)),
            ('missing_preserved_v15', _without(V15)),
            ('missing_preserved_v16', _without(V16)),
            ('missing_current_v17', _without(V17)),
            ('wave6_head_registry_without_v9_v10', MappingProxyType({
                v1.name: G.make_snapshot_schema(V1, WAVE6_HEAD_V1_OMITTED),
                v2.name: G.make_snapshot_schema(V2, WAVE6_HEAD_V2_OMITTED),
                v3.name: G.make_snapshot_schema(V3, WAVE6_HEAD_V3_OMITTED),
                v4.name: G.make_snapshot_schema(V4, WAVE6_HEAD_V4_OMITTED),
                v5.name: G.make_snapshot_schema(V5, WAVE6_HEAD_V5_OMITTED),
                v6.name: G.make_snapshot_schema(V6, WAVE6_HEAD_V6_OMITTED),
                v7.name: G.make_snapshot_schema(V7, WAVE6_HEAD_V7_OMITTED),
                v8.name: G.make_snapshot_schema(V8, ()),
            })),
            ('wave5_head_registry_without_v8', MappingProxyType({
                v1.name: G.make_snapshot_schema(V1, WAVE5_HEAD_V1_OMITTED),
                v2.name: G.make_snapshot_schema(V2, WAVE5_HEAD_V2_OMITTED),
                v3.name: G.make_snapshot_schema(V3, WAVE5_HEAD_V3_OMITTED),
                v4.name: G.make_snapshot_schema(V4, WAVE5_HEAD_V4_OMITTED),
                v5.name: G.make_snapshot_schema(V5, WAVE5_HEAD_V5_OMITTED),
                v6.name: G.make_snapshot_schema(V6, WAVE5_HEAD_V6_OMITTED),
                v7.name: G.make_snapshot_schema(V7, ()),
            })),
            ('wave4_head_registry_without_v7', MappingProxyType({
                v1.name: G.make_snapshot_schema(V1, WAVE4_HEAD_V1_OMITTED),
                v2.name: G.make_snapshot_schema(V2, WAVE4_HEAD_V2_OMITTED),
                v3.name: G.make_snapshot_schema(V3, WAVE4_HEAD_V3_OMITTED),
                v4.name: G.make_snapshot_schema(V4, WAVE4_HEAD_V4_OMITTED),
                v5.name: G.make_snapshot_schema(V5, WAVE4_HEAD_V5_OMITTED),
                v6.name: G.make_snapshot_schema(V6, ()),
            })),
            ('wave3_head_registry_without_v6', MappingProxyType({
                v1.name: G.make_snapshot_schema(V1, WAVE3_HEAD_V1_OMITTED),
                v2.name: G.make_snapshot_schema(V2, WAVE3_HEAD_V2_OMITTED),
                v3.name: G.make_snapshot_schema(V3, WAVE3_HEAD_V3_OMITTED),
                v4.name: G.make_snapshot_schema(V4, WAVE3_HEAD_V4_OMITTED),
                v5.name: G.make_snapshot_schema(V5, ()),
            })),
            ('wave2_head_registry_without_v5', MappingProxyType({
                v1.name: G.make_snapshot_schema(V1, WAVE2_HEAD_V1_OMITTED),
                v2.name: G.make_snapshot_schema(V2, WAVE2_HEAD_V2_OMITTED),
                v3.name: G.make_snapshot_schema(V3, WAVE2_HEAD_V3_OMITTED),
                v4.name: G.make_snapshot_schema(V4, ()),
            })),
            ('wave1_head_registry_without_v4', MappingProxyType({
                v1.name: G.make_snapshot_schema(V1, WAVE1_HEAD_V1_OMITTED),
                v2.name: G.make_snapshot_schema(V2, WAVE1_HEAD_V2_OMITTED),
                v3.name: G.make_snapshot_schema(V3, ()),
            })),
            ('extra_v99', MappingProxyType({
                **exact,
                'pokezero.table_gate.snapshot.v99': G.make_snapshot_schema('pokezero.table_gate.snapshot.v99', ()),
            })),
            ('pre_wave1_v1_omission_set', _omitting(
                V1, ('state.attract_source', 'state.queued_run_switch', 'state.queued_switch_target'))),
            ('wave1_head_v1_omission_set', _omitting(V1, WAVE1_HEAD_V1_OMITTED)),
            ('wave2_head_v1_omission_set', _omitting(V1, WAVE2_HEAD_V1_OMITTED)),
            ('v1_missing_one_wave1_leaf', _omitting(V1, v1_without_ties)),
            ('changed_v1_omission_set', _omitting(V1, ('state.queued_switch_target',))),
            ('v2_as_complete', _omitting(V2, ())),
            ('wave1_head_v2_omission_set', _omitting(V2, WAVE1_HEAD_V2_OMITTED)),
            ('wave2_head_v2_omission_set', _omitting(V2, WAVE2_HEAD_V2_OMITTED)),
            ('v2_missing_one_wave1_leaf', _omitting(V2, v2_without_mist)),
            ('v2_also_omits_attract_source', _omitting(V2, v2_with_source)),
            ('v3_partial', _omitting(V3, ('state.reflect_counter',))),
            ('v3_as_complete', _omitting(V3, ())),
            ('wave2_head_v3_omission_set', _omitting(V3, WAVE2_HEAD_V3_OMITTED)),
            ('v3_also_omits_reflect', _omitting(V3, v3_with_reflect)),
            ('v4_as_complete', _omitting(V4, ())),
            ('v4_omits_multihit', _omitting(V4, V3_OMITTED)),
            *((f'v4_missing_{path}', _omitting(V4, tuple(p for p in V4_OMITTED if p != path))) for path in WAVE3_PATHS),
            ('v5_as_complete', _omitting(V5, ())),
            ('v5_omits_wave3', _omitting(V5, V4_OMITTED)),
            ('v6_as_complete', _omitting(V6, ())),
            ('v6_omits_wave4', _omitting(V6, V5_OMITTED)),
            ('v7_as_complete', _omitting(V7, ())),
            ('v7_omits_w06', _omitting(V7, V6_OMITTED)),
            ('v8_as_complete', _omitting(V8, ())),
            ('v8_omits_w19', _omitting(V8, V7_OMITTED)),
            ('v9_as_complete', _omitting(V9, ())),
            ('v9_omits_w10', _omitting(V9, V8_OMITTED)),
            ('v10_as_complete', _omitting(V10, ())),
            ('v10_omits_w11', _omitting(V10, V9_OMITTED)),
            ('v11_as_complete', _omitting(V11, ())),
            ('v11_omits_w17', _omitting(V11, V10_OMITTED)),
            ('v12_as_complete', _omitting(V12, ())),
            ('v12_omits_w21', _omitting(V12, V11_OMITTED)),
            ('v13_as_complete', _omitting(V13, ())),
            ('v13_omits_w18', _omitting(V13, V12_OMITTED)),
            ('v14_as_complete', _omitting(V14, ())),
            ('v14_omits_w24', _omitting(V14, V13_OMITTED)),
            ('v15_as_complete', _omitting(V15, ())),
            ('v15_omits_w26', _omitting(V15, V14_OMITTED)),
            ('v16_as_complete', _omitting(V16, ())),
            ('v16_omits_w27', _omitting(V16, V15_OMITTED)),
            ('v17_omits_w25', _omitting(V17, V16_OMITTED)),
            ('key_name_disagreement', MappingProxyType({**exact, V1: v2, V2: v1})),
            ('v2_v3_key_name_disagreement', MappingProxyType({**exact, V2: v3, V3: v2})),
            ('v3_v4_key_name_disagreement', MappingProxyType({**exact, V3: v4, V4: v3})),
            ('v4_v5_key_name_disagreement', MappingProxyType({**exact, V4: v5, V5: v4})),
            ('v5_v6_key_name_disagreement', MappingProxyType({**exact, V5: v6, V6: v5})),
            ('v6_v7_key_name_disagreement', MappingProxyType({**exact, V6: v7, V7: v6})),
            ('v7_v8_key_name_disagreement', MappingProxyType({**exact, V7: v8, V8: v7})),
            ('v8_v9_key_name_disagreement', MappingProxyType({**exact, V8: v9, V9: v8})),
            ('v9_v10_key_name_disagreement', MappingProxyType({**exact, V9: v10, V10: v9})),
            ('v10_v11_key_name_disagreement', MappingProxyType({**exact, V10: v11, V11: v10})),
            ('v11_v12_key_name_disagreement', MappingProxyType({**exact, V11: v12, V12: v11})),
            ('v12_v13_key_name_disagreement', MappingProxyType({**exact, V12: v13, V13: v12})),
            ('v13_v14_key_name_disagreement', MappingProxyType({**exact, V13: v14, V14: v13})),
            ('v14_v15_key_name_disagreement', MappingProxyType({**exact, V14: v15, V15: v14})),
            ('v15_v16_key_name_disagreement', MappingProxyType({**exact, V15: v16, V16: v15})),
            ('v16_v17_key_name_disagreement', MappingProxyType({**exact, V16: v17, V17: v16})),
        ]
        for label, bad_schemas in schema_negatives:
            with self.subTest(schema_registry=label):
                with self.assertRaises(G.Refused):
                    G.validate_snapshot_schemas(bad_schemas)
        # 4. Prescribed TRUSTED_HISTORICAL_FIXTURES negatives.
        canon_sha = 'c754f58c164c8eaa0b76ee853e49f2b52886b78021ffc52f05698a607398ced9'
        other_sha = 'a' * 64
        fixture_negatives = [
            ('extra_fixture', MappingProxyType({
                canon_sha: G.make_trusted_historical_fixture(canon_sha, v1.name),
                other_sha: G.make_trusted_historical_fixture(other_sha, v1.name),
            })),
            ('replaced_sha', MappingProxyType({
                other_sha: G.make_trusted_historical_fixture(other_sha, v1.name),
            })),
            ('rebound_to_preserved_v2', MappingProxyType({
                canon_sha: G.make_trusted_historical_fixture(canon_sha, v2.name),
            })),
            # v3 was the non-historical (current) schema on the wave-1 head; here it is the preserved wave-1 generation,
            # and rebinding the canonical fixture to it still refuses.
            ('non_historical_schema_v3', MappingProxyType({
                canon_sha: G.make_trusted_historical_fixture(canon_sha, v3.name),
            })),
            # v4 was the current schema on the wave-2 head; the same holds for it.
            ('preserved_schema_v4', MappingProxyType({
                canon_sha: G.make_trusted_historical_fixture(canon_sha, v4.name),
            })),
            ('non_historical_schema_v5', MappingProxyType({
                canon_sha: G.make_trusted_historical_fixture(canon_sha, v5.name),
            })),
            ('key_sha_disagreement', MappingProxyType({
                other_sha: G.make_trusted_historical_fixture(canon_sha, v1.name),
            })),
        ]
        for label, bad_fix in fixture_negatives:
            with self.subTest(fixture_registry=label):
                with self.assertRaises(G.Refused):
                    G.validate_trusted_historical_fixtures(bad_fix)

    def test_immutable_record_validator_checklist_and_introspective_adversary(self):
        """The immutable-record validator checklist and introspective adversary test
        covering ``AddedLeaf``/``ADDED_LEAVES``, ``SnapshotSchema``/``SNAPSHOT_SCHEMAS``, and
        ``TrustedHistoricalFixture``/``TRUSTED_HISTORICAL_FIXTURES`` plus an explicit classification table of EVERY
        public callable in ``gpu_engine.table_gate``."""
        class _StrSub(str):
            pass

        class _ListSub(list):
            pass

        class _TupleSub(tuple):
            pass

        class _DictSub(dict):
            pass

        class _LeafSub(G.AddedLeaf):
            __slots__ = ()

        class _SchemaSub(G.SnapshotSchema):
            __slots__ = ()

        class _FixtureSub(G.TrustedHistoricalFixture):
            __slots__ = ()

        canon_sha = 'c754f58c164c8eaa0b76ee853e49f2b52886b78021ffc52f05698a607398ced9'
        v1_omitted = V1_OMITTED
        v2_omitted = V2_OMITTED
        v3_omitted = V3_OMITTED
        v4_omitted = V4_OMITTED
        v5_omitted = V5_OMITTED
        v6_omitted = V6_OMITTED
        v7_omitted = V7_OMITTED
        v8_omitted = V8_OMITTED
        v9_omitted = V9_OMITTED
        v10_omitted = V10_OMITTED
        v11_omitted = V11_OMITTED
        v12_omitted = V12_OMITTED
        v13_omitted = V13_OMITTED
        v14_omitted = V14_OMITTED
        v15_omitted = V15_OMITTED
        v16_omitted = V16_OMITTED
        # The wave-1 head's spelled literals, kept as history.
        wave1_head_v1_omitted = (
            'state.attract_source', 'state.light_screen_counter', 'state.mist_counter', 'state.queued_run_switch',
            'state.queued_switch_target', 'state.random_power_draws', 'state.reflect_counter',
            'state.residual_tie_draws', 'state.safeguard_counter')
        wave1_head_v2_omitted = (
            'state.light_screen_counter', 'state.mist_counter', 'state.random_power_draws', 'state.reflect_counter',
            'state.residual_tie_draws', 'state.safeguard_counter')
        self.assertEqual(v1_omitted, V1_OMITTED)
        self.assertEqual(v2_omitted, V2_OMITTED)
        self.assertEqual(v3_omitted, V3_OMITTED)
        self.assertEqual(v4_omitted, V4_OMITTED)
        self.assertEqual(v5_omitted, V5_OMITTED)
        self.assertEqual(v6_omitted, V6_OMITTED)
        self.assertEqual(wave1_head_v1_omitted, WAVE1_HEAD_V1_OMITTED)
        self.assertEqual(wave1_head_v2_omitted, WAVE1_HEAD_V2_OMITTED)

        # ------------------------------------------------------------------ independent expectations
        expected_leaves = (
            ('state.queued_switch_target', (2,), 'int32', -1),
            ('state.queued_run_switch', (2,), 'bool', False),
            ('state.attract_source', (2, 6), 'int32', -1),
            ('state.reflect_counter', (2,), 'int32', 0),
            ('state.light_screen_counter', (2,), 'int32', 0),
            ('state.safeguard_counter', (2,), 'int32', 0),
            ('state.mist_counter', (2,), 'int32', 0),
            ('state.random_power_draws', (2,), 'int32', 0),
            ('state.residual_tie_draws', (8,), 'int32', 0),
            ('state.multihit_draws', (2, 20), 'int32', 0),
            ('state.future_counter', (2,), 'int32', 0),
            ('state.future_move', (2,), 'int32', 0),
            ('state.future_damage', (2,), 'int32', 0),
            ('state.future_source', (2,), 'int32', -1),
            ('state.delayed_accuracy_draws', (2,), 'int32', 0),
            ('state.active_move_actions', (2,), 'int32', 0),
            ('state.stockpile_layers', (2, 6), 'int32', 0),
            ('state.locked_move', (2, 6, 5), 'int32', 0),
            ('state.locked_counter', (2, 6, 5), 'int32', 0),
            ('state.locked_aux', (2, 6, 5), 'int32', 0),
            ('state.bide_damage', (2, 6), 'int32', 0),
            ('state.bide_source', (2, 6), 'int32', -1),
            ('state.locked_stamp', (2, 6, 5), 'int32', 0),
            ('state.lock_clock', (2, 6), 'int32', 0),
            ('state.charge_stamp', (2, 6), 'int32', 0),
            ('state.recharge_stamp', (2, 6), 'int32', 0),
            ('state.lock_fatigue_draws', (2,), 'int32', 0),
            ('state.nature', (2, 6), 'int32', 0),
            ('state.item_pick_draws', (2,), 'int32', 0),
            ('state.taunt_counter', (2, 6), 'int32', 0),
            ('state.disable_counter', (2, 6), 'int32', 0),
            ('state.disable_move', (2, 6), 'int32', 0),
            ('state.lock_on_counter', (2, 6), 'int32', 0),
            ('state.lock_on_target', (2, 6), 'int32', -1),
            ('state.fury_cutter_mult', (2, 6), 'int32', 0),
            ('state.fury_cutter_turns', (2, 6), 'int32', 0),
            ('state.party_order', (2, 6), 'int32', -1),
            ('state.quick_claw_draw', (), 'int32', -1),
            ('state.held_extra_draws', (2, 15), 'int32', 0),
            ('state.crit_third_draws', (2, 6), 'int32', 0),
            ('state.last_item', (2,), 'int32', 0),
            ('state.mimic_restore', (2, 6, 4), 'int8', -1),
            ('state.pp_ups', (2, 6, 4), 'int8', 0),
            ('state.last_used_move', (2, 6), 'int32', 0),
            ('state.last_used_type', (2, 6), 'int8', 0),
            ('state.conversion_type_draws', (2,), 'int32', 0),
            ('state.bounce_accuracy_draws', (2,), 'int32', 0),
            ('state.last_attacked_move', (2, 6), 'int32', 0),
            ('state.last_attacker', (2, 6), 'int32', -1),
            ('state.prev_attacked_move', (2, 6), 'int32', 0),
            ('state.prev_attacker', (2, 6), 'int32', -1),
            ('state.caller_pick_draws', (2,), 'int32', 0),
            ('state.metronome_draws', (2,), 'int32', 0),
        )
        self.assertIs(type(G.ADDED_LEAVES), MappingProxyType)
        self.assertEqual(set(G.ADDED_LEAVES), {path for path, _, _, _ in expected_leaves})
        # Nine on the wave-1 head, plus wave-2 (1), wave-3 (6), wave-4 (1), wave-5 (10), wave-6 (2), wave-7 (5), W17 (3), W21 (2), W18 (1), W24 (1), W26 (5), W27 (1), W25 (6).
        self.assertEqual(
            len(G.ADDED_LEAVES) - len(WAVE2_LEAVES) - len(WAVE3_LEAVES) - len(WAVE4_LEAVES)
            - len(W06_LEAVES) - len(W19_LEAVES) - len(WAVE7_LEAVES) - len(W17_LEAVES) - len(W21_LEAVES) - len(W18_LEAVES) - len(W24_LEAVES) - len(W26_LEAVES) - len(W27_LEAVES) - len(W25_LEAVES), 9)
        self.assertEqual(len(G.ADDED_LEAVES), 53)
        for path, suffix, dtype, fill in expected_leaves:
            rec = G.ADDED_LEAVES[path]
            self.assertIs(type(rec), G.AddedLeaf)
            self.assertEqual((rec.path, rec.shape_suffix, rec.dtype, rec.fill), (path, suffix, dtype, fill))
            self.assertIs(type(rec.fill), type(fill))
            self.assertEqual(G.get_added_leaf(path), G.make_added_leaf(path, suffix, dtype, fill))
            with self.assertRaises(TypeError):
                vars(rec).update({'fill': 0})
            with self.assertRaises(AttributeError):
                object.__setattr__(rec, 'fill', 0)
            with self.assertRaises(TypeError):
                rec.__init__(path, suffix, dtype, fill)
            with self.assertRaises(AttributeError):
                rec.fill = 0
            with self.assertRaises(TypeError):
                rec[0] = 'state.other'
            with self.assertRaises(G.Refused):
                rec._replace(path='bad')
            with self.assertRaises(G.Refused):
                rec._replace(unknown=1)
        with self.assertRaises(TypeError):
            G.ADDED_LEAVES['state.x'] = G.make_added_leaf('state.x', (2,), 'int32', 0)
        with self.assertRaises(TypeError):
            vars(G.ADDED_LEAVES)
        with self.assertRaises(AttributeError):
            object.__setattr__(G.ADDED_LEAVES, 'x', 1)
        with self.assertRaises(TypeError):
            G.make_added_leaf('state.x', (2,), 'int32')
        # Forged bool-as-int record must NOT compare equal or hash equal to a valid int record (Rule 9).
        int_zero = G.make_added_leaf('state.x', (2,), 'int32', 0)
        forged_false_fill = tuple.__new__(G.AddedLeaf, ('state.x', (2,), 'int32', False))
        for bad_cmp in (forged_false_fill, tuple.__new__(G.AddedLeaf, ('state.x', (2,), 'int32', True))):
            with self.assertRaises(G.Refused):
                _ = int_zero == bad_cmp
            with self.assertRaises(G.Refused):
                _ = bad_cmp == int_zero
            with self.assertRaises(G.Refused):
                hash(bad_cmp)

        self.assertIs(type(G.SNAPSHOT_SCHEMAS), MappingProxyType)
        self.assertEqual(G.LEGACY_SNAPSHOT_SCHEMA, 'pokezero.table_gate.snapshot.v1')
        self.assertEqual(G.V2_SNAPSHOT_SCHEMA, 'pokezero.table_gate.snapshot.v2')
        # v3 was the current generation on the wave-1 head; it is preserved as the wave-1 generation here.
        self.assertEqual(G.V3_SNAPSHOT_SCHEMA, 'pokezero.table_gate.snapshot.v3')
        # v4 was the current generation on the wave-2 head; it is preserved as the wave-2 generation here.
        self.assertEqual(G.V4_SNAPSHOT_SCHEMA, 'pokezero.table_gate.snapshot.v4')
        self.assertEqual(G.V5_SNAPSHOT_SCHEMA, 'pokezero.table_gate.snapshot.v5')
        self.assertEqual(G.V6_SNAPSHOT_SCHEMA, 'pokezero.table_gate.snapshot.v6')
        self.assertEqual(G.V7_SNAPSHOT_SCHEMA, 'pokezero.table_gate.snapshot.v7')
        self.assertEqual(G.V8_SNAPSHOT_SCHEMA, 'pokezero.table_gate.snapshot.v8')
        self.assertEqual(G.V9_SNAPSHOT_SCHEMA, 'pokezero.table_gate.snapshot.v9')
        self.assertEqual(G.V10_SNAPSHOT_SCHEMA, 'pokezero.table_gate.snapshot.v10')
        self.assertEqual(G.V11_SNAPSHOT_SCHEMA, 'pokezero.table_gate.snapshot.v11')
        self.assertEqual(G.V12_SNAPSHOT_SCHEMA, 'pokezero.table_gate.snapshot.v12')
        self.assertEqual(G.V13_SNAPSHOT_SCHEMA, 'pokezero.table_gate.snapshot.v13')
        self.assertEqual(G.V14_SNAPSHOT_SCHEMA, 'pokezero.table_gate.snapshot.v14')
        self.assertEqual(G.V15_SNAPSHOT_SCHEMA, 'pokezero.table_gate.snapshot.v15')
        self.assertEqual(G.V16_SNAPSHOT_SCHEMA, 'pokezero.table_gate.snapshot.v16')
        self.assertEqual(G.CURRENT_SNAPSHOT_SCHEMA, 'pokezero.table_gate.snapshot.v17')
        self.assertEqual(set(G.SNAPSHOT_SCHEMAS), {
            'pokezero.table_gate.snapshot.v1',
            'pokezero.table_gate.snapshot.v2',
            'pokezero.table_gate.snapshot.v3',
            'pokezero.table_gate.snapshot.v4',
            'pokezero.table_gate.snapshot.v5',
            'pokezero.table_gate.snapshot.v6',
            'pokezero.table_gate.snapshot.v7',
            'pokezero.table_gate.snapshot.v8',
            'pokezero.table_gate.snapshot.v9',
            'pokezero.table_gate.snapshot.v10',
            'pokezero.table_gate.snapshot.v11',
            'pokezero.table_gate.snapshot.v12',
            'pokezero.table_gate.snapshot.v13',
            'pokezero.table_gate.snapshot.v14',
            'pokezero.table_gate.snapshot.v15',
            'pokezero.table_gate.snapshot.v16',
            'pokezero.table_gate.snapshot.v17',
        })
        for name, omitted in (
            ('pokezero.table_gate.snapshot.v1', v1_omitted),
            ('pokezero.table_gate.snapshot.v2', v2_omitted),
            ('pokezero.table_gate.snapshot.v3', v3_omitted),
            ('pokezero.table_gate.snapshot.v4', v4_omitted),
            ('pokezero.table_gate.snapshot.v5', v5_omitted),
            ('pokezero.table_gate.snapshot.v6', v6_omitted),
            ('pokezero.table_gate.snapshot.v7', v7_omitted),
            ('pokezero.table_gate.snapshot.v8', v8_omitted),
            ('pokezero.table_gate.snapshot.v9', v9_omitted),
            ('pokezero.table_gate.snapshot.v10', v10_omitted),
            ('pokezero.table_gate.snapshot.v11', v11_omitted),
            ('pokezero.table_gate.snapshot.v12', v12_omitted),
            ('pokezero.table_gate.snapshot.v13', v13_omitted),
            ('pokezero.table_gate.snapshot.v14', v14_omitted),
            ('pokezero.table_gate.snapshot.v15', v15_omitted),
            ('pokezero.table_gate.snapshot.v16', v16_omitted),
            ('pokezero.table_gate.snapshot.v17', ()),
        ):
            srec = G.SNAPSHOT_SCHEMAS[name]
            self.assertIs(type(srec), G.SnapshotSchema)
            self.assertEqual((srec.name, srec.omitted_leaves), (name, omitted))
            self.assertEqual(G.get_snapshot_schema(name), G.make_snapshot_schema(name, omitted))
            with self.assertRaises(TypeError):
                vars(srec).update({'name': 'x'})
            with self.assertRaises(AttributeError):
                object.__setattr__(srec, 'name', 'x')
            with self.assertRaises(TypeError):
                srec.__init__(name, omitted)
            with self.assertRaises(AttributeError):
                srec.name = 'x'
            with self.assertRaises(TypeError):
                srec[0] = 'x'
            with self.assertRaises(G.Refused):
                srec._replace(name='bad')
            with self.assertRaises(G.Refused):
                srec._replace(unknown=1)
        with self.assertRaises(TypeError):
            G.SNAPSHOT_SCHEMAS['pokezero.table_gate.snapshot.v9'] = G.make_snapshot_schema(
                'pokezero.table_gate.snapshot.v9', ())
        with self.assertRaises(TypeError):
            vars(G.SNAPSHOT_SCHEMAS)
        with self.assertRaises(AttributeError):
            object.__setattr__(G.SNAPSHOT_SCHEMAS, 'x', 1)
        with self.assertRaises(TypeError):
            G.make_snapshot_schema('pokezero.table_gate.snapshot.v9')

        self.assertIs(type(G.TRUSTED_HISTORICAL_FIXTURES), MappingProxyType)
        self.assertEqual(set(G.TRUSTED_HISTORICAL_FIXTURES), {canon_sha})
        frec = G.TRUSTED_HISTORICAL_FIXTURES[canon_sha]
        self.assertIs(type(frec), G.TrustedHistoricalFixture)
        self.assertEqual((frec.fixture_sha256, frec.schema_name), (canon_sha, 'pokezero.table_gate.snapshot.v1'))
        self.assertEqual(G.get_trusted_historical_fixture(canon_sha),
                         G.make_trusted_historical_fixture(canon_sha, 'pokezero.table_gate.snapshot.v1'))
        with self.assertRaises(TypeError):
            vars(frec).update({'schema_name': 'x'})
        with self.assertRaises(AttributeError):
            object.__setattr__(frec, 'schema_name', 'x')
        with self.assertRaises(TypeError):
            frec.__init__(canon_sha, 'pokezero.table_gate.snapshot.v1')
        with self.assertRaises(AttributeError):
            frec.schema_name = 'x'
        with self.assertRaises(TypeError):
            frec[0] = '0' * 64
        with self.assertRaises(G.Refused):
            frec._replace(fixture_sha256='bad')
        with self.assertRaises(G.Refused):
            frec._replace(unknown=1)
        with self.assertRaises(TypeError):
            G.TRUSTED_HISTORICAL_FIXTURES['0' * 64] = frec
        with self.assertRaises(TypeError):
            vars(G.TRUSTED_HISTORICAL_FIXTURES)
        with self.assertRaises(AttributeError):
            object.__setattr__(G.TRUSTED_HISTORICAL_FIXTURES, 'x', 1)
        with self.assertRaises(TypeError):
            G.make_trusted_historical_fixture(canon_sha)

        # Historical schemas require explicit selection. Only v17 is current.
        self.assertEqual(G.resolve_snapshot_schema({'snapshot_schema': V17}),
                         G.make_snapshot_schema(V17, ()))
        for hist_name, hist_omitted in (
            (V16, v16_omitted),
            (V15, v15_omitted),
            (V14, v14_omitted),
            (V13, v13_omitted),
            ('pokezero.table_gate.snapshot.v12', v12_omitted),
            ('pokezero.table_gate.snapshot.v11', v11_omitted),
            ('pokezero.table_gate.snapshot.v10', v10_omitted),
            ('pokezero.table_gate.snapshot.v9', v9_omitted),
            ('pokezero.table_gate.snapshot.v8', v8_omitted),
            ('pokezero.table_gate.snapshot.v7', v7_omitted),
        ):
            self.assertEqual(
                G.resolve_snapshot_schema({'snapshot_schema': hist_name}, expected_schema=hist_name),
                G.make_snapshot_schema(hist_name, hist_omitted))
            with self.assertRaises(G.Refused):
                G.resolve_snapshot_schema({'snapshot_schema': hist_name})
        self.assertEqual(
            G.resolve_snapshot_schema({'snapshot_schema': 'pokezero.table_gate.snapshot.v6'},
                                      expected_schema='pokezero.table_gate.snapshot.v6'),
            G.make_snapshot_schema('pokezero.table_gate.snapshot.v6', v6_omitted))
        with self.assertRaises(G.Refused):
            G.resolve_snapshot_schema({'snapshot_schema': 'pokezero.table_gate.snapshot.v6'})
        self.assertEqual(
            G.resolve_snapshot_schema({'snapshot_schema': 'pokezero.table_gate.snapshot.v5'},
                                      expected_schema='pokezero.table_gate.snapshot.v5'),
            G.make_snapshot_schema('pokezero.table_gate.snapshot.v5', v5_omitted))
        with self.assertRaises(G.Refused):
            G.resolve_snapshot_schema({'snapshot_schema': 'pokezero.table_gate.snapshot.v5'})
        self.assertEqual(
            G.resolve_snapshot_schema({'snapshot_schema': 'pokezero.table_gate.snapshot.v4'},
                                      expected_schema='pokezero.table_gate.snapshot.v4'),
            G.make_snapshot_schema('pokezero.table_gate.snapshot.v4', v4_omitted))
        with self.assertRaises(G.Refused):
            G.resolve_snapshot_schema({'snapshot_schema': 'pokezero.table_gate.snapshot.v4'})
        self.assertEqual(
            G.resolve_snapshot_schema({'snapshot_schema': 'pokezero.table_gate.snapshot.v3'},
                                      expected_schema='pokezero.table_gate.snapshot.v3'),
            G.make_snapshot_schema('pokezero.table_gate.snapshot.v3', v3_omitted))
        with self.assertRaises(G.Refused):
            G.resolve_snapshot_schema({'snapshot_schema': 'pokezero.table_gate.snapshot.v3'})
        self.assertEqual(
            G.resolve_snapshot_schema({'snapshot_schema': 'pokezero.table_gate.snapshot.v2'},
                                      expected_schema='pokezero.table_gate.snapshot.v2'),
            G.make_snapshot_schema('pokezero.table_gate.snapshot.v2', v2_omitted))
        self.assertEqual(
            G.resolve_snapshot_schema({'schema': G.SCHEMA}, expected_schema='pokezero.table_gate.snapshot.v1'),
            G.make_snapshot_schema('pokezero.table_gate.snapshot.v1', v1_omitted))

        # ------------------------------------------------------------------ malformed generators
        extra_leaf_mut = ['mutable']
        over_long_leaf = tuple.__new__(G.AddedLeaf, ('state.queued_switch_target', (2,), 'int32', -1, extra_leaf_mut))
        over_long_leaf_after = tuple.__new__(G.AddedLeaf, ('state.queued_switch_target', (2,), 'int32', -1, extra_leaf_mut))
        extra_leaf_mut.append('changed')
        malformed_leaves = [
            ('subclass', tuple.__new__(_LeafSub, ('state.queued_switch_target', (2,), 'int32', -1))),
            ('plain_tuple', ('state.queued_switch_target', (2,), 'int32', -1)),
            ('over_long_before', over_long_leaf),
            ('over_long_after', over_long_leaf_after),
            ('shortened', tuple.__new__(G.AddedLeaf, ('state.queued_switch_target', (2,), 'int32'))),
            ('userstring_path', tuple.__new__(G.AddedLeaf, (UserString('state.queued_switch_target'), (2,), 'int32', -1))),
            ('strsub_path', tuple.__new__(G.AddedLeaf, (_StrSub('state.queued_switch_target'), (2,), 'int32', -1))),
            ('userstring_dtype', tuple.__new__(G.AddedLeaf, ('state.queued_switch_target', (2,), UserString('int32'), -1))),
            ('strsub_dtype', tuple.__new__(G.AddedLeaf, ('state.queued_switch_target', (2,), _StrSub('int32'), -1))),
            ('bool_in_int_fill', tuple.__new__(G.AddedLeaf, ('state.queued_switch_target', (2,), 'int32', False))),
            ('int_in_bool_fill', tuple.__new__(G.AddedLeaf, ('state.queued_run_switch', (2,), 'bool', 0))),
            ('bool_in_shape', tuple.__new__(G.AddedLeaf, ('state.queued_switch_target', (True,), 'int32', -1))),
            ('list_shape', tuple.__new__(G.AddedLeaf, ('state.queued_switch_target', [2], 'int32', -1))),
            ('listsub_shape', tuple.__new__(G.AddedLeaf, ('state.queued_switch_target', _ListSub([2]), 'int32', -1))),
            ('tuplesub_shape', tuple.__new__(G.AddedLeaf, ('state.queued_switch_target', _TupleSub((2,)), 'int32', -1))),
            # An empty suffix is a lawful record since W21 (one scalar per battle).
            ('zero_dim', tuple.__new__(G.AddedLeaf, ('state.queued_switch_target', (0,), 'int32', -1))),
            ('neg_dim', tuple.__new__(G.AddedLeaf, ('state.queued_switch_target', (-2,), 'int32', -1))),
            ('bad_prefix', tuple.__new__(G.AddedLeaf, ('other.x', (2,), 'int32', -1))),
            ('empty_name', tuple.__new__(G.AddedLeaf, ('state.', (2,), 'int32', -1))),
            ('nul_in_path', tuple.__new__(G.AddedLeaf, ('state.a\x00b', (2,), 'int32', -1))),
            ('empty_segment', tuple.__new__(G.AddedLeaf, ('state..x', (2,), 'int32', -1))),
            ('non_ident_path', tuple.__new__(G.AddedLeaf, ('state.1bad', (2,), 'int32', -1))),
            ('bad_dtype', tuple.__new__(G.AddedLeaf, ('state.x', (2,), 'float32', 0))),
            ('overflow_int32', tuple.__new__(G.AddedLeaf, ('state.x', (2,), 'int32', 2**31))),
            ('overflow_int8_high', tuple.__new__(G.AddedLeaf, ('state.x', (2,), 'int8', 257))),
            ('overflow_int8_low', tuple.__new__(G.AddedLeaf, ('state.x', (2,), 'int8', -129))),
            ('underflow_uint8', tuple.__new__(G.AddedLeaf, ('state.x', (2,), 'uint8', -1))),
        ]

        extra_schema_mut = ['mutable']
        over_long_schema = tuple.__new__(
            G.SnapshotSchema, ('pokezero.table_gate.snapshot.v1', v1_omitted, extra_schema_mut))
        over_long_schema_after = tuple.__new__(
            G.SnapshotSchema, ('pokezero.table_gate.snapshot.v1', v1_omitted, extra_schema_mut))
        extra_schema_mut.append('changed')
        malformed_schemas = [
            ('subclass', tuple.__new__(_SchemaSub, ('pokezero.table_gate.snapshot.v1', v1_omitted))),
            ('plain_tuple', ('pokezero.table_gate.snapshot.v1', v1_omitted)),
            ('over_long_before', over_long_schema),
            ('over_long_after', over_long_schema_after),
            ('shortened', tuple.__new__(G.SnapshotSchema, ('pokezero.table_gate.snapshot.v1',))),
            ('userstring_name', tuple.__new__(G.SnapshotSchema, (UserString('pokezero.table_gate.snapshot.v1'), v1_omitted))),
            ('strsub_name', tuple.__new__(G.SnapshotSchema, (_StrSub('pokezero.table_gate.snapshot.v1'), v1_omitted))),
            ('bad_prefix_name', tuple.__new__(G.SnapshotSchema, ('pokezero.other.v1', v1_omitted))),
            ('empty_suffix_name', tuple.__new__(G.SnapshotSchema, ('pokezero.table_gate.snapshot.', v1_omitted))),
            ('whitespace_name', tuple.__new__(G.SnapshotSchema, ('pokezero.table_gate.snapshot.v1 ', v1_omitted))),
            ('list_omitted', tuple.__new__(G.SnapshotSchema, ('pokezero.table_gate.snapshot.v1', list(v1_omitted)))),
            ('listsub_omitted', tuple.__new__(G.SnapshotSchema, ('pokezero.table_gate.snapshot.v1', _ListSub(v1_omitted)))),
            ('tuplesub_omitted', tuple.__new__(G.SnapshotSchema, ('pokezero.table_gate.snapshot.v1', _TupleSub(v1_omitted)))),
            ('userstring_omitted_item', tuple.__new__(
                G.SnapshotSchema, ('pokezero.table_gate.snapshot.v1', (UserString('state.queued_run_switch'),)))),
            ('strsub_omitted_item', tuple.__new__(
                G.SnapshotSchema, ('pokezero.table_gate.snapshot.v1', (_StrSub('state.queued_run_switch'),)))),
            ('unsorted_omitted', tuple.__new__(
                G.SnapshotSchema, ('pokezero.table_gate.snapshot.v1', ('state.queued_switch_target', 'state.queued_run_switch')))),
            ('duplicate_omitted', tuple.__new__(
                G.SnapshotSchema, ('pokezero.table_gate.snapshot.v1', ('state.queued_run_switch', 'state.queued_run_switch')))),
            ('bad_omitted_path', tuple.__new__(
                G.SnapshotSchema, ('pokezero.table_gate.snapshot.v1', ('other.queued_run_switch',)))),
        ]

        extra_fix_mut = ['mutable']
        over_long_fix = tuple.__new__(
            G.TrustedHistoricalFixture, (canon_sha, 'pokezero.table_gate.snapshot.v1', extra_fix_mut))
        over_long_fix_after = tuple.__new__(
            G.TrustedHistoricalFixture, (canon_sha, 'pokezero.table_gate.snapshot.v1', extra_fix_mut))
        extra_fix_mut.append('changed')
        malformed_fixtures = [
            ('subclass', tuple.__new__(_FixtureSub, (canon_sha, 'pokezero.table_gate.snapshot.v1'))),
            ('plain_tuple', (canon_sha, 'pokezero.table_gate.snapshot.v1')),
            ('over_long_before', over_long_fix),
            ('over_long_after', over_long_fix_after),
            ('shortened', tuple.__new__(G.TrustedHistoricalFixture, (canon_sha,))),
            ('userstring_sha', tuple.__new__(G.TrustedHistoricalFixture, (UserString(canon_sha), 'pokezero.table_gate.snapshot.v1'))),
            ('strsub_sha', tuple.__new__(G.TrustedHistoricalFixture, (_StrSub(canon_sha), 'pokezero.table_gate.snapshot.v1'))),
            ('short_sha', tuple.__new__(G.TrustedHistoricalFixture, (canon_sha[:63], 'pokezero.table_gate.snapshot.v1'))),
            ('upper_sha', tuple.__new__(G.TrustedHistoricalFixture, (canon_sha.upper(), 'pokezero.table_gate.snapshot.v1'))),
            ('nonhex_sha', tuple.__new__(G.TrustedHistoricalFixture, ('g' * 64, 'pokezero.table_gate.snapshot.v1'))),
            ('userstring_schema', tuple.__new__(G.TrustedHistoricalFixture, (canon_sha, UserString('pokezero.table_gate.snapshot.v1')))),
            ('strsub_schema', tuple.__new__(G.TrustedHistoricalFixture, (canon_sha, _StrSub('pokezero.table_gate.snapshot.v1')))),
            ('bad_schema_prefix', tuple.__new__(G.TrustedHistoricalFixture, (canon_sha, 'other.v1'))),
        ]

        valid_leaf = G.make_added_leaf('state.queued_switch_target', (2,), 'int32', -1)
        valid_leaf2 = G.make_added_leaf('state.queued_run_switch', (2,), 'bool', False)
        valid_v1 = G.make_snapshot_schema('pokezero.table_gate.snapshot.v1', v1_omitted)
        valid_v2 = G.make_snapshot_schema(V17, ())  # the complete current generation
        valid_fix = G.make_trusted_historical_fixture(canon_sha, 'pokezero.table_gate.snapshot.v1')

        malformed_leaf_registries = [
            ('plain_dict', dict(G.ADDED_LEAVES)),
            ('dictsub', _DictSub(G.ADDED_LEAVES)),
            ('empty', MappingProxyType({})),
            ('non_str_key', MappingProxyType({1: valid_leaf})),
            ('userstring_key', MappingProxyType({UserString(valid_leaf.path): valid_leaf, valid_leaf2.path: valid_leaf2})),
            ('strsub_key', MappingProxyType({_StrSub(valid_leaf.path): valid_leaf, valid_leaf2.path: valid_leaf2})),
            ('key_path_mismatch', MappingProxyType({'state.other': valid_leaf})),
            ('malformed_entry', MappingProxyType({valid_leaf.path: over_long_leaf, valid_leaf2.path: valid_leaf2})),
            ('missing_entry', MappingProxyType({valid_leaf.path: valid_leaf})),
            ('changed_fill', MappingProxyType({
                valid_leaf.path: G.make_added_leaf('state.queued_switch_target', (2,), 'int32', 0),
                valid_leaf2.path: valid_leaf2,
            })),
        ]

        malformed_schema_registries = [
            ('plain_dict', dict(G.SNAPSHOT_SCHEMAS)),
            ('dictsub', _DictSub(G.SNAPSHOT_SCHEMAS)),
            ('empty', MappingProxyType({})),
            ('non_str_key', MappingProxyType({1: valid_v2})),
            ('userstring_key', MappingProxyType({valid_v1.name: valid_v1, UserString(valid_v2.name): valid_v2})),
            ('strsub_key', MappingProxyType({valid_v1.name: valid_v1, _StrSub(valid_v2.name): valid_v2})),
            ('key_name_mismatch', MappingProxyType({'pokezero.table_gate.snapshot.other': valid_v2})),
            ('malformed_entry', MappingProxyType({valid_v1.name: over_long_schema, valid_v2.name: valid_v2})),
            ('unregistered_omitted_leaf', MappingProxyType({
                'pokezero.table_gate.snapshot.v1': G.make_snapshot_schema(
                    'pokezero.table_gate.snapshot.v1', ('state.not_registered',)),
                valid_v2.name: valid_v2,
            })),
            ('no_current_schema', MappingProxyType({valid_v1.name: valid_v1})),
            ('changed_omission_set', MappingProxyType({
                valid_v1.name: G.make_snapshot_schema(valid_v1.name, ('state.queued_switch_target',)),
                valid_v2.name: valid_v2,
            })),
        ]

        malformed_fixture_registries = [
            ('plain_dict', dict(G.TRUSTED_HISTORICAL_FIXTURES)),
            ('dictsub', _DictSub(G.TRUSTED_HISTORICAL_FIXTURES)),
            ('empty', MappingProxyType({})),
            ('non_str_key', MappingProxyType({1: valid_fix})),
            ('userstring_key', MappingProxyType({UserString(canon_sha): valid_fix})),
            ('strsub_key', MappingProxyType({_StrSub(canon_sha): valid_fix})),
            ('key_sha_mismatch', MappingProxyType({'a' * 64: valid_fix})),
            ('malformed_entry', MappingProxyType({canon_sha: over_long_fix})),
            ('current_schema_bound', MappingProxyType({
                canon_sha: G.make_trusted_historical_fixture(canon_sha, V17)})),
            ('preserved_v4_bound', MappingProxyType({
                canon_sha: G.make_trusted_historical_fixture(canon_sha, 'pokezero.table_gate.snapshot.v4')})),
            ('preserved_v3_bound', MappingProxyType({
                canon_sha: G.make_trusted_historical_fixture(canon_sha, 'pokezero.table_gate.snapshot.v3')})),
            ('preserved_v2_bound', MappingProxyType({
                canon_sha: G.make_trusted_historical_fixture(canon_sha, 'pokezero.table_gate.snapshot.v2')})),
            ('unregistered_sha', MappingProxyType({
                'a' * 64: G.make_trusted_historical_fixture('a' * 64, 'pokezero.table_gate.snapshot.v1')})),
        ]

        malformed_leaf_names = [
            ('non_str', 1),
            ('userstring', UserString('state.queued_switch_target')),
            ('strsub', _StrSub('state.queued_switch_target')),
            ('bad_prefix', 'other.x'),
            ('unregistered', 'state.unknown_leaf'),
        ]

        malformed_schema_names = [
            ('non_str', 1),
            ('userstring', UserString('pokezero.table_gate.snapshot.v3')),
            ('strsub', _StrSub('pokezero.table_gate.snapshot.v3')),
            ('userstring_current', UserString(V17)),
            ('strsub_current', _StrSub(V17)),
            ('unregistered', 'pokezero.table_gate.snapshot.v99'),
        ]

        malformed_fixture_names = [
            ('non_str', 1),
            ('userstring', UserString(canon_sha)),
            ('strsub', _StrSub(canon_sha)),
            ('short_hex', canon_sha[:32]),
            ('upper_hex', canon_sha.upper()),
            ('unregistered', '0' * 64),
        ]

        malformed_identities = [
            ('non_dict', []),
            ('dictsub', _DictSub({'snapshot_schema': 'pokezero.table_gate.snapshot.v3'})),
            ('dictsub_current', _DictSub({'snapshot_schema': V17})),
            ('historical_v4_downgrade_by_default', {'snapshot_schema': 'pokezero.table_gate.snapshot.v4'}),
            ('empty', {}),
            ('unstamped_legacy_header_by_default', {'schema': G.SCHEMA}),
            ('explicit_null_stamp', {'schema': G.SCHEMA, 'snapshot_schema': None}),
            ('historical_v1_downgrade_by_default', {'snapshot_schema': 'pokezero.table_gate.snapshot.v1'}),
            ('historical_v2_downgrade_by_default', {'snapshot_schema': 'pokezero.table_gate.snapshot.v2'}),
            ('historical_v3_downgrade_by_default', {'snapshot_schema': 'pokezero.table_gate.snapshot.v3'}),
            ('userstring_snapshot_schema', {'snapshot_schema': UserString('pokezero.table_gate.snapshot.v3')}),
            ('strsub_snapshot_schema', {'snapshot_schema': _StrSub('pokezero.table_gate.snapshot.v3')}),
            ('userstring_current_snapshot_schema', {'snapshot_schema': UserString(V17)}),
            ('strsub_current_snapshot_schema', {'snapshot_schema': _StrSub(V17)}),
            ('unknown_snapshot_schema', {'snapshot_schema': 'pokezero.table_gate.snapshot.v99'}),
            ('unknown_legacy_schema', {'schema': 'pokezero.table_gate.v99'}),
        ]

        # ------------------------------------------------------------------ introspective record method adversary (Rules 6, 7, 9, 9b)
        class _LeafOverrideEq(G.AddedLeaf):
            __slots__ = ()
            __hash__ = G.AddedLeaf.__hash__

            def __eq__(self, other):
                return True

        class _SchemaOverrideEq(G.SnapshotSchema):
            __slots__ = ()
            __hash__ = G.SnapshotSchema.__hash__

            def __eq__(self, other):
                return True

        class _FixtureOverrideEq(G.TrustedHistoricalFixture):
            __slots__ = ()
            __hash__ = G.TrustedHistoricalFixture.__hash__

            def __eq__(self, other):
                return True

        self.assertEqual(sorted(n for n in dir(G.AddedLeaf) if not n.startswith('_')),
                         ['count', 'dtype', 'fill', 'index', 'path', 'shape_suffix'])
        for label, bad in malformed_leaves:
            if type(bad) is G.AddedLeaf:
                for attr in ('path', 'shape_suffix', 'dtype', 'fill', 'count', 'index',
                             '_asdict', '_replace', '__repr__', '__getnewargs__', '__hash__',
                             '__eq__fwd', '__eq__rev', '__ne__fwd', '__ne__rev'):
                    with self.subTest(record='AddedLeaf', leaf=label, attr=attr):
                        with self.assertRaises(G.Refused):
                            if attr in ('path', 'shape_suffix', 'dtype', 'fill'):
                                getattr(bad, attr)
                            elif attr == 'count':
                                bad.count(-1)
                            elif attr == 'index':
                                bad.index(tuple.__getitem__(bad, 0))
                            elif attr == '_asdict':
                                bad._asdict()
                            elif attr == '_replace':
                                bad._replace(fill=-1)
                            elif attr == '__repr__':
                                repr(bad)
                            elif attr == '__getnewargs__':
                                bad.__getnewargs__()
                            elif attr == '__hash__':
                                hash(bad)
                            elif attr == '__eq__fwd':
                                _ = bad == valid_leaf
                            elif attr == '__eq__rev':
                                _ = valid_leaf == bad
                            elif attr == '__ne__fwd':
                                _ = bad != valid_leaf
                            elif attr == '__ne__rev':
                                _ = valid_leaf != bad
        # Rule 9b: unbound foreign receivers (None, plain tuple) & __eq__-overriding subclass on every method/property.
        leaf_sub_valid_fields = tuple.__new__(_LeafOverrideEq, ('state.queued_switch_target', (2,), 'int32', -1))
        leaf_sub_bad_fields = tuple.__new__(_LeafOverrideEq, ('state.queued_switch_target', (2,), 'int32', False))
        for rlabel, recv in (
            ('none', None),
            ('plain_tuple', ('state.queued_switch_target', (2,), 'int32', -1)),
            ('override_eq_sub_valid_fields', leaf_sub_valid_fields),
            ('override_eq_sub_bad_fields', leaf_sub_bad_fields),
        ):
            for attr in ('path', 'shape_suffix', 'dtype', 'fill', 'count', 'index',
                         '_asdict', '_replace', '__repr__', '__getnewargs__', '__hash__',
                         '__eq__valid', '__eq__self', '__ne__valid', '__ne__self'):
                with self.subTest(rule='9b', record='AddedLeaf', receiver=rlabel, attr=attr):
                    with self.assertRaises(G.Refused):
                        if attr in ('path', 'shape_suffix', 'dtype', 'fill'):
                            getattr(G.AddedLeaf, attr).fget(recv)
                        elif attr == 'count':
                            G.AddedLeaf.count(recv, -1)
                        elif attr == 'index':
                            G.AddedLeaf.index(recv, 'state.queued_switch_target')
                        elif attr == '_asdict':
                            G.AddedLeaf._asdict(recv)
                        elif attr == '_replace':
                            G.AddedLeaf._replace(recv, fill=-1)
                        elif attr == '__repr__':
                            G.AddedLeaf.__repr__(recv)
                        elif attr == '__getnewargs__':
                            G.AddedLeaf.__getnewargs__(recv)
                        elif attr == '__hash__':
                            G.AddedLeaf.__hash__(recv)
                        elif attr == '__eq__valid':
                            G.AddedLeaf.__eq__(recv, valid_leaf)
                        elif attr == '__eq__self':
                            G.AddedLeaf.__eq__(recv, recv)
                        elif attr == '__ne__valid':
                            G.AddedLeaf.__ne__(recv, valid_leaf)
                        elif attr == '__ne__self':
                            G.AddedLeaf.__ne__(recv, recv)
        for slabel, sub in (('valid_fields', leaf_sub_valid_fields), ('bad_fields', leaf_sub_bad_fields)):
            for attr in ('path', 'shape_suffix', 'dtype', 'fill', 'count', 'index',
                         '_asdict', '_replace', '__repr__', '__getnewargs__', '__hash__',
                         'ne_fwd', 'ne_rev'):
                with self.subTest(rule='9b_inherited', record='AddedLeaf', sub=slabel, attr=attr):
                    with self.assertRaises(G.Refused):
                        if attr in ('path', 'shape_suffix', 'dtype', 'fill'):
                            getattr(sub, attr)
                        elif attr == 'count':
                            sub.count(-1)
                        elif attr == 'index':
                            sub.index('state.queued_switch_target')
                        elif attr == '_asdict':
                            sub._asdict()
                        elif attr == '_replace':
                            sub._replace(fill=-1)
                        elif attr == '__repr__':
                            repr(sub)
                        elif attr == '__getnewargs__':
                            sub.__getnewargs__()
                        elif attr == '__hash__':
                            hash(sub)
                        elif attr == 'ne_fwd':
                            _ = sub != valid_leaf
                        elif attr == 'ne_rev':
                            _ = valid_leaf != sub

        self.assertEqual(sorted(n for n in dir(G.SnapshotSchema) if not n.startswith('_')),
                         ['count', 'index', 'name', 'omitted_leaves'])
        for label, bad in malformed_schemas:
            if type(bad) is G.SnapshotSchema:
                for attr in ('name', 'omitted_leaves', 'count', 'index',
                             '_asdict', '_replace', '__repr__', '__getnewargs__', '__hash__',
                             '__eq__fwd', '__eq__rev', '__ne__fwd', '__ne__rev'):
                    with self.subTest(record='SnapshotSchema', schema=label, attr=attr):
                        with self.assertRaises(G.Refused):
                            if attr in ('name', 'omitted_leaves'):
                                getattr(bad, attr)
                            elif attr == 'count':
                                bad.count(v1_omitted)
                            elif attr == 'index':
                                bad.index(tuple.__getitem__(bad, 0))
                            elif attr == '_asdict':
                                bad._asdict()
                            elif attr == '_replace':
                                bad._replace(omitted_leaves=())
                            elif attr == '__repr__':
                                repr(bad)
                            elif attr == '__getnewargs__':
                                bad.__getnewargs__()
                            elif attr == '__hash__':
                                hash(bad)
                            elif attr == '__eq__fwd':
                                _ = bad == valid_v1
                            elif attr == '__eq__rev':
                                _ = valid_v1 == bad
                            elif attr == '__ne__fwd':
                                _ = bad != valid_v1
                            elif attr == '__ne__rev':
                                _ = valid_v1 != bad
        schema_sub_valid_fields = tuple.__new__(_SchemaOverrideEq, ('pokezero.table_gate.snapshot.v1', v1_omitted))
        schema_sub_bad_fields = tuple.__new__(_SchemaOverrideEq, ('pokezero.table_gate.snapshot.v1', list(v1_omitted)))
        for rlabel, recv in (
            ('none', None),
            ('plain_tuple', ('pokezero.table_gate.snapshot.v1', v1_omitted)),
            ('override_eq_sub_valid_fields', schema_sub_valid_fields),
            ('override_eq_sub_bad_fields', schema_sub_bad_fields),
        ):
            for attr in ('name', 'omitted_leaves', 'count', 'index',
                         '_asdict', '_replace', '__repr__', '__getnewargs__', '__hash__',
                         '__eq__valid', '__eq__self', '__ne__valid', '__ne__self'):
                with self.subTest(rule='9b', record='SnapshotSchema', receiver=rlabel, attr=attr):
                    with self.assertRaises(G.Refused):
                        if attr in ('name', 'omitted_leaves'):
                            getattr(G.SnapshotSchema, attr).fget(recv)
                        elif attr == 'count':
                            G.SnapshotSchema.count(recv, v1_omitted)
                        elif attr == 'index':
                            G.SnapshotSchema.index(recv, 'pokezero.table_gate.snapshot.v1')
                        elif attr == '_asdict':
                            G.SnapshotSchema._asdict(recv)
                        elif attr == '_replace':
                            G.SnapshotSchema._replace(recv, omitted_leaves=())
                        elif attr == '__repr__':
                            G.SnapshotSchema.__repr__(recv)
                        elif attr == '__getnewargs__':
                            G.SnapshotSchema.__getnewargs__(recv)
                        elif attr == '__hash__':
                            G.SnapshotSchema.__hash__(recv)
                        elif attr == '__eq__valid':
                            G.SnapshotSchema.__eq__(recv, valid_v1)
                        elif attr == '__eq__self':
                            G.SnapshotSchema.__eq__(recv, recv)
                        elif attr == '__ne__valid':
                            G.SnapshotSchema.__ne__(recv, valid_v1)
                        elif attr == '__ne__self':
                            G.SnapshotSchema.__ne__(recv, recv)
        for slabel, sub in (('valid_fields', schema_sub_valid_fields), ('bad_fields', schema_sub_bad_fields)):
            for attr in ('name', 'omitted_leaves', 'count', 'index',
                         '_asdict', '_replace', '__repr__', '__getnewargs__', '__hash__',
                         'ne_fwd', 'ne_rev'):
                with self.subTest(rule='9b_inherited', record='SnapshotSchema', sub=slabel, attr=attr):
                    with self.assertRaises(G.Refused):
                        if attr in ('name', 'omitted_leaves'):
                            getattr(sub, attr)
                        elif attr == 'count':
                            sub.count(v1_omitted)
                        elif attr == 'index':
                            sub.index('pokezero.table_gate.snapshot.v1')
                        elif attr == '_asdict':
                            sub._asdict()
                        elif attr == '_replace':
                            sub._replace(omitted_leaves=())
                        elif attr == '__repr__':
                            repr(sub)
                        elif attr == '__getnewargs__':
                            sub.__getnewargs__()
                        elif attr == '__hash__':
                            hash(sub)
                        elif attr == 'ne_fwd':
                            _ = sub != valid_v1
                        elif attr == 'ne_rev':
                            _ = valid_v1 != sub

        self.assertEqual(sorted(n for n in dir(G.TrustedHistoricalFixture) if not n.startswith('_')),
                         ['count', 'fixture_sha256', 'index', 'schema_name'])
        for label, bad in malformed_fixtures:
            if type(bad) is G.TrustedHistoricalFixture:
                for attr in ('fixture_sha256', 'schema_name', 'count', 'index',
                             '_asdict', '_replace', '__repr__', '__getnewargs__', '__hash__',
                             '__eq__fwd', '__eq__rev', '__ne__fwd', '__ne__rev'):
                    with self.subTest(record='TrustedHistoricalFixture', fixture=label, attr=attr):
                        with self.assertRaises(G.Refused):
                            if attr in ('fixture_sha256', 'schema_name'):
                                getattr(bad, attr)
                            elif attr == 'count':
                                bad.count(canon_sha)
                            elif attr == 'index':
                                bad.index(tuple.__getitem__(bad, 0))
                            elif attr == '_asdict':
                                bad._asdict()
                            elif attr == '_replace':
                                bad._replace(schema_name='pokezero.table_gate.snapshot.v1')
                            elif attr == '__repr__':
                                repr(bad)
                            elif attr == '__getnewargs__':
                                bad.__getnewargs__()
                            elif attr == '__hash__':
                                hash(bad)
                            elif attr == '__eq__fwd':
                                _ = bad == valid_fix
                            elif attr == '__eq__rev':
                                _ = valid_fix == bad
                            elif attr == '__ne__fwd':
                                _ = bad != valid_fix
                            elif attr == '__ne__rev':
                                _ = valid_fix != bad
        fix_sub_valid_fields = tuple.__new__(_FixtureOverrideEq, (canon_sha, 'pokezero.table_gate.snapshot.v1'))
        fix_sub_bad_fields = tuple.__new__(_FixtureOverrideEq, ('Z' * 64, 'pokezero.table_gate.snapshot.v1'))
        for rlabel, recv in (
            ('none', None),
            ('plain_tuple', (canon_sha, 'pokezero.table_gate.snapshot.v1')),
            ('override_eq_sub_valid_fields', fix_sub_valid_fields),
            ('override_eq_sub_bad_fields', fix_sub_bad_fields),
        ):
            for attr in ('fixture_sha256', 'schema_name', 'count', 'index',
                         '_asdict', '_replace', '__repr__', '__getnewargs__', '__hash__',
                         '__eq__valid', '__eq__self', '__ne__valid', '__ne__self'):
                with self.subTest(rule='9b', record='TrustedHistoricalFixture', receiver=rlabel, attr=attr):
                    with self.assertRaises(G.Refused):
                        if attr in ('fixture_sha256', 'schema_name'):
                            getattr(G.TrustedHistoricalFixture, attr).fget(recv)
                        elif attr == 'count':
                            G.TrustedHistoricalFixture.count(recv, canon_sha)
                        elif attr == 'index':
                            G.TrustedHistoricalFixture.index(recv, canon_sha)
                        elif attr == '_asdict':
                            G.TrustedHistoricalFixture._asdict(recv)
                        elif attr == '_replace':
                            G.TrustedHistoricalFixture._replace(recv, schema_name='pokezero.table_gate.snapshot.v1')
                        elif attr == '__repr__':
                            G.TrustedHistoricalFixture.__repr__(recv)
                        elif attr == '__getnewargs__':
                            G.TrustedHistoricalFixture.__getnewargs__(recv)
                        elif attr == '__hash__':
                            G.TrustedHistoricalFixture.__hash__(recv)
                        elif attr == '__eq__valid':
                            G.TrustedHistoricalFixture.__eq__(recv, valid_fix)
                        elif attr == '__eq__self':
                            G.TrustedHistoricalFixture.__eq__(recv, recv)
                        elif attr == '__ne__valid':
                            G.TrustedHistoricalFixture.__ne__(recv, valid_fix)
                        elif attr == '__ne__self':
                            G.TrustedHistoricalFixture.__ne__(recv, recv)
        for slabel, sub in (('valid_fields', fix_sub_valid_fields), ('bad_fields', fix_sub_bad_fields)):
            for attr in ('fixture_sha256', 'schema_name', 'count', 'index',
                         '_asdict', '_replace', '__repr__', '__getnewargs__', '__hash__',
                         'ne_fwd', 'ne_rev'):
                with self.subTest(rule='9b_inherited', record='TrustedHistoricalFixture', sub=slabel, attr=attr):
                    with self.assertRaises(G.Refused):
                        if attr in ('fixture_sha256', 'schema_name'):
                            getattr(sub, attr)
                        elif attr == 'count':
                            sub.count(canon_sha)
                        elif attr == 'index':
                            sub.index(canon_sha)
                        elif attr == '_asdict':
                            sub._asdict()
                        elif attr == '_replace':
                            sub._replace(schema_name='pokezero.table_gate.snapshot.v1')
                        elif attr == '__repr__':
                            repr(sub)
                        elif attr == '__getnewargs__':
                            sub.__getnewargs__()
                        elif attr == '__hash__':
                            hash(sub)
                        elif attr == 'ne_fwd':
                            _ = sub != valid_fix
                        elif attr == 'ne_rev':
                            _ = valid_fix != sub

        # ------------------------------------------------------------------ Rule 7/8 explicit public callable table
        public_callable_table = {
            # Takers of AddedLeaf / SnapshotSchema / TrustedHistoricalFixture / registries / names / identities:
            'AddedLeaf': ('taker', ('constructor',)),
            'make_added_leaf': ('taker', ('constructor',)),
            'validate_added_leaf': ('taker', ('leaf',)),
            'validate_added_leaves': ('taker', ('leaf_registry',)),
            'get_added_leaf': ('taker', ('leaf_name',)),
            'SnapshotSchema': ('taker', ('constructor',)),
            'make_snapshot_schema': ('taker', ('constructor',)),
            'validate_snapshot_schema': ('taker', ('schema',)),
            'validate_snapshot_schemas': ('taker', ('schema_registry', 'leaf_registry')),
            'get_snapshot_schema': ('taker', ('schema_name',)),
            'TrustedHistoricalFixture': ('taker', ('constructor',)),
            'make_trusted_historical_fixture': ('taker', ('constructor',)),
            'validate_trusted_historical_fixture': ('taker', ('fixture',)),
            'validate_trusted_historical_fixtures': ('taker', ('fixture_registry', 'schema_registry', 'leaf_registry')),
            'get_trusted_historical_fixture': ('taker', ('fixture_name',)),
            'resolve_snapshot_schema': ('taker', ('identity', 'expected_schema_name')),
            # Non-takers:
            'Bundle': ('non_taker', 'table bundle container'),
            'CompileSpec': ('non_taker', 'XLA compiler options container'),
            'Encoded': ('non_taker', 'encoded decision rows container'),
            'Recording': ('non_taker', 'recorded game actions container'),
            'Report': ('non_taker', 'byte comparison report container'),
            'Snapshot': ('non_taker', 'host snapshot arrays container'),
            'discrete_digest': ('non_taker', 'digests an Encoded object'),
            'encode': ('non_taker', 'replays a Recording under a Bundle'),
            'encode_snapshot': ('non_taker', 'encodes a Snapshot under a Bundle'),
            'engine_programs': ('non_taker', 'returns compiled engine programs'),
            'load_encoded': ('non_taker', 'reads an Encoded npz'),
            'load_recording': ('non_taker', 'reads a Recording npz'),
            'load_snapshot': ('non_taker', 'reads a Snapshot npz; validates registries and trusted/expected schema internally'),
            'lowered_identity': ('non_taker', 'computes lowered StableHLO cache key'),
            'metadata_digest': ('non_taker', 'computes canonical SHA-256 digest of a world metadata dict'),
            'params_digest': ('non_taker', 'digests actor parameters'),
            'record': ('non_taker', 'records uniform-random games'),
            'recording_digest': ('non_taker', 'digests a Recording'),
            'refuse_historical_last_item': ('non_taker', 'refuses historical snapshots missing last_item without zero-history provenance'),
            'refuse_last_item_fill': ('non_taker', 'refuses saving or replaying snapshots carrying a filled state.last_item'),
            'refuse_missing_i2_nature': ('non_taker', 'refuses snapshots holding I2 berries without a known nature on every member'),
            'save_encoded': ('non_taker', 'writes an Encoded npz'),
            'save_recording': ('non_taker', 'writes a Recording npz'),
            'save_snapshot': ('non_taker', 'writes a Snapshot npz; validates schema internally'),
            'snapshot': ('non_taker', 'extracts chosen steps from a Recording'),
            'snapshot_digest': ('non_taker', 'digests a Snapshot; validates ADDED_LEAVES internally'),
            'stop_at_cache_key': ('non_taker', 'intercepts JAX compile cache key'),
            'validate': ('non_taker', 'validates an Encoded against a comparison profile'),
        }
        discovered = sorted(
            name for name, obj in vars(G).items()
            if not name.startswith('_') and callable(obj) and getattr(obj, '__module__', None) == G.__name__
        )
        self.assertEqual(discovered, sorted(public_callable_table),
                         'Every public callable in gpu_engine.table_gate must be explicitly classified')

        for name, (kind, roles) in public_callable_table.items():
            if kind != 'taker':
                continue
            fn = getattr(G, name)
            for role in roles:
                if role == 'leaf':
                    for label, bad in malformed_leaves:
                        with self.subTest(callable=name, role=role, case=label):
                            with self.assertRaises(G.Refused):
                                fn(bad)
                elif role == 'leaf_registry':
                    for label, bad in malformed_leaf_registries:
                        with self.subTest(callable=name, role=role, case=label):
                            with self.assertRaises(G.Refused):
                                if name == 'validate_snapshot_schemas':
                                    fn(G.SNAPSHOT_SCHEMAS, bad)
                                elif name == 'validate_trusted_historical_fixtures':
                                    fn(G.TRUSTED_HISTORICAL_FIXTURES, G.SNAPSHOT_SCHEMAS, bad)
                                else:
                                    fn(bad)
                elif role == 'leaf_name':
                    for label, bad in malformed_leaf_names:
                        with self.subTest(callable=name, role=role, case=label):
                            with self.assertRaises(G.Refused):
                                fn(bad)
                elif role == 'schema':
                    for label, bad in malformed_schemas:
                        with self.subTest(callable=name, role=role, case=label):
                            with self.assertRaises(G.Refused):
                                fn(bad)
                elif role == 'schema_registry':
                    for label, bad in malformed_schema_registries:
                        with self.subTest(callable=name, role=role, case=label):
                            with self.assertRaises(G.Refused):
                                if name == 'validate_trusted_historical_fixtures':
                                    fn(G.TRUSTED_HISTORICAL_FIXTURES, bad, G.ADDED_LEAVES)
                                else:
                                    fn(bad)
                elif role == 'schema_name':
                    for label, bad in malformed_schema_names:
                        with self.subTest(callable=name, role=role, case=label):
                            with self.assertRaises(G.Refused):
                                fn(bad)
                elif role == 'fixture':
                    for label, bad in malformed_fixtures:
                        with self.subTest(callable=name, role=role, case=label):
                            with self.assertRaises(G.Refused):
                                fn(bad)
                elif role == 'fixture_registry':
                    for label, bad in malformed_fixture_registries:
                        with self.subTest(callable=name, role=role, case=label):
                            with self.assertRaises(G.Refused):
                                fn(bad)
                elif role == 'fixture_name':
                    for label, bad in malformed_fixture_names:
                        with self.subTest(callable=name, role=role, case=label):
                            with self.assertRaises(G.Refused):
                                fn(bad)
                elif role == 'identity':
                    for label, bad in malformed_identities:
                        with self.subTest(callable=name, role=role, case=label):
                            with self.assertRaises(G.Refused):
                                fn(bad)
                elif role == 'expected_schema_name':
                    for label, bad in malformed_schema_names:
                        with self.subTest(callable=name, role=role, case=label):
                            with self.assertRaises(G.Refused):
                                fn({'snapshot_schema': 'pokezero.table_gate.snapshot.v3'}, expected_schema=bad)
                            with self.assertRaises(G.Refused):
                                fn({'snapshot_schema': 'pokezero.table_gate.snapshot.v12'}, expected_schema=bad)
                            with self.assertRaises(G.Refused):
                                fn({'snapshot_schema': V17}, expected_schema=bad)
                elif role == 'constructor':
                    if name in ('AddedLeaf', 'make_added_leaf'):
                        for label, bad in malformed_leaves:
                            if type(bad) is G.AddedLeaf and len(bad) == 4:
                                with self.subTest(callable=name, role=role, case=label):
                                    with self.assertRaises(G.Refused):
                                        fn(*tuple.__iter__(bad))
                    elif name in ('SnapshotSchema', 'make_snapshot_schema'):
                        for label, bad in malformed_schemas:
                            if type(bad) is G.SnapshotSchema and len(bad) == 2:
                                with self.subTest(callable=name, role=role, case=label):
                                    with self.assertRaises(G.Refused):
                                        fn(*tuple.__iter__(bad))
                    elif name in ('TrustedHistoricalFixture', 'make_trusted_historical_fixture'):
                        for label, bad in malformed_fixtures:
                            if type(bad) is G.TrustedHistoricalFixture and len(bad) == 2:
                                with self.subTest(callable=name, role=role, case=label):
                                    with self.assertRaises(G.Refused):
                                        fn(*tuple.__iter__(bad))
                    else:
                        self.fail(f'unhandled constructor {name}')
                else:
                    self.fail(f'unhandled role {role}')


if __name__ == '__main__':
    unittest.main()
