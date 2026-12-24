"""Prospective saved gameplay -> original Native owning stream comparison.

No engine/model is replayed. One original Native battle per declared root is
advanced once along captured semantic actions. The existing fidelity bridge
couples the SAME literal chance operands; unmapped roles remain UNKNOWN.
Only a continuous prefix of measured pre/post represented-state agreement is
eligible for stream/column equality; physics divergence is never a stream bug.
Artifacts are streamed/spooled next to the explicit (normally remote) output.
"""
from collections import Counter
from dataclasses import replace
import hashlib
from itertools import chain
import json
from pathlib import Path
import tempfile
import time

import numpy as np

from . import engine_gameplay_trace as trace
from . import finite_stream_comparison as original, owning_python_reference, fidelity, public_wire, v4_encoder
from . import party_order
from .finite_law import DELAYED_ACCURACY_BOUND
from .future_attack import DURATION as FUTURE_DURATION
from .future_state import SHAPES, TRANSFORM_FIELDS
from .held_extra import HELD_EXTRA_BOUNDS, NO_QUICK_CLAW_ROLL, QUICK_CLAW_BOUND
from .multihit import MULTIHIT_BOUNDS
from .callers import CALLER_PICK_BOUND
from .caller_wire import METRONOME_BOUND
from .state import BattleState, TRUANT
from pokezero.replay_rules import engine_rules
from pokezero.showdown import showdown_choice_for_action

SCHEMA = 'pokezero.B4-conditional-gameplay-stream-comparison.v1'
MAX_RECORD_BYTES = 16*1024**2
# Every accepted saved-state schema is an explicit committed field list, never derived from the current BattleState
# (a new engine leaf must not silently change which saved packets decode). Newest first.
PRE_TRANSFORM_FIELDS = frozenset((
    'species', 'level', 'hidden_power_type', 'hidden_power_power', 'happiness', 'gender', 'types', 'base_types', 'stats',
    'hp', 'max_hp', 'status', 'status_counter', 'sleep_skipped', 'rest_origin', 'moves', 'pp', 'disabled', 'choice_move',
    'last_move', 'last_action_kind', 'last_action_index', 'encore_move', 'encore_counter', 'charge_move', 'charge_counter',
    'item', 'ability', 'base_ability', 'boosts', 'volatile', 'confusion_counter', 'protect_counter', 'substitute_hp',
    'active', 'entry_pending', 'active_turns', 'trapped', 'trap_source', 'forced_switch', 'baton_pass', 'queued_actor',
    'queued_actions', 'queued_stall', 'pending_residual', 'residual_draws', 'phazing_draws', 'secondary_draws',
    'sleep_talk_draws', 'replacement_count', 'spikes', 'wish_counter', 'wish_amount', 'weather', 'weather_counter', 'turn',
    'keys', 'done', 'winner', 'truant_loaf', 'item_knocked', 'effect_draws', 'recharge_counter', 'perish_counter',
    'yawn_counter', 'partial_trap_counter', 'partial_trap_source'))
# + Transform's leaves (no saved Shed Skin cure bank yet)
PRE_CURE_FIELDS = PRE_TRANSFORM_FIELDS | frozenset((
    'transformed', 'transform_species', 'transform_stats', 'transform_moves', 'transform_pp', 'transform_hidden_power'))
# + the saved Shed Skin cure bank: the complete layout before PR 2's Gen 3 Spikes-KO switch-queue suspension leaves
PRE_SUSPENSION_FIELDS = PRE_CURE_FIELDS | frozenset(('shed_skin_draws',))
PRE_SWITCH_QUEUE_FIELDS = PRE_SUSPENSION_FIELDS   # backward-compatible alias
# + Gen 3 Spikes-KO switch-queue suspension leaves (PR 2) and infatuation's recorded source (PR 3): the complete layout
# before Gen 3 batch W04's side-condition counters. PR 2's layout without the source was never released or retained, so
# it is not an accepted schema: storage from PR 3 on always carries attract_source, and only the stamped layouts before
# it decode with it neutral (-1).
SUSPENSION_QUEUE_FIELDS = ('queued_switch_target', 'queued_run_switch')
ATTRACT_SOURCE_FIELDS = ('attract_source',)
PRE_SIDE_CONDITION_FIELDS = PRE_SUSPENSION_FIELDS | frozenset(SUSPENSION_QUEUE_FIELDS) | frozenset(ATTRACT_SOURCE_FIELDS)
# + Gen 3 batch W04's four [B,2] int32 side-condition counters (M05.R5), all four or none: the current layout. Every
# layout above predates them, so each decodes with all four zero (no condition up); a layout carrying only some of them,
# or the current layout with one missing, is not an accepted schema and refuses.
SIDE_CONDITION_FIELDS = ('reflect_counter', 'light_screen_counter', 'safeguard_counter', 'mist_counter')
# The complete W04 layout: the current layout before Gen 3 batch W03b's saved random_power copy.
PRE_RANDOM_POWER_FIELDS = PRE_SIDE_CONDITION_FIELDS | frozenset(SIDE_CONDITION_FIELDS)
# + Gen 3 batch W03b's one saved suspended-turn copy of ChanceInputs.random_power (X10; [B,2] int32, [0, 30300), zero
# when the turn is not suspended). Every layout above predates it and decodes with it zero, which is exact: no engine
# before W03b dispatched Psywave (its only reader), so no saved turn could queue one. The leaf on any older layout is
# not an accepted schema and refuses.
RANDOM_POWER_FIELDS = ('random_power_draws',)
# The complete W03b layout: the current layout before Gen 3 batch W13's saved residual_ties copy.
PRE_RESIDUAL_TIES_FIELDS = PRE_RANDOM_POWER_FIELDS | frozenset(RANDOM_POWER_FIELDS)
# + Gen 3 batch W13's one saved suspended-turn copy of ChanceInputs.residual_ties ([B,8] int32, each column in [0, 2),
# zero when the turn is not suspended; state.residual_tie_draws). Every layout above predates it and decodes with all
# eight columns zero, which is exact: no engine before W13 admitted Ingrain, Nightmare or Ghost Curse (the copy's only
# readers: transition.py's residual tie concat reads columns 0-2) and NIGHTMARE / CURSED did not exist. The leaf on any
# older layout is not accepted and refuses.
RESIDUAL_TIES_FIELDS = ('residual_tie_draws',)
# The complete W13 layout (83 fields): the current layout before Gen 3 batch W05's saved multihit copy.
PRE_MULTIHIT_FIELDS = PRE_RESIDUAL_TIES_FIELDS | frozenset(RESIDUAL_TIES_FIELDS)
# + Gen 3 batch W05's one saved suspended-turn copy of ChanceInputs.multihit (M01.R5; [B,2,20] int32, column c in
# [0, multihit.MULTIHIT_BOUNDS[c]), zero when the turn is not suspended; state.multihit_draws; generation identifier
MULTIHIT_FIELDS = ('multihit_draws',)
# The complete W05 layout (84 fields): the current layout before Gen 3 batch W08's delayed-attack leaves.
PRE_FUTURE_ATTACK_FIELDS = PRE_MULTIHIT_FIELDS | frozenset(MULTIHIT_FIELDS)
# + Gen 3 batch W08's four futuremove slot leaves and its one saved suspended-turn copy of ChanceInputs.delayed_accuracy
# (each [B,2] int32), all five or none (WIRE-RULINGS M07.R9). Every layout above predates them and decodes with both slots
# empty (counter / move / damage 0, source -1) and the copy zero, which is exact: no engine before W08 admitted Future
# Sight or Doom Desire, the slot's only writers, so no saved turn had a slot or an impact to roll. A layout carrying only
# some of the five is not an accepted schema and refuses.
FUTURE_SLOT_FIELDS = ('future_counter', 'future_move', 'future_damage', 'future_source')
DELAYED_ACCURACY_FIELDS = ('delayed_accuracy_draws',)
FUTURE_ATTACK_FIELDS = FUTURE_SLOT_FIELDS + DELAYED_ACCURACY_FIELDS
# The complete W08 layout (89 fields): the current layout before Gen 3 batch W12's active_move_actions.
PRE_ACTIVE_MOVE_ACTIONS_FIELDS = PRE_FUTURE_ATTACK_FIELDS | frozenset(FUTURE_ATTACK_FIELDS)
# + Gen 3 batch W12's active_move_actions ([B,2] int32, the active's runMove count this stint; WIRE-RULINGS M11b.R4): the
# complete W12 layout (90 fields). Every layout above predates it and decodes with it zero. LIMIT of that default: the true
# count of an older mid-stint active is not in its packet, and zero is what a first move action reads. It changed nothing
# in the saved engine, because Fake Out is the count's only reader and no engine before W12 admitted it; a restored packet
# whose active nevertheless knows Fake Out has no provenance for the count, so restore_state's caller must not present one
# (an older table refuses the move before a state exists).
ACTIVE_MOVE_ACTIONS_FIELDS = ('active_move_actions',)
# The complete W12 / Wave 3 layout (90 fields): the current layout before Gen 3 batch W16's Stockpile layers.
PRE_STOCKPILE_FIELDS = PRE_ACTIVE_MOVE_ACTIONS_FIELDS | frozenset(ACTIVE_MOVE_ACTIONS_FIELDS)
# + Gen 3 batch W16's per-mon Stockpile layers (M09d; [B,2,6] int32, each in [0, 3]; state.stockpile_layers): the
# complete Wave 4 layout (91 fields; generation identifier `stockpile_layers`). Every layout above predates it and decodes
# with every layer zero, which is exact: no engine before W16 dispatched Stockpile (the only writer), so no saved mon had
# a layer.
STOCKPILE_FIELDS = ('stockpile_layers',)
STOCKPILE_MAX_LAYERS = 3   # stockpile.MAX_LAYERS, restated without importing JAX
# The complete Wave 4 layout (91 fields): the current layout before Gen 3 batch W06's ten M03 lock leaves.
PRE_LOCK_FIELDS = PRE_STOCKPILE_FIELDS | frozenset(STOCKPILE_FIELDS)
# + Gen 3 batch W06's (WIRE-RULINGS M03) ten lock leaves, all ten or none, in state.py's order: the complete Wave 5
# layout (101 fields). Every layout above predates them and decodes neutral (every leaf 0 except bide_source -1): exact,
# because no engine before W06 had a lock volatile, a Bide or an insertion stamp. The one place the zero stamps are NOT
# exact is a mon with BOTH a live charge_move and a live recharge_counter (two getLockedMove answerers whose insertion
# order was never recorded): historical_lock_order refuses that state by name. A layout carrying only some of the leaves,
# or the leaves on an older layout (without Wave 3-4 leaves included), is not an accepted schema and refuses.
LOCK_FIELDS = ('locked_move', 'locked_counter', 'locked_aux', 'bide_damage', 'bide_source', 'locked_stamp', 'lock_clock',
               'charge_stamp', 'recharge_stamp', 'lock_fatigue_draws')
LOCK_SHAPES = {**{name: (2, 6, 5) for name in ('locked_move', 'locked_counter', 'locked_aux', 'locked_stamp')},
               **{name: (2, 6) for name in ('bide_damage', 'bide_source', 'lock_clock', 'charge_stamp', 'recharge_stamp')},
               'lock_fatigue_draws': (2,)}
LOCK_NEUTRAL = {'bide_source': -1}   # every other lock leaf is neutral at 0
LOCK_FATIGUE_BOUND = 4               # transition.LOCK_FATIGUE_BOUND, restated
# The complete Wave 5 layout (101 fields): the current layout before Gen 3 batch W19's two leaves.
PRE_ITEM_PICK_FIELDS = PRE_LOCK_FIELDS | frozenset(LOCK_FIELDS)
# + Gen 3 batch W19 (wave 6; WIRE-RULINGS "W19: I2"): the immutable constructor `nature` ([B,2,6] int32, nature
# vocabulary id) and the one saved suspended-turn copy of ChanceInputs.item_pick ([B,2] int32, [0, 60), zero when the turn
# is not suspended): the complete Wave 6 layout (103 fields). The two arrive together (one batch, one generation): a layout
# carrying only one of them is not accepted and refuses. Every layout above predates both and decodes with both zero,
# which is exact only while the root holds no I2 berry (no earlier engine ate one, so no saved turn could need either).
# With the engine's item table (decode_state(..., i2_table=...)) a historical root holding an I2 berry REFUSES by name
# (HISTORICAL_I2_NATURE_UNAVAILABLE): its nature was never stored, and no neutral nature is invented. A root that stores
# `nature` (the complete W19 and W10 layouts and the current one) and holds one refuses under the same name unless every
# member's stored nature is a known id (refuse_unverified_i2_nature).
ITEM_PICK_FIELDS = ('nature', 'item_pick_draws')
ITEM_PICK_BOUND = 60   # transition.ITEM_PICK_BOUND
# The complete Wave 6 / W19 layout (103 fields): the layout before Gen 3 batch W10's restriction leaves.
PRE_RESTRICTION_FIELDS = PRE_ITEM_PICK_FIELDS | frozenset(ITEM_PICK_FIELDS)
# + Gen 3 batch W10's three [B,2,6] int32 restriction leaves (WIRE-RULINGS M08, P11; state.py taunt_counter,
# disable_counter, disable_move), all three or none. Every layout above predates them and decodes with all three zero,
# which is exact for an engine-produced root: no engine before W10 admitted Taunt or Disable (the leaves' only writers),
# and torment / imprison / grudge (bits 20-22) did not exist. Where a real value would be needed it REFUSES instead: an
# older root carrying any disabled slot (P11: the recorded id cannot be reconstructed from slots) or any of bits 20-22
# (restored_restrictions below).
RESTRICTION_FIELDS = ('taunt_counter', 'disable_counter', 'disable_move')
RESTRICTION_BITS = (1 << 20) | (1 << 21) | (1 << 22)   # TORMENT, IMPRISON, GRUDGE (restrictions.py; restated jax-free)
# The complete W10 layout (106 fields): the layout before Gen 3 batch W11's Lock-On leaves. Its restriction leaves are real
# values, so it decodes them as they are (a live Disable, Taunt or bits 20-22 are legal there).
PRE_LOCK_ON_FIELDS = PRE_RESTRICTION_FIELDS | frozenset(RESTRICTION_FIELDS)
# + Gen 3 batch W11's two [B,2,6] int32 Lock-On / Mind Reader leaves (M09a, X8; state.lock_on_counter 0..2 and
# state.lock_on_target, -1 none), both or none: the complete Wave 7 / W11 layout (108 fields). Every layout above predates
# them and decodes with the empty pair (0, -1), which is exact: no engine before W11 admitted Lock-On or Mind Reader, so
# none held a lock. A historical volatile carrying the LOCK_ON bit (8192) would need a real counter and target and refuses
# by name. The Lock-On leaves without W10's (or on any older layout) are not an accepted schema and refuse.
LOCK_ON_FIELDS = ('lock_on_counter', 'lock_on_target')
LOCK_ON_BIT = 1 << 13   # markers.LOCK_ON
# The complete Wave 7 / W11 layout (108 fields): the layout before Gen 3 batch W17's three leaves.
PRE_PARTY_ORDER_FIELDS = PRE_LOCK_ON_FIELDS | frozenset(LOCK_ON_FIELDS)
# + Gen 3 batch W17's three leaves, all or none: Fury Cutter's multiplier and turn count ([B,2,6] int32, M11d.R4) and the
# current party order (gate G1; [B,2,6] int32, gpu_engine/party_order.py): the current layout (111 fields; generation
# identifier `party_order`). Fury Cutter's leaves are zero in every older layout, which is exact: no earlier engine admitted
# the move, their only writer. The party order has NO neutral value. An older layout does not record it, and nothing in
# the packet proves it: active 0, the turn, HP, status or a uniform roster do not (lead A, then B, C and A again is
# [0,2,1,3,4,5] with active 0). It decodes only from a COMPLETE installation history the caller supplies (host_replay;
# two empty histories only where the caller has proved a fresh constructor), else PARTY_ORDER_HISTORY_UNAVAILABLE.
FURY_CUTTER_FIELDS = ('fury_cutter_mult', 'fury_cutter_turns')
PARTY_ORDER_FIELDS = ('party_order',)
W17_FIELDS = FURY_CUTTER_FIELDS + PARTY_ORDER_FIELDS
FURY_CUTTER_SHAPE = PARTY_ORDER_SHAPE = (2, party_order.PARTY_SIZE)
FRESH_CONSTRUCTION = ((), ())   # both sides' installation histories at a proven initial constructor boundary
# The complete W17 layout (111 fields): the layout before Gen 3 batch W21's two I4 leaves.
PRE_HELD_EXTRA_FIELDS = PRE_PARTY_ORDER_FIELDS | frozenset(W17_FIELDS)
# + Gen 3 batch W21's battle-wide Quick Claw draw (P8; [B] int32 in [-1, 5), -1 = no roll) and its saved suspended-turn
# copy of ChanceInputs.held_extra (P9; [B,2,15] int32, column c in [0, held_extra.HELD_EXTRA_BOUNDS[c]), zero when the
# turn is not suspended), both or none: the current layout (113 fields). Every layout above predates them and decodes with
# -1 and zeros, which is exact: no engine before W21 read either (the seven I4 items were refused). A layout carrying one
# of them, or either on an older layout, is not accepted and refuses.
HELD_EXTRA_FIELDS = ('quick_claw_draw', 'held_extra_draws')
# The complete W21 layout (113 fields): the current layout before Gen 3 batch W18's saved crit_third copy.
PRE_CRIT_THIRD_FIELDS = PRE_HELD_EXTRA_FIELDS | frozenset(HELD_EXTRA_FIELDS)
# + Gen 3 batch W18's one saved suspended-turn copy of ChanceInputs.crit_third (G8 binding text; [B,2,6] int32, each cell
# in [0, 3), zero when the turn is not suspended; state.crit_third_draws): the Wave 9 layout (114 fields). Every layout
# above predates it and decodes with it zero, which is exact: its only reader is a crit at ratio 4, which no admitted pool
# before W18 could reach (B00:stick and B00:trick refused the only path; Focus Energy, Scope Lens and Lucky Punch were
# unadmitted, and the FOCUS_ENERGY bit 9 was never set, so a historical root carrying it refuses: no_crit_third). A layout
# carrying the leaf must be exactly the current one; the leaf on any older layout is not accepted and refuses.
CRIT_THIRD_FIELDS = ('crit_third_draws',)
# The complete Wave 9 / W18 layout (114 fields): the layout before Gen 3 batch W24's persistent last_item.
PRE_LAST_ITEM_FIELDS = PRE_CRIT_THIRD_FIELDS | frozenset(CRIT_THIRD_FIELDS)
# + Gen 3 batch W24 (WIRE-RULINGS M10.R1-R3): the PERSISTENT per-position lastItem ([B,2] int32, item vocabulary id,
# 0 = none), written at every real eat / use site and read by Recycle. Every layout above predates it. Unlike the saved
# chance copies, zero is NOT exact for them in general: every engine since Lum / White Herb ate or used items, and "no
# consumable item held now" is no evidence that none was eaten. So an older layout decodes ONLY where provenance
# establishes zero history (historical_last_item): a genuinely fresh initialisation (every row at turn 0 before any entry,
# or a never-started template), or demonstrably inactive history (the supplied engine item table's vocabulary names no
# item any handler eats or uses, items.ItemTable.consumed). Otherwise it REFUSES by name
# (HISTORICAL_LAST_ITEM_UNAVAILABLE); no zero history is invented.
LAST_ITEM_FIELDS = ('last_item',)
# The complete Wave 10 / W24 layout (115 fields): the layout before Gen 3 batch W26's copy/conversion leaves.
PRE_COPY_FIELDS = PRE_LAST_ITEM_FIELDS | frozenset(LAST_ITEM_FIELDS)
# + Gen 3 batch W26 (M13), all five or none: mimic_restore [2,6,4] int8 (-1 = no Mimic overwrite), pp_ups [2,6,4] int8
# (constructor PP Ups, 0 or 3), last_used_move [2,6] int32 / last_used_type [2,6] int8 (lastMoveUsed, Conversion 2's
# reader) and conversion_type_draws [2] int32 (the saved suspended-turn copy of ChanceInputs.conversion_type): the current
# layout (120 fields). Every layout above predates them and decodes with no_copy_leaves (see there); a layout carrying only
# some of them, or any of them on an older layout, refuses.
COPY_FIELDS = ('mimic_restore', 'pp_ups', 'last_used_move', 'last_used_type', 'conversion_type_draws')
COPY_FIELD_SPECS = (('mimic_restore', 'int8', (2, 6, 4)), ('pp_ups', 'int8', (2, 6, 4)),
                    ('last_used_move', 'int32', (2, 6)), ('last_used_type', 'int8', (2, 6)),
                    ('conversion_type_draws', 'int32', (2,)))
# The complete Wave 11 / W26 layout (120 fields): the layout before Gen 3 batch W27's saved bounce_accuracy copy.
PRE_BOUNCE_ACCURACY_FIELDS = PRE_COPY_FIELDS | frozenset(COPY_FIELDS)
# + Gen 3 batch W27 (M15.R6 / G9): the saved suspended-turn copy of ChanceInputs.bounce_accuracy ([2] int32, indexed by
# the Magic Coat holder): the complete Wave 12 / W27 layout (121 fields). Every layout above predates it and decodes with
# no_bounce_accuracy() (zero: no earlier engine dispatched Magic Coat, the copy's only reader).
BOUNCE_ACCURACY_FIELDS = ('bounce_accuracy_draws',)
# The complete Wave 12 / W27 layout (121 fields): the layout before Gen 3 batch W25's six caller leaves.
PRE_CALLER_FIELDS = PRE_BOUNCE_ACCURACY_FIELDS | frozenset(BOUNCE_ACCURACY_FIELDS)
# + Gen 3 batch W25 (P14, M12.R7/R8): Mirror Move's attackedBy record ([B,2,6] int32 each; moves 0, sources -1 when empty)
# and the saved suspended-turn copies of ChanceInputs.caller_pick and metronome ([B,2] int32), all six or none: the
# current layout (127 fields). Every layout above predates them and decodes with the record empty and both copies zero. The
# copies are exact: no engine before W25 dispatched a caller. The record is a decode neutral, not that battle's history:
# only Mirror Move reads it, and no engine before W25 admitted a pool that holds it.
ATTACK_RECORD_FIELDS = ('last_attacked_move', 'last_attacker', 'prev_attacked_move', 'prev_attacker')
CALLER_STREAM_FIELDS = ('caller_pick_draws', 'metronome_draws')
CALLER_FIELDS = ATTACK_RECORD_FIELDS + CALLER_STREAM_FIELDS
STATE_FIELDS = PRE_CALLER_FIELDS | frozenset(CALLER_FIELDS)
STATE_SCHEMAS = (STATE_FIELDS, PRE_CALLER_FIELDS, PRE_BOUNCE_ACCURACY_FIELDS, PRE_COPY_FIELDS, PRE_LAST_ITEM_FIELDS,
                 PRE_CRIT_THIRD_FIELDS, PRE_HELD_EXTRA_FIELDS, PRE_PARTY_ORDER_FIELDS, PRE_LOCK_ON_FIELDS,
                 PRE_RESTRICTION_FIELDS, PRE_ITEM_PICK_FIELDS, PRE_LOCK_FIELDS, PRE_STOCKPILE_FIELDS,
                 PRE_ACTIVE_MOVE_ACTIONS_FIELDS, PRE_FUTURE_ATTACK_FIELDS, PRE_MULTIHIT_FIELDS,
                 PRE_RESIDUAL_TIES_FIELDS, PRE_RANDOM_POWER_FIELDS, PRE_SIDE_CONDITION_FIELDS,
                 PRE_SUSPENSION_FIELDS, PRE_CURE_FIELDS, PRE_TRANSFORM_FIELDS)
CALLER_STREAM_BOUNDS = dict(zip(CALLER_STREAM_FIELDS, (CALLER_PICK_BOUND, METRONOME_BOUND)))
HISTORICAL_I2_NATURE_UNAVAILABLE = 'HISTORICAL_I2_NATURE_UNAVAILABLE'
HISTORICAL_LAST_ITEM_UNAVAILABLE = 'HISTORICAL_LAST_ITEM_UNAVAILABLE'
MULTIHIT_SHAPE = (2, 20)   # per lane: [seat, column], the frozen W05 layout of multihit_draws
HELD_EXTRA_SHAPE = (2, 15)   # per lane: [seat, column], the frozen W21 layout of held_extra_draws
assert len(HELD_EXTRA_BOUNDS) == HELD_EXTRA_SHAPE[1]
CRIT_THIRD_SHAPE = (2, 6)   # per lane: [seat, hit-1], the frozen W18 layout of crit_third_draws
CRIT_THIRD_BOUND = 3
assert set(TRANSFORM_FIELDS) == PRE_CURE_FIELDS - PRE_TRANSFORM_FIELDS
assert len(MULTIHIT_BOUNDS) == MULTIHIT_SHAPE[1]
assert set(LOCK_FIELDS) == set(LOCK_SHAPES) and len(LOCK_FIELDS) == 10


def missing_saved_cure(fields):
    """A layout from before the saved Shed Skin bank: its suspended turns lack saved chance operands."""
    return 'shed_skin_draws' not in fields


def integral_cells(value):
    """Every cell of a saved value is an integer itself: a nested list / tuple of Python ints (a bool or float cell is
    not one), or an array / scalar of integer dtype. numpy would otherwise coerce a list mixing true / false with ints
    into an integer array."""
    if type(value) in (list, tuple):
        return all(integral_cells(item) for item in value)
    kind = getattr(getattr(value, 'dtype', None), 'kind', None)
    if kind is not None:
        return kind in 'iu'
    return type(value) is int


def multihit_bank(value, batch=1):
    """Gen 3 batch W05's saved multihit copy, validated on its own (never against a supplied layout): exactly
    (batch, 2, 20), integral cells (no bool, no float), column c in [0, MULTIHIT_BOUNDS[c]). Returns it as int32."""
    if not integral_cells(value):
        raise ValueError('actual state shape/type changed: multihit_draws')
    try:
        bank = np.asarray(value)
    except ValueError:
        raise ValueError('actual state shape/type changed: multihit_draws') from None
    if bank.shape != (batch, *MULTIHIT_SHAPE) or bank.dtype.kind not in 'iu':
        raise ValueError('actual state shape/type changed: multihit_draws')
    if np.any(bank < 0) or np.any(bank >= np.asarray(MULTIHIT_BOUNDS)):
        raise ValueError('state integer outside its saved column bounds: multihit_draws')
    return bank.astype(np.int32)


def wave3_leaf(name, value, batch=1):
    """One saved Gen 3 wave-3 leaf (W08's five or W12's count), validated on its own (never against a supplied layout):
    exactly (batch, 2), integral cells (no bool, no float), inside the leaf's own range. Returns it as int32."""
    if not integral_cells(value):
        raise ValueError('actual state shape/type changed: '+name)
    try:
        leaf = np.asarray(value)
    except ValueError:
        raise ValueError('actual state shape/type changed: '+name) from None
    if leaf.shape != (batch, 2) or leaf.dtype.kind not in 'iu':
        raise ValueError('actual state shape/type changed: '+name)
    low, high = {'future_counter': (0, FUTURE_DURATION), 'future_source': (-1, 5),
                 'delayed_accuracy_draws': (0, DELAYED_ACCURACY_BOUND - 1)}.get(name, (0, np.iinfo(np.int32).max))
    if np.any(leaf < low) or np.any(leaf > high):
        raise ValueError('state integer outside its saved bounds: '+name)
    return leaf.astype(np.int32)


def check_future_slots(values):
    """W08's slot leaves agree with each other: an empty slot (counter 0) is exactly its defaults, a pending one names
    its move and its source party slot. A contradiction refuses; it is never repaired."""
    counter, move, damage, source = (np.asarray(values[name]) for name in FUTURE_SLOT_FIELDS)
    empty = counter == 0
    if np.any(empty & ((move != 0) | (damage != 0) | (source != -1))) or np.any(~empty & ((move == 0) | (source < 0))):
        raise ValueError('contradictory saved delayed-attack slot')


def party_order_rows(orders, active, species, batch=1):
    """Gen 3 batch W17's saved party order, validated on its own (never against a supplied layout): exactly (batch, 2, 6)
    integral cells, each side a valid current order for its active and roster (party_order.host_valid). A poisoned,
    malformed or active-mismatched row refuses INVALID_PARTY_ORDER: it is never repaired and never decodes as an older
    layout. The one exception is an unpopulated scaffold (no member on either side), which is not a battle and holds
    exactly the identity order with active 0. Returns int32."""
    if not integral_cells(orders):
        raise party_order.PartyOrderError(party_order.INVALID, 'the stored order is not integral')
    try:
        rows = np.asarray(orders)
    except ValueError:
        raise party_order.PartyOrderError(party_order.INVALID, 'the stored order is ragged') from None
    if rows.shape != (batch, *PARTY_ORDER_SHAPE) or rows.dtype.kind not in 'iu':
        raise party_order.PartyOrderError(party_order.INVALID, f'stored order shape {rows.shape}')
    active, species = np.asarray(active), np.asarray(species)
    for b in range(batch):
        if (not species[b].any() and not active[b].any()
                and (rows[b] == np.arange(party_order.PARTY_SIZE)).all()):
            continue
        party_order.require_host(rows[b].tolist(), active[b].tolist(), species[b].tolist())
    return rows.astype(np.int32)


def held_extra_leaf(name, value, batch=1):
    """Gen 3 batch W21's two leaves, validated on their own exactly like multihit_bank: quick_claw_draw is (batch,) in
    [-1, 5), held_extra_draws is (batch, 2, 15) with column c in [0, HELD_EXTRA_BOUNDS[c]); integral cells only."""
    if name not in HELD_EXTRA_FIELDS:
        raise ValueError('not a W21 state leaf: ' + str(name))
    shape, low, high = (((batch,), NO_QUICK_CLAW_ROLL, QUICK_CLAW_BOUND) if name == 'quick_claw_draw'
                        else ((batch, *HELD_EXTRA_SHAPE), 0, np.asarray(HELD_EXTRA_BOUNDS)))
    if not integral_cells(value):
        raise ValueError('actual state shape/type changed: ' + name)
    try:
        leaf = np.asarray(value)
    except ValueError:
        raise ValueError('actual state shape/type changed: ' + name) from None
    if leaf.shape != shape or leaf.dtype.kind not in 'iu':
        raise ValueError('actual state shape/type changed: ' + name)
    if np.any(leaf < low) or np.any(leaf >= high):
        raise ValueError('state integer outside its saved column bounds: ' + name)
    return leaf.astype(np.int32)


def crit_third_bank(value, batch=1):
    """Gen 3 batch W18's saved crit_third copy, validated on its own like multihit_bank: exactly (batch, 2, 6), integral
    cells (no bool, no float), every cell in [0, 3). Returns it as int32."""
    if not integral_cells(value):
        raise ValueError('actual state shape/type changed: crit_third_draws')
    try:
        bank = np.asarray(value)
    except ValueError:
        raise ValueError('actual state shape/type changed: crit_third_draws') from None
    if bank.shape != (batch, *CRIT_THIRD_SHAPE) or bank.dtype.kind not in 'iu':
        raise ValueError('actual state shape/type changed: crit_third_draws')
    if np.any(bank < 0) or np.any(bank >= CRIT_THIRD_BOUND):
        raise ValueError('state integer outside its saved column bounds: crit_third_draws')
    return bank.astype(np.int32)
class ChanceControl:
    """Existing reviewed fidelity bridge/hooks, no new mechanics interception."""
    def __init__(self, folder, config, *, first_chance=None):
        self.folder=folder; folder.mkdir()
        launcher=folder/'bridge.mjs'
        launcher.write_text('await import('+json.dumps(Path(__file__).with_name('fidelity_bridge.mjs').as_uri())+');\n')
        self.config=replace(config,bridge_path=launcher)
        self.control=folder/'chance.json';self.audit=folder/'chance-audit.jsonl'
        self.initializing=folder/'initializing.json'
        # All actual genders came from the original accepted pool/start packet.
        initial=dict(allow_inert_gender=False)
        if first_chance is not None and 'quick_claw' in first_chance:
            initial['quick_claw_deferred']=True
        self.initializing.write_text(json.dumps(initial))

    def take_audit(self):
        rows=[]
        if self.audit.exists():
            if self.audit.stat().st_size>MAX_RECORD_BYTES:raise ValueError('bounded chance audit exceeded')
            rows=[json.loads(line)for line in self.audit.read_text().splitlines()]
            self.audit.unlink()
        return rows

    def initialized(self):
        self.initializing.unlink(missing_ok=True)
        return self.take_audit()

    def begin(self, captured, layout, *, installations=None):
        state=decode_state(captured['before']['state'],layout,installations=installations);raw=captured['chance']
        legacy={'draws','phazing','secondary','sleep_talk','entry_ties','initial_tie'}
        # Gen 3 batch W03b amendment: a capture made after W03b may also carry the appended random_power stream; a capture
        # made after W13 may also carry the appended residual_ties stream; a capture made after W05 may also carry the
        # appended multihit stream; one made after W08 the delayed_accuracy stream; one made after W06 the lock_fatigue
        # stream; one made after W19 the item_pick stream; one made after W21 quick_claw and held_extra; after W18
        # the appended crit_third stream ([1,2,6], bound 3); after W26 conversion_type; after W27 bounce_accuracy;
        # and after W25 caller_pick and metronome (each optional).
        optional=set(raw)-{'random_power','residual_ties','multihit','delayed_accuracy','lock_fatigue','item_pick',
                           'quick_claw','held_extra','crit_third','conversion_type','bounce_accuracy',
                           'caller_pick','metronome'}
        if optional not in (legacy,legacy|{'effect'},legacy|{'shed_skin'},legacy|{'effect','shed_skin'}):
            raise ValueError('complete original ChanceInputs required')
        # These are the original kernel's saved-array selectors on a suspended
        # action turn; not another RNG sample or reconstructed outcome.
        pending=bool(state.pending_residual[0])
        arrays={name:np.asarray(raw[name]) for name in raw}
        # The appended W03b / W13 / W05 / W08 / W06 / W19 / W21 / W18 / W26 input streams, when present, are checked whole
        # (integral, in bound, per column for multihit/held_extra) even on a suspended turn that replays the saved copy
        # instead: a malformed captured stream is refused, never sliced.
        for name, shape, limit in (('random_power', (1, 2), 30300), ('residual_ties', (1, 8), 2),
                                   ('multihit', (1, *MULTIHIT_SHAPE), np.asarray(MULTIHIT_BOUNDS)),
                                   ('delayed_accuracy', (1, 2), DELAYED_ACCURACY_BOUND),
                                   ('lock_fatigue', (1, 2), LOCK_FATIGUE_BOUND),
                                   ('item_pick', (1, 2), ITEM_PICK_BOUND),
                                   ('quick_claw', (1,), QUICK_CLAW_BOUND),
                                   ('held_extra', (1, *HELD_EXTRA_SHAPE), np.asarray(HELD_EXTRA_BOUNDS)),
                                   ('crit_third', (1, *CRIT_THIRD_SHAPE), CRIT_THIRD_BOUND),
                                   ('conversion_type', (1, 2), fidelity.CONVERSION_TYPE_BOUND),
                                   ('bounce_accuracy', (1, 2), fidelity.BOUNCE_ACCURACY_BOUND),
                                   ('caller_pick', (1, 2), CALLER_PICK_BOUND), ('metronome', (1, 2), METRONOME_BOUND)):
            if name in arrays and (arrays[name].shape != shape or arrays[name].dtype.kind not in 'iu'
                                   or np.any(arrays[name] < 0) or np.any(arrays[name] >= limit)):
                raise ValueError('actual original finite chance operands required: '+name)
        # W05: each multihit cell must itself be an integer (a JSON true / false or 1.0 cell refuses, never coerced).
        # W08 / W19 / W21 / W18: delayed_accuracy, item_pick, quick_claw, held_extra and crit_third likewise.
        for name in ('multihit', 'delayed_accuracy', 'item_pick', 'quick_claw', 'held_extra', 'crit_third'):
            if name in raw and not integral_cells(raw[name]):
                raise ValueError('actual original finite chance operands required: '+name)
        draws=state.residual_draws[0] if pending else arrays['draws'][0]
        secondary=state.secondary_draws[0] if pending else arrays['secondary'][0]
        sleep=state.sleep_talk_draws[0] if pending else arrays['sleep_talk'][0]
        bounds=np.array([2,100,100,100,16,16,100,4,8,2,2,2])
        if (draws.shape!=(2,12) or draws.dtype.kind not in 'iu' or np.any(draws<0) or np.any(draws>=bounds)
                or any(v.shape!=(2,) or v.dtype.kind not in 'iu' or np.any(v<0) or np.any(v>=limit)
                    for v,limit in ((secondary,100),(sleep,60)))):
            raise ValueError('actual original finite chance operands required')
        value=dict(schema='pokezero.gpu_chance_tape.v1',nonce=f"{captured['stream_id']}:{captured['request']}",
            draws=draws.tolist(),secondary=secondary.tolist(),sleep_talk=sleep.tolist())
        if 'effect' in raw:
            # Replay the saved block on a suspended turn and retain the original wire width otherwise.
            effect=state.effect_draws[0] if pending else arrays['effect'][0]
            if (effect.shape not in ((2,4), (2,5)) or effect.dtype.kind not in 'iu' or np.any(effect<0)
                    or np.any(effect>=np.array(fidelity.EFFECT_BOUNDS[:effect.shape[1]]))):
                raise ValueError('actual original finite chance operands required')
            # Tape v3 (fidelity tier D): phazing, the contact abilities' and the drag's auxiliary roll (the saved block on a
            # suspended turn), so Static / Poison Point / Flame Body / Effect Spore rolls resolve as the engine read them.
            phazing=state.phazing_draws[0] if pending else arrays['phazing'][0]
            if phazing.shape!=(2,) or phazing.dtype.kind not in 'iu' or np.any(phazing<0) or np.any(phazing>=60):
                raise ValueError('actual original finite chance operands required')
            version = 'v3' if effect.shape[1] == 4 else 'v5'
            value.update(schema=f'pokezero.gpu_chance_tape.{version}',effect=effect.tolist(),phazing=phazing.tolist())
        if 'shed_skin' in raw:
            cure=state.shed_skin_draws[0] if pending else arrays['shed_skin'][0]
            if cure.shape!=(2,) or cure.dtype.kind not in 'iu' or np.any(cure<0) or np.any(cure>=100):
                raise ValueError('actual original finite chance operands required')
            value['shed_skin']=cure.tolist()
        if 'random_power' in raw:
            # The saved copy on a suspended turn (state.random_power_draws), else the step's input; chance_hooks.cjs
            # answers Psywave's random(50, 151) with 50 + v % 101 from it. A packet from before W03b has no saved copy
            # (restore_state's zero is a decode neutral, not that turn's draws), so a suspended turn whose capture carries
            # the stream refuses unless the actual saved packet itself carries random_power_draws (as for multihit below).
            if pending and ('random_power_draws' not in captured['before']['state']
                            or 'random_power_draws' not in layout):
                raise ValueError('actual original finite chance operands required: random_power')
            power=state.random_power_draws[0] if pending else arrays['random_power'][0]
            if power.shape!=(2,) or power.dtype.kind not in 'iu' or np.any(power<0) or np.any(power>=30300):
                raise ValueError('actual original finite chance operands required')
            value['random_power']=power.tolist()
        if 'residual_ties' in raw:
            # The saved copy on a suspended turn (state.residual_tie_draws, as transition.py's resume restores it), else
            # the step's input; chance_hooks.cjs orders a two-handler Ingrain / Nightmare / Curse Residual group from
            # columns 0 / 1 / 2 of it. A packet from before W13 has no saved copy (restore_state's zero is a decode
            # neutral), so a suspended turn whose capture carries the stream refuses unless the actual saved packet itself
            # carries residual_tie_draws (as for multihit below).
            if pending and ('residual_tie_draws' not in captured['before']['state']
                            or 'residual_tie_draws' not in layout):
                raise ValueError('actual original finite chance operands required: residual_ties')
            ties=state.residual_tie_draws[0] if pending else arrays['residual_ties'][0]
            if ties.shape!=(8,) or ties.dtype.kind not in 'iu' or np.any(ties<0) or np.any(ties>=2):
                raise ValueError('actual original finite chance operands required')
            value['residual_ties']=ties.tolist()
        if 'multihit' in raw:
            # Gen 3 batch W05: the saved copy on a suspended turn (state.multihit_draws, as transition.py's resume restores
            # it), else the step's input; chance_hooks.cjs answers the later hits' rolls from it. A packet from before
            # W05 has no saved copy (restore_state's zero bank is a decode neutral, not that turn's draws), so a
            # suspended turn whose capture carries the stream refuses unless the actual saved packet itself carries
            # multihit_draws. The packet's own field set decides, not only the supplied layout: _state_values also
            # admits a complete older packet against the current layout, and that decode fills the absent bank with
            # zeros.
            if pending and ('multihit_draws' not in captured['before']['state'] or 'multihit_draws' not in layout):
                raise ValueError('actual original finite chance operands required: multihit')
            bank=state.multihit_draws[0] if pending else arrays['multihit'][0]
            if (bank.shape!=MULTIHIT_SHAPE or bank.dtype.kind not in 'iu' or np.any(bank<0)
                    or np.any(bank>=np.asarray(MULTIHIT_BOUNDS))):
                raise ValueError('actual original finite chance operands required')
            value['multihit']=bank.tolist()
        if 'delayed_accuracy' in raw:
            # Gen 3 batch W08: the saved copy on a suspended turn (state.delayed_accuracy_draws), else the step's input. As
            # for multihit, the actual saved packet itself must carry the copy: a decode neutral is not that turn's roll.
            # chance_hooks.cjs couples no delayed impact, so a turn that lands one stays UNKNOWN in the simulator audit.
            if pending and ('delayed_accuracy_draws' not in captured['before']['state']
                            or 'delayed_accuracy_draws' not in layout):
                raise ValueError('actual original finite chance operands required: delayed_accuracy')
            impact=state.delayed_accuracy_draws[0] if pending else arrays['delayed_accuracy'][0]
            if (impact.shape!=(2,) or impact.dtype.kind not in 'iu' or np.any(impact<0)
                    or np.any(impact>=DELAYED_ACCURACY_BOUND)):
                raise ValueError('actual original finite chance operands required')
            value['delayed_accuracy']=impact.tolist()
        if 'lock_fatigue' in raw:
            # Gen 3 batch W06: the saved copy on a suspended turn (state.lock_fatigue_draws, the ORIGINAL draw as
            # transition.py's resume restores it), else the step's input; chance_hooks.cjs answers the lockedmove fatigue
            # confusion's random(2, 6) with 2 + v from it. A packet from before W06 has no saved copy (restore_state's zero
            # is a decode neutral), so a suspended turn whose capture carries the stream refuses unless the actual saved
            # packet itself carries lock_fatigue_draws (as for multihit above).
            if pending and ('lock_fatigue_draws' not in captured['before']['state']
                            or 'lock_fatigue_draws' not in layout):
                raise ValueError('actual original finite chance operands required: lock_fatigue')
            fatigue=state.lock_fatigue_draws[0] if pending else arrays['lock_fatigue'][0]
            if (fatigue.shape!=(2,) or fatigue.dtype.kind not in 'iu' or np.any(fatigue<0)
                    or np.any(fatigue>=LOCK_FATIGUE_BOUND)):
                raise ValueError('actual original finite chance operands required')
            value['lock_fatigue']=fatigue.tolist()
        if 'item_pick' in raw:
            # Gen 3 batch W19: the saved copy on a suspended turn (state.item_pick_draws, as transition.py's resume restores
            # it), else the step's input; chance_hooks.cjs answers a flavour-berry confusion Start's duration from it. A
            # packet from before W19 has no saved copy, so a suspended turn whose capture carries the stream refuses unless
            # the actual saved packet itself carries item_pick_draws (as for multihit above).
            if pending and ('item_pick_draws' not in captured['before']['state'] or 'item_pick_draws' not in layout):
                raise ValueError('actual original finite chance operands required: item_pick')
            pick=state.item_pick_draws[0] if pending else arrays['item_pick'][0]
            if pick.shape!=(2,) or pick.dtype.kind not in 'iu' or np.any(pick<0) or np.any(pick>=ITEM_PICK_BOUND):
                raise ValueError('actual original finite chance operands required')
            value['item_pick']=pick.tolist()
        if 'held_extra' in raw:
            # Gen 3 batch W21 (P9): the saved copy on a suspended turn, else the step's input; the multihit rule above.
            if pending and ('held_extra_draws' not in captured['before']['state'] or 'held_extra_draws' not in layout):
                raise ValueError('actual original finite chance operands required: held_extra')
            value['held_extra']=held_extra_leaf('held_extra_draws',
                (state.held_extra_draws if pending else arrays['held_extra']))[0].tolist()
        if 'quick_claw' in raw:
            # Gen 3 batch W21 (P8, I4.R3): the EFFECTIVE battle-wide roll of this step, as transition.py takes it
            # (held_extra.turn_quick_claw_draw): the fresh draw on a move request, the kept quick_claw_draw on a suspended or
            # replacement step. -1 (no roll) goes on the tape as itself; chance_hooks.cjs treats it as an inactive roll.
            kept=pending or bool(np.any(np.asarray(state.forced_switch[0])))
            if kept and ('quick_claw_draw' not in captured['before']['state'] or 'quick_claw_draw' not in layout):
                raise ValueError('actual original finite chance operands required: quick_claw')
            value['quick_claw']=int(held_extra_leaf('quick_claw_draw',
                (state.quick_claw_draw if kept else arrays['quick_claw']))[0])
        if 'crit_third' in raw:
            # Gen 3 batch W18 (G8): the saved copy on a suspended turn (state.crit_third_draws, as transition.py's resume
            # restores it), else the step's input; chance_hooks.cjs answers a ratio-4 randomChance(1, 3) at hit h of side
            # s with crit_third[s][h-1] == 0. A packet from before W18 has no saved copy (restore_state's zero is a decode
            # neutral, and a zero cell IS a ratio-4 crit), so a suspended turn whose capture carries the stream refuses
            # unless the actual saved packet itself carries crit_third_draws (as for multihit above).
            if pending and ('crit_third_draws' not in captured['before']['state'] or 'crit_third_draws' not in layout):
                raise ValueError('actual original finite chance operands required: crit_third')
            third=state.crit_third_draws[0] if pending else arrays['crit_third'][0]
            if (third.shape!=CRIT_THIRD_SHAPE or third.dtype.kind not in 'iu' or np.any(third<0)
                    or np.any(third>=CRIT_THIRD_BOUND)):
                raise ValueError('actual original finite chance operands required')
            value['crit_third']=third.tolist()
        if 'conversion_type' in raw:
            # Gen 3 batch W26: the saved copy on a suspended turn (state.conversion_type_draws), else the step's input;
            # chance_hooks.cjs answers Conversion's / Conversion 2's sample(possibleTypes) with items[v % n] from it. A
            # packet from before W26 has no saved copy (restore_state's zero is a decode neutral), so a suspended turn whose
            # capture carries the stream refuses unless the actual saved packet itself carries it (as for multihit above).
            if pending and ('conversion_type_draws' not in captured['before']['state']
                            or 'conversion_type_draws' not in layout):
                raise ValueError('actual original finite chance operands required: conversion_type')
            pick=state.conversion_type_draws[0] if pending else arrays['conversion_type'][0]
            if (pick.shape!=(2,) or pick.dtype.kind not in 'iu' or np.any(pick<0)
                    or np.any(pick>=fidelity.CONVERSION_TYPE_BOUND)):
                raise ValueError('actual original finite chance operands required')
            value['conversion_type']=pick.tolist()
        if 'bounce_accuracy' in raw:
            if pending and ('bounce_accuracy_draws' not in captured['before']['state']
                            or 'bounce_accuracy_draws' not in layout):
                raise ValueError('actual original finite chance operands required: bounce_accuracy')
            pick=state.bounce_accuracy_draws[0] if pending else arrays['bounce_accuracy'][0]
            if (pick.shape!=(2,) or pick.dtype.kind not in 'iu' or np.any(pick<0)
                    or np.any(pick>=fidelity.BOUNCE_ACCURACY_BOUND)):
                raise ValueError('actual original finite chance operands required: bounce_accuracy')
            value['bounce_accuracy']=pick.tolist()
        for name in ('caller_pick','metronome'):
            # Gen 3 batch W25: as random_power above, one saved [2] copy per stream.
            if name not in raw:continue
            leaf=name+'_draws'
            if pending and (leaf not in captured['before']['state'] or leaf not in layout):
                raise ValueError('actual original finite chance operands required: '+name)
            pick=getattr(state,leaf)[0] if pending else arrays[name][0]
            if (pick.shape!=(2,) or pick.dtype.kind not in 'iu' or np.any(pick<0)
                    or np.any(pick>=CALLER_STREAM_BOUNDS[leaf])):
                raise ValueError('actual original finite chance operands required: '+name)
            value[name]=pick.tolist()
        self.control.write_text(json.dumps(value));return value

    def end(self):
        self.control.unlink(missing_ok=True)
        return self.take_audit()


def _state_values(packet, layout):
    """Validate a complete known storage schema without creating operands."""
    fields = set(packet)
    layout_fields = set(layout)
    if fields not in STATE_SCHEMAS or layout_fields not in (fields, STATE_FIELDS):
        raise ValueError('literal complete actual state packet required')
    # Every appended leaf the supplied layout declares is checked against its explicit committed shape/type, whether the
    # packet carries it or not: a present leaf (e.g. W03b random_power_draws, W13 residual_tie_draws, W05 multihit_draws)
    # is validated below against the layout, so a malformed layout with a matching malformed packet must refuse here, not
    # decode.
    for extra, kind, extra_shape in (('shed_skin_draws', 'int32', (2,)), ('queued_switch_target', 'int32', (2,)),
                                     ('queued_run_switch', 'bool', (2,)), ('attract_source', 'int32', (2, 6)),
                                     *((name, 'int32', (2,)) for name in SIDE_CONDITION_FIELDS),
                                     *((name, 'int32', (2,)) for name in RANDOM_POWER_FIELDS),
                                     *((name, 'int32', (8,)) for name in RESIDUAL_TIES_FIELDS),
                                     *((name, 'int32', MULTIHIT_SHAPE) for name in MULTIHIT_FIELDS),
                                     *((name, 'int32', (2,)) for name in FUTURE_ATTACK_FIELDS + ACTIVE_MOVE_ACTIONS_FIELDS),
                                     *((name, 'int32', (2, 6)) for name in STOCKPILE_FIELDS),
                                     *((name, 'int32', LOCK_SHAPES[name]) for name in LOCK_FIELDS),
                                     ('nature', 'int32', (2, 6)), ('item_pick_draws', 'int32', (2,)),
                                     *((name, 'int32', (2, 6)) for name in RESTRICTION_FIELDS),
                                     *((name, 'int32', (2, 6)) for name in LOCK_ON_FIELDS),
                                     *((name, 'int32', FURY_CUTTER_SHAPE) for name in FURY_CUTTER_FIELDS),
                                     *((name, 'int32', PARTY_ORDER_SHAPE) for name in PARTY_ORDER_FIELDS),
                                     ('quick_claw_draw', 'int32', ()), ('held_extra_draws', 'int32', HELD_EXTRA_SHAPE),
                                     *((name, 'int32', CRIT_THIRD_SHAPE) for name in CRIT_THIRD_FIELDS),
                                     ('last_item', 'int32', (2,)),
                                     *COPY_FIELD_SPECS,
                                     *((name, 'int32', (2,)) for name in BOUNCE_ACCURACY_FIELDS),
                                     *((name, 'int32', (2, 6)) for name in ATTACK_RECORD_FIELDS),
                                     *((name, 'int32', (2,)) for name in CALLER_STREAM_BOUNDS)):
        if extra in layout:
            spec = layout[extra]
            if tuple(spec['shape']) != extra_shape or np.dtype(spec['dtype']) != np.dtype(kind):
                raise ValueError('actual state shape/type changed: ' + extra)
    values = {}
    for name in BattleState._fields:
        if name not in fields:
            continue
        dtype = np.dtype(layout[name]['dtype']); value = np.asarray(packet[name])
        shape = tuple(layout[name]['shape'])
        if name == 'effect_draws':
            if shape != (2, 4 if layout_fields == PRE_TRANSFORM_FIELDS else 5):
                raise ValueError('actual state shape/type changed: effect_draws')
            shape = (2, 4 if fields == PRE_TRANSFORM_FIELDS else 5)
        if (dtype.kind not in 'iub' or value.shape != (1, *shape)
                or value.dtype.kind not in ('b' if dtype.kind == 'b' else 'iu')):
            raise ValueError('actual state shape/type changed: '+name)
        if dtype.kind != 'b' and (np.any(value < np.iinfo(dtype).min) or np.any(value > np.iinfo(dtype).max)):
            raise ValueError('state integer outside original dtype: '+name)
        if name in MULTIHIT_FIELDS:
            # W05: the current packet's saved multihit copy is also validated on its own, independently of the supplied
            # layout (frozen (1,2,20), integral cells, each column within MULTIHIT_BOUNDS).
            multihit_bank(packet[name])
        if name in FUTURE_ATTACK_FIELDS + ACTIVE_MOVE_ACTIONS_FIELDS:
            # W08 / W12: each saved leaf on its own, the same way.
            wave3_leaf(name, packet[name])
        if name == 'item_pick_draws' and (np.any(value < 0) or np.any(value >= ITEM_PICK_BOUND)):
            raise ValueError('state integer outside its saved column bounds: item_pick_draws')
        if name in HELD_EXTRA_FIELDS:
            held_extra_leaf(name, packet[name])   # W21: likewise
        if name in CRIT_THIRD_FIELDS:
            crit_third_bank(packet[name])   # W18: the same independent check, (1,2,6) cells in [0, 3)
        if name in CALLER_STREAM_BOUNDS and (np.any(value < 0) or np.any(value >= CALLER_STREAM_BOUNDS[name])):
            raise ValueError('state integer outside its saved column bounds: '+name)
        values[name] = value.astype(dtype)
    if set(FUTURE_SLOT_FIELDS) <= fields:
        check_future_slots(values)
    # Gen 3 batch W16: a Stockpile layer outside [0, 3] is no engine state (stockpile.MAX_LAYERS): refused, never clipped.
    for name in STOCKPILE_FIELDS:
        if name in values and (np.any(values[name] < 0) or np.any(values[name] > STOCKPILE_MAX_LAYERS)):
            raise ValueError('state value outside its domain: '+name)
    if 'party_order' in fields:
        # W17+: every packet carrying party_order (current or historical W17/W21) is validated against its own active and roster.
        party_order_rows(packet['party_order'], values['active'], values['species'])
    return values, fields != STATE_FIELDS


def historical_attract_source(values):
    """[B,2,6] int32 infatuation sources for a stamped historical layout (no attract_source leaf). Every relation's source
    was then the opposing active, so it is bound once, here, to the then-opposing LIVING active. A relation off the
    holder's active slot, or facing a fainted opposing active (a replacement wait: the source may already have left),
    is ambiguous and refused; the step never rebinds a source."""
    volatile = np.asarray(values['volatile']); active = np.asarray(values['active']); hp = np.asarray(values['hp'])
    held = (volatile.astype(np.int64) & 128) != 0
    source = np.full(held.shape, -1, np.int32)
    def suspended(b):
        flags = [np.asarray(values[name])[b] for name in ('pending_residual', 'forced_switch', 'entry_pending', 'baton_pass')
                 if name in values]
        return any(bool(np.any(x)) for x in flags)
    for b, side, slot in zip(*np.nonzero(held)):
        foe = int(active[b, 1 - side])
        if slot != active[b, side] or not 0 <= foe < 6 or hp[b, 1 - side, foe] <= 0 or suspended(b):
            raise ValueError('ambiguous historical infatuation source: refused')
        source[b, side, slot] = foe
    return source


def historical_truant_volatile(values, *, rules=None):
    """[B,2,6] uint32 volatile bitmasks for a stamped historical layout (predating TRUANT = 256).

    Reads truant_state from the replay-rule registry (engine_rules() by default):
    - clock_only: the step reads truant_loaf directly, so volatile is returned unchanged.
    - clock_and_volatile: the step reads the TRUANT volatile bit, not truant_loaf, for ordinary moves and Pursuit.
      For a living active native Truant holder (ability == base_ability > 0, not transformed), onSwitchIn and the
      order-27 residual keep the clock and volatile together, so a True clock uniquely establishes TRUANT = 256.
      A living active non-native or copied holder (e.g. Trace, where a repeat Trace after a residual-phase faint can
      hold truant_loaf=True with TRUANT=0, or Transform) with truant_loaf=True cannot establish the bit from the old
      layout and is refused by name. Bench and fainted slots keep TRUANT clear (clearVolatile), and a False clock
      always has TRUANT clear."""
    volatile = np.asarray(values['volatile'])
    if (volatile.astype(np.int64) & TRUANT).any():
        raise ValueError('unexpected historical Truant volatile bit: refused')
    out = np.array(volatile, dtype=np.uint32, copy=True)
    record = engine_rules() if rules is None else rules
    if record.truant_state == 'clock_only':
        return out
    if record.truant_state != 'clock_and_volatile':
        raise ValueError(f'unsupported truant_state rule: {record.truant_state!r}')
    truant_loaf = np.asarray(values['truant_loaf'], dtype=np.bool_)
    active = np.asarray(values['active'])
    hp = np.asarray(values['hp'])
    ability = np.asarray(values['ability'])
    base_ability = np.asarray(values['base_ability'])
    transformed = (np.asarray(values['transformed'], dtype=np.bool_) if 'transformed' in values
                   else np.zeros(active.shape, dtype=np.bool_))
    for b, side, slot in zip(*np.nonzero(truant_loaf)):
        if int(slot) != int(active[b, side]) or int(hp[b, side, slot]) <= 0:
            continue
        ab = int(ability[b, side, slot])
        base = int(base_ability[b, side, slot])
        if ab <= 0 or ab != base or bool(transformed[b, side]):
            raise ValueError('ambiguous historical Truant phase: non-native or copied holder refused')
        out[b, side, slot] |= np.uint32(TRUANT)
    return out


def no_side_conditions():
    """The four Gen 3 side-condition counters of a recognised layout from before W04 (STATE_SCHEMAS[1:]): none was up,
    because no engine before W04 could set one, so each is zero ([1,2] int32). Used only on restore_state's path."""
    return {name: np.zeros((1, 2), np.int32) for name in SIDE_CONDITION_FIELDS}


def no_random_power():
    """W03b's saved random_power copy for a recognised layout from before W03b (STATE_SCHEMAS[1:]): zero ([1,2] int32),
    the value the step itself writes on every turn that is not suspended. Exact for those layouts: no earlier engine
    dispatched Psywave, the copy's only reader, so no saved turn queued one. Used only on restore_state's path."""
    return {name: np.zeros((1, 2), np.int32) for name in RANDOM_POWER_FIELDS}


def no_residual_ties():
    """W13's saved residual_ties copy for a recognised layout from before W13 (STATE_SCHEMAS[1:]): zero ([1,8] int32),
    the value the step itself writes on every turn that is not suspended. Exact for those layouts: no earlier engine
    admitted Ingrain, Nightmare or Ghost Curse, the copy's only readers, so no saved turn's residual order depended on
    it. Used only on restore_state's path."""
    return {name: np.zeros((1, 8), np.int32) for name in RESIDUAL_TIES_FIELDS}


def no_multihit():
    """W05's saved multihit copy for a recognised layout from before W05 (STATE_SCHEMAS[1:]): the neutral zero bank
    ([1,2,20] int32), the value the step itself writes on every turn that is not suspended. Exact for those layouts: no
    earlier engine ran a multi-hit member's hit loop, the copy's only reader, so no saved turn's later hits depended on
    it. Used only on restore_state's path."""
    return {name: np.zeros((1, *MULTIHIT_SHAPE), np.int32) for name in MULTIHIT_FIELDS}


def no_future_attack():
    """W08's five leaves for a recognised layout from before W08: both slots empty (source -1) and the saved
    delayed_accuracy copy zero ([1,2] int32 each). Exact for those layouts: no earlier engine admitted Future Sight or
    Doom Desire, the slot's only writers. Used only on restore_state's path."""
    return {name: np.full((1, 2), -1 if name == 'future_source' else 0, np.int32) for name in FUTURE_ATTACK_FIELDS}


def no_active_move_actions():
    """W12's active_move_actions for a recognised layout from before W12: zero ([1,2] int32). No earlier engine admitted
    Fake Out, the count's only reader (the limit is stated at ACTIVE_MOVE_ACTIONS_FIELDS). Used only on restore_state's
    path."""
    return {name: np.zeros((1, 2), np.int32) for name in ACTIVE_MOVE_ACTIONS_FIELDS}


def no_stockpile():
    """W16's Stockpile layers for a recognised layout from before W16: zero ([1,2,6] int32). Exact for those layouts: no
    earlier engine dispatched Stockpile, the leaf's only writer, so no saved mon held a layer. Used only on
    restore_state's path."""
    return {name: np.zeros((1, 2, 6), np.int32) for name in STOCKPILE_FIELDS}


def historical_lock_order(values):
    """Gen 3 batch W06: a layout from before W06 has no insertion stamps. Zero stamps are exact while each mon has at most
    one getLockedMove answerer; a mon holding BOTH a live charge_move (twoturnmove) and a live recharge_counter
    (mustrecharge) has two answerers whose order was never recorded (state.get_locked_move would pick one by index):
    refused by name, never guessed. Returns nothing."""
    charge = np.asarray(values['charge_move']); recharge = np.asarray(values['recharge_counter'])
    if np.any((charge > 0) & (recharge > 0)):
        raise ValueError('ambiguous historical lock order: refused')


def no_locks(values):
    """W06's ten lock leaves for a recognised layout from before W06 (STATE_SCHEMAS[2:]): neutral (every leaf 0 except
    bide_source -1, [1,...] int32), after historical_lock_order. Exact for those layouts: no earlier engine had a lock
    volatile, a Bide or an insertion stamp. Used only on restore_state's path."""
    historical_lock_order(values)
    return {name: np.full((1, *LOCK_SHAPES[name]), LOCK_NEUTRAL.get(name, 0), np.int32) for name in LOCK_FIELDS}


def no_item_pick():
    """W19's two leaves for a recognised layout from before W19 (STATE_SCHEMAS[1:]): `nature` zero ([1,2,6] int32, no
    record) and the saved item_pick copy zero ([1,2] int32, the value the step writes on every turn that is not
    suspended). Exact only for a root without an I2 berry (refuse_historical_i2 below). Used only on restore_state's
    path."""
    return {'nature': np.zeros((1, 2, 6), np.int32), 'item_pick_draws': np.zeros((1, 2), np.int32)}


def refuse_historical_i2(values, i2_table):
    """Gen 3 batch W19 (lead's conservative reading): a historical root (no stored nature) holding an I2 berry on any
    member would need a real nature that was never stored; refuse it by name instead of inventing one. `i2_table` is the
    engine's items table (anything with berries.I2Columns' fields); None skips the check.
    Gen 3 batch W24 (reviewer ruling, nature gate): a berry present only in a position's last_item can become live again
    through Recycle, so where the values carry last_item it is audited with the held items."""
    if i2_table is None:
        return
    heal, flavour = np.asarray(i2_table.i2_heal), np.asarray(i2_table.i2_flavour)
    items = np.asarray(values['item'])
    if 'last_item' in values:
        items = np.concatenate((items.reshape(-1), np.asarray(values['last_item']).reshape(-1)))
    inside = (items >= 0) & (items < heal.shape[0])
    clipped = np.clip(items, 0, heal.shape[0] - 1)
    if np.any(inside & ((heal[clipped] > 0) | (flavour[clipped] > 0))):
        raise ValueError(HISTORICAL_I2_NATURE_UNAVAILABLE + ': a historical root holds an I2 berry; its nature was never '
                         'stored')


def refuse_unverified_i2_nature(values, i2_table):
    """Gen 3 batch W19: the constructor's invariant (berries.verify_nature_provenance) for a root that DOES carry `nature`.
    A battle holding an I2 berry anywhere needs a known nature id on every member of both sides (Trick can hand the berry
    to any of them); 0, a negative id or an id past the table's nature vocabulary refuses, under the same name as a
    historical root. A battle without an I2 berry is not checked. `i2_table` None skips the check."""
    if i2_table is None:
        return
    from .berries import verify_nature_provenance
    try:
        verify_nature_provenance(i2_table, values['item'], values['nature'])
        if 'last_item' in values:
            recyclable = np.broadcast_to(np.asarray(values['last_item'])[..., None], np.shape(values['item']))
            verify_nature_provenance(i2_table, recyclable, values['nature'])
    except ValueError as error:
        raise ValueError(f'{HISTORICAL_I2_NATURE_UNAVAILABLE}: {error}') from None


def no_last_item():
    """W24's last_item for a recognised layout from before W24 (STATE_SCHEMAS[2:]): zero ([1,2] int32). Exact ONLY where
    historical_last_item establishes zero history; restore_state calls that first. Used only on restore_state's path."""
    return {'last_item': np.zeros((1, 2), np.int32)}


def zero_last_item_history(values, consumed=None):
    """Gen 3 batch W24 (reviewer ruling: refuse unless provenance establishes zero history). True when a historical
    layout's missing last_item is provably zero:
    - a genuinely fresh initialisation: every row at turn 0 and either before its initial entry (all entry_pending) or a
      never-started template (done at turn 0: a battle cannot end before its first turn); no eat or use has run; or
    - demonstrably inactive history: `consumed` (items.ItemTable.consumed, [I] bool from the engine's own vocabulary) is
      supplied and names no item any handler eats or uses, so no lastItem can ever have been written.
    Never from the items held now: an eaten berry leaves 0, the same as an empty hand."""
    turn = np.asarray(values['turn']).reshape(-1)
    entry = np.asarray(values['entry_pending']).reshape(turn.shape[0], -1)
    done = np.asarray(values['done']).reshape(-1)
    if np.all((turn == 0) & (np.all(entry, axis=-1) | done)):
        return True
    return consumed is not None and not np.any(np.asarray(consumed))


def historical_last_item(values, consumed=None):
    """W24's zero last_item for a historical layout, or a named refusal (HISTORICAL_LAST_ITEM_UNAVAILABLE) when its zero
    history cannot be established (zero_last_item_history)."""
    if not zero_last_item_history(values, consumed):
        raise ValueError(HISTORICAL_LAST_ITEM_UNAVAILABLE + ': a historical root stored no last_item and its provenance '
                         'does not establish zero eat / use history')
    return no_last_item()


def restored_restrictions(values):
    """W10's three restriction leaves for a recognised layout from before W10 (the complete Wave 6 layout or older): zero
    ([1,2,6] int32 each). Exact only for a root no Taunt or Disable could have touched: a root carrying any disabled slot
    (whose recorded canonical id, P11, cannot be rebuilt from the slots) or any of bits 20-22 (which no older engine set)
    needs a real value and is REFUSED by name. Used only on restore_state's path."""
    if np.any(np.asarray(values['disabled'])):
        raise ValueError('historical disabled slot without a recorded disable_move (P11): refused')
    if np.any(np.asarray(values['volatile']).astype(np.int64) & RESTRICTION_BITS):
        raise ValueError('historical torment/imprison/grudge bit (20-22) predates W10: refused')
    return {name: np.zeros((1, 2, 6), np.int32) for name in RESTRICTION_FIELDS}


# Gen 3 batch W11: the named historical refusal when a real Lock-On value would be needed.
LOCK_ON_HISTORICAL_REFUSAL = 'historical LOCK_ON volatile needs a real Lock-On counter and target: refused'


def no_lock_on(values):
    """W11's Lock-On leaves for a recognised layout from before W11 (the complete W10 layout or older):
    the empty pair, counter 0 and target -1 ([1,2,6] int32 each), the values the step keeps on every mon without a lock.
    Exact for those layouts: no earlier engine admitted Lock-On or Mind Reader. A historical volatile with the LOCK_ON bit
    set refuses (LOCK_ON_HISTORICAL_REFUSAL): its counter and target cannot be zero-filled. Used only on restore_state's
    path."""
    if (np.asarray(values['volatile']).astype(np.int64) & LOCK_ON_BIT).any():
        raise ValueError(LOCK_ON_HISTORICAL_REFUSAL)
    return {'lock_on_counter': np.zeros((1, 2, 6), np.int32), 'lock_on_target': np.full((1, 2, 6), -1, np.int32)}


def no_fury_cutter():
    """W17's Fury Cutter multiplier and turn count for a recognised layout from before W17 (STATE_SCHEMAS[1:]): zero
    ([1,2,6] int32 each). Exact for those layouts: no earlier engine admitted Fury Cutter, the leaves' only writer. Used
    only on restore_state's path."""
    return {name: np.zeros((1, *FURY_CUTTER_SHAPE), np.int32) for name in FURY_CUTTER_FIELDS}


def historical_party_order(values, installations):
    """[1,2,6] int32 party order of a recognised layout from before W17, from BOTH sides' complete installation histories
    (the members installed after the lead, in execution order). FRESH_CONSTRUCTION is for a caller that has proved the
    packet is an initial constructor. Without histories the packet refuses PARTY_ORDER_HISTORY_UNAVAILABLE; a history that
    does not end at the packet's own active refuses INVALID_PARTY_ORDER. An unpopulated scaffold (party_order_rows) also
    needs the caller's explicit empty histories, and holds the identity order."""
    if installations is None or len(installations) != 2:
        raise party_order.PartyOrderError(party_order.HISTORY_UNAVAILABLE,
                                          'this layout predates party_order and no complete installation history was given')
    species, active = np.asarray(values['species'])[0].tolist(), np.asarray(values['active'])[0].tolist()
    if not np.any(species) and not any(active) and not any(len(history) for history in installations):
        return np.broadcast_to(np.arange(party_order.PARTY_SIZE, dtype=np.int32), (1, *PARTY_ORDER_SHAPE)).copy()
    orders = [party_order.host_replay(installations[side], species[side]) for side in range(2)]
    return np.asarray([party_order.require_host(orders, active, species)], np.int32)


def no_held_extra():
    """W21's two leaves for a recognised layout from before W21 (STATE_SCHEMAS[1:]): no Quick Claw roll (-1, [1] int32) and
    the zero held_extra copy ([1,2,15] int32). Exact for those layouts: every engine before W21 refused the seven I4
    items, the only readers. Used only on restore_state's path."""
    return {'quick_claw_draw': np.full((1,), NO_QUICK_CLAW_ROLL, np.int32),
            'held_extra_draws': np.zeros((1, *HELD_EXTRA_SHAPE), np.int32)}


FOCUS_ENERGY_BIT = 512   # state.FOCUS_ENERGY (volatile bit 9), written out: storage readers do not import the step


def no_crit_third(values):
    """W18's saved crit_third copy for a recognised layout from before W18 (STATE_SCHEMAS[1:]): zero ([1,2,6] int32), the
    value the step itself writes on every turn that is not suspended. Exact for those layouts: the copy's only reader is a
    ratio-4 crit, which no pre-W18 admitted pool reached. A historical root with a FOCUS_ENERGY bit (never set before W18)
    is not that layout and refuses by name rather than inventing a draw. Used only on restore_state's path."""
    volatile = np.asarray(values['volatile']).astype(np.int64)
    if np.any(volatile & FOCUS_ENERGY_BIT):
        raise ValueError('historical layout carries FOCUS_ENERGY without a saved crit_third copy: refused')
    return {name: np.zeros((1, *CRIT_THIRD_SHAPE), np.int32) for name in CRIT_THIRD_FIELDS}


def no_copy_leaves():
    """W26's five leaves for a recognised layout from before W26 (STATE_SCHEMAS[1:]). Used only on restore_state's path.
    mimic_restore all -1, last_used_move / last_used_type 0 and conversion_type_draws 0 are exact: no earlier engine
    dispatched Mimic (no slot was overwritten), and the only lastMoveUsed reader (Conversion 2) and the only saved
    conversion_type readers (a queued Conversion / Conversion 2) were not admitted, so no stored team holds one.
    pp_ups 0 is an INACTIVE fill, not a recovered value: the leaf has no engine reader at this tree (berries.slot_max_pp
    has no call site), so nothing reads it on a restored root. The first reader (Leppa's cap) must refuse a restored
    historical root or rebuild the leaf from constructor provenance (constructor_worlds.fix_pp_ups); it must not trust 0."""
    return dict(mimic_restore=np.full((1, 2, 6, 4), -1, np.int8), pp_ups=np.zeros((1, 2, 6, 4), np.int8),
                last_used_move=np.zeros((1, 2, 6), np.int32), last_used_type=np.zeros((1, 2, 6), np.int8),
                conversion_type_draws=np.zeros((1, 2), np.int32))


def no_bounce_accuracy():
    """W27's saved bounce_accuracy copy for a recognised layout from before W27 (STATE_SCHEMAS[1:]): zero ([1,2] int32).
    No engine before W27 dispatched Magic Coat, the copy's only reader."""
    return {name: np.zeros((1, 2), np.int32) for name in BOUNCE_ACCURACY_FIELDS}


def no_callers():
    """W25's six leaves for a recognised layout from before W25: an empty attackedBy record and zero saved caller copies
    (see PRE_CALLER_FIELDS). Used only on restore_state's path."""
    return {**{name: np.full((1, 2, 6), -1 if name.endswith('attacker') else 0, np.int32) for name in ATTACK_RECORD_FIELDS},
            **{name: np.zeros((1, 2), np.int32) for name in CALLER_STREAM_BOUNDS}}


def _no_suspension_queue(values):
    """A layout from before PR 2's switch-queue suspension leaves: neutral defaults (-1, False), not a missing
    chance operand, so closed and suspended turns both decode. It also predates the infatuation source, bound once
    (or refused) by historical_attract_source, the TRUANT volatile bit, bound once (or refused) by
    historical_truant_volatile, W04's side-condition counters (zero), W03b's saved random_power copy (zero), W13's
    saved residual_ties copy (zero), W05's saved multihit copy (zero), W08's delayed-attack leaves (empty), W12's
    action count (zero), W16's Stockpile layers (zero), W06's lock leaves (neutral, or refused by
    historical_lock_order), W19's nature / saved item_pick copy (zero), W10's restriction leaves (zero, or refused by
    restored_restrictions) and W11's Lock-On pair (empty, or refused by no_lock_on). W17's, W21's, W18's, W24's and W26's leaves are restore_state's."""
    return {**values, 'volatile': historical_truant_volatile(values),
            'queued_switch_target': np.full((1, 2), -1, np.int32),
            'queued_run_switch': np.zeros((1, 2), np.bool_), 'attract_source': historical_attract_source(values),
            **no_side_conditions(), **no_random_power(), **no_residual_ties(), **no_multihit(), **no_future_attack(),
            **no_active_move_actions(), **no_stockpile(), **no_locks(values), **no_item_pick(),
            **restored_restrictions(values), **no_lock_on(values)}


def restore_state(values, *, i2_table=None, installations=None, consumed=None):
    """Decode a validated older layout. Every older layout also gains W25's six caller leaves neutral (no_callers), the
    complete Wave 12 layout (PRE_CALLER_FIELDS) nothing else. The complete Wave 11 layout gains W27's saved
    bounce_accuracy copy as zero; the complete Wave 10 layout gains W26's five copy/conversion leaves; the complete
    Wave 9 / W18 layout gains W24's last_item as zero only where zero_last_item_history holds (else
    HISTORICAL_LAST_ITEM_UNAVAILABLE), and so does every layout below (`consumed` defaults to `i2_table.consumed` where
    the item table carries it). The complete W17 layout gains W21's quick_claw_draw as -1 and held_extra_draws as zero,
    and so does every layout below. The complete Wave 7 layout also gains W17's Fury Cutter leaves as zero and its party
    order from the supplied complete installation histories (historical_party_order; no histories refuses, never an
    assumed identity), and so does every layout below. Every layout before W11 also gains W11's empty Lock-On pair
    (no_lock_on, refusing a historical LOCK_ON bit); the complete Wave 6 layout and every older one also gain W10's
    three restriction leaves as zero, or refuse where a real value would be needed (restored_restrictions); the complete
    Wave 5 layout and every older one also gain W19's nature and saved item_pick copy as zero (with `i2_table`, a root
    predating W19 holding an I2 berry refuses by HISTORICAL_I2_NATURE_UNAVAILABLE); the complete Wave 4 layout also
    gains W06's ten lock leaves as neutral (refused by name where two answerers' order is unknown), and so does every
    layout below; the complete W12 layout also gains W16's Stockpile layers as zero; the complete W08 layout also gains
    W12's action count as zero; the complete W05 layout also gains W08's five leaves as empty; the complete W13 layout
    also gains W05's saved multihit copy as zero; the complete W03b layout also gains W13's saved residual_ties copy as
    zero; the complete W04 layout also gains W03b's saved random_power copy as zero; the complete layout before W04 also
    gains its four side-condition counters as zero; missing switch-queue suspension leaves are filled as inactive (-1,
    False); missing saved chance operands (layouts before the Shed Skin bank) decode only on a closed turn. Any other
    field set refuses."""
    if consumed is None and i2_table is not None:
        consumed = getattr(i2_table, 'consumed', None)
    if values.keys() in (PRE_CALLER_FIELDS, PRE_BOUNCE_ACCURACY_FIELDS, PRE_COPY_FIELDS, PRE_LAST_ITEM_FIELDS, PRE_CRIT_THIRD_FIELDS, PRE_HELD_EXTRA_FIELDS):
        refuse_unverified_i2_nature(values, i2_table)
    if values.keys() == PRE_CALLER_FIELDS:
        return BattleState(**values, **no_callers())
    if values.keys() == PRE_BOUNCE_ACCURACY_FIELDS:
        return BattleState(**values, **no_bounce_accuracy(), **no_callers())
    if values.keys() == PRE_COPY_FIELDS:
        return BattleState(**values, **no_copy_leaves(), **no_bounce_accuracy(), **no_callers())
    if values.keys() == PRE_LAST_ITEM_FIELDS:
        return BattleState(**values, **historical_last_item(values, consumed), **no_copy_leaves(),
                           **no_bounce_accuracy(), **no_callers())
    if values.keys() == PRE_CRIT_THIRD_FIELDS:
        return BattleState(**values, **no_crit_third(values), **historical_last_item(values, consumed),
                           **no_copy_leaves(), **no_bounce_accuracy(), **no_callers())
    if values.keys() == PRE_HELD_EXTRA_FIELDS:
        return BattleState(**values, **no_held_extra(), **no_crit_third(values),
                           **historical_last_item(values, consumed), **no_copy_leaves(), **no_bounce_accuracy(),
                           **no_callers())
    return BattleState(**_restore_wave7_fields(values, i2_table=i2_table), **no_fury_cutter(),
                       party_order=historical_party_order(values, installations), **no_held_extra(),
                       **no_crit_third(values), **historical_last_item(values, consumed), **no_copy_leaves(),
                       **no_bounce_accuracy(), **no_callers())


def _restore_wave7_fields(values, *, i2_table=None):
    """The 108 leaves of the complete Wave 7 layout from a validated layout of that generation or older."""
    if 'nature' in values:
        refuse_unverified_i2_nature(values, i2_table)
    if values.keys() == PRE_PARTY_ORDER_FIELDS:
        return dict(values)
    if values.keys() == PRE_LOCK_ON_FIELDS:
        return dict(**values, **no_lock_on(values))
    if values.keys() == PRE_RESTRICTION_FIELDS:
        return dict(**values, **restored_restrictions(values), **no_lock_on(values))
    refuse_historical_i2(values, i2_table)
    wave7 = {**restored_restrictions(values), **no_lock_on(values)}
    if values.keys() == PRE_ITEM_PICK_FIELDS:
        return dict(**values, **no_item_pick(), **wave7)
    if values.keys() == PRE_LOCK_FIELDS:
        return dict(**values, **no_locks(values), **no_item_pick(), **wave7)
    if values.keys() == PRE_STOCKPILE_FIELDS:
        return dict(**values, **no_stockpile(), **no_locks(values), **no_item_pick(), **wave7)
    if values.keys() == PRE_ACTIVE_MOVE_ACTIONS_FIELDS:
        return dict(**values, **no_active_move_actions(), **no_stockpile(), **no_locks(values), **no_item_pick(),
                    **wave7)
    wave34567 = {**no_future_attack(), **no_active_move_actions(), **no_stockpile(), **no_locks(values),
                 **no_item_pick(), **wave7}
    if values.keys() == PRE_FUTURE_ATTACK_FIELDS:
        return dict(**values, **wave34567)
    if values.keys() == PRE_MULTIHIT_FIELDS:
        return dict(**values, **no_multihit(), **wave34567)
    if values.keys() == PRE_RESIDUAL_TIES_FIELDS:
        return dict(**values, **no_residual_ties(), **no_multihit(), **wave34567)
    if values.keys() == PRE_RANDOM_POWER_FIELDS:
        return dict(**values, **no_random_power(), **no_residual_ties(), **no_multihit(), **wave34567)
    if values.keys() == PRE_SIDE_CONDITION_FIELDS:
        return dict(**values, **no_side_conditions(), **no_random_power(), **no_residual_ties(), **no_multihit(),
                    **wave34567)
    if missing_saved_cure(values.keys()):
        return _restore_closed_state(values)
    if values.keys() != PRE_SUSPENSION_FIELDS:
        raise ValueError('literal complete actual state packet required')
    return _no_suspension_queue(values)


def _restore_closed_state(values):
    # Both layouts before the saved cure bank lack it. A closed turn has no saved
    # residual operands. The pre-Transform kernel also has no Transform state.
    # None of them has PR 2's switch-queue suspension leaves (inactive: -1, False) or W04's side-condition counters.
    if set(values) not in (PRE_CURE_FIELDS, PRE_TRANSFORM_FIELDS):
        raise ValueError('literal complete actual state packet required')
    if values['pending_residual'].any():
        raise ValueError('legacy suspended state lacks saved Shed Skin draws')
    values = dict(values)
    if set(values) == PRE_TRANSFORM_FIELDS:
        effect = values['effect_draws']
        if effect.shape != (1, 2, 4) or effect.dtype.kind not in 'iu' or np.any(effect):
            raise ValueError('legacy closed state has an invalid saved effect block')
        values['effect_draws'] = np.zeros((1, 2, 5), np.int32)
        for field in TRANSFORM_FIELDS:
            dtype = np.bool_ if field == 'transformed' else np.int32
            values[field] = np.zeros((1, *SHAPES[field]), dtype)
    return dict(**_no_suspension_queue(values), shed_skin_draws=np.zeros((1, 2), np.int32))


def decode_state(packet, layout, *, i2_table=None, installations=None, consumed=None):
    """One saved boundary as a BattleState. `installations` is read only by a layout from before W17 (restore_state); a
    current packet carries its own order, already validated. `consumed` (items.ItemTable.consumed) feeds W24's historical
    last_item provenance check when decoding a layout predating last_item."""
    values, old = _state_values(packet, layout)
    if old:
        return restore_state(values, i2_table=i2_table, installations=installations, consumed=consumed)
    refuse_unverified_i2_nature(values, i2_table)
    return BattleState(**values)


def captured_words(packet):
    if packet.get('available') is not True:
        raise ValueError(packet.get('reason', 'MISSING_ENGINE_FULL_CAPTURE'))
    shape = packet.get('shape'); packets = packet.get('packets')
    if (type(shape) is not list or len(shape) != 3 or shape[1:] != [64, 16]
            or type(shape[0]) is not int or not 0 < shape[0] <= 1024
            or type(packets) is not list or len(packets) != shape[0]):
        raise ValueError('actual bounded FULL packet shape required')
    words = np.zeros(shape, np.int32); valid = np.zeros(shape[:2], bool); more = np.zeros(shape[0], bool)
    for index, packet in enumerate(packets):
        mask = np.asarray(packet['valid']); rows = np.asarray(packet['words'])
        if mask.dtype != np.bool_ or mask.shape != (64,) or type(packet['more']) is not bool:
            raise ValueError('actual FULL masks required')
        if rows.size == 0: rows = np.empty((0, 16), np.int32)
        if (rows.shape != (int(mask.sum()), 16) or rows.dtype.kind not in 'iu'
                or np.any(rows < -2**31) or np.any(rows >= 2**31)):
            raise ValueError('actual integer FULL words required')
        words[index, mask] = rows; valid[index] = mask; more[index] = packet['more']
    return original.engine_words(words, valid, more)


def observation_arrays(values):
    """Decode the original five device dtypes lost by JSON, never re-encode."""
    if set(values) != set(original.SHAPES): raise ValueError('exact five saved tensors required')
    result = {}
    for name, shape in original.SHAPES.items():
        value = np.asarray(values[name]); mask = name.endswith('mask')
        kind = 'b' if mask else 'iu' if name != 'numeric_features' else 'iuf'
        if value.shape != shape or value.dtype.kind not in kind or not np.isfinite(value).all():
            raise ValueError('saved tensor type/shape changed:'+name)
        if kind == 'iu' and (np.any(value < 0) or np.any(value >= 2**31)):
            raise ValueError('saved categorical int32 range changed')
        result[name] = value.astype(np.bool_ if mask else np.int32 if kind == 'iu' else np.float32)
    return original._arrays(result, device=True)


class OwnerReference:
    """Original writer continuation and original incremental PythonBackend."""
    def __init__(self, catalog, config, *, owner, root_id, seed):
        self.catalog, self.owner, self.root_id, self.seed = catalog, owner, root_id, seed
        self.wire = public_wire.WireState(); self.poisoned = False
        self.history = []; self.request_count = 0; self.last_request = None
        self.prefix = hashlib.sha256(); self.backend = None; self.backend_error = None
        try:
            self.contract = owning_python_reference.ActorContract.champion()
            self.backend = owning_python_reference.PythonBackend(self.contract, config=config,
                battle_id=f'gameplay-{root_id}', owner=owner, stream_id=root_id)
        except Exception as error:
            self.backend_error = str(error)

    def append(self, lines, *, constructor=False):
        if any(type(line) is not str for line in lines): raise ValueError('literal owner lines required')
        # Validate ownership/visibility before retaining or ingesting anything.
        owning_python_reference._lines([*self.history, *lines], self.owner)
        self.history.extend(lines)
        for line in lines:
            self.prefix.update((line+'\n').encode())
            if line.startswith('|request|'):
                self.last_request = line; self.request_count += 1
        if self.backend is not None and self.backend_error is None:
            try:
                self.backend.ingest(lines)
            except Exception as error: self.backend_error = str(error)
        start = next((i for i, line in enumerate(lines) if line.startswith('|switch|')), len(lines)) if constructor else 0
        kinds, private, refused, words = Counter(), Counter(), [], []
        for offset, line in enumerate(lines[start:], start):
            kind = original.line_kind(line)
            if kind == 'request': private[kind] += 1; continue
            kinds[kind] += 1
            try:
                if self.poisoned: raise ValueError('PRIOR_REFERENCE_PROJECTION_REFUSAL')
                self.wire, packet = public_wire.project_line(self.wire, line, **v4_encoder.wire_kwargs(self.catalog))
                # Preserve the exact original integer words, while converting
                # NumPy scalar storage to JSON's native scalar representation.
                words.extend(event.words().tolist() for event in packet.events)
            except ValueError as error:
                self.poisoned = True
                refused.append(dict(kind=kind, offset=offset, reason=str(error),
                    line_sha256=hashlib.sha256(line.encode()).hexdigest()))
        if constructor and start == len(lines):
            self.poisoned = True; refused.append(dict(kind='MISSING_INITIAL_SWITCH', reason='no Native arrival'))
        return dict(words=None if self.poisoned else words, raw_kinds=dict(kinds),
            refused_lines=refused, private_request_lines=dict(private),
            literal_owner_lines_sha256=original._sha(lines))

    def observation(self):
        if self.backend_error is not None or self.backend is None or self.last_request is None:
            raise ValueError(self.backend_error or 'MISSING_OWN_REQUEST')
        snapshot = owning_python_reference.OwnerSnapshot(self.contract.namespace,
            f'gameplay-{self.root_id}', self.owner, self.seed, self.root_id, 0,
            tuple(self.history), self.prefix.hexdigest(), self.request_count, self.last_request)
        observation, _ = self.backend.encode(snapshot)
        return {name:getattr(observation, name) for name in original.SHAPES}

    def close(self):
        if self.backend is not None: self.backend.close()


def _bad_cell_diagnostics(actual, expected, delta, *, limit=4096):
    """Retain exact existing operands, without encoding or inferring cells.

    The five fixed v4 tensors have at most4034 cells. The default bounds all
    possible mismatches; a smaller explicit limit still retains full counts.
    """
    if type(limit) is not int or not 0 < limit <=4096:
        raise ValueError('positive bounded bad-cell record limit required')
    cells=[];total=0
    for name in original.SHAPES:
        mask=(delta>1e-6) if name=='numeric_features' else actual[name]!=expected[name]
        indices=np.argwhere(mask);total+=len(indices)
        for index in indices[:max(0,limit-len(cells))]:
            coordinate=tuple(int(i)for i in index)
            row=dict(tensor=name,index=list(coordinate),gpu=actual[name][coordinate].item(),
                python=expected[name][coordinate].item())
            if name=='numeric_features':row['absolute_error']=float(delta[coordinate])
            cells.append(row)
    return dict(status='AVAILABLE',schema='pokezero.gameplay.bad_cells.v1',limit=limit,total=total,
        recorded=len(cells),truncated=total>len(cells),cells=cells,
        scope='Original single reference observation and saved GPU operands; no second encoding or missing-cell inference.')


def compare_owner(boundary, side, reference, owner_reference, *, eligible, record_bad_cells=False):
    refusal = list(reference['refused_lines']); actual = None
    try: actual = captured_words(boundary['full'][side])
    except (ValueError, KeyError, TypeError) as error:
        refusal.append(dict(kind='ENGINE_FULL_CAPTURE', reason=str(error)))
    status = 'UNKNOWN'
    if eligible and not refusal and reference['words'] is not None:
        status = 'MATCH' if actual == reference['words'] else 'MISMATCH'
    result = dict(status=status, reference=reference, refusals=refusal,
        columns=dict(status='UNKNOWN', reason='STATE_NOT_AGREED' if not eligible else 'OBSERVATION_NOT_ADMITTED'),
        engine_words_sha256=None if actual is None else original._sha(actual),
        reference_words_sha256=None if reference['words'] is None else original._sha(reference['words']))
    if status == 'MISMATCH':
        words = reference['words']
        at = next((i for i, (a, b) in enumerate(zip(actual, words)) if a != b), min(len(actual), len(words)))
        result['first_difference'] = dict(index=at, engine=actual[at] if at < len(actual) else None,
            showdown=words[at] if at < len(words) else None)
    observation = boundary['observations'][side]
    if eligible and not refusal and observation.get('admitted') is True:
        try:
            a = observation_arrays(observation['arrays'])
            b = original._arrays(owner_reference.observation(), device=False)
            delta = np.abs(a['numeric_features'].astype(np.float64)-b['numeric_features'])
            result['columns'] = dict(status='COMPARED', numeric_bad=(delta > 1e-6).sum(axis=0).tolist(),
                numeric_max=delta.max(axis=0).tolist(),
                categorical_bad=(a['categorical_ids'] != b['categorical_ids']).sum(axis=0).tolist(),
                other_bad={k:int(np.count_nonzero(a[k] != b[k])) for k in
                    ('token_type_ids', 'attention_mask', 'legal_action_mask')})
        except Exception as error:
            result['columns'] = dict(status='UNKNOWN', reason='OWNING_PYTHON_REFERENCE_REFUSED', detail=str(error))
        if record_bad_cells and result['columns']['status']=='COMPARED':
            try:
                result['columns']['bad_cells']=_bad_cell_diagnostics(a,b,delta)
            except Exception as error:
                # A diagnostic failure must not hide original compared/bad cells.
                result['columns']['bad_cells']=dict(status='UNAVAILABLE',error_type=type(error).__name__,detail=str(error))
    return result


def owner_refusal(lines, error):
    """One failed owning reference cannot erase the other measured view."""
    return dict(status='UNKNOWN',
        reference=dict(raw_kinds=dict(Counter(original.line_kind(line) for line in lines
            if original.line_kind(line) != 'request'))),
        refusals=[dict(kind='OWNER_REFERENCE_REFUSAL', reason=str(error))],
        columns=dict(status='UNKNOWN', reason='OWNER_REFERENCE_REFUSAL'))


def state_differences(boundary, snapshot, env, original_parties, vocabulary, layout, *, installations=None):
    state = decode_state(boundary['state'], layout, installations=installations)
    # The original represented-state comparison's full initial contract is
    # reused at EVERY boundary: all12 HP/maxHP/status/faints/stats/boosts/
    # ability/item/move/PP + active identities + weather. Not PRNG equality.
    differences = fidelity.compare(state, snapshot, original_parties, vocabulary, initial=True)
    # Dynamic types are additional literal physical state, not an encoder
    # overlay or inferred species fact. Earlier captures omitted this field;
    # they retain their original predicate and cannot be retagged by this one.
    _, parties, _ = fidelity.native_view(snapshot, original_parties, vocabulary)
    names = vocabulary['types']
    for side in (0, 1):
        for slot, mon in enumerate(parties[side]):
            native = mon.get('types')
            if (type(native) is not list or not 1 <= len(native) <= 2
                    or any(type(value) is not str or not value for value in native)):
                raise ValueError('literal Native dynamic types required; earlier captures retain their original scope')
            expected = [fidelity.toid(value) for value in native]
            pair = np.asarray(state.types)[0, side, slot]
            if (pair.shape != (2,) or any(not 0 <= int(value) < len(names) for value in pair)
                    or not int(pair[0]) or any(value not in names[1:] for value in expected)):
                raise ValueError('literal dynamic type namespace differs')
            actual = [names[int(value)] for value in pair if int(value)]
            if actual != expected:
                differences.append(dict(field=f'{side}:{slot}:types', gpu=actual, showdown=expected))
    requested = [f'p{i+1}' for i, value in enumerate(boundary['requested']) if value]
    native_requested = list(env.requested_players())
    if requested != native_requested:
        differences.append(dict(field='requested_players', gpu=requested, showdown=native_requested))
    terminal = env.terminal(); done = bool(state.done[0])
    if done != (terminal is not None):
        differences.append(dict(field='terminal', gpu=done, showdown=terminal is not None))
    elif done:
        winner = {'p1':0, 'p2':1, None:2}[terminal.winner]
        if terminal.capped or winner != int(state.winner[0]):
            differences.append(dict(field='winner_or_cap', gpu=int(state.winner[0]), showdown=[winner, terminal.capped]))
    return differences


def native_evidence(snapshot, env):
    """Literal original fields read by the comparison; no derived mechanics."""
    battle = snapshot.bridge_snapshot['battle']
    fields = ('hp','maxhp','status','fainted','storedStats','boosts','ability','item','moveSlots','types')
    sides = [dict(pokemon=[dict(set={'species':mon['set']['species']},
        **{key:mon[key] for key in fields}) for mon in side['pokemon']]) for side in battle['sides']]
    terminal = env.terminal()
    value = dict(battle=dict(sides=sides,field={'weather':battle['field']['weather']},turn=battle.get('turn')),
        requested_players=list(env.requested_players()),
        terminal=None if terminal is None else dict(winner=terminal.winner,capped=terminal.capped),
        original_snapshot_sha256=original._sha(snapshot.bridge_snapshot))
    # Freeze the literal subset while the live Native boundary is unchanged.
    return json.loads(json.dumps(value,allow_nan=False))


def native_actions(env, snapshot, selected, original_parties):
    """Map literal selected semantics through original Native legal choices."""
    players = tuple(f'p{i+1}' for i, value in enumerate(selected) if value['requested'])
    if tuple(env.requested_players()) != players: raise ValueError('REQUESTED_PLAYERS_DIVERGED')
    battle = snapshot.bridge_snapshot['battle']; result = {}
    for side, player in enumerate(('p1', 'p2')):
        if player not in players: continue
        wanted = selected[side]; matches = []
        local = env._state_for_player(player)
        request = snapshot.latest_requests[player]
        for action, legal in enumerate(env.legal_actions(player)):
            if not legal: continue
            kind, number = showdown_choice_for_action(local, action).split(); index = int(number)-1
            if kind == 'move' and wanted['kind'] == 'move':
                identity = fidelity.canonical(fidelity.toid(request['active'][0]['moves'][index]['id']))
                if identity == fidelity.canonical(fidelity.toid(wanted['move'])): matches.append(action)
            elif kind == 'switch' and wanted['kind'] == 'switch':
                identity = fidelity.toid(battle['sides'][side]['pokemon'][index]['set']['species'])
                physical = wanted['physical']
                if type(physical) is int and 0 <= physical < 6 and identity == original_parties[side][physical]:
                    matches.append(action)
        if len(matches) != 1: raise ValueError('SELECTED_SEMANTIC_ACTION_NOT_UNIQUE_OR_LEGAL:'+player)
        result[player] = matches[0]
    if not result: raise ValueError('NO_REFERENCE_REQUEST')
    return result


class Reducer:
    def __init__(self, roots):
        self.roots = roots; self.states = Counter(); self.streams = Counter(); self.refusals = Counter()
        self.raw = Counter(); self.native = Counter(); self.views = 0; self.eligible = 0; self.columns = 0
        self.nb = np.zeros(132, np.int64); self.cb = np.zeros(41, np.int64); self.maximum = np.zeros(132)
        self.unknown_columns = Counter(); self.decisions = 0
        self.other_bad = Counter()

    def add(self, row):
        self.decisions += 1; self.views += 2; eligible = row.get('state_status') == 'AGREE'
        self.states[row.get('state_status', 'UNKNOWN')] += 1
        self.raw.update(str(word[0]) for word in (row.get('engine_raw') or {}).get('words', []))
        for side in (0, 1):
            owner = row.get('owners', [{}]*2)[side]
            self.native.update(owner.get('reference', {}).get('raw_kinds', {}))
            self.refusals.update(item['kind'] for item in owner.get('refusals', []))
            if eligible:
                self.eligible += 1; self.streams[owner.get('status', 'UNKNOWN')] += 1
            columns = owner.get('columns', {}) if eligible else {}
            if columns.get('status') == 'COMPARED':
                nb, cb, maximum = (np.asarray(columns[k]) for k in ('numeric_bad', 'categorical_bad', 'numeric_max'))
                if (nb.shape != (132,) or cb.shape != (41,) or maximum.shape != (132,)
                        or nb.dtype.kind not in 'iu' or cb.dtype.kind not in 'iu' or np.any(maximum < 0)
                        or not np.isfinite(maximum).all() or np.any((nb < 0)|(nb > 23)) or np.any((cb < 0)|(cb > 23))):
                    raise ValueError('original173 column reduction shape/range required')
                self.columns += 1; self.nb += nb.astype(np.int64); self.cb += cb.astype(np.int64)
                self.maximum = np.maximum(self.maximum, maximum)
                self.other_bad.update(columns.get('other_bad', {}))
            else: self.unknown_columns[columns.get('reason', 'STATE_NOT_AGREED')] += 1

    def summary(self):
        match, mismatch, unknown = (self.streams[k] for k in ('MATCH', 'MISMATCH', 'UNKNOWN'))
        return dict(original_roots=len(self.roots), actual_engine_decisions=self.decisions,
            original_owner_decision_views=self.views, state_counts=dict(self.states),
            conditional_on_continuous_measured_state_agreement=dict(owner_views=self.eligible,
                matched=match, mismatched=mismatch, unknown=unknown,
                identified_match_rate=match/(match+mismatch) if match+mismatch else None,
                match_fraction_bounds=[match/self.eligible, (match+unknown)/self.eligible] if self.eligible else [None, None]),
            nonagreement_or_unknown_state_views=self.views-self.eligible,
            refusals_by_event_kind=dict(self.refusals), engine_raw_kind_counts=dict(self.raw),
            actual_native_line_kind_counts=dict(self.native), unknown_column_views_by_reason=dict(self.unknown_columns),
            other_tensor_mismatched_cells=dict(self.other_bad),
            numeric_columns=[dict(index=i, expected_cells=23*self.views, compared_cells=23*self.columns,
                unknown_cells=23*(self.views-self.columns), mismatched_cells=int(self.nb[i]),
                maximum_absolute_error=float(self.maximum[i]) if self.columns else None) for i in range(132)],
            categorical_columns=[dict(index=i, expected_cells=23*self.views, compared_cells=23*self.columns,
                unknown_cells=23*(self.views-self.columns), mismatched_cells=int(self.cb[i])) for i in range(41)],
            full_B4_qualified=False, fidelity_qualified=False)


def _spool(path, measured, expected_sha256, folder):
    descriptor = measured['gameplay_trace']
    if (expected_sha256 != descriptor['sha256'] or trace.digest_file(path) != expected_sha256
            or Path(path).stat().st_size != descriptor['bytes']):
        raise ValueError('original caller-bound trace bytes changed')
    roster = [dict(stream_id=row['stream_id'], team_indices=row['team_indices']) for row in measured['cohort']]
    ids = [row['stream_id'] for row in roster]
    if not ids or len(ids) != len(set(ids)) or len(ids) != measured['original_denominator']:
        raise ValueError('complete unique fixed root roster required')
    if any(type(value) is not int or not 0 < value < 2**31 for value in ids):
        raise ValueError('original positive int32 stream IDs required')
    counts = dict.fromkeys(ids, 0); initials = set(); chain = '0'*64; header = end = None; last = {}; terminals = {}
    parsed_digest = hashlib.sha256()
    with Path(path).open('rb') as source:
        while raw := source.readline(MAX_RECORD_BYTES+1):
            parsed_digest.update(raw)
            if len(raw) > MAX_RECORD_BYTES or not raw.endswith(b'\n'): raise ValueError('bounded complete JSONL record required')
            row = json.loads(raw)
            if end is not None or row['previous_sha256'] != chain: raise ValueError('trace order/hash chain changed')
            chain = hashlib.sha256(raw).hexdigest(); kind, payload = row['kind'], row['payload']
            if header is None:
                if kind != 'HEADER': raise ValueError('original trace header missing')
                header = payload
                if (header['schema'] != trace.SCHEMA or header['cohort'] != roster
                        or header['runtime_binding'] != measured['runtime_binding']
                        or header['source'] != measured['source'] or header['pool_receipt'] != measured['pool_receipt']
                        or any(header[k] != measured[k] for k in ('max_requests', 'constructor_seed', 'sampling_seed'))):
                    raise ValueError('same actual measurement/source/pool/seeds required')
                continue
            if kind == 'END': end = payload; continue
            stream = payload.get('stream_id')
            if stream not in counts: raise ValueError('foreign stream in actual trace')
            if kind == 'INITIAL':
                if stream in initials or counts[stream]: raise ValueError('duplicate/migrated constructor')
                _state_values(payload['boundary']['state'], header['state_layout'])
                initials.add(stream); last[stream] = original._sha(payload['boundary'])
            elif kind == 'DECISION':
                if (stream not in initials or payload['request'] != counts[stream]
                        or payload['request'] >= header['max_requests']
                        or original._sha(payload['before']) != last[stream]):
                    raise ValueError('actual decision history gap/reorder/before-state join changed')
                before, after = payload['before'], payload['after']
                # Validate the literal historical schema here. Promotion to a
                # current state (and any missing-operand refusal) is per root.
                for boundary in (before, after): _state_values(boundary['state'], header['state_layout'])
                if (after['frame'] != before['frame']+int(payload['executed'])
                        or before['cursor']['stream_id'] != stream or after['cursor']['stream_id'] != stream):
                    raise ValueError('actual executed frame/stream join changed')
                counts[stream] += 1; last[stream] = original._sha(after)
                if payload['executed'] and not payload['invalid'] and after['state']['done'][0]:
                    terminals[stream] = dict(stream_id=stream,frame=after['frame'],executed=True,invalid=False,
                        core_admitted=after['core_admitted'],done=after['state']['done'][0],winner=after['state']['winner'][0],
                        terminal_closeout=after['terminal_closeout'],
                        hp=after['state']['hp'][0],max_hp=after['state']['max_hp'][0],engine_turn=after['state']['turn'][0],
                        owner_admission=after['owners'],runtime_binding=header['runtime_binding'],source=header['source'])
            else: raise ValueError('unknown trace record')
            with (folder/str(stream)).open('ab') as target: target.write(raw)
    if (parsed_digest.hexdigest() != expected_sha256 or header is None or end is None or end['cohort'] != measured['cohort']
            or {int(k):v for k,v in end['written'].items()} != counts
            or end['attempts'] != {str(k):v for k,v in descriptor['attempts'].items()}):
        raise ValueError('original trace completion/count binding missing')
    if descriptor['complete']:
        recorded = {row['stream_id']:row for row in descriptor['terminals']}
        completed = {row['stream_id'] for row in measured['cohort'] if row['status'] == 'COMPLETED'}
        if recorded != terminals or completed != set(terminals):
            raise ValueError('COMPLETED needs the same literal executed terminal/winner/HP/admission evidence')
    return header, counts


def compare_trace(measured, path, pool, catalog, *, expected_trace_sha256, native_seed_start,
                  showdown_root, node, env_config, original_ivs, out_path, record_bad_cells=False):
    """EXPLICIT new prospective Native cohort; one root/process at a time."""
    reference_start=time.perf_counter_ns()
    ids = [row['stream_id'] for row in measured['cohort']]
    if type(native_seed_start) is not int or not 0 <= native_seed_start < native_seed_start+len(ids) <= 2**31:
        raise ValueError('finite declared original Native seed bank required')
    receipt = original.source_provenance._pool(pool, rehash=True)
    if (receipt['pool_sha256'] != measured['pool_receipt']['pool_sha256']
            or pool.metadata()['vocabulary'] is None or original_ivs.pool_sha256 != measured['pool_receipt']['pool_sha256']):
        raise ValueError('same original pool/IV archive required')
    out_path = Path(out_path); reducer = Reducer(ids); roots = []
    with tempfile.TemporaryDirectory(prefix='gameplay-spool-', dir=out_path.parent) as temporary:
        folder = Path(temporary); header, counts = _spool(path, measured, expected_trace_sha256, folder)
        with out_path.open('x') as output:
            for ordinal, cell in enumerate(measured['cohort']):
                stream = cell['stream_id']; env = None; references = []; stopped = None; continuous = True
                owner_errors = [None, None]
                processed = 0
                root = dict(stream_id=stream, native_seed=native_seed_start+ordinal, native_started=False,
                    engine_status=cell['status'], trace_decisions=counts[stream])
                source = folder/str(stream)
                try:
                    if not source.exists(): raise ValueError('MISSING_ACTUAL_CONSTRUCTOR_CAPTURE')
                    records = source.open('r')
                    with records:
                        first = json.loads(next(records))['payload']; initial = first['boundary']
                        # INITIAL is the trace's constructor record (_spool admits exactly one, before any decision), so a
                        # layout from before W17 has a proved empty installation history here and nowhere later.
                        state = decode_state(initial['state'], header['state_layout'], installations=FRESH_CONSTRUCTION)
                        parties = original.pool_sets(pool, cell['team_indices'], state.gender[0], state.happiness[0], original_ivs=original_ivs)
                        packed = original.pack_sets(parties, showdown_root=showdown_root, node=node)
                        original_parties = [[fidelity.toid(mon['species']) for mon in party] for party in parties]
                        # Restored historical states also have quick_claw_draw. Only the original tape proves a roll.
                        decisions = (json.loads(raw)['payload'] for raw in records)
                        first_decision = next(decisions, None)
                        coupling=ChanceControl(folder/f'native-{stream}',env_config,
                            first_chance=first_decision['chance'] if first_decision is not None else None)
                        env = original.OwningShowdownEnv(coupling.config); root['native_started'] = True
                        env.reset_pool_sets(packed, seed=native_seed_start+ordinal)
                        initial_audit=coupling.initialized();root['initial_chance_audit']=initial_audit
                        initial_unknown=any(row['kind']in('UNRESOLVED','INITIAL_RANDOM')for row in initial_audit)
                        root['exact_pool_sets_sha256'] = original._sha(parties)
                        snapshot = env.snapshot()
                        evidence = native_evidence(snapshot,env)
                        output.write(json.dumps(dict(kind='INITIAL',stream_id=stream,native_seed=root['native_seed'],
                            native_compared_state=evidence,native_owner_lines=[list(lines) for lines in env.owner_transcripts]),sort_keys=True)+'\n')
                        output.flush()
                        differences = state_differences(initial, snapshot, env, original_parties, pool.metadata()['vocabulary'], header['state_layout'], installations=FRESH_CONSTRUCTION)
                        continuous = not differences and not initial_unknown
                        root.update(initial_state_status='UNKNOWN' if initial_unknown else 'AGREE' if continuous else 'DIVERGE', initial_state_differences=differences)
                        references = [None, None]
                        offsets = [len(lines) for lines in env.owner_transcripts]
                        for side in (0,1):
                            try:
                                references[side] = OwnerReference(catalog, env_config, owner=f'p{side+1}', root_id=stream, seed=root['native_seed'])
                                references[side].append(list(env.owner_transcripts[side]), constructor=True)
                            except Exception as error:
                                owner_errors[side] = str(error)
                        root['initial_owner_reference_errors'] = list(owner_errors)
                        for captured in chain(() if first_decision is None else (first_decision,), decisions):
                            row = dict(stream_id=stream, request=captured['request'],
                                state_status='UNKNOWN', owners=[{},{}], engine_raw=captured['after']['raw'])
                            try:
                                if stopped: raise ValueError('PRIOR_NATIVE_REFUSAL:'+stopped)
                                # Request 0's before-state is that constructor record (_spool joins their digests).
                                fresh = FRESH_CONSTRUCTION if captured['request'] == 0 else None
                                pre = state_differences(captured['before'], snapshot, env, original_parties, pool.metadata()['vocabulary'], header['state_layout'], installations=fresh)
                                row['native_before_state_sha256'] = original._sha(evidence)
                                actions = native_actions(env, snapshot, captured['selected'], original_parties)
                                row['actual_native_actions'] = actions
                                row['chance_control']=coupling.begin(captured,header['state_layout'],installations=fresh)
                                try:
                                    env.step(actions)  # ORIGINAL actual Native advancement, exactly once
                                finally:
                                    row['chance_audit']=coupling.end()
                                snapshot = env.snapshot()
                                evidence = native_evidence(snapshot,env)
                                post = state_differences(captured['after'], snapshot, env, original_parties, pool.metadata()['vocabulary'], header['state_layout'])
                                unresolved=any(item['kind']in('UNRESOLVED','INITIAL_RANDOM')for item in row['chance_audit'])
                                eligible = continuous and not pre and not post and captured['executed'] and not unresolved
                                row.update(state_status='UNKNOWN' if unresolved else 'AGREE' if eligible else 'DIVERGE', before_state_differences=pre,
                                    after_state_differences=post, prior_state_agreement=continuous,
                                    native_compared_state=evidence,
                                    native_owner_lines=[list(lines[offset:]) for lines, offset in zip(env.owner_transcripts, offsets)])
                                continuous = continuous and not pre and not post and not unresolved
                                for side in (0,1):
                                    try:
                                        if owner_errors[side] is not None:
                                            raise ValueError('PRIOR_OWNER_REFERENCE_REFUSAL:'+owner_errors[side])
                                        projected = references[side].append(row['native_owner_lines'][side])
                                        row['owners'][side] = compare_owner(captured['after'], side, projected, references[side], eligible=eligible,record_bad_cells=record_bad_cells)
                                    except Exception as error:
                                        if owner_errors[side] is None: owner_errors[side] = str(error)
                                        row['owners'][side] = owner_refusal(row['native_owner_lines'][side], error)
                                    if unresolved:
                                        row['owners'][side]['refusals'].append(dict(kind='UNRESOLVED_CHANCE',reason='original coupling audit'))
                                        row['owners'][side]['columns']=dict(status='UNKNOWN',reason='UNRESOLVED_CHANCE')
                                offsets = [len(lines) for lines in env.owner_transcripts]
                            except Exception as error:
                                stopped = str(error); continuous = False
                                row['error'] = dict(type=type(error).__name__, message=stopped)
                                row['owners'] = [dict(status='UNKNOWN', refusals=[dict(kind='NATIVE_ADVANCEMENT_REFUSAL', reason=stopped)],
                                    columns=dict(status='UNKNOWN', reason='NATIVE_ADVANCEMENT_REFUSAL')) for _ in (0,1)]
                                row['native_owner_lines'] = [list(lines[offset:]) for lines, offset in zip(env.owner_transcripts, offsets)]
                                for side in (0,1):
                                    row['owners'][side]['reference'] = dict(raw_kinds=dict(Counter(original.line_kind(line)
                                        for line in row['native_owner_lines'][side] if original.line_kind(line) != 'request')))
                                offsets = [len(lines) for lines in env.owner_transcripts]
                            reducer.add(row); processed += 1
                            output.write(json.dumps(row, sort_keys=True, allow_nan=False)+'\n'); output.flush()
                except OSError:
                    raise  # An output transport failure cannot be a scientific row.
                except Exception as error:
                    root['error'] = dict(type=type(error).__name__, message=str(error))
                    if source.exists():
                        with source.open() as remaining:
                            next(remaining)
                            for raw in remaining:
                                captured = json.loads(raw)['payload']
                                if captured['request'] < processed: continue
                                row = dict(stream_id=stream, request=captured['request'], state_status='UNKNOWN',
                                    engine_raw=captured['after']['raw'], owners=[dict(status='UNKNOWN',
                                        refusals=[dict(kind='NATIVE_CONSTRUCTOR_REFUSAL', reason=str(error))]) for _ in (0,1)])
                                reducer.add(row); output.write(json.dumps(row, sort_keys=True)+'\n')
                finally:
                    for reference in references:
                        if reference is None: continue
                        try: reference.close()
                        except Exception as error: root['python_close_error'] = str(error)
                    if env is not None:
                        try: env.close()
                        except Exception as error: root['close_error'] = str(error)
                missing = int(measured['gameplay_trace']['attempts'].get(str(stream), measured['gameplay_trace']['attempts'].get(stream, 0)))-counts[stream]
                if missing < 0: raise ValueError('negative missing decision count')
                for request in range(counts[stream], counts[stream]+missing):
                    row = dict(stream_id=stream, request=request, state_status='UNKNOWN', owners=[dict(status='UNKNOWN',
                        refusals=[dict(kind='ENGINE_TRACE_CAPTURE_MISSING', reason='bounded/failed capture')]) for _ in (0,1)])
                    reducer.add(row); output.write(json.dumps(row, sort_keys=True)+'\n')
                roots.append(root)
    return dict(schema=SCHEMA, trace_sha256=expected_trace_sha256, runtime_binding=measured['runtime_binding'],
        pool_sha256=measured['pool_receipt']['pool_sha256'], native_seed_start=native_seed_start,
        roots=roots, decisions_artifact=dict(path=str(out_path), sha256=trace.digest_file(out_path)),
        reference_elapsed_seconds=(time.perf_counter_ns()-reference_start)/1e9,
        existing_chance_hook_sources={name:trace.digest_file(Path(__file__).with_name(name))for name in('fidelity_bridge.mjs','chance_hooks.cjs')},
        summary=reducer.summary(), full_B4_qualified=False,
        scope='GAMEPLAY_ONLY; actual same actions and literal original ChanceInputs through existing fidelity coupling; unmapped roles UNKNOWN. Full existing represented-state fields plus requested/terminal, not internal RNG/volatile/counter/queue equivalence. Continuous disagreement never counted as a stream bug. Original173 public Python encoder, no model or JAX replay. Reference/capture costs are separate from throughput.')


def main(argv=None):
    """Explicit prospective collector; no default invocation or old-root retry."""
    import argparse
    from .finite_stream_comparison_saved import champion_env_config
    from pokezero.randbat import load_gen3_randbat_source_cached
    from pokezero.dex import load_showdown_dex_cached
    from pokezero.recorded_mirror_roots import CHAMPION_CONTRACT
    from pokezero.category_vocab import CategoryVocabulary
    from . import public_belief, source_provenance
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('measurement','trace','team-pool','vocabulary','showdown-root','out','decisions-out'):
        parser.add_argument('--'+name, required=True, type=Path)
    for name in ('measurement-sha256','trace-sha256'):
        parser.add_argument('--'+name, required=True)
    parser.add_argument('--native-seed-start', type=int, required=True)
    parser.add_argument('--record-bad-cells',action='store_true')
    parser.add_argument('--node', default='node'); args=parser.parse_args(argv)
    if args.out.exists() or args.decisions_out.exists(): raise FileExistsError('exclusive comparison outputs required')
    raw = args.measurement.read_bytes()
    if hashlib.sha256(raw).hexdigest() != args.measurement_sha256:
        raise ValueError('original caller-bound measurement bytes changed')
    measured = json.loads(raw); values=json.loads(args.vocabulary.read_text())
    vocabulary=CategoryVocabulary(tuple(values['tokens']), values['oov_buckets'], values['aliases'])
    masks=CHAMPION_CONTRACT['feature_masks']
    from .public_moves import checkout_simulator_revision
    catalog=v4_encoder.compile_encoder(public_belief.compile_source(load_gen3_randbat_source_cached(args.showdown_root)),
        load_showdown_dex_cached(args.showdown_root), vocabulary,
        simulator_revision=checkout_simulator_revision(args.showdown_root),checkpoint_sha256=values['checkpoint_sha256'], feature_masks=masks)
    config=champion_env_config(showdown_root=args.showdown_root,node=args.node,vocabulary=vocabulary,masks=masks)
    pool=source_provenance.load_constructor_pool(args.team_pool)
    ivs=original.load_original_ivs(args.team_pool,pool,expected_pool_sha256=measured['pool_receipt']['pool_sha256'])
    result=compare_trace(measured,args.trace,pool,catalog,expected_trace_sha256=args.trace_sha256,
        native_seed_start=args.native_seed_start,showdown_root=args.showdown_root,node=args.node,
        env_config=config,original_ivs=ivs,out_path=args.decisions_out,record_bad_cells=args.record_bad_cells)
    result['measurement_sha256']=args.measurement_sha256
    with args.out.open('x') as output: json.dump(result,output,sort_keys=True,allow_nan=False)
    print(json.dumps(result['summary'],sort_keys=True)); return 0


if __name__=='__main__': raise SystemExit(main())
