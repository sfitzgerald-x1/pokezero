"""Fail-closed complete represented-state correspondence, not fidelity evidence.

Native Gen3 source layout: poke-engine 0.0.47 plus the bound PokeZero stack.
All 12 Pokemon are constructed explicitly. Raw states remain attached to every
result. A refusal is a panel outcome, not permission to replace that root.

The native wrapper recomputes conditional mechanics on EVERY Into<State> and
does not expose/serialize damage_dealt. Completed ordinary boundaries have no
pending cross-action carry; suspended boundaries require a separate interface.
Natural sleep/confusion/Encore elapsed-hazard counters are not a bijection to
JAX sampled remaining durations. This module names that gap; it does not erase
the latent duration or declare either representation structurally impossible.
"""
from __future__ import annotations

from dataclasses import dataclass
from importlib import import_module
import hashlib
import json
import math
import operator
import struct
from typing import Any

from pokezero import replay_rules
from pokezero.replay_rules import engine_rules


# Gen 3 batch W04 (reviewer ruling T2): the four side-condition counters ([B,2] int32 each, state.py) map fail-closed.
# The native side_conditions fields exist (CONDITIONS below; the native wire reads them, and a nonzero one is refused
# there as NATIVE_UNREPRESENTED_CONDITION); their duration correspondence is not implemented, so it is never guessed.
SIDE_CONDITION_FIELDS = ("reflect_counter", "light_screen_counter", "safeguard_counter", "mist_counter")
SIDE_CONDITION_REASON = ("Gen 3 side-condition durations are not yet validated by the native correspondence. "
    "Refuse any nonzero Reflect, Light Screen, Safeguard or Mist counter.")
SIDE_CONDITION_MAX = 5   # the counters' domain 0..5 (each condition's duration, state.py; side_conditions.DURATION)
# Gen 3 batch W03b (WIRE-RULINGS X10, W03b condition 2): the saved suspended-turn copy of the random_power stream ([B,2]
# int32, state.py). An external chance address like shed_skin_draws: future-reused while suspended (where this ordinary
# mapper refuses the root anyway), otherwise an inactive consumed draw. A historical state without the leaf maps.
RANDOM_POWER_FIELD = "random_power_draws"
# Gen 3 batch W13 (WIRE-RULINGS X12, M09b; W13 condition 10): the saved suspended-turn copy of the residual_ties stream
# ([B,8] int32, bound 2, state.py), the same policy as RANDOM_POWER_FIELD: future-reused while suspended (where this
# ordinary mapper refuses the root anyway), otherwise an inactive consumed draw. A historical state without it maps.
# The three volatile bits it orders: ROOTED (bit 3) is VOLATILES' native "ingrain" below; NIGHTMARE (bit 18) and CURSED
# (bit 19) have no entry there, so a live one is refused by the existing UNMAPPED_VOLATILE_BITS gap (never guessed).
RESIDUAL_TIES_FIELD = "residual_tie_draws"
# Gen 3 batch W05 (WIRE-RULINGS M01.R5, condition 9): the saved suspended-turn copy of the multihit stream ([B,2,20]
# int32, state.py). The same policy as RANDOM_POWER_FIELD: future-reused while suspended (where this ordinary mapper
# refuses the root anyway), otherwise an inactive consumed draw. A historical state without the leaf maps.
MULTIHIT_FIELD = "multihit_draws"
# Gen 3 batch W08 (M07): the futuremove slot leaves ([B,2] int32, state.py; future_source -1 none) and the saved
# suspended-turn copy of the delayed_accuracy stream. The native future_sight slot exists, but its correspondence (the
# stored damage, the source identity and the duration) is not implemented, so a live slot is refused, never guessed.
FUTURE_SLOT_FIELDS = ("future_counter", "future_move", "future_damage", "future_source")
FUTURE_SLOT_REASON = ("Gen 3 Future Sight / Doom Desire slot conditions are not yet validated by the native "
    "correspondence. Refuse any nonzero future_counter.")
FUTURE_SLOT_DEFAULTS = {"future_counter": 0, "future_move": 0, "future_damage": 0, "future_source": -1}
DELAYED_ACCURACY_FIELD = "delayed_accuracy_draws"
# Gen 3 batch W12 (M11b.R2; g07_volatile_bits.md row 91): pokemon.activeMoveActions of each side's active ([B,2] int32,
# state.py). Only Fake Out's onTry reads it (data/moves.ts:5102-5107). The native correspondence has no count: its Fake
# Out legality is the side's last_used_move, which an immobilised turn (a runMove with no move recorded) leaves at the
# switch. So a nonzero count beside a Fake Out its active can use refuses (W04 T2 pattern); with no reachable Fake Out the
# count is inert (switch-in resets it, and Transform / callers are refused as DYNAMIC_INVENTORY). A historical state
# without the leaf maps.
ACTIVE_MOVE_ACTIONS_FIELD = "active_move_actions"
ACTIVE_MOVE_ACTIONS_REASON = ("activeMoveActions has no native representation (native Fake Out legality is last_used_move, "
    "which an immobilised runMove leaves at the switch); a nonzero count beside a usable Fake Out refuses")
# Gen 3 batch W16 (M09d): per-mon Stockpile layers ([B,2,6] int32, 0..3, state.py). The native wire has no Stockpile layer
# count (the volatile "stockpile" and its layers are not in VOLATILES), so a nonzero layer is refused by name
# (STOCKPILE_UNREPRESENTED), never dropped: dropping it would give a state with layers the same canonical future key as
# one without. All-zero maps (inactive). A historical state without the leaf maps.
STOCKPILE_FIELD = "stockpile_layers"
STOCKPILE_MAX = 3   # stockpile.MAX_LAYERS
STOCKPILE_REASON = ("Gen 3 Stockpile layers have no native correspondence. Refuse any nonzero layer.")
# Gen 3 batch W06 (WIRE-RULINGS M03): the ten M03 lock leaves
# (state.py, appended after W16's stockpile_layers, in this order). Read by NAME, never by position. A historical state
# carries none of them (it predates W06) and maps; a current one carries all ten; any other layout refuses. Their
# neutral values are 0, except bide_source, whose neutral is -1 (0 is opposing party index 0, a REAL source): a layout
# that would decode a neutral bide_source as 0 refuses. No native lock mapping is certified, so a live lock (any
# non-neutral slot, Bide or stamp leaf) refuses by name (LOCK_UNREPRESENTED), never a silent erase. lock_fatigue_draws is
# the saved suspended-turn copy of ChanceInputs.lock_fatigue ([B,2] int32, bound 4): an external chance address like
# RESIDUAL_TIES_FIELD (future-reused while suspended, where this ordinary mapper refuses the root anyway).
LOCK_SLOT_FIELDS = ("locked_move", "locked_counter", "locked_aux", "locked_stamp")      # [B,2,6,5]
LOCK_MON_FIELDS = ("bide_damage", "bide_source", "lock_clock", "charge_stamp", "recharge_stamp")   # [B,2,6]
LOCK_FATIGUE_FIELD = "lock_fatigue_draws"                                               # [B,2]
LOCK_FIELDS = ("locked_move", "locked_counter", "locked_aux", "bide_damage", "bide_source", "locked_stamp",
               "lock_clock", "charge_stamp", "recharge_stamp", LOCK_FATIGUE_FIELD)     # state.py declaration order
LOCK_NEUTRAL = {"bide_source": -1}   # every other lock leaf is neutral at 0
LOCK_FATIGUE_BOUND = 4               # transition.LOCK_FATIGUE_BOUND, restated without importing JAX
LOCK_REASON = ("Gen 3 M03 locks (lockedmove, Rollout, Ice Ball, Uproar, Bide and their stamps) have no certified native "
    "mapping. Refuse any non-neutral lock leaf.")
# Gen 3 batch W19 (wave 6; WIRE-RULINGS "W19: I2"): the saved suspended-turn copy of the item_pick stream ([B,2] int32,
# bound 60, state.py), the same policy as RANDOM_POWER_FIELD; and the immutable constructor `nature` ([B,2,6] int32 nature
# vocabulary id). A nonzero nature maps to the native mon's nature by name and must agree with any retained constructor
# evidence; 0 (no record) keeps the retained / default native nature exactly as before W19. A historical state without
# either leaf maps.
ITEM_PICK_FIELD = "item_pick_draws"
NATURE_FIELD = "nature"
# Gen 3 batch W10 (WIRE-RULINGS M08; P11): the three restriction leaves ([B,2,6] int32 each, state.py), all three or none.
# The native wrapper exposes a "taunt" duration (DURATIONS) but no certified correspondence for Taunt's sampled-free
# duration-2 clock, and nothing for Disable's sampled duration or its recorded id, so any nonzero value refuses (never
# guessed). Bits 20-22 (TORMENT, IMPRISON, GRUDGE) have no VOLATILES entry: a live one is refused by the existing
# UNMAPPED_VOLATILE_BITS gap. A historical state without the leaves maps.
RESTRICTION_FIELDS = ("taunt_counter", "disable_counter", "disable_move")
RESTRICTION_REASON = ("Gen 3 restriction volatiles (Taunt duration, Disable duration and recorded move id) have no "
    "certified native correspondence. Refuse any nonzero value.")
RESTRICTION_MAX = {"taunt_counter": 2, "disable_counter": 6}   # Taunt 2 (gen3 :627); Disable 2+3 (+1 not moving) = 6
# Gen 3 batch W11 (WIRE-RULINGS M09a, X8): Lock-On / Mind Reader's two per-mon leaves ([B,2,6] int32 each, state.py):
# the remaining duration 0..2 and the locked target's party index (-1 none). A live lock has no certified native
# correspondence; its LOCK_ON volatile bit (bit 13) has no VOLATILES entry, so it already refuses as an unmapped bit. The
# leaves themselves refuse whenever they are not the empty pair (0, -1). A historical state carries neither leaf (it
# predates them) and maps; a state carrying only one of the two refuses (PARTIAL_LOCK_ON_LAYOUT).
LOCK_ON_FIELDS = ("lock_on_counter", "lock_on_target")
LOCK_ON_MAX = 2   # markers.LOCK_ON_DURATION
# Gen 3 batch W17: Fury Cutter's power multiplier and remaining turns ([B,2,6] int32, state.py) have no certified native
# mapping, so a live one refuses. A historical state without the leaves maps.
FURY_CUTTER_FIELDS = ("fury_cutter_mult", "fury_cutter_turns")
# Gen 3 batch W17, gate G1 option (a): both sides' current party order is ALWAYS part of a future's identity (two states
# that differ only in it have different Beat Up futures). It is not an inactive draw. The native engine has no such
# field: the root's order is a declared, immutable carry held in the certificate's input fields, never a Side argument,
# and a native successor's order comes only from the native side's own installation evidence
# (party_order.host_native_successor), never from the JAX successor.
PARTY_ORDER_FIELD = "party_order"
DRAG_MOVES = frozenset(("roar", "whirlwind"))
# Gen 3 batch W21 (WIRE-RULINGS P8, P9): the battle-wide Quick Claw draw ([B] int32, -1 no roll, else 0..4) and the saved
# suspended-turn copy of the held_extra stream ([B,2,15] int32). held_extra_draws has MULTIHIT_FIELD's policy. The Quick
# Claw draw outlives its turn: an ordinary request overwrites it, but a replacement request still sorts with it, and the
# native state has no such field, so a live roll that could order a replacement is refused below. Historical states map.
QUICK_CLAW_FIELD, HELD_EXTRA_FIELD = "quick_claw_draw", "held_extra_draws"
# Gen 3 batch W18 (G8 binding text): the saved suspended-turn copy of the crit_third stream ([B,2,6] int32, bound 3,
# state.py), the policy of RESIDUAL_TIES_FIELD: future-reused while suspended (where this ordinary mapper refuses the root
# anyway), otherwise an inactive consumed draw. A historical state without it maps. FOCUS_ENERGY (bit 9) has no VOLATILES
# entry below, so a live one is refused by the existing UNMAPPED_VOLATILE_BITS gap (never guessed).
CRIT_THIRD_FIELD = "crit_third_draws"
# Gen 3 batch W24 (WIRE-RULINGS M10.R1-R3): the PERSISTENT per-position lastItem ([B,2] int32 item vocabulary id,
# 0 none). The native engine has no lastItem; its only reader is Recycle. So whenever Recycle is in the fixed move
# inventory (any caller that could reach Recycle otherwise is already DYNAMIC_HISTORY_CONTEXT_UNRESOLVED) the state is
# refused (LAST_ITEM_UNREPRESENTED; reviewer ruling G), unless no lastItem can exist now or be written later: the state
# carries last_item, it is 0 on both positions, and no Pokemon on either side holds an item that some handler eats or
# uses (RECYCLE_CONSUMABLE_ITEMS: held by the user, or stealable from the foe by Thief / Covet / Trick, it could be
# eaten in the future and Recycled from a lastItem the native state cannot carry). Without Recycle the leaf has no
# reader; it is bound into the complete future key (conditioned_future). A historical state without it maps only
# without Recycle.
LAST_ITEM_FIELD = "last_item"
# The items some handler eats or uses, so whose eating writes lastItem: item_transfer.CONSUMED_ITEMS, repeated here so
# this mapper imports no engine module (tests/test_gpu_engine_gen3_w24_storage.py binds the two equal).
RECYCLE_CONSUMABLE_ITEMS = frozenset((
    "lumberry", "apicotberry", "ganlonberry", "liechiberry", "petayaberry", "salacberry", "whiteherb", "mentalherb",
    "cheriberry", "chestoberry", "pechaberry", "rawstberry", "aspearberry", "persimberry", "leppaberry", "oranberry",
    "sitrusberry", "figyberry", "wikiberry", "magoberry", "aguavberry", "iapapaberry", "lansatberry", "starfberry",
    "berryjuice"))
# Gen 3 batch W26 (WIRE-RULINGS M13.R8; P5, P6, P7a, P7b). Five appended leaves, each with an explicit policy:
# - mimic_restore: a live temporary Mimic record (>= 0) has no native representation and refuses (MIMIC_RESTORE_UNREPRESENTED);
#   all -1 is the neutral value.
# - pp_ups: immutable constructor metadata with no native reader (Leppa's cap is W09's); an inactive address.
# - last_used_move / last_used_type: lastMoveUsed history, read only by Conversion 2; with Conversion 2 in the inventory a
#   nonzero record refuses (LAST_USED_HISTORY_UNREPRESENTED), otherwise an inactive address.
# - conversion_type_draws: the saved conversion_type copy, the same policy as MULTIHIT_FIELD.
# A historical state without the five leaves maps (they are legacy-optional like MULTIHIT_FIELD).
MIMIC_RESTORE_FIELD = "mimic_restore"
PP_UPS_FIELD = "pp_ups"
LAST_USED_FIELDS = ("last_used_move", "last_used_type")
CONVERSION_TYPE_FIELD = "conversion_type_draws"
W26_FIELDS = (MIMIC_RESTORE_FIELD, PP_UPS_FIELD, *LAST_USED_FIELDS, CONVERSION_TYPE_FIELD)
# Gen 3 batch W27 (WIRE-RULINGS M15.R6 / G9, X12, X13): the saved suspended-turn copy of the bounce_accuracy stream ([B,2]
# int32, bound 100, state.py, indexed by the Magic Coat holder), the same policy as RESIDUAL_TIES_FIELD. A historical state
# without it maps. The two turn-local volatile bits W27 sets (reflect_steal.SNATCH bit 23, MAGIC_COAT bit 24) have no entry
# in VOLATILES, so a live one is refused by the existing UNMAPPED_VOLATILE_BITS gap.
BOUNCE_ACCURACY_FIELD = "bounce_accuracy_draws"
# Gen 3 batch W25 (WIRE-RULINGS P14, M12.R7/R8). Mirror Move alone reads the attackedBy record, and the callers alone read
# the two streams; DYNAMIC_INVENTORY refuses every party that knows one, so a mapped root never reads any of the six.
# A historical state without the leaves maps.
ATTACK_RECORD_FIELDS = ("last_attacked_move", "last_attacker", "prev_attacked_move", "prev_attacker")
CALLER_STREAM_FIELDS = ("caller_pick_draws", "metronome_draws")

# Every field must have an explicit policy, including external chance addresses.
FIELD_POLICY = {
    **{name: "native party field" for name in (
        "species", "level", "types", "stats", "hp", "max_hp", "moves", "pp",
        "disabled", "item", "ability")},
    "base_ability": "immutable original constructor ability, retained separately from current ability",
    "base_types": "immutable original constructor types, retained separately from current types",
    "hidden_power_type": "native Hidden Power variant, not metadata alias",
    "hidden_power_power": "native60/70 variant; refuse other referenced powers",
    "happiness": "native Return102; Frustration catalog has no bound happiness parameter",
    "gender": "retained immutable -1unknown/0genderless/1male/2female; unknown permitted only under gender-insensitive inventory proof",
    "status": "native major status; natural sleep latent duration remains refused",
    "status_counter": "active Toxic quotient min(count,14); natural sleep latent convention unresolved",
    "sleep_skipped": "exact pending Rest refund; must be zero outside sleep; natural sleep convention unresolved",
    "rest_origin": "dynamic producer-owned Rest provenance; never inferred from remaining counter",
    "choice_move": "Choice Band disabled-slot representation; ambiguous locks refuse",
    "last_move": "inactive caller-identity observation; all Encore/history consumers use side-owned kind/index",
    "last_action_kind": "explicit side-owned NONE/SWITCH/MOVE/STRUGGLE; native tracking follows inventory flag",
    "last_action_index": "exact dispatch move slot or committed switch party index; -1 for NONE/STRUGGLE",
    "encore_move": "elapsed-hazard versus sampled duration unresolved while active",
    "encore_counter": "elapsed-hazard versus sampled duration unresolved while active",
    "charge_move": "single Solar Beam charge volatile only",
    "charge_counter": "one remaining Solar Beam release; other nonzero values refuse",
    "boosts": "native active side boosts; nonzero bench state refuses",
    "volatile": "explicit supported bitset; unknown bits refuse",
    "confusion_counter": "elapsed-hazard versus sampled duration unresolved while active",
    "protect_counter": "JAX denominator0/2/4/8 -> native capped exponent0/1/2/3; other live values refuse",
    "substitute_hp": "native active substitute health and volatile; absent volatile leaves only inert raw native storage",
    "active": "native party index",
    "entry_pending": "unresolved initial events refuse; never silently initialize",
    "active_turns": "completed ordinary boundary age, next action increments before use",
    "trapped": "native force_trapped",
    "trap_source": "active opposing source association; dangling/bench links refuse",
    "forced_switch": "derived request; native force_switch specifically means deferred residual",
    "baton_pass": "live suspended action boundary refuses with raw state retained",
    "queued_actor": "live suspended action boundary refuses with raw state retained",
    "queued_actions": "future-reused while suspended; otherwise stale inactive values",
    "queued_stall": "future-reused while suspended; otherwise stale inactive values",
    "pending_residual": "future-reused conditional chance/queue interface unresolved",
    "residual_draws": "future-reused while suspended; otherwise consumed inactive draws",
    "phazing_draws": "future-reused while suspended; otherwise consumed inactive draws",
    "secondary_draws": "future-reused while suspended; otherwise consumed inactive draws",
    "sleep_talk_draws": "future-reused while suspended; otherwise consumed inactive draws",
    "replacement_count": "future tie address while suspended; otherwise inactive address",
    "spikes": "native side condition",
    "wish_counter": "native side Wish counter, independent of retained amount and current recipient",
    "wish_amount": "native stored caster half-max-HP, retained through expiry and switches; healing uses recipient",
    "weather": "native field weather",
    "weather_counter": "native duration; non-NONE JAX0 permanent maps to native-1, positive clocks unchanged",
    "turn": "external ordinary-turn address; startup must already be resolved",
    "keys": "external PRNG address; exact-law driver supplies chance, not key enumeration",
    "done": "derived from all12 party HP; inconsistency refuses",
    "winner": "derived from all12 party HP; inconsistency refuses",
    "truant_loaf": "native active TRUANT residual clock; bench clock overwritten on entry",
    "item_knocked": "permanent knocked-off flag; native removed item (item none), refused beside a Trick inventory",
    "shed_skin_draws": "future-reused while suspended; otherwise inactive independent residual cure roll",
    "effect_draws": "future-reused while suspended; otherwise consumed inactive draws (appended effect stream)",
    "recharge_counter": "native MUSTRECHARGE duration; a live recharge refuses until the native No Move action mapping is certified",
    "perish_counter": "native PERISH volatile count; a live count refuses until the native PERISH4..1 mapping is certified",
    "yawn_counter": "yawn duration; elapsed vs sampled unresolved, so a live yawn refuses",
    "partial_trap_counter": "hidden sampled duration plus source; a live partial trap refuses",
    "partial_trap_source": "partial-trap source party index (-1 none); refuses with its counter",
    "transformed": "Transform flag of the side's active; a live Transform refuses (no certified native pre_transform mapping)",
    "transform_species": "donor's original species while transformed (0 otherwise); refuses with the flag",
    "transform_stats": "saved original Atk..Spe for the revert; refuses with the flag",
    "transform_moves": "saved original move ids for the revert; refuses with the flag",
    "transform_pp": "saved base PP for the revert; refuses with the flag",
    "transform_hidden_power": "saved original Hidden Power type and power for the revert; refuses with the flag",
    "queued_switch_target": "suspended Gen 3 instaswitch party slot (-1 none) awaiting a Spikes-KO replacement; refuses while active",
    "queued_run_switch": "installed Gen 3 entrant whose runSwitch awaits a Spikes-KO replacement; refuses while active",
    "attract_source": "infatuation source party index (-1 none); maps to the native volatile only while it is the opposing active, else refuses",
    **{name: SIDE_CONDITION_REASON for name in SIDE_CONDITION_FIELDS},
    RANDOM_POWER_FIELD: "future-reused while suspended; otherwise inactive consumed random_power draw (Psywave, W03b)",
    RESIDUAL_TIES_FIELD: "future-reused while suspended; otherwise inactive consumed residual_ties draws (order-10 pair ties, W13)",
    MULTIHIT_FIELD: "future-reused while suspended; otherwise inactive consumed multihit draws (multi-hit moves, W05)",
    "future_counter": "futuremove slot turns left (W08); " + FUTURE_SLOT_REASON,
    "future_move": "stored Future Sight / Doom Desire id, 0 without a slot; refuses with future_counter",
    "future_damage": "damage stored at use, 0 without a slot; refuses with future_counter",
    "future_source": "user's opposing-side party index, -1 without a slot; refuses with future_counter",
    DELAYED_ACCURACY_FIELD: "future-reused while suspended; otherwise inactive consumed delayed_accuracy draw (W08)",
    ACTIVE_MOVE_ACTIONS_FIELD: "runMove count of the side's active since switch-in (Fake Out, W12); refused while nonzero beside its active's Fake Out",
    STOCKPILE_FIELD: STOCKPILE_REASON,
    **{name: "Gen 3 M03 lock leaf (W06); refused unless neutral (bide_source -1, every other leaf 0)"
       for name in LOCK_FIELDS if name != LOCK_FATIGUE_FIELD},
    LOCK_FATIGUE_FIELD: "future-reused while suspended; otherwise inactive consumed lock_fatigue draw (lockedmove fatigue confusion 2+v, W06)",
    ITEM_PICK_FIELD: "future-reused while suspended; otherwise inactive consumed item_pick draws (flavour-berry confusion duration, W19)",
    NATURE_FIELD: "immutable constructor nature id (W19); nonzero maps to the native nature by name, 0 keeps the retained nature",
    **{name: RESTRICTION_REASON for name in RESTRICTION_FIELDS},
    "lock_on_counter": "Lock-On / Mind Reader remaining duration 0..2 (W11); a live lock refuses (LOCK_ON bit already unmapped)",
    "lock_on_target": "Lock-On / Mind Reader locked target party index (-1 none, W11); refuses with its counter",
    **{name: "Fury Cutter volatile (W17); a live one refuses, no certified native mapping" for name in FURY_CUTTER_FIELDS},
    PARTY_ORDER_FIELD: "future identity on both sides (W17, G1): external root carry; native successor by independent installation proof only",
    QUICK_CLAW_FIELD: "kept through replacement and suspended requests, overwritten by an ordinary one; a live roll facing a replacement with a Quick Claw holder refuses (W21)",
    HELD_EXTRA_FIELD: "future-reused while suspended; otherwise inactive consumed held_extra draws (King's Rock, Focus Band, W21)",
    CRIT_THIRD_FIELD: "future-reused while suspended; otherwise inactive consumed crit_third draws (ratio-4 crit, W18)",
    LAST_ITEM_FIELD: "persistent per-position lastItem (W24); no native reader without Recycle, bound in the complete future key; refused beside a Recycle inventory unless 0 with no consumable item held",
    MIMIC_RESTORE_FIELD: "temporary Mimic restore record per slot (-1 none); a live record refuses (W26, P5)",
    PP_UPS_FIELD: "immutable constructor PP Ups per slot; no native reader (Leppa unwired); inactive address (W26, P6)",
    "last_used_move": "lastMoveUsed history (W26, P7a); refuses when nonzero with Conversion 2 in the inventory, else inactive",
    "last_used_type": "lastMoveUsed type after ModifyMove (W26, P7a); refuses when nonzero with Conversion 2 in the inventory, else inactive",
    CONVERSION_TYPE_FIELD: "future-reused while suspended; otherwise inactive consumed conversion_type draw (Conversion / Conversion 2, W26)",
    BOUNCE_ACCURACY_FIELD: "future-reused while suspended; otherwise inactive consumed bounce_accuracy draw (Magic Coat copy, W27)",
    **{name: "inactive attackedBy history: only Mirror Move reads it, and its holders are refused (W25)" for name in ATTACK_RECORD_FIELDS},
    **{name: "future-reused while suspended; otherwise inactive consumed caller draw (Assist / Metronome, W25)" for name in CALLER_STREAM_FIELDS},
}
NATIVE_PATHS = {
    "species": ("side[].pokemon[].id",), "level": ("side[].pokemon[].level",),
    "hidden_power_type": ("side[].pokemon[].moves[].id: HiddenPower variant",),
    "hidden_power_power": ("MOVES[HiddenPower*60|HiddenPower*70].base_power",),
    "happiness": ("MOVES[Return|Frustration].base_power",),
    "gender": ("side[].pokemon[].gender",),
    "types": ("side[].pokemon[].types",),
    "base_types": ("side[].pokemon[].base_types",),
    "stats": ("side[].pokemon[].maxhp", "side[].pokemon[].{attack,defense,special_attack,special_defense,speed}"),
    "hp": ("side[].pokemon[].hp",), "max_hp": ("side[].pokemon[].maxhp",),
    "status": ("side[].pokemon[].status",),
    "status_counter": ("side[].side_conditions.toxic_count", "side[].pokemon[].rest_turns", "UNRESOLVED: natural sleep_turns"),
    "sleep_skipped": ("side[].pokemon[].rest_sleep_pending_refund",),
    "rest_origin": ("side[].pokemon[].status=SLEEP + rest_turns>0",),
    "moves": ("side[].pokemon[].moves[].id",), "pp": ("side[].pokemon[].moves[].pp",),
    "disabled": ("side[].pokemon[].moves[].disabled",),
    "choice_move": ("side[].pokemon[].moves[].disabled: Choice Band lock mask",),
    "last_move": ("INACTIVE: diagnostic caller identity; native history uses last_action_kind/index",),
    "last_action_kind": ("side[].last_used_move: variant",),
    "last_action_index": ("side[].last_used_move: exact move/party index",),
    "encore_move": ("UNRESOLVED: side[].last_used_move + ENCORE",),
    "encore_counter": ("UNRESOLVED: side[].volatile_status_durations.encore",),
    "charge_move": ("side[].volatile_statuses.SOLARBEAM",),
    "charge_counter": ("side[].volatile_statuses.SOLARBEAM: one-release boundary",),
    "item": ("side[].pokemon[].item",), "ability": ("side[].pokemon[].ability",),
    "base_ability": ("side[].pokemon[].base_ability",),
    "boosts": ("side[].{attack,defense,special_attack,special_defense,speed,accuracy,evasion}_boost",),
    "volatile": ("side[].volatile_statuses: explicitly enumerated bits",),
    "confusion_counter": ("UNRESOLVED: side[].volatile_status_durations.confusion",),
    "protect_counter": ("side[].side_conditions.protect: denominator-to-exponent, capped3",),
    "substitute_hp": ("side[].substitute_health", "side[].volatile_statuses.SUBSTITUTE"),
    "active": ("side[].active_index",), "entry_pending": ("UNRESOLVED: pending initial event queue",),
    "active_turns": ("NO_NATIVE_FIELD: inactive age at admitted complete ordinary boundary",),
    "trapped": ("side[].force_trapped",),
    "trap_source": ("side[].volatile_statuses.TRAPPED", "opposing side.active_index"),
    "forced_switch": ("derived active.hp<=0 + live reserve; NOT native force_switch",),
    "baton_pass": ("UNRESOLVED: side[].baton_passing + suspended turn",),
    "queued_actor": ("UNRESOLVED: side[].switch_out_move_second_saved_move + current actor",),
    "queued_actions": ("UNRESOLVED while suspended; otherwise stale",),
    "queued_stall": ("UNRESOLVED while suspended; otherwise stale",),
    "pending_residual": ("UNRESOLVED: side[].force_switch + suspended action/chance conditioning",),
    **{name: ("EXTERNAL_CHANCE: future-reused while suspended; otherwise consumed inactive draw",)
       for name in ("residual_draws", "phazing_draws", "secondary_draws", "sleep_talk_draws")},
    "replacement_count": ("EXTERNAL_CHANCE: conditional tie-stream address",),
    "spikes": ("side[].side_conditions.spikes",),
    "wish_counter": ("side[].wish[0]",),
    "wish_amount": ("side[].wish[1]",),
    "weather": ("State.weather.weather_type",), "weather_counter": ("State.weather.turns_remaining: active JAX0 -> native-1",),
    "turn": ("EXTERNAL_CHANCE: turn address; startup already resolved",),
    "keys": ("EXTERNAL_CHANCE: PRNG address, not exact semantic outcome state",),
    "done": ("derived from complete party HP",), "winner": ("derived from complete party HP",),
    "truant_loaf": ("side[].volatile_statuses.TRUANT",),
    "item_knocked": ("side[].pokemon[].item: none (no native itemKnockedOff; only Trick reads it)",),
    "shed_skin_draws": ("EXTERNAL_CHANCE: independent residual cure, saved while suspended",),
    "effect_draws": ("EXTERNAL_CHANCE: future-reused while suspended; otherwise consumed inactive draw",),
    "recharge_counter": ("side[].volatile_statuses.MUSTRECHARGE (refused while nonzero)",),
    "perish_counter": ("side[].volatile_statuses.PERISH4..PERISH1 (refused while nonzero)",),
    "yawn_counter": ("UNRESOLVED: side[].volatile_status_durations.yawn (refused while nonzero)",),
    "partial_trap_counter": ("UNRESOLVED: side[].volatile_statuses.PARTIALLYTRAPPED + hidden duration (refused while nonzero)",),
    "partial_trap_source": ("UNRESOLVED: opposing side.active_index of the trapper (refused unless -1)",),
    **{name: ("UNRESOLVED: side[].pokemon[].pre_transform + base stats/moves (refused while transformed)",)
       for name in ("transformed", "transform_species", "transform_stats", "transform_moves", "transform_pp",
                    "transform_hidden_power")},
    "queued_switch_target": ("UNRESOLVED: Gen 3 suspended instaswitch target in BattleQueue (refused unless -1)",),
    "queued_run_switch": ("UNRESOLVED: Gen 3 suspended runSwitch in BattleQueue (refused unless False)",),
    "attract_source": ("side[].volatile_statuses.ATTRACT: the native source is the opposing active (refused otherwise)",),
    **{name: (f"UNRESOLVED: side[].side_conditions.{native} duration correspondence not validated (refused unless 0)",)
       for name, native in zip(SIDE_CONDITION_FIELDS, ("reflect", "light_screen", "safeguard", "mist"))},
    RANDOM_POWER_FIELD: ("EXTERNAL_CHANCE: random_power (Psywave) draw, saved while suspended",),
    RESIDUAL_TIES_FIELD: ("EXTERNAL_CHANCE: residual_ties (order-10 Ingrain/Nightmare/Curse pair ties) draws, saved while suspended",),
    MULTIHIT_FIELD: ("EXTERNAL_CHANCE: multihit (multi-hit moves) draws, saved while suspended",),
    **{name: (f"UNRESOLVED: side[].future_sight {part} correspondence not validated (refused unless future_counter is 0)",)
       for name, part in zip(FUTURE_SLOT_FIELDS, ("turns", "move", "damage", "source"))},
    DELAYED_ACCURACY_FIELD: ("EXTERNAL_CHANCE: delayed_accuracy (Future Sight / Doom Desire impact) draw, saved while suspended",),
    ACTIVE_MOVE_ACTIONS_FIELD: ("NO_NATIVE_FIELD: native Fake Out reads side[].last_used_move (refused while nonzero beside the active's Fake Out)",),
    STOCKPILE_FIELD: ("UNRESOLVED: side[].volatile_statuses.STOCKPILE layers (refused unless 0)",),
    **{name: ("UNRESOLVED: side[].volatile_statuses.LOCKEDMOVE/ROLLOUT/UPROAR/BIDE + durations (refused unless neutral)",)
       for name in LOCK_FIELDS if name != LOCK_FATIGUE_FIELD},
    LOCK_FATIGUE_FIELD: ("EXTERNAL_CHANCE: lock_fatigue (lockedmove fatigue confusion) draw, saved while suspended",),
    ITEM_PICK_FIELD: ("EXTERNAL_CHANCE: item_pick (residual 10/4 flavour-berry confusion duration) draws, saved while suspended",),
    NATURE_FIELD: ("side[].pokemon[].nature",),
    "taunt_counter": ("UNRESOLVED: side[].volatile_status_durations.taunt correspondence not validated (refused unless 0)",),
    "disable_counter": ("UNRESOLVED: native Disable duration not represented (refused unless 0)",),
    "disable_move": ("UNRESOLVED: native Disable recorded move id not represented (refused unless 0)",),
    "lock_on_counter": ("UNRESOLVED: side[].volatile_statuses.LOCKON duration (refused while nonzero)",),
    "lock_on_target": ("UNRESOLVED: LOCKON source/target pair (refused unless -1)",),
    **{name: ("NO_CERTIFIED_NATIVE_FIELD: Fury Cutter chain (refused while nonzero)",) for name in FURY_CUTTER_FIELDS},
    PARTY_ORDER_FIELD: ("EXTERNAL_ROOT_CARRY: no native field; key entry party_order[side][position]",),
    QUICK_CLAW_FIELD: ("EXTERNAL_CHANCE: quick_claw (battle.quickClawRoll) draw, kept until the next ordinary request",),
    HELD_EXTRA_FIELD: ("EXTERNAL_CHANCE: held_extra (King's Rock, Focus Band) draws, saved while suspended",),
    CRIT_THIRD_FIELD: ("EXTERNAL_CHANCE: crit_third (ratio-4 crit, actor row, hit-1 column) draws, saved while suspended",),
    LAST_ITEM_FIELD: ("UNRESOLVED: native has no lastItem (Recycle's only input; beside a Recycle inventory refused unless 0 with no consumable item held)",),
    MIMIC_RESTORE_FIELD: ("UNRESOLVED: no native temporary Mimic restore record (refused unless all -1)",),
    PP_UPS_FIELD: ("CONSTRUCTOR_METADATA: no native reader (Leppa maxpp is W09's)",),
    "last_used_move": ("UNRESOLVED: native lastMoveUsed not certified (refused when nonzero and Conversion 2 is reachable)",),
    "last_used_type": ("UNRESOLVED: native lastMoveUsed type not certified (refused when nonzero and Conversion 2 is reachable)",),
    CONVERSION_TYPE_FIELD: ("EXTERNAL_CHANCE: conversion_type (Conversion / Conversion 2) draw, saved while suspended",),
    BOUNCE_ACCURACY_FIELD: ("EXTERNAL_CHANCE: bounce_accuracy (Magic Coat reflected copy's accuracy) draw, saved while suspended",),
    **{name: ("UNREPRESENTED: attackedBy history (Mirror Move)",) for name in ATTACK_RECORD_FIELDS},
    **{name: ("EXTERNAL_CHANCE: caller (Assist / Metronome) draw, saved while suspended",) for name in CALLER_STREAM_FIELDS},
}
SIDE_NAMES = ("side_one", "side_two")
BOOST_NAMES = ("attack", "defense", "special_attack", "special_defense", "speed", "accuracy", "evasion")
STATUS_NAMES = ("none", "paralyze", "burn", "poison", "toxic", "sleep", "freeze")
WEATHER_NAMES = ("none", "rain", "sun", "sand", "hail")
CONDITIONS = ("aurora_veil", "crafty_shield", "healing_wish", "light_screen", "lucky_chant",
    "lunar_dance", "mat_block", "mist", "protect", "quick_guard", "reflect", "safeguard",
    "spikes", "stealth_rock", "sticky_web", "tailwind", "toxic_count", "toxic_spikes", "wide_guard")
DURATIONS = ("confusion", "encore", "lockedmove", "slowstart", "taunt", "yawn")
VOLATILES = {1: "flinch", 2: "flashfire", 4: "leechseed", 8: "ingrain", 64: "destinybond", 128: "attract", 256: "truant"}
TRUANT_BIT = 256
MON_FIELDS = ("id", "level", "type0", "type1", "base_type0", "base_type1", "hp", "maxhp",
    "ability", "base_ability", "item", "nature", "evs", "attack", "defense", "special_attack",
    "special_defense", "speed", "status", "rest_turns", "sleep_turns", "weight_kg")
INT_MON = frozenset(("level", "hp", "maxhp", "attack", "defense", "special_attack",
    "special_defense", "speed", "rest_turns", "sleep_turns"))
CONDITIONAL_LAST = frozenset(("encore", "fakeout"))
# Moves by which a knocked-off Pokemon can receive an item where the engine record allows it (Trick, Thief, Covet).
ITEM_GIVING_MOVES = frozenset(("trick", "thief", "covet"))
CONDITIONAL_DAMAGE = frozenset(("counter", "mirrorcoat", "focuspunch"))
DYNAMIC_INVENTORY = frozenset(("transform", "mimic", "sketch", "metronome", "assist", "mirrormove", "naturepower"))
SHAPES = {name: (2, 6) for name in ("species", "level", "hidden_power_type", "hidden_power_power",
    "happiness", "gender", "hp", "max_hp", "status", "status_counter", "sleep_skipped", "rest_origin", "choice_move", "last_move",
    "encore_move", "encore_counter", "charge_move", "charge_counter", "item", "ability", "base_ability", "volatile",
    "confusion_counter", "protect_counter", "substitute_hp", "trap_source", "truant_loaf", "item_knocked",
    "recharge_counter", "perish_counter", "yawn_counter", "partial_trap_counter", "partial_trap_source", "attract_source",
    STOCKPILE_FIELD, *RESTRICTION_FIELDS, *LOCK_ON_FIELDS, *FURY_CUTTER_FIELDS)}
SHAPES.update({name: (2,) for name in ("active", "entry_pending", "active_turns", "trapped", "forced_switch",
    "last_action_kind", "last_action_index",
    "baton_pass", "queued_actions", "queued_stall", "phazing_draws", "secondary_draws", "sleep_talk_draws",
    "spikes", "wish_counter", "wish_amount", "keys", "transformed", "transform_species",
    "queued_switch_target", "queued_run_switch", *SIDE_CONDITION_FIELDS, RANDOM_POWER_FIELD,
    *FUTURE_SLOT_FIELDS, DELAYED_ACCURACY_FIELD, ACTIVE_MOVE_ACTIONS_FIELD, ITEM_PICK_FIELD, LAST_ITEM_FIELD,
    BOUNCE_ACCURACY_FIELD)})
SHAPES[NATURE_FIELD] = (2, 6)
SHAPES.update({name: () for name in ("queued_actor", "pending_residual", "replacement_count", "weather",
    "weather_counter", "turn", "done", "winner", QUICK_CLAW_FIELD)})
SHAPES.update(types=(2, 6, 2), base_types=(2, 6, 2), stats=(2, 6, 6), moves=(2, 6, 4), pp=(2, 6, 4), disabled=(2, 6, 4),
    boosts=(2, 6, 7), residual_draws=(2, 12), effect_draws=(2, 5), shed_skin_draws=(2,), residual_tie_draws=(8,),
    **{MULTIHIT_FIELD: (2, 20), PARTY_ORDER_FIELD: (2, 6), HELD_EXTRA_FIELD: (2, 15), CRIT_THIRD_FIELD: (2, 6)},
    **{name: (2, 6) for name in ATTACK_RECORD_FIELDS}, **{name: (2,) for name in CALLER_STREAM_FIELDS},
    transform_stats=(2, 5), transform_moves=(2, 4), transform_pp=(2, 4), transform_hidden_power=(2, 2))
SHAPES.update({name: (2, 6, 5) for name in LOCK_SLOT_FIELDS})        # Gen 3 batch W06
SHAPES.update({name: (2, 6) for name in LOCK_MON_FIELDS})
SHAPES[LOCK_FATIGUE_FIELD] = (2,)
# Gen 3 batch W26 (P5-P7b).
SHAPES.update(mimic_restore=(2, 6, 4), pp_ups=(2, 6, 4), last_used_move=(2, 6), last_used_type=(2, 6),
    conversion_type_draws=(2,))
TRANSFORM_FIELDS = ("transformed", "transform_species", "transform_stats", "transform_moves", "transform_pp",
    "transform_hidden_power")


@dataclass(frozen=True)
class Gap:
    field: str
    code: str
    detail: str


@dataclass(frozen=True)
class Refused:
    gaps: tuple[Gap, ...]
    raw_jax: tuple = ()
    raw_native: str | None = None
    status: str = "REFUSED"
    raw_actions: tuple | None = None


@dataclass(frozen=True)
class Certificate:
    field_policies: tuple[tuple[str, str], ...]
    field_native_paths: tuple[tuple[str, tuple[str, ...]], ...]
    input_fields: tuple
    static_native: tuple
    metadata_sha256: str
    conditional_last: bool
    conditional_damage: bool
    inactive_addresses: tuple
    native_layout: str = "poke-engine0.0.47.gen3.pokezero-state-wire.v1"


@dataclass(frozen=True)
class NativeInput:
    state: Any
    certificate: Certificate
    raw_native: str


@dataclass(frozen=True)
class NativeActions:
    choices: tuple[str, str]
    raw_actions: tuple[int, int]
    raw_jax: tuple
    raw_native: str


class NativeMoveSlotActions(NativeActions):
    """Typed exact-slot API binding; a public-string executor must refuse it."""


@dataclass(frozen=True)
class CanonicalFuture:
    key: tuple[tuple[str, Any], ...]
    certificate: Certificate
    raw_jax: tuple = ()
    raw_native: str | None = None


def _freeze(value):
    # Array samples contain mostly exact Python primitives after tolist().
    # Avoid container/array introspection on each scalar in the party state.
    if type(value) in (int, bool, str, float) or value is None:
        return value
    if hasattr(value, "tolist"):
        value = value.tolist()
    if isinstance(value, dict):
        return tuple((str(k), _freeze(v)) for k, v in sorted(value.items()))
    if isinstance(value, (tuple, list)):
        return tuple(_freeze(v) for v in value)
    if isinstance(value, (bool, str, float)) or value is None:
        return value
    return operator.index(value)


def _sample(state, index):
    if index is not None and (type(index) is not int or index < 0):
        raise ValueError("explicit nonnegative batch index required")
    values = state if isinstance(state, dict) else state._asdict()
    return {name: _freeze(value if index is None else value[index]) for name, value in values.items()}


def _all(values):
    if isinstance(values, tuple):
        return all(_all(v) for v in values)
    return not values


def _shape(value):
    if not isinstance(value, tuple):
        if not isinstance(value, (int, bool)):
            raise ValueError("JAX state fields must be integral/boolean arrays")
        return ()
    children = {_shape(v) for v in value}
    if len(children) != 1:
        raise ValueError("ragged/empty state array")
    return (len(value), *children.pop())


def _f32(value):
    value = struct.unpack("f", struct.pack("f", float(value)))[0]
    if not math.isfinite(value):
        raise ValueError("nonfinite native f32")
    return value


def _metadata_sha(metadata):
    return hashlib.sha256(json.dumps(metadata, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def _flat(value, prefix=""):
    if isinstance(value, dict):
        for k, v in sorted(value.items()):
            yield from _flat(v, f"{prefix}.{k}" if prefix else k)
    elif isinstance(value, (tuple, list)):
        for i, v in enumerate(value):
            yield from _flat(v, f"{prefix}[{i}]")
    else:
        yield prefix, value


def _vocab(metadata, kind, value):
    names = metadata["vocabulary"][kind]
    if type(value) is not int or not 0 <= value < len(names):
        raise ValueError(f"invalid {kind} vocabulary id {value!r}")
    return "none" if names[value] == "_none" else names[value]


def _move(metadata, data, side, slot, move):
    name = _vocab(metadata, "moves", move)
    if name.startswith("hiddenpower"):
        typ = _vocab(metadata, "types", data["hidden_power_type"][side][slot])
        power = data["hidden_power_power"][side][slot]
        name = "hiddenpower" + ("dark" if typ == "none" else typ) + str(power if power > 0 else 70)
    return name


def _lock_gaps(data, add):
    """Gen 3 batch W06: the M03 lock leaves, read by name. All ten or (historical) none; a partial layout
    refuses (PARTIAL_LOCK_LAYOUT). Each present leaf must be ints of the declared domain: bide_source -1, 0..5 or 6
    (self); lock_fatigue_draws 0..3; every other leaf >= 0.
    - A present slot (locked_move[k] > 0) is a live lock: LOCK_UNREPRESENTED (no certified native mapping).
    - An absent slot carries no payload (counter, aux, stamp 0): otherwise INVALID_LOCK_LEAF (locked_moves._remove
      zeroes them together). Without the bide slot, bide_damage is 0 and bide_source -1. A neutral bide_source decoded
      as 0 refuses by its own name (BIDE_SOURCE_NEUTRAL_ZERO): its neutral is -1; any other stale Bide payload is
      INVALID_LOCK_LEAF.
    - lock_clock is an insertion counter that outlives the locks it stamped (reset only at departure and faint,
      locked_moves.clear), and charge_stamp / recharge_stamp sit beside charge_move / recharge_counter, which the mapper
      already treats (a Solar Beam charge maps; a live recharge refuses). With no slot present, the stamps order nothing
      a native successor could observe (every later stamp is larger), so they are not refused; but a stamp without its
      payload, or above the clock, is INVALID_LOCK_LEAF.
    lock_fatigue_draws is an inactive external address here (no live-value refusal)."""
    present = [name for name in LOCK_FIELDS if name in data]
    if not present:
        return
    if len(present) != len(LOCK_FIELDS):
        add("locks", "PARTIAL_LOCK_LAYOUT",
            f"Carries {present} of {list(LOCK_FIELDS)}; a state carries all ten M03 lock leaves or (historical) none")
        return
    def ints(value):   # a [5] slot row or a [] mon scalar, as a flat list
        return list(value) if isinstance(value, tuple) else [value]
    for side in range(2):
        draw = data[LOCK_FATIGUE_FIELD][side]
        if type(draw) is not int or not 0 <= draw < LOCK_FATIGUE_BOUND:
            add(f"{SIDE_NAMES[side]}.{LOCK_FATIGUE_FIELD}", "INVALID_LOCK_FATIGUE_DRAW",
                f"Expected an int 0..{LOCK_FATIGUE_BOUND - 1}, received {draw!r}")
        for p in range(6):
            path = f"{SIDE_NAMES[side]}.pokemon[{p}]"
            values = {name: ints(data[name][side][p]) for name in LOCK_FIELDS if name != LOCK_FATIGUE_FIELD}
            if any(type(v) is not int for vs in values.values() for v in vs):
                add(path + ".locks", "INVALID_LOCK_LEAF", "Expected int lock leaves")
                continue
            source = values["bide_source"][0]
            if not -1 <= source <= 6 or any(v < 0 for name, vs in values.items() if name != "bide_source" for v in vs):
                add(path + ".locks", "INVALID_LOCK_LEAF", "Expected bide_source in -1..6 and nonnegative lock leaves")
                continue
            held = [move != 0 for move in values["locked_move"]]
            bide_held = held[4]   # locked_moves.SLOT_BIDE
            if any(held):
                add(path + ".locks", "LOCK_UNREPRESENTED",
                    f"{LOCK_REASON} Present slots: {[k for k, h in enumerate(held) if h]}")
            stale = [name for name in ("locked_counter", "locked_aux", "locked_stamp")
                     if any(v and not h for v, h in zip(values[name], held, strict=True))]
            if not bide_held and values["bide_damage"][0]:
                stale.append("bide_damage")
            if not bide_held and source == 0 and not values["bide_damage"][0]:
                add(path + ".bide_source", "BIDE_SOURCE_NEUTRAL_ZERO",
                    "bide_source's neutral is -1; 0 is opposing party index 0, so a neutral decoded as 0 is refused")
            elif not bide_held and source != -1:
                stale.append("bide_source")
            clock = values["lock_clock"][0]
            payload = {"charge_stamp": data["charge_move"][side][p],
                       "recharge_stamp": data.get("recharge_counter", ((0,) * 6,) * 2)[side][p]}
            stale += [name for name in ("charge_stamp", "recharge_stamp") if values[name][0] and not payload[name]]
            if any(v > clock for name in ("locked_stamp", "charge_stamp", "recharge_stamp") for v in values[name]):
                stale.append("stamp above lock_clock")
            if stale:
                add(path + ".locks", "INVALID_LOCK_LEAF", f"Lock payload without its volatile: {stale}")


def _prepare(data, metadata, certificate=None, *, boundary="ordinary",
             original_static=None, original_genders=None, truant_rules=None):
    """Make complete expected native fields, or enumerate named mapping gaps.

    ``truant_rules``: the replay-rule record whose truant_state says which engine leaf carries Truant's native volatile
    (the state's world); None is the engine's own (pokezero.replay_rules.engine_rules). ONLY its truant_state is read:
    every other rule this mapping encodes is the engine's own, because the state is an engine state. So a described
    record here is evidence about the Truant representation at that revision, not whole-state evidence for it."""
    record = engine_rules() if truant_rules is None else truant_rules
    # coupled-output is only for independently executed complete ordinary
    # outputs. It is not a constructor or a promise that the next requested
    # continuation is executable. Its caller binds the full external capsule.
    if boundary not in ("ordinary", "suspended", "coupled-output"):
        raise ValueError("unknown correspondence boundary policy")
    gaps = []
    add = lambda field, code, detail: gaps.append(Gap(field, code, detail))
    if boundary == "coupled-output" and certificate is None:
        raise ValueError("COUPLED_OUTPUT_REQUIRES_ORIGINAL_CERTIFICATE")
    if certificate is not None and (original_static is not None or original_genders is not None):
        raise ValueError("ambiguous original static provenance")
    if "base_types" not in data:
        add("base_types", "ORIGINAL_BASE_TYPES_REQUIRED", "Do not infer original types from possibly changed current types")
        return None, gaps, (), False, False
    if "base_ability" not in data:
        add("base_ability", "ORIGINAL_BASE_ABILITY_REQUIRED", "Do not infer an original ability from a possibly copied current ability")
        return None, gaps, (), False, False
    if not {"last_action_kind", "last_action_index"} <= data.keys():
        add("last_action", "LAST_ACTION_HISTORY_REQUIRED", "Retain explicit side-owned kind/index; never infer history from identity or active age")
        return None, gaps, (), False, False
    if "wish_amount" not in data:
        add("wish_amount", "WISH_HISTORY_REQUIRED", "Retain the actual stored Wish history, including after counter expiry; never infer it from current HP")
        return None, gaps, (), False, False
    if "rest_origin" not in data:
        add("rest_origin", "REST_ORIGIN_REQUIRED", "Retain the producer-owned sleep origin; never infer Rest from a three-turn counter")
        return None, gaps, (), False, False
    if PARTY_ORDER_FIELD not in data:
        add(PARTY_ORDER_FIELD, "PARTY_ORDER_UNAVAILABLE", "Retain the current party order; never infer it from the active index, HP or a missing field")
        return None, gaps, (), False, False
    if original_static is not None:
        required = {f"{side}.pokemon[{p}]" for side in SIDE_NAMES for p in range(6)}
        if set(dict(original_static)) != required or original_genders is None:
            add("source", "INCOMPLETE_ORIGINAL_STATIC", "All12 constructor records and retained genders required")
            return None, gaps, (), False, False
    expected = set(FIELD_POLICY) - {"truant_loaf", "gender", "item_knocked", "effect_draws", "shed_skin_draws", "recharge_counter",
        "perish_counter", "yawn_counter", "partial_trap_counter", "partial_trap_source",
        "queued_switch_target", "queued_run_switch", "attract_source",
        *TRANSFORM_FIELDS, *SIDE_CONDITION_FIELDS, RANDOM_POWER_FIELD, RESIDUAL_TIES_FIELD, MULTIHIT_FIELD,
        *FUTURE_SLOT_FIELDS, DELAYED_ACCURACY_FIELD, ACTIVE_MOVE_ACTIONS_FIELD, STOCKPILE_FIELD, *LOCK_FIELDS,
        ITEM_PICK_FIELD, NATURE_FIELD, *RESTRICTION_FIELDS, *LOCK_ON_FIELDS, *FURY_CUTTER_FIELDS,
        QUICK_CLAW_FIELD, HELD_EXTRA_FIELD, CRIT_THIRD_FIELD, LAST_ITEM_FIELD, *W26_FIELDS,
        BOUNCE_ACCURACY_FIELD, *ATTACK_RECORD_FIELDS, *CALLER_STREAM_FIELDS}  # legacy fields remain explicitly unknown
    if set(data) - set(FIELD_POLICY) or expected - set(data):
        add("schema", "UNCLASSIFIED_JAX_FIELD", repr(sorted(set(data) ^ expected)))
        return None, gaps, (), False, False
    for name, value in data.items():
        if _shape(value) != SHAPES[name]:
            add(name, "INVALID_FIELD_SHAPE", f"Expected {SHAPES[name]}, received {_shape(value)}")
    # Gen 3 batch W05 (condition 9): the native state has no multihit stream. The step saves multihit_draws only for a
    # suspended turn (zero otherwise), so a nonzero copy outside a suspension is no state the step produces: refused.
    if (not gaps and MULTIHIT_FIELD in data and not data["pending_residual"]
            and any(value for row in data[MULTIHIT_FIELD] for value in row)):
        add(MULTIHIT_FIELD, "MULTIHIT_DRAWS_UNREPRESENTED",
            "A nonzero saved multihit copy outside a suspended turn has no native field")
    # Gen 3 batch W21: the same rule for held_extra_draws; and the native state has no Quick Claw roll.
    if (not gaps and HELD_EXTRA_FIELD in data and not data["pending_residual"]
            and any(value for row in data[HELD_EXTRA_FIELD] for value in row)):
        add(HELD_EXTRA_FIELD, "HELD_EXTRA_DRAWS_UNREPRESENTED",
            "A nonzero saved held_extra copy outside a suspended turn has no native field")
    if not gaps and QUICK_CLAW_FIELD in data:
        roll = data[QUICK_CLAW_FIELD]
        if type(roll) is not int or not -1 <= roll < 5:
            add(QUICK_CLAW_FIELD, "INVALID_QUICK_CLAW_DRAW", "Expected -1 (no roll) or 0..4")
        elif roll == 0 and any(data["forced_switch"]) and any(
                _vocab(metadata, "items", item) == "quickclaw" for side in data["item"] for item in side):
            add(QUICK_CLAW_FIELD, "QUICK_CLAW_ROLL_UNREPRESENTED",
                "An active Quick Claw roll still orders this replacement and has no native field")
    # Gen 3 batch W26: the same rule for the saved conversion_type copy (transition.py zeroes it unless the turn suspends).
    if (not gaps and CONVERSION_TYPE_FIELD in data and not data["pending_residual"]
            and any(data[CONVERSION_TYPE_FIELD])):
        add(CONVERSION_TYPE_FIELD, "CONVERSION_TYPE_DRAWS_UNREPRESENTED",
            "A nonzero saved conversion_type copy outside a suspended turn has no native field")
    if gaps:
        return None, gaps, (), False, False
    from .party_order import PartyOrderError, require_host
    try:
        orders = require_host(data[PARTY_ORDER_FIELD], data["active"], data["species"])
    except PartyOrderError as error:
        add(PARTY_ORDER_FIELD, error.code, str(error))
        return None, gaps, (), False, False
    for name in FURY_CUTTER_FIELDS:
        if any(value for row in data.get(name, ()) for value in row):
            add(name, "FURY_CUTTER_UNREPRESENTED", "A live Fury Cutter chain has no certified native mapping")
    for side, (kind, index) in enumerate(zip(data["last_action_kind"], data["last_action_index"])):
        valid = type(kind) is int and type(index) is int and (
            (kind in (0, 3) and index == -1) or (kind == 1 and 0 <= index < 6)
            or (kind == 2 and 0 <= index < 4))
        if not valid:
            add(f"side[{side}].last_action", "INVALID_LAST_ACTION_HISTORY", "Expected NONE/STRUGGLE(-1), SWITCH(0..5), or MOVE(0..3)")
    for side,(counter,amount) in enumerate(zip(data["wish_counter"],data["wish_amount"])):
        if (type(counter) is not int or type(amount) is not int
                or not 0 <= counter <= 127 or not 0 <= amount <= 32767):
            add(f"side[{side}].wish", "INVALID_WISH_HISTORY", "Expected nonnegative native i8 counter and i16 stored amount")
    if gaps:
        return None, gaps, (), False, False
    if not 0 <= data["weather"] < len(WEATHER_NAMES) or not 0 <= data["weather_counter"] <= 127:
        add("weather", "INVALID_WEATHER_CLOCK", "Unknown weather id or native i8 clock range")
        return None, gaps, (), False, False
    if any(age < 0 for age in data["active_turns"]):
        add("active_turns", "INVALID_ACTIVE_AGE", "Negative active age is not an ordinary boundary")
    if certificate is not None and _metadata_sha(metadata) != certificate.metadata_sha256:
        add("metadata", "METADATA_BINDING_CHANGED", "Vocabulary/static-field source differs from construction certificate")
    if boundary == "ordinary" and (data["pending_residual"] or any(data["baton_pass"])):
        add("pending_residual", "LIVE_SUSPENSION_INTERFACE", "Saved chance arrays and queued action are future-reused; native wrapper lacks the complete conditioning/carry interface")
    if boundary == "suspended":
        direct = (sum(data["baton_pass"]) == 1 and data["forced_switch"] == data["baton_pass"]
            and data["replacement_count"] == 0)
        chain = (not any(data["baton_pass"]) and 1 <= sum(data["forced_switch"]) <= 2
            and 0 <= data["replacement_count"] <= 5 and data["queued_actor"] == -1
            and all(not forced or data["hp"][side][data["active"][side]] == 0
                for side, forced in enumerate(data["forced_switch"])))
        if not data["pending_residual"] or not (direct or chain):
            add("pending_residual", "UNSUPPORTED_SUSPENSION_CAUSE", "Direct Baton or an initial/counted faint-replacement request required")
        if certificate is None:
            add("metadata", "SUSPENSION_PROVENANCE_REQUIRED", "The original construction certificate retains native-only static fields")
    if any(data["entry_pending"]):
        add("entry_pending", "UNRESOLVED_ENTRY", "Initial entry events must be resolved by the bound caller, never silently by this mapper")
    if any(x != -1 for x in data.get("queued_switch_target", (-1, -1))) or any(data.get("queued_run_switch", (False, False))):
        add("queued_switch_target", "SWITCH_QUEUE_UNREPRESENTED", "A suspended Gen 3 Spikes-KO switch/runSwitch queue has no native representation")
    # Gen 3 W04 side conditions (ruling T2): a historical state carries none of the four leaves (it predates them) and a
    # current one all four; any other layout refuses. Each present counter must be an int 0..5; a nonzero one refuses.
    side_leaves = [name for name in SIDE_CONDITION_FIELDS if name in data]
    if side_leaves and len(side_leaves) != len(SIDE_CONDITION_FIELDS):
        add("side_conditions", "PARTIAL_SIDE_CONDITION_LAYOUT",
            f"Carries {side_leaves} of {list(SIDE_CONDITION_FIELDS)}; a state carries all four counters or (historical) none")
    for name in side_leaves:
        for side, value in enumerate(data[name]):
            if type(value) is not int or not 0 <= value <= SIDE_CONDITION_MAX:
                add(f"{SIDE_NAMES[side]}.{name}", "INVALID_SIDE_CONDITION_COUNTER",
                    f"Expected an int 0..{SIDE_CONDITION_MAX}, received {value!r}")
            elif value:
                add(f"{SIDE_NAMES[side]}.{name}", "SIDE_CONDITION_UNREPRESENTED", SIDE_CONDITION_REASON)
    # Gen 3 batch W08 (M07): a historical state carries none of the four slot leaves and a current one all four. A live slot
    # (future_counter 1..3) refuses; an empty slot must carry the defaults (move 0, damage 0, source -1).
    future_leaves = [name for name in FUTURE_SLOT_FIELDS if name in data]
    if future_leaves and len(future_leaves) != len(FUTURE_SLOT_FIELDS):
        add("future_slot", "PARTIAL_FUTURE_SLOT_LAYOUT",
            f"Carries {future_leaves} of {list(FUTURE_SLOT_FIELDS)}; a state carries all four slot leaves or (historical) none")
    elif future_leaves:
        for side in range(2):
            counter = data["future_counter"][side]
            if type(counter) is not int or not 0 <= counter <= 3:
                add(f"{SIDE_NAMES[side]}.future_counter", "INVALID_FUTURE_SLOT_COUNTER",
                    f"Expected an int 0..3, received {counter!r}")
            elif counter:
                add(f"{SIDE_NAMES[side]}.future_counter", "FUTURE_SLOT_UNREPRESENTED", FUTURE_SLOT_REASON)
            elif any(data[name][side] != default for name, default in FUTURE_SLOT_DEFAULTS.items()):
                add(f"{SIDE_NAMES[side]}.future_slot", "STALE_FUTURE_SLOT",
                    "An empty slot (future_counter 0) must carry move 0, damage 0 and source -1")
    # Gen 3 Wave 3 (WIRE-RULINGS Waves item 5): W08 appends its four slot leaves WITH the saved stream copy, and W12 appends
    # active_move_actions after them, so either half of W08 alone, or W12's leaf without W08's, is no layout this engine
    # wrote. Refused, never defaulted.
    if bool(future_leaves) != (DELAYED_ACCURACY_FIELD in data) or (ACTIVE_MOVE_ACTIONS_FIELD in data and not future_leaves):
        add("schema", "PARTIAL_WAVE3_LAYOUT",
            "Expected the complete W05, W08 (four slot leaves and delayed_accuracy_draws) or W12 (then active_move_actions) layout")
    # Gen 3 batch W16 (M09d): each present layer must be an int 0..3; a nonzero one refuses (no native layer count).
    if STOCKPILE_FIELD in data:
        for side in range(2):
            for p in range(6):
                value = data[STOCKPILE_FIELD][side][p]
                if type(value) is not int or not 0 <= value <= STOCKPILE_MAX:
                    add(f"{SIDE_NAMES[side]}.pokemon[{p}].{STOCKPILE_FIELD}", "INVALID_STOCKPILE_LAYERS",
                        f"Expected an int 0..{STOCKPILE_MAX}, received {value!r}")
                elif value:
                    add(f"{SIDE_NAMES[side]}.pokemon[{p}].{STOCKPILE_FIELD}", "STOCKPILE_UNREPRESENTED", STOCKPILE_REASON)
    # Gen 3 batch W10 (M08; P11): a historical state carries none of the three restriction leaves and a current one all
    # three; any other layout refuses. Each present value must be an int in its domain; a nonzero one refuses.
    restriction_leaves = [name for name in RESTRICTION_FIELDS if name in data]
    if restriction_leaves and len(restriction_leaves) != len(RESTRICTION_FIELDS):
        add("restrictions", "PARTIAL_RESTRICTION_LAYOUT",
            f"Carries {restriction_leaves} of {list(RESTRICTION_FIELDS)}; a state carries all three leaves or (historical) none")
    for name in restriction_leaves:
        for side in range(2):
            for p in range(6):
                value = data[name][side][p]
                top = RESTRICTION_MAX.get(name)
                if type(value) is not int or value < 0 or (top is not None and value > top):
                    add(f"{SIDE_NAMES[side]}.pokemon[{p}].{name}", "INVALID_RESTRICTION_LEAF",
                        f"Expected an int 0..{top if top is not None else 'move id'}, received {value!r}")
                elif value:
                    add(f"{SIDE_NAMES[side]}.pokemon[{p}].{name}", "RESTRICTION_UNREPRESENTED", RESTRICTION_REASON)
    if restriction_leaves and all(name in data for name in RESTRICTION_FIELDS):
        # P11: the disabled slots are derived from disable_move; a live slot with no recorded id cannot be a W10 state.
        for side in range(2):
            for p in range(6):
                if any(data["disabled"][side][p]) and not data["disable_move"][side][p]:
                    add(f"{SIDE_NAMES[side]}.pokemon[{p}].disabled", "UNDERIVED_DISABLED_SLOT",
                        "A disabled slot without a recorded disable_move is not derivable (P11)")
    # Gen 3 batch W11 (M09a): both Lock-On leaves or (historical) neither; each present pair must be in range and, to
    # map, empty (0, -1). A live one refuses (no certified native LOCKON pair; its volatile bit is unmapped as well).
    lock_on_leaves = [name for name in LOCK_ON_FIELDS if name in data]
    if lock_on_leaves and len(lock_on_leaves) != len(LOCK_ON_FIELDS):
        add("lock_on", "PARTIAL_LOCK_ON_LAYOUT",
            f"Carries {lock_on_leaves} of {list(LOCK_ON_FIELDS)}; a state carries both Lock-On leaves or (historical) neither")
    elif lock_on_leaves:
        for side in range(2):
            for p in range(6):
                counter, target = data["lock_on_counter"][side][p], data["lock_on_target"][side][p]
                if (type(counter) is not int or type(target) is not int or not 0 <= counter <= LOCK_ON_MAX
                        or not -1 <= target < 6 or (counter == 0) != (target == -1)):
                    add(f"side[{side}].lock_on", "INVALID_LOCK_ON_LEAVES",
                        f"Expected counter 0..{LOCK_ON_MAX} with target 0..5, or (0, -1); received ({counter!r}, {target!r})")
                elif counter:
                    add(f"side[{side}].lock_on", "LOCK_ON_UNREPRESENTED",
                        "A live Lock-On / Mind Reader pair has no certified native correspondence")
    if "attract_source" in data:
        for side in range(2):
            for p in range(6):
                held = bool(int(data["volatile"][side][p]) & 128); source = data["attract_source"][side][p]
                # valid: no relation and -1; a relation and its source 0..5; a legacy relation with -1 (the opposing active)
                if type(source) is not int or not -1 <= source < 6 or (not held and source != -1):
                    add(f"side[{side}].attract_source", "INVALID_ATTRACT_SOURCE", "Expected -1 or an opposing party index set with ATTRACT")
                elif held and source >= 0 and (p != data["active"][side] or source != data["active"][1 - side]):
                    add(f"side[{side}].attract_source", "ATTRACT_SOURCE_UNREPRESENTED",
                        "The native infatuation's source is the opposing active; a departed source awaiting its Update has no native representation")
    _lock_gaps(data, add)
    inventory = {_move(metadata, data, side, p, move) for side in range(2) for p in range(6)
                 for move in data["moves"][side][p]}
    # The engine's own record (the carry is an engine state): whether a knocked-off Pokemon can receive an item again.
    receives = replay_rules.engine_rules().knocked_off_item == "stripped_on_switch_in"
    use_last = bool(inventory & CONDITIONAL_LAST)
    use_damage = bool(inventory & CONDITIONAL_DAMAGE)
    # Gen 3 batch W12 (condition 10): a nonzero activeMoveActions beside a Fake Out its active can use has no native form.
    if ACTIVE_MOVE_ACTIONS_FIELD in data:
        for side, count in enumerate(data[ACTIVE_MOVE_ACTIONS_FIELD]):
            if type(count) is not int or count < 0:
                add(f"{SIDE_NAMES[side]}.{ACTIVE_MOVE_ACTIONS_FIELD}", "INVALID_ACTIVE_MOVE_ACTIONS",
                    f"Expected a nonnegative int, received {count!r}")
            elif count and "fakeout" in {_move(metadata, data, side, data["active"][side], move)
                                         for move in data["moves"][side][data["active"][side]]}:
                add(f"{SIDE_NAMES[side]}.{ACTIVE_MOVE_ACTIONS_FIELD}", "ACTIVE_MOVE_ACTIONS_UNREPRESENTED",
                    ACTIVE_MOVE_ACTIONS_REASON)
    if boundary == "suspended" and (use_last or use_damage):
        add("moves", "SUSPENDED_HISTORY_UNSUPPORTED", "Ordinary-boundary history inactivity is not a suspended-turn proof")
    if boundary == "suspended" and (data["queued_actor"] not in (-1, 0, 1)
            or (data["queued_actor"] >= 0 and data["baton_pass"][data["queued_actor"]])
            or (data["queued_actor"] == -1 and data["queued_actions"] != (0, 0))):
        add("queued_actor", "UNSUPPORTED_SUSPENSION_QUEUE", "Queued actor must be the waiter, or an explicitly empty queue")
    # Gen 3 batch W26 (P5, P7a): a live Mimic record has no native form; a lastMoveUsed record matters only to Conversion 2
    # (copy_moves.conversion2 reads the target's), which then refuses rather than dropping the history.
    if MIMIC_RESTORE_FIELD in data and any(v != -1 for party in data[MIMIC_RESTORE_FIELD] for slots in party for v in slots):
        add(MIMIC_RESTORE_FIELD, "MIMIC_RESTORE_UNREPRESENTED", "A live temporary Mimic restore record has no native representation")
    if "conversion2" in inventory and any(not _all(data.get(name, ((0,),) * 2)) for name in LAST_USED_FIELDS):
        add("last_used_move", "LAST_USED_HISTORY_UNREPRESENTED", "Conversion 2 reads lastMoveUsed; the native history is not certified")
    if inventory & DYNAMIC_INVENTORY:
        add("moves", "DYNAMIC_HISTORY_CONTEXT_UNRESOLVED", "Dynamic move acquisition/callers defeat the fixed-inventory inactive-history proof; do not erase lastMove/damage conditioning")
    if LAST_ITEM_FIELD in data and any(type(value) is not int or value < 0 for value in data[LAST_ITEM_FIELD]):
        add(LAST_ITEM_FIELD, "INVALID_LAST_ITEM", "Expected a non-negative item id per active position")
    elif "recycle" in inventory:
        # Ruling G: refused unless no lastItem exists now (the leaf present and 0) and none can be written later (no
        # consumable item held on either side: one held, or stolen by Thief / Covet / Trick, could be eaten and Recycled).
        held = {_vocab(metadata, "items", data["item"][side][p]) for side in range(2) for p in range(6)}
        if LAST_ITEM_FIELD not in data or any(data[LAST_ITEM_FIELD]) or held & RECYCLE_CONSUMABLE_ITEMS:
            add(LAST_ITEM_FIELD, "LAST_ITEM_UNREPRESENTED", "Native has no lastItem; Recycle restores Showdown's lastItem, which the native state cannot carry, and an item held or stealable here could be eaten and Recycled")
    for side, side_name in enumerate(SIDE_NAMES):
        # Transform: the copy is written in place and the saves are only the revert's; native pre_transform is not certified.
        if data.get("transformed", (False, False))[side] or any(not _all(data.get(name, ((0,),)*2)[side])
                for name in TRANSFORM_FIELDS[1:]):
            add(side_name+".transformed", "TRANSFORM_UNREPRESENTED", "A live Transform (or its saved base) needs the native pre_transform mapping, not certified here")
    genders = data.get("gender", ((-1,)*6,)*2)
    if original_genders is not None and genders != original_genders:
        add("gender", "RETAINED_GENDER_CHANGED", "Gender differs from original constructor provenance")
    if certificate is not None and genders != dict(certificate.input_fields).get("gender", ((-1,)*6,)*2):
        add("gender", "RETAINED_GENDER_CHANGED", "Unknown and genderless are distinct immutable constructor values")
    if any(type(g) is not int or g not in (-1, 0, 1, 2) for party in genders for g in party):
        add("gender", "INVALID_RETAINED_GENDER", "Expected immutable codes-1/0/1/2")
    retained_static = certificate.static_native if certificate is not None else original_static or ()
    base_cute = any(extras[5] == "cutecharm" for _, extras in retained_static)
    sensitive = bool(inventory & {"attract"}) or base_cute or any(
        _vocab(metadata, "abilities", a) == "cutecharm" for party in data["ability"] for a in party)
    if sensitive and any(g == -1 for party in genders for g in party):
        add("gender", "GENDER_NOT_RETAINED", "Attract/Cute Charm inventory can read any retained party gender; unknown is not genderless")
    if "lowkick" in inventory and "oracle_species" not in metadata:
        add("species", "WEIGHT_NOT_BOUND", "Low Kick needs source-bound species weights; do not substitute native default1kg")
    alive = [any(hp > 0 for hp in party) for party in data["hp"]]
    done = not all(alive)
    winner = -1 if not done else 0 if alive[0] else 1 if alive[1] else 2
    if bool(data["done"]) != done or data["winner"] != winner:
        add("done/winner", "INCONSISTENT_TERMINAL", "Terminal flags do not match complete party HP")
    # JAX's non-NONE zero clock is permanent. Native Gen3 weather abilities
    # write WEATHER_ABILITY_TURNS=-1; use that convention at construction AND
    # in the JAX future key, not a quotient over arbitrary native clocks.
    # Raw JAX0 remains retained in the certificate/representative; native wire
    # clocks remain unmodified, including malformed/different-clock evidence.
    native_weather_clock = -1 if data["weather"] and data["weather_counter"] == 0 else data["weather_counter"]
    result = {"weather": WEATHER_NAMES[data["weather"]], "weather_turns_remaining": native_weather_clock,
        "terrain": "none", "terrain_turns_remaining": 0, "trick_room": False,
        "trick_room_turns_remaining": 0, "team_preview": False,
        "derived_done": done, "derived_winner": winner, PARTY_ORDER_FIELD: orders,
        "conditional_last": use_last, "conditional_damage": use_damage}
    static = dict(retained_static)
    for side, side_name in enumerate(SIDE_NAMES):
        active = data["active"][side]
        if type(active) is not int or not 0 <= active < 6:
            raise ValueError("invalid active index")
        mons = []
        for p in range(6):
            path = f"{side_name}.pokemon[{p}]"
            names = [_move(metadata, data, side, p, m) for m in data["moves"][side][p]]
            if any(m.startswith("hiddenpower") for m in names) and data["hidden_power_power"][side][p] not in (0, 60, 70):
                add(path+".hidden_power_power", "NATIVE_POWER_CONVENTION", "Native Hidden Power variants represent only60/70 power")
            happy = max(0, min(255, data["happiness"][side][p]))
            if ("return" in names and max(1, happy*10//25) != 102) or "frustration" in names:
                add(path+".happiness", "NATIVE_POWER_CONVENTION", "Native fixed Return/Frustration power differs from retained happiness")
            status = data["status"][side][p]
            if not 0 <= status < len(STATUS_NAMES):
                raise ValueError("unknown major status id")
            origin=data["rest_origin"][side][p]
            counter=data["status_counter"][side][p]
            refund=data["sleep_skipped"][side][p]
            if type(origin) is not bool:
                add(path+".rest_origin", "INVALID_REST_ORIGIN", "Expected explicit boolean producer-owned provenance")
            elif origin:
                if (status != 5 or type(counter) is not int or not 1 <= counter <= 3
                        or type(refund) is not int or not 0 <= refund <= 3):
                    add(path+".rest_origin", "INVALID_REST_SLEEP_STATE", "Rest requires SLEEP, remaining1..3 and refund0..3")
            elif status == 5:
                add(path+".status_counter", "SLEEP_ORIGIN_AND_LATENT_DURATION", "Sampled natural remaining duration is not native elapsed-hazard sleep state")
            elif refund != 0:
                add(path+".sleep_skipped", "INCONSISTENT_SLEEP_REFUND", "A non-sleeping Pokemon cannot retain a sleep-stint refund")
            for name in ("confusion_counter", "encore_move", "encore_counter"):
                if data[name][side][p]:
                    add(path+"."+name, "LATENT_DURATION_CONVENTION", "Sampled remaining duration is not an elapsed-hazard/pending-expiry state")
            knocked = data.get("item_knocked", ((False,)*6,)*2)[side][p]
            if knocked not in (0, 1):
                add(path+".item_knocked", "INVALID_KNOCKED_ITEM", "Expected an explicit boolean knocked-off flag")
            elif knocked and receives:
                # The engine's record lets a knocked-off Pokemon hold a received item, which its next switch-in strips; the
                # native engine has no itemKnockedOff, so it keeps the item there.
                if data["item"][side][p]:
                    add(path+".item_knocked", "KNOCKED_ITEM_STRIP_UNREPRESENTED", "Native has no itemKnockedOff; the received item of a knocked-off holder survives its next native switch-in, which Showdown strips")
                elif inventory & ITEM_GIVING_MOVES:
                    add(path+".item_knocked", "KNOCKED_ITEM_STRIP_UNREPRESENTED", "Native has no itemKnockedOff; an item this knocked-off Pokemon receives in-tree survives its next native switch-in, which Showdown strips")
            elif knocked and data["item"][side][p]:
                add(path+".item_knocked", "INVALID_KNOCKED_ITEM", "A knocked-off Pokemon holds no item")
            elif knocked and "trick" in inventory:
                add(path+".item_knocked", "KNOCKED_ITEM_TRICK_UNREPRESENTED", "Native has no itemKnockedOff; Trick fails on a knocked-off Pokemon in Showdown")
            if data.get("recharge_counter", ((0,)*6,)*2)[side][p]:
                add(path+".recharge_counter", "RECHARGE_UNREPRESENTED", "A live mustrecharge needs the native MUSTRECHARGE volatile and its No Move action mapping, neither certified here")
            # Fidelity M2: live perish, yawn and partial-trap volatiles refuse (no certified native mapping; the yawn and
            # partial-trap durations are hidden sampled values, not native elapsed state).
            if data.get("perish_counter", ((0,)*6,)*2)[side][p]:
                add(path+".perish_counter", "PERISH_UNREPRESENTED", "A live Perish count needs the native PERISH volatile mapping, not certified here")
            if data.get("yawn_counter", ((0,)*6,)*2)[side][p]:
                add(path+".yawn_counter", "YAWN_UNREPRESENTED", "A live Yawn duration is a sampled remaining duration, not native elapsed-hazard state")
            if data.get("partial_trap_counter", ((0,)*6,)*2)[side][p] or data.get("partial_trap_source", ((-1,)*6,)*2)[side][p] != -1:
                add(path+".partial_trap_counter", "PARTIAL_TRAP_UNREPRESENTED", "A live partial trap has a hidden sampled duration and a source link, neither certified here")
            if p != active:
                for name in ("boosts", "volatile", "protect_counter", "substitute_hp", "choice_move", "last_move", "charge_move", "charge_counter", "trap_source"):
                    value = data[name][side][p]
                    empty = value == -1 if name == "trap_source" else _all(value)
                    if not empty:
                        add(path+"."+name, "BENCH_STATE_NOT_REPRESENTED", "Native stores this condition only on the active side")
                if status == 4 and data["status_counter"][side][p]:
                    add(path+".status_counter", "BENCH_TOXIC_COUNT_NOT_REPRESENTED", "Native switches reset the side Toxic counter; a nonzero stored bench count cannot be silently erased")
            types = tuple("typeless" if (t := _vocab(metadata, "types", value)) == "none" else t for value in data["types"][side][p])
            base_types = tuple("typeless" if (t := _vocab(metadata, "types", value)) == "none" else t
                               for value in data["base_types"][side][p])
            stats = data["stats"][side][p]
            if stats[0] != data["max_hp"][side][p]:
                add(path+".stats[0]", "DISTINCT_HP_STAT", "Native exposes maxhp, not an additional distinct immutable HP stat")
            ability = _vocab(metadata, "abilities", data["ability"][side][p])
            base_ability = _vocab(metadata, "abilities", data["base_ability"][side][p])
            extras = static.get(path, ("serious", (85,)*6, "none", 1.0, base_types, base_ability))
            if base_types != extras[4]:
                add(path+".base_types", "RETAINED_BASE_TYPES_CHANGED", "Original types differ from retained constructor evidence")
            if base_ability != extras[5]:
                add(path+".base_ability", "RETAINED_BASE_ABILITY_CHANGED", "Original ability differs from retained constructor evidence")
            gender = {-1:"none", 0:"none", 1:"male", 2:"female"}.get(genders[side][p], "none")
            if certificate is not None and gender != extras[2]:
                add(path+".gender", "RETAINED_GENDER_CHANGED", "Gender is immutable across admitted Gen3 futures")
            extras = (*extras[:2], gender, *extras[3:])
            # Gen 3 batch W19: a recorded (nonzero) constructor nature is the native nature, by name; it must agree with
            # retained constructor evidence. 0 is no record and keeps the retained / default nature unchanged.
            recorded = data[NATURE_FIELD][side][p] if NATURE_FIELD in data else 0
            if recorded:
                named = _vocab(metadata, "natures", recorded)
                if path in dict(retained_static) and dict(retained_static)[path][0] != named:
                    add(path+".nature", "RETAINED_NATURE_CHANGED", "Nature is immutable constructor metadata (W19)")
                extras = (named, *extras[1:])
            if certificate is None and original_static is None and "oracle_species" in metadata:
                species = _vocab(metadata, "species", data["species"][side][p])
                extras = (*extras[:3], _f32(metadata["oracle_species"][species]["weight_kg"]), *extras[4:])
            static[path] = extras
            mon = dict(id=_vocab(metadata, "species", data["species"][side][p]), level=data["level"][side][p],
                types=types, base_types=extras[4], hp=data["hp"][side][p], maxhp=data["max_hp"][side][p],
                ability=ability, base_ability=extras[5], item=_vocab(metadata, "items", data["item"][side][p]),
                nature=extras[0], evs=extras[1], gender=extras[2], weight_kg=extras[3],
                attack=stats[1], defense=stats[2], special_attack=stats[3], special_defense=stats[4], speed=stats[5],
                status=STATUS_NAMES[status], rest_turns=counter if origin else 0, sleep_turns=0,
                rest_sleep_pending_refund=refund if origin else 0,
                pre_transform="", terastallized=False, tera_type="normal",
                moves=tuple(dict(id=name, disabled=bool(disabled), pp=pp) for name, disabled, pp in
                    zip(names, data["disabled"][side][p], data["pp"][side][p], strict=True)))
            if any(not -32768 <= mon[k] <= 32767 for k in ("hp", "maxhp", "attack", "defense", "special_attack", "special_defense", "speed")) or any(not 0 <= m["pp"] <= 127 for m in mon["moves"]):
                add(path, "NATIVE_INTEGER_RANGE", "State cannot be represented without narrowing native integers")
            if data["choice_move"][side][p]:
                if any(data["disabled"][side][p]) or mon["item"] != "choiceband":
                    add(path+".choice_move", "AMBIGUOUS_DISABLED_LOCK", "Native disabled slots cannot distinguish independent disable and Choice lock")
                lock = data["choice_move"][side][p]
                if sum(m == lock for m in data["moves"][side][p]) != 1:
                    add(path+".choice_move", "AMBIGUOUS_LOCK_SLOT", "Choice lock does not identify exactly one native slot")
                mon["moves"] = tuple(dict(m, disabled=m["disabled"] or original != lock)
                    for m, original in zip(mon["moves"], data["moves"][side][p], strict=True))
            mons.append(mon)
        bits = data["volatile"][side][active]
        if bits & ~sum(VOLATILES):
            add(side_name+".volatile", "UNMAPPED_VOLATILE_BITS", f"Unknown or live Focus Punch bits {bits & ~sum(VOLATILES)}")
        volatiles = {name for bit, name in VOLATILES.items() if bits & bit}
        if data["substitute_hp"][side][active] > 0:
            volatiles.add("substitute")
        if mons[active]["ability"] == "truant":
            # Native Truant is one volatile: the holder loafs while it is present and the residual flips it.
            # truant_state decides which engine leaf is that state. clock_only: the before-move check reads the
            # clock truant_loaf, and the engine's TRUANT bit carries nothing of its own. clock_and_volatile: it
            # reads the TRUANT bit, and the residual sets the bit from the flipped clock, so one native volatile
            # carries the holder only while the two agree.
            clock = bool(data.get("truant_loaf", ((False,)*6,)*2)[side][active])
            held = bool(bits & TRUANT_BIT)
            volatiles.discard("truant")
            if record.truant_state == "clock_only":
                loafs = clock
            else:
                if clock != held:
                    add(side_name+".truant", "TRUANT_CLOCK_VOLATILE_SPLIT",
                        "The Truant clock and its before-move volatile differ; one native volatile cannot carry both")
                loafs = held
            if loafs:
                volatiles.add("truant")
        charge, ticks = data["charge_move"][side][active], data["charge_counter"][side][active]
        if charge or ticks:
            if _vocab(metadata, "moves", charge) != "solarbeam" or ticks != 1:
                add(side_name+".charge", "UNMAPPED_CHARGE_STATE", "Only the complete-boundary single Solar Beam release is mapped")
            else:
                volatiles.add("solarbeam")
        source = data["trap_source"][side][active]
        if source >= 0:
            if source != data["active"][1-side] or data["hp"][1-side][source] <= 0:
                add(side_name+".trap_source", "UNMAPPED_TRAP_SOURCE", "Move trap source must be the live opposing active")
            volatiles.add("trapped")
        conditions = {k: 0 for k in CONDITIONS}
        # These are documented future-law quotients, NOT raw-state equality.
        # Native Protect uses min(streak,3) as a success exponent; JAX stores
        # the next attempt denominator. Native Toxic saturates14, JAX15, but
        # both next ticks use min(counter,14)+1 and preserve that saturation.
        denominator = data["protect_counter"][side][active]
        protect = {0: 0, 2: 1, 4: 2, 8: 3}.get(denominator)
        if protect is None:
            add(side_name+".protect_counter", "INVALID_PROTECT_DENOMINATOR", "Live JAX denominator must be0/2/4/8")
        toxic = data["status_counter"][side][active] if data["status"][side][active] == 4 else 0
        if toxic < 0:
            add(side_name+".status_counter", "INVALID_TOXIC_COUNTER", "Negative Toxic count")
        conditions.update(spikes=data["spikes"][side], protect=protect if protect is not None else 0,
            toxic_count=min(toxic, 14))
        last = "move:none"
        if use_last:
            kind, index = data["last_action_kind"][side], data["last_action_index"][side]
            if kind == 3:
                last = "move:struggle"
            elif kind == 2:
                last = f"move:{index}"
            elif kind == 1:
                last = f"switch:{index}"
        expected_request = data["hp"][side][active] <= 0 and alive[side]
        if bool(data["forced_switch"][side]) != expected_request and not data["pending_residual"]:
            add(side_name+".forced_switch", "INCONSISTENT_REQUEST", "Replacement request disagrees with active HP")
        saved_move = "none"
        if boundary in ("suspended", "coupled-output") and data["pending_residual"] and data["queued_actor"] == side:
            slot = data["queued_actions"][side]
            if type(slot) is not int or not 0 <= slot < 4:
                add(side_name+".queued_actions", "INVALID_QUEUED_SLOT", "Saved action must identify an exact move slot")
            else:
                saved_move = mons[active]["moves"][slot]["id"]
        result[side_name] = dict(pokemon=tuple(mons), active_index=str(active),
            side_conditions=conditions, volatile_status_durations={k: 0 for k in DURATIONS},
            volatile_statuses=tuple(sorted(volatiles)), substitute_health=data["substitute_hp"][side][active],
            **{name+"_boost": data["boosts"][side][active][i] for i, name in enumerate(BOOST_NAMES)},
            wish=(data["wish_counter"][side], data["wish_amount"][side]), future_sight=(0, "0"),
            force_switch=bool(data["forced_switch"][side]) if boundary == "suspended" or (boundary == "coupled-output" and data["pending_residual"]) else False,
            switch_out_move_second_saved_move=saved_move,
            baton_passing=bool(data["baton_pass"][side]) if boundary in ("suspended", "coupled-output") else False, shed_tailing=False,
            force_trapped=bool(data["trapped"][side]), last_used_move=last, slow_uturn_move=False)
    return result, gaps, tuple(sorted(static.items())), use_last, use_damage


def _construct_native(expected, module):
    """Shared physical constructor; boundary policy is applied before this call."""
    arguments = {k: v for k, v in expected.items() if k not in (*SIDE_NAMES, "derived_done", "derived_winner",
        "conditional_last", "conditional_damage", PARTY_ORDER_FIELD)}   # the order is an external carry, not a native argument
    for name in SIDE_NAMES:
        side = dict(expected[name])
        side["pokemon"] = [module.Pokemon(**dict(mon, moves=[module.Move(**move) for move in mon["moves"]])) for mon in side["pokemon"]]
        side["side_conditions"] = module.SideConditions(**side["side_conditions"])
        side["volatile_status_durations"] = module.VolatileStatusDurations(**side["volatile_status_durations"])
        side["volatile_statuses"] = set(side["volatile_statuses"])
        arguments[name] = module.Side(**side)
    return module.State(**arguments)


def native_input_from_jax(state, index, metadata, *, module=None):
    """Construct all12 native mons and a field certificate, or return REFUSED."""
    raw = ()
    try:
        data = _sample(state, index)
        raw = _freeze(data)
    except (ValueError, KeyError, IndexError, TypeError) as error:
        return Refused((Gap("schema", "INVALID_INPUT", str(error)),), raw)
    return _native_input_from_data(data, metadata, module=module)


def _native_input_from_data(data, metadata, *, module=None,
                            original_static=None, original_genders=None):
    raw = _freeze(data)
    try:
        expected, gaps, static, last, damage = _prepare(data, metadata,
            original_static=original_static, original_genders=original_genders)
    except (ValueError, KeyError, IndexError, TypeError) as error:
        return Refused((Gap("schema", "INVALID_INPUT", str(error)),), raw)
    if gaps:
        return Refused(tuple(gaps), raw)
    inactive = tuple((name, data[name]) for name in ("keys", "turn", "queued_actor", "queued_actions", "queued_stall",
        "residual_draws", "phazing_draws", "secondary_draws", "sleep_talk_draws", "replacement_count"))
    # Optional inactive leaves, in this order. (A loop over leaf names: "queued_run_switch" is also a replay-rule
    # choice word, and this compares state leaf names, not rule values.)
    for name in ("effect_draws", "shed_skin_draws", "queued_switch_target", "queued_run_switch", *SIDE_CONDITION_FIELDS,
                 RANDOM_POWER_FIELD, RESIDUAL_TIES_FIELD, MULTIHIT_FIELD, *FUTURE_SLOT_FIELDS, DELAYED_ACCURACY_FIELD,
                 STOCKPILE_FIELD, LOCK_FATIGUE_FIELD, ITEM_PICK_FIELD, *RESTRICTION_FIELDS, *LOCK_ON_FIELDS,
                 CRIT_THIRD_FIELD, LAST_ITEM_FIELD, *W26_FIELDS, BOUNCE_ACCURACY_FIELD,
                 *ATTACK_RECORD_FIELDS, *CALLER_STREAM_FIELDS):
        if name in data:inactive += ((name, data[name]),)
    certificate = Certificate(tuple((k, FIELD_POLICY[k]) for k in sorted(data)),
        tuple((k, NATIVE_PATHS[k]) for k in sorted(data)), raw, static, _metadata_sha(metadata), last, damage, inactive)
    module = import_module("poke_engine") if module is None else module
    try:
        native = _construct_native(expected, module)
        raw_native = native.to_string()
    except (ValueError, TypeError, AttributeError) as error:
        return Refused((Gap("native", "CONSTRUCTION_FAILED", str(error)),), raw)
    actual = canonical_native_future(native, certificate, installations=no_installation())
    if isinstance(actual, Refused):
        return actual
    if actual.key != tuple(_flat(expected)):
        return Refused((Gap("native", "CONSTRUCTION_NOT_LOSSLESS", repr(field_differences(tuple(_flat(expected)), actual.key))),), raw, raw_native)
    return NativeInput(native, certificate, raw_native)


def canonical_jax_future(state, index, metadata, *, certificate):
    """Immutable complete represented key; retain every raw JAX field separately."""
    raw = ()
    try:
        data = _sample(state, index)
        # _sample has recursively frozen every value already. Retain the same
        # sorted complete record without walking all party fields a second time.
        raw = tuple((str(name), value) for name, value in sorted(data.items()))
        expected, gaps, _, last, damage = _prepare(data, metadata, certificate)
    except (ValueError, KeyError, IndexError, TypeError) as error:
        return Refused((Gap("schema", "INVALID_FUTURE", str(error)),), raw)
    if last != certificate.conditional_last or damage != certificate.conditional_damage:
        gaps.append(Gap("moves", "CONDITIONAL_MECHANICS_CHANGED", "Move inventory changed native tracking context; require a new correspondence certificate"))
    return Refused(tuple(gaps), raw) if gaps else CanonicalFuture(tuple(_flat(expected)), certificate, raw)


def _bool(value):
    if value not in ("true", "false"):
        raise ValueError("invalid native bool")
    return value == "true"


def _native_wire(raw):
    parts = raw.split("/")
    if len(parts) != 6:
        raise ValueError("unknown native State wire layout")
    result = {}
    for side_name, wire in zip(SIDE_NAMES, parts[:2], strict=True):
        fields = wire.split("=")
        if len(fields) != 29:
            raise ValueError("unknown native Side wire layout")
        mons = []
        for mon_wire in fields[:6]:
            m = mon_wire.split(",")
            if len(m) < 29:
                raise ValueError("incomplete native Pokemon wire layout")
            mon = {name: int(value) if name in INT_MON else _f32(value) if name == "weight_kg" else
                   tuple(map(int, value.split(";"))) if name == "evs" else value.lower()
                   for name, value in zip(MON_FIELDS, m[:22], strict=True)}
            mon["types"] = (mon.pop("type0"), mon.pop("type1"))
            mon["base_types"] = (mon.pop("base_type0"), mon.pop("base_type1"))
            mon["moves"] = tuple(dict(id=mv[0].lower(), disabled=_bool(mv[1]), pp=int(mv[2]))
                for value in m[22:26] if len(mv := value.split(";")) == 3)
            if len(mon["moves"]) != 4:
                raise ValueError("invalid native move layout")
            mon.update(terastallized=_bool(m[26]), tera_type=m[27].lower(), gender=m[28].lower(),
                pre_transform="", rest_sleep_pending_refund=0)
            for trailing in m[29:]:
                if trailing.startswith("refund:"):
                    mon["rest_sleep_pending_refund"] = int(trailing.removeprefix("refund:"))
                elif not mon["pre_transform"]:
                    mon["pre_transform"] = trailing
                else:
                    raise ValueError("unknown optional native Pokemon field")
            mons.append(mon)
        conditions = fields[7].split(";")
        durations = fields[9].split(";")
        if len(conditions) != len(CONDITIONS) or len(durations) != len(DURATIONS):
            raise ValueError("unknown native condition/duration layout")
        result[side_name] = dict(pokemon=tuple(mons), active_index=fields[6],
            side_conditions=dict(zip(CONDITIONS, map(int, conditions), strict=True)),
            volatile_status_durations=dict(zip(DURATIONS, map(int, durations), strict=True)),
            volatile_statuses=tuple(sorted(v.lower() for v in fields[8].split(":") if v)),
            substitute_health=int(fields[10]),
            **{name+"_boost": int(fields[11+i]) for i, name in enumerate(BOOST_NAMES)},
            wish=(int(fields[18]), int(fields[19])), future_sight=(int(fields[20]), fields[21]),
            force_switch=_bool(fields[22]), switch_out_move_second_saved_move=fields[23].lower(),
            baton_passing=_bool(fields[24]), shed_tailing=_bool(fields[25]), force_trapped=_bool(fields[26]),
            last_used_move=fields[27].lower(), slow_uturn_move=_bool(fields[28]))
    for index, name in ((2, "weather"), (3, "terrain")):
        field = parts[index].split(";")
        if len(field) != 2:
            raise ValueError("invalid native field clock")
        result[name] = field[0].lower()
        result[name+"_turns_remaining"] = int(field[1])
    trick = parts[4].split(";")
    if len(trick) != 2:
        raise ValueError("invalid native trick room")
    result.update(trick_room=_bool(trick[0]), trick_room_turns_remaining=int(trick[1]), team_preview=_bool(parts[5]))
    return result


def _engine_refunds_sleep_at_departure():
    """The JAX engine's sleep-refund rule (canonical futures are compared against that engine)."""
    from pokezero.replay_rules import engine_rules
    return engine_rules().sleep_skipped_time_refund == "refund_at_switch_out"


def _fold_bench_rest_refund(mon):
    """Native credits a Rest sleeper's pending Sleep Talk/Snore refund when it next enters; an engine that refunds
    at departure (entry.depart) has already credited a benched sleeper and stores no refund. No attempt can happen on
    the bench, so the two agree before every attempt: the canonical (engine-convention) bench member carries the
    refund in its timer, capped at 3 as entry.depart caps it. The raw native wire is kept unchanged."""
    if (_engine_refunds_sleep_at_departure() and mon["status"] == "sleep"
            and 1 <= mon["rest_turns"] <= 3 and mon["sleep_turns"] == 0
            and 1 <= mon["rest_sleep_pending_refund"] <= 3):
        mon["rest_turns"] = min(3, mon["rest_turns"] + mon["rest_sleep_pending_refund"])
        mon["rest_sleep_pending_refund"] = 0


def no_installation():
    """The evidence for the certificate's own root (nothing has been executed since it)."""
    from .party_order import InstallEvidence
    return (InstallEvidence(), InstallEvidence())


def step_installations(data, actions, reachable_names):
    """Both sides' installation evidence for one step of the sampled root `data` under the bound nine-slot `actions`.

    `reachable_names`: per side, the names of every move its closed selected set can run (Sleep Talk callables and an
    Encore lock included). All three are known before either engine executes."""
    from .party_order import InstallEvidence
    forced = tuple(bool(f) for f in data["forced_switch"])
    replacement = any(forced)
    out = []
    for side in range(2):
        action, active = actions[side], data["active"][side]
        switch = None
        if action >= 4 and (not replacement or forced[side]):
            switch = [p for p in range(6) if p != active][action - 4]
        foe = () if replacement else reachable_names[1 - side]
        out.append(InstallEvidence(switch, bool(DRAG_MOVES & set(foe)), "pursuit" in foe))
    return tuple(out)


def plan_installations(plan):
    """step_installations for a bound chance_consumers / phase_d_chance ConsumerPlan."""
    names = plan.metadata["vocabulary"]["moves"]
    return step_installations(dict(plan.native_actions.raw_jax), plan.native_actions.raw_actions,
        tuple(tuple(names[move] for move in moves) for moves in plan.reachable_moves))


def _native_party_order(values, certificate, installations):
    """The native key's order: the certificate's root carry advanced by the native side's own evidence.

    Without bound evidence the request is unknown: a side the opposing party cannot drag had at most one installation in
    the step, which the native active decides; any other side refuses."""
    from .party_order import InstallEvidence, UNAVAILABLE, UNKNOWN_SWITCH, PartyOrderError, host_native_successor, require_host
    root = dict(certificate.input_fields)
    if PARTY_ORDER_FIELD not in root:
        raise PartyOrderError(UNAVAILABLE, "the certificate's root carries no party order")
    orders = require_host(root[PARTY_ORDER_FIELD], root["active"], root["species"])
    if installations is None:
        moves = [{move["id"] for mon in values[name]["pokemon"] for move in mon["moves"]} for name in SIDE_NAMES]
        installations = tuple(InstallEvidence(UNKNOWN_SWITCH, bool(DRAG_MOVES & moves[1 - side])) for side in range(2))
    final = tuple(int(values[name]["active_index"]) for name in SIDE_NAMES)
    return host_native_successor(orders, root["active"], root["species"], final, installations)


def canonical_native_future(native_state, certificate, *, installations=None):
    """Parse complete bound wire state; unknown live native-only fields refuse.

    `installations`: the step's InstallEvidence per side (step_installations), no_installation() for the certificate's
    own root, or None when the caller has none (_native_party_order)."""
    return _canonical_native_future(native_state, certificate, installations=installations)


def _canonical_native_future(native_state, certificate, *, boundary="ordinary", installations=None):
    if boundary not in ("ordinary", "suspended", "coupled-output"):
        raise ValueError("unknown correspondence boundary policy")
    from .party_order import PartyOrderError
    raw = native_state if isinstance(native_state, str) else native_state.to_string()
    gaps = []
    try:
        values = _native_wire(raw)
        inventory = {m["id"] for side in SIDE_NAMES for mon in values[side]["pokemon"] for m in mon["moves"]}
        use_last, use_damage = bool(inventory & CONDITIONAL_LAST), bool(inventory & CONDITIONAL_DAMAGE)
        if (use_last, use_damage) != (certificate.conditional_last, certificate.conditional_damage):
            gaps.append(Gap("moves", "CONDITIONAL_MECHANICS_CHANGED", "PyState.into recomputes tracking from all12 move inventories"))
        for name in SIDE_NAMES:
            side = values[name]
            # In the bound Gen3 source, ordinary departure removes SUBSTITUTE
            # but leaves substitute_health's scalar storage behind. Damage
            # reads it only under the volatile guard. A new Substitute sets
            # it to maxhp//4 (the reversible instruction stores new-old).
            # Thus this absent-volatile value cannot affect a future law.
            # Do not erase an active/Baton-carried Substitute, or malformed
            # storage outside native nonnegative i16. Existing suspension
            # guards below still refuse the whole state; original wire bytes
            # remain raw_native regardless of any canonicalization.
            if not 0 <= side['substitute_health'] <= 32767:
                gaps.append(Gap(name+'.substitute_health', 'INVALID_NATIVE_SUBSTITUTE_HEALTH',
                                repr(side['substitute_health'])))
            elif 'substitute' not in side['volatile_statuses']:
                side['substitute_health'] = 0
            allowed = set(VOLATILES.values()) | {"substitute", "truant", "solarbeam", "trapped"}
            unknown = set(side["volatile_statuses"]) - allowed
            if unknown:
                gaps.append(Gap(name+".volatile_statuses", "NATIVE_UNREPRESENTED_VOLATILE", repr(sorted(unknown))))
            for field, value in side["side_conditions"].items():
                if value and field not in {"spikes", "protect", "toxic_count"}:
                    gaps.append(Gap(name+".side_conditions."+field, "NATIVE_UNREPRESENTED_CONDITION", repr(value)))
            if side["side_conditions"]["protect"] < 0 or side["side_conditions"]["toxic_count"] < 0:
                gaps.append(Gap(name+".side_conditions", "INVALID_NATIVE_COUNTER", "Negative Protect/Toxic count"))
            side["side_conditions"]["protect"] = min(side["side_conditions"]["protect"], 3)
            side["side_conditions"]["toxic_count"] = min(side["side_conditions"]["toxic_count"], 14)
            for field, value in side["volatile_status_durations"].items():
                if value:
                    gaps.append(Gap(name+".volatile_status_durations."+field, "LATENT_DURATION_CONVENTION", repr(value)))
            counter,amount = side["wish"]
            if not 0 <= counter <= 127 or not 0 <= amount <= 32767:
                gaps.append(Gap(name+".wish", "INVALID_NATIVE_WISH_HISTORY",
                                "Expected nonnegative native i8 counter and i16 stored amount"))
            for field in ("future_sight", "force_switch", "baton_passing", "shed_tailing", "slow_uturn_move"):
                if boundary in ("suspended", "coupled-output") and field in ("force_switch", "baton_passing"):
                    continue  # explicit capsule policy validates these live fields
                value = side[field]
                if value not in (False, (0, 0), (0, "0")):
                    gaps.append(Gap(name+"."+field, "NATIVE_LIVE_FUTURE_FIELD", repr(value)))
            if boundary == "ordinary" and side["switch_out_move_second_saved_move"] != "none":
                gaps.append(Gap(name+".switch_out_move_second_saved_move", "LIVE_SUSPENSION_INTERFACE", "Saved action must not be erased"))
            active_index = int(side["active_index"])
            for p, mon in enumerate(side["pokemon"]):
                original = dict(certificate.static_native)[f"{name}.pokemon[{p}]"]
                expected_gender = original[2]
                if mon["gender"] != expected_gender:
                    gaps.append(Gap(f"{name}.pokemon[{p}].gender", "NATIVE_GENDER_CHANGED", "Retained constructor gender changed"))
                if mon["base_types"] != original[4]:
                    gaps.append(Gap(f"{name}.pokemon[{p}].base_types", "NATIVE_BASE_TYPES_CHANGED", "Retained original types changed"))
                if mon["base_ability"] != original[5]:
                    gaps.append(Gap(f"{name}.pokemon[{p}].base_ability", "NATIVE_BASE_ABILITY_CHANGED", "Retained original ability changed"))
                if mon["pre_transform"]:
                    gaps.append(Gap(f"{name}.pokemon[{p}].pre_transform", "NATIVE_LIVE_FUTURE_FIELD", repr(mon["pre_transform"])))
                rest,elapsed,refund=mon["rest_turns"],mon["sleep_turns"],mon["rest_sleep_pending_refund"]
                if mon["status"] == "sleep" and rest > 0:
                    if not 1 <= rest <= 3 or elapsed != 0 or not 0 <= refund <= 3:
                        gaps.append(Gap(f"{name}.pokemon[{p}].rest_turns", "INVALID_NATIVE_REST_SLEEP_STATE", "Rest requires remaining1..3, elapsed0 and refund0..3"))
                    elif p != active_index:
                        _fold_bench_rest_refund(mon)
                else:
                    for field in ("rest_sleep_pending_refund", "rest_turns", "sleep_turns"):
                        if mon[field]:
                            gaps.append(Gap(f"{name}.pokemon[{p}].{field}", "NATIVE_LIVE_FUTURE_FIELD", repr(mon[field])))
                    if mon["status"] == "sleep":
                        gaps.append(Gap(f"{name}.pokemon[{p}].status", "SLEEP_ORIGIN_AND_LATENT_DURATION", "Native natural elapsed sleep cannot be silently projected"))
                if mon["terastallized"]:
                    gaps.append(Gap(f"{name}.pokemon[{p}].terastallized", "NATIVE_UNREPRESENTED_FIELD", "No JAX Gen3 Tera state"))
        if values["terrain"] != "none" or values["terrain_turns_remaining"] or values["trick_room"] or values["trick_room_turns_remaining"] or values["team_preview"]:
            gaps.append(Gap("native.field", "NATIVE_UNREPRESENTED_FIELD", "Terrain/trick-room/team-preview has no JAX correspondence"))
        alive = [any(mon["hp"] > 0 for mon in values[name]["pokemon"]) for name in SIDE_NAMES]
        done = not all(alive)
        values.update(derived_done=done, derived_winner=-1 if not done else 0 if alive[0] else 1 if alive[1] else 2,
            conditional_last=use_last, conditional_damage=use_damage)
        try:
            values[PARTY_ORDER_FIELD] = _native_party_order(values, certificate, installations)
        except PartyOrderError as error:
            gaps.append(Gap(PARTY_ORDER_FIELD, error.code, str(error)))
    except (ValueError, IndexError, TypeError) as error:
        gaps.append(Gap("native.schema", "UNKNOWN_NATIVE_LAYOUT", str(error)))
    if gaps:
        return Refused(tuple(gaps), certificate.input_fields, raw)
    return CanonicalFuture(tuple(_flat(values)), certificate, raw_native=raw)


def field_differences(left, right):
    """Keep exact field paths and both values; no tolerances or HP-only fallback."""
    a, b = dict(left.key if isinstance(left, CanonicalFuture) else left), dict(right.key if isinstance(right, CanonicalFuture) else right)
    return tuple((path, a.get(path, "<MISSING>"), b.get(path, "<MISSING>"))
                 for path in sorted(a.keys() | b.keys()) if a.get(path, "<MISSING>") != b.get(path, "<MISSING>"))


def native_actions_from_jax(state, index, actions, native_input, *, exact_move_slots=False):
    """Exact nine-slot action identities, never public-string first-match coercion.

    Mirrors state.usable_moves/legal_actions and the selected ability traps in
    transition.action_mask. Native MoveChoice::from_string scans EVERY inactive
    Pokemon before moves and scans move slots in order, even disabled/0PP slots.
    Duplicate strings refuse on the public parser path. The explicit slot API
    addresses move and inactive party slots directly, so it needs no uniqueness.
    Public generate_instructions takes bare switch species IDs, not the
    human-facing `switch <species>` strings exported by search option displays.
    """
    raw = ()
    original = _freeze(actions)
    def refuse(code, detail):
        return Refused((Gap("actions", code, detail),), raw,
            native_input.raw_native if isinstance(native_input, NativeInput) else None,
            raw_actions=original)
    try:
        if type(exact_move_slots) is not bool:
            raise ValueError("EXPLICIT_SLOT_API_POLICY_REQUIRED")
        if not isinstance(native_input, NativeInput):
            return refuse("INPUT_NOT_ADMITTED", "A bound NativeInput certificate is required")
        data = _sample(state, index)
        raw = _freeze(data)
        if raw != native_input.certificate.input_fields or native_input.state.to_string() != native_input.raw_native:
            return refuse("ACTION_ROOT_BINDING_CHANGED", "Actions must address the exact constructed JAX/native root")
        if not isinstance(original, tuple) or len(original) != 2 or any(type(a) is not int or not 0 <= a <= 8 for a in original):
            return refuse("INVALID_NINE_ACTION_REQUEST", "Two integer actions in0..8 required")
        if data["done"]:
            return refuse("TERMINAL_NO_ACTION", "Terminal states have no scientific action request")
        native = _native_wire(native_input.raw_native)
        active = data["active"]
        hp = [data["hp"][side][active[side]] for side in range(2)]
        forced = [bool(data["forced_switch"][s]) or hp[s] <= 0 for s in range(2)]
        replacement = any(forced)
        result = []
        for side, action in enumerate(original):
            if replacement and not forced[side]:
                result.append("none")  # genuine ignored waiter, never Struggle
                continue
            p = active[side]
            own = native[SIDE_NAMES[side]]["pokemon"][p]
            foe = native[SIDE_NAMES[1-side]]["pokemon"][active[1-side]]
            bench = [i for i in range(6) if i != p]
            usable = [pp > 0 and not disabled and (not data["choice_move"][side][p] or move == data["choice_move"][side][p])
                for move, pp, disabled in zip(data["moves"][side][p], data["pp"][side][p], data["disabled"][side][p], strict=True)]
            charge = data["charge_move"][side][p]
            if charge:
                usable = [move == charge for move in data["moves"][side][p]]
                if not any(usable):
                    return refuse("COPIED_CHARGE_ACTION_UNREPRESENTED", "JAX fallback release has no matching public native move slot")
            if action < 4:
                if forced[side]:
                    return refuse("ILLEGAL_REPLACEMENT_MOVE", repr(original))
                if not any(usable):
                    if action != 0:
                        return refuse("ILLEGAL_STRUGGLE_SLOT", "Synthetic Struggle occupies canonical slot0 only")
                    result.append("struggle")
                    continue
                if not usable[action]:
                    return refuse("ILLEGAL_MOVE_SLOT", repr(original))
                name = own["moves"][action]["id"]
                if name in {"none", "struggle"}:
                    return refuse("RESERVED_MOVE_ID", "Real move slot must not turn into a public wait/synthetic action")
                if not exact_move_slots and sum(move["id"] == name for move in own["moves"]) != 1:
                    return refuse("DUPLICATE_MOVE_ID", "Public native string cannot bind one selected move slot")
                if not exact_move_slots and any(native[SIDE_NAMES[side]]["pokemon"][b]["id"] == name for b in bench):
                    return refuse("MOVE_SWITCH_STRING_COLLISION", "Native parser scans all inactive species before move slots")
                result.append(name)
            else:
                target = bench[action-4]
                target_mon = native[SIDE_NAMES[side]]["pokemon"][target]
                grounded = "flying" not in own["types"] and own["ability"] != "levitate"
                ability_trap = hp[side] > 0 and hp[1-side] > 0 and (foe["ability"] == "shadowtag" or
                    (foe["ability"] == "magnetpull" and "steel" in own["types"]) or
                    (foe["ability"] == "arenatrap" and grounded))
                linked = data["trap_source"][side][p] == active[1-side] and hp[1-side] > 0
                trapped = data["trapped"][side] or bool(data["volatile"][side][p] & 8) or linked or bool(charge) or ability_trap
                if target_mon["hp"] <= 0 or (trapped and not forced[side]):
                    return refuse("ILLEGAL_SWITCH", repr(original))
                name = target_mon["id"]
                if not exact_move_slots and (name in {"none", "struggle"} or sum(native[SIDE_NAMES[side]]["pokemon"][b]["id"] == name for b in bench) != 1):
                    return refuse("DUPLICATE_OR_RESERVED_SWITCH_ID", "Public parser must identify exactly this inactive party slot, including fainted duplicates")
                result.append(name)
        action_type = NativeMoveSlotActions if exact_move_slots else NativeActions
        return action_type(tuple(result), original, raw, native_input.raw_native)
    except (ValueError, IndexError, TypeError, KeyError, AttributeError) as error:
        return refuse("INVALID_ACTION_BINDING", str(error))
