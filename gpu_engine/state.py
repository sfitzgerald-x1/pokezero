"""Batched structure-of-arrays state and nine-action layout for the spike.

No battle transition is implemented here. Empty states are storage fixtures,
not generated teams, and cannot supply games-per-second measurements.
"""
from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp

from . import request_law
from . import locked_moves as locks   # Gen 3 batch W06: the frozen M03 module (jax only; no state import)

FLINCH = 1  # volatile bit 0; cleared at the end of each ordinary turn
LEECH_SEED = 4  # volatile bit 2; opposite singles slot receives the drain
ROOTED = 8  # represented Ingrain condition; the move itself remains pending
FOCUS_PUNCH = 16  # original queued move prepared before the ordinary turn
FOCUS_LOST = 32   # direct damaging hit landed since that preparation
# volatiles.destinybond (data/moves.ts Destiny Bond): set when the move executes,
# cleared at the holder's next move attempt (BeforeMove or MoveAborted), on
# switch-out (depart zeroes volatile) and at a faint; never Baton-passed.
DESTINY_BOND = 64
ATTRACT = 128  # noCopy; source is the opposing active, cleared on its departure
# Showdown 24c80eef (commit 477b52cd0, data/mods/gen3/abilities.ts:248-264, data/abilities.ts:5207):
# volatiles['truant'] mirrors truantTurn on native Truant SwitchIn and order-27 Residual, is cleared by
# clearVolatile on switch-out/faint (unlike truantTurn), is copied by Baton Pass (no noCopy), and is
# what Gen 3 onBeforeMove (inherited from gen4/abilities.ts:570) and Pursuit (gen3/moves.ts:491) check.
TRUANT = 256  # volatile bit 8
# Gen 3 batch W18 (g07_volatile_bits.md:31; WIRE-RULINGS W18 "State", X8 F-CRIT row): volatiles.focusenergy, bit 9. Set by
# Focus Energy (data/moves.ts:5977-6006; a second use fails, no onRestart); Baton-copied (no noCopy); not cleared by Gen 3
# Haze; not copied by Transform; cleared on departure (entry.depart zeroes the mask) and at a faint (clearVolatile).
FOCUS_ENERGY = 512  # volatile bit 9


class BattleState(NamedTuple):
    species: jax.Array             # [B,2,6]
    level: jax.Array               # [B,2,6]
    hidden_power_type: jax.Array   # [B,2,6], Pokemon's derived type, not alias
    hidden_power_power: jax.Array  # [B,2,6], derived from accepted pool IVs
    happiness: jax.Array           # [B,2,6], Showdown team-object default 255
    gender: jax.Array              # [B,2,6], -1 unknown,0 genderless,1 male,2 female
    types: jax.Array               # [B,2,6,2]; type IDs require the pool vocabulary
    base_types: jax.Array          # [B,2,6,2], immutable original constructor types
    stats: jax.Array               # [B,2,6,6]: HP,Atk,Def,SpA,SpD,Spe
    hp: jax.Array                  # [B,2,6]
    max_hp: jax.Array              # [B,2,6]
    status: jax.Array              # [B,2,6]
    status_counter: jax.Array      # [B,2,6]
    sleep_skipped: jax.Array       # [B,2,6], Gen3 Sleep Talk turns restored on entry
    rest_origin: jax.Array         # [B,2,6] bool, current sleep stint was created by Rest
    moves: jax.Array               # [B,2,6,4]
    pp: jax.Array                  # [B,2,6,4]
    # Gen 3 batch W10 (WIRE-RULINGS M08.R3, open design question P11): DERIVED from disable_move / disable_counter by
    # canonical move identity (restrictions.disable_mask) wherever a Disable is or was live; the step re-derives it, so a
    # Transform or a slot change can never leave a stale slot interpretation. Nothing else may write it for Disable.
    disabled: jax.Array            # [B,2,6,4]
    choice_move: jax.Array         # [B,2,6], locked move ID; zero means unlocked
    # last_move CONTRACT (Gen 3 batch W10; reviewer's write-ahead verdict section 3, binding): Showdown's pokemon.lastMove
    # identity, a move id with 0 = no record (Struggle is its own nonzero id). Written ONLY where Showdown's moveUsed runs:
    # the ordinary runMove after the lock / Encore OverrideAction and the BeforeMove and PP gates (the OUTER move: the
    # Encore-forced or Choice-locked move, a caller such as Sleep Talk even when its inner selection then fails, never the
    # inner called move, the submitted slot or a transport placeholder), and the switch-time Pursuit interception's own
    # explicit moveUsed (pursuit.intercept). A move prevented before moveUsed (BeforeMove, MoveAborted, no PP) keeps the
    # previous identity; a later miss, immunity, Protect or failure never undoes a record. It is an identity, independent
    # of slot contents: a slot overwrite or Transform neither rewrites nor reinterprets it, and every comparison
    # (Disable, Torment, Spite, Grudge, Encore) goes through restrictions.RestrictionTable.canon, which folds every
    # Hidden Power alias to one id. Departure, faint and a Baton recipient CLEAR it; it is never transferred. Never derive
    # it (or disable_move) from last_action_index, which is side-owned dispatch-slot history.
    last_move: jax.Array           # [B,2,6], pokemon.lastMove identity (contract above); not action-slot history
    last_action_kind: jax.Array    # [B,2], NONE/SWITCH/MOVE/STRUGGLE; side-owned
    last_action_index: jax.Array   # [B,2], party/dispatch slot, or -1 for NONE/STRUGGLE
    encore_move: jax.Array         # [B,2,6], noCopy forced caller; zero inactive
    encore_counter: jax.Array      # [B,2,6], remaining residual ticks
    charge_move: jax.Array         # [B,2,6], selected Solar Beam hard lock
    charge_counter: jax.Array      # [B,2,6], includes charging turn's residual
    item: jax.Array                # [B,2,6]
    ability: jax.Array             # [B,2,6]
    base_ability: jax.Array        # [B,2,6], immutable original constructor ability
    boosts: jax.Array              # [B,2,6,7]: Atk,Def,SpA,SpD,Spe,Acc,Eva
    volatile: jax.Array            # [B,2,6], uint32 bitmask
    confusion_counter: jax.Array   # [B,2,6]
    protect_counter: jax.Array     # [B,2,6]
    substitute_hp: jax.Array       # [B,2,6]
    active: jax.Array              # [B,2]
    entry_pending: jax.Array       # [B,2], initial Ability Start not yet resolved
    active_turns: jax.Array        # [B,2], ordinary turns begun since last entry
    trapped: jax.Array             # [B,2], resolved trap state, not ability logic
    trap_source: jax.Array         # [B,2,6], opposing party index; -1 unlinked
    forced_switch: jax.Array       # [B,2]
    baton_pass: jax.Array          # [B,2], living direct-Baton switch cause
    queued_actor: jax.Array        # [B], saved opposing action; -1 means none
    queued_actions: jax.Array      # [B,2], original ordinary move-slot requests
    queued_stall: jax.Array        # [B,2], old counters for the saved action
    pending_residual: jax.Array    # [B], suspended action turn waits for entry
    residual_draws: jax.Array      # [B,2,12], original ordinary-turn chance block
    phazing_draws: jax.Array       # [B,2], fixed uniform [0,60) bench-choice rolls
    secondary_draws: jax.Array     # [B,2], fixed uniform [0,100) target-secondary rolls
    sleep_talk_draws: jax.Array    # [B,2], fixed uniform [0,60) called-slot rolls
    replacement_count: jax.Array   # [B], tie stream within a suspended turn
    spikes: jax.Array              # [B,2]
    wish_counter: jax.Array        # [B,2], slot condition; persists across switches
    wish_amount: jax.Array         # [B,2], native stored caster half-max-HP; retained after expiry
    weather: jax.Array             # [B]
    weather_counter: jax.Array     # [B]
    turn: jax.Array                # [B]
    keys: jax.Array                # [B,2] legacy uint32 PRNG keys, one per battle
    done: jax.Array                # [B]
    winner: jax.Array              # [B], -1 undecided,0/1 seat,2 tie
    truant_loaf: jax.Array         # [B,2,6] explicit Gen3 residual clock, not action history
    item_knocked: jax.Array        # [B,2,6] bool, pokemon.itemKnockedOff; never reset (sim/pokemon.ts)
    effect_draws: jax.Array        # [B,2,5], saved effect stream; column 4 is infatuation
    recharge_counter: jax.Array    # [B,2,6], volatiles.mustrecharge.duration: 2 after a Hyper Beam hit, 1 after its residual (fidelity M1)
    # Fidelity M2 (design 2.2): each counter equals Showdown's volatile duration at every step boundary.
    perish_counter: jax.Array      # [B,2,6], volatiles.perishsong.duration: 4 at Perish Song, -1 per order-12 residual, faint at 0
    yawn_counter: jax.Array        # [B,2,6], volatiles.yawn.duration: 2 at Yawn, -1 at residual subOrder 19, sleep attempt at 0
    partial_trap_counter: jax.Array  # [B,2,6], volatiles.partiallytrapped.duration: 3+draws[s][7] at Wrap, -1 at subOrder 9
    partial_trap_source: jax.Array   # [B,2,6], effectState.source as an opposing party index; -1 none
    # Transform (sim/pokemon.ts transformInto/clearVolatile). Only an active can be transformed, so the saves are per side.
    # `species` keeps the original (item gates, identity); the copy is written in place into stats[1:6], types, moves, pp,
    # disabled, ability, hidden_power_* and boosts, and these leaves hold what the revert restores (gpu_engine/transform.py).
    transformed: jax.Array             # [B,2] bool, pokemon.transformed of the side's active
    transform_species: jax.Array       # [B,2], pokemon.species while transformed (the donor's original species), else 0
    transform_stats: jax.Array         # [B,2,5], saved original Atk..Spe (baseStoredStats)
    transform_moves: jax.Array         # [B,2,4], saved original move ids (baseMoveSlots)
    transform_pp: jax.Array            # [B,2,4], saved base PP, Transform's own cost already paid
    transform_hidden_power: jax.Array  # [B,2,2], saved original Hidden Power type and power
    shed_skin_draws: jax.Array     # [B,2], independent residual cure rolls saved across suspended turns
    queued_switch_target: jax.Array    # [B,2], suspended instaswitch party slot (-1 none; Gen 3 Spikes-KO replacement)
    queued_run_switch: jax.Array       # [B,2] bool, installed entrant whose runSwitch awaits a Spikes-KO replacement
    # Infatuation: volatiles.attract.effectState.source as an opposing party index, written atomically with ATTRACT on a
    # successful Attract or Cute Charm; -1 when ATTRACT is clear. A historical state that predates the leaf carries -1
    # with the bit; its decoder binds the then-opposing living active once, or refuses (never the step).
    attract_source: jax.Array          # [B,2,6] int32, opposing party index 0..5 while ATTRACT is set; -1 otherwise
    # Gen 3 batch W04 (M05.R5; g04_side_conditions.md section 2): side conditions, each the sideConditions[id].duration on
    # side s (5 when set, -1 at its side residual, removed at 0). Kept across switch-out and faint; reset only by expiry
    # or, for the two screens, Brick Break. No chance stream. side_conditions.from_state/to_state map them by name.
    reflect_counter: jax.Array         # [B,2] int32, Reflect turns left (side residual order 1)
    light_screen_counter: jax.Array    # [B,2] int32, Light Screen turns left (side residual order 2)
    safeguard_counter: jax.Array       # [B,2] int32, Safeguard turns left (side residual order 4)
    mist_counter: jax.Array            # [B,2] int32, Mist turns left (side residual order 3)
    # Gen 3 batch W03b (WIRE-RULINGS X10, W03b condition 2; g01_multi_hit.md 3.3): the one saved suspended-turn copy of
    # the random_power stream ([B,2], bound 30300, salt 2828427). Saved with the other blocks when a turn is suspended, zero
    # otherwise; a resumed step replays it, so a queued actor's Psywave reads the value it would have read unsuspended.
    random_power_draws: jax.Array      # [B,2] int32, saved ChanceInputs.random_power while suspended; 0 otherwise
    # Gen 3 batch W13 (WIRE-RULINGS M09b, X12; g01_multi_hit.md 3.2 residual_ties; VERDICT-WAVE-PLAN-V3 column freeze): the
    # one saved suspended-turn copy of the residual_ties stream ([B,8], bound 2, salt 3872983). Columns: 0 Ingrain, 1
    # Nightmare, 2 Curse (W13); 3 Uproar, 4 Taunt, 5 Disable, 6 the delayed order-11 pair, 7 spare (later waves). Saved
    # with the other blocks when a turn is suspended, zero otherwise; a resumed step replays it verbatim.
    residual_tie_draws: jax.Array      # [B,8] int32, saved ChanceInputs.residual_ties while suspended; 0 otherwise
    # Gen 3 batch W05 (WIRE-RULINGS M01.R1/R5, X22, P12; g01_multi_hit.md 3.3): the saved suspended-turn copy of the
    # multihit stream ([B,2,20], salt 2645751; column bounds multihit.MULTIHIT_BOUNDS). Saved like random_power_draws when
    # a turn is suspended, zero otherwise; a resumed step replays it. Not a volatile: no Baton copy, no faint reset.
    multihit_draws: jax.Array          # [B,2,20] int32, saved ChanceInputs.multihit while suspended; 0 otherwise
    # Gen 3 batch W08 (M07 Future Sight / Doom Desire; WIRE-RULINGS M07, X12 order 11; g05_delayed_attack.md): the
    # 'futuremove' slot condition of side s's active slot (data/conditions.ts:379-427). Set by the user on the TARGET's
    # side (data/mods/gen4/moves.ts:559, data/mods/gen3/moves.ts:221: target.side.addSlotCondition); kept across switch
    # and faint (a slot condition, not a volatile); cleared when the impact resolves; never Baton Passed.
    future_counter: jax.Array          # [B,2] int32, turns left (3 at set, 0 = no pending impact)
    future_move: jax.Array             # [B,2] int32, stored move id; 0 when future_counter is 0
    future_damage: jax.Array           # [B,2] int32, damage computed at use; 0 when future_counter is 0
    future_source: jax.Array           # [B,2] int32, user's party index on the OPPOSING side; -1 when none
    # The one saved suspended-turn copy of ChanceInputs.delayed_accuracy ([B,2], bound 100, salt 3741657), indexed by the
    # landing target's side; the random_power_draws pattern (saved when suspended, replayed on resume, zero otherwise).
    delayed_accuracy_draws: jax.Array  # [B,2] int32, saved ChanceInputs.delayed_accuracy while suspended; 0 otherwise
    # Gen 3 batch W12 (M11b.R2; g07_volatile_bits.md row 91): pokemon.activeMoveActions of the side's active. +1 at the
    # start of every runMove (sim/battle-actions.ts:274), immobilised and recharge turns included; never for an inner
    # useMove (a called move, Snatch, Magic Coat) or the Gen 3 switch-time Pursuit interception (a useMove,
    # data/mods/gen3/moves.ts:513-519); nothing on a faint-cancelled turn (sim/battle.ts:2655-2664). 0 on every switch-in
    # (sim/battle-actions.ts:158: entry.depart, every entrant), never Baton-copied, kept across a suspension. Not
    # active_turns. No chance stream and no saved draw leaf.
    active_move_actions: jax.Array     # [B,2] int32, runMove count of the side's active since its switch-in
    # Gen 3 batch W16 (WIRE-RULINGS M09d.R1-R3), appended after W12's active_move_actions at the wave-4 integration
    # (index 90; W09 allocates no pp_ups leaf); read by name only, never by position. Stockpile layers 0..3 of
    # each party member: gained by Stockpile, spent by an executed Spit Up (AfterMove) or a Swallow (its heal succeeding or
    # not), zeroed on departure and faint, not Baton-copied, no draw.
    stockpile_layers: jax.Array        # [B,2,6] int32, Stockpile layers 0..3; 0 for every mon of a game that never used it
    # Gen 3 batch W06 (WIRE-RULINGS M03.R1-R10, X25): the ten M03 leaves, appended in exactly this order after W16's
    # stockpile_layers. All int32. Their positions here (BS 91-100) are the actual consecutive layout's; no consumer reads
    # them by position. Lock slots (locked_moves.SLOT_*): 0 lockedmove, 1 rollout, 2 iceball, 3 uproar, 4 bide.
    locked_move: jax.Array             # [B,2,6,5] int32, the slot volatile's move id; 0 = absent
    locked_counter: jax.Array          # [B,2,6,5] int32, that volatile's duration
    locked_aux: jax.Array              # [B,2,6,5] int32, lockedmove trueDuration / rollout,iceball hitCount; 0 otherwise
    bide_damage: jax.Array             # [B,2,6] int32, bide totalDamage
    bide_source: jax.Array             # [B,2,6] int32, -1 none, 0..5 opposing party index, 6 the holder (BIDE_SOURCE_SELF)
    locked_stamp: jax.Array            # [B,2,6,5] int32, insertion stamp (lock_clock when added); 0 = absent
    lock_clock: jax.Array              # [B,2,6] int32, per-mon LockMove insertion clock; 0 at departure and faint
    charge_stamp: jax.Array            # [B,2,6] int32, twoturnmove (charge_move) insertion stamp; 0 with charge_move
    recharge_stamp: jax.Array          # [B,2,6] int32, mustrecharge (recharge_counter) insertion stamp; 0 with the counter
    lock_fatigue_draws: jax.Array      # [B,2] int32, saved ChanceInputs.lock_fatigue while suspended; 0 otherwise
    # Gen 3 batch W19 (WIRE-RULINGS "W19: I2", State; g13_nature_quick_claw.md section 2), appended after W06's leaves
    # (BS 101-102) at the wave-6 integration. No consumer reads these by position.
    # `nature`: the pool's nature vocabulary id (metadata["vocabulary"]["natures"]), IMMUTABLE constructor metadata. Never
    # reset; Transform, Baton Pass, switching and ability changes never replace it (sim/pokemon.ts:1988-1990). 0 only for
    # legacy inactive fixtures: transition.state_from_pool refuses a battle with an I2 berry anywhere in it unless every
    # member has a verified, known nature (berries.verify_nature_provenance).
    nature: jax.Array                  # [B,2,6] int32, nature vocabulary id; 0 = no record (legacy inactive fixtures only)
    # The one saved suspended-turn copy of ChanceInputs.item_pick ([B,2], bound 60, salt 4123105). Saved when a turn first
    # suspends; a resumed step replays it, so a repeated suspension keeps the original draw; zero otherwise. No Baton.
    item_pick_draws: jax.Array         # [B,2] int32, saved ChanceInputs.item_pick while suspended; 0 otherwise
    # Gen 3 batch W10 (WIRE-RULINGS M08, P11; g06_move_restriction.md): the restriction leaves, appended after W19's
    # (BS 103-105). Never read by position. No chance stream. torment / imprison / grudge are volatile bits 20-22
    # (restrictions.py). taunt_counter is Baton-copied; the two disable leaves are not (noCopy). All reset on departure
    # and faint.
    taunt_counter: jax.Array           # [B,2,6] int32, volatiles.taunt.duration: 2 when set, -1 at residual order 10/15; 0 none
    disable_counter: jax.Array         # [B,2,6] int32, volatiles.disable.duration: 2+draws[s][7] when set (+1 when the
    #                                    target will not move this turn), -1 in the unnumbered residual tail; 0 none
    disable_move: jax.Array            # [B,2,6] int32, volatiles.disable's recorded canonical move id (Hidden Power folded); 0 none
    # Gen 3 batch W11 (WIRE-RULINGS M09a; g07_volatile_bits.md 1.2): lockon's two leaves, appended after W10's
    # (BS 106-107). Never read by position. No chance stream. Set with LOCK_ON (bit 13) by Lock-On / Mind Reader on the
    # USER; Baton-copied with the bit (no remap); cleared on holder departure, faint and expiry (duration 2, unnumbered
    # residual tail).
    lock_on_counter: jax.Array         # [B,2,6] int32, volatiles.lockon.duration: 2 when set, -1 per residual; 0 none
    lock_on_target: jax.Array          # [B,2,6] int32, effectState.source as an OPPOSING party index 0..5; -1 none
    # Gen 3 batch W17 (WIRE-RULINGS M11d; g07_volatile_bits.md 1.2-1.3). Fury Cutter's volatile: multiplier 0 (absent) or
    # 1..16, and its duration (2 at each start/restart, -1 per residual). Baton Pass copies both; departure and faint clear.
    fury_cutter_mult: jax.Array        # [B,2,6] int32, furycutter effectState.multiplier; 0 absent
    fury_cutter_turns: jax.Array       # [B,2,6] int32, furycutter effectState.duration; 0 absent
    # Gate G1, option (a): the one authoritative current party order (gpu_engine/party_order.py is its only writer and
    # accessor). party_order[b,s,k] is the physical roster index at side.pokemon[k]; position 0 is the active. A complete
    # permutation, absent members kept in place. A whole row of -1 is poisoned: never valid and never repaired.
    party_order: jax.Array             # [B,2,6] int32, completed permutation; identity in a fresh state
    # Gen 3 batch W21 (WIRE-RULINGS I4.R3/R5, P8; g13_nature_quick_claw.md section 2): battle.quickClawRoll, one roll per
    # battle and turn. -1 (held_extra.NO_QUICK_CLAW_ROLL) until the first step that answers a move request, so lead entry
    # never sees a lucky roll; 0 is lucky, 1-4 are not. It is replaced only by such a step and is NOT zeroed when a turn
    # ends: a resumed turn, the residual and the replacement sorts all read the same value. No Baton copy, no faint reset.
    quick_claw_draw: jax.Array         # [B] int32, saved ChanceInputs.quick_claw of the current turn; -1 = no roll yet
    # Gen 3 batch W21 (WIRE-RULINGS I4.R5, P9, X28): the saved suspended-turn copy of the held_extra stream ([B,2,15], salt
    # 4242640; column bounds held_extra.HELD_EXTRA_BOUNDS). Saved like multihit_draws when a turn is suspended, zero
    # otherwise; a resumed step replays it.
    held_extra_draws: jax.Array        # [B,2,15] int32, saved ChanceInputs.held_extra while suspended; 0 otherwise
    # Gen 3 batch W18 (G8 binding text; WIRE-RULINGS W18 "Draws"): the one saved suspended-turn copy of the crit_third
    # stream ([B,2,6], bound 3, salt 3605551; column hit-1 of the actor's row). Saved on suspension, preserved through
    # replacement / hazard chains, restored before resumed execution, the original kept through repeated suspension,
    # zeroed on completion; never resampled by Baton Pass or a new request. Appended after held_extra_draws (wave-9
    # integration on the complete W21 layout); never read by position.
    crit_third_draws: jax.Array        # [B,2,6] int32, saved ChanceInputs.crit_third while suspended; 0 otherwise
    # Gen 3 batch W24 (WIRE-RULINGS M10.R1-R3; docs/gen3/g09_item_state.md section 2, amended). Appended after W18's
    # crit_third_draws (wave-10 integration on the complete Wave 9 layout). No consumer reads it by position.
    # Showdown's pokemon.lastItem of the Pokemon in each ACTIVE POSITION, as a frozen engine item id (0 = none). Written only
    # at a real eatItem / useItem site, from that site's pre-write item and its own mask, inside the same state transition
    # (item_transfer.record_consumption; never on a Knock Off, Thief, Covet, Trick or switch-in strip). Recycle restores it
    # and clears it. Kept by the position through switching, faint replacement, phazing and Baton Pass (Gen 3 moves it to
    # the incoming Pokemon, sim/battle-actions.ts:145-150): no departure, faint or Baton handler touches it. PERSISTENT
    # state, not turn-local.
    last_item: jax.Array               # [B,2] int32, item id of the position's lastItem; 0 = none
    # Gen 3 batch W26 (WIRE-RULINGS M13.R3-R5, R8; Open design questions P5, P6, P7a, P7b), appended after W24's
    # last_item. NO consumer reads a field by position. There was never a `mimic_slot` / `mimic_pp` leaf in this tree,
    # so `mimic_restore` is a pure append, not a replacement.
    # P5: one temporary Mimic restore record per slot: -1 none, otherwise the PP the slot returns to Mimic with (0..16).
    # int8 (copy_moves.MIMIC_RESTORE_DTYPE); every write is cast. Reverted after transform.revert at switch-out and faint.
    # Not Baton-copied.
    mimic_restore: jax.Array           # [B,2,6,4] int8, -1 none
    # P6 (allocated here because no earlier integrated batch allocated it; never two pp_ups leaves in one tree): the
    # immutable constructor PP Ups per slot (copy_moves.constructor_pp_ups: 3, or 0 for a noPPBoosts move or an empty
    # slot), written once at team build; never reset, never Baton-copied, unchanged by Sketch, Transform and switch.
    pp_ups: jax.Array                  # [B,2,6,4] int8, values {0, 3}
    # P7a: Showdown's pokemon.lastMoveUsed and its type after ModifyMove, use-time history distinct from `last_move`:
    # written at each actual use, ending on the deepest use reached; 0 at switch-out and faint; not Baton-copied. 0 = no
    # record / '???'.
    last_used_move: jax.Array          # [B,2,6] int32, 0 none
    last_used_type: jax.Array          # [B,2,6] int8, 0 = '???'
    # P7b: the saved suspended-turn copy of ChanceInputs.conversion_type ([B,2], bound 12252240, salt 4472135): the fresh
    # value at the first suspension, kept through repeated suspension, replayed on resume, zero otherwise.
    conversion_type_draws: jax.Array   # [B,2] int32, saved ChanceInputs.conversion_type while suspended; 0 otherwise
    # Gen 3 batch W27 (WIRE-RULINGS M15.R6 / G9, X12, X13): the one saved suspended-turn copy of the bounce_accuracy stream
    # ([B,2], bound 100, salt 4582575), indexed by the Magic Coat holder (the reflecting seat). Appended after W26's
    # conversion_type_draws; never read by position. Saved with the other blocks when a turn is suspended, zero otherwise; a
    # resumed step replays it verbatim, so a repeated suspension keeps the original draw.
    bounce_accuracy_draws: jax.Array   # [B,2] int32, saved ChanceInputs.bounce_accuracy while suspended; 0 otherwise
    # Gen 3 batch W25 (WIRE-RULINGS P14, M12.R5/R8; g07_volatile_bits.md 1.2): Mirror Move's attackedBy, callers.AttackRecord.
    # The newest entry and the newest one from another source (a delayed impact's setter and the turn's attacker). Moves
    # are 0 and sources -1 when absent. Emptied at team build, switch-out (Baton Pass included, never copied) and faint;
    # trimmed to the opposing active at every actual turn start.
    last_attacked_move: jax.Array      # [B,2,6] int32, newest entry's executed move
    last_attacker: jax.Array           # [B,2,6] int32, its source, an opposing party index
    prev_attacked_move: jax.Array      # [B,2,6] int32, newest entry from another source
    prev_attacker: jax.Array           # [B,2,6] int32, that source
    # Gen 3 batch W25 (M12.R7): the saved suspended-turn copies of the two caller streams, like random_power_draws.
    caller_pick_draws: jax.Array       # [B,2] int32, saved ChanceInputs.caller_pick (Assist) while suspended; 0 otherwise
    metronome_draws: jax.Array         # [B,2] int32, saved ChanceInputs.metronome while suspended; 0 otherwise


# Gen 3 batch W06: the getLockedMove answerer index of the two external answerers in get_locked_move (the module's
# N_SLOTS + e convention, locked_moves.LockedChoice.source): twoturnmove (charge_move) and mustrecharge (recharge_counter).
LOCK_SOURCE_CHARGE = 5
LOCK_SOURCE_RECHARGE = 6
# The M03 per-slot leaves ([B,2,6,5]) and per-mon leaves ([B,2,6]), by name (no consumer reads them by position).
LOCK_SLOT_LEAVES = ('locked_move', 'locked_counter', 'locked_aux', 'locked_stamp')
LOCK_MON_LEAVES = ('lock_clock', 'bide_damage', 'bide_source', 'charge_stamp', 'recharge_stamp')


def empty_state(batch_size: int, *, seed: int = 0) -> BattleState:
    if type(batch_size) is not int or batch_size <= 0:
        raise ValueError("batch_size must be a positive integer")
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("seed must be an unsigned 32-bit integer")
    b = batch_size
    mon = lambda: jnp.zeros((b, 2, 6), dtype=jnp.int32)
    side = lambda: jnp.zeros((b, 2), dtype=jnp.int32)
    battle = lambda: jnp.zeros((b,), dtype=jnp.int32)
    # fold_in keeps each battle's stream stable when the batch size changes.
    keys = jax.vmap(jax.random.fold_in, in_axes=(None, 0))(
        jax.random.PRNGKey(seed), jnp.arange(b, dtype=jnp.uint32))
    return BattleState(
        species=mon(), level=mon(), hidden_power_type=mon(),
        hidden_power_power=jnp.full((b,2,6),70,jnp.int32),
        happiness=jnp.full((b,2,6),255,jnp.int32),
        gender=jnp.full((b,2,6),-1,jnp.int32), types=jnp.zeros((b, 2, 6, 2), jnp.int32),
        base_types=jnp.zeros((b, 2, 6, 2), jnp.int32),
        stats=jnp.zeros((b, 2, 6, 6), jnp.int32), hp=mon(), max_hp=mon(),
        status=mon(), status_counter=mon(), sleep_skipped=mon(),
        rest_origin=jnp.zeros((b,2,6),jnp.bool_), moves=jnp.zeros((b, 2, 6, 4), jnp.int32),
        pp=jnp.zeros((b, 2, 6, 4), jnp.int32), disabled=jnp.zeros((b, 2, 6, 4), jnp.bool_),
        choice_move=mon(),last_move=mon(),last_action_kind=side(),
        last_action_index=jnp.full((b,2),-1,jnp.int32),
        encore_move=mon(),encore_counter=mon(),charge_move=mon(),charge_counter=mon(),
        item=mon(), ability=mon(), base_ability=mon(), boosts=jnp.zeros((b, 2, 6, 7), jnp.int32),
        volatile=jnp.zeros((b, 2, 6), jnp.uint32), confusion_counter=mon(),
        protect_counter=mon(), substitute_hp=mon(), active=side(),
        entry_pending=jnp.zeros((b,2),jnp.bool_),
        active_turns=side(),
        trapped=jnp.zeros((b, 2), jnp.bool_), forced_switch=jnp.zeros((b, 2), jnp.bool_),
        trap_source=jnp.full((b,2,6),-1,jnp.int32),
        baton_pass=jnp.zeros((b,2),jnp.bool_),queued_actor=jnp.full((b,),-1,jnp.int32),
        queued_actions=side(),queued_stall=side(),
        pending_residual=jnp.zeros((b,),jnp.bool_),
        residual_draws=jnp.zeros((b,2,12),jnp.int32),replacement_count=battle(),
        phazing_draws=side(), secondary_draws=side(), sleep_talk_draws=side(),
        spikes=side(), wish_counter=side(),wish_amount=side(),weather=battle(), weather_counter=battle(), turn=battle(),
        keys=keys, done=jnp.ones((b,), jnp.bool_), winner=jnp.full((b,), -1, jnp.int32),
        truant_loaf=jnp.zeros((b,2,6),jnp.bool_),item_knocked=jnp.zeros((b,2,6),jnp.bool_),
        effect_draws=jnp.zeros((b,2,5),jnp.int32),recharge_counter=mon(),
        perish_counter=mon(),yawn_counter=mon(),partial_trap_counter=mon(),
        partial_trap_source=jnp.full((b,2,6),-1,jnp.int32),
        transformed=jnp.zeros((b,2),jnp.bool_),transform_species=side(),
        transform_stats=jnp.zeros((b,2,5),jnp.int32),transform_moves=jnp.zeros((b,2,4),jnp.int32),
        transform_pp=jnp.zeros((b,2,4),jnp.int32),transform_hidden_power=jnp.zeros((b,2,2),jnp.int32),
        shed_skin_draws=side(),
        queued_switch_target=jnp.full((b,2),-1,jnp.int32),
        queued_run_switch=jnp.zeros((b,2),jnp.bool_),
        attract_source=jnp.full((b,2,6),-1,jnp.int32),
        reflect_counter=side(),light_screen_counter=side(),safeguard_counter=side(),mist_counter=side(),
        random_power_draws=side(),
        residual_tie_draws=jnp.zeros((b,8),jnp.int32),
        multihit_draws=jnp.zeros((b,2,20),jnp.int32),
        future_counter=side(),future_move=side(),future_damage=side(),
        future_source=jnp.full((b,2),-1,jnp.int32),
        delayed_accuracy_draws=side(),
        active_move_actions=side(),
        stockpile_layers=mon(),
        # Gen 3 batch W06: neutral M03 values (no lock; bide_source -1).
        locked_move=jnp.zeros((b,2,6,5),jnp.int32),locked_counter=jnp.zeros((b,2,6,5),jnp.int32),
        locked_aux=jnp.zeros((b,2,6,5),jnp.int32),bide_damage=mon(),bide_source=jnp.full((b,2,6),-1,jnp.int32),
        locked_stamp=jnp.zeros((b,2,6,5),jnp.int32),lock_clock=mon(),charge_stamp=mon(),recharge_stamp=mon(),
        lock_fatigue_draws=side(),
        nature=mon(),item_pick_draws=side(),
        taunt_counter=mon(),disable_counter=mon(),disable_move=mon(),
        lock_on_counter=mon(),lock_on_target=jnp.full((b,2,6),-1,jnp.int32),
        fury_cutter_mult=mon(),fury_cutter_turns=mon(),
        # An empty state is a scaffold before members are populated: no installation has happened, so identity is exact.
        party_order=jnp.broadcast_to(jnp.arange(6,dtype=jnp.int32),(b,2,6)),
        quick_claw_draw=jnp.full((b,),-1,jnp.int32),
        held_extra_draws=jnp.zeros((b,2,15),jnp.int32),
        crit_third_draws=jnp.zeros((b,2,6),jnp.int32),
        last_item=side(),
        # Gen 3 batch W26 (P5-P7b). pp_ups is 0 here: empty_state holds no moves (an empty slot's ppUps is 0); a team
        # constructor writes copy_moves.constructor_pp_ups from the set moves.
        mimic_restore=jnp.full((b,2,6,4),-1,jnp.int8),pp_ups=jnp.zeros((b,2,6,4),jnp.int8),
        last_used_move=mon(),last_used_type=jnp.zeros((b,2,6),jnp.int8),
        conversion_type_draws=side(),
        bounce_accuracy_draws=side(),
        last_attacked_move=mon(),last_attacker=jnp.full((b,2,6),-1,jnp.int32),
        prev_attacked_move=mon(),prev_attacker=jnp.full((b,2,6),-1,jnp.int32),
        caller_pick_draws=side(),metronome_draws=side())


def bench_indices(active: jax.Array) -> jax.Array:
    """Action4..8 enumerate party slots in order, omitting the active slot."""
    slots = jnp.arange(5, dtype=jnp.int32)
    return slots + (slots >= active[..., None])


def active_lock(state: BattleState, side=None):
    """locked_moves.Lock of the active mon(s): [B,2,5] / [B,2] per leaf, or [B,5] / [B] for one side (an int or a [B]
    array). Read by name (LOCK_SLOT_LEAVES, LOCK_MON_LEAVES)."""
    if side is None:
        slot = lambda v: jnp.take_along_axis(v, state.active[..., None, None], axis=2)[..., 0, :]
        mon = lambda v: jnp.take_along_axis(v, state.active[..., None], axis=2)[..., 0]
    else:
        rows = jnp.arange(state.hp.shape[0]);act = state.active[rows, side]
        slot = mon = lambda v: v[rows, side, act]
    return locks.Lock(slot(state.locked_move), slot(state.locked_counter), slot(state.locked_aux),
                      slot(state.locked_stamp), mon(state.lock_clock), mon(state.bide_damage), mon(state.bide_source))


def get_locked_move(state: BattleState) -> locks.LockedChoice:
    """Gen 3 batch W06 (WIRE-RULINGS M03.R1, R3, R8; X16): the ONE getLockedMove() of each side's active, [B,2].

    priorityEvent('LockMove') (sim/pokemon.ts:970-973) over every present answerer, the OLDEST by insertion stamp
    (locked_moves.locked_choice): the five M03 slots (locked_stamp), twoturnmove (charge_move, charge_stamp) and
    mustrecharge (recharge_counter, recharge_stamp). charge_move no longer wins absolutely. The external recharge answer
    is kept even though its transport move is 0: held is True and source is LOCK_SOURCE_RECHARGE. This is the single
    locked-choice function: W07 (M04) adds its charge answerer HERE (the external tuple), never in a second dispatcher.
    """
    lock = active_lock(state)
    pick = lambda v: jnp.take_along_axis(v, state.active[..., None], axis=2)[..., 0]
    charge, recharge = pick(state.charge_move), pick(state.recharge_counter)
    external = ((charge > 0, charge, pick(state.charge_stamp)),
                (recharge > 0, jnp.zeros_like(charge), pick(state.recharge_stamp)))
    return locks.locked_choice(lock, external=external)


def usable_moves(state: BattleState) -> jax.Array:
    """Canonical PP/disabled/Choice/Encore mask BEFORE synthetic Struggle.

    Both request construction and actual dispatch must use this exact surface.
    Forced replacement and living-actor gates belong to their callers.
    """
    pp = jnp.take_along_axis(state.pp, state.active[..., None, None], axis=2)[..., 0, :]
    disabled = jnp.take_along_axis(state.disabled, state.active[..., None, None], axis=2)[..., 0, :]
    move_ids = jnp.take_along_axis(state.moves,state.active[...,None,None],axis=2)[...,0,:]
    choice = jnp.take_along_axis(state.choice_move,state.active[...,None],axis=2)[...,0]
    moves = (pp > 0) & ~disabled & ((choice[...,None] == 0) | (move_ids == choice[...,None]))
    encore=jnp.take_along_axis(state.encore_move,state.active[...,None],axis=2)[...,0]
    duration=jnp.take_along_axis(state.encore_counter,state.active[...,None],axis=2)[...,0]
    # Encore tracks the executed slot, including duplicate move identities.
    exact = (state.last_action_kind == 2) & (state.last_action_index >= 0) & (state.last_action_index < 4)
    encored = (jnp.arange(4) == state.last_action_index[...,None]) & exact[...,None]
    moves &= (duration[...,None]==0) | (encored & (move_ids==encore[...,None]))
    charge=jnp.take_along_axis(state.charge_move,state.active[...,None],axis=2)[...,0]
    # A hard-locked release ignores PP/Disable/Choice/Encore request filtering.
    charge_slots=move_ids==charge[...,None]
    # Baton can copy the charge even when its recipient does not know the move.
    charge_slots=charge_slots.at[...,0].set(charge_slots[...,0]|~jnp.any(charge_slots,axis=-1))
    moves=jnp.where(charge[...,None]>0,charge_slots,moves)
    # Fidelity M1: a mustrecharge holder's request is the single pseudo-move Recharge
    # (sim/pokemon.ts getMoves: lockedMove 'recharge'), sent as slot 0; it overrides the
    # Choice, Encore and PP filters. Structs without the leaf (request fixtures) skip it.
    recharge=getattr(state,'recharge_counter',None)
    if recharge is not None:
        recharging=jnp.take_along_axis(recharge,state.active[...,None],axis=2)[...,0]>0
        moves=jnp.where(recharging[...,None],jnp.arange(4)==0,moves)
    # Gen 3 batch W06 (M03.R3; locked_moves contract C1): a held getLockedMove() offers ONE locked choice, decided by the
    # oldest present answerer (get_locked_move): the FIRST slot holding the locked id, else slot 0 as a transport index
    # only (sim/pokemon.ts:994-1005), ignoring PP, Disable, Choice and Encore; the recharge answer (move 0) is slot 0.
    # This replaces the charge and recharge filters above whenever any answerer is present, so neither wins absolutely.
    # Request structs without the M03 leaves (request fixtures, as for recharge_counter above) keep the filters above.
    if hasattr(state,'locked_move'):
        choice=get_locked_move(state)
        slots,_=locks.request_slots(choice.move,move_ids)
        moves=jnp.where(choice.held[...,None],jnp.where((choice.move>0)[...,None],slots,jnp.arange(4)==0),moves)
    return moves


def recharging(state: BattleState) -> jax.Array:
    """[B,2] the active must recharge (fidelity M1): getMoveRequestData's hard lock sets
    trapped (sim/pokemon.ts getLockedMove), so switches are illegal too."""
    recharge=getattr(state,'recharge_counter',None)
    if recharge is None:return jnp.zeros(state.active.shape,jnp.bool_)
    return jnp.take_along_axis(recharge,state.active[...,None],axis=2)[...,0]>0


def partially_trapped(state: BattleState) -> jax.Array:
    """[B,2] the active is held by a partial trap (fidelity M2, Wrap): partiallytrapped's onTrapPokemon
    (data/conditions.ts) traps only while effectState.source is active, so the source must be the foe's current,
    living active (a fainted source is inactive). Structs without the leaves (request fixtures) are never trapped."""
    counter=getattr(state,'partial_trap_counter',None);source=getattr(state,'partial_trap_source',None)
    if counter is None or source is None:return jnp.zeros(state.active.shape,jnp.bool_)
    held=jnp.take_along_axis(counter,state.active[...,None],axis=2)[...,0]>0
    owner=jnp.take_along_axis(source,state.active[...,None],axis=2)[...,0]
    foe_hp=jnp.take_along_axis(state.hp,state.active[...,None],axis=2)[...,0][:,::-1]
    return held & (owner>=0) & (owner==state.active[:,::-1]) & (foe_hp>0)


def forced_seats(state: BattleState) -> jax.Array:
    """[B,2] seats currently requested for a forced switch (gpu_engine.request_law: suspended seats excluded)."""
    active_hp = jnp.take_along_axis(state.hp, state.active[..., None], axis=2)[..., 0]
    return request_law.seat_requests(state, hp=active_hp).forced


def legal_actions(state: BattleState) -> jax.Array:
    """Canonical move constraints plus Struggle, switches, traps and faint gates."""
    active_hp = jnp.take_along_axis(state.hp, state.active[..., None], axis=2)[..., 0]
    moves=usable_moves(state)
    moves = moves.at[..., 0].set(moves[..., 0] | ~jnp.any(moves, axis=-1))
    forced = forced_seats(state)
    moves &= ~forced[..., None]
    bench_hp = jnp.take_along_axis(state.hp, bench_indices(state.active), axis=2)
    active_volatile=jnp.take_along_axis(state.volatile,state.active[...,None],axis=2)[...,0]
    rooted=(active_volatile & jnp.uint32(ROOTED))!=0
    source=jnp.take_along_axis(state.trap_source,state.active[...,None],axis=2)[...,0]
    linked=(source>=0) & (source==state.active[:,::-1]) & (active_hp[:,::-1]>0)
    # Gen 3 has no later-generation Ghost exemption for these move traps.
    charge=jnp.take_along_axis(state.charge_move,state.active[...,None],axis=2)[...,0]>0
    charge|=recharging(state)
    # Gen 3 batch W06: any held getLockedMove() traps the side (sim/pokemon.ts:965-969 getMoveRequestData).
    if hasattr(state,'locked_move'):charge|=get_locked_move(state).held
    charge|=partially_trapped(state)
    switches = (bench_hp > 0) & (~(state.trapped | rooted | linked | charge) | forced)[..., None]
    mask = jnp.concatenate((moves, switches), axis=-1)
    return mask & ~state.done[:, None, None]
