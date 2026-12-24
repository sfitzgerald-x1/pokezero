"""The reviewed delta of transition.py and state.py from their previous certification (42909825) to the request law.

The step and both request masks read gpu_engine.request_law instead of their own copies. This test declares that
change exactly: undoing the declared edits on the current sources must give the previously certified programs, AST
for AST. Any other edit to either file, or any edit inside the declared statements, fails here. Mutants of the declared
statements (each a plausible wrong migration) are shown to be caught, both by this declaration and by the step's
behaviour on a suspended boundary.

Gen 3 wave 2 (W05 multi-hit refit on K, VERDICT-W05-DESIGN section 3): state.py's W05 edits (multihit_draws appended at
BattleState position 83, a [B,2,20] int32 zero array in empty_state) are declared as their own reversible delta,
GEN3_W05_STATE_DELTA, undone FIRST; it reaches K's exact state.py identity, after which K's whole restoration chain and
every earlier byte / digest guard run unchanged. K's identity stays as BEFORE_W05_STATE_SHA256.

Gen 3 wave 3 (on main a2c4f4331): W12's active_move_actions (89) and W08's five delayed-attack leaves (84-88) are declared
as GEN3_W12_STATE_DELTA and GEN3_W08_STATE_DELTA, undone in that order before W05; they reach the wave-2 state.py
(AFTER_W05_STATE_SHA256), on which every earlier control runs unchanged. The live identity is CURRENT_STATE_SHA256.
"""
from __future__ import annotations

import ast
import hashlib
from pathlib import Path
import unittest

# Gen 3 batch W21's edits, declared once in tests/gen3_w21_delta.py and undone before everything here: "current" below is
# the W17 source, whose measured identity is BEFORE_W21_STATE_SHA256.
from tests.gen3_w21_delta import GEN3_W21_STATE_FIELDS, before_w21_state, before_w21_transition
from tests.test_gpu_engine_runswitch_speed_transition_delta import undo as undo_stored_speeds
# The wave-1 integration's position-zero anchor amendment, declared once there and undone first of K's deltas; wave 3's,
# W20's, the Rage / Leppa batch's and wave 2's W05 deltas and K's chain, declared there too, are undone latest first.
from tests.test_gpu_engine_runswitch_speed_transition_delta import (
    CURRENT_TRANSITION_SHA256, AFTER_W15_TRANSITION_SHA256, BEFORE_RAGE_LEPPA_TRANSITION_SHA256, BEFORE_W05_TRANSITION_SHA256,
    BEFORE_W20_TRANSITION_SHA256, BEFORE_WAVE3_CHAIN, BEFORE_WAVE3_TRANSITION_SHA256, BEFORE_WAVE4_TRANSITION_SHA256,
    BEFORE_W17_TRANSITION_SHA256, BEFORE_WAVE5_TRANSITION_SHA256, BEFORE_WAVE6_TRANSITION_SHA256, BEFORE_WAVE7_TRANSITION_SHA256, GEN3_INT1_ANCHOR_MUTANTS,
    GEN3_INT1_RESIDUAL_ANCHOR_TRANSITION_DELTA, GEN3_K_TRANSITION_DELTA, GEN3_RAGE_LEPPA_TRANSITION_DELTA,
    GEN3_TRANSITION_DELTA, GEN3_W05_TRANSITION_DELTA, GEN3_W20_TRANSITION_DELTA, GEN3_W3_TRANSITION_DELTA,
    GEN3_W17_TRANSITION_DELTA, GEN3_WAVE4_TRANSITION_DELTA, GEN3_WAVE5_TRANSITION_DELTA, GEN3_WAVE6_TRANSITION_DELTA, GEN3_WAVE7_TRANSITION_DELTA,
    PART3_TRANSITION_DELTA, SPEED_DELTA)

ROOT = Path(__file__).resolve().parents[1]
PREVIOUS_TRANSITION_SHA256 = '565b242dfba91176d539d908d7340e8dfc6f6d29fdfc46c6c59748413aa2cb8a'  # sha256 of transition.py source text before request law
PREVIOUS_STATE_SHA256 = 'a4e8b505c4ee5e1a0df143c392f5a9f2897bc0f71176ee413e4140c6dc0bf33c'
# SHA-256 of the live state.py bytes after W25 appended the caller fields.
CURRENT_STATE_SHA256 = '1049eb6fc6edb10490c1bdd5f307cb8025c06305e0755fee4aea0f00cd0c1dee'
BEFORE_W21_STATE_SHA256 = '15fb5df36b69c5a7357b781b5ddb8067de1163e76312e37f8fe2fea4d14ebf9b'
BEFORE_W17_STATE_SHA256 = '9c49e9b98f62c995516976cc74bfa60241477837ae2db746c5e3aab52eca7321'
BEFORE_WAVE7_STATE_SHA256 = '6448d6eaa2e6ab48bc8f5779637e2da4d8378f708220f593a2829d82cd363b8f'
BEFORE_WAVE6_STATE_SHA256 = '6d534fdcdefa2507d2f8ca8b324f43ce172c2c997b10e5541a284649114fa9d3'
BEFORE_WAVE5_STATE_SHA256 = '9c9a4a331ac6b92cf17e92cbd1a8350b21975d613c899977ae48bdca4b1b7a36'
BEFORE_WAVE4_STATE_SHA256 = '215e21e30b57d6fe52e00f8aeda5480799aa5832919564cfb9e49584d86fb724'
AFTER_W05_STATE_SHA256 = 'f5c95f7f8ec6912913c0cb66c220e33f3396a2705fcda211752bee980ddc880e'
BEFORE_W13_STATE_SHA256 = '226f2b29145eb2cd7f540e0c61a11be2960126332febe4567d804f142b1b1fc6'
# K a99c37495e's state.py (W15 and the wave-1 closure leave the W13 merge's state.py unchanged): W05's predecessor.
BEFORE_W05_STATE_SHA256 = 'abd05c68ed2a4e225ddc11ca535c22d305c0269154837a0e1808d0788953b474'

# (current text, previous text): every edit the request law made, in file order.
TRANSITION_DELTA = (
    ("from . import forecast as forecasting\nfrom . import request_law\n", "from . import forecast as forecasting\n"),
    ("""    # gpu_engine.request_law: a boundary whose only forced seats are suspended requests nothing and is refused.
    _requests = request_law.seat_requests(state, hp=active_hp)
    has_queued_sw, forced, replacement, requested = (_requests.suspended, _requests.forced,
        _requests.replacement, _requests.requested)
    valid = jnp.take_along_axis(action_mask(state,table), jnp.clip(actions, 0, 8)[..., None], axis=2)[..., 0]
    invalid = ~state.done & (jnp.any(requested & (~valid | (actions < 0) | (actions > 8)), axis=1) | _requests.refused)
""", """    has_queued_sw = state.queued_switch_target >= 0
    forced = (state.forced_switch | (active_hp <= 0)) & ~has_queued_sw
    replacement = jnp.any(forced, axis=1)
    requested = ~replacement[:, None] | forced
    valid = jnp.take_along_axis(action_mask(state,table), jnp.clip(actions, 0, 8)[..., None], axis=2)[..., 0]
    invalid = ~state.done & jnp.any(requested & (~valid | (actions < 0) | (actions > 8)), axis=1)
"""),
)
# (current text, previous text): reviewed Part-3 state.py edits (eae8a9b08: Truant bit, attract_source field,
# and empty_state initializer), undone before STATE_DELTA.
PART3_STATE_DELTA = (
    ("ATTRACT = 128  # noCopy; source is the opposing active, cleared on its departure\n"
     "# Showdown 24c80eef (commit 477b52cd0, data/mods/gen3/abilities.ts:248-264, data/abilities.ts:5207):\n"
     "# volatiles['truant'] mirrors truantTurn on native Truant SwitchIn and order-27 Residual, is cleared by\n"
     "# clearVolatile on switch-out/faint (unlike truantTurn), is copied by Baton Pass (no noCopy), and is\n"
     "# what Gen 3 onBeforeMove (inherited from gen4/abilities.ts:570) and Pursuit (gen3/moves.ts:491) check.\n"
     "TRUANT = 256  # volatile bit 8\n",
     "ATTRACT = 128  # noCopy; source is the opposing active, cleared on its departure\n"),
    ("    queued_run_switch: jax.Array       # [B,2] bool, installed entrant whose runSwitch awaits a Spikes-KO replacement\n"
     "    # Infatuation: volatiles.attract.effectState.source as an opposing party index, written atomically with ATTRACT on a\n"
     "    # successful Attract or Cute Charm; -1 when ATTRACT is clear. A historical state that predates the leaf carries -1\n"
     "    # with the bit; its decoder binds the then-opposing living active once, or refuses (never the step).\n"
     "    attract_source: jax.Array          # [B,2,6] int32, opposing party index 0..5 while ATTRACT is set; -1 otherwise\n",
     "    queued_run_switch: jax.Array       # [B,2] bool, installed entrant whose runSwitch awaits a Spikes-KO replacement\n"),
    ("        queued_switch_target=jnp.full((b,2),-1,jnp.int32),\n"
     "        queued_run_switch=jnp.zeros((b,2),jnp.bool_),\n"
     "        attract_source=jnp.full((b,2,6),-1,jnp.int32))\n",
     "        queued_switch_target=jnp.full((b,2),-1,jnp.int32),\n"
     "        queued_run_switch=jnp.zeros((b,2),jnp.bool_))\n"),
)
# (current text, previous text): Gen 3 batch W04's state.py edits (M05.R5: four [B,2] int32 side-condition counters
# appended after attract_source, in the order reflect, light_screen, safeguard, mist, each zero in empty_state), undone
# before PART3_STATE_DELTA. Each previous text is the corresponding current text of PART3_STATE_DELTA above.
GEN3_W04_STATE_DELTA = (
    ("    attract_source: jax.Array          # [B,2,6] int32, opposing party index 0..5 while ATTRACT is set; -1 otherwise\n"
     "    # Gen 3 batch W04 (M05.R5; g04_side_conditions.md section 2): side conditions, each the sideConditions[id].duration on\n"
     "    # side s (5 when set, -1 at its side residual, removed at 0). Kept across switch-out and faint; reset only by expiry\n"
     "    # or, for the two screens, Brick Break. No chance stream. side_conditions.from_state/to_state map them by name.\n"
     "    reflect_counter: jax.Array         # [B,2] int32, Reflect turns left (side residual order 1)\n"
     "    light_screen_counter: jax.Array    # [B,2] int32, Light Screen turns left (side residual order 2)\n"
     "    safeguard_counter: jax.Array       # [B,2] int32, Safeguard turns left (side residual order 4)\n"
     "    mist_counter: jax.Array            # [B,2] int32, Mist turns left (side residual order 3)\n",
     "    attract_source: jax.Array          # [B,2,6] int32, opposing party index 0..5 while ATTRACT is set; -1 otherwise\n"),
    ("        attract_source=jnp.full((b,2,6),-1,jnp.int32),\n"
     "        reflect_counter=side(),light_screen_counter=side(),safeguard_counter=side(),mist_counter=side())\n",
     "        attract_source=jnp.full((b,2,6),-1,jnp.int32))\n"),
)
GEN3_W04_STATE_FIELDS = ('reflect_counter', 'light_screen_counter', 'safeguard_counter', 'mist_counter')
# (current text, previous text): Gen 3 batch W03b's state.py edits (WIRE-RULINGS X10: the one saved suspended-turn copy
# of the random_power stream, a [B,2] int32 leaf appended after mist_counter, zero in empty_state), undone before
# GEN3_W04_STATE_DELTA. Its empty_state pair's previous text is the current text of W04's empty_state pair above.
GEN3_W03B_STATE_DELTA = (
    ("    mist_counter: jax.Array            # [B,2] int32, Mist turns left (side residual order 3)\n"
     "    # Gen 3 batch W03b (WIRE-RULINGS X10, W03b condition 2; g01_multi_hit.md 3.3): the one saved suspended-turn copy of\n"
     "    # the random_power stream ([B,2], bound 30300, salt 2828427). Saved with the other blocks when a turn is suspended, zero\n"
     "    # otherwise; a resumed step replays it, so a queued actor's Psywave reads the value it would have read unsuspended.\n"
     "    random_power_draws: jax.Array      # [B,2] int32, saved ChanceInputs.random_power while suspended; 0 otherwise\n",
     "    mist_counter: jax.Array            # [B,2] int32, Mist turns left (side residual order 3)\n"),
    ("        reflect_counter=side(),light_screen_counter=side(),safeguard_counter=side(),mist_counter=side(),\n"
     "        random_power_draws=side())\n",
     "        reflect_counter=side(),light_screen_counter=side(),safeguard_counter=side(),mist_counter=side())\n"),
)
GEN3_W03B_STATE_FIELD = 'random_power_draws'
# (current text, previous text): the wave-1 integration's W13 state.py edits (the first-parent diff a9d9c3e766 -> 2effffe5cd:
# WIRE-RULINGS M09b, X12, the one saved suspended-turn copy of the residual_ties stream, a [B,8] int32 leaf appended after
# random_power_draws, zero in empty_state), undone first, before GEN3_W03B_STATE_DELTA. Its BattleState pair's previous text
# is the W03b random_power_draws declaration alone; its empty_state pair's previous text is the current text of
# GEN3_W03B_STATE_DELTA[1].
# (Wave 2: W05's delta below is now undone before this one; this one is undone on K's exact state.py.)
GEN3_W13_STATE_DELTA = (
    ("    random_power_draws: jax.Array      # [B,2] int32, saved ChanceInputs.random_power while suspended; 0 otherwise\n"
     "    # Gen 3 batch W13 (WIRE-RULINGS M09b, X12; g01_multi_hit.md 3.2 residual_ties; VERDICT-WAVE-PLAN-V3 column freeze): the\n"
     "    # one saved suspended-turn copy of the residual_ties stream ([B,8], bound 2, salt 3872983). Columns: 0 Ingrain, 1\n"
     "    # Nightmare, 2 Curse (W13); 3 Uproar, 4 Taunt, 5 Disable, 6 the delayed order-11 pair, 7 spare (later waves). Saved\n"
     "    # with the other blocks when a turn is suspended, zero otherwise; a resumed step replays it verbatim.\n"
     "    residual_tie_draws: jax.Array      # [B,8] int32, saved ChanceInputs.residual_ties while suspended; 0 otherwise\n",
     "    random_power_draws: jax.Array      # [B,2] int32, saved ChanceInputs.random_power while suspended; 0 otherwise\n"),
    ("        reflect_counter=side(),light_screen_counter=side(),safeguard_counter=side(),mist_counter=side(),\n"
     "        random_power_draws=side(),\n"
     "        residual_tie_draws=jnp.zeros((b,8),jnp.int32))\n",
     "        reflect_counter=side(),light_screen_counter=side(),safeguard_counter=side(),mist_counter=side(),\n"
     "        random_power_draws=side())\n"),
)
GEN3_W13_STATE_FIELD = 'residual_tie_draws'
GEN3_W13_STATE_INITIALISER = 'jnp.zeros((b, 8), jnp.int32)'   # ast.unparse of the accepted empty_state value
# Plausible wrong W13 layouts (good text in K's state.py, bad replacement): field omitted or displaced, wrong
# width, wrong dtype, wrong initial value, allocation omitted.
_W13_FIELD_LINE = GEN3_W13_STATE_DELTA[0][0].splitlines(keepends=True)[-1]
GEN3_W13_STATE_MUTANTS = {
    'residual_tie_draws omitted (field)': (_W13_FIELD_LINE, ''),
    'residual_tie_draws before random_power_draws (field order)': (
        GEN3_W13_STATE_DELTA[0][0], _W13_FIELD_LINE + GEN3_W13_STATE_DELTA[0][0][:-len(_W13_FIELD_LINE)]),
    'residual_tie_draws allocated two wide (width)': (
        "residual_tie_draws=jnp.zeros((b,8),jnp.int32))", "residual_tie_draws=jnp.zeros((b,2),jnp.int32))"),
    'residual_tie_draws allocated by the [B,2] side allocator (width)': (
        "residual_tie_draws=jnp.zeros((b,8),jnp.int32))", "residual_tie_draws=side())"),
    'residual_tie_draws allocated bool (dtype)': (
        "residual_tie_draws=jnp.zeros((b,8),jnp.int32))", "residual_tie_draws=jnp.zeros((b,8),jnp.bool_))"),
    'residual_tie_draws initialised to one (initial value)': (
        "residual_tie_draws=jnp.zeros((b,8),jnp.int32))", "residual_tie_draws=jnp.ones((b,8),jnp.int32))"),
    'residual_tie_draws allocation omitted (initial value)': (
        "        random_power_draws=side(),\n        residual_tie_draws=jnp.zeros((b,8),jnp.int32))\n",
        "        random_power_draws=side())\n"),
}
# (current text, previous text): Gen 3 batch W05's state.py edits (wave-2 refit on K, VERDICT-W05-DESIGN Q7 / section 3:
# WIRE-RULINGS M01.R1/R5, the one saved suspended-turn copy of the multihit stream, a [B,2,20] int32 leaf appended after
# residual_tie_draws at BattleState position 83, zero in empty_state), undone FIRST, before GEN3_W13_STATE_DELTA; it
# reaches K's exact state.py (BEFORE_W05_STATE_SHA256). Its BattleState pair's previous text is W13's residual_tie_draws
# declaration alone; its empty_state pair's previous text is the last line of GEN3_W13_STATE_DELTA[1]'s current text.
GEN3_W05_STATE_DELTA = (
    (_W13_FIELD_LINE
     + "    # Gen 3 batch W05 (WIRE-RULINGS M01.R1/R5, X22, P12; g01_multi_hit.md 3.3): the saved suspended-turn copy of the\n"
     "    # multihit stream ([B,2,20], salt 2645751; column bounds multihit.MULTIHIT_BOUNDS). Saved like random_power_draws when\n"
     "    # a turn is suspended, zero otherwise; a resumed step replays it. Not a volatile: no Baton copy, no faint reset.\n"
     "    multihit_draws: jax.Array          # [B,2,20] int32, saved ChanceInputs.multihit while suspended; 0 otherwise\n",
     _W13_FIELD_LINE),
    ("        residual_tie_draws=jnp.zeros((b,8),jnp.int32),\n"
     "        multihit_draws=jnp.zeros((b,2,20),jnp.int32))\n",
     "        residual_tie_draws=jnp.zeros((b,8),jnp.int32))\n"),
)
GEN3_W05_STATE_FIELD = 'multihit_draws'
GEN3_W05_STATE_INITIALISER = 'jnp.zeros((b, 2, 20), jnp.int32)'   # ast.unparse of the accepted empty_state value
# Plausible wrong W05 layouts (good text in the current state.py, bad replacement): field omitted or displaced, wrong
# width, wrong dtype, wrong initial value, allocation omitted.
_W05_FIELD_LINE = GEN3_W05_STATE_DELTA[0][0].splitlines(keepends=True)[-1]
GEN3_W05_STATE_MUTANTS = {
    'multihit_draws omitted (field)': (_W05_FIELD_LINE, ''),
    'multihit_draws before residual_tie_draws (field order)': (
        GEN3_W05_STATE_DELTA[0][0], GEN3_W05_STATE_DELTA[0][0][len(_W13_FIELD_LINE):] + _W13_FIELD_LINE),
    'multihit_draws allocated without the seat axis (width)': (
        "multihit_draws=jnp.zeros((b,2,20),jnp.int32))", "multihit_draws=jnp.zeros((b,20),jnp.int32))"),
    'multihit_draws allocated nineteen columns (width)': (
        "multihit_draws=jnp.zeros((b,2,20),jnp.int32))", "multihit_draws=jnp.zeros((b,2,19),jnp.int32))"),
    'multihit_draws allocated by the [B,2] side allocator (width)': (
        "multihit_draws=jnp.zeros((b,2,20),jnp.int32))", "multihit_draws=side())"),
    'multihit_draws allocated bool (dtype)': (
        "multihit_draws=jnp.zeros((b,2,20),jnp.int32))", "multihit_draws=jnp.zeros((b,2,20),jnp.bool_))"),
    'multihit_draws initialised to one (initial value)': (
        "multihit_draws=jnp.zeros((b,2,20),jnp.int32))", "multihit_draws=jnp.ones((b,2,20),jnp.int32))"),
    'multihit_draws allocation omitted (initial value)': (
        "        residual_tie_draws=jnp.zeros((b,8),jnp.int32),\n        multihit_draws=jnp.zeros((b,2,20),jnp.int32))\n",
        "        residual_tie_draws=jnp.zeros((b,8),jnp.int32))\n"),
}
# (current text, previous text): Gen 3 wave 3's state.py edits. W12 (one [B,2] int32 leaf after W08's five, zero in
# empty_state) is undone first, then W08 (four slot leaves and the saved delayed_accuracy copy after multihit_draws;
# future_source empty is -1); together they reach the wave-2 state.py (AFTER_W05_STATE_SHA256).
_W08_LAST_FIELD_LINE = (
    "    delayed_accuracy_draws: jax.Array  # [B,2] int32, saved ChanceInputs.delayed_accuracy while suspended; 0 otherwise\n")
GEN3_W12_STATE_DELTA = (
    (_W08_LAST_FIELD_LINE
     + "    # Gen 3 batch W12 (M11b.R2; g07_volatile_bits.md row 91): pokemon.activeMoveActions of the side's active. +1 at the\n"
     "    # start of every runMove (sim/battle-actions.ts:274), immobilised and recharge turns included; never for an inner\n"
     "    # useMove (a called move, Snatch, Magic Coat) or the Gen 3 switch-time Pursuit interception (a useMove,\n"
     "    # data/mods/gen3/moves.ts:513-519); nothing on a faint-cancelled turn (sim/battle.ts:2655-2664). 0 on every switch-in\n"
     "    # (sim/battle-actions.ts:158: entry.depart, every entrant), never Baton-copied, kept across a suspension. Not\n"
     "    # active_turns. No chance stream and no saved draw leaf.\n"
     "    active_move_actions: jax.Array     # [B,2] int32, runMove count of the side's active since its switch-in\n",
     _W08_LAST_FIELD_LINE),
    ("        delayed_accuracy_draws=side(),\n        active_move_actions=side())\n",
     "        delayed_accuracy_draws=side())\n"),
)
GEN3_W08_STATE_DELTA = (
    (_W05_FIELD_LINE
     + "    # Gen 3 batch W08 (M07 Future Sight / Doom Desire; WIRE-RULINGS M07, X12 order 11; g05_delayed_attack.md): the\n"
     "    # 'futuremove' slot condition of side s's active slot (data/conditions.ts:379-427). Set by the user on the TARGET's\n"
     "    # side (data/mods/gen4/moves.ts:559, data/mods/gen3/moves.ts:221: target.side.addSlotCondition); kept across switch\n"
     "    # and faint (a slot condition, not a volatile); cleared when the impact resolves; never Baton Passed.\n"
     "    future_counter: jax.Array          # [B,2] int32, turns left (3 at set, 0 = no pending impact)\n"
     "    future_move: jax.Array             # [B,2] int32, stored move id; 0 when future_counter is 0\n"
     "    future_damage: jax.Array           # [B,2] int32, damage computed at use; 0 when future_counter is 0\n"
     "    future_source: jax.Array           # [B,2] int32, user's party index on the OPPOSING side; -1 when none\n"
     "    # The one saved suspended-turn copy of ChanceInputs.delayed_accuracy ([B,2], bound 100, salt 3741657), indexed by the\n"
     "    # landing target's side; the random_power_draws pattern (saved when suspended, replayed on resume, zero otherwise).\n"
     + _W08_LAST_FIELD_LINE,
     _W05_FIELD_LINE),
    ("        multihit_draws=jnp.zeros((b,2,20),jnp.int32),\n"
     "        future_counter=side(),future_move=side(),future_damage=side(),\n"
     "        future_source=jnp.full((b,2),-1,jnp.int32),\n"
     "        delayed_accuracy_draws=side())\n",
     "        multihit_draws=jnp.zeros((b,2,20),jnp.int32))\n"),
)
GEN3_W3_STATE_DELTA = GEN3_W12_STATE_DELTA + GEN3_W08_STATE_DELTA
# Gen 3 wave 4 (W16: stockpile_layers at position 90, zero in empty_state): undone FIRST; reaches BEFORE_WAVE4_STATE_SHA256.
_W12_FIELD_LINE = (
    "    active_move_actions: jax.Array     # [B,2] int32, runMove count of the side's active since its switch-in\n")
GEN3_W16_STATE_DELTA = (
    (_W12_FIELD_LINE
     + "    # Gen 3 batch W16 (WIRE-RULINGS M09d.R1-R3), appended after W12's active_move_actions at the wave-4 integration\n"
     "    # (index 90; W09 allocates no pp_ups leaf); read by name only, never by position. Stockpile layers 0..3 of\n"
     "    # each party member: gained by Stockpile, spent by an executed Spit Up (AfterMove) or a Swallow (its heal succeeding or\n"
     "    # not), zeroed on departure and faint, not Baton-copied, no draw.\n"
     "    stockpile_layers: jax.Array        # [B,2,6] int32, Stockpile layers 0..3; 0 for every mon of a game that never used it\n",
     _W12_FIELD_LINE),
    ("        active_move_actions=side(),\n"
     "        stockpile_layers=mon())\n",
     "        active_move_actions=side())\n"),
)
GEN3_W16_STATE_FIELD = 'stockpile_layers'
# Gen 3 wave 5 (W06: ten M03 lock leaves, active_lock, get_locked_move, usable_moves): undone FIRST; reaches BEFORE_WAVE5_STATE_SHA256.
GEN3_W06_STATE_DELTA = (
    ('from . import request_law\nfrom . import locked_moves as locks   # Gen 3 batch W06: the frozen M03 module (jax only; no state import)\n\n',
     'from . import request_law\n\n'),
    ("    stockpile_layers: jax.Array        # [B,2,6] int32, Stockpile layers 0..3; 0 for every mon of a game that never used it\n    # Gen 3 batch W06 (WIRE-RULINGS M03.R1-R10, X25): the ten M03 leaves, appended in exactly this order after W16's\n    # stockpile_layers. All int32. Their positions here (BS 91-100) are the actual consecutive layout's; no consumer reads\n    # them by position. Lock slots (locked_moves.SLOT_*): 0 lockedmove, 1 rollout, 2 iceball, 3 uproar, 4 bide.\n    locked_move: jax.Array             # [B,2,6,5] int32, the slot volatile's move id; 0 = absent\n    locked_counter: jax.Array          # [B,2,6,5] int32, that volatile's duration\n    locked_aux: jax.Array              # [B,2,6,5] int32, lockedmove trueDuration / rollout,iceball hitCount; 0 otherwise\n    bide_damage: jax.Array             # [B,2,6] int32, bide totalDamage\n    bide_source: jax.Array             # [B,2,6] int32, -1 none, 0..5 opposing party index, 6 the holder (BIDE_SOURCE_SELF)\n    locked_stamp: jax.Array            # [B,2,6,5] int32, insertion stamp (lock_clock when added); 0 = absent\n    lock_clock: jax.Array              # [B,2,6] int32, per-mon LockMove insertion clock; 0 at departure and faint\n    charge_stamp: jax.Array            # [B,2,6] int32, twoturnmove (charge_move) insertion stamp; 0 with charge_move\n    recharge_stamp: jax.Array          # [B,2,6] int32, mustrecharge (recharge_counter) insertion stamp; 0 with the counter\n    lock_fatigue_draws: jax.Array      # [B,2] int32, saved ChanceInputs.lock_fatigue while suspended; 0 otherwise\n\n\n# Gen 3 batch W06: the getLockedMove answerer index of the two external answerers in get_locked_move (the module's\n# N_SLOTS + e convention, locked_moves.LockedChoice.source): twoturnmove (charge_move) and mustrecharge (recharge_counter).\nLOCK_SOURCE_CHARGE = 5\nLOCK_SOURCE_RECHARGE = 6\n# The M03 per-slot leaves ([B,2,6,5]) and per-mon leaves ([B,2,6]), by name (no consumer reads them by position).\nLOCK_SLOT_LEAVES = ('locked_move', 'locked_counter', 'locked_aux', 'locked_stamp')\nLOCK_MON_LEAVES = ('lock_clock', 'bide_damage', 'bide_source', 'charge_stamp', 'recharge_stamp')\n\n",
     '    stockpile_layers: jax.Array        # [B,2,6] int32, Stockpile layers 0..3; 0 for every mon of a game that never used it\n\n'),
    ('        active_move_actions=side(),\n        stockpile_layers=mon(),\n        # Gen 3 batch W06: neutral M03 values (no lock; bide_source -1).\n        locked_move=jnp.zeros((b,2,6,5),jnp.int32),locked_counter=jnp.zeros((b,2,6,5),jnp.int32),\n        locked_aux=jnp.zeros((b,2,6,5),jnp.int32),bide_damage=mon(),bide_source=jnp.full((b,2,6),-1,jnp.int32),\n        locked_stamp=jnp.zeros((b,2,6,5),jnp.int32),lock_clock=mon(),charge_stamp=mon(),recharge_stamp=mon(),\n        lock_fatigue_draws=side())\n\n',
     '        active_move_actions=side(),\n        stockpile_layers=mon())\n\n'),
    ('    return slots + (slots >= active[..., None])\n\n\ndef active_lock(state: BattleState, side=None):\n    """locked_moves.Lock of the active mon(s): [B,2,5] / [B,2] per leaf, or [B,5] / [B] for one side (an int or a [B]\n    array). Read by name (LOCK_SLOT_LEAVES, LOCK_MON_LEAVES)."""\n    if side is None:\n        slot = lambda v: jnp.take_along_axis(v, state.active[..., None, None], axis=2)[..., 0, :]\n        mon = lambda v: jnp.take_along_axis(v, state.active[..., None], axis=2)[..., 0]\n    else:\n        rows = jnp.arange(state.hp.shape[0]);act = state.active[rows, side]\n        slot = mon = lambda v: v[rows, side, act]\n    return locks.Lock(slot(state.locked_move), slot(state.locked_counter), slot(state.locked_aux),\n                      slot(state.locked_stamp), mon(state.lock_clock), mon(state.bide_damage), mon(state.bide_source))\n\n\ndef get_locked_move(state: BattleState) -> locks.LockedChoice:\n    """Gen 3 batch W06 (WIRE-RULINGS M03.R1, R3, R8; X16): the ONE getLockedMove() of each side\'s active, [B,2].\n\n    priorityEvent(\'LockMove\') (sim/pokemon.ts:970-973) over every present answerer, the OLDEST by insertion stamp\n    (locked_moves.locked_choice): the five M03 slots (locked_stamp), twoturnmove (charge_move, charge_stamp) and\n    mustrecharge (recharge_counter, recharge_stamp). charge_move no longer wins absolutely. The external recharge answer\n    is kept even though its transport move is 0: held is True and source is LOCK_SOURCE_RECHARGE. This is the single\n    locked-choice function: W07 (M04) adds its charge answerer HERE (the external tuple), never in a second dispatcher.\n    """\n    lock = active_lock(state)\n    pick = lambda v: jnp.take_along_axis(v, state.active[..., None], axis=2)[..., 0]\n    charge, recharge = pick(state.charge_move), pick(state.recharge_counter)\n    external = ((charge > 0, charge, pick(state.charge_stamp)),\n                (recharge > 0, jnp.zeros_like(charge), pick(state.recharge_stamp)))\n    return locks.locked_choice(lock, external=external)\n\n',
     '    return slots + (slots >= active[..., None])\n\n'),
    ("        moves=jnp.where(recharging[...,None],jnp.arange(4)==0,moves)\n    # Gen 3 batch W06 (M03.R3; locked_moves contract C1): a held getLockedMove() offers ONE locked choice, decided by the\n    # oldest present answerer (get_locked_move): the FIRST slot holding the locked id, else slot 0 as a transport index\n    # only (sim/pokemon.ts:994-1005), ignoring PP, Disable, Choice and Encore; the recharge answer (move 0) is slot 0.\n    # This replaces the charge and recharge filters above whenever any answerer is present, so neither wins absolutely.\n    # Request structs without the M03 leaves (request fixtures, as for recharge_counter above) keep the filters above.\n    if hasattr(state,'locked_move'):\n        choice=get_locked_move(state)\n        slots,_=locks.request_slots(choice.move,move_ids)\n        moves=jnp.where(choice.held[...,None],jnp.where((choice.move>0)[...,None],slots,jnp.arange(4)==0),moves)\n    return moves\n",
     '        moves=jnp.where(recharging[...,None],jnp.arange(4)==0,moves)\n    return moves\n'),
    ("    charge|=recharging(state)\n    # Gen 3 batch W06: any held getLockedMove() traps the side (sim/pokemon.ts:965-969 getMoveRequestData).\n    if hasattr(state,'locked_move'):charge|=get_locked_move(state).held\n    charge|=partially_trapped(state)\n",
     '    charge|=recharging(state)\n    charge|=partially_trapped(state)\n'),
)
# Gen 3 wave 6 (W19: nature, item_pick_draws): undone FIRST; reaches BEFORE_WAVE6_STATE_SHA256.
GEN3_WAVE6_STATE_DELTA = (
    ('    lock_fatigue_draws: jax.Array      # [B,2] int32, saved ChanceInputs.lock_fatigue while suspended; 0 otherwise\n    # Gen 3 batch W19 (WIRE-RULINGS "W19: I2", State; g13_nature_quick_claw.md section 2), appended after W06\'s leaves\n    # (BS 101-102) at the wave-6 integration. No consumer reads these by position.\n    # `nature`: the pool\'s nature vocabulary id (metadata["vocabulary"]["natures"]), IMMUTABLE constructor metadata. Never\n    # reset; Transform, Baton Pass, switching and ability changes never replace it (sim/pokemon.ts:1988-1990). 0 only for\n    # legacy inactive fixtures: transition.state_from_pool refuses a battle with an I2 berry anywhere in it unless every\n    # member has a verified, known nature (berries.verify_nature_provenance).\n    nature: jax.Array                  # [B,2,6] int32, nature vocabulary id; 0 = no record (legacy inactive fixtures only)\n    # The one saved suspended-turn copy of ChanceInputs.item_pick ([B,2], bound 60, salt 4123105). Saved when a turn first\n    # suspends; a resumed step replays it, so a repeated suspension keeps the original draw; zero otherwise. No Baton.\n    item_pick_draws: jax.Array         # [B,2] int32, saved ChanceInputs.item_pick while suspended; 0 otherwise\n\n',
     '    lock_fatigue_draws: jax.Array      # [B,2] int32, saved ChanceInputs.lock_fatigue while suspended; 0 otherwise\n\n'),
    ('        locked_stamp=jnp.zeros((b,2,6,5),jnp.int32),lock_clock=mon(),charge_stamp=mon(),recharge_stamp=mon(),\n        lock_fatigue_draws=side(),\n        nature=mon(),item_pick_draws=side())\n\n',
     '        locked_stamp=jnp.zeros((b,2,6,5),jnp.int32),lock_clock=mon(),charge_stamp=mon(),recharge_stamp=mon(),\n        lock_fatigue_draws=side())\n\n'),
)
GEN3_W06_STATE_FIELDS = ('locked_move', 'locked_counter', 'locked_aux', 'bide_damage', 'bide_source', 'locked_stamp',
                         'lock_clock', 'charge_stamp', 'recharge_stamp', 'lock_fatigue_draws')
GEN3_W19_STATE_FIELDS = ('nature', 'item_pick_draws')
# Gen 3 wave 7 (W10 restrictions + W11 Lock-On): undone after W17; reaches BEFORE_WAVE7_STATE_SHA256.
GEN3_WAVE7_STATE_DELTA = (
    ("    pp: jax.Array                  # [B,2,6,4]\n    # Gen 3 batch W10 (WIRE-RULINGS M08.R3, open design question P11): DERIVED from disable_move / disable_counter by\n    # canonical move identity (restrictions.disable_mask) wherever a Disable is or was live; the step re-derives it, so a\n    # Transform or a slot change can never leave a stale slot interpretation. Nothing else may write it for Disable.\n    disabled: jax.Array            # [B,2,6,4]\n    choice_move: jax.Array         # [B,2,6], locked move ID; zero means unlocked\n    # last_move CONTRACT (Gen 3 batch W10; reviewer's write-ahead verdict section 3, binding): Showdown's pokemon.lastMove\n    # identity, a move id with 0 = no record (Struggle is its own nonzero id). Written ONLY where Showdown's moveUsed runs:\n    # the ordinary runMove after the lock / Encore OverrideAction and the BeforeMove and PP gates (the OUTER move: the\n    # Encore-forced or Choice-locked move, a caller such as Sleep Talk even when its inner selection then fails, never the\n    # inner called move, the submitted slot or a transport placeholder), and the switch-time Pursuit interception's own\n    # explicit moveUsed (pursuit.intercept). A move prevented before moveUsed (BeforeMove, MoveAborted, no PP) keeps the\n    # previous identity; a later miss, immunity, Protect or failure never undoes a record. It is an identity, independent\n    # of slot contents: a slot overwrite or Transform neither rewrites nor reinterprets it, and every comparison\n    # (Disable, Torment, Spite, Grudge, Encore) goes through restrictions.RestrictionTable.canon, which folds every\n    # Hidden Power alias to one id. Departure, faint and a Baton recipient CLEAR it; it is never transferred. Never derive\n    # it (or disable_move) from last_action_index, which is side-owned dispatch-slot history.\n    last_move: jax.Array           # [B,2,6], pokemon.lastMove identity (contract above); not action-slot history\n    last_action_kind: jax.Array    # [B,2], NONE/SWITCH/MOVE/STRUGGLE; side-owned\n",
     '    pp: jax.Array                  # [B,2,6,4]\n    disabled: jax.Array            # [B,2,6,4]\n    choice_move: jax.Array         # [B,2,6], locked move ID; zero means unlocked\n    last_move: jax.Array           # [B,2,6], diagnostic caller identity; not action-slot history\n    last_action_kind: jax.Array    # [B,2], NONE/SWITCH/MOVE/STRUGGLE; side-owned\n'),
    ("    item_pick_draws: jax.Array         # [B,2] int32, saved ChanceInputs.item_pick while suspended; 0 otherwise\n    # Gen 3 batch W10 (WIRE-RULINGS M08, P11; g06_move_restriction.md): the restriction leaves, appended after W19's\n    # (BS 103-105). Never read by position. No chance stream. torment / imprison / grudge are volatile bits 20-22\n    # (restrictions.py). taunt_counter is Baton-copied; the two disable leaves are not (noCopy). All reset on departure\n    # and faint.\n    taunt_counter: jax.Array           # [B,2,6] int32, volatiles.taunt.duration: 2 when set, -1 at residual order 10/15; 0 none\n    disable_counter: jax.Array         # [B,2,6] int32, volatiles.disable.duration: 2+draws[s][7] when set (+1 when the\n    #                                    target will not move this turn), -1 in the unnumbered residual tail; 0 none\n    disable_move: jax.Array            # [B,2,6] int32, volatiles.disable's recorded canonical move id (Hidden Power folded); 0 none\n    # Gen 3 batch W11 (WIRE-RULINGS M09a; g07_volatile_bits.md 1.2): lockon's two leaves, appended after W10's\n    # (BS 106-107). Never read by position. No chance stream. Set with LOCK_ON (bit 13) by Lock-On / Mind Reader on the\n    # USER; Baton-copied with the bit (no remap); cleared on holder departure, faint and expiry (duration 2, unnumbered\n    # residual tail).\n    lock_on_counter: jax.Array         # [B,2,6] int32, volatiles.lockon.duration: 2 when set, -1 per residual; 0 none\n    lock_on_target: jax.Array          # [B,2,6] int32, effectState.source as an OPPOSING party index 0..5; -1 none\n\n",
     '    item_pick_draws: jax.Array         # [B,2] int32, saved ChanceInputs.item_pick while suspended; 0 otherwise\n\n'),
    ('        lock_fatigue_draws=side(),\n        nature=mon(),item_pick_draws=side(),\n        taunt_counter=mon(),disable_counter=mon(),disable_move=mon(),\n        lock_on_counter=mon(),lock_on_target=jnp.full((b,2,6),-1,jnp.int32))\n\n',
     '        lock_fatigue_draws=side(),\n        nature=mon(),item_pick_draws=side())\n\n'),
)
GEN3_WAVE7_STATE_FIELDS = ('taunt_counter', 'disable_counter', 'disable_move', 'lock_on_counter', 'lock_on_target')
# Gen 3 batch W17 (fury_cutter_mult, fury_cutter_turns, party_order): undone FIRST; reaches BEFORE_W17_STATE_SHA256.
GEN3_W17_STATE_DELTA = (
    ("    lock_on_target: jax.Array          # [B,2,6] int32, effectState.source as an OPPOSING party index 0..5; -1 none\n    # Gen 3 batch W17 (WIRE-RULINGS M11d; g07_volatile_bits.md 1.2-1.3). Fury Cutter's volatile: multiplier 0 (absent) or\n    # 1..16, and its duration (2 at each start/restart, -1 per residual). Baton Pass copies both; departure and faint clear.\n    fury_cutter_mult: jax.Array        # [B,2,6] int32, furycutter effectState.multiplier; 0 absent\n    fury_cutter_turns: jax.Array       # [B,2,6] int32, furycutter effectState.duration; 0 absent\n    # Gate G1, option (a): the one authoritative current party order (gpu_engine/party_order.py is its only writer and\n    # accessor). party_order[b,s,k] is the physical roster index at side.pokemon[k]; position 0 is the active. A complete\n    # permutation, absent members kept in place. A whole row of -1 is poisoned: never valid and never repaired.\n    party_order: jax.Array             # [B,2,6] int32, completed permutation; identity in a fresh state\n\n",
     '    lock_on_target: jax.Array          # [B,2,6] int32, effectState.source as an OPPOSING party index 0..5; -1 none\n\n'),
    ('        taunt_counter=mon(),disable_counter=mon(),disable_move=mon(),\n        lock_on_counter=mon(),lock_on_target=jnp.full((b,2,6),-1,jnp.int32),\n        fury_cutter_mult=mon(),fury_cutter_turns=mon(),\n        # An empty state is a scaffold before members are populated: no installation has happened, so identity is exact.\n        party_order=jnp.broadcast_to(jnp.arange(6,dtype=jnp.int32),(b,2,6)))\n\n',
     '        taunt_counter=mon(),disable_counter=mon(),disable_move=mon(),\n        lock_on_counter=mon(),lock_on_target=jnp.full((b,2,6),-1,jnp.int32))\n\n'),
)
GEN3_W17_STATE_FIELDS = ('fury_cutter_mult', 'fury_cutter_turns', 'party_order')
GEN3_W08_STATE_FIELDS = ('future_counter', 'future_move', 'future_damage', 'future_source', 'delayed_accuracy_draws')
GEN3_W12_STATE_FIELD = 'active_move_actions'
# Plausible wrong wave-3 layouts (good text in the live state.py, bad replacement).
GEN3_W3_STATE_MUTANTS = {
    'future_source initialised to zero (a real party index)': (
        "future_source=jnp.full((b,2),-1,jnp.int32)", "future_source=side()"),
    'future_damage allocated per mon (shape)': ("future_damage=side()", "future_damage=mon()"),
    'delayed_accuracy_draws allocation omitted': ("        delayed_accuracy_draws=side(),\n", ""),
    'active_move_actions omitted (field)': (GEN3_W12_STATE_DELTA[0][0].splitlines(keepends=True)[-1], ''),
    'active_move_actions before the W08 leaves (field order)': (
        GEN3_W08_STATE_DELTA[0][0],
        _W05_FIELD_LINE + GEN3_W12_STATE_DELTA[0][0].splitlines(keepends=True)[-1].replace('active_move_actions', 'early')
        + GEN3_W08_STATE_DELTA[0][0][len(_W05_FIELD_LINE):]),
}
# Plausible wrong W04 layouts (good text in the current state.py, bad replacement): field order, dtype, initial value.
GEN3_W04_STATE_MUTANTS = {
    'safeguard and mist swapped (field order)': (
        "    safeguard_counter: jax.Array       # [B,2] int32, Safeguard turns left (side residual order 4)\n"
        "    mist_counter: jax.Array            # [B,2] int32, Mist turns left (side residual order 3)\n",
        "    mist_counter: jax.Array            # [B,2] int32, Mist turns left (side residual order 3)\n"
        "    safeguard_counter: jax.Array       # [B,2] int32, Safeguard turns left (side residual order 4)\n"),
    'reflect moved before attract_source (field order)': (
        GEN3_W04_STATE_DELTA[0][0].split('    light_screen_counter')[0],
        "    reflect_counter: jax.Array         # [B,2] int32, Reflect turns left (side residual order 1)\n"
        + GEN3_W04_STATE_DELTA[0][0].split('    reflect_counter')[0]),
    'light screen allocated bool (dtype)': (
        "light_screen_counter=side(),", "light_screen_counter=jnp.zeros((b,2),jnp.bool_),"),
    # W03b appended random_power_draws after mist_counter in empty_state, so the good text ends at mist_counter's comma.
    'mist allocated per mon (shape)': ("mist_counter=side(),", "mist_counter=mon(),"),
    'reflect initialised to five (initial value)': (
        "        reflect_counter=side(),", "        reflect_counter=jnp.full((b,2),5,jnp.int32),"),
    'safeguard initialised to minus one (initial value)': (
        "safeguard_counter=side(),", "safeguard_counter=jnp.full((b,2),-1,jnp.int32),"),
}
STATE_DELTA = (
    ("import jax\nimport jax.numpy as jnp\n\nfrom . import request_law\n", "import jax\nimport jax.numpy as jnp\n"),
    ('''    """[B,2] seats currently requested for a forced switch (gpu_engine.request_law: suspended seats excluded)."""
    active_hp = jnp.take_along_axis(state.hp, state.active[..., None], axis=2)[..., 0]
    return request_law.seat_requests(state, hp=active_hp).forced
''', '''    """[B,2] seats currently requested for a forced switch (excludes suspended queued instaswitches)."""
    active_hp = jnp.take_along_axis(state.hp, state.active[..., None], axis=2)[..., 0]
    queued = getattr(state, 'queued_switch_target', None)
    suspended = jnp.zeros(state.active.shape, jnp.bool_) if queued is None else (queued >= 0)
    return (state.forced_switch | (active_hp <= 0)) & ~suspended
'''),
)

# Plausible wrong migrations of the declared statements.
MUTANTS = {
    'suspension dropped': ('(_requests.suspended,', '(jnp.zeros_like(state.forced_switch),'),
    'no refusal': (' | _requests.refused', ''),
    'requested from raw forced': ('_requests.replacement, _requests.requested)', '_requests.replacement, ~_requests.replacement[:, None] | _requests.raw_forced)'),
}


def undo(text, delta):
    for current, previous in delta:
        if text.count(current) != 1:
            raise AssertionError(f'declared edit not found exactly once: {current[:60]!r}')
        text = text.replace(current, previous)
    return text


def _undo_k_state(text):
    """K's state.py with every declared delta undone, latest first: W13, W03b, W04, Part 3, then the request law
    (K's chain, unchanged)."""
    return undo(undo(undo(undo(undo(text, GEN3_W13_STATE_DELTA), GEN3_W03B_STATE_DELTA), GEN3_W04_STATE_DELTA),
                     PART3_STATE_DELTA), STATE_DELTA)


def _undo_state(text):
    """state.py with every declared delta undone, latest first: W05 (reaching K's state.py), then K's chain: W13, W03b,
    W04, Part 3, then the request law."""
    return _undo_k_state(undo(text, GEN3_W05_STATE_DELTA))


def _sha256(text):
    return hashlib.sha256(text.encode()).hexdigest()


def _wave4_state():
    """The wave-4 (W16) state.py: the live W21 source with W21, W17, Wave 7, W19 then W06 undone, each identity asserted."""
    wave7 = undo(before_w21_state(), GEN3_W17_STATE_DELTA)
    if _sha256(wave7) != BEFORE_W17_STATE_SHA256:
        raise AssertionError('the W17 state.py reversal does not reach the wave-7 source')
    wave6 = undo(wave7, GEN3_WAVE7_STATE_DELTA)
    if _sha256(wave6) != BEFORE_WAVE7_STATE_SHA256:
        raise AssertionError('the wave-7 state.py reversal does not reach the wave-6 source')
    wave5 = undo(wave6, GEN3_WAVE6_STATE_DELTA)
    if _sha256(wave5) != BEFORE_WAVE6_STATE_SHA256:
        raise AssertionError('the wave-6 state.py reversal does not reach the wave-5 source')
    text = undo(wave5, GEN3_W06_STATE_DELTA)
    if _sha256(text) != BEFORE_WAVE5_STATE_SHA256:
        raise AssertionError('the wave-5 state.py reversal does not reach the wave-4 source')
    return text


def _wave3_state():
    """The wave-3 (W12) state.py: the wave-4 source with W16 undone, its identity asserted."""
    text = undo(_wave4_state(), GEN3_W16_STATE_DELTA)
    if _sha256(text) != BEFORE_WAVE4_STATE_SHA256:
        raise AssertionError('the wave-4 state.py reversal does not reach the wave-3 source')
    return text


def _wave2_state():
    """The wave-2 (W05) state.py: the live source with wave 4 then wave 3 undone, its identity asserted. Every wave-2 and
    earlier control below runs on this text."""
    text = undo(_wave3_state(), GEN3_W3_STATE_DELTA)
    if _sha256(text) != AFTER_W05_STATE_SHA256:
        raise AssertionError('the wave-3 state.py reversal does not reach the wave-2 source')
    return text


def _wave3_layout(text):
    """(BattleState field names from position 83 on, the wave-3 leaves' empty_state initialisers), by AST."""
    tree = ast.parse(text)
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'BattleState')
    fields = [s.target.id for s in cls.body if isinstance(s, ast.AnnAssign)]
    function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'empty_state')
    call = next(s.value for s in function.body if isinstance(s, ast.Return))
    return fields[83:], {k.arg: ast.unparse(k.value) for k in call.keywords
                         if k.arg in (*GEN3_W08_STATE_FIELDS, GEN3_W12_STATE_FIELD)}


def _w13_layout(text):
    """(BattleState field names from position 81 on, residual_tie_draws' empty_state initialiser or None), read by AST."""
    tree = ast.parse(text)
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'BattleState')
    fields = [s.target.id for s in cls.body if isinstance(s, ast.AnnAssign)]
    function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'empty_state')
    call = next(s.value for s in function.body if isinstance(s, ast.Return))
    initial = [ast.unparse(k.value) for k in call.keywords if k.arg == GEN3_W13_STATE_FIELD]
    return fields[81:], (initial[0] if len(initial) == 1 else None)


def _w05_layout(text):
    """(BattleState field count, field names from position 81 on, multihit_draws' empty_state initialiser or None), by AST."""
    tree = ast.parse(text)
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'BattleState')
    fields = [s.target.id for s in cls.body if isinstance(s, ast.AnnAssign)]
    function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'empty_state')
    call = next(s.value for s in function.body if isinstance(s, ast.Return))
    initial = [ast.unparse(k.value) for k in call.keywords if k.arg == GEN3_W05_STATE_FIELD]
    return len(fields), fields[81:], (initial[0] if len(initial) == 1 else None)


def _w04_layout(text):
    """(BattleState field names in order, empty_state's `side` allocator, the W04 leaves' empty_state initialisers)."""
    tree = ast.parse(text)
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'BattleState')
    fields = [s.target.id for s in cls.body if isinstance(s, ast.AnnAssign)]
    function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'empty_state')
    side = next(s.value for s in function.body if isinstance(s, ast.Assign)
                and any(isinstance(t, ast.Name) and t.id == 'side' for t in s.targets))
    call = next(s.value for s in function.body if isinstance(s, ast.Return))
    initial = {k.arg: ast.unparse(k.value) for k in call.keywords if k.arg in GEN3_W04_STATE_FIELDS}
    return fields, ast.unparse(side), initial


class DeclaredDeltaTests(unittest.TestCase):
    def test_transition_differs_from_its_previous_certification_only_by_the_declared_edits(self):
        # The later, separately declared Gen 3 W02 and W01, Part-3 and stored-speed deltas are undone first, latest first
        # (declared once in runswitch_speed_transition_delta).
        self.assertEqual(hashlib.sha256((ROOT / 'gpu_engine/transition.py').read_bytes()).hexdigest(), CURRENT_TRANSITION_SHA256)
        current = undo_stored_speeds(before_w21_transition())
        restored = undo(current, TRANSITION_DELTA)
        self.assertEqual(hashlib.sha256(restored.encode()).hexdigest(), PREVIOUS_TRANSITION_SHA256)

    def test_state_differs_from_its_previous_pin_only_by_the_declared_edits(self):
        # The later, separately declared wave-2 W05, wave-1 W13, Gen 3 W03b and W04 state edits are undone first (latest
        # first), then Part 3, then the request law. Each stage's identity is the actual git source's: W05's reversal
        # reaches K's exact state.py, and K's chain then runs unchanged from it.
        current = _wave2_state()
        undone_w05 = undo(current, GEN3_W05_STATE_DELTA)
        self.assertEqual(_sha256(undone_w05), BEFORE_W05_STATE_SHA256)
        undone_w13 = undo(undone_w05, GEN3_W13_STATE_DELTA)
        self.assertEqual(_sha256(undone_w13), BEFORE_W13_STATE_SHA256)
        restored = undo(undo(undo(undo(undone_w13, GEN3_W03B_STATE_DELTA), GEN3_W04_STATE_DELTA), PART3_STATE_DELTA),
                        STATE_DELTA)
        self.assertEqual(hashlib.sha256(restored.encode()).hexdigest(), PREVIOUS_STATE_SHA256)
        self.assertEqual(restored, _undo_state(current))
        self.assertEqual(restored, _undo_k_state(undone_w05))

    def test_current_state_identity(self):
        # Check both the live source and the W17 source restored by undoing later waves.
        self.assertIsNotNone(CURRENT_STATE_SHA256, 'CURRENT_STATE_SHA256 is unfilled: measure gpu_engine/state.py')
        self.assertEqual(hashlib.sha256((ROOT / 'gpu_engine/state.py').read_bytes()).hexdigest(), CURRENT_STATE_SHA256)
        self.assertEqual(_sha256(before_w21_state()), BEFORE_W21_STATE_SHA256)
        self.assertNotEqual(CURRENT_STATE_SHA256, AFTER_W05_STATE_SHA256)

    def test_wave3_state_delta_reaches_the_wave2_source_and_refuses_wrong_declarations(self):
        live = _wave3_state()
        self.assertNotEqual(_sha256(live), AFTER_W05_STATE_SHA256)
        self.assertEqual(_sha256(undo(live, GEN3_W3_STATE_DELTA)), AFTER_W05_STATE_SHA256)
        w08_only = undo(live, GEN3_W12_STATE_DELTA)
        self.assertEqual(_wave3_layout(w08_only)[0], [GEN3_W05_STATE_FIELD, *GEN3_W08_STATE_FIELDS])
        # W12 extends W08's last keyword, and W08 W05's: neither can be undone before its successor.
        for text, delta in ((live, GEN3_W08_STATE_DELTA), (live, GEN3_W05_STATE_DELTA), (w08_only, GEN3_W05_STATE_DELTA)):
            with self.assertRaises(AssertionError) as caught:
                undo(text, delta)
            self.assertIn(repr(delta[1][0][:60]), str(caught.exception))
        for stage, delta in ((live, GEN3_W12_STATE_DELTA), (w08_only, GEN3_W08_STATE_DELTA)):
            for pair in delta:
                with self.subTest(pair=pair[0][:40]):
                    for text, steps in ((undo(stage, (pair,)), delta), (stage + pair[0], delta), (stage, delta + (pair,))):
                        with self.assertRaises(AssertionError) as caught:
                            undo(text, steps)
                        self.assertIn(repr(pair[0][:60]), str(caught.exception))

    def test_wave3_state_layout_and_mutants(self):
        live = _wave3_state()
        accepted = ([GEN3_W05_STATE_FIELD, *GEN3_W08_STATE_FIELDS, GEN3_W12_STATE_FIELD],
                    {**{name: 'side()' for name in (*GEN3_W08_STATE_FIELDS, GEN3_W12_STATE_FIELD)},
                     'future_source': 'jnp.full((b, 2), -1, jnp.int32)'})
        self.assertEqual(_wave3_layout(live), accepted)
        for name, (good, bad) in GEN3_W3_STATE_MUTANTS.items():
            with self.subTest(mutant=name):
                self.assertEqual(live.count(good), 1)
                changed = live.replace(good, bad)
                with self.assertRaises(AssertionError):
                    self.assertEqual(_sha256(undo(changed, GEN3_W3_STATE_DELTA)), AFTER_W05_STATE_SHA256)
                self.assertNotEqual(_wave3_layout(changed), accepted)

    def test_state_deltas_must_be_undone_latest_first(self):
        current = _wave2_state()
        # W05's empty_state pair extends residual_tie_draws=jnp.zeros((b,8),jnp.int32) (the call's last keyword in W13's
        # pair), so W13 cannot be undone before W05: its empty_state pair is not found.
        with self.assertRaises(AssertionError) as caught:
            undo(current, GEN3_W13_STATE_DELTA)
        self.assertIn(repr(GEN3_W13_STATE_DELTA[1][0][:60]), str(caught.exception))
        # W13's empty_state pair extends random_power_draws=side() (the call's last keyword in W03b's pair), so W03b cannot
        # be undone before W13: its empty_state pair is not found (from the current source and from K's).
        with self.assertRaises(AssertionError) as caught:
            undo(current, GEN3_W03B_STATE_DELTA)
        self.assertIn(repr(GEN3_W03B_STATE_DELTA[1][0][:60]), str(caught.exception))
        undone_w05 = undo(current, GEN3_W05_STATE_DELTA)
        self.assertEqual(_sha256(undone_w05), BEFORE_W05_STATE_SHA256)
        with self.assertRaises(AssertionError) as caught:
            undo(undone_w05, GEN3_W03B_STATE_DELTA)
        self.assertIn(repr(GEN3_W03B_STATE_DELTA[1][0][:60]), str(caught.exception))
        undone_w13 = undo(undone_w05, GEN3_W13_STATE_DELTA)
        self.assertEqual(_sha256(undone_w13), BEFORE_W13_STATE_SHA256)
        undone_w03b = undo(undone_w13, GEN3_W03B_STATE_DELTA)
        # Part 3's empty_state pair names the attract_source line as the call's last keyword, which W04 changed, so
        # undoing Part 3 before W04 cannot find it.
        with self.assertRaises(AssertionError):
            undo(undone_w03b, PART3_STATE_DELTA)
        # W04's empty_state pair names mist_counter as the call's last keyword, which W03b changed, so undoing W04
        # before W03b cannot find it (from the correct predecessor stage: W13 already undone).
        with self.assertRaises(AssertionError):
            undo(undone_w13, GEN3_W04_STATE_DELTA)
        # Undoing W04, W03b, W13 or W05 twice also fails: their edits are present exactly once.
        with self.assertRaises(AssertionError):
            undo(undo(undone_w03b, GEN3_W04_STATE_DELTA), GEN3_W04_STATE_DELTA)
        with self.assertRaises(AssertionError):
            undo(undone_w03b, GEN3_W03B_STATE_DELTA)
        with self.assertRaises(AssertionError):
            undo(undone_w13, GEN3_W13_STATE_DELTA)
        with self.assertRaises(AssertionError):
            undo(undone_w05, GEN3_W05_STATE_DELTA)

    def test_w13_state_delta_refuses_missing_and_duplicate_edits(self):
        # On K's exact state.py (W05's reversal of the current source; its identity is checked first).
        current = undo(_wave2_state(), GEN3_W05_STATE_DELTA)
        self.assertEqual(_sha256(current), BEFORE_W05_STATE_SHA256)
        self.assertEqual(_sha256(undo(current, GEN3_W13_STATE_DELTA)), BEFORE_W13_STATE_SHA256)   # unmutated
        delta = GEN3_W13_STATE_DELTA
        for index, pair in enumerate(delta):
            with self.subTest(pair=index):
                self.assertEqual(current.count(pair[0]), 1)
                # Missing edit: a source that lacks this declared edit is refused at that edit.
                with self.assertRaises(AssertionError) as caught:
                    undo(undo(current, (pair,)), delta)
                self.assertIn(repr(pair[0][:60]), str(caught.exception))
                # Incomplete declaration: leaving this edit undeclared does not reach the intermediate identity.
                self.assertNotEqual(_sha256(undo(current, delta[:index] + delta[index + 1:])), BEFORE_W13_STATE_SHA256)
                # Duplicate edit in the source, and the same edit declared twice: both refused at that edit.
                for text, steps in ((current + pair[0], delta), (current, delta + (pair,))):
                    with self.assertRaises(AssertionError) as caught:
                        undo(text, steps)
                    self.assertIn(repr(pair[0][:60]), str(caught.exception))

    def test_w05_state_delta_refuses_missing_and_duplicate_edits(self):
        current = _wave2_state()
        self.assertEqual(_sha256(undo(current, GEN3_W05_STATE_DELTA)), BEFORE_W05_STATE_SHA256)   # unmutated
        delta = GEN3_W05_STATE_DELTA
        for index, pair in enumerate(delta):
            with self.subTest(pair=index):
                self.assertEqual(current.count(pair[0]), 1)
                # Missing edit: a source that lacks this declared edit is refused at that edit.
                with self.assertRaises(AssertionError) as caught:
                    undo(undo(current, (pair,)), delta)
                self.assertIn(repr(pair[0][:60]), str(caught.exception))
                # Incomplete declaration: leaving this edit undeclared does not reach K's identity.
                self.assertNotEqual(_sha256(undo(current, delta[:index] + delta[index + 1:])), BEFORE_W05_STATE_SHA256)
                # Duplicate edit in the source, and the same edit declared twice: both refused at that edit.
                for text, steps in ((current + pair[0], delta), (current, delta + (pair,))):
                    with self.assertRaises(AssertionError) as caught:
                        undo(text, steps)
                    self.assertIn(repr(pair[0][:60]), str(caught.exception))

    def test_current_state_has_the_accepted_w13_layout(self):
        # Independent of the text restoration: residual_tie_draws stays at 82, right after W03b's random_power_draws (81),
        # and empty_state allocates it as a [b,8] int32 zero array; W05's multihit_draws is the live last leaf (83), a
        # [b,2,20] int32 zero array; BattleState has 84 fields.
        text = _wave2_state()
        self.assertEqual(_w13_layout(text), ([GEN3_W03B_STATE_FIELD, GEN3_W13_STATE_FIELD, GEN3_W05_STATE_FIELD],
                                             GEN3_W13_STATE_INITIALISER))
        self.assertEqual(_w05_layout(text), (84, [GEN3_W03B_STATE_FIELD, GEN3_W13_STATE_FIELD, GEN3_W05_STATE_FIELD],
                                             GEN3_W05_STATE_INITIALISER))
        # K's exact layout, after W05's reversal: residual_tie_draws is the last leaf (82) and there is no multihit leaf.
        k_text = undo(text, GEN3_W05_STATE_DELTA)
        self.assertEqual(_w13_layout(k_text), ([GEN3_W03B_STATE_FIELD, GEN3_W13_STATE_FIELD], GEN3_W13_STATE_INITIALISER))
        self.assertEqual(_w05_layout(k_text), (83, [GEN3_W03B_STATE_FIELD, GEN3_W13_STATE_FIELD], None))

    def test_w13_initialiser_executes_as_declared(self):
        # The initialiser itself, executed (not its text): a [B,8] int32 array of zeros for any batch size.
        import importlib.util
        if not importlib.util.find_spec('jax'):
            self.skipTest('requires JAX')
        import numpy as np
        from gpu_engine.state import BattleState, empty_state
        self.assertEqual(BattleState._fields[81:83], (GEN3_W03B_STATE_FIELD, GEN3_W13_STATE_FIELD))
        self.assertEqual(BattleState._fields[83:], (GEN3_W05_STATE_FIELD, *GEN3_W08_STATE_FIELDS, GEN3_W12_STATE_FIELD,
                                                    GEN3_W16_STATE_FIELD, *GEN3_W06_STATE_FIELDS, *GEN3_W19_STATE_FIELDS,
                                                    *GEN3_WAVE7_STATE_FIELDS, *GEN3_W17_STATE_FIELDS,
                                                    *GEN3_W21_STATE_FIELDS, 'crit_third_draws', 'last_item',
                                                    'mimic_restore', 'pp_ups', 'last_used_move', 'last_used_type',
                                                    'conversion_type_draws', 'bounce_accuracy_draws',
                                                    'last_attacked_move', 'last_attacker', 'prev_attacked_move',
                                                    'prev_attacker', 'caller_pick_draws', 'metronome_draws'))
        for batch in (1, 3):
            with self.subTest(batch=batch):
                value = np.asarray(empty_state(batch).residual_tie_draws)
                self.assertEqual(value.shape, (batch, 8))
                self.assertEqual(value.dtype, np.int32)
                self.assertFalse(value.any())

    def test_w05_initialiser_executes_as_declared(self):
        # W05's initialiser itself, executed: live position 83 (of 127 since W25), a [B,2,20] int32 array of zeros for any batch size.
        import importlib.util
        if not importlib.util.find_spec('jax'):
            self.skipTest('requires JAX')
        import numpy as np
        from gpu_engine.state import BattleState, empty_state
        self.assertEqual(len(BattleState._fields), 127)
        self.assertEqual(BattleState._fields.index(GEN3_W05_STATE_FIELD), 83)
        for batch in (1, 3):
            with self.subTest(batch=batch):
                value = np.asarray(empty_state(batch).multihit_draws)
                self.assertEqual(value.shape, (batch, 2, 20))
                self.assertEqual(value.dtype, np.int32)
                self.assertFalse(value.any())

    def test_w13_state_mutants_are_caught_by_the_declaration_and_the_layout(self):
        # On K's exact state.py (W05's reversal of the current source), with K's own chain.
        current = undo(_wave2_state(), GEN3_W05_STATE_DELTA)
        self.assertEqual(_sha256(current), BEFORE_W05_STATE_SHA256)
        accepted = _w13_layout(current)
        # The unmutated restoration through the very path each mutant takes (outside assertRaises).
        self.assertEqual(_sha256(_undo_k_state(current)), PREVIOUS_STATE_SHA256)
        for name, (good, bad) in GEN3_W13_STATE_MUTANTS.items():
            with self.subTest(mutant=name):
                self.assertEqual(current.count(good), 1)
                self.assertNotEqual(bad, good)
                changed = current.replace(good, bad)
                self.assertNotEqual(changed, current)
                # The W13 reversal itself refuses (or misses its identity); the whole chain then cannot reach the pin.
                with self.assertRaises(AssertionError):
                    self.assertEqual(_sha256(undo(changed, GEN3_W13_STATE_DELTA)), BEFORE_W13_STATE_SHA256)
                with self.assertRaises(AssertionError):
                    self.assertEqual(_sha256(_undo_k_state(changed)), PREVIOUS_STATE_SHA256)
                self.assertNotEqual(_w13_layout(changed), accepted)

    def test_w05_state_mutants_are_caught_by_the_declaration_and_the_layout(self):
        current = _wave2_state()
        accepted = _w05_layout(current)
        # The unmutated restoration through the very path each mutant takes (outside assertRaises).
        self.assertEqual(_sha256(undo(current, GEN3_W05_STATE_DELTA)), BEFORE_W05_STATE_SHA256)
        self.assertEqual(_sha256(_undo_state(current)), PREVIOUS_STATE_SHA256)
        for name, (good, bad) in GEN3_W05_STATE_MUTANTS.items():
            with self.subTest(mutant=name):
                self.assertEqual(current.count(good), 1)
                self.assertNotEqual(bad, good)
                changed = current.replace(good, bad)
                self.assertNotEqual(changed, current)
                # The W05 reversal itself refuses (or misses K's identity); the whole chain then cannot reach the pin.
                with self.assertRaises(AssertionError):
                    self.assertEqual(_sha256(undo(changed, GEN3_W05_STATE_DELTA)), BEFORE_W05_STATE_SHA256)
                with self.assertRaises(AssertionError):
                    self.assertEqual(_sha256(_undo_state(changed)), PREVIOUS_STATE_SHA256)
                self.assertNotEqual(_w05_layout(changed), accepted)

    def test_current_state_has_the_accepted_w04_layout(self):
        # W03b appends random_power_draws after the four W04 counters, zero-initialised by the same `side` allocator.
        text = _wave2_state()
        fields, side, initial = _w04_layout(text)
        # Fixed positions (state.BattleState AnnAssign order): attract_source 76, the four W04 counters 77-80, W03b's
        # random_power_draws 81; then exactly the later suffix the integrations appended: residual_tie_draws (W13, wave 1)
        # 82 and multihit_draws (W05, wave 2) 83. (Layout only; the W13 and W05 state.py edits are declared separately in
        # GEN3_W13_STATE_DELTA and GEN3_W05_STATE_DELTA.)
        self.assertEqual(fields[76:82], ['attract_source', *GEN3_W04_STATE_FIELDS, GEN3_W03B_STATE_FIELD])
        self.assertEqual(fields[82:83], ['residual_tie_draws'])
        self.assertEqual(fields[83:], ['multihit_draws'])
        # K's exact layout (W05 reversed): the suffix after 81 is residual_tie_draws alone.
        self.assertEqual(_w04_layout(undo(text, GEN3_W05_STATE_DELTA))[0][82:], ['residual_tie_draws'])
        self.assertEqual(side, 'lambda: jnp.zeros((b, 2), dtype=jnp.int32)')
        self.assertEqual(initial, {name: 'side()' for name in GEN3_W04_STATE_FIELDS})
        call = next(s.value for s in next(n for n in ast.parse(text).body if isinstance(n, ast.FunctionDef)
                                          and n.name == 'empty_state').body if isinstance(s, ast.Return))
        self.assertEqual({k.arg: ast.unparse(k.value) for k in call.keywords if k.arg == GEN3_W03B_STATE_FIELD},
                         {GEN3_W03B_STATE_FIELD: 'side()'})

    def test_w04_state_mutants_are_caught_by_the_declaration_and_the_layout(self):
        current = _wave2_state()
        accepted = _w04_layout(current)
        # The unmutated restoration through the very path each mutant takes (outside assertRaises).
        self.assertEqual(_sha256(_undo_state(current)), PREVIOUS_STATE_SHA256)
        for name, (good, bad) in GEN3_W04_STATE_MUTANTS.items():
            with self.subTest(mutant=name):
                self.assertEqual(current.count(good), 1)
                self.assertNotEqual(bad, good)
                changed = current.replace(good, bad)
                self.assertNotEqual(changed, current)
                with self.assertRaises(AssertionError):
                    self.assertEqual(_sha256(_undo_state(changed)), PREVIOUS_STATE_SHA256)
                self.assertNotEqual(_w04_layout(changed), accepted)

    def test_mutants_of_the_declared_statements_are_caught_by_the_declaration(self):
        # The later, separately declared wave-1 W15 and W13, Gen 3 W03b through W01, Part-3 and stored-speed deltas are
        # undone first, latest first (declared once in runswitch_speed_transition_delta).
        current = undo_stored_speeds(before_w21_transition())
        # The unmutated restoration through the very path each mutant takes (outside assertRaises).
        self.assertEqual(_sha256(undo(current, TRANSITION_DELTA)), PREVIOUS_TRANSITION_SHA256)
        for name, (good, bad) in MUTANTS.items():
            with self.subTest(mutant=name):
                self.assertEqual(current.count(good), 1)
                self.assertNotEqual(bad, good)
                with self.assertRaises(AssertionError):
                    self.assertEqual(_sha256(undo(current.replace(good, bad), TRANSITION_DELTA)), PREVIOUS_TRANSITION_SHA256)

    def test_the_w05_delta_then_the_anchor_amendment_are_undone_first_on_the_way_to_the_request_law(self):
        # Wave 3's delta (W12, then W08) is the latest and the head of GEN3_TRANSITION_DELTA; its reversal gives main's W20
        # source (BEFORE_WAVE3_TRANSITION_SHA256), which the rest of this control runs on. W20's is next, giving the Rage /
        # Leppa batch's exact source (BEFORE_W20_TRANSITION_SHA256), then that batch's, giving W05's
        # (BEFORE_RAGE_LEPPA_TRANSITION_SHA256), then W05's, giving K's (BEFORE_W05_TRANSITION_SHA256). The integration's
        # position-zero anchor amendment is then the head of K's chain: undoing it next gives the W15 merge's bytes (the
        # explicit intermediate), and the chain cannot reach its own previous certification without either.
        live = before_w21_transition()   # Gen 3 batch W21 is undone before all of them
        w05 = GEN3_W05_TRANSITION_DELTA
        anchor = GEN3_INT1_RESIDUAL_ANCHOR_TRANSITION_DELTA
        w20 = GEN3_W20_TRANSITION_DELTA
        rage_leppa = GEN3_RAGE_LEPPA_TRANSITION_DELTA
        self.assertEqual(GEN3_TRANSITION_DELTA,
                         GEN3_W17_TRANSITION_DELTA + GEN3_WAVE7_TRANSITION_DELTA + GEN3_WAVE6_TRANSITION_DELTA
                         + GEN3_WAVE5_TRANSITION_DELTA + GEN3_WAVE4_TRANSITION_DELTA + GEN3_W3_TRANSITION_DELTA
                         + w20 + rage_leppa + w05 + GEN3_K_TRANSITION_DELTA)
        wave7 = undo_stored_speeds(live, GEN3_W17_TRANSITION_DELTA)
        self.assertEqual(_sha256(wave7), BEFORE_W17_TRANSITION_SHA256)
        wave6 = undo_stored_speeds(wave7, GEN3_WAVE7_TRANSITION_DELTA)
        self.assertEqual(_sha256(wave6), BEFORE_WAVE7_TRANSITION_SHA256)
        wave5 = undo_stored_speeds(wave6, GEN3_WAVE6_TRANSITION_DELTA)
        self.assertEqual(_sha256(wave5), BEFORE_WAVE6_TRANSITION_SHA256)
        wave4 = undo_stored_speeds(wave5, GEN3_WAVE5_TRANSITION_DELTA)
        self.assertEqual(_sha256(wave4), BEFORE_WAVE5_TRANSITION_SHA256)
        wave3 = undo_stored_speeds(wave4, GEN3_WAVE4_TRANSITION_DELTA)
        self.assertEqual(_sha256(wave3), BEFORE_WAVE4_TRANSITION_SHA256)
        text = undo_stored_speeds(wave3, GEN3_W3_TRANSITION_DELTA)
        self.assertEqual(_sha256(text), BEFORE_WAVE3_TRANSITION_SHA256)
        self.assertNotEqual(_sha256(text), BEFORE_W05_TRANSITION_SHA256)
        rage_leppa_text = undo(text, w20)
        self.assertEqual(_sha256(rage_leppa_text), BEFORE_W20_TRANSITION_SHA256)
        w05_text = undo(rage_leppa_text, rage_leppa)
        self.assertEqual(_sha256(w05_text), BEFORE_RAGE_LEPPA_TRANSITION_SHA256)
        k = undo(w05_text, w05)
        self.assertEqual(_sha256(k), BEFORE_W05_TRANSITION_SHA256)
        self.assertEqual(GEN3_K_TRANSITION_DELTA[:len(anchor)], anchor)
        self.assertEqual(_sha256(undo(k, anchor)), AFTER_W15_TRANSITION_SHA256)
        # Unmutated control through the full chain (outside assertRaises).
        self.assertEqual(_sha256(undo(undo_stored_speeds(live), TRANSITION_DELTA)), PREVIOUS_TRANSITION_SHA256)
        rest = GEN3_K_TRANSITION_DELTA[len(anchor):] + PART3_TRANSITION_DELTA + SPEED_DELTA
        self.assertEqual(undo_stored_speeds(undo(k, anchor), rest), undo_stored_speeds(live))
        # Omitting the W20, Rage / Leppa and W05 declarations: K's chain is refused on main's source (W05 extended lines K's
        # chain declares).
        with self.assertRaises(AssertionError):
            undo_stored_speeds(text, GEN3_K_TRANSITION_DELTA + PART3_TRANSITION_DELTA + SPEED_DELTA)
        # Omitting the anchor declaration (on K's bytes) leaves its lines in place: the request-law identity is missed.
        self.assertNotEqual(_sha256(undo(undo_stored_speeds(k, rest), TRANSITION_DELTA)), PREVIOUS_TRANSITION_SHA256)
        # Each anchor mutant is refused on the way to the request law's previous certification.
        for name, (good, bad) in GEN3_INT1_ANCHOR_MUTANTS.items():
            with self.subTest(mutant=name):
                self.assertEqual(text.count(good), 1)
                self.assertNotEqual(bad, good)
                with self.assertRaises(AssertionError):
                    self.assertEqual(_sha256(undo(undo_stored_speeds(text.replace(good, bad), BEFORE_WAVE3_CHAIN),
                                                  TRANSITION_DELTA)), PREVIOUS_TRANSITION_SHA256)


class MutantBehaviourTests(unittest.TestCase):
    """Each mutant, executed, changes the step on a boundary the suspension tests use (so behaviour catches it too)."""

    def test_each_mutant_changes_the_step(self):
        import importlib.util
        if not importlib.util.find_spec('jax'):
            self.skipTest('requires JAX')
        import jax
        import numpy as np
        from tests.test_gpu_engine_request_law_suspension import SuspendedBoundaryRegression, _Refused
        source = (ROOT / 'gpu_engine/transition.py').read_text()
        suspended_case = SuspendedBoundaryRegression('test_the_step_reads_only_the_forced_side')
        suspended_case.setUpClass()
        boundary, forced, suspended = suspended_case.suspended()
        refused = _Refused.refused_state(suspended_case)        # the same injected state, on the set-up engine
        actions = np.zeros((1, 2), np.int32)
        actions[0, forced] = 5
        probe = actions.copy()
        probe[0, suspended] = 99
        queued = int(np.asarray(boundary.queued_switch_target)[0, suspended])
        for name, (good, bad) in MUTANTS.items():
            with self.subTest(mutant=name):
                mutant = _load_transition(source.replace(good, bad))
                jitted = jax.jit(lambda s, a, mutant=mutant: mutant.step(s, a, suspended_case.table))
                step = lambda s, a: jitted(s, np.asarray(a, np.int32))
                after = step(boundary, actions).state
                caught = (bool(np.asarray(step(boundary, probe).invalid_actions)[0])          # reads the suspended seat
                          or not bool(np.asarray(step(refused, [[0, 0]]).invalid_actions)[0])   # runs a refused boundary
                          or int(np.asarray(after.active)[0, suspended]) != queued)            # loses the queued switch
                self.assertTrue(caught, name)
        # The unmutated step passes all three.
        self.assertFalse(bool(np.asarray(suspended_case.step(boundary, probe).invalid_actions)[0]))
        self.assertTrue(bool(np.asarray(suspended_case.step(refused, [[0, 0]]).invalid_actions)[0]))
        self.assertEqual(int(np.asarray(suspended_case.step(boundary, actions).state.active)[0, suspended]), queued)


def _load_transition(text):
    """A module object executing `text` as gpu_engine.transition (its relative imports resolve in the package)."""
    import importlib.util
    import types
    import gpu_engine
    module = types.ModuleType('gpu_engine._transition_mutant')
    module.__package__ = 'gpu_engine'
    module.__file__ = str(Path(gpu_engine.__file__).parent / 'transition.py')
    exec(compile(text, module.__file__, 'exec'), module.__dict__)
    return module


if __name__ == '__main__':
    unittest.main()
