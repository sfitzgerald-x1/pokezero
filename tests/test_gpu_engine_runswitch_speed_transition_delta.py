"""The reviewed delta of transition.py from its previous certification (23dc6d8d) to runSwitch's stored speeds.

runSwitch's speedSort reads each active's STORED speed (every active's at the request's commit, an entrant's own when
its runSwitch is queued, after its hazards and weather), instead of recomputing speeds on the installed state; the
White Herb docstring describes the engine revision's switch-in timing. This test declares that change exactly:
undoing the declared edits on the current source must give the previously certified text, byte for byte. Any other
edit, or any edit inside the declared statements, fails here. Mutants of the declared statements are shown to be
caught by the declaration; tests/test_gpu_engine_runswitch_stored_speed.py catches them by behaviour.

Later reviewed transition.py batches are declared here too, each as its own named delta and undone latest first before
the Part-3 and stored-speed deltas: the wave-1 integration's position-zero accounting anchor amendment
(GEN3_INT1_RESIDUAL_ANCHOR_TRANSITION_DELTA, made after the W15 merge; its reversal must give the W15 merge's bytes,
AFTER_W15_TRANSITION_SHA256), the wave-1 integration's W15 merge (GEN3_W15_TRANSITION_DELTA) and W13 merge
(GEN3_W13_TRANSITION_DELTA), each the exact first-parent diff of its merge commit, then Gen 3 W03b
(GEN3_W03B_TRANSITION_DELTA), Gen 3 W04 (GEN3_W04_TRANSITION_DELTA), Gen 3 W03 (GEN3_W03_TRANSITION_DELTA),
Gen 3 W02 (GEN3_W02_TRANSITION_DELTA), then Gen 3 W01 as amended (GEN3_W01_TRANSITION_DELTA). After undoing W15 and
after undoing W13 the text must equal the actual intermediate source byte for byte (by sha256). The historical anchor
below is unchanged.

Gen 3 wave 2 (the W05 multi-hit refit on K a99c37495e; VERDICT-W05-DESIGN section 3, run-switch delta controls): W05's
transition.py edits are declared as their own reversible delta, GEN3_W05_TRANSITION_DELTA, undone right before K's
chain. Its reversal must give K's exact transition.py (BEFORE_W05_TRANSITION_SHA256, K's reviewed
literal restated); K's whole chain (GEN3_K_TRANSITION_DELTA, exactly as K declared it) and every earlier byte / digest
guard then run unchanged on that text. K's identity stays as BEFORE_W05_TRANSITION_SHA256.

Two later batches are stacked on W05. GEN3_W20_TRANSITION_DELTA (Gen 3 W20, I3, provisional) is undone before the Rage /
Leppa batch's, and its reversal must give that batch's exact transition.py (BEFORE_W20_TRANSITION_SHA256).
GEN3_RAGE_LEPPA_TRANSITION_DELTA is undone next, and its reversal must give W05's exact transition.py
(BEFORE_RAGE_LEPPA_TRANSITION_SHA256).

Gen 3 wave 3 (W12 and W08) is stacked on those (main 80391ef01): GEN3_W12_TRANSITION_DELTA then GEN3_W08_TRANSITION_DELTA
are the head of GEN3_TRANSITION_DELTA, undone FIRST. Their reversal must give main's source byte for byte
(BEFORE_WAVE3_TRANSITION_SHA256); every earlier control then runs unchanged on that text. Their long insertions are declared
as bounded regions, so the bytes inside them are bound by the live identity CURRENT_TRANSITION_SHA256, which the wave-3 pin
step has yet to measure.
"""
from __future__ import annotations

import ast
import hashlib
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]
PREVIOUS_TRANSITION_SHA256 = 'fc175ee0cc49e82cc3fa957773b0209b0ec7ff07e15c4c87e61a04896a780732'  # sha256 of transition.py before stored speeds
# The wave-1 integration's transition.py identities (sha256 of the git blobs), one per reversal of a declared delta.
# CURRENT_TRANSITION_SHA256 is the amended source's identity (after the position-zero anchor amendment). It is not
# computed here: a measured value must fill it, and test_current_source_is_the_measured_amended_source FAILS until then.
# K's literal ec4b6d7805157d6b1484088c0cc76f7a68c61d3bab7e5e1a26625b072b171090 is kept, unchanged, as
# BEFORE_W05_TRANSITION_SHA256: GEN3_W05_TRANSITION_DELTA's reversal must still reach it. W05's literal is kept, unchanged, as
# BEFORE_RAGE_LEPPA_TRANSITION_SHA256 (GEN3_RAGE_LEPPA_TRANSITION_DELTA's reversal), the Rage / Leppa batch's as
# BEFORE_W20_TRANSITION_SHA256 (GEN3_W20_TRANSITION_DELTA's reversal), and W20's as BEFORE_WAVE3_TRANSITION_SHA256, which the
# wave-3 (W12, then W08) reversal must reach.
# W17 reverses to the Wave 7 source merged in PR #2160.
# CURRENT_TRANSITION_SHA256 is UNMEASURED (None): the wave-7 pin step must fill it with the measured
# sha256(gpu_engine/transition.py) (Bide's self-targeted accuracy check changed transition.py after the last measurement);
# test_current_source_is_the_measured_amended_source FAILS until then.
CURRENT_TRANSITION_SHA256 = 'b41d2344ea39a5b97ab49d458f5481efe3c684a44a0bf308f36e131ef287709c'
BEFORE_W17_TRANSITION_SHA256 = 'c397e7ad13798f9d82855b93265a120fb39d7b23fe674d6e2c5598e80caf9dd1'  # Wave 7 merged by PR #2160
BEFORE_WAVE7_TRANSITION_SHA256 = 'd2a6c6bb4413dd63bacc118ad638ac71d2ec4f5759f9924d3fef00fc55f13627'  # Wave 6 (W07+W19+W23) merged by PR #2159 (main db2c11c0ec)
BEFORE_WAVE6_TRANSITION_SHA256 = '0147e7d9bf133ef535957b9d879be49aa7dab6fa31b0f818758532fd2a13552c'  # Wave 5 (W06 M03) merged by PR #2158 (main 7a7a0a8821)
BEFORE_WAVE5_TRANSITION_SHA256 = '62cea4ae5167fb105a5a23d69b913def3ce53627f9fe4a0723cb654fcde6addc'  # Wave 4 (W09+W14+W16) on origin/main 3de31269dc
BEFORE_WAVE4_TRANSITION_SHA256 = '80348e1343ef22ebfdc197bf274027686626818e524529506b527dc925591d9b'  # Wave 3 (W08 + W12) on origin/main 08140498e
BEFORE_WAVE3_TRANSITION_SHA256 = '166c249af67ef35dd702f48dfc50ac7b44085f1b1a5d3a0e757047c4c0a26506'  # W20 on the Rage / Leppa batch (main 80391ef01)
BEFORE_W20_TRANSITION_SHA256 = 'a01d4a18ab0eddd8626203c8d0b31af959b54c659f21b884aab3595389ca8300'  # the Rage / Leppa batch on W05
BEFORE_RAGE_LEPPA_TRANSITION_SHA256 = 'a600a7c00cfef38b1b07f3e803a461c1b3bbaed84763acdd7b2207f983083b9d'  # W05 merged on K
AFTER_W15_TRANSITION_SHA256 = '31205f39448b62fcc88d341fab4148ff8324eed71f5d4c53f5cc1542f6ad9a62'  # after the W15 merge 4bda9fbbb7 (the anchor amendment's predecessor)
BEFORE_W15_TRANSITION_SHA256 = 'bfa56679c7d6bea8f1ccbdf2e54beb9ed2e51e02e42d13ab728e135efa7eeb2c'  # W15 merge's first parent = W13 merge 2effffe5cd
BEFORE_W13_TRANSITION_SHA256 = 'c24e7b7aa2c7411082aa3157147ee7664a58d4510d1723d713f4ffb21426f8cd'  # W13 merge's first parent a9d9c3e766 (W03b-amended base)
# K a99c37495e's transition.py (the wave-1 closure after the anchor amendment): W05's predecessor.
BEFORE_W05_TRANSITION_SHA256 = 'ec4b6d7805157d6b1484088c0cc76f7a68c61d3bab7e5e1a26625b072b171090'

# (current text, previous text): every edit, in file order (each with one line of leading context).
SPEED_DELTA = (
    # Inherited from main (ef0a3c486): Pursuit target_hp argument on device_public.move.
    ('                device_public.move(_device_public,work,side,moves[:,side],used,pp_use=True,from_tag=True,\n'
     '                    target_hp=_active(_device_pursuit_before.hp,_device_pursuit_before,1-side))\n',
     '                device_public.move(_device_public,work,side,moves[:,side],used,pp_use=True,from_tag=True)\n'),
    ('def _white_herb(state,table,side,eligible,*,_device_public=None):\n    """Fidelity WH: one White Herb trigger on `side`\'s active (items.white_herb; data/items.ts whiteherb, Gen 3 = base).\n\n',
     'def _white_herb(state,table,side,eligible,*,_device_public=None):\n    """Fidelity WH: one White Herb trigger on `side`\'s active (items.white_herb; data/items.ts:7653-7707, Gen 3 = base).\n\n'),
    ('\n    Showdown 24c80eef\'s Gen 3 triggers, each calling the item\'s onStart on its holder:\n    - onAnyAfterMove: runMove\'s runEvent(\'AfterMove\') after every move that passed BeforeMove and PP (caller_acts; a\n      miss, a failure or a charge turn included), for BOTH actives, before that runMove\'s faintMessages: a holder KO\'d\n      by Destiny Bond still uses it first, one already at 0 HP cannot (useItem). Gen 3 Pursuit on a switch runs\n      useMove, not runMove: no AfterMove there.\n    - onAnySwitchIn: Gen 4\'s override (inherited by Gen 3) removes the base priority -2, so at 24c80eef it runs at\n      priority 0 inside the batched runSwitch\'s field SwitchIn event (sim/battle-actions.ts runSwitch), after the\n      priority-2 Intimidate and priority-1 Trace handlers, on BOTH actives (_run_switch_phase): an entrant\'s\n      Intimidate drop on a White Herb holder is restored at that same switch-in.\n    - onResidual, order 29.\n    (Showdown f76228a1 ran the entrant\'s SwitchIn before its Ability Start, so an Intimidate drop waited for the next\n    AfterMove, SwitchIn or residual; that timing is not this engine\'s.)\n    Returns (state, used)."""\n',
     '\n    Showdown f76228a1\'s Gen 3 triggers, each calling the item\'s onStart on its holder:\n    - onAnyAfterMove: runMove\'s runEvent(\'AfterMove\') (sim/battle-actions.ts:311-312) after every move that passed\n      BeforeMove and PP (caller_acts; a miss, a failure or a charge turn included), for BOTH actives, before that\n      runMove\'s faintMessages (347): a holder KO\'d by Destiny Bond still uses it first, one already at 0 HP cannot\n      (useItem, sim/pokemon.ts:1812). Gen 3 Pursuit on a switch runs useMove, not runMove (data/mods/gen4/moves.ts:\n      1053-1080): no AfterMove there.\n    - onAnySwitchIn (priority -2): each entrant\'s runSwitch (data/mods/gen4/scripts.ts:18-52, inherited by Gen 3) runs\n      runEvent(\'SwitchIn\') after hazards and BEFORE its Ability Start, then the entrant\'s item Start: an entrant\'s\n      Intimidate drop on the other active is NOT restored at that switch-in (Gen 5+ runs Intimidate\'s onStart inside\n      the SwitchIn field event, so there it is); it waits for the next AfterMove, SwitchIn or residual.\n    - onResidual, order 29: needed in Gen 3 because of that Intimidate timing (a turn whose only drop is an\n      Intimidate switch-in and in which no move reaches AfterMove ends with it restored here).\n    Returns (state, used)."""\n'),
    ('\ndef _run_switch_phase(state,table,entering,*,active_battle,startup=False,include_weather=False,tie_coin=0,speed=None,\n                      _public_trace=None,_lifecycle=False,_device_public=None):\n',
     '\ndef _run_switch_phase(state,table,entering,*,active_battle,startup=False,include_weather=False,tie_coin=0,\n                      _public_trace=None,_lifecycle=False,_device_public=None):\n'),
    ('      - Update: post-Trace status-curing abilities and Own Tempo.\n\n    `speed` is each active\'s STORED speed (sim/pokemon.ts updateSpeed): refreshed for all actives when the\n    request\'s choices are committed (sim/battle.ts commitChoices) and for an entrant when its runSwitch is\n    inserted (sim/battle-queue.ts insertChoice, after its EntryHazard and AfterEntryHazard), never by a later\n    entrant\'s weather. None: the installed state\'s speeds (turn 0, where both leads insert before any weather).\n    """\n',
     '      - Update: post-Trace status-curing abilities and Own Tempo.\n    """\n'),
    ('    rows = jnp.arange(state.hp.shape[0])\n    if speed is None:speed = _speeds(state,table)\n    first = jnp.where(speed[:,0] != speed[:,1],speed[:,1] > speed[:,0],tie_coin == 1).astype(jnp.int32)\n',
     '    rows = jnp.arange(state.hp.shape[0])\n    speed = _speeds(state,table)\n    first = jnp.where(speed[:,0] != speed[:,1],speed[:,1] > speed[:,0],tie_coin == 1).astype(jnp.int32)\n'),
    ("    run_switch_ready = state.queued_run_switch & (live & replacement)[:,None]\n    # Each active's stored speed for runSwitch's speedSort: every active's at commitChoices (the frozen action\n    # speeds above), then an entrant's own when its runSwitch is inserted, after its hazards and weather.\n    stored_speed = speed\n    for order in range(2):\n",
     '    run_switch_ready = state.queued_run_switch & (live & replacement)[:,None]\n    for order in range(2):\n'),
    ("                device_public.entry_weather(_device_public,_device_weather_before,work,side,table.entry,survived)\n            stored_speed = stored_speed.at[rows,side].set(jnp.where(survived,_speeds(work,table)[rows,side],stored_speed[rows,side]))\n            # Forecast: this switchIn's own Forecast AfterEntryHazard, a weather its AfterEntryHazard set,\n",
     "                device_public.entry_weather(_device_public,_device_weather_before,work,side,table.entry,survived)\n            # Forecast: this switchIn's own Forecast AfterEntryHazard, a weather its AfterEntryHazard set,\n"),
    ('            work,_public_trace = _run_switch_phase(work,table,ord_entering,active_battle=ord_survived,\n                startup=False,include_weather=False,tie_coin=ord_coin,speed=stored_speed,\n                _public_trace=_public_trace,_lifecycle=_lifecycle_trace,_device_public=_device_public)\n',
     '            work,_public_trace = _run_switch_phase(work,table,ord_entering,active_battle=ord_survived,\n                startup=False,include_weather=False,tie_coin=ord_coin,\n                _public_trace=_public_trace,_lifecycle=_lifecycle_trace,_device_public=_device_public)\n'),
    ('        work,_public_trace = _run_switch_phase(work,table,batch_entering,active_battle=run_now,\n            startup=False,include_weather=False,tie_coin=entry_coin,speed=stored_speed,\n            _public_trace=_public_trace,_lifecycle=_lifecycle_trace,_device_public=_device_public)\n',
     '        work,_public_trace = _run_switch_phase(work,table,batch_entering,active_battle=run_now,\n            startup=False,include_weather=False,tie_coin=entry_coin,\n            _public_trace=_public_trace,_lifecycle=_lifecycle_trace,_device_public=_device_public)\n'),
)

MUTANTS = {
    'batch recomputes': ('tie_coin=entry_coin,speed=stored_speed,', 'tie_coin=entry_coin,'),
    'ordinary recomputes': ('tie_coin=ord_coin,speed=stored_speed,', 'tie_coin=ord_coin,'),
    'captured on every switch': ('jnp.where(survived,_speeds(work,table)[rows,side]', 'jnp.where(do_switch,_speeds(work,table)[rows,side]'),
    'seeded from the installed state': ('    stored_speed = speed\n', '    stored_speed = _speeds(work,table)\n'),
}


# (current text, previous text): every reviewed Part-3 mechanics-pin edit on transition.py (eae8a9b08), in file order,
# declared once here and undone before SPEED_DELTA in both transition text-restore proofs.
PART3_TRANSITION_DELTA = (
    ('from .state import FLINCH, FOCUS_PUNCH, FOCUS_LOST, BattleState, bench_indices, empty_state, forced_seats, legal_actions, usable_moves\n'
     'from .state import DESTINY_BOND, ATTRACT, TRUANT\n',
     'from .state import FLINCH, FOCUS_PUNCH, FOCUS_LOST, BattleState, bench_indices, empty_state, forced_seats, legal_actions, usable_moves\n'
     'from .state import DESTINY_BOND, ATTRACT\n'),
    ('def _lum_update(state,table,eligible,_status_trace=None,*,_device_public=None,_infatuation_update=True,_source_update=None):\n',
     'def _lum_update(state,table,eligible,_status_trace=None,*,_device_public=None,_infatuation_update=True):\n'),
    ('    if table.infatuation is not None and _infatuation_update:\n'
     '        state=infatuation.update(state,table.infatuation,eligible=eligible,source_update=_source_update,_device_public=_device_public)\n',
     '    if table.infatuation is not None and _infatuation_update:\n'
     '        state=infatuation.update(state,table.infatuation,eligible=eligible,_device_public=_device_public)\n'),
    ("    # Infatuation sources (state.attract_source): which simulator Updates actually run decides when a departed source's\n"
     "    # relation ends (infatuation.update): an ordinary turn's beforeTurn action ends with an Update; a replacement step\n"
     "    # has none before its runSwitch. The step never rebinds a source; a saved or reconstructed root binds or refuses first.\n"
     "    _turn_start_update = live & ~replacement\n"
     "    if _lifecycle_trace:work,_public_trace=_lum_update(work,table,live,_public_trace,_device_public=_device_public,\n"
     "        _source_update=_turn_start_update)\n"
     "    else:work = _lum_update(work,table,live,_device_public=_device_public,_source_update=_turn_start_update)\n",
     "    if _lifecycle_trace:work,_public_trace=_lum_update(work,table,live,_public_trace,_device_public=_device_public)\n"
     "    else:work = _lum_update(work,table,live,_device_public=_device_public)\n"),
    ("            if table.entry is not None and table.entry.truant is not None:\n"
     "                # Showdown 24c80eef data/mods/gen3/moves.ts:491: Pursuit checks source.volatiles['truant'].\n"
     "                initial_loaf = (table.entry.truant[_active(state.ability,state,side)]\n"
     "                    & ((_active(state.volatile,state,side) & jnp.uint32(TRUANT)) != 0))\n",
     "            if table.entry is not None and table.entry.truant is not None:\n"
     "                initial_loaf = (table.entry.truant[_active(state.ability,state,side)]\n"
     "                    & _active(state.truant_loaf,state,side))\n"),
    ("        # Showdown 24c80eef sim/battle-actions.ts:69,116 & sim/battle.ts:2646 (commit 437926906):\n"
     "        # runPursuitActivation calls resolveFaints({checkWin: false}) in Gen <= 4 and suppresses\n"
     "        # checkWin even when Destiny Bond (or contact recoil) KOs the Pursuer's last Pokemon.\n"
     "        # The switching side's bench Pokemon still enters (EntryHazard + AfterEntryHazard) before\n"
     "        # runAction's resolveFaints({checkWinIfNoFaints: true, checkWin: true}) checks for a win.\n"
     "        pursuit_switch = ~replacement & pursuit_used[rows,1-side]\n"
     "        do_switch = wants_switch[rows,side] & (continues | pursuit_switch) & ~switch_faint\n",
     "        do_switch = wants_switch[rows,side] & continues & ~switch_faint\n"),
    ("            # Ordinary switch (order 103) inserts runSwitch (order 101) ahead of any second ordinary switch,\n"
     "            # so its runSwitch resolves immediately here — unless runAction's resolveFaints({checkWinIfNoFaints:\n"
     "            # true, checkWin: true}) (sim/battle.ts:2909) ends the battle right after switchIn (e.g. Pursuit +\n"
     "            # Destiny Bond KO'd the Pursuer's last Pokemon), in which case the queued runSwitch never runs.\n"
     "            post_switch_continues = jnp.all(jnp.any(work.hp > 0,axis=2),axis=1)\n"
     "            ord_survived = survived & ~replacement & post_switch_continues\n",
     "            # Ordinary switch (order 103) inserts runSwitch (order 101) ahead of any second ordinary switch,\n"
     "            # so its runSwitch resolves immediately here.\n"
     "            ord_survived = survived & ~replacement\n"),
    ("        else:\n"
     "            work=arrival.switch_in_status(work,side,eligible=do_switch & jnp.all(jnp.any(work.hp > 0,axis=2),axis=1))\n",
     "        else:\n"
     "            work=arrival.switch_in_status(work,side,eligible=do_switch)\n"),
    ("    post_switches_continues = jnp.all(jnp.any(work.hp > 0,axis=2),axis=1)\n"
     "    # The switch phase's Update runs after a runSwitch action. An entrant that faints to Spikes inside switchIn schedules\n"
     "    # none, and the replacement request (or the battle's end) returns before any Update (sim/battle-actions.ts:195-214;\n"
     "    # sim/battle.ts:2909-2911,2981-2990): a departed source's infatuation then survives to that boundary.\n"
     "    _switch_update = live & post_switches_continues & ~switch_faint\n"
     "    if _lifecycle_trace:work,_public_trace=_lum_update(work,table,live & post_switches_continues,_public_trace,\n"
     "        _device_public=_device_public,_source_update=_switch_update)\n"
     "    else:work = _lum_update(work,table,live & post_switches_continues,_device_public=_device_public,_source_update=_switch_update)\n",
     "    if _lifecycle_trace:work,_public_trace=_lum_update(work,table,live,_public_trace,_device_public=_device_public)\n"
     "    else:work = _lum_update(work,table,live,_device_public=_device_public)\n"),
    ("            & ~pursuit_used[rows,side] & ~displaced[rows,side] & (_active(work.hp, work, side) > 0))\n"
     "        # This actor's move action runs (a recharge or immobilised turn included) and ends with an Update; a cancelled,\n"
     "        # paused or displaced action runs none (the infatuation source test below).\n"
     "        _move_action_ran = eligible\n",
     "            & ~pursuit_used[rows,side] & ~displaced[rows,side] & (_active(work.hp, work, side) > 0))\n"),
    ("        if table.entry is not None and table.entry.truant is not None:\n"
     "            # Showdown 24c80eef data/mods/gen4/abilities.ts:570-575 (inherited by Gen 3): checks volatiles['truant'].\n"
     "            loafing=table.entry.truant[_active(work.ability,work,side)] & ((_active(work.volatile,work,side) & jnp.uint32(TRUANT)) != 0)\n",
     "        if table.entry is not None and table.entry.truant is not None:\n"
     "            loafing=table.entry.truant[_active(work.ability,work,side)] & _active(work.truant_loaf,work,side)\n"),
    ("            # Mental Herb, unlike a Lum consumed immediately by a status event.\n"
     "            work=infatuation.update(work,table.infatuation,eligible=live & move_context,source_update=_move_action_ran,\n"
     "                _device_public=_device_public)\n",
     "            # Mental Herb, unlike a Lum consumed immediately by a status event.\n"
     "            work=infatuation.update(work,table.infatuation,eligible=live & move_context,_device_public=_device_public)\n"),
    ("            moves_cancelled |= hazard_ko\n"
     "            # dragIn -> switchIn (sim/battle-actions.ts:226): a dragged-in entrant's Spikes KO returns before runSwitch,\n"
     "            # and the move action's closing Update does not run before the replacement request.\n"
     "            _drag_update = changed & ~hazard_ko\n"
     "            if _lifecycle_trace:work,_public_trace=_lum_update(work,table,changed,_public_trace,_device_public=_device_public,\n"
     "                _source_update=_drag_update)\n"
     "            else:work=_lum_update(work,table,changed,_device_public=_device_public,_source_update=_drag_update)\n",
     "            moves_cancelled |= hazard_ko\n"
     "            if _lifecycle_trace:work,_public_trace=_lum_update(work,table,changed,_public_trace,_device_public=_device_public)\n"
     "            else:work=_lum_update(work,table,changed,_device_public=_device_public)\n"),
    ("    # clearVolatile at the faint also ends Destiny Bond (design 2.4) and volatiles['truant'] (24c80eef).\n"
     "    work=work._replace(volatile=jnp.where(work.hp>0,work.volatile,\n"
     "        work.volatile & jnp.uint32(~(DESTINY_BOND|TRUANT)&0xffffffff)))\n",
     "    # clearVolatile at the faint also ends Destiny Bond (design 2.4).\n"
     "    work=work._replace(volatile=jnp.where(work.hp>0,work.volatile,work.volatile & jnp.uint32(~DESTINY_BOND&0xffffffff)))\n"),
    ("    if table.entry is not None and table.entry.truant is not None:\n"
     "        # Pinned Gen3 ability residual order27 (data/mods/gen3/abilities.ts:256-264 at 24c80eef).\n"
     "        # Flips pokemon.truantTurn (truant_loaf) and syncs volatiles['truant'] (state.volatile bit TRUANT).\n"
     "        # Runs even when no move executed (sleep/paralysis/etc), and never on an unfinished residual.\n"
     "        # An end-of-turn faint replacement enters later and misses this flip.\n"
     "        for side in range(2):\n"
     "            active=work.active[:,side]\n"
     "            old=work.truant_loaf[rows,side,active]\n"
     "            old_vol=work.volatile[rows,side,active]\n"
     "            holder=table.entry.truant[_active(work.ability,work,side)]\n"
     "            tick=ordinary & ~work.done & (_active(work.hp,work,side)>0) & holder\n"
     "            flipped=~old\n"
     "            next_vol=jnp.where(flipped,old_vol | jnp.uint32(TRUANT),old_vol & jnp.uint32(~TRUANT & 0xffffffff))\n"
     "            work=work._replace(\n"
     "                truant_loaf=work.truant_loaf.at[rows,side,active].set(jnp.where(tick,flipped,old)),\n"
     "                volatile=work.volatile.at[rows,side,active].set(jnp.where(tick,next_vol,old_vol)))\n",
     "    if table.entry is not None and table.entry.truant is not None:\n"
     "        # Pinned Gen3 ability residual order27. It flips even when no move\n"
     "        # executed (sleep/paralysis/etc), and never on an unfinished residual.\n"
     "        # An end-of-turn faint replacement enters later and misses this flip.\n"
     "        for side in range(2):\n"
     "            active=work.active[:,side]\n"
     "            old=work.truant_loaf[rows,side,active]\n"
     "            holder=table.entry.truant[_active(work.ability,work,side)]\n"
     "            tick=ordinary & ~work.done & (_active(work.hp,work,side)>0) & holder\n"
     "            work=work._replace(truant_loaf=work.truant_loaf.at[rows,side,active].set(jnp.where(tick,~old,old)))\n"),
)


# (current text, previous text): Gen 3 batch W01 as amended (Soundproof by the sound flag with the blocked-Roar reveal,
# Glare's Ghost immunity without a Limber reveal on it), in file order, each with one line of leading context. Undone after
# GEN3_W02_TRANSITION_DELTA (whose Sturdy block's context line is W01's last Soundproof line) and before the Part-3 delta.
GEN3_W01_TRANSITION_DELTA = (
    ("            device_public.reveal_ability(_device_public,work,foe,acts & hit & _wonder)\n"
     "        if table.effects is not None and table.effects.sound_tryhit is not None:\n"
     "            # Gen 3 batch W01: Soundproof's onTryHit returns null for a flags.sound move (data/mods/gen7/abilities.ts:98-106,\n"
     "            # the Gen 3 view). Gen 3's tryMoveHit runs TryHit only after a passed accuracy roll (data/mods/gen3/scripts.ts:\n"
     "            # 386-397), so, like Wonder Guard, the block gates `hit` after accuracy and Protect: no damage, status, stage,\n"
     "            # confusion or other on-hit effect follows. Heal Bell, Perish Song and Roar keep their own Soundproof code\n"
     "            # (effects.SOUND_OWN_PATH). The -immune [from] ability: Soundproof line reveals the ability; the public tape has\n"
     "            # no owner for this block, so it is UNKNOWN there (fail closed).\n"
     "            _sound_blocked=acts & hit & table.effects.sound_tryhit[move] & table.effects.soundproof[_active(work.ability,work,foe)]\n"
     "            hit &= ~_sound_blocked\n"
     "            if _lifecycle_trace:_public_trace=status_callbacks.unknown(_public_trace,_sound_blocked)\n"
     "            if _device_public is not None:\n"
     "                device_public.reveal_ability(_device_public,work,foe,_sound_blocked & (_active(work.hp,work,foe)>0))\n",
     "            device_public.reveal_ability(_device_public,work,foe,acts & hit & _wonder)\n"),
    ("                    _active(work.ability,work,foe))\n"
     "            if effects.immune_type is None:\n"
     "                status_immune |= effects.thunderwave[move] & jnp.any(target_types == effects.ground_type,axis=1)\n"
     "            else:\n"
     "                # Gen 3 batch W01: the per-move type immunity of an ignoreImmunity-false status move (effects.STATUS_TYPE_IMMUNITY:\n"
     "                # Thunder Wave on Ground, as before, and Glare on Ghost); -1 matches no type.\n"
     "                status_immune |= jnp.any(target_types == effects.immune_type[move][:,None],axis=1)\n",
     "                    _active(work.ability,work,foe))\n"
     "            status_immune |= effects.thunderwave[move] & jnp.any(target_types == effects.ground_type,axis=1)\n"),
    # W01 amendment 2(b): no Limber reveal when Glare's natural Ghost immunity exits tryMoveHit before setStatus.
    ("                if table.secondary is not None:\n"
     "                    # Gen 3 batch W01 (amended): Glare into a Ghost fails on its natural immunity in tryMoveHit (runImmunity with\n"
     "                    # ignoreImmunity false, data/mods/gen3/scripts.ts:329-340; -immune|TARGET at :398-404; data/mods/gen3/moves.ts:\n"
     "                    # 335-338) before moveHit reaches setStatus, so Limber's SetStatus handler never runs: no ability line. Thunder\n"
     "                    # Wave's Ground immunity (the same immune_type column) keeps its existing reveal here, unchanged.\n"
     "                    _glare_type_immune=(jnp.zeros_like(acts) if effects.immune_type is None else\n"
     "                        jnp.any(target_types==effects.immune_type[move][:,None],axis=1) & ~effects.thunderwave[move])\n",
     "                if table.secondary is not None:\n"),
    ("                        & table.secondary.ability_immunity[_active(work.ability,work,foe),status] & ~_glare_type_immune)\n",
     "                        & table.secondary.ability_immunity[_active(work.ability,work,foe),status])\n"),
    # W01 amendment 2(a): the Soundproof reveal on a qualifying blocked Roar (phazing.soundproof_blocks).
    ("                    eligible=acts,hit=hit,immune=immune,protected=_risk_protected,absorbed=_risk_absorbed)\n"
     "            if _device_public is not None:\n"
     "                # Gen 3 batch W01 (amended): Roar keeps its own Soundproof block (phazing.soundproof_blocks), but that block is\n"
     "                # Soundproof's onTryHit (data/mods/gen7/abilities.ts:98-106), run only after a passed accuracy roll and Protect\n"
     "                # (data/mods/gen3/scripts.ts:386-397), before the drag's own bench check: it prints -immune|TARGET|[from]\n"
     "                # ability: Soundproof, which reveals the ability as the generic gate above does. The drag's own eligibility.\n"
     "                device_public.reveal_ability(_device_public,work,foe,acts & hit & (hp>0) & table.phazing.move[move]\n"
     "                    & dragging.soundproof_blocks(table.phazing,move,_active(work.ability,work,foe)) & (_active(work.hp,work,foe)>0))\n",
     "                    eligible=acts,hit=hit,immune=immune,protected=_risk_protected,absorbed=_risk_absorbed)\n"),
)

# (current text, previous text): Gen 3 batch W02 (one-hit-KO moves and Sturdy; its author's report lists exactly these
# edits), in file order, each with one line of leading context. The latest transition.py batch: undone first.
GEN3_W02_TRANSITION_DELTA = (
    ("from . import forecast as forecasting\n"
     "from . import ohko as ohko_rules\n",
     "from . import forecast as forecasting\n"),
    ("    forecast: forecasting.ForecastTable | None = None\n"
     "    ohko: ohko_rules.OhkoTable | None = None\n",
     "    forecast: forecasting.ForecastTable | None = None\n"),
    ("        forecast=forecasting.from_metadata(metadata),ohko=ohko_rules.from_metadata(metadata))\n",
     "        forecast=forecasting.from_metadata(metadata))\n"),
    ("                item=_active(work.item,work,side),species=_active(work.species,work,side))\n"
     "        if table.ohko is not None:\n"
     "            # Gen 3 batch W02: an OHKO move's getDamage returns the target's HP before the crit roll\n"
     "            # (sim/battle-actions.ts:1664), so it never crits (ohko.critical; the flag feeds the public damage reveals).\n"
     "            critical=ohko_rules.critical(table.ohko,move,critical)\n",
     "                item=_active(work.item,work,side),species=_active(work.species,work,side))\n"),
    ("                jnp.where(immune,0,special_hits.counter_damage(_taken_amount[rows,side])),damage)\n"
     "        if table.ohko is not None:\n"
     "            # Gen 3 batch W02: Fissure, Guillotine, Horn Drill, Sheer Cold deal the target's current HP (Gen 3 getDamage,\n"
     "            # sim/battle-actions.ts:1664), 0 on a type immunity, Levitate or Wonder Guard (`immune`, :1660-1662); no crit or\n"
     "            # damage roll is read. The Substitute and Endure caps below apply unchanged (data/mods/gen4/moves.ts:1309-1340).\n"
     "            damage=ohko_rules.damage(table.ohko,move,_active(work.hp,work,foe),damage,immune=immune)\n",
     "                jnp.where(immune,0,special_hits.counter_damage(_taken_amount[rows,side])),damage)\n"),
    ("            compound_eyes=compound_eyes,sand_veil=sand_veil)\n"
     "        if table.ohko is not None:\n"
     "            # Gen 3 batch W02: an OHKO move's accuracy is 30 + (user level - target level), with no stage, Hustle, Compound\n"
     "            # Eyes or Sand Veil term; a lower-level user fails (-immune|[ohko]) before the roll (data/mods/gen3/scripts.ts:\n"
     "            # 368-377). The roll is the same draws[s][6] coordinate, random(100) < accuracy (:386; chance_hooks.cjs maps\n"
     "            # every tryMoveHit randomChance(n,100) to it). Other moves keep the ordinary result.\n"
     "            hit=ohko_rules.accuracy(table.ohko,move,_active(work.level,work,side),_active(work.level,work,foe),\n"
     "                chance[:,6],ordinary_hit=hit).hit\n",
     "            compound_eyes=compound_eyes,sand_veil=sand_veil)\n"),
    ("                device_public.reveal_ability(_device_public,work,foe,_sound_blocked & (_active(work.hp,work,foe)>0))\n"
     "        if table.ohko is not None:\n"
     "            # Gen 3 batch W02: Sturdy's onTryHit returns null for an OHKO move (data/abilities.ts:4684-4689; Gen 3 keeps only\n"
     "            # this handler, data/mods/gen4/abilities.ts:493-497). TryHit runs after a passed accuracy roll and Protect\n"
     "            # (data/mods/gen3/scripts.ts:386-397), so the roll is still read and Sturdy then removes the hit. The public\n"
     "            # tape has no owner for an OHKO move (power 0, so no direct-hit request): UNKNOWN there (fail closed).\n"
     "            _sturdy_blocked=acts & hit & ohko_rules.sturdy_blocks(table.ohko,move,_active(work.ability,work,foe))\n"
     "            hit &= ~_sturdy_blocked\n"
     "            if _lifecycle_trace:_public_trace=status_callbacks.unknown(_public_trace,acts & table.ohko.ohko[move])\n"
     "            if _device_public is not None:\n"
     "                device_public.reveal_ability(_device_public,work,foe,_sturdy_blocked & (_active(work.hp,work,foe)>0))\n",
     "                device_public.reveal_ability(_device_public,work,foe,_sound_blocked & (_active(work.hp,work,foe)>0))\n"),
)

# (current text, previous text): Gen 3 batch W03 (five formula moves; Psywave deferred). In file order, each with one line
# of leading context. The latest transition.py batch: undone first.
GEN3_W03_TRANSITION_DELTA = (
    ("from . import ohko as ohko_rules\n"
     "from . import formula_moves as formula_rules\n",
     "from . import ohko as ohko_rules\n"),
    ("    ohko: ohko_rules.OhkoTable | None = None\n"
     "    formula_moves: formula_rules.FormulaMoveTable | None = None\n",
     "    ohko: ohko_rules.OhkoTable | None = None\n"),
    ("        forecast=forecasting.from_metadata(metadata),ohko=ohko_rules.from_metadata(metadata),\n"
     "        formula_moves=formula_rules.from_metadata(metadata))\n",
     "        forecast=forecasting.from_metadata(metadata),ohko=ohko_rules.from_metadata(metadata))\n"),
    ("            if _lifecycle_trace:_public_trace=status_callbacks.unknown(_public_trace,acts & (power!=_facade_power))\n"
     "        if table.formula_moves is not None:\n"
     "            # Gen 3 batch W03: Eruption / Water Spout basePowerCallback, basePower * the user's CURRENT hp / maxhp at\n"
     "            # execution (data/moves.ts:4898-4902, :20672-20676), floored with a minimum of 1 by clampIntRange\n"
     "            # (sim/battle-actions.ts:1676-1679) BEFORE the BasePower event (:1708; combat.base_power below). Ordinary crit and\n"
     "            # damage rolls follow. The lifecycle observers read the static power: a scaled power is UNKNOWN there (as Facade).\n"
     "            _static_power=power\n"
     "            power=formula_rules.power(table.formula_moves,move,power,_active(work.hp,work,side),_active(work.max_hp,work,side))\n"
     "            if _lifecycle_trace:_public_trace=status_callbacks.unknown(_public_trace,acts & (power!=_static_power))\n",
     "            if _lifecycle_trace:_public_trace=status_callbacks.unknown(_public_trace,acts & (power!=_facade_power))\n"),
    ("            critical=ohko_rules.critical(table.ohko,move,critical)\n"
     "        if table.formula_moves is not None:\n"
     "            # Gen 3 batch W03: Endeavor and Super Fang return from getDamage's damageCallback (sim/battle-actions.ts:1665)\n"
     "            # before the crit roll (:1682-1701), so neither crits. The predicate names these two rows EXPLICITLY: the\n"
     "            # module's fixed_damage / critical / damage also cover Psywave, which this batch neither admits nor dispatches.\n"
     "            _w03_fixed=table.formula_moves.endeavor[move] | table.formula_moves.half_hp[move]\n"
     "            critical=critical & ~_w03_fixed\n",
     "            critical=ohko_rules.critical(table.ohko,move,critical)\n"),
    ("            damage=ohko_rules.damage(table.ohko,move,_active(work.hp,work,foe),damage,immune=immune)\n"
     "        if table.formula_moves is not None:\n"
     "            # Gen 3 batch W03: Endeavor deals target.hp - user.hp (data/moves.ts:4794-4796), Super Fang\n"
     "            # max(1, floor(target.hp / 2)) (:18472-18474), from the target Pokemon's CURRENT HP even behind a Substitute (the\n"
     "            # gen4 condition calls getDamage, data/mods/gen4/moves.ts:1313, then caps at its HP, :1319-1320: the capacity\n"
     "            # below). damageCallback returns after the immunity check (sim/battle-actions.ts:1660-1665): 0 on a type immunity\n"
     "            # or Wonder Guard (`immune`), no crit, no damage roll. Psywave is not dispatched here.\n"
     "            damage=jnp.where(_w03_fixed,jnp.where(immune,0,jnp.where(table.formula_moves.endeavor[move],\n"
     "                formula_rules.endeavor_damage(_active(work.hp,work,side),_active(work.hp,work,foe)),\n"
     "                formula_rules.super_fang_damage(_active(work.hp,work,foe)))),damage)\n",
     "            damage=ohko_rules.damage(table.ohko,move,_active(work.hp,work,foe),damage,immune=immune)\n"),
    ("                chance[:,6],ordinary_hit=hit).hit\n"
     "        if table.formula_moves is not None:\n"
     "            # Gen 3 batch W03: Endeavor's gen4 onTry prints -fail and returns null when the user's HP is at least the\n"
     "            # target's (data/mods/gen4/moves.ts:423-428). Try runs at data/mods/gen3/scripts.ts:302, before Invulnerability\n"
     "            # (:322), the immunity (:333), the accuracy roll (:386) and TryHit / Protect (:391): a failed lane reads no\n"
     "            # accuracy draw and is never a miss, an immunity or a Protect block. Folded into `hit` before every accuracy\n"
     "            # capture, so the outcome does not depend on draws[s][6] there. Neither -fail nor a basePower-0 damageCallback hit\n"
     "            # has a public-tape owner: every acting Endeavor / Super Fang is UNKNOWN there (fail closed).\n"
     "            _endeavor_try=formula_rules.endeavor_try(table.formula_moves,move,_active(work.hp,work,side),\n"
     "                _active(work.hp,work,foe),acts=acts)\n"
     "            hit &= ~_endeavor_try.failed\n"
     "            if _lifecycle_trace:_public_trace=status_callbacks.unknown(_public_trace,acts & _w03_fixed)\n",
     "                chance[:,6],ordinary_hit=hit).hit\n"),
    ("        capacity = jnp.where(hits_sub,sub_hp,jnp.where(enduring[rows,foe],jnp.maximum(0,hp-1),hp))\n"
     "        if table.formula_moves is not None:\n"
     "            # Gen 3 batch W03: False Swipe's onDamage (priority -20, data/moves.ts:5154-5157) turns damage >= target.hp into\n"
     "            # target.hp - 1, after Endure (-10) and before Focus Band (-40; refused with these moves, ported/m11a.json). It\n"
     "            # caps actual Pokemon damage only: a Substitute hit runs no Damage event (data/mods/gen4/moves.ts:1309-1340), so\n"
     "            # hits_sub lanes keep the Substitute's capacity. A capped hit has no public-tape owner: UNKNOWN (fail closed),\n"
     "            # and both set-posterior readers refuse False Swipe as a move class (no public line marks a cap).\n"
     "            capacity=formula_rules.false_swipe_capacity(table.formula_moves,move,capacity,hp,hits_sub)\n"
     "            _false_swipe=formula_rules.false_swipe_damage(table.formula_moves,move,damage,hp,hits_sub,enduring=enduring[rows,foe])\n"
     "            if _lifecycle_trace:_public_trace=status_callbacks.unknown(_public_trace,acts & hit & _false_swipe.capped)\n",
     "        capacity = jnp.where(hits_sub,sub_hp,jnp.where(enduring[rows,foe],jnp.maximum(0,hp-1),hp))\n"),
    ("            _taken=acts & hit & ~immune & ~hits_sub & (damage>0)\n"
     "            if table.formula_moves is not None:\n"
     "                # Gen 3 batch W03: a False Swipe relay of 0 (a 1-HP target) stops the Damage event (sim/battle.ts:929-937)\n"
     "                # before Counter / Mirror Coat's -101 handler (data/mods/gen3/moves.ts:172-173, :416-417): no record.\n"
     "                _taken &= ~(table.formula_moves.false_swipe[move] & ~_false_swipe.focus_band_reached)\n",
     "            _taken=acts & hit & ~immune & ~hits_sub & (damage>0)\n"),
)

# (current text, previous text): Gen 3 batch W04 (Reflect, Light Screen, Brick Break, Safeguard, Mist; module
# gpu_engine/side_conditions.py). In file order, each with one line of leading context. The latest transition.py batch:
# undone first.
GEN3_W04_TRANSITION_DELTA = (
    ("from . import formula_moves as formula_rules\n"
     "from . import side_conditions as side_rules\n",
     "from . import formula_moves as formula_rules\n"),
    ("    formula_moves: formula_rules.FormulaMoveTable | None = None\n"
     "    side_conditions: side_rules.SideConditionTable | None = None\n",
     "    formula_moves: formula_rules.FormulaMoveTable | None = None\n"),
    ("        forecast=forecasting.from_metadata(metadata),ohko=ohko_rules.from_metadata(metadata),\n"
     "        formula_moves=formula_rules.from_metadata(metadata),side_conditions=side_rules.from_metadata(metadata))\n",
     "        forecast=forecasting.from_metadata(metadata),ohko=ohko_rules.from_metadata(metadata),\n"
     "        formula_moves=formula_rules.from_metadata(metadata))\n"),
    ("            critical=critical & ~_w03_fixed\n"
     "        _w04_screen=False\n"
     "        if table.side_conditions is not None:\n"
     "            # Gen 3 batch W04: Reflect (Physical) / Light Screen (Special) on the defender's side halve the hit in Gen 3's\n"
     "            # ModifyDamagePhase1 (data/mods/gen4/moves.ts:1131-1139, :750-758), skipped on a crit inside gen3_damage.\n"
     "            # Brick Break's rows are cleared (side_rules.damage_screen): its onTryHit removes them before it deals damage.\n"
     "            _w04_screen=side_rules.damage_screen(table.side_conditions,side_rules.from_state(work),move,foe,physical)\n"
     "            if _lifecycle_trace:_public_trace=status_callbacks.unknown(_public_trace,acts & _w04_screen)\n",
     "            critical=critical & ~_w03_fixed\n"),
    ("            guts=guts,\n"
     "            effectiveness_num=num, effectiveness_den=den, immune=immune, roll=85 + chance[:, 5], screen=_w04_screen)\n",
     "            guts=guts,\n"
     "            effectiveness_num=num, effectiveness_den=den, immune=immune, roll=85 + chance[:, 5])\n"),
    ("            guts=guts,\n"
     "            effectiveness_num=num, effectiveness_den=den, immune=immune, roll=85 + _effect[:, 1], screen=_w04_screen)\n",
     "            guts=guts,\n"
     "            effectiveness_num=num, effectiveness_den=den, immune=immune, roll=85 + _effect[:, 1])\n"),
    ("            guts=guts,\n"
     "            effectiveness_num=_num_cc, effectiveness_den=_den_cc, immune=immune, roll=85 + _effect[:, 1], screen=_w04_screen)\n",
     "            guts=guts,\n"
     "            effectiveness_num=_num_cc, effectiveness_den=_den_cc, immune=immune, roll=85 + _effect[:, 1])\n"),
    ("            hit &= ~absorbed.blocked\n"
     "        if table.side_conditions is not None:\n"
     "            # Gen 3 batch W04: Brick Break's onTryHit (data/mods/gen3/moves.ts:107-115) runs after the accuracy roll, every\n"
     "            # TryHit (Protect, Wonder Guard, the absorbing abilities above) and the natural-immunity return, and before the\n"
     "            # Substitute and damage: it removes the foe side's Reflect and Light Screen (-sideend for each one present).\n"
     "            _w04_break=side_rules.brick_break(table.side_conditions,side_rules.from_state(work),move,foe,\n"
     "                eligible=acts & hit & ~immune)\n"
     "            work=side_rules.to_state(work,_w04_break.counters)\n"
     "            if _lifecycle_trace:_public_trace=status_callbacks.unknown(_public_trace,\n"
     "                _w04_break.removed_reflect | _w04_break.removed_light_screen)\n",
     "            hit &= ~absorbed.blocked\n"),
    ("                & ((_active(work.substitute_hp,work,foe)==0) | effects.bypass_sub[move]))\n"
     "            _drop_applied=jnp.where(_drop_blocked,0,_drop)\n"
     "            if table.side_conditions is not None:\n"
     "                # Gen 3 batch W04: Mist's onTryBoost (data/moves.ts:12093-12108) is a side handler, so it runs after the\n"
     "                # target's ability handlers above (Clear Body, Hyper Cutter: WIRE-RULINGS M05.R1) and sees the CAPPED\n"
     "                # request (sim/battle.ts:2066-2068): every capped negative entry a foe's move requests is deleted; a positive\n"
     "                # one (Swagger, Flatter) passes. -activate|T|move: Mist (these primary rows have no secondaries).\n"
     "                _w04_mist=side_rules.mist_gate(side_rules.from_state(work),foe,_drop_applied,target_stages=_drop_old,\n"
     "                    other_mon=_drop_lands,effect_kind=side_rules.EFFECT_MOVE)\n"
     "                _drop_applied=jnp.where(_drop_lands[:,None],_w04_mist.boosts,_drop_applied)\n"
     "                if _lifecycle_trace:_public_trace=status_callbacks.unknown(_public_trace,_w04_mist.activated)\n"
     "            work=work._replace(boosts=_set_active(work.boosts,work,foe,jnp.where(_drop_lands[:,None],\n"
     "                jnp.clip(_drop_old+_drop_applied,-6,6),_drop_old)))\n",
     "                & ((_active(work.substitute_hp,work,foe)==0) | effects.bypass_sub[move]))\n"
     "            work=work._replace(boosts=_set_active(work.boosts,work,foe,jnp.where(_drop_lands[:,None],\n"
     "                jnp.clip(_drop_old+jnp.where(_drop_blocked,0,_drop),-6,6),_drop_old)))\n"),
    ("                    & (_active(work.confusion_counter,work,foe)==0))\n"
     "                if table.side_conditions is not None:\n"
     "                    # Gen 3 batch W04: Safeguard's onTryAddVolatile (data/moves.ts:15610-15617) blocks a foe-caused\n"
     "                    # confusion after addVolatile's existing-volatile check and Own Tempo (a Pokemon handler, run before the\n"
     "                    # side's); Swagger's and Flatter's boosts above still land. -activate|T|move: Safeguard.\n"
     "                    _confuse&=~side_rules.volatile_gate(side_rules.from_state(work),foe,other_mon=_confuse,\n"
     "                        effect_kind=side_rules.EFFECT_MOVE).blocked\n",
     "                    & (_active(work.confusion_counter,work,foe)==0))\n"),
    ("                _yawn_immune=_yawn_try & table.secondary.ability_immunity[_active(work.ability,work,foe),m.SLP]\n"
     "            _yawn_lands=_yawn_try & ~_yawn_immune\n"
     "            if table.side_conditions is not None:\n"
     "                # Gen 3 batch W04: Safeguard's onTryAddVolatile also blocks `yawn` from a foe (data/moves.ts:15610-15617),\n"
     "                # after Insomnia / Vital Spirit (Pokemon handlers run before the side's). A drowsy mon that already holds the\n"
     "                # volatile still falls asleep at its residual: that sleep's effect is the Yawn condition (:15600).\n"
     "                _yawn_lands&=~side_rules.volatile_gate(side_rules.from_state(work),foe,other_mon=_yawn_lands,\n"
     "                    effect_kind=side_rules.EFFECT_MOVE).blocked\n"
     "            work=work._replace(yawn_counter=_set_active(work.yawn_counter,work,foe,\n"
     "                jnp.where(_yawn_lands,2,_active(work.yawn_counter,work,foe))))\n",
     "                _yawn_immune=_yawn_try & table.secondary.ability_immunity[_active(work.ability,work,foe),m.SLP]\n"
     "            work=work._replace(yawn_counter=_set_active(work.yawn_counter,work,foe,\n"
     "                jnp.where(_yawn_try & ~_yawn_immune,2,_active(work.yawn_counter,work,foe))))\n"),
    ("                & ((_active(work.substitute_hp,work,foe) == 0) | effects.bypass_sub[move]))\n"
     "            if table.side_conditions is not None:\n"
     "                # Gen 3 batch W04: Safeguard's onSetStatus (data/moves.ts:15598-15609), a side SetStatus handler: after\n"
     "                # setStatus's same-status and type-immunity returns and the target's ability handlers (sim/pokemon.ts:\n"
     "                # 1707-1771; all in status_immune above), a foe's primary status is blocked. -activate|T|move: Safeguard.\n"
     "                # The side handler sorts before Sleep Clause Mod's rule handler (sim/battle.ts:419-425, subOrder), so a\n"
     "                # sleep both would refuse is Safeguard's; the state is the same either way.\n"
     "                _w04_guard=side_rules.status_gate(side_rules.from_state(work),foe,other_mon=apply_status,\n"
     "                    effect_kind=side_rules.EFFECT_MOVE)\n"
     "                apply_status &= ~_w04_guard.blocked\n"
     "                if _lifecycle_trace:_public_trace=status_callbacks.unknown(_public_trace,_w04_guard.blocked)\n",
     "                & ((_active(work.substitute_hp,work,foe) == 0) | effects.bypass_sub[move]))\n"),
    ("                eligible=acts & hit & ~immune & table.sustain.spin[move])\n"
     "        if table.side_conditions is not None:\n"
     "            # Gen 3 batch W04: Reflect, Light Screen, Mist and Safeguard (accuracy true, target allySide: no accuracy roll,\n"
     "            # Protect or Substitute) start their condition on the effective user's side for 5 turns (-sidestart); a\n"
     "            # second use while it is up fails (sim/side.ts:424-425, no onSideRestart: -fail). No caller_move==move gate\n"
     "            # (WIRE-RULINGS M05.R3); callers of these moves are refused at pool level (ported/m05.json).\n"
     "            _w04_set=side_rules.set_condition(table.side_conditions,side_rules.from_state(work),move,side,eligible=acts)\n"
     "            work=side_rules.to_state(work,_w04_set.counters)\n"
     "            if _lifecycle_trace:_public_trace=status_callbacks.unknown(_public_trace,_w04_set.started | _w04_set.failed)\n",
     "                eligible=acts & hit & ~immune & table.sustain.spin[move])\n"),
    ("                & jnp.all(_leftovers_context.data.source_binding==_leftovers_context.weather_profile_data.source_binding))\n"
     "    if table.side_conditions is not None:\n"
     "        # Gen 3 batch W04: the side residuals, orders 1 Reflect, 2 Light Screen, 3 Mist, 4 Safeguard (data/mods/gen4/\n"
     "        # moves.ts:1140, :759, :938, :1178), before Wish (7) and weather (8): each counter loses 1, and one reaching 0\n"
     "        # ends (-sideend; sim/battle.ts:530-537). Side handlers need no live holder. Each side's decrement is independent,\n"
     "        # so the shuffled message order of equal side handlers (sim/battle.ts:414-427) changes no state and reads no draw.\n"
     "        _w04_tick=side_rules.residual_tick(side_rules.from_state(work),\n"
     "            eligible=residual_ready & jnp.all(jnp.any(work.hp > 0,axis=2),axis=1))\n"
     "        work=side_rules.to_state(work,_w04_tick.counters)\n"
     "        if _lifecycle_trace:_public_trace=status_callbacks.unknown(_public_trace,\n"
     "            jnp.any(jnp.stack([jnp.any(_ended,axis=1) for _ended in _w04_tick.ended]),axis=0))\n",
     "                & jnp.all(_leftovers_context.data.source_binding==_leftovers_context.weather_profile_data.source_binding))\n"),
)

# (current text, previous text): Gen 3 batch W03b (Psywave alone; WIRE-RULINGS "W03b: Psywave", X10, X23). In file order,
# each with one line of leading context. The latest transition.py batch: undone first (its crit lines sit inside W04's
# declared context after W03's crit line, so W04 cannot be undone before it).
GEN3_W03B_TRANSITION_DELTA = (
    ("    shed_skin: jax.Array | None = None  # [B,2], independent uniform [0,100) residual cure rolls\n"
     "    # Gen 3 batch W03b (WIRE-RULINGS X10): the ONE random_power stream, [B,2] uniform [0,30300), salt 2828427\n"
     "    # (random_power.random_power_chance, re-exported by formula_moves); Psywave reads 50 + v % 101. W15 reuses it.\n"
     "    random_power: jax.Array | None = None  # [B,2]; None means the value sample_chance_inputs draws\n",
     "    shed_skin: jax.Array | None = None  # [B,2], independent uniform [0,100) residual cure rolls\n"),
    ("        jax.vmap(lambda key:jax.random.randint(jax.random.fold_in(key,314159),(),0,2))(state.keys),\n"
     "        effect=effect_chance(keys),shed_skin=shed_skin_chance(keys),random_power=formula_rules.random_power_chance(keys))\n",
     "        jax.vmap(lambda key:jax.random.randint(jax.random.fold_in(key,314159),(),0,2))(state.keys),\n"
     "        effect=effect_chance(keys),shed_skin=shed_skin_chance(keys))\n"),
    ("    batch = state.hp.shape[0]\n"
     "    shapes = ((batch,2,12),(batch,2),(batch,2),(batch,2),(batch,2),(batch,),(batch,2,5),(batch,2),(batch,2))\n",
     "    batch = state.hp.shape[0]\n"
     "    shapes = ((batch,2,12),(batch,2),(batch,2),(batch,2),(batch,2),(batch,),(batch,2,5),(batch,2))\n"),
    ("    shed_skin_draws=jnp.where(resuming[:,None],state.shed_skin_draws,shed_skin_draws)\n"
     "    # Gen 3 batch W03b (X10): the random_power stream; a caller without it gets what sample_chance_inputs draws from these\n"
     "    # keys, and a resumed suspended turn replays its saved copy (state.random_power_draws), like shed_skin_draws above.\n"
     "    random_power_draws=chance_inputs.random_power\n"
     "    if random_power_draws is None:random_power_draws=formula_rules.random_power_chance(splits[:,1])\n"
     "    random_power_draws=jnp.where(resuming[:,None],state.random_power_draws,random_power_draws)\n",
     "    shed_skin_draws=jnp.where(resuming[:,None],state.shed_skin_draws,shed_skin_draws)\n"),
    ("            critical=critical & ~_w03_fixed\n"
     "            # Gen 3 batch W03b: Psywave's damageCallback also returns before the crit roll, so it never crits.\n"
     "            _w03b_psywave=table.formula_moves.psywave[move]\n"
     "            critical=critical & ~_w03b_psywave\n",
     "            critical=critical & ~_w03_fixed\n"),
    ("                formula_rules.super_fang_damage(_active(work.hp,work,foe)))),damage)\n"
     "            # Gen 3 batch W03b: Psywave deals floor(random(50,151) * level / 100), at least 1 (data/moves.ts:14301-14303),\n"
     "            # with the EXECUTING user's level and its own random_power draw (X10: r = 50 + v % 101), 0 on a type immunity or\n"
     "            # Wonder Guard (`immune`, sim/battle-actions.ts:1660-1665); no crit (above) and no ordinary damage roll is read.\n"
     "            # Against a Substitute the truncate rule below replaces this value (X23).\n"
     "            _w03b_psywave_hit=formula_rules.psywave_exact(_active(work.level,work,side),random_power_draws[rows,side])\n"
     "            damage=jnp.where(_w03b_psywave,jnp.where(immune,0,_w03b_psywave_hit.hp_damage),damage)\n"
     "            if _lifecycle_trace:_public_trace=status_callbacks.unknown(_public_trace,acts & _w03b_psywave)\n",
     "                formula_rules.super_fang_damage(_active(work.hp,work,foe)))),damage)\n"),
    ("            if _lifecycle_trace:_public_trace=status_callbacks.unknown(_public_trace,acts & hit & _false_swipe.capped)\n"
     "            # Gen 3 batch W03b (X23 truncate rule, named difference G3-PSYWAVE-INTEGER-SUBSTITUTE): against a Substitute\n"
     "            # Psywave removes min(substitute HP, floor(level * r / 100)) with NO minimum of 1; a hit truncated to 0 is still a\n"
     "            # successful absorbed hit that leaves the Substitute unchanged, and nothing spills over to the Pokemon.\n"
     "            damage=jnp.where(_w03b_psywave & hits_sub,jnp.where(immune,0,\n"
     "                _w03b_psywave_hit.numerator//formula_rules.PSYWAVE_DENOMINATOR),damage)\n",
     "            if _lifecycle_trace:_public_trace=status_callbacks.unknown(_public_trace,acts & hit & _false_swipe.capped)\n"),
    ("        shed_skin_draws=jnp.where(defer_residual[:,None],shed_skin_draws,0))\n"
     "    # Gen 3 batch W03b (X10, W03b condition 2): the one saved suspended-turn copy of the random_power stream, zero otherwise.\n"
     "    work = work._replace(random_power_draws=jnp.where(defer_residual[:,None],random_power_draws,0))\n",
     "        shed_skin_draws=jnp.where(defer_residual[:,None],shed_skin_draws,0))\n"),
)

# (current text, previous text): the wave-1 integration's W13 merge (2effffe5cd, residual_volatiles: Ingrain, Nightmare,
# Ghost Curse, Memento; the residual_ties stream), exactly the first-parent diff a9d9c3e766 -> 2effffe5cd of transition.py
# (38 hunks; hunks 14 and 15, the two `pressure_table=table.pressure` arguments, are part of that merge's diff and are
# declared with it). One pair per hunk, in file order: each current text is the hunk's minimal unique region (its added or
# changed lines with the context needed to occur exactly once in the W13-merge source); each previous text is the same
# region in the W13 merge's first parent. Undone after GEN3_W15_TRANSITION_DELTA and before GEN3_W03B_TRANSITION_DELTA;
# the result must be the first parent byte for byte (BEFORE_W13_TRANSITION_SHA256).
GEN3_W13_TRANSITION_DELTA = (
    # hunk 1 (@@ -18)
    ("from . import residual_order\n"
     "from . import residual_volatiles   # Gen 3 batch W13: Ingrain, Nightmare, Ghost Curse, Memento (M09b module, frozen)\n",
     "from . import residual_order\n"),
    # hunk 2 (@@ -90)
    ("    side_conditions: side_rules.SideConditionTable | None = None\n"
     "    # Gen 3 batch W13 (WIRE-RULINGS M09b): name-keyed rows of residual_volatiles. None keeps every old trajectory.\n"
     "    residual_volatiles: residual_volatiles.ResidualVolatileTable | None = None\n",
     "    side_conditions: side_rules.SideConditionTable | None = None\n"),
    # hunk 3 (@@ -127); the previous text is GEN3_W04_TRANSITION_DELTA[2]'s current text
    ("        forecast=forecasting.from_metadata(metadata),ohko=ohko_rules.from_metadata(metadata),\n"
     "        formula_moves=formula_rules.from_metadata(metadata),side_conditions=side_rules.from_metadata(metadata),\n"
     "        residual_volatiles=residual_volatiles.from_metadata(metadata))\n",
     "        forecast=forecasting.from_metadata(metadata),ohko=ohko_rules.from_metadata(metadata),\n"
     "        formula_moves=formula_rules.from_metadata(metadata),side_conditions=side_rules.from_metadata(metadata))\n"),
    # hunk 4 (@@ -161): _nightmare_sync, and _lum_update's saved before-state
    ("    return value.at[rows, side, state.active[rows, side]].set(update)\n"
     "\n"
     "\n"
     "def _nightmare_sync(before,after,*,_device_public=None):\n"
     "    \"\"\"Gen 3 batch W13 (WIRE-RULINGS M09b.R1; g07_volatile_bits.md bit 18): Nightmare lives only through one unbroken sleep.\n"
     "\n"
     "    Called right after each status-writing site with the state before and after that site. On every party slot whose\n"
     "    status changed there, residual_volatiles.nightmare_after_status clears NIGHTMARE: a sleep that ended (cureStatus /\n"
     "    clearStatus print `-end|X|Nightmare|[silent]`, sim/pokemon.ts:1697-1703, 1778-1783) or a new sleep that started\n"
     "    (data/mods/gen3/conditions.ts:16-18). A slot whose status did not change keeps its bits, so the clear is local to its\n"
     "    site. The public tracker drops the 'nightmare' bag entry where an active loses the bit (B2: -end discards it,\n"
     "    src/pokezero/showdown.py:5355-5356; the [silent] tag is not filtered there).\"\"\"\n"
     "    changed=before.status!=after.status\n"
     "    cleared=residual_volatiles.nightmare_after_status(after.volatile,after.status,\n"
     "        sleep_started=(before.status!=m.SLP)&(after.status==m.SLP))\n"
     "    volatile=jnp.where(changed,cleared,after.volatile)\n"
     "    if _device_public is not None:\n"
     "        for side in range(2):\n"
     "            ended=(((_active(after.volatile,after,side)&jnp.uint32(residual_volatiles.NIGHTMARE))!=0)\n"
     "                & ((_active(volatile,after,side)&jnp.uint32(residual_volatiles.NIGHTMARE))==0))\n"
     "            device_public.volatile(_device_public,after,side,'nightmare',jnp.zeros_like(ended),ended)\n"
     "    return after._replace(volatile=volatile)\n"
     "\n"
     "\n"
     "def _lum_update(state,table,eligible,_status_trace=None,*,_device_public=None,_infatuation_update=True,_source_update=None):\n"
     "    _nightmare_before=state   # Gen 3 batch W13: a Lum Berry's sleep cure ends Nightmare (_nightmare_sync below)\n",
     "    return value.at[rows, side, state.active[rows, side]].set(update)\n"
     "\n"
     "\n"
     "def _lum_update(state,table,eligible,_status_trace=None,*,_device_public=None,_infatuation_update=True,_source_update=None):\n"),
    # hunk 5 (@@ -194)
    ("        device_public.item_changes(_device_public,_device_before,state,jnp.broadcast_to(jnp.asarray(eligible),(state.hp.shape[0],)))\n"
     "    state=_nightmare_sync(_nightmare_before,state,_device_public=_device_public)\n",
     "        device_public.item_changes(_device_public,_device_before,state,jnp.broadcast_to(jnp.asarray(eligible),(state.hp.shape[0],)))\n"),
    # hunk 6 (@@ -460): ChanceInputs.residual_ties
    ("    random_power: jax.Array | None = None  # [B,2]; None means the value sample_chance_inputs draws\n"
     "    # Gen 3 batch W13 (g01_multi_hit.md 3.2 residual_ties; WIRE-RULINGS X12): the order-10 residual pair ties of the new\n"
     "    # kinds, [B,8] bound 2, salt RESIDUAL_TIES_SALT. Columns 0 Ingrain, 1 Nightmare, 2 Curse (read by W13); 3 Uproar,\n"
     "    # 4 Taunt, 5 Disable, 6 the delayed order-11 pair, 7 spare (frozen by VERDICT-WAVE-PLAN-V3, unread until their waves).\n"
     "    residual_ties: jax.Array | None = None  # [B,8]; None means the value sample_chance_inputs draws\n",
     "    random_power: jax.Array | None = None  # [B,2]; None means the value sample_chance_inputs draws\n"),
    # hunk 7 (@@ -473): the stream's constants
    ("SHED_SKIN_SALT = 2449489\n"
     "# Gen 3 batch W13: ChanceInputs.residual_ties, fold_in(step key, 3872983) (g01_multi_hit.md 3.2 row residual_ties), its\n"
     "# own fold_in from the same split key, so no existing field and no key advance reads it. Distinct from 271828, 1618033,\n"
     "# 1414213, 314159, 982451653+n, 1732050, 2236067, 2449489 and 2828427 (random_power).\n"
     "RESIDUAL_TIES_SALT = 3872983\n"
     "RESIDUAL_TIES_COLUMNS = 8\n"
     "RESIDUAL_TIES_BOUND = 2\n"
     "RESIDUAL_TIE_COLUMN = {\"ingrain\": 0, \"nightmare\": 1, \"curse\": 2}   # W13's readers; 3..7 belong to later waves\n",
     "SHED_SKIN_SALT = 2449489\n"),
    # hunk 8 (@@ -480): residual_ties_chance
    ("    return jax.vmap(lambda key:jax.random.randint(jax.random.fold_in(key,SHED_SKIN_SALT),(2,),0,100))(keys)\n"
     "\n"
     "\n"
     "def residual_ties_chance(keys):\n"
     "    \"\"\"Gen 3 batch W13: ChanceInputs.residual_ties [B,8] in {0,1} from the step's split keys (split(state.keys,2)[:,1]).\"\"\"\n"
     "    return jax.vmap(lambda key:jax.random.randint(jax.random.fold_in(key,RESIDUAL_TIES_SALT),(RESIDUAL_TIES_COLUMNS,),0,\n"
     "        RESIDUAL_TIES_BOUND))(keys)\n"
     "\n"
     "\n",
     "    return jax.vmap(lambda key:jax.random.randint(jax.random.fold_in(key,SHED_SKIN_SALT),(2,),0,100))(keys)\n"
     "\n"
     "\n"),
    # hunk 9 (@@ -505): sample_chance_inputs; the previous text is GEN3_W03B_TRANSITION_DELTA[1]'s current text
    ("        jax.vmap(lambda key:jax.random.randint(jax.random.fold_in(key,314159),(),0,2))(state.keys),\n"
     "        effect=effect_chance(keys),shed_skin=shed_skin_chance(keys),random_power=formula_rules.random_power_chance(keys),\n"
     "        residual_ties=residual_ties_chance(keys))\n",
     "        jax.vmap(lambda key:jax.random.randint(jax.random.fold_in(key,314159),(),0,2))(state.keys),\n"
     "        effect=effect_chance(keys),shed_skin=shed_skin_chance(keys),random_power=formula_rules.random_power_chance(keys))\n"),
    # hunk 10 (@@ -679): the tenth ChanceInputs shape; the previous text is GEN3_W03B_TRANSITION_DELTA[2]'s current text
    ("    batch = state.hp.shape[0]\n"
     "    shapes = ((batch,2,12),(batch,2),(batch,2),(batch,2),(batch,2),(batch,),(batch,2,5),(batch,2),(batch,2),(batch,8))\n",
     "    batch = state.hp.shape[0]\n"
     "    shapes = ((batch,2,12),(batch,2),(batch,2),(batch,2),(batch,2),(batch,),(batch,2,5),(batch,2),(batch,2))\n"),
    # hunk 11 (@@ -738): the stream sampled when absent and the saved copy replayed on a resumed turn
    ("    random_power_draws=jnp.where(resuming[:,None],state.random_power_draws,random_power_draws)\n"
     "    # Gen 3 batch W13: the residual_ties stream, the same way: sampled from these keys when absent, and a resumed suspended\n"
     "    # turn replays its saved copy (state.residual_tie_draws) verbatim, so the order-10 list it sorts is the original one.\n"
     "    residual_tie_draws=chance_inputs.residual_ties\n"
     "    if residual_tie_draws is None:residual_tie_draws=residual_ties_chance(splits[:,1])\n"
     "    residual_tie_draws=jnp.where(resuming[:,None],state.residual_tie_draws,residual_tie_draws)\n",
     "    random_power_draws=jnp.where(resuming[:,None],state.random_power_draws,random_power_draws)\n"),
    # hunk 12 (@@ -814): Pursuit intercept
    ("            if _device_public is not None:_device_pursuit_before=work\n"
     "            _nightmare_before=work   # Gen 3 batch W13: the intercept's Effect Spore sleep on the pursuer\n"
     "            work,used,fainted,_contact_reveals = intercepts.intercept(work,side,slot[:,side],moves[:,side],\n"
     "                draws[:,side],table,eligible=eligible,contact_roll=phazing_draws[:,side],\n"
     "                sleep_roll=effect_draws[:,side,2],_reveal_masks=True)   # tier D: an Effect Spore sleep's 2+effect[s][2]\n"
     "            work=_nightmare_sync(_nightmare_before,work,_device_public=_device_public)\n",
     "            if _device_public is not None:_device_pursuit_before=work\n"
     "            work,used,fainted,_contact_reveals = intercepts.intercept(work,side,slot[:,side],moves[:,side],\n"
     "                draws[:,side],table,eligible=eligible,contact_roll=phazing_draws[:,side],\n"
     "                sleep_roll=effect_draws[:,side,2],_reveal_masks=True)   # tier D: an Effect Spore sleep's 2+effect[s][2]\n"),
    # hunk 13 (@@ -1176): the natural wake
    ("                eligible=eligible & (old_status!=m.NONE) & (before.status==m.NONE))\n"
     "        _nightmare_before=work   # Gen 3 batch W13: the natural wake (slp's onBeforeMove cureStatus) ends Nightmare\n"
     "        work=talking.before_move(work,side,before.status,eligible=eligible,sleep_usable=sleep_usable)\n"
     '        for name, value in (("status", before.status), ("status_counter", before.counter),\n'
     '                            ("confusion_counter", before.confusion_counter)):\n'
     "            current = getattr(work, name)\n"
     "            work = work._replace(**{name: _set_active(current, work, side,\n"
     "                jnp.where(eligible, value, _active(current, work, side)))})\n"
     "        work=_nightmare_sync(_nightmare_before,work,_device_public=_device_public)\n",
     "                eligible=eligible & (old_status!=m.NONE) & (before.status==m.NONE))\n"
     "        work=talking.before_move(work,side,before.status,eligible=eligible,sleep_usable=sleep_usable)\n"
     '        for name, value in (("status", before.status), ("status_counter", before.counter),\n'
     '                            ("confusion_counter", before.confusion_counter)):\n'
     "            current = getattr(work, name)\n"
     "            work = work._replace(**{name: _set_active(current, work, side,\n"
     "                jnp.where(eligible, value, _active(current, work, side)))})\n"),
    # hunk 14 (@@ -1257): pressure_table on the caller's move line
    ("            device_public.move(_device_public,work,side,caller_move,caller_acts,\n"
     "                pp_use=~charge_locked & ~struggle[rows,side],original=not False,pressure_table=table.pressure)\n",
     "            device_public.move(_device_public,work,side,caller_move,caller_acts,\n"
     "                pp_use=~charge_locked & ~struggle[rows,side],original=not False)\n"),
    # hunk 15 (@@ -1309): pressure_table on the called move's line
    ("            device_public.move(_device_public,work,side,move,_called_line,pp_use=False,count_turn=False,caller_move=caller_move,\n"
     "                pressure_table=table.pressure)\n",
     "            device_public.move(_device_public,work,side,move,_called_line,pp_use=False,count_turn=False,caller_move=caller_move)\n"),
    # hunk 16 (@@ -1951): Rest's new sleep (before)
    ("            hp = jnp.where(rest,max_hp,hp)\n"
     "            _nightmare_before=work   # Gen 3 batch W13: Rest's new sleep (setStatus slp) ends Nightmare\n",
     "            hp = jnp.where(rest,max_hp,hp)\n"),
    # hunk 17 (@@ -1960): Rest's new sleep (sync)
    ("                    jnp.where(rest,True,_active(work.rest_origin,work,side))))\n"
     "            work=_nightmare_sync(_nightmare_before,work,_device_public=_device_public)\n",
     "                    jnp.where(rest,True,_active(work.rest_origin,work,side))))\n"),
    # hunk 18 (@@ -2061): the Ghost Curse comment
    ("            # Curse's table row is the non-Ghost form (gen4 onModifyMove, inherited by Gen 3).\n"
     "            # A Ghost-type user takes the Ghost form (Gen 3 batch W13: residual_volatiles.curse_use below): keep its stages.\n",
     "            # Curse's table row is the non-Ghost form (gen4 onModifyMove, inherited by Gen 3).\n"
     "            # A Ghost-type user would take the unported Ghost form: keep its stages (placeholder).\n"),
    # hunk 19 (@@ -2115): Heal Bell (before)
    ("            if _device_public is not None:_device_party_before=work\n"
     "            _nightmare_before=work   # Gen 3 batch W13: Heal Bell's cureStatus of a sleeper ends Nightmare\n",
     "            if _device_public is not None:_device_party_before=work\n"),
    # hunk 20 (@@ -2129): Heal Bell (sync)
    ("                work=cure_team(work,side,effects,eligible=acts & effects.heal_bell[move])\n"
     "            work=_nightmare_sync(_nightmare_before,work,_device_public=_device_public)\n",
     "                work=cure_team(work,side,effects,eligible=acts & effects.heal_bell[move])\n"),
    # hunk 21 (@@ -2136): Aromatherapy
    ("            _nightmare_before=work   # Gen 3 batch W13: and Aromatherapy's\n"
     "            work=cure_party(work,side,effects,eligible=_aromatherapy)\n"
     "            work=_nightmare_sync(_nightmare_before,work,_device_public=_device_public)\n",
     "            work=cure_party(work,side,effects,eligible=_aromatherapy)\n"),
    # hunk 22 (@@ -2215): the four members' move effects (Ingrain, Nightmare, Ghost Curse, Memento)
    ("                    & jnp.any(_drop_blocked & (jnp.clip(_drop_old+_drop,-6,6)!=_drop_old),axis=1))\n"
     "            if table.residual_volatiles is not None:\n"
     "                # Gen 3 batch W13 (WIRE-RULINGS M09b): the four members' move effects, through residual_volatiles' lane\n"
     "                # functions. `move` is the post-Sleep-Talk move; `hit` already holds accuracy (true for all four in Gen 3)\n"
     "                # and Protect (protectable: Nightmare and Memento, not Curse or Ingrain); Status moves ignore type immunity\n"
     "                # (data/mods/gen3/scripts.ts:329-331), so `immune` is not read. None of the four has bypasssub.\n"
     "                _w13=table.residual_volatiles\n"
     "                # Ingrain (data/moves.ts:9614-9645): the user's ROOTED bit; an existing one fails (no onRestart).\n"
     "                # -start|USER|move: Ingrain. The trap and drag-out gates are state.py's and phazing.py's ROOTED reads.\n"
     "                _w13_ingrain=residual_volatiles.ingrain_use(_w13,move,volatile=_active(work.volatile,work,side),acts=acts)\n"
     "                work=work._replace(volatile=_set_active(work.volatile,work,side,_w13_ingrain.volatile))\n"
     "                # Nightmare (data/moves.ts:12706-12734): an asleep target without a Substitute; -start|TARGET|Nightmare.\n"
     "                _w13_nightmare=residual_volatiles.nightmare_use(_w13,move,target_volatile=_active(work.volatile,work,foe),\n"
     "                    target_status=_active(work.status,work,foe),target_hp=_active(work.hp,work,foe),\n"
     "                    target_substitute_hp=_active(work.substitute_hp,work,foe),hit=hit,acts=acts)\n"
     "                work=work._replace(volatile=_set_active(work.volatile,work,foe,_w13_nightmare.volatile))\n"
     "                # Ghost Curse (data/moves.ts:3269-3311, data/mods/gen4/moves.ts:268-288): Ghost by the user's CURRENT types\n"
     "                # (Color Change, Trace and Transform write work.types). The volatile first (-start|TARGET|Curse|[of] USER),\n"
     "                # then directDamage(maxhp/2) on the user (sim/battle.ts:2241-2292: no Damage event, -damage|USER|hp with no\n"
     "                # [from]); the user may faint. A Substitute or an existing curse fails it with no cost. The stages were\n"
     "                # kept above (_curse_ghost); the non-Ghost form is effects.CURSE_BOOSTS' self boosts, unchanged.\n"
     "                _w13_curse=residual_volatiles.curse_use(_w13,move,user_types=_active(work.types,work,side),\n"
     "                    user_hp=_active(work.hp,work,side),user_max_hp=_active(work.max_hp,work,side),\n"
     "                    target_volatile=_active(work.volatile,work,foe),target_hp=_active(work.hp,work,foe),\n"
     "                    target_substitute_hp=_active(work.substitute_hp,work,foe),hit=hit,acts=acts)\n"
     "                work=work._replace(volatile=_set_active(work.volatile,work,foe,_w13_curse.target_volatile))\n"
     "                work=work._replace(hp=_set_active(work.hp,work,side,_w13_curse.user_hp))\n"
     "                # Memento (data/moves.ts:11630-11648): Atk -2, SpA -2 on the target, capped first; then the target's\n"
     "                # Clear Body / White Smoke / Hyper Cutter (effects.drop_block) on the capped deltas, then Mist on what is\n"
     "                # left (WIRE-RULINGS M09b.R2: the ability's holder has Speed, the side none); then selfdestruct ifHit faints\n"
     "                # the user whenever the move hit (sim/battle-actions.ts:1346-1348), whatever the drop did. Protect (in\n"
     "                # `hit`) and a Substitute fail the move: no drop and no faint.\n"
     "                _w13_old=_active(work.boosts,work,foe)\n"
     "                _w13_block=effects.drop_block[_active(work.ability,work,foe)]\n"
     "                _w13_memento=residual_volatiles.memento_use(_w13,move,target_boosts=_w13_old,drop_block=_w13_block,\n"
     "                    target_hp=_active(work.hp,work,foe),target_substitute_hp=_active(work.substitute_hp,work,foe),\n"
     "                    user_hp=_active(work.hp,work,side),hit=hit,acts=acts)\n"
     "                _w13_request=jnp.where(_w13_block & (_w13.memento_boosts[move]<0),0,_w13.memento_boosts[move])\n"
     "                if table.side_conditions is not None:\n"
     "                    _w13_mist=side_rules.mist_gate(side_rules.from_state(work),foe,_w13_request,target_stages=_w13_old,\n"
     "                        other_mon=_w13_memento.lands,effect_kind=side_rules.EFFECT_MOVE)\n"
     "                    _w13_request=jnp.where(_w13_memento.lands[:,None],_w13_mist.boosts,_w13_request)\n"
     "                    if _lifecycle_trace:_public_trace=status_callbacks.unknown(_public_trace,_w13_mist.activated)\n"
     "                work=work._replace(boosts=_set_active(work.boosts,work,foe,jnp.where(_w13_memento.lands[:,None],\n"
     "                    jnp.clip(_w13_old+_w13_request,-6,6),_w13_old)))\n"
     "                if _device_public is not None:\n"
     "                    device_public.volatile(_device_public,work,side,'ingrain',_w13_ingrain.started,_w13_ingrain.started)\n"
     "                    device_public.volatile(_device_public,work,foe,'nightmare',_w13_nightmare.started,_w13_nightmare.started)\n"
     "                    device_public.volatile(_device_public,work,foe,'curse',_w13_curse.started,_w13_curse.started)\n"
     "                    # The cost's -damage|USER|hp (no [from]) is damage TAKEN by the user, as src/pokezero/showdown.py:3911-3934\n"
     "                    # counts every -damage (a KO's 0 fnt included); it is never DEALT: the move window's actor is the\n"
     "                    # damaged mon itself (:3936-3941), so no device_public.damage call either.\n"
     "                    device_public.hp_line(_device_public,work,side,_w13_curse.cost>0,source_class=device_public.HP_ACTION)\n"
     "                    device_public.reveal_ability(_device_public,work,foe,_w13_memento.blocked)\n"
     "                    device_public.observe(_device_public,work,_w13_memento.lands)\n"
     "                # The Memento user's faint, after the drop (no HP line: faint only, as Self-Destruct's).\n"
     "                work=work._replace(hp=_set_active(work.hp,work,side,\n"
     "                    jnp.where(_w13_memento.lands,_w13_memento.user_hp,_active(work.hp,work,side))))\n"
     "                if _device_public is not None:\n"
     "                    device_public.observe(_device_public,work,_w13_memento.lands,record_damage=False)\n"
     "                if _lifecycle_trace:\n"
     "                    # No owning lifecycle receipt exists for these lines yet: every executing member is UNKNOWN (fail closed).\n"
     "                    _public_trace=status_callbacks.unknown(_public_trace,acts & (_w13.ingrain[move] | _w13.nightmare[move]\n"
     "                        | _w13.memento[move] | _w13_curse.ghost))\n",
     "                    & jnp.any(_drop_blocked & (jnp.clip(_drop_old+_drop,-6,6)!=_drop_old),axis=1))\n"),
    # hunk 23 (@@ -2382): a primary sleep (before)
    ("                    _active(work.status,work,foe),status,status_callbacks.PRIMARY,eligible=apply_status)\n"
     "            _nightmare_before=work   # Gen 3 batch W13: a primary sleep (Spore, Hypnosis, ...) is a new sleep start\n",
     "                    _active(work.status,work,foe),status,status_callbacks.PRIMARY,eligible=apply_status)\n"),
    # hunk 24 (@@ -2391): a primary sleep (sync)
    ("                    jnp.where(apply_status,False,_active(work.rest_origin,work,foe))))\n"
     "            work=_nightmare_sync(_nightmare_before,work,_device_public=_device_public)\n",
     "                    jnp.where(apply_status,False,_active(work.rest_origin,work,foe))))\n"),
    # hunk 25 (@@ -2456): Synchronize / status berries after a primary status
    ("                _nightmare_before=work   # Gen 3 batch W13: Synchronize / the status berries inside after_status_event\n"
     "                if _lifecycle_trace:\n"
     "                    work,_public_trace=secondaries.after_status_event(work,side,foe,status,table.secondary,\n"
     "                        applied=apply_status,item_table=table.items,_status_trace=_public_trace,_device_public=_device_public)\n"
     "                else:\n"
     "                    work=secondaries.after_status_event(work,side,foe,status,table.secondary,\n"
     "                        applied=apply_status,item_table=table.items,_device_public=_device_public)\n"
     "                work=_nightmare_sync(_nightmare_before,work,_device_public=_device_public)\n",
     "                if _lifecycle_trace:\n"
     "                    work,_public_trace=secondaries.after_status_event(work,side,foe,status,table.secondary,\n"
     "                        applied=apply_status,item_table=table.items,_status_trace=_public_trace,_device_public=_device_public)\n"
     "                else:\n"
     "                    work=secondaries.after_status_event(work,side,foe,status,table.secondary,\n"
     "                        applied=apply_status,item_table=table.items,_device_public=_device_public)\n"),
    # hunk 26 (@@ -2539): secondary statuses (before)
    ("                    acts & hit & table.encore.move[move],active=live,captured_encore=_encore_capture)\n"
     "        _nightmare_before=work   # Gen 3 batch W13: secondary statuses and their berry cures (secondaries.apply)\n",
     "                    acts & hit & table.encore.move[move],active=live,captured_encore=_encore_capture)\n"),
    # hunk 27 (@@ -2553): secondary statuses (sync); its first line is GEN3_W15_TRANSITION_DELTA[8]'s last previous line
    ("                    substitute_hit=hits_sub,item_table=table.items,_device_public=_device_public)\n"
     "        work=_nightmare_sync(_nightmare_before,work,_device_public=_device_public)\n",
     "                    substitute_hit=hits_sub,item_table=table.items,_device_public=_device_public)\n"),
    # hunk 28 (@@ -2587): Effect Spore on the attacker (before)
    ("                    jnp.where(thawed,0,_active(work.status_counter,work,foe))))\n"
     "        _nightmare_before=work   # Gen 3 batch W13: an Effect Spore sleep on the attacker (apply_contact) is a new sleep\n",
     "                    jnp.where(thawed,0,_active(work.status_counter,work,foe))))\n"),
    # hunk 29 (@@ -2601): Effect Spore on the attacker (sync); the first line alone occurs twice, the pair once
    ("                    sleep_roll=effect_draws[rows,side,2],infatuation_table=table.infatuation)\n"
     "        work=_nightmare_sync(_nightmare_before,work,_device_public=_device_public)\n",
     "                    sleep_roll=effect_draws[rows,side,2],infatuation_table=table.infatuation)\n"),
    # hunk 30 (@@ -2778): a copied Insomnia / Vital Spirit
    ("            # Gen < 5 eachEvent('Update') after the action (sim/battle.ts:2938): a copied curing ability or Own Tempo acts now.\n"
     "            _nightmare_before=work   # Gen 3 batch W13: a copied Insomnia / Vital Spirit wakes the user (cureStatus)\n"
     "            work,_transform_cured,_transform_unconfused=shift.update_cure(work,side,_transform_copied,table.entry)\n"
     "            work=_nightmare_sync(_nightmare_before,work,_device_public=_device_public)\n",
     "            # Gen < 5 eachEvent('Update') after the action (sim/battle.ts:2938): a copied curing ability or Own Tempo acts now.\n"
     "            work,_transform_cured,_transform_unconfused=shift.update_cure(work,side,_transform_copied,table.entry)\n"),
    # hunk 31 (@@ -2913): the 20-event residual list and its three residual_ties tie columns
    ("    # a position is a rank of all 14 keys and the loop never reorders (its invariants a, b), so POSITIONS gates each handler.\n"
     "    # Gen 3 batch W13 (WIRE-RULINGS M09b.R1, X12): Ingrain (subOrder 1), Nightmare (7) and Curse (8) join as events 14-19\n"
     "    # (20 events), each pair tied by its own residual_ties column; the multiplier 64 still exceeds the span 2*19+1-2 = 37.\n"
     "    _all_positions = _lifecycle_trace and table.entry is None   # R2: lifecycle mode without Speed Boost's accounting call\n"
     "    event_sides = jnp.array(residual_order.EVENT_SIDES)\n"
     "    event_suborder = jnp.array(residual_order.EVENT_SUBORDER)\n"
     "    tie = jnp.concatenate((draws[:,1,0,None] ^ sides,\n"
     "        draws[:,0,9,None] ^ sides,draws[:,0,10,None] ^ sides,draws[:,1,9,None] ^ sides,\n"
     "        effect_draws[:,0,3,None] ^ sides,draws[:,1,11,None] ^ sides,\n"
     "        jnp.broadcast_to(sides,(draws.shape[0],2)),\n"
     "        # Gen 3 batch W13 (X12): events 14-19, Ingrain, Nightmare, Curse, each pair on its own residual_ties column\n"
     "        # (RESIDUAL_TIE_COLUMN: 0, 1, 2), never an existing draws/effect column.\n"
     "        residual_tie_draws[:,0,None] ^ sides,residual_tie_draws[:,1,None] ^ sides,\n"
     "        residual_tie_draws[:,2,None] ^ sides),axis=1)\n",
     "    # a position is a rank of all 14 keys and the loop never reorders (its invariants a, b), so POSITIONS gates each handler.\n"
     "    _all_positions = _lifecycle_trace and table.entry is None   # R2: lifecycle mode without Speed Boost's accounting call\n"
     "    event_sides = jnp.array(residual_order.EVENT_SIDES)\n"
     "    event_suborder = jnp.array(residual_order.EVENT_SUBORDER)\n"
     "    tie = jnp.concatenate((draws[:,1,0,None] ^ sides,\n"
     "        draws[:,0,9,None] ^ sides,draws[:,0,10,None] ^ sides,draws[:,1,9,None] ^ sides,\n"
     "        effect_draws[:,0,3,None] ^ sides,draws[:,1,11,None] ^ sides,\n"
     "        jnp.broadcast_to(sides,(draws.shape[0],2))),axis=1)\n"),
    # hunk 32 (@@ -2933): the three event kinds
    ("        yawn_event = residual_order.is_kind(event,'yawn')\n"
     "        ingrain_event = residual_order.is_kind(event,'ingrain')\n"
     "        nightmare_event = residual_order.is_kind(event,'nightmare')\n"
     "        curse_event = residual_order.is_kind(event,'curse')\n",
     "        yawn_event = residual_order.is_kind(event,'yawn')\n"),
    # hunk 33 (@@ -2967): Shed Skin's sleep cure
    ("                    _public_trace=status_callbacks.unknown(_public_trace,_shed_skin_cure)\n"
     "                _nightmare_before=work\n"
     "                work=work._replace(**{name:_set_active(getattr(work,name),work,side,\n"
     "                    jnp.where(_shed_skin_cure,jnp.zeros_like(_active(getattr(work,name),work,side)),_active(getattr(work,name),work,side)))\n"
     "                    for name in ('status','status_counter','sleep_skipped','rest_origin')})\n"
     "                work=_nightmare_sync(_nightmare_before,work,_device_public=_device_public)   # W13: a Shed Skin sleep cure\n",
     "                    _public_trace=status_callbacks.unknown(_public_trace,_shed_skin_cure)\n"
     "                work=work._replace(**{name:_set_active(getattr(work,name),work,side,\n"
     "                    jnp.where(_shed_skin_cure,jnp.zeros_like(_active(getattr(work,name),work,side)),_active(getattr(work,name),work,side)))\n"
     "                    for name in ('status','status_counter','sleep_skipped','rest_origin')})\n"),
    # hunk 34 (@@ -3219): the Yawn sleep (before)
    ("            _yawn_counter=_active(work.yawn_counter,work,side)\n"
     "            _nightmare_before=work   # W13: the Yawn sleep and its after_status_event (Lum) below, synced after both\n",
     "            _yawn_counter=_active(work.yawn_counter,work,side)\n"),
    # hunk 35 (@@ -3240): the Yawn sleep (sync), then the three residual handlers
    ("            elif _device_public is not None:device_public.observe(_device_public,work,_yawn_sleep)\n"
     "            work=_nightmare_sync(_nightmare_before,work,_device_public=_device_public)\n"
     "        if order in residual_order.POSITIONS['ingrain']:   # W13: elsewhere no ingrain event sorts here\n"
     "            # Gen 3 batch W13: Ingrain's onResidual (data/moves.ts:9629-9631; 10/1, data/mods/gen4/moves.ts:703-704). A living\n"
     "            # ROOTED holder below max HP heals max(1, floor(maxhp/16)), capped: -heal|X|hp|[from] Ingrain (bare name; a pre-item\n"
     "            # HP line: belief.py's pre-item tag list). Silent at full HP (sim/battle.ts:2308). A fainted holder is skipped.\n"
     "            if table.residual_volatiles is not None:\n"
     "                _ingrain=residual_volatiles.ingrain_residual(_active(work.volatile,work,side),_active(work.hp,work,side),\n"
     "                    _active(work.max_hp,work,side),eligible=eligible & ingrain_event)\n"
     "                work=work._replace(hp=_set_active(work.hp,work,side,_ingrain.hp))\n"
     "                if _lifecycle_trace:_public_trace=status_callbacks.unknown(_public_trace,eligible & ingrain_event\n"
     "                    & ((_active(work.volatile,work,side)&jnp.uint32(residual_volatiles.ROOTED))!=0))\n"
     "                if _device_public is not None:\n"
     "                    device_public.hp_line(_device_public,work,side,_ingrain.amount>0,source_class=device_public.HP_PRE_ITEM)\n"
     "        if order in residual_order.POSITIONS['nightmare']:   # W13: elsewhere no nightmare event sorts here\n"
     "            # Gen 3 batch W13: Nightmare's onResidual (data/moves.ts:12725-12728; 10/7, data/mods/gen4/moves.ts:991-992):\n"
     "            # max(1, floor(maxhp/4)), capped at the HP: -damage|X|hp|[from] Nightmare (post-item, belief.py:2570). The residual\n"
     "            # does not re-check sleep; the bit is cleared wherever the sleep ends (_nightmare_sync).\n"
     "            if table.residual_volatiles is not None:\n"
     "                _nightmare=residual_volatiles.nightmare_residual(_active(work.volatile,work,side),_active(work.hp,work,side),\n"
     "                    _active(work.max_hp,work,side),eligible=eligible & nightmare_event)\n"
     "                work=work._replace(hp=_set_active(work.hp,work,side,_nightmare.hp))\n"
     "                if _lifecycle_trace:_public_trace=status_callbacks.unknown(_public_trace,_nightmare.amount>0)\n"
     "                if _device_public is not None:\n"
     "                    device_public.hp_line(_device_public,work,side,_nightmare.amount>0,source_class=device_public.HP_POST_ITEM)\n"
     "        if order in residual_order.POSITIONS['curse']:   # W13: elsewhere no curse event sorts here\n"
     "            # Gen 3 batch W13: Curse's onResidual (data/moves.ts:3303-3305; 10/8, data/mods/gen4/moves.ts:284-285):\n"
     "            # max(1, floor(maxhp/4)), capped: -damage|X|hp|[from] Curse (post-item, belief.py:2571).\n"
     "            if table.residual_volatiles is not None:\n"
     "                _curse=residual_volatiles.curse_residual(_active(work.volatile,work,side),_active(work.hp,work,side),\n"
     "                    _active(work.max_hp,work,side),eligible=eligible & curse_event)\n"
     "                work=work._replace(hp=_set_active(work.hp,work,side,_curse.hp))\n"
     "                if _lifecycle_trace:_public_trace=status_callbacks.unknown(_public_trace,_curse.amount>0)\n"
     "                if _device_public is not None:\n"
     "                    device_public.hp_line(_device_public,work,side,_curse.amount>0,source_class=device_public.HP_POST_ITEM)\n",
     "            elif _device_public is not None:device_public.observe(_device_public,work,_yawn_sleep)\n"),
    # hunk 36 (@@ -3263): Forecast after the two new damaging kinds
    ("        # a later callback, and latch its lifecycle refusal before later residual handlers qualify their writes.\n"
     "        if order in (residual_order.POSITIONS['seed'] | residual_order.POSITIONS['status'] | residual_order.POSITIONS['wrap']\n"
     "                | residual_order.POSITIONS['nightmare'] | residual_order.POSITIONS['curse']):   # W13: two more damaging kinds\n",
     "        # a later callback, and latch its lifecycle refusal before later residual handlers qualify their writes.\n"
     "        if order in residual_order.POSITIONS['seed'] | residual_order.POSITIONS['status'] | residual_order.POSITIONS['wrap']:\n"),
    # hunk 37 (@@ -3326): FAINT_CLEAR; the previous text is PART3_TRANSITION_DELTA's clearVolatile current text
    ("    # clearVolatile at the faint also ends Destiny Bond (design 2.4) and volatiles['truant'] (24c80eef), and (Gen 3 batch\n"
     "    # W13, g07_volatile_bits.md bits 3, 18, 19) ingrain, nightmare and curse: residual_volatiles.FAINT_CLEAR.\n"
     "    work=work._replace(volatile=jnp.where(work.hp>0,work.volatile,\n"
     "        work.volatile & jnp.uint32(~(DESTINY_BOND|TRUANT|residual_volatiles.FAINT_CLEAR)&0xffffffff)))\n",
     "    # clearVolatile at the faint also ends Destiny Bond (design 2.4) and volatiles['truant'] (24c80eef).\n"
     "    work=work._replace(volatile=jnp.where(work.hp>0,work.volatile,\n"
     "        work.volatile & jnp.uint32(~(DESTINY_BOND|TRUANT)&0xffffffff)))\n"),
    # hunk 38 (@@ -3366): the saved suspended-turn copy, zero otherwise
    ("    work = work._replace(random_power_draws=jnp.where(defer_residual[:,None],random_power_draws,0))\n"
     "    # Gen 3 batch W13: and of the residual_ties stream (all eight columns, verbatim), zero otherwise.\n"
     "    work = work._replace(residual_tie_draws=jnp.where(defer_residual[:,None],residual_tie_draws,0))\n",
     "    work = work._replace(random_power_draws=jnp.where(defer_residual[:,None],random_power_draws,0))\n"),
)

# (current text, previous text): the wave-1 integration's W15 merge (4bda9fbbb7: Magnitude, Present, Tri Attack on the W03b
# random_power stream), exactly the first-parent diff 2effffe5cd -> 4bda9fbbb7 of transition.py (9 hunks), one pair per
# hunk in file order, each the hunk's minimal unique region. Undone first; the result must be the W13 merge's source
# byte for byte (BEFORE_W15_TRANSITION_SHA256).
GEN3_W15_TRANSITION_DELTA = (
    # hunk 1 (@@ -47)
    ("from . import side_conditions as side_rules\n"
     "from . import random_power\n",
     "from . import side_conditions as side_rules\n"),
    # hunk 2 (@@ -93); its context line is W13's MoveTable field
    ("    residual_volatiles: residual_volatiles.ResidualVolatileTable | None = None\n"
     "    # Gen 3 batch W15 (M11c): the Magnitude, Present and Tri Attack rows (random_power.RandomPowerTable), appended last.\n"
     "    random_power: random_power.RandomPowerTable | None = None\n",
     "    residual_volatiles: residual_volatiles.ResidualVolatileTable | None = None\n"),
    # hunk 3 (@@ -131); its previous last line is W13's tables_from_metadata line
    ("        formula_moves=formula_rules.from_metadata(metadata),side_conditions=side_rules.from_metadata(metadata),\n"
     "        residual_volatiles=residual_volatiles.from_metadata(metadata),\n"
     "        random_power=random_power.from_metadata(metadata))\n",
     "        formula_moves=formula_rules.from_metadata(metadata),side_conditions=side_rules.from_metadata(metadata),\n"
     "        residual_volatiles=residual_volatiles.from_metadata(metadata))\n"),
    # hunk 4 (@@ -1418): the resolved power
    ("            if _lifecycle_trace:_public_trace=status_callbacks.unknown(_public_trace,acts & (power!=_static_power))\n"
     "        _w15=None\n"
     "        _w15_no_hit=jnp.zeros_like(acts)\n"
     "        if table.random_power is not None:\n"
     "            # Gen 3 batch W15 (M11c.R1, X10, X4): Magnitude's onModifyMove i = random(100) (data/moves.ts:10907-10931) and\n"
     "            # Present's rand = random(10) (:13933-13945) run in useMoveInner's ModifyMove (data/mods/gen3/scripts.ts:163; X7\n"
     "            # 4.1), before the move line (:188), TryMove (:212) and the accuracy roll: a miss, Protect or an immunity still\n"
     "            # takes the draw. It is the EXECUTING user's own column of the one W03b stream (random_power_draws, already the\n"
     "            # saved copy on a resumed turn); `move` is the executed move (a Sleep Talk call included). Called qualified (X4)\n"
     "            # before every power-dependent step (the BasePower chain traits.base_power(table.combat, ...) and gen3_damage\n"
     "            # below), as random_power.py:154-158 says.\n"
     "            # The lifecycle observers read the static power: an acting Magnitude / Present is UNKNOWN there (fail closed).\n"
     "            _w15=random_power.resolve_power(table.random_power,move,power,random_power_draws[rows,side])\n"
     "            power=_w15.power\n"
     "            if _lifecycle_trace:_public_trace=status_callbacks.unknown(_public_trace,\n"
     "                acts & (table.random_power.magnitude[move] | table.random_power.present[move]))\n",
     "            if _lifecycle_trace:_public_trace=status_callbacks.unknown(_public_trace,acts & (power!=_static_power))\n"),
    # hunk 5 (@@ -1491): Present's heal branch never crits
    ("            critical=critical & ~_w03b_psywave\n"
     "        if _w15 is not None:\n"
     "            # Gen 3 batch W15 (M11c.R3): Present's heal branch (basePower 0) returns from getDamage before the crit roll\n"
     "            # (sim/battle-actions.ts:1678 vs :1682-1701): no critical hit (random_power.critical).\n"
     "            critical=random_power.critical(_w15.heal,critical)\n",
     "            critical=critical & ~_w03b_psywave\n"),
    # hunk 6 (@@ -1542): Present's heal branch deals no damage
    ("            if _lifecycle_trace:_public_trace=status_callbacks.unknown(_public_trace,acts & _w03b_psywave)\n"
     "        if _w15 is not None:\n"
     "            # Gen 3 batch W15 (M11c.R3): Present's heal branch deals no damage (getDamage returns undefined at\n"
     "            # sim/battle-actions.ts:1678; random_power.damage), so no HP, Substitute, Counter / Mirror Coat or drain write\n"
     "            # below sees a positive amount. gen3_damage already gives 0 at power 0; this keeps any override from writing one.\n"
     "            damage=random_power.damage(_w15.heal,damage)\n",
     "            if _lifecycle_trace:_public_trace=status_callbacks.unknown(_public_trace,acts & _w03b_psywave)\n"),
    # hunk 7 (@@ -1800): Present's heal (landed hit, Substitute fail, full-HP failure); the context line alone occurs twice
    ("                jnp.where(physical | table.damage_moves.hidden_power[move],1,2),_taken_kind[rows,foe]))\n"
     "        if _w15 is not None:\n"
     "            # Gen 3 batch W15 (M11c.R2, R3): Present's heal branch (move.heal = [1, 4], data/moves.ts:13936). It reaches\n"
     "            # runMoveEffects only on a landed hit: accuracy passed, no Protect, no natural immunity (a Ghost target, -immune\n"
     "            # after the roll) and no Wonder Guard (`hit` and `immune` above). Against a Substitute the Gen 3 view's\n"
     "            # onTryPrimaryHit ignores move.infiltrates, getDamage returns undefined and it prints -fail|USER and returns null\n"
     "            # (data/mods/gen4/moves.ts:1309-1318): no heal and no Substitute damage, kept apart from the helper's `failed`,\n"
     "            # which is only the full-HP failure (-fail|TARGET|heal, sim/battle-actions.ts:1261-1266). Otherwise\n"
     "            # floor(baseMaxhp / 4) (:1268-1269), capped at the missing HP (sim/pokemon.ts heal; sim/battle.ts:2294-2335):\n"
     "            # -heal|TARGET|hp/max. The heal is no damage and no DamagingHit (no -damage, no Counter record above, no contact\n"
     "            # ability, Color Change or Revenge record below: each needs dealt > 0), but it IS a Hit: the target's Hit event\n"
     "            # runs after a successful heal (sim/battle-actions.ts:1342), so a Focus Punch holder still loses focus; the\n"
     "            # full-HP failure `continue`s before that event (:1266), so _w15_no_hit removes it from focus_punch.hit below.\n"
     "            _w15_landed=acts & hit & ~immune\n"
     "            _w15_heal=random_power.present_heal(_w15.heal,_active(work.hp,work,foe),_active(work.max_hp,work,foe),\n"
     "                landed=_w15_landed,substitute=_active(work.substitute_hp,work,foe)>0)\n"
     "            work=work._replace(hp=_set_active(work.hp,work,foe,_active(work.hp,work,foe)+_w15_heal.amount))\n"
     "            _w15_no_hit=_w15_heal.failed\n"
     "            if _device_public is not None:\n"
     "                # The -heal line is an action-phase HP line, as Giga Drain's below (device_public.hp_line, HP_ACTION).\n"
     "                device_public.hp_line(_device_public,work,foe,_w15_heal.amount>0,source_class=device_public.HP_ACTION)\n"
     "                device_public.observe(_device_public,work,acts)\n"
     "            if _lifecycle_trace:_public_trace=status_callbacks.unknown(_public_trace,acts & _w15.heal)\n",
     "                jnp.where(physical | table.damage_moves.hidden_power[move],1,2),_taken_kind[rows,foe]))\n"),
    # hunk 8 (@@ -1891): the full-HP failure is not a Hit for Focus Punch; the context line alone occurs twice
    ("        if table.focus_punch is not None:\n"
     "            work=focusing.hit(work,side,move,table.focus_punch,eligible=acts & hit & ~immune & ~hits_sub & ~_w15_no_hit)\n",
     "        if table.focus_punch is not None:\n"
     "            work=focusing.hit(work,side,move,table.focus_punch,eligible=acts & hit & ~immune & ~hits_sub)\n"),
    # hunk 9 (@@ -2673): Tri Attack's secondary status from the random_power column, in both secondaries.apply calls
    ("                    work.ability[rows[:,None],sides,work.active],work.hp[rows[:,None],sides,work.active])\n"
     "            # Gen 3 batch W15 (M11c.R1, R4): Tri Attack's 20% secondary is the existing `secondary` coordinate (Serene Grace\n"
     "            # doubles it inside secondary.apply); only when it passes is the status sampled from the acting side's\n"
     "            # random_power column (random_power.secondary_chance / secondary_status, v % 3 -> brn, par, frz), and the status\n"
     "            # then goes through secondary.apply's existing law unchanged. Other rows keep their static chance and status.\n"
     "            if _lifecycle_trace:\n"
     "                work,_public_trace=secondaries.apply(work,side,move,secondary_draws[rows,side],table.secondary,\n"
     "                    eligible=acts & hit & ~immune,effective_weather=effective_weather,\n"
     "                    substitute_hit=hits_sub,item_table=table.items,_status_trace=_public_trace,\n"
     "                    _secondary_status_context=_direct_hit_context if _direct_hit_context is not None and _direct_hit_registered else None,_device_public=_device_public,\n"
     "                    random_power_table=table.random_power,\n"
     "                    random_power_draw=None if table.random_power is None else random_power_draws[rows,side])\n"
     "            else:\n"
     "                work=secondaries.apply(work,side,move,secondary_draws[rows,side],table.secondary,\n"
     "                    eligible=acts & hit & ~immune,effective_weather=effective_weather,\n"
     "                    substitute_hit=hits_sub,item_table=table.items,_device_public=_device_public,\n"
     "                    random_power_table=table.random_power,\n"
     "                    random_power_draw=None if table.random_power is None else random_power_draws[rows,side])\n",
     "                    work.ability[rows[:,None],sides,work.active],work.hp[rows[:,None],sides,work.active])\n"
     "            if _lifecycle_trace:\n"
     "                work,_public_trace=secondaries.apply(work,side,move,secondary_draws[rows,side],table.secondary,\n"
     "                    eligible=acts & hit & ~immune,effective_weather=effective_weather,\n"
     "                    substitute_hit=hits_sub,item_table=table.items,_status_trace=_public_trace,\n"
     "                    _secondary_status_context=_direct_hit_context if _direct_hit_context is not None and _direct_hit_registered else None,_device_public=_device_public)\n"
     "            else:\n"
     "                work=secondaries.apply(work,side,move,secondary_draws[rows,side],table.secondary,\n"
     "                    eligible=acts & hit & ~immune,effective_weather=effective_weather,\n"
     "                    substitute_hit=hits_sub,item_table=table.items,_device_public=_device_public)\n"),
)

# The wave-1 integration's position-zero accounting anchor amendment, made after the W15 merge (its reversal precedes
# W15's and must give AFTER_W15_TRANSITION_SHA256). One pair: the ability gate gains `or (_lifecycle_trace and order == 0)`
# and its explanatory comment is rewritten (since W13 position 0 is Ingrain's, not an ability position). The pair runs
# from the comment's third line through the gate line; the gate line occurs once. It touches no W15 or W13 region.
GEN3_INT1_RESIDUAL_ANCHOR_TRANSITION_DELTA = (
    ("        # skips those accounting calls too; one with a false mask only re-ORs the ledger's sticky refusal into the tape.\n"
     "        # Since Gen 3 batch W13, position 0 always holds an Ingrain event (its subOrder 1 is the lowest) and\n"
     "        # POSITIONS['ability'] is 1, 2, 3, 11, so lifecycle mode also emits this gate at position 0. There ability_event is\n"
     "        # all false: Speed Boost's accounting call only performs that OR, before any position-0 reader of the tape refusal\n"
     "        # (Encore's kernel-risk branch below), and Shed Skin cures, boosts and reveals nothing (step_with_chance refuses a\n"
     "        # device observer in lifecycle mode). Without the entry table _all_positions keeps them all.\n"
     "        if (order in residual_order.POSITIONS['ability'] or _all_positions or (_lifecycle_trace and order == 0)):\n",
     "        # skips those accounting calls too; one with a false mask only re-ORs the ledger's sticky refusal into the tape, which\n"
     "        # Speed Boost's call at position 0 (the loop's first) has done. Without the entry table _all_positions keeps them all.\n"
     "        if order in residual_order.POSITIONS['ability'] or _all_positions:\n"),
)

# (current text, previous text): Gen 3 wave 2, batch W05 (multi-hit) refitted on K a99c37495e (VERDICT-W05-DESIGN; the
# engine-core merge: its ten conflict hunks resolved K first, the W05 regions merged clean, and the two design-ruling Q5
# Nightmare snapshot/sync pairs in _w05_after_hit). Every line of the merged transition.py that is not K's, in file order:
# each current text is the W05 region with the context needed to occur exactly once in the merged source, each previous
# text the same place in K's source. Undone FIRST, before K's whole chain (GEN3_K_TRANSITION_DELTA); the result must be
# K's transition.py byte for byte (BEFORE_W05_TRANSITION_SHA256). K lines the merge changed: the closing `)` of the
# random_power tables_from_metadata line, of the residual_ties sample_chance_inputs line and of the ten-entry shapes tuple,
# and the `& ~_w05_move` gate added to six eligibility lines (two secondaries.apply, two apply_contact, two
# apply_color_change). No K line is deleted.
GEN3_W05_TRANSITION_DELTA = (
    # 1. imports (merge hunk 1: K's random_power import, then W05's three)
    ("from . import random_power\n"
     "from . import multihit as multihit_rules\n"
     "from . import held_extra as held_rules\n"
     "from .markers import FORESIGHT as _W05_FORESIGHT\n",
     "from . import random_power\n"),
    # 2. MoveTable: multihit (39) and held_extra (40) after K's random_power (38) (merge hunk 2)
    ("    random_power: random_power.RandomPowerTable | None = None\n"
     "    # Gen 3 batch W05 (WIRE-RULINGS M01): the multi-hit rows (count, Triple Kick power and re-rolled accuracy, Twineedle's\n"
     "    # per-hit secondary, per-hit contact incl. Double Kick) and the held_extra rows Triple Kick's later accuracy reads\n"
     "    # (held_extra.accuracy_hit: Bright Powder / Lax Incense). Appended with a None default; None runs no W05 hit loop.\n"
     "    multihit: multihit_rules.MultiHitTable | None = None\n"
     "    held_extra: held_rules.HeldExtraTable | None = None\n",
     "    random_power: random_power.RandomPowerTable | None = None\n"),
    # 3. tables_from_metadata (merge hunk 3: K's closing `)` becomes `,`)
    ("        random_power=random_power.from_metadata(metadata),\n"
     "        multihit=multihit_rules.from_metadata(metadata),held_extra=held_rules.from_metadata(metadata))\n",
     "        random_power=random_power.from_metadata(metadata))\n"),
    # 4. _w05_update, the per-hit Update (merged clean); its context is the following definition
    ("def _w05_update(state,table,eligible,*,_device_public=None):\n"
     "    \"\"\"Gen 3 batch W05: the per-hit Update of a multi-hit move (data/mods/gen3/scripts.ts:472, eachEvent('Update') after\n"
     "    EACH hit; WIRE-RULINGS M01.R2). The step's existing Update handlers: Lum (_lum_update) and the existing infatuation\n"
     "    Update (infatuation.update: the attract condition's source test, Oblivious, Mental Herb), each under the hit's `ran`\n"
     "    mask. W05 amendment F1: Cute Charm x Mental Herb is admitted, so a relation started by hit h's DamagingHit is cured\n"
     "    (and the herb consumed) at hit h's own Update, and a later hit may start it again (data/mods/gen3/abilities.ts:18-26,\n"
     "    data/mods/gen4/items.ts:303-319). The source test runs where this Update runs (source_update = eligible: a real\n"
     "    simulator Update, never a stand-in for one that has not run). The separate post-move Update after recoil (step,\n"
     "    source_update=_move_action_ran) is kept. No new Update handler is added here (W09 owns the rest). Gen 3 pinch berries\n"
     "    are residual-only (items.consume_pinch; data/mods/gen3/items.ts), so they are not Update handlers. `eligible` [B] is\n"
     "    the hit that ran. A named function so the per-hit call sites are countable and replaceable by tests.\"\"\"\n"
     "    return _lum_update(state,table,eligible,_device_public=_device_public,_infatuation_update=True,\n"
     "        _source_update=eligible)\n"
     "\n"
     "\n"
     "def _white_herb(state,table,side,eligible,*,_device_public=None):\n",
     "def _white_herb(state,table,side,eligible,*,_device_public=None):\n"),
    # 5. ChanceInputs.multihit at index 10, after K's residual_ties (merge hunk 4)
    ("    residual_ties: jax.Array | None = None  # [B,8]; None means the value sample_chance_inputs draws\n"
     "    # Gen 3 batch W05 (WIRE-RULINGS M01.R1/R5, X22; g01_multi_hit.md 3.3): the multihit stream, [B,2,20], salt 2645751,\n"
     "    # column bounds 8 | 16 x8 | 100 x3 | 60 x4 | 4 x4 (multihit.MULTIHIT_BOUNDS). The ACTING side's row, 1-based by hit.\n"
     "    multihit: jax.Array | None = None  # [B,2,20]; None means the value sample_chance_inputs draws\n",
     "    residual_ties: jax.Array | None = None  # [B,8]; None means the value sample_chance_inputs draws\n"),
    # 6. sample_chance_inputs (merge hunk 5: K's closing `)` becomes `,`)
    ("        residual_ties=residual_ties_chance(keys),\n"
     "        multihit=multihit_rules.multihit_chance(keys))\n",
     "        residual_ties=residual_ties_chance(keys))\n"),
    # 7. the eleven-entry ChanceInputs shapes tuple (merge hunk 6); the previous text is GEN3_W13_TRANSITION_DELTA[9]'s
    #    current text
    ("    batch = state.hp.shape[0]\n"
     "    # Gen 3 batch W05: the ELEVENTH entry (index 10, after W13's residual_ties (batch,8) at index 9) is ChanceInputs.multihit\n"
     "    # [B,2,20] (bounds multihit.MULTIHIT_BOUNDS), optional like effect/shed_skin/random_power/residual_ties; no bounds table\n"
     "    # exists here for any stream, so only its shape is checked.\n"
     "    shapes = ((batch,2,12),(batch,2),(batch,2),(batch,2),(batch,2),(batch,),(batch,2,5),(batch,2),(batch,2),(batch,8),\n"
     "              (batch,2,multihit_rules.MULTIHIT_WIDTH))\n",
     "    batch = state.hp.shape[0]\n"
     "    shapes = ((batch,2,12),(batch,2),(batch,2),(batch,2),(batch,2),(batch,),(batch,2,5),(batch,2),(batch,2),(batch,8))\n"),
    # 8. the multihit stream sampled when absent and the saved copy replayed on a resumed turn (merge hunk 7)
    ("    residual_tie_draws=jnp.where(resuming[:,None],state.residual_tie_draws,residual_tie_draws)\n"
     "    # Gen 3 batch W05 (M01.R5, X22): the multihit stream, exactly like random_power_draws above: a caller without it gets\n"
     "    # what sample_chance_inputs draws from these keys (its own fold_in, no key advance), a resumed turn replays its copy.\n"
     "    multihit_draws=chance_inputs.multihit\n"
     "    if multihit_draws is None:multihit_draws=multihit_rules.multihit_chance(splits[:,1])\n"
     "    multihit_draws=jnp.where(resuming[:,None,None],state.multihit_draws,multihit_draws)\n",
     "    residual_tie_draws=jnp.where(resuming[:,None],state.residual_tie_draws,residual_tie_draws)\n"),
    # 9. the base power each later hit re-enters (merged clean)
    ("            phase1_num,phase1_den = absorb.damage_phase1(table.absorption,typ,_active(work.volatile,work,side))\n"
     "        # Gen 3 batch W05: the base power before the BasePower chain, which each later hit of a multi-hit move re-enters\n"
     "        # (multihit.hit_power, then combat.base_power with the user's HP at that hit).\n"
     "        _w05_power0=power\n",
     "            phase1_num,phase1_den = absorb.damage_phase1(table.absorption,typ,_active(work.volatile,work,side))\n"),
    # 10. the W05 lanes (merged clean); its context is the following Bonemerang block's first line
    ("        # Gen 3 batch W05 (WIRE-RULINGS M01.R2): the lanes whose move runs the W05 hit loop below: a multihit member\n"
     "        # (multihit.hits != 0) or a per-hit contact row (Double Kick, multihit.PER_HIT_CONTACT_ROWS). Every other move,\n"
     "        # Bonemerang included, keeps the single-hit / second-hit path unchanged. The hit loop needs damage_moves.hits.\n"
     "        _w05_move=jnp.zeros_like(acts)\n"
     "        if table.multihit is not None and table.damage_moves is not None:\n"
     "            _w05_move=(table.multihit.hits[move]!=0) | table.multihit.contact_per_hit[move]\n"
     "        if table.damage_moves is not None:\n",
     "        if table.damage_moves is not None:\n"),
    # 11. Bonemerang's second hit excludes the W05 lanes (merged clean)
    ("            # Gen 3 batch W05: the multi-hit members and Double Kick run the W05 hit loop below; this keeps Bonemerang.\n"
     "            _second=(acts & hit & ~immune & (table.damage_moves.hits[move]>1) & ~_w05_move\n",
     "            _second=(acts & hit & ~immune & (table.damage_moves.hits[move]>1)\n"),
    # 12. the hit loop, with the two Q5 Nightmare snapshot/sync pairs in _w05_after_hit (merged clean, plus Q5)
    ("            foe_hp=jnp.where(_second,_foe_hp2,foe_hp)\n"
     "        # Gen 3 batch W05 (amendment): Twineedle's 20% psn row now lives in secondary.EFFECTS (equal to\n"
     "        # multihit.SECONDARY_ROWS, data/moves.ts:20153-20156); the per-hit Twineedle secondary below reads table.secondary,\n"
     "        # and the post-move secondaries.apply excludes W05 lanes.\n"
     "        _w05_total_damage=jnp.zeros_like(dealt)\n"
     "        _w05_hit_count=jnp.zeros_like(dealt)\n"
     "        if table.multihit is not None and table.damage_moves is not None:\n"
     "            # Gen 3 batch W05 (WIRE-RULINGS M01.R2-R4, X7.10, X22; the multihit module's per-hit loop contract): Gen 3's\n"
     "            # tryMoveHit loop (data/mods/gen3/scripts.ts:412-476). Accuracy, Protect, TryHit and the immunity ran once\n"
     "            # above; hit 1's crit/damage (draws[s][4], draws[s][5]), Substitute / Endure capacity, Counter record and\n"
     "            # damage reveal ran above as for any move. Per hit, in order: [hits 2+] the loop guard (target HP, user HP,\n"
     "            # user sleep unless the source is sleep-usable, the previous hit ran; scripts.ts:431-432) BEFORE Triple Kick's\n"
     "            # re-rolled accuracy (:436-462, multihit cols 9/10); crit and damage (hit 2 effect[s][0/1], hit h>=3 multihit\n"
     "            # cols 2h-5/2h-4) with this hit's BasePower chain, modifiers, statuses and types; Substitute / Endure capacity\n"
     "            # (Focus Band is refused, ported/m01.json); then for every hit: Twineedle's secondary after ModifySecondaries\n"
     "            # (sim/battle-actions.ts:1396-1411; hit 1 secondary[s], hit 2 multihit col 11), DamagingHit (contact\n"
     "            # abilities: hit 1 phazing[s] / effect[s][2], hit h multihit cols 10+h / 14+h; Color Change), and the Update\n"
     "            # (scripts.ts:472; the existing Lum and infatuation Update handlers, _w05_update). A Substitute hit does not stop the loop\n"
     "            # (moveHit returns undefined, sim/battle-actions.ts:1430-1436). Counter / Mirror Coat keep the LAST hit that\n"
     "            # reached the Pokemon (:470, :486); `_w05_total_damage` sums the real damage (totalDamage, :471; Shell Bell is\n"
     "            # W21's and refused here); dealt / hits_sub / foe_hp end as the last hit's, as Bonemerang's do. Recoil, the\n"
     "            # post-move Update and the rest of the move run once after the loop. Every W05 lane is UNKNOWN on the\n"
     "            # lifecycle tape (no per-hit owner; fail closed).\n"
     "            if table.held_extra is None:\n"
     "                raise ValueError('W05: MoveTable.multihit requires MoveTable.held_extra (Triple Kick later accuracy)')\n"
     "            if _lifecycle_trace:_public_trace=status_callbacks.unknown(_public_trace,acts & _w05_move)\n"
     "            _w05_rows=multihit_draws[rows,side]\n"
     "            _w05_effect=effect_draws[rows,side]\n"
     "            _w05_ran=acts & hit & ~immune & _w05_move\n"
     "            _w05_count=multihit_rules.hit_count(table.multihit,move,_w05_rows[:,multihit_rules.COUNT_COLUMN],\n"
     "                default=table.damage_moves.hits[move])\n"
     "            _w05_total_damage=jnp.where(_w05_ran & ~hits_sub,dealt,0)\n"
     "            _w05_hit_count=_w05_ran.astype(dealt.dtype)\n"
     "\n"
     "            def _w05_after_hit(work,h,ran,dealt_h,sub_h):\n"
     "                \"\"\"Steps 5-8 of hit `h` (1-based, static): secondary, DamagingHit (contact, Color Change), Update.\n"
     "\n"
     "                Gen 3 batch W05 on W13 (design ruling Q5): each status-writing call here has its own Nightmare snapshot\n"
     "                and sync, K's W13 convention (a status change at that site ends Nightmare on that slot), so a per-hit\n"
     "                status write is synchronised at its own hit: (a) the Twineedle secondary (secondaries.apply: its status,\n"
     "                Synchronize reflection and status-berry cures) and (b) the contact event (secondaries.apply_contact:\n"
     "                Static, Poison Point, Flame Body, Effect Spore's sleep, their reflections and berry cures). Color Change\n"
     "                writes no status. The Update (_w05_update -> _lum_update) already synchronises Lum's cure itself.\"\"\"\n"
     "                if table.secondary is not None:\n"
     "                    if h<=2:\n"
     "                        # The per-hit event selector: `_ev.drawn` is the chance witness (the simulator draws this hit's\n"
     "                        # random(100)); `_ev.reaches_target` (drawn, no Substitute took the hit) gates the application.\n"
     "                        _ev=multihit_rules.secondary_event(table.multihit,move,h,ran,sub_h,secondary_draws[rows,side],\n"
     "                            _w05_rows,shield_dust=table.secondary.dust[_active(work.ability,work,foe)])\n"
     "                        _nightmare_before=work   # Gen 3 batch W05 (Q5 site a): Twineedle's per-hit poison and its cures\n"
     "                        work=secondaries.apply(work,side,move,_ev.roll,table.secondary,eligible=_ev.reaches_target,\n"
     "                            effective_weather=effective_weather,substitute_hit=sub_h,item_table=table.items,\n"
     "                            _device_public=_device_public)\n"
     "                        work=_nightmare_sync(_nightmare_before,work,_device_public=_device_public)\n"
     "                    _ce=multihit_rules.contact_event(table.multihit,move,h,ran,dealt_h,sub_h,phazing_draws[rows,side],\n"
     "                        _w05_effect,_w05_rows)\n"
     "                    _nightmare_before=work   # Gen 3 batch W05 (Q5 site b): a per-hit contact status, an Effect Spore sleep included\n"
     "                    work=secondaries.apply_contact(work,side,move,_ce.roll,table.secondary,eligible=_ce.eligible,\n"
     "                        item_table=table.items,_device_public=_device_public,sleep_roll=_ce.sleep_roll,\n"
     "                        infatuation_table=table.infatuation)\n"
     "                    work=_nightmare_sync(_nightmare_before,work,_device_public=_device_public)\n"
     "                    work=secondaries.apply_color_change(work,side,typ,table.secondary,\n"
     "                        eligible=ran & ~sub_h & (dealt_h>0),_device_public=_device_public)\n"
     "                return _w05_update(work,table,ran,_device_public=_device_public)\n"
     "\n"
     "            work=_w05_after_hit(work,1,_w05_ran,dealt,hits_sub)\n"
     "            _w05_running=_w05_ran\n"
     "            for _w05_h in range(2,multihit_rules.MAX_HITS+1):\n"
     "                _w05_run=multihit_rules.next_hit(_w05_h,_w05_count,_w05_running,target_hp=_active(work.hp,work,foe),\n"
     "                    user_hp=_active(work.hp,work,side),user_asleep=_active(work.status,work,side)==m.SLP,\n"
     "                    sleep_usable=sleep_usable)\n"
     "                if _w05_h<=3:\n"
     "                    # Lock-On / Mind Reader's sure hit (markers.sure_hit_pair) needs a lock_on_target leaf this base does\n"
     "                    # not carry, and no admitted move sets lockon: False here (W11 binds it). Foresight is read from the\n"
     "                    # target's volatile bit (no admitted move sets it at this base either).\n"
     "                    _w05_run&=multihit_rules.later_hit_accuracy(table.multihit,move,_w05_h,accuracy,\n"
     "                        _active(work.boosts,work,side)[:,5],_active(work.boosts,work,foe)[:,6],_w05_rows,\n"
     "                        held_table=table.held_extra,target_item=_active(work.item,work,foe),\n"
     "                        foresight=(_active(work.volatile,work,foe) & jnp.uint32(_W05_FORESIGHT))!=0,\n"
     "                        sure_hit=jnp.zeros_like(acts),hustle=hustle_accuracy,compound_eyes=compound_eyes,sand_veil=sand_veil)\n"
     "                _w05_as=_active(work.stats,work,side);_w05_ds=_active(work.stats,work,foe)\n"
     "                _w05_ab=_active(work.boosts,work,side);_w05_db=_active(work.boosts,work,foe)\n"
     "                _w05_power=multihit_rules.hit_power(table.multihit,move,_w05_h,_w05_power0)\n"
     "                _w05_an,_w05_ad=(1,1);_w05_dn,_w05_dd=(1,1)\n"
     "                if table.items is not None:\n"
     "                    _w05_an,_w05_ad=held.attack_modifier(table.items,_active(work.item,work,side),\n"
     "                        _active(work.species,work,side),physical,move_type=typ)\n"
     "                    _w05_dn,_w05_dd=held.defense_modifier(table.items,_active(work.item,work,foe),\n"
     "                        _active(work.species,work,foe),physical)\n"
     "                if table.combat is not None:\n"
     "                    _w05_power=traits.base_power(table.combat,_active(work.ability,work,foe),typ,_w05_power,\n"
     "                        attacker_ability=_active(work.ability,work,side),hp=_active(work.hp,work,side),\n"
     "                        max_hp=_active(work.max_hp,work,side))\n"
     "                    _w05_an,_w05_ad=traits.attack_modifier(table.combat,_active(work.ability,work,side),\n"
     "                        _active(work.status,work,side),physical,item_num=_w05_an,item_den=_w05_ad,\n"
     "                        foe_ability=_active(work.ability,work,foe),foe_hp=_active(work.hp,work,foe))\n"
     "                    _w05_dn,_w05_dd=traits.defense_modifier(table.combat,_active(work.ability,work,foe),\n"
     "                        _active(work.status,work,foe),physical,item_num=_w05_dn,item_den=_w05_dd)\n"
     "                # getDamage reads the target's CURRENT types (a Color Change on an earlier hit; sim/battle-actions.ts).\n"
     "                _w05_types=_active(work.types,work,foe)\n"
     "                _w05_num=table.type_num[typ,_w05_types[:,0]]*table.type_num[typ,_w05_types[:,1]]\n"
     "                _w05_den=table.type_den[typ,_w05_types[:,0]]*table.type_den[typ,_w05_types[:,1]]\n"
     "                _w05_crit_roll,_w05_damage_roll=multihit_rules.hit_rolls(_w05_h,chance,_w05_effect,_w05_rows)\n"
     "                _w05_crit=_w05_crit_roll==0\n"
     "                if table.critical is not None:\n"
     "                    _w05_crit=crits.is_critical(table.critical,move,_active(work.ability,work,foe),_w05_crit_roll,\n"
     "                        item=_active(work.item,work,side),species=_active(work.species,work,side))\n"
     "                _w05_damage=m.gen3_damage(level=_active(work.level,work,side),power=_w05_power,\n"
     "                    attack=jnp.where(physical,_w05_as[:,1],_w05_as[:,3]),\n"
     "                    defense=jnp.where(physical,_w05_ds[:,2],_w05_ds[:,4]),\n"
     "                    attack_stage=jnp.where(physical,_w05_ab[:,0],_w05_ab[:,2]),\n"
     "                    defense_stage=jnp.where(physical,_w05_db[:,1],_w05_db[:,3]),\n"
     "                    physical=physical,critical=_w05_crit,halve_defense=explodes & physical,hustle=hustle,\n"
     "                    attack_num=_w05_an,attack_den=_w05_ad,defense_num=_w05_dn,defense_den=_w05_dd,\n"
     "                    weather_num=weather_num,weather_den=weather_den,phase1_num=phase1_num,phase1_den=phase1_den,\n"
     "                    stab=jnp.any(own_types==typ[:,None],axis=1) & (typ!=0),typeless=typ==0,\n"
     "                    burned=_active(work.status,work,side)==m.BRN,guts=guts,\n"
     "                    effectiveness_num=_w05_num,effectiveness_den=_w05_den,immune=_w05_num==0,\n"
     "                    roll=85+_w05_damage_roll,screen=_w04_screen)\n"
     "                _w05_hp=_active(work.hp,work,foe);_w05_sub=_active(work.substitute_hp,work,foe)\n"
     "                _w05_hits_sub=(_w05_sub>0) & ~bypass_sub\n"
     "                _w05_capacity=jnp.where(_w05_hits_sub,_w05_sub,\n"
     "                    jnp.where(enduring[rows,foe],jnp.maximum(0,_w05_hp-1),_w05_hp))\n"
     "                _w05_dealt=jnp.where(_w05_run,jnp.minimum(_w05_capacity,_w05_damage),0)\n"
     "                _w05_foe_hp=_w05_hp-jnp.where(_w05_hits_sub,0,_w05_dealt)\n"
     "                work=work._replace(hp=_set_active(work.hp,work,foe,_w05_foe_hp),\n"
     "                    substitute_hp=_set_active(work.substitute_hp,work,foe,_w05_sub-jnp.where(_w05_hits_sub,_w05_dealt,0)))\n"
     "                if _device_public is not None:\n"
     "                    device_public.damage(_device_public,work,side,jnp.where(_w05_hits_sub,0,_w05_dealt),\n"
     "                        jnp.where(_w05_hits_sub,0,_w05_dealt),_w05_run)\n"
     "                    device_public.negative_hp_line(_device_public,work,foe,_w05_run & ~_w05_hits_sub & (_w05_dealt>0),\n"
     "                        source_class=device_public.negative_items.HP_ACTION)\n"
     "                    device_public.observe(_device_public,work,_w05_run)\n"
     "                _w05_taken=_w05_run & ~_w05_hits_sub & (_w05_dealt>0)\n"
     "                _taken_amount=_taken_amount.at[rows,foe].set(jnp.where(_w05_taken,_w05_dealt,_taken_amount[rows,foe]))\n"
     "                _taken_kind=_taken_kind.at[rows,foe].set(jnp.where(_w05_taken,\n"
     "                    jnp.where(physical | table.damage_moves.hidden_power[move],1,2),_taken_kind[rows,foe]))\n"
     "                dealt=jnp.where(_w05_run,_w05_dealt,dealt)\n"
     "                hits_sub=jnp.where(_w05_run,_w05_hits_sub,hits_sub)\n"
     "                foe_hp=jnp.where(_w05_run,_w05_foe_hp,foe_hp)\n"
     "                _w05_total_damage=_w05_total_damage+jnp.where(_w05_run & ~_w05_hits_sub,_w05_dealt,0)\n"
     "                _w05_hit_count=_w05_hit_count+_w05_run.astype(dealt.dtype)\n"
     "                work=_w05_after_hit(work,_w05_h,_w05_run,_w05_dealt,_w05_hits_sub)\n"
     "                _w05_running=_w05_run\n",
     "            foe_hp=jnp.where(_second,_foe_hp2,foe_hp)\n"),
    # 13. the post-move secondary's W05 comment (merge hunk 8: K's W15 comment first)
    ("            # then goes through secondary.apply's existing law unchanged. Other rows keep their static chance and status.\n"
     "            # Gen 3 batch W05: a W05 lane ran its secondaries per hit (the hit loop above); it is excluded here (Twineedle's\n"
     "            # row is in table.secondary, so removing the exclusion would visibly re-run it).\n",
     "            # then goes through secondary.apply's existing law unchanged. Other rows keep their static chance and status.\n"),
    # 14. the lifecycle post-move secondaries.apply excludes W05 lanes (merged clean)
    ("                work,_public_trace=secondaries.apply(work,side,move,secondary_draws[rows,side],table.secondary,\n"
     "                    eligible=acts & hit & ~immune & ~_w05_move,effective_weather=effective_weather,\n",
     "                work,_public_trace=secondaries.apply(work,side,move,secondary_draws[rows,side],table.secondary,\n"
     "                    eligible=acts & hit & ~immune,effective_weather=effective_weather,\n"),
    # 15. the non-lifecycle post-move secondaries.apply excludes W05 lanes (merge hunk 9: K's call, `& ~_w05_move` added)
    ("                work=secondaries.apply(work,side,move,secondary_draws[rows,side],table.secondary,\n"
     "                    eligible=acts & hit & ~immune & ~_w05_move,effective_weather=effective_weather,\n",
     "                work=secondaries.apply(work,side,move,secondary_draws[rows,side],table.secondary,\n"
     "                    eligible=acts & hit & ~immune,effective_weather=effective_weather,\n"),
    # 16. the lifecycle post-move apply_contact excludes W05 lanes (merged clean)
    ("                # Gen 3 batch W05: a W05 lane ran its contact event per hit (the hit loop above): excluded here.\n"
     "                work,_public_trace = secondaries.apply_contact(work,side,move,phazing_draws[rows,side],table.secondary,\n"
     "                    eligible=acts & hit & (dealt>0) & ~hits_sub & ~_w05_move,item_table=table.items,_status_trace=_public_trace,\n",
     "                work,_public_trace = secondaries.apply_contact(work,side,move,phazing_draws[rows,side],table.secondary,\n"
     "                    eligible=acts & hit & (dealt>0) & ~hits_sub,item_table=table.items,_status_trace=_public_trace,\n"),
    # 17. the non-lifecycle post-move apply_contact excludes W05 lanes (merged clean)
    ("                work = secondaries.apply_contact(work,side,move,phazing_draws[rows,side],table.secondary,\n"
     "                    eligible=acts & hit & (dealt>0) & ~hits_sub & ~_w05_move,item_table=table.items,_device_public=_device_public,\n",
     "                work = secondaries.apply_contact(work,side,move,phazing_draws[rows,side],table.secondary,\n"
     "                    eligible=acts & hit & (dealt>0) & ~hits_sub,item_table=table.items,_device_public=_device_public,\n"),
    # 18. the lifecycle end-of-move Color Change excludes W05 lanes (merged clean)
    ("                # Gen 3 batch W05: a W05 lane ran Color Change per hit (the hit loop above): excluded here.\n"
     "                work,_public_trace=secondaries.apply_color_change(work,side,typ,table.secondary,\n"
     "                    eligible=acts & hit & (dealt>0) & ~hits_sub & ~_w05_move,_status_trace=_public_trace,\n",
     "                work,_public_trace=secondaries.apply_color_change(work,side,typ,table.secondary,\n"
     "                    eligible=acts & hit & (dealt>0) & ~hits_sub,_status_trace=_public_trace,\n"),
    # 19. the non-lifecycle end-of-move Color Change excludes W05 lanes (merged clean); the first line alone occurs twice
    ("                work=secondaries.apply_color_change(work,side,typ,table.secondary,\n"
     "                    eligible=acts & hit & (dealt>0) & ~hits_sub & ~_w05_move,_device_public=_device_public)\n",
     "                work=secondaries.apply_color_change(work,side,typ,table.secondary,\n"
     "                    eligible=acts & hit & (dealt>0) & ~hits_sub,_device_public=_device_public)\n"),
    # 20. the saved suspended-turn copy of the multihit stream, zero otherwise (merge hunk 10: K's residual_ties save first)
    ("    work = work._replace(residual_tie_draws=jnp.where(defer_residual[:,None],residual_tie_draws,0))\n"
     "    # Gen 3 batch W05 (M01.R5): the saved suspended-turn copy of the multihit stream, zero otherwise (as random_power_draws).\n"
     "    work = work._replace(multihit_draws=jnp.where(defer_residual[:,None,None],multihit_draws,0))\n",
     "    work = work._replace(residual_tie_draws=jnp.where(defer_residual[:,None],residual_tie_draws,0))\n"),
)

# K a99c37495e's chain, exactly as K declared it as GEN3_TRANSITION_DELTA: the integration amendment, then W15, W13, ...
GEN3_K_TRANSITION_DELTA = (GEN3_INT1_RESIDUAL_ANCHOR_TRANSITION_DELTA + GEN3_W15_TRANSITION_DELTA + GEN3_W13_TRANSITION_DELTA
                           + GEN3_W03B_TRANSITION_DELTA + GEN3_W04_TRANSITION_DELTA + GEN3_W03_TRANSITION_DELTA
                           + GEN3_W02_TRANSITION_DELTA + GEN3_W01_TRANSITION_DELTA)

# Gen 3 wave 3, W12 (M11b): declared edits on the merged source, undone FIRST. A pair is (current text, previous text) as
# above. A triple is a declared region (its first text, its last text, previous text): everything from the one occurrence
# of `first` through the next occurrence of `last` is replaced. The declaration binds a region's bounds, not the bytes
# inside it: those are bound by CURRENT_TRANSITION_SHA256. The reversal still proves that nothing OUTSIDE the declared
# edits changed, because it must reach main's W20 source byte for byte (BEFORE_WAVE3_TRANSITION_SHA256).
GEN3_W12_TRANSITION_DELTA = (
    # 1. import
    ('from . import gated_moves as gated\n', ''),
    # 2. MoveTable.gated_moves (position 44)
    ('    # Gen 3 batch W12 (M11b): Dream Eater, Snore, Fake Out, Smelling Salts, Revenge, Weather Ball (gpu_engine/gated_moves.py).\n',
     '    gated_moves: gated.GatedMoveTable | None = None\n', ''),
    # 3-5. tables_from_metadata: the optional table and the two flinch rows joined to the secondary table
    ("    # Gen 3 batch W12: Fake Out's 100% and Snore's 30% flinch secondaries",
     '        _secondary_rows = gated.with_flinch_rows(_secondary_rows, gated_table)\n', ''),
    ('        _secondary_rows,talking.from_metadata(metadata)',
     '        secondaries.from_metadata(metadata),talking.from_metadata(metadata)'),
    (',gated_moves=gated_table)', ')'),
    # 6. the step-local last-hit record
    ("    # Gen 3 batch W12: [B,2] Revenge's attackedBy test",
     '    _w12_damaged=jnp.zeros_like(state.active,dtype=jnp.bool_)\n', ''),
    # 7. activeMoveActions
    ("        # Gen 3 batch W12 (M11b.R2, X7 position 1): runMove's",
     '            gated.count_move_action(work.active_move_actions[rows,side],_move_action_ran)))\n', ''),
    # 8-11. Snore's sleep eligibility
    ("        # Gen 3 batch W12 (M11b.R3, X3): Snore's sleepUsable", '        _sleep_eligible=sleep_usable | _snore_usable\n', ''),
    ('            sleep_usable=_sleep_eligible,early_bird=early_bird,', '            sleep_usable=sleep_usable,early_bird=early_bird,'),
    ('before,eligible,loafing=loafing,sleep_usable=_sleep_eligible)', 'before,eligible,loafing=loafing,sleep_usable=sleep_usable)'),
    ('before.status,eligible=eligible,sleep_usable=_sleep_eligible)', 'before.status,eligible=eligible,sleep_usable=sleep_usable)'),
    # 12. the onTry gates
    ('        if table.gated_moves is not None:\n            # Gen 3 batch W12 (X7 position 5.2): the onTry gates',
     '            if _lifecycle_trace:_public_trace=status_callbacks.unknown(_public_trace,_w12_try_fails)\n', ''),
    # 13. Weather Ball, Smelling Salts and Revenge power
    ('        if table.gated_moves is not None:\n            # Gen 3 batch W12, before every type- or power-dependent factor below',
     '                    | table.gated_moves.smelling_salts[move] | table.gated_moves.fake_out[move]))\n', ''),
    # 14. Dream Eater's immunity
    ("        if table.gated_moves is not None:\n            # Gen 3 batch W12 (M11b.R1): Dream Eater's onTryImmunity",
     '                _active(work.substitute_hp,work,foe))\n', ''),
    # 15. Dream Eater's drain and Liquid Ooze exemption
    ('            _drain_den=table.damage_moves.drain_den[move]\n',
     '            _ooze=_drained & table.damage_moves.liquid_ooze[_active(work.ability,work,foe)] & ~_ooze_exempt\n',
     '            _drained=acts & hit & ~immune & (dealt>0) & (table.damage_moves.drain_den[move]>0)\n'
     '            _ooze=_drained & table.damage_moves.liquid_ooze[_active(work.ability,work,foe)]\n'),
    # 16. Revenge's record and Smelling Salts' cure
    ("        # Gen 3 batch W12: Revenge's record (gated.damaged_by_move / record_damage)",
     '            if _device_public is not None:device_public.observe(_device_public,work,_w12_cured)\n', ''),
)

# Gen 3 wave 3, W08 (M07): undone after W12; its reversal reaches main's W20 source, BEFORE_WAVE3_TRANSITION_SHA256.
GEN3_W08_TRANSITION_DELTA = (
    # 1. import
    ('from . import future_attack as delayed\n', ''),
    # 2-3. MoveTable.future_attack (position 43) and its builder
    ('    # Gen 3 batch W08 (M07): Future Sight / Doom Desire rows (future_attack.from_metadata).',
     '    future_attack: delayed.FutureTable | None = None\n', ''),
    (',\n        future_attack=delayed.from_metadata(metadata))', ')'),
    # 4. the queued faint resolution
    ('def _resolve_queued_faints(', '    return state,pending & ~flush[:,None],_public_trace\n\n\n', ''),
    # 5. ChanceInputs.delayed_accuracy (position 11)
    ('    # Gen 3 batch W08 (M07; g05_delayed_attack.md): the delayed_accuracy stream, [B,2] uniform [0,100), salt 3741657\n',
     '    delayed_accuracy: jax.Array | None = None  # [B,2]; None means the value sample_chance_inputs draws\n', ''),
    # 6. the frozen tie column's note
    ('    # 4 Taunt, 5 Disable, 7 spare (frozen by VERDICT-WAVE-PLAN-V3, unread until their waves); 6 the delayed order-11 pair\n'
     '    # (read by W08: residual_order.FUTURE_TIE_COLUMN).',
     '    # 4 Taunt, 5 Disable, 6 the delayed order-11 pair, 7 spare (frozen by VERDICT-WAVE-PLAN-V3, unread until their waves).'),
    # 7-9. the stream: salt and bound, function, sampler
    ("   # W13's order-10 readers; W08 reads column 6\n", 'DELAYED_ACCURACY_BOUND = 100\n',
     "   # W13's readers; 3..7 belong to later waves\n"),
    ('def delayed_accuracy_chance(keys):\n', '        DELAYED_ACCURACY_BOUND))(keys)\n\n\n', ''),
    (',\n        delayed_accuracy=delayed_accuracy_chance(keys))', ')'),
    # 10-11. the twelfth ChanceInputs shape
    (' Gen 3 batch W08: the TWELFTH (index 11) is\n'
     '    # ChanceInputs.delayed_accuracy [B,2] (bound DELAYED_ACCURACY_BOUND), optional the same way.\n', '\n'),
    ('(batch,2,multihit_rules.MULTIHIT_WIDTH),(batch,2))', '(batch,2,multihit_rules.MULTIHIT_WIDTH))'),
    # 12-13. replay on resume, save while suspended
    ('    # Gen 3 batch W08 (M07): the delayed_accuracy stream, the same pattern:',
     '    delayed_accuracy_draws=jnp.where(resuming[:,None],state.delayed_accuracy_draws,delayed_accuracy_draws)\n', ''),
    ('    # Gen 3 batch W08 (M07): the one saved suspended-turn copy of the delayed_accuracy stream',
     '    work = work._replace(delayed_accuracy_draws=jnp.where(defer_residual[:,None],delayed_accuracy_draws,0))\n', ''),
    # 14. the move's use
    ("        if table.future_attack is not None:\n            # Gen 3 batch W08 (M07): Future Sight / Doom Desire's onTry",
     '            if _lifecycle_trace:_public_trace=status_callbacks.unknown(_public_trace,_w08_future)\n', ''),
    # 15. the order-11 impacts
    ('    if table.future_attack is not None:\n        # Gen 3 batch W08 (M07; WIRE-RULINGS X12 order 11, X14)',
     '        _w08_queue_first=jnp.zeros(work.active.shape[:1],jnp.int32)\n', ''),
    # 16-21. composition with the Perish pass
    ('    # W08 composition (verdict W08 AMEND): a delayed KO still queued from order 11',
     '    _w08_pending_mon=_w08_pending[:,:,None] & (jnp.arange(work.hp.shape[2])[None,None,:]==work.active[:,:,None])\n', ''),
    ('        # BUG F1 (snapshot): each active whose Perish handler runs',
     '        _upkeep_alive=(work.hp[rows[:,None],sides,work.active]>0) | _w08_pending\n',
     "        # BUG F1 (snapshot): each active alive at the Perish pass's start and its perish counter (_perish_upkeep_line).\n"
     '        _upkeep_alive=work.hp[rows[:,None],sides,work.active]>0\n'),
    ('    _perish_continues=residual_ready & jnp.all(jnp.any((work.hp>0) | _w08_pending_mon,axis=2),axis=1)\n',
     '    _perish_continues=residual_ready & jnp.all(jnp.any(work.hp>0,axis=2),axis=1)\n'),
    ("    # The faint queue's snapshot and first side: queued order-11 KOs",
     '    _perish_flush_end=jnp.zeros_like(_perish_continues)\n', '    _forecast_perish_hp=work.hp\n'),
    ('        _perish_holder=_perish_gate & ((_active(work.hp,work,side)>0) | _w08_pending[rows,side]) & (_perish_counter>0)\n',
     '        _perish_holder=_perish_continues & (_active(work.hp,work,side)>0) & (_perish_counter>0)\n'),
    ('        work=_clear_fainted_boosts(work,_faint_before_hp,eligible=_perish_gate)\n',
     '            _perish_gate=_perish_gate & ~_perish_ended\n',
     '        work=_clear_fainted_boosts(work,_faint_before_hp,eligible=_perish_continues)\n'),
    # 22-23. the |upkeep line and the post-Perish resolution
    ('        # A queued delayed KO that empties a side is the same case.\n',
     '        _upkeep_living=_upkeep_living & ~(_w08_pending_mon.any(axis=2))\n',
     '        _upkeep_perish_end,_upkeep_living=_perish_upkeep_line(work,table,_perish_continues,_perish_first,_upkeep_alive,_upkeep_count)\n'),
    ('    # Delayed KOs still queued from order 11 resolve with them (verdict W08 AMEND); an already resolved one re-runs\n',
     '        work=_clear_fainted_boosts(work,_forecast_perish_hp,eligible=jnp.any(_w08_pending,axis=1))\n',
     '    work,_public_trace=_forecast(work,table,_perish_continues,fainted_since=_forecast_perish_hp,queue_first=_perish_first,\n'
     '        _public_trace=_public_trace,_lifecycle=_lifecycle_trace,_device_public=_device_public)\n'),
    # 24-26. _perish_upkeep_line's flush_end
    ('perish_first,alive,count,flush_end=None):', 'perish_first,alive,count):'),
    ('    run; a W08 delayed KO still queued counts); count [B,2]: their perish counters then. flush_end [B]',
     "prints |upkeep before their |faint| lines like Perish's.\"\"\"",
     '    run); count [B,2]: their perish counters then."""'),
    ('    if flush_end is not None:later |= jnp.asarray(flush_end,bool)\n', ''),
)
GEN3_W3_TRANSITION_DELTA = GEN3_W12_TRANSITION_DELTA + GEN3_W08_TRANSITION_DELTA

# Mutants of the wave-3 source that its declaration must catch: an earlier statement changed next to a declared edit, or a
# declared edge altered. (A change inside a region is caught by the live identity, not here; see the note above.)
GEN3_W3_MUTANTS = {
    'W12 count edge dropped': (
        '            gated.count_move_action(work.active_move_actions[rows,side],_move_action_ran)))\n', '            0))\n'),
    'W12 Snore eligibility not passed to before_move': (
        'before.status,eligible=eligible,sleep_usable=_sleep_eligible)', 'before.status,eligible=eligible,sleep_usable=sleep_usable)'),
    'W08 delayed_accuracy not replayed on a resumed turn': (
        'jnp.where(resuming[:,None],state.delayed_accuracy_draws,delayed_accuracy_draws)', 'delayed_accuracy_draws'),
    'W08 delayed_accuracy not saved while suspended': (
        'delayed_accuracy_draws=jnp.where(defer_residual[:,None],delayed_accuracy_draws,0))',
        'delayed_accuracy_draws=jnp.zeros_like(delayed_accuracy_draws))'),
    'W08 queued KO dropped from the Perish gate': (
        'jnp.any((work.hp>0) | _w08_pending_mon,axis=2)', 'jnp.any(work.hp>0,axis=2)'),
    'wave-2 multihit replay dropped beside the W08 replay': (
        'jnp.where(resuming[:,None,None],state.multihit_draws,multihit_draws)', 'multihit_draws'),
}

# Gen 3 batch W20 (I3: Lansat, Starf): one residual 10/4 block after the stat berries' write (one line of leading context).
GEN3_W20_TRANSITION_DELTA = (
    ("                    boosts=_set_active(work.boosts,work,side,boosts))\n"
     "                # Gen 3 batch W20 (I3): Lansat and Starf, the same residual 10/4 handler slot (held_extra.consume_pinch_extra).\n"
     "                # Starf's draw is the holder's side of W19's item_pick. This base has no such stream, so the pick is None and\n"
     "                # Starf is not eaten; at the W19 rebase it becomes item_pick_draws[rows,side] (the saved copy on a resumed turn).\n"
     "                if table.held_extra is not None:\n"
     "                    _w20_item_pick=None\n"
     "                    _w20=held_rules.consume_pinch_extra(table.held_extra,_active(work.item,work,side),\n"
     "                        _active(work.boosts,work,side),_active(work.volatile,work,side),hp,_active(work.max_hp,work,side),\n"
     "                        _w20_item_pick,eligible=eligible & heal_event)\n"
     "                    work=work._replace(item=_set_active(work.item,work,side,_w20.item),\n"
     "                        boosts=_set_active(work.boosts,work,side,_w20.boosts),\n"
     "                        volatile=_set_active(work.volatile,work,side,_w20.volatile))\n"
     "                    if _lifecycle_trace:   # no FULL callback for these eats: the frame is refused, never silently admitted\n"
     "                        _public_trace=status_callbacks.unknown(_public_trace,_w20.eaten)\n",
     "                    boosts=_set_active(work.boosts,work,side,boosts))\n"),
)

# Mutants of the W20 declared statement (good text occurring once in the current transition.py, bad replacement).
GEN3_W20_MUTANTS = {
    'W20 eats on every residual event': (
        '_w20_item_pick,eligible=eligible & heal_event)', '_w20_item_pick,eligible=eligible)'),
    'W20 fabricated Starf pick': ('_w20_item_pick=None\n', '_w20_item_pick=jnp.zeros_like(hp)\n'),
    'W20 Focus Energy bit not written': (
        '                        boosts=_set_active(work.boosts,work,side,_w20.boosts),\n'
        '                        volatile=_set_active(work.volatile,work,side,_w20.volatile))\n',
        '                        boosts=_set_active(work.boosts,work,side,_w20.boosts))\n'),
    'W20 lifecycle eat silently admitted': (
        'status_callbacks.unknown(_public_trace,_w20.eaten)', 'status_callbacks.unknown(_public_trace,jnp.zeros_like(_w20.eaten))'),
}


def _inserted(context, text):
    """An edit that only inserts `text` right after `context` (a leading line, so the position is declared too)."""
    return context + text, context


# The Rage / Leppa batch's edits of transition.py, in file order. Every edit only inserts, except 3 (the closing bracket
# moves) and 4 (the per-hit Update's return).
GEN3_RAGE_LEPPA_TRANSITION_DELTA = (
    # 1. imports
    _inserted('from . import held_extra as held_rules\n', '''\
from . import power_markers   # Rage (volatile bit 17); Charge and the Sports stay unwired and unported (W14)
from . import berries as berry_rules   # Leppa Berry; the status berries stay unwired and unported (W09)
'''),
    # 2. MoveTable
    _inserted('    held_extra: held_rules.HeldExtraTable | None = None\n', '''\
    # Rage / Leppa batch: the Rage row (power_markers) and the Leppa Berry row with each move's PP (berries), built only when
    # the vocabulary names the member. Appended with a None default; None keeps every old trajectory.
    power_markers: power_markers.PowerMarkerTable | None = None
    berries: berry_rules.BerryTable | None = None
'''),
    # 3. tables_from_metadata
    ('''\
        multihit=multihit_rules.from_metadata(metadata),held_extra=held_rules.from_metadata(metadata),
        power_markers=power_markers.from_metadata(metadata) if "rage" in metadata["vocabulary"]["moves"] else None,
        berries=berry_rules.from_metadata(metadata) if "leppaberry" in metadata["vocabulary"].get("items",()) else None)
''', '''\
        multihit=multihit_rules.from_metadata(metadata),held_extra=held_rules.from_metadata(metadata))
'''),
    # 4. the per-hit Update also offers Leppa, and the two helpers
    ('''\
    state=_lum_update(state,table,eligible,_device_public=_device_public,_infatuation_update=True,
        _source_update=eligible)
    return _leppa_update(state,table,eligible,_device_public=_device_public)[0]   # the same per-hit Update


def _leppa_update(state,table,eligible,*,_device_public=None):
    """Leppa Berry's onUpdate on both actives (berries.consume_leppa; data/items.ts:3372-3396; WIRE-RULINGS I1).

    A living active holder with a slot at 0 PP eats: the first such slot becomes min(pp + 10, maxpp), the item is gone.
    `eligible` [B] is a simulator Update that really runs, so it is never called at the pre-recoil Lum site (I1.1). The
    sites: the turn's beforeTurn Update, a runSwitch's, each multi-hit hit's (data/mods/gen3/scripts.ts:472), the post-hit
    Update after recoil (:492), and the Update closing a move action (sim/battle.ts:2988-2990). The Update after the
    residual needs no call: PP changes only in moves, and a holder whose closing Update a request suppressed meets its
    replacement's runSwitch Update before the residual runs.
    maxpp is berries.slot_max_pp from the move ids. That is exact while no admitted effect changes a slot's PP Ups
    (Sketch, Mimic) or reads lastItem (Recycle): gpu_engine/ported/rage_leppa.json refuses the berry beside each of them.
    The public tracker folds -enditem|X|Leppa Berry|[eat] as every consumption (item_changes). Returns (state, eaten [B])."""
    batch=state.hp.shape[0]
    eaten=jnp.zeros(batch,bool)
    if table.berries is None:return state,eaten
    before=state
    eligible=jnp.broadcast_to(jnp.asarray(eligible,bool),(batch,))
    for side in range(2):
        moves=_active(state.moves,state,side)
        result=berry_rules.consume_leppa(table.berries,_active(state.item,state,side),moves,_active(state.pp,state,side),
            berry_rules.slot_max_pp(table.berries,moves,state.transformed[:,side],state.transform_moves[:,side]),
            _active(state.hp,state,side),eligible=eligible)
        state=state._replace(item=_set_active(state.item,state,side,result.item),pp=_set_active(state.pp,state,side,result.pp))
        eaten=eaten | result.eaten
    if _device_public is not None:device_public.item_changes(_device_public,before,state,eaten)
    return state,eaten


def _rage_hit(work,table,holder,hit,*,_device_public=None):
    """One hit's Hit event on `holder`'s active (power_markers.rage_hit; data/moves.ts:14573-14577): a living Rage holder's
    Atk rises one stage, capped at +6. `hit` [B]: this hit of the other active's non-Status move reached the Pokemon (no
    Substitute took it). The boost is positive, so Clear Body, White Smoke and Mist never apply. Returns (work, raised)."""
    boosts=_active(work.boosts,work,holder)
    result=power_markers.rage_hit(_active(work.volatile,work,holder),boosts[:,power_markers.ATK],hit=hit,
        holder_hp=_active(work.hp,work,holder))
    work=work._replace(boosts=_set_active(work.boosts,work,holder,boosts.at[:,power_markers.ATK].set(result.atk_stage)))
    if _device_public is not None:device_public.observe(_device_public,work,result.raised,record_damage=False)
    return work,result.raised
''', '''\
    return _lum_update(state,table,eligible,_device_public=_device_public,_infatuation_update=True,
        _source_update=eligible)
'''),
    # 5. Leppa: the turn's first Update
    _inserted('    else:work = _lum_update(work,table,live,_device_public=_device_public,_source_update=_turn_start_update)\n', '''\
    work,_leppa=_leppa_update(work,table,_turn_start_update,_device_public=_device_public)
    if _lifecycle_trace:_public_trace=status_callbacks.unknown(_public_trace,_leppa)
'''),
    # 6. Leppa: a switch-time Pursuit
    _inserted('            else:work = _lum_update(work,table,used,_device_public=_device_public)\n', '''\
            # Leppa: the intercept's own tryMoveHit Update runs only when its hit returned a number (scripts.ts:490-492);
            # after a miss, a block or a Substitute hit the pursuer's berry waits for the switch's runSwitch Update.
            work,_leppa=_leppa_update(work,table,used & (_active(work.hp,work,1-side)<_active(_faint_before_hp,work,1-side)),
                _device_public=_device_public)
            if _lifecycle_trace:_public_trace=status_callbacks.unknown(_public_trace,_leppa)
'''),
    # 7. Leppa: an ordinary switch's runSwitch
    _inserted('            else:work = _lum_update(work,table,ord_survived,_device_public=_device_public)\n', '''\
            work,_leppa=_leppa_update(work,table,ord_survived,_device_public=_device_public)
            if _lifecycle_trace:_public_trace=status_callbacks.unknown(_public_trace,_leppa)
'''),
    # 8. Leppa: the switch phase's Update
    _inserted('    else:work = _lum_update(work,table,live & post_switches_continues,_device_public=_device_public,'
              '_source_update=_switch_update)\n', '''\
    work,_leppa=_leppa_update(work,table,_switch_update,_device_public=_device_public)
    if _lifecycle_trace:_public_trace=status_callbacks.unknown(_public_trace,_leppa)
'''),
    # 9. Rage ends at the holder's next attempt
    _inserted('        if _device_public is not None:device_public.destiny_bond(_device_public,work,side,eligible)\n', '''\
        if table.power_markers is not None:
            # Rage ends at the same attempt (onBeforeMove, priority 100, before every check that can stop the move;
            # data/moves.ts:14578-14582), whatever move follows. The removal prints nothing and B2 keeps its 'rage' entry, so
            # no public hook runs. A switch-time Pursuit is useMove, not runMove, and does not end it.
            work=work._replace(volatile=_set_active(work.volatile,work,side,
                power_markers.clear_before_move(_active(work.volatile,work,side),attempted=eligible).volatile))
'''),
    # 10. hit 1's Hit event, and Rage's own volatile
    _inserted('            if _lifecycle_trace:_public_trace=status_callbacks.unknown(_public_trace,acts & _w15.heal)\n', '''\
        if table.power_markers is not None:
            # Rage (runMoveEffects, sim/battle-actions.ts:1341-1343, then the self step): this hit's Hit event on a holding
            # target, then Rage's own volatile on its user. A Status move, a Substitute hit and Present's full-HP failure run
            # no Hit event; Present's heal does. The user gets Rage whenever the hit was not `false`: a Substitute hit and a KO
            # included, a miss, Protect or an immunity not. The lifecycle tape has no owner for either line: UNKNOWN.
            if table.combat is None:
                raise ValueError('Rage: MoveTable.power_markers requires MoveTable.combat (the Status category row)')
            _rage_landed=acts & hit & ~immune
            _rage_attack=~table.combat.status_move[move]
            work,_rage_raised=_rage_hit(work,table,foe,_rage_landed & _rage_attack & ~_w15_no_hit & ~hits_sub,
                _device_public=_device_public)
            _rage=power_markers.set_rage(table.power_markers,_active(work.volatile,work,side),move,
                landed=_rage_landed & (_active(work.hp,work,side)>0))
            work=work._replace(volatile=_set_active(work.volatile,work,side,_rage.volatile))
            if _device_public is not None:device_public.rage_start(_device_public,work,side,_rage.started)
            if _lifecycle_trace:_public_trace=status_callbacks.unknown(_public_trace,_rage_raised | _rage.started)
'''),
    # 11. Bonemerang's second hit
    _inserted('            foe_hp=jnp.where(_second,_foe_hp2,foe_hp)\n', '''\
            if table.power_markers is not None:   # Rage: Bonemerang's second hit is its own Hit event
                work,_=_rage_hit(work,table,foe,_second & ~_sub2,_device_public=_device_public)
'''),
    # 12. the W05 loop's hits 2+
    _inserted('                _w05_hit_count=_w05_hit_count+_w05_run.astype(dealt.dtype)\n', '''\
                if table.power_markers is not None:   # Rage: hits 2+ (hit 1's Hit event ran above), before DamagingHit
                    work,_=_rage_hit(work,table,foe,_w05_run & ~_w05_hits_sub,_device_public=_device_public)
'''),
    # 13. Leppa: the post-hit Update after recoil
    _inserted('''\
            work=infatuation.update(work,table.infatuation,eligible=live & move_context,source_update=_move_action_ran,
                _device_public=_device_public)
''', '''\
        if table.berries is not None:
            # Leppa at tryMoveHit's Update after recoil (scripts.ts:490-492): only for a move whose hit returned a number,
            # so not a Status move (Baton Pass) or a Substitute hit. It is the one Update left when the hit KOs the target:
            # the replacement request then suppresses the action's closing Update. A recoil KO eats nothing (0 HP).
            _leppa_hit=acts & hit & ~immune & ~hits_sub
            if table.combat is not None:_leppa_hit&=~table.combat.status_move[move]
            work,_leppa=_leppa_update(work,table,_leppa_hit,_device_public=_device_public)
            if _lifecycle_trace:_public_trace=status_callbacks.unknown(_public_trace,_leppa)
'''),
    # 14. Leppa: the Update closing the move action
    _inserted('                device_public.confusion_end(_device_public,work,side,_transform_unconfused)\n', '''\
        if table.berries is not None:
            # Leppa at the Update that closes this move action (sim/battle.ts:2981-2990, gen < 5): a miss, a failure, a Status
            # move or a blocked turn included, and a dragged-in entrant too. A faint or a Baton Pass requests a replacement
            # first and suppresses it, so a passer keeps its berry until it is active at a later Update.
            work,_leppa=_leppa_update(work,table,_move_action_ran & ~paused & (_active(work.hp,work,side)>0)
                & (_active(work.hp,work,foe)>0),_device_public=_device_public)
            if _lifecycle_trace:_public_trace=status_callbacks.unknown(_public_trace,_leppa)
'''),
    # 15. a faint ends Rage
    _inserted('        work.volatile & jnp.uint32(~(DESTINY_BOND|TRUANT|residual_volatiles.FAINT_CLEAR)&0xffffffff)))\n', '''\
    if table.power_markers is not None:   # and rage (g07_volatile_bits.md bit 17)
        work=work._replace(volatile=power_markers.clear_all(work.volatile,where=work.hp<=0))
'''),
)

# Each Gen 3 batch's delta, named separately; the latest is undone first: wave 3's W12 then W08, W20, the Rage / Leppa batch,
# wave 2's W05, then K's chain unchanged (the integration amendment, then W15, W13, ...).
GEN3_BEFORE_WAVE3_TRANSITION_DELTA = (GEN3_W20_TRANSITION_DELTA + GEN3_RAGE_LEPPA_TRANSITION_DELTA
                                      + GEN3_W05_TRANSITION_DELTA + GEN3_K_TRANSITION_DELTA)
# Gen 3 wave 4 (W09 berries, W14 power_markers, W16 stockpile) merged on top of Wave 3 (origin/main 08140498e):
# undone FIRST; its reversal reaches Wave 3 transition.py byte for byte (BEFORE_WAVE4_TRANSITION_SHA256).
GEN3_WAVE4_TRANSITION_DELTA = (
    ('from . import power_markers   # Gen 3 batch W14: Charge, Mud Sport, Water Sport, Rage (M09c module, frozen)\n', 'from . import stockpile as stockpiling   # Gen 3 batch W16: Stockpile, Spit Up, Swallow (M09d module, frozen)\n', 'from . import power_markers   # Rage (volatile bit 17); Charge and the Sports stay unwired and unported (W14)\nfrom . import berries as berry_rules   # Leppa Berry; the status berries stay unwired and unported (W09)\nfrom . import future_attack as delayed\nfrom . import gated_moves as gated\n'),
    ('    # Rage / Leppa + Gen 3 batch W14 (M09c) & W09 (I1): power_markers (41) and berries (42), built when the vocabulary\n    # names any member. Appended with None defaults; None keeps every old trajectory.\n    power_markers: power_markers.PowerMarkerTable | None = None\n    berries: berries.BerryTable | None = None\n', "    # Rage / Leppa batch: the Rage row (power_markers) and the Leppa Berry row with each move's PP (berries), built only when\n    # the vocabulary names the member. Appended with a None default; None keeps every old trajectory.\n    power_markers: power_markers.PowerMarkerTable | None = None\n    berries: berry_rules.BerryTable | None = None\n"),
    ('    # Gen 3 batch W16 (M09d): the Stockpile, Spit Up and Swallow rows (stockpile.StockpileTable), appended last. None\n', 'W14_MOVES = frozenset(power_markers.USER_VOLATILE_MOVES) | power_markers.RAGE_MOVES\n', ''),
    ('        power_markers=(power_markers.from_metadata(metadata)\n', '        stockpile=stockpiling.from_metadata(metadata))\n', '        power_markers=power_markers.from_metadata(metadata) if "rage" in metadata["vocabulary"]["moves"] else None,\n        berries=berry_rules.from_metadata(metadata) if "leppaberry" in metadata["vocabulary"].get("items",()) else None,\n        future_attack=delayed.from_metadata(metadata),gated_moves=gated_table)\n'),
    ('    source_update=_move_action_ran) is kept. Gen 3 pinch berries are residual-only (items.consume_pinch;\n', '    return changed\n', '    source_update=_move_action_ran) is kept. No new Update handler is added here (W09 owns the rest). Gen 3 pinch berries\n    are residual-only (items.consume_pinch; data/mods/gen3/items.ts), so they are not Update handlers. `eligible` [B] is\n    the hit that ran. A named function so the per-hit call sites are countable and replaceable by tests."""\n    state=_lum_update(state,table,eligible,_device_public=_device_public,_infatuation_update=True,\n        _source_update=eligible)\n    return _leppa_update(state,table,eligible,_device_public=_device_public)[0]   # the same per-hit Update\n\n\ndef _leppa_update(state,table,eligible,*,_device_public=None):\n    """Leppa Berry\'s onUpdate on both actives (berries.consume_leppa; data/items.ts:3372-3396; WIRE-RULINGS I1).\n\n    A living active holder with a slot at 0 PP eats: the first such slot becomes min(pp + 10, maxpp), the item is gone.\n    `eligible` [B] is a simulator Update that really runs, so it is never called at the pre-recoil Lum site (I1.1). The\n    sites: the turn\'s beforeTurn Update, a runSwitch\'s, each multi-hit hit\'s (data/mods/gen3/scripts.ts:472), the post-hit\n    Update after recoil (:492), and the Update closing a move action (sim/battle.ts:2988-2990). The Update after the\n    residual needs no call: PP changes only in moves, and a holder whose closing Update a request suppressed meets its\n    replacement\'s runSwitch Update before the residual runs.\n    maxpp is berries.slot_max_pp from the move ids. That is exact while no admitted effect changes a slot\'s PP Ups\n    (Sketch, Mimic) or reads lastItem (Recycle): gpu_engine/ported/rage_leppa.json refuses the berry beside each of them.\n    The public tracker folds -enditem|X|Leppa Berry|[eat] as every consumption (item_changes). Returns (state, eaten [B])."""\n    batch=state.hp.shape[0]\n    eaten=jnp.zeros(batch,bool)\n    if table.berries is None:return state,eaten\n    before=state\n    eligible=jnp.broadcast_to(jnp.asarray(eligible,bool),(batch,))\n    for side in range(2):\n        moves=_active(state.moves,state,side)\n        result=berry_rules.consume_leppa(table.berries,_active(state.item,state,side),moves,_active(state.pp,state,side),\n            berry_rules.slot_max_pp(table.berries,moves,state.transformed[:,side],state.transform_moves[:,side]),\n            _active(state.hp,state,side),eligible=eligible)\n        state=state._replace(item=_set_active(state.item,state,side,result.item),pp=_set_active(state.pp,state,side,result.pp))\n        eaten=eaten | result.eaten\n    if _device_public is not None:device_public.item_changes(_device_public,before,state,eaten)\n    return state,eaten\n'),
    ('        # Gen 3 batch W09: the same runSwitch Update (sim/battle.ts:2988-2990 after each runSwitch action) offers the I1\n', '    return _w09_update(state,table,pending_battle,_device_public=_device_public)\n', '        return _lum_update(state,table,pending_battle,_device_public=_device_public),_weather_trace\n    return _lum_update(state,table,pending_battle,_device_public=_device_public)\n'),
    ("    # Gen 3 batch W09: the beforeTurn action's Update (sim/battle.ts:2988-2990; a replacement step has none).\n    if _lifecycle_trace:work,_public_trace=_w09_update(work,table,_turn_start_update,_public_trace,_device_public=_device_public)\n    else:work=_w09_update(work,table,_turn_start_update,_device_public=_device_public)\n", '    work,_leppa=_leppa_update(work,table,_turn_start_update,_device_public=_device_public)\n    if _lifecycle_trace:_public_trace=status_callbacks.unknown(_public_trace,_leppa)\n'),
    ("            # Gen 3 batch W09: the intercept's useMove post-hit Update (data/mods/gen3/scripts.ts:492), skipped where :490\n", '            else:work=_w09_update(work,table,_w09_pursuit,_device_public=_device_public)\n', "            # Leppa: the intercept's own tryMoveHit Update runs only when its hit returned a number (scripts.ts:490-492);\n            # after a miss, a block or a Substitute hit the pursuer's berry waits for the switch's runSwitch Update.\n            work,_leppa=_leppa_update(work,table,used & (_active(work.hp,work,1-side)<_active(_faint_before_hp,work,1-side)),\n                _device_public=_device_public)\n            if _lifecycle_trace:_public_trace=status_callbacks.unknown(_public_trace,_leppa)\n"),
    ("            # Gen 3 batch W09: the ordinary switch's runSwitch action Update (sim/battle.ts:2988-2990; runSwitch is not\n            # isSwitch).\n            if _lifecycle_trace:work,_public_trace=_w09_update(work,table,ord_survived,_public_trace,_device_public=_device_public)\n            else:work=_w09_update(work,table,ord_survived,_device_public=_device_public)\n", '            work,_leppa=_leppa_update(work,table,ord_survived,_device_public=_device_public)\n            if _lifecycle_trace:_public_trace=status_callbacks.unknown(_public_trace,_leppa)\n'),
    ("    # Gen 3 batch W09: the switch phase's runSwitch Update, under the same mask as the infatuation source test (a Spikes KO\n    # entrant's replacement request returns before it).\n    if _lifecycle_trace:work,_public_trace=_w09_update(work,table,_switch_update,_public_trace,_device_public=_device_public)\n    else:work=_w09_update(work,table,_switch_update,_device_public=_device_public)\n", '    work,_leppa=_leppa_update(work,table,_switch_update,_device_public=_device_public)\n    if _lifecycle_trace:_public_trace=status_callbacks.unknown(_public_trace,_leppa)\n'),
    ("        # Gen 3 batch W09: this action's drag Update (already run at the drag site) and Baton Pass switch request (no\n        # closing Update); the end-of-action _w09_update below excludes both.\n        _w09_dragged = jnp.zeros_like(eligible)\n        _w09_passed = jnp.zeros_like(eligible)\n", ''),
    ("        # Gen 3 batch W14 (M09c; X7 2.1): Rage's onBeforeMove (priority 100, data/moves.ts:14578-14582) removes it at every\n", '            power_markers.clear_before_move(_active(work.volatile,work,side),attempted=eligible).volatile))\n', "        if table.power_markers is not None:\n            # Rage ends at the same attempt (onBeforeMove, priority 100, before every check that can stop the move;\n            # data/moves.ts:14578-14582), whatever move follows. The removal prints nothing and B2 keeps its 'rage' entry, so\n            # no public hook runs. A switch-time Pursuit is useMove, not runMove, and does not end it.\n            work=work._replace(volatile=_set_active(work.volatile,work,side,\n                power_markers.clear_before_move(_active(work.volatile,work,side),attempted=eligible).volatile))\n"),
    ("        # Gen 3 batch W14: the recharge stop is a BeforeMove false, so runMove runs MoveAborted (Charge's removal below).\n        _w14_aborted=_recharge_turn\n", ''),
    ('        # Gen 3 batch W14: BeforeMove returned false (sleep, freeze, flinch, a confusion self-hit, paralysis, attraction,\n        # Truant): MoveAborted names the chosen move (sim/battle-actions.ts:312-321). The no-PP return below runs neither\n        # MoveAborted nor AfterMove (:339-344), so it is in neither mask.\n        _w14_aborted=_w14_aborted | (eligible & ~before.can_act)\n', ''),
    ('        # Gen 3 batch W14 (M09c.R2, X3): the move AfterMove names is the one ACTUALLY executed, battle.activeMove\n        # (sim/battle-actions.ts:367): the called move after a Sleep Talk call that executes, otherwise the outer move. The\n        # Sleep Talk branch below assigns `move = called` even when the call cannot execute; that selection never counts.\n        _w14_executed=caller_move\n', ''),
    ('            _w14_executed=jnp.where(sleep_usable & executes,called,caller_move)\n', ''),
    ("        # Gen 3 batch W16 (M09d.R1, X3): the EXECUTED move reaches runMove's AfterMove (sim/battle-actions.ts:365-369; the\n", '        _w16_executed=acts\n', ''),
    ("        if table.stockpile is not None:\n            # Gen 3 batch W16 (M09d): Spit Up's basePowerCallback, layers * 100 (data/moves.ts:17673-17676), read from the\n", '            if _lifecycle_trace:_public_trace=status_callbacks.unknown(_public_trace,acts & table.stockpile.spit_up[move])\n', ''),
    ('        _w14_marker_q=None\n', '            power=power_markers.apply_base_power(power,_w14_marker_q)\n', "        if table.combat is not None:\n            # Fidelity tier D: the attacker's pinch ability joins Thick Fat's BasePower chain (combat.base_power).\n            power = traits.base_power(table.combat,_active(work.ability,work,foe),typ,power,\n                attacker_ability=_active(work.ability,work,side),hp=_active(work.hp,work,side),max_hp=_active(work.max_hp,work,side))\n            if _lifecycle_trace:\n                _public_trace=status_callbacks.unknown(_public_trace,acts & traits.pinch_boost(table.combat,\n                    _active(work.ability,work,side),typ,_active(work.hp,work,side),_active(work.max_hp,work,side)))\n"),
    ("        # Gen 3 batch W16 (M09d.R2, X1, X7 position 5.2): Stockpile's, Spit Up's and Swallow's onTry (stockpile.try_fails:\n", '                | table.stockpile.spit_up[move] | table.stockpile.swallow[move]))\n', ''),
    ('            _rage_landed=acts & hit & ~immune\n            _rage_attack=~(table.combat.status_move[move] if table.combat is not None else table.power[move]<=0)\n', "            if table.combat is None:\n                raise ValueError('Rage: MoveTable.power_markers requires MoveTable.combat (the Status category row)')\n            _rage_landed=acts & hit & ~immune\n            _rage_attack=~table.combat.status_move[move]\n"),
    ('            if _lifecycle_trace:_public_trace=status_callbacks.unknown(_public_trace,\n                _rage_raised | _rage.started | (acts & table.power_markers.rage[move]))\n', '            if _lifecycle_trace:_public_trace=status_callbacks.unknown(_public_trace,_rage_raised | _rage.started)\n'),
    ('                        max_hp=_active(work.max_hp,work,side),marker_q=_w14_marker_q)\n', '                        max_hp=_active(work.max_hp,work,side))\n'),
    ('                elif _w14_marker_q is not None:\n                    # Gen 3 batch W14 on W05: as hit 1 without the combat table (the stand-alone single modify).\n                    _w05_power=power_markers.apply_base_power(_w05_power,_w14_marker_q)\n', ''),
    ('        if table.stockpile is not None:\n            # Gen 3 batch W16 (M09d): Stockpile and Swallow (accuracy true, target self: no accuracy roll, Protect, immunity\n', '                device_public.observe(_device_public,work,_w16_runs)\n', ''),
    ("        if table.power_markers is not None:\n            # Gen 3 batch W14 (M09c): Charge (target self) and Mud Sport / Water Sport (target 'all': the user receives the\n", '            if _lifecycle_trace:_public_trace=status_callbacks.unknown(_public_trace,acts & (table.power_markers.sets[move]!=0))\n', ''),
    ('        # Gen 3 batch W09 (I1 rule 1, WIRE CONTRACT 1): the I1 berries eat at the post-hit Update AFTER recoil\n', '                    reached=_w16_executed)))\n', "        if table.berries is not None:\n            # Leppa at tryMoveHit's Update after recoil (scripts.ts:490-492): only for a move whose hit returned a number,\n            # so not a Status move (Baton Pass) or a Substitute hit. It is the one Update left when the hit KOs the target:\n            # the replacement request then suppresses the action's closing Update. A recoil KO eats nothing (0 HP).\n            _leppa_hit=acts & hit & ~immune & ~hits_sub\n            if table.combat is not None:_leppa_hit&=~table.combat.status_move[move]\n            work,_leppa=_leppa_update(work,table,_leppa_hit,_device_public=_device_public)\n            if _lifecycle_trace:_public_trace=status_callbacks.unknown(_public_trace,_leppa)\n"),
    ("        # Gen 3 batch W14 (M09c.R1, R2; X3, X21): Charge's onAfterMove / onMoveAborted (the Gen 8 rule Gen 3 inherits,\n", '            if _lifecycle_trace:_public_trace=status_callbacks.unknown(_public_trace,_w14_cleared.ended)\n', ''),
    ("            # Gen 3 batch W09: the dragging move action's closing Update (sim/battle.ts:2988-2990), after dragIn's\n", '            _w09_dragged=changed\n', ''),
    ('            _w09_passed = passed\n', ''),
    ("        # Gen 3 batch W09 (WIRE-RULINGS X7.16): the move action's closing Update (sim/battle.ts:2988-2990: gen < 5, not\n", '        else:work=_w09_update(work,table,_w09_end,_device_public=_device_public)\n', '        if table.berries is not None:\n            # Leppa at the Update that closes this move action (sim/battle.ts:2981-2990, gen < 5): a miss, a failure, a Status\n            # move or a blocked turn included, and a dragged-in entrant too. A faint or a Baton Pass requests a replacement\n            # first and suppresses it, so a passer keeps its berry until it is active at a later Update.\n            work,_leppa=_leppa_update(work,table,_move_action_ran & ~paused & (_active(work.hp,work,side)>0)\n                & (_active(work.hp,work,foe)>0),_device_public=_device_public)\n            if _lifecycle_trace:_public_trace=status_callbacks.unknown(_public_trace,_leppa)\n'),
    ("            # false), running the existing Update handlers (Lum Berry, infatuation's Update, and W09's I1 berries),\n", '                work=_w09_update(work,table,_w08_r.lands,_device_public=_device_public)\n', "            # false), running the existing Update handlers (Lum Berry, infatuation's Update), before the next handler.\n            if _lifecycle_trace:work,_public_trace=_lum_update(work,table,_w08_r.lands,_public_trace,_device_public=_device_public)\n            else:work=_lum_update(work,table,_w08_r.lands,_device_public=_device_public)\n"),
    ('    # Gen 3 batch W14 (M09c.R4; X8 faint union; g07_volatile_bits.md bits 14-17): and charge, mudsport, watersport, rage.\n    work=work._replace(volatile=power_markers.clear_all(work.volatile,where=work.hp<=0))\n', '    if table.power_markers is not None:   # and rage (g07_volatile_bits.md bit 17)\n        work=work._replace(volatile=power_markers.clear_all(work.volatile,where=work.hp<=0))\n'),
    ('    # Gen 3 batch W16 (M09d.R3): and stockpile (onEnd layers 0, data/mods/gen3/moves.ts:605-608; stockpile.clear). No\n    # draw. Ungated by table.stockpile: a game that never used Stockpile has every layer 0 already (bitwise no-op).\n    work=work._replace(stockpile_layers=stockpiling.clear(work.stockpile_layers,eligible=work.hp<=0))\n', ''),
    ("    # Gen 3 batch W09 (WIRE-RULINGS I1 rule 4, X7.16; berries.py WIRE CONTRACT 3): the residual action's closing Update\n", '        device_public.w09_unprojected(_device_public,_w09_post_residual & _w09_active_change(_w09_residual_before,work))\n', ''),
)

# Gen 3 wave 5 (W06: M03 locked moves on origin/main 3de31269dc): undone FIRST; reaches BEFORE_WAVE5_TRANSITION_SHA256.
GEN3_WAVE5_TRANSITION_DELTA = (
    ('from .state import DESTINY_BOND, ATTRACT, TRUANT\n# Gen 3 batch W06 (WIRE-RULINGS M03): the frozen locked-moves module and the one getLockedMove (state.get_locked_move).\nfrom . import locked_moves as locks\nfrom .state import get_locked_move, active_lock, LOCK_SLOT_LEAVES, LOCK_MON_LEAVES\n\n',
     'from .state import DESTINY_BOND, ATTRACT, TRUANT\n\n'),
    ('    gated_moves: gated.GatedMoveTable | None = None\n    # Gen 3 batch W16 (M09d): the Stockpile, Spit Up and Swallow rows (stockpile.StockpileTable). None keeps every old\n    # trajectory (no move reads or writes stockpile_layers).\n    stockpile: stockpiling.StockpileTable | None = None\n',
     '    gated_moves: gated.GatedMoveTable | None = None\n    # Gen 3 batch W16 (M09d): the Stockpile, Spit Up and Swallow rows (stockpile.StockpileTable), appended last. None\n    # keeps every old trajectory (no move reads or writes stockpile_layers).\n    stockpile: stockpiling.StockpileTable | None = None\n'),
    ('    stockpile: stockpiling.StockpileTable | None = None\n    # Gen 3 batch W06 (WIRE-RULINGS M03): locked_moves.LockTable (kind, slot, Defense Curl), appended last (index 46).\n    # None keeps every old trajectory (no lock is ever added); the M03 state leaves then stay neutral apart from the\n    # charge / recharge stamps.\n    locked_moves: locks.LockTable | None = None\n\n',
     '    stockpile: stockpiling.StockpileTable | None = None\n\n'),
    ('        future_attack=delayed.from_metadata(metadata),gated_moves=gated_table,\n        stockpile=stockpiling.from_metadata(metadata),\n        locked_moves=locks.from_metadata(metadata))\n\n',
     '        future_attack=delayed.from_metadata(metadata),gated_moves=gated_table,\n        stockpile=stockpiling.from_metadata(metadata))\n\n'),
    ('    return value.at[rows, side, state.active[rows, side]].set(update)\n\n\ndef _lock_put(state, side, lock):\n    """Gen 3 batch W06: write a locked_moves.Lock ([B,5] / [B] leaves, as state.active_lock(state, side) reads them) back\n    to the side\'s active mon, by name. The module\'s lane functions change only their own masked lanes."""\n    rows = jnp.arange(state.hp.shape[0]);act = state.active[rows, side]\n    put = lambda name, value: getattr(state, name).at[rows, side, act].set(jnp.asarray(value, jnp.int32))\n    return state._replace(locked_move=put(\'locked_move\', lock.locked_move),\n        locked_counter=put(\'locked_counter\', lock.locked_counter), locked_aux=put(\'locked_aux\', lock.locked_aux),\n        locked_stamp=put(\'locked_stamp\', lock.locked_stamp), lock_clock=put(\'lock_clock\', lock.lock_clock),\n        bide_damage=put(\'bide_damage\', lock.bide_damage), bide_source=put(\'bide_source\', lock.bide_source))\n\n\ndef _lock_stamp_starts(before, after, side):\n    """Gen 3 batch W06 (M03.R8 P3): take_stamp for a twoturnmove / mustrecharge that STARTED on the side\'s active between\n    `before` and `after` (charge_move or recharge_counter 0 -> positive), advancing that mon\'s lock_clock once per start\n    in the actual order charge, then recharge (they never start in one action). Ends are zeroed by _lock_stamp_ends."""\n    rows = jnp.arange(after.hp.shape[0]);act = after.active[rows, side]\n    lock = active_lock(after, side)\n    charge_start = (before.charge_move[rows, side, act] == 0) & (after.charge_move[rows, side, act] > 0)\n    lock, charge_stamp = locks.take_stamp(lock, charge_start)\n    recharge_start = (before.recharge_counter[rows, side, act] == 0) & (after.recharge_counter[rows, side, act] > 0)\n    lock, recharge_stamp = locks.take_stamp(lock, recharge_start)\n    after = _lock_put(after, side, lock)\n    return after._replace(\n        charge_stamp=after.charge_stamp.at[rows, side, act].set(\n            jnp.where(charge_start, charge_stamp, after.charge_stamp[rows, side, act])),\n        recharge_stamp=after.recharge_stamp.at[rows, side, act].set(\n            jnp.where(recharge_start, recharge_stamp, after.recharge_stamp[rows, side, act])))\n\n\ndef _lock_stamp_ends(state):\n    """Gen 3 batch W06 (M03.R10): each external stamp is zeroed with its payload (abort, removal, expiry, departure,\n    faint): charge_stamp with charge_move, recharge_stamp with recharge_counter."""\n    return state._replace(charge_stamp=jnp.where(state.charge_move > 0, state.charge_stamp, 0),\n        recharge_stamp=jnp.where(state.recharge_counter > 0, state.recharge_stamp, 0))\n\n\ndef _lock_kick_crash(state, side, table, crash_event, *, focus_band, user_hp):\n    """Gen 3 batch W06 (WIRE-RULINGS M03.R7, R9; X25): the Bide side of a Jump Kick / High Jump Kick crash on the side\'s\n    active, for W17 (M11d) to call at its crash site with special_damage.CrashEvent and the user\'s HP BEFORE the crash.\n\n    The event mask is `crash_event.applies` (the Damage event runs, whatever the amount), NOT positive HP loss: an initial\n    0 still reaches Bide, adds 0 and records the self source (BIDE_SOURCE_SELF). An activated Focus Band at 1 HP RETURNS\n    0 and stops dispatch first (locked_moves.kick_crash_relay). A fainting crash also stores it; the faint union clears it.\n    No kick is ported on this base, so nothing calls this yet: tests/test_gpu_engine_gen3_w06.py covers it at helper\n    level and its real-kick tests are PENDING-REFIT: W17. The signature is W17\'s binding seam: do not change it."""\n    if table.locked_moves is None:return state\n    lock = locks.bide_crash(table.locked_moves, active_lock(state, side), crash=crash_event.amount, hp=user_hp,\n        focus_band=focus_band, crashed=crash_event.applies)\n    return _lock_put(state, side, lock)\n\n',
     '    return value.at[rows, side, state.active[rows, side]].set(update)\n\n'),
    ("    delayed_accuracy: jax.Array | None = None  # [B,2]; None means the value sample_chance_inputs draws\n    # Gen 3 batch W06 (WIRE-RULINGS M03.R8 P4, X17; g01_multi_hit.md 3.3 row lock_fatigue): the lockedmove fatigue\n    # confusion draw, [B,2] bound 4, salt LOCK_FATIGUE_SALT, indexed by the holder's side. Its confusion lasts 2 + v,\n    # independent of the lock-start duration coordinate draws[s][7]; read only when that confusion Start runs.\n    lock_fatigue: jax.Array | None = None  # [B,2]; None means the value sample_chance_inputs draws\n\n",
     '    delayed_accuracy: jax.Array | None = None  # [B,2]; None means the value sample_chance_inputs draws\n\n'),
    ('RESIDUAL_TIE_COLUMN = {"ingrain": 0, "nightmare": 1, "curse": 2}   # W13\'s order-10 readers; W08 reads column 6\n# (residual_order.FUTURE_TIE_COLUMN, the order-11 slot pair); W06 reads column 3 (UPROAR_RESIDUAL_TIE_COLUMN);\n# 4, 5 and 7 belong to later waves\n# Gen 3 batch W08 (M07): the impact\'s accuracy roll (data/mods/gen4/scripts.ts:169 randomChance(accuracy, 100), reached\n',
     'RESIDUAL_TIE_COLUMN = {"ingrain": 0, "nightmare": 1, "curse": 2}   # W13\'s order-10 readers; W08 reads column 6\n# (residual_order.FUTURE_TIE_COLUMN, the order-11 slot pair); 3, 4, 5 and 7 belong to later waves\n# Gen 3 batch W08 (M07): the impact\'s accuracy roll (data/mods/gen4/scripts.ts:169 randomChance(accuracy, 100), reached\n'),
    ("DELAYED_ACCURACY_BOUND = 100\n# Gen 3 batch W06 (X12; frozen column table, M09b.R1): residual_ties column 3 belongs to Uproar's 10/11 pair. No fresh\n# residual tie stream. Kept apart from W13's pinned RESIDUAL_TIE_COLUMN literal.\nUPROAR_RESIDUAL_TIE_COLUMN = 3\n# Gen 3 batch W06 (M03.R8 P4): ChanceInputs.lock_fatigue, fold_in(step key, 4358898) (G01's previously unclaimed spare,\n# registered before W06), its own fold_in from the same split key, so no existing field and no key advance reads it.\n# Distinct from 271828, 1618033, 1414213, 314159, 982451653+n, 1732050, 2236067, 2449489, 2828427, 3872983, 2645751\n# (W05's multihit) and 3741657 (W08's delayed_accuracy).\nLOCK_FATIGUE_SALT = 4358898\nLOCK_FATIGUE_BOUND = 4\n\n",
     'DELAYED_ACCURACY_BOUND = 100\n\n'),
    ('        DELAYED_ACCURACY_BOUND))(keys)\n\n\ndef lock_fatigue_chance(keys):\n    """Gen 3 batch W06: ChanceInputs.lock_fatigue [B,2] in [0,4) from the step\'s split keys (split(state.keys,2)[:,1])."""\n    return jax.vmap(lambda key:jax.random.randint(jax.random.fold_in(key,LOCK_FATIGUE_SALT),(2,),0,\n        LOCK_FATIGUE_BOUND))(keys)\n\n',
     '        DELAYED_ACCURACY_BOUND))(keys)\n\n'),
    ('        multihit=multihit_rules.multihit_chance(keys),\n        delayed_accuracy=delayed_accuracy_chance(keys),\n        lock_fatigue=lock_fatigue_chance(keys))\n\n',
     '        multihit=multihit_rules.multihit_chance(keys),\n        delayed_accuracy=delayed_accuracy_chance(keys))\n\n'),
    ("    # exists here for any stream, so only its shape is checked. Gen 3 batch W08: the TWELFTH (index 11) is\n    # ChanceInputs.delayed_accuracy [B,2] (bound DELAYED_ACCURACY_BOUND), optional the same way. Gen 3 batch W06: the\n    # THIRTEENTH entry (index 12, after W08's delayed_accuracy) is ChanceInputs.lock_fatigue [B,2] (bound LOCK_FATIGUE_BOUND).\n    shapes = ((batch,2,12),(batch,2),(batch,2),(batch,2),(batch,2),(batch,),(batch,2,5),(batch,2),(batch,2),(batch,8),\n",
     '    # exists here for any stream, so only its shape is checked. Gen 3 batch W08: the TWELFTH (index 11) is\n    # ChanceInputs.delayed_accuracy [B,2] (bound DELAYED_ACCURACY_BOUND), optional the same way.\n    shapes = ((batch,2,12),(batch,2),(batch,2),(batch,2),(batch,2),(batch,),(batch,2,5),(batch,2),(batch,2),(batch,8),\n'),
    ('    shapes = ((batch,2,12),(batch,2),(batch,2),(batch,2),(batch,2),(batch,),(batch,2,5),(batch,2),(batch,2),(batch,8),\n              (batch,2,multihit_rules.MULTIHIT_WIDTH),(batch,2),(batch,2))\n    for index,(value,shape) in enumerate(zip(chance_inputs,shapes,strict=True)):\n',
     '    shapes = ((batch,2,12),(batch,2),(batch,2),(batch,2),(batch,2),(batch,),(batch,2,5),(batch,2),(batch,2),(batch,8),\n              (batch,2,multihit_rules.MULTIHIT_WIDTH),(batch,2))\n    for index,(value,shape) in enumerate(zip(chance_inputs,shapes,strict=True)):\n'),
    ("    delayed_accuracy_draws=jnp.where(resuming[:,None],state.delayed_accuracy_draws,delayed_accuracy_draws)\n    # Gen 3 batch W06 (M03.R8 P4; the residual block's suspension rules): the lock_fatigue stream, the same way. A\n    # resumed suspended turn replays the ORIGINAL saved draw (state.lock_fatigue_draws, saved when the turn first suspended\n    # and carried unchanged through every repeated suspension below); a fresh input never replaces it on a resume.\n    lock_fatigue_draws=chance_inputs.lock_fatigue\n    if lock_fatigue_draws is None:lock_fatigue_draws=lock_fatigue_chance(splits[:,1])\n    lock_fatigue_draws=jnp.where(resuming[:,None],state.lock_fatigue_draws,lock_fatigue_draws)\n    # Replacement requests do not consume another ordinary-turn chance block.\n",
     '    delayed_accuracy_draws=jnp.where(resuming[:,None],state.delayed_accuracy_draws,delayed_accuracy_draws)\n    # Replacement requests do not consume another ordinary-turn chance block.\n'),
    ('    moves=jnp.where(charge_moves>0,charge_moves,moves)\n    # Gen 3 batch W06 (WIRE-RULINGS M03.R1, R3, R8; X16): the ONE locked choice (state.get_locked_move): the oldest present\n    # LockMove answerer (the five M03 slots, twoturnmove, mustrecharge) decides the queued move, BEFORE priority, target and\n    # Focus Punch preparation, so the charge substitution above no longer has absolute precedence: an older lock overrides\n    # it. The locked identity is the actual move (a slot-0 transport index is never executed in its place).\n    _w06_choice=get_locked_move(state)\n    moves=jnp.where(_w06_choice.held & (_w06_choice.move>0),_w06_choice.move,moves)\n    moves = jnp.where(struggle, table.struggle, moves)\n',
     '    moves=jnp.where(charge_moves>0,charge_moves,moves)\n    moves = jnp.where(struggle, table.struggle, moves)\n'),
    ("    # Speed order it, and no Focus Punch preparation or Pursuit can fire. Move id 0 has exactly that.\n    # Gen 3 batch W06: the external recharge answer is the oldest answerer's transport move 0 (held, move 0); a zero\n    # transport move does not erase it, and a younger recharge no longer overrides an older lock.\n    _recharging = _w06_choice.held & (_w06_choice.source==locks.N_SLOTS+1)\n    moves = jnp.where(_recharging, 0, moves)\n",
     '    # Speed order it, and no Focus Punch preparation or Pursuit can fire. Move id 0 has exactly that.\n    _recharging = state.recharge_counter[rows[:, None], sides, state.active] > 0\n    moves = jnp.where(_recharging, 0, moves)\n'),
    ("        charge_locked=_active(work.charge_move,work,side)>0\n        _w06_action_before=work   # Gen 3 batch W06: the action's twoturnmove / mustrecharge starts (_lock_stamp_starts)\n        chance = draws[rows, side]\n",
     '        charge_locked=_active(work.charge_move,work,side)>0\n        chance = draws[rows, side]\n'),
    ("            work=charging.clear(work,side,eligible=eligible & ~before.can_act)\n        # Gen 3 batch W06 (WIRE-RULINGS M03.R2, R4; X7.2 item 11; X25): Bide's onBeforeMove at priority 0, after every\n        # earlier BeforeMove handler (recharge 11, sleep/freeze 10, Truant 9, flinch 8, confusion 3, attraction 2,\n        # paralysis 1: m.before_move and _recharge_turn above), for WHATEVER move the holder is about to run\n        # (locked_moves.bide_before_move, contract C3). An earlier handler that stopped the holder (a confusion self-hit\n        # included: bide_self_hit's transient sum is never written) runs MoveAborted, which removes Bide (M03.R2, kept apart\n        # from X25). Nonfinal: -activate; a Bide move then ends in its beforeMoveCallback BEFORE PP and moveUsed with no\n        # MoveAborted (sim/battle-actions.ts:328-334); any other move runs on. Final: -end, then a failure or the release\n        # through tryMoveHit (data/mods/gen3/moves.ts:64-98); BeforeMove returns false either way: no PP, no moveUsed, no\n        # AfterMove / AfterMoveSecondarySelf (no King's Rock, no Shell Bell), MoveAborted removes Bide.\n        _w06_bide_stop=jnp.zeros_like(live);_w06_release=jnp.zeros_like(live);_w06_bide_aborted=jnp.zeros_like(live)\n        if table.locked_moves is not None:\n            _w06_lock=active_lock(work,side)\n            _w06_bide_move=_w06_lock.locked_move[:,locks.SLOT_BIDE]   # the bide id, read before the slot is removed\n            _w06_bide_holder=_move_action_ran & locks.present(_w06_lock)[:,locks.SLOT_BIDE]\n            _w06_lock,_w06_bide=locks.bide_before_move(table.locked_moves,_w06_lock,eligible=_move_action_ran,\n                can_act=eligible & before.can_act,executing_bide=table.locked_moves.kind[move]==locks.KIND_BIDE,\n                foe_active=work.active[rows,foe])\n            work=_lock_put(work,side,_w06_lock)\n            # Both duration-1 exits (-fail and the release, opposing or self-target) print -end|X|Bide: the public bag\n            # drops bide (engine_device_public_hooks.bide_turn). The stored amount is never read there.\n            if _device_public is not None:device_public.bide_turn(_device_public,work,side,_w06_bide,_move_action_ran)\n            _w06_bide_stop=_w06_bide.stops_move | _w06_bide.fail | _w06_bide.release\n            # Gen 3 batch W14 x W06: Bide's duration-1 BeforeMove returns false on fail or release, running MoveAborted\n            # (clearing Charge); a nonfinal Bide stop ends in beforeMoveCallback without MoveAborted (WIRE-RULINGS:228).\n            _w06_bide_aborted=_w06_bide.fail | _w06_bide.release\n            # An opposing-source release runs the ordinary hit pipeline below against the CURRENT foe active (an inactive\n            # source retargets, M03.R4), as the Bide move (fixed damage 2 x totalDamage, no crit, no PP, no moveUsed).\n            _w06_release=_w06_bide.release & ~_w06_bide.self_target\n            # X25 self-source release: tryMoveHit(holder, holder, bide). The holder's own Invulnerability (none at this\n            # base), Normal-type immunity (a Ghost holder is immune), accuracy 100 against its OWN accuracy and evasion\n            # stages with its own Hustle / Compound Eyes / Sand Veil, ONE roll on draws[s][6], then 2 x totalDamage of fixed\n            # damage to the holder: its own Substitute does not block (target === source), no Wonder Guard (target ===\n            # source), no gotAttacked, no Counter record (an ally source). Focus Band on this damage is refused by\n            # ported/m03.json until W21. The holder can faint; a faint cancels the remaining actions.\n            _w06_self=_w06_bide.release & _w06_bide.self_target\n            _w06_self_typ=table.type[_w06_bide_move]\n            _w06_self_types=_active(work.types,work,side)\n            _w06_self_immune=(table.type_num[_w06_self_typ,_w06_self_types[:,0]]\n                * table.type_num[_w06_self_typ,_w06_self_types[:,1]])==0\n            _w06_self_ability=_active(work.ability,work,side)\n            _w06_self_hustle=jnp.zeros_like(live);_w06_self_eyes=jnp.zeros_like(live);_w06_self_veil=jnp.zeros_like(live)\n            if table.combat is not None:\n                _w06_self_hustle=table.combat.hustle[_w06_self_ability] & table.combat.physical_type[_w06_self_typ]\n                _w06_self_eyes=table.combat.compound_eyes[_w06_self_ability]\n            if table.weather is not None:\n                _w06_self_veil=table.weather.sand_veil[_w06_self_ability] & (climate.effective(table.weather,work.weather,\n                    work.ability[rows[:,None],sides,work.active],work.hp[rows[:,None],sides,work.active])==climate.SAND)\n            _w06_self_boosts=_active(work.boosts,work,side)\n            _w06_self_hit=m.accuracy_hit(jnp.full_like(move,100),_w06_self_boosts[:,5],_w06_self_boosts[:,6],chance[:,6],\n                hustle=_w06_self_hustle,compound_eyes=_w06_self_eyes,sand_veil=_w06_self_veil)\n            _w06_self_hp=_active(work.hp,work,side)\n            _w06_self_dealt=jnp.where(_w06_self & _w06_self_hit & ~_w06_self_immune,\n                jnp.minimum(_w06_self_hp,_w06_bide.damage),0)\n            work=work._replace(hp=_set_active(work.hp,work,side,_w06_self_hp-_w06_self_dealt))\n            moves_cancelled |= _w06_self & (_w06_self_hp-_w06_self_dealt==0)\n            if _device_public is not None:\n                device_public.hp_line(_device_public,work,side,_w06_self_dealt>0,source_class=device_public.HP_ACTION)\n                device_public.observe(_device_public,work,_w06_self)\n            # No lifecycle receipt owns -activate / -end / -fail |move: Bide| or the release: fail closed (UNKNOWN).\n            if _lifecycle_trace:_public_trace=status_callbacks.unknown(_public_trace,_w06_bide_holder)\n        acts = eligible & before.can_act & ~moves_cancelled\n",
     '            work=charging.clear(work,side,eligible=eligible & ~before.can_act)\n        acts = eligible & before.can_act & ~moves_cancelled\n'),
    ("        acts = eligible & before.can_act & ~moves_cancelled\n        acts &= ~_w06_bide_stop   # Gen 3 batch W06: Bide's BeforeMove false / beforeMoveCallback: no PP, no moveUsed\n        # Gen 3 batch W14: BeforeMove returned false (sleep, freeze, flinch, a confusion self-hit, paralysis, attraction,\n",
     '        acts = eligible & before.can_act & ~moves_cancelled\n        # Gen 3 batch W14: BeforeMove returned false (sleep, freeze, flinch, a confusion self-hit, paralysis, attraction,\n'),
    ("        # Gen 3 batch W14: BeforeMove returned false (sleep, freeze, flinch, a confusion self-hit, paralysis, attraction,\n        # Truant, or Bide's duration-1 fail/release): MoveAborted names the chosen move (sim/battle-actions.ts:312-321).\n        # The no-PP return below and a nonfinal Bide beforeMoveCallback stop run neither MoveAborted nor AfterMove.\n        _w14_aborted=_w14_aborted | (eligible & ~before.can_act) | _w06_bide_aborted\n        active = work.active[rows, side]\n",
     '        # Gen 3 batch W14: BeforeMove returned false (sleep, freeze, flinch, a confusion self-hit, paralysis, attraction,\n        # Truant): MoveAborted names the chosen move (sim/battle-actions.ts:312-321). The no-PP return below runs neither\n        # MoveAborted nor AfterMove (:339-344), so it is in neither mask.\n        _w14_aborted=_w14_aborted | (eligible & ~before.can_act)\n        active = work.active[rows, side]\n'),
    ('        old_pp = work.pp[rows, side, active, chosen_slot]\n        # Gen 3 batch W06 (M03.R3; locked_moves contract C2): runMove deducts no PP while getLockedMove() is set at the PP\n        # point (after BeforeMove, sim/battle-actions.ts:336-347), whatever move executes (an Encore-overridden Metronome\n        # included), and a locked move at 0 PP still runs. The first Thrash / Rollout / Uproar / Bide turn pays (the\n        # volatile is added later). charge_locked keeps its own existing exemption.\n        _w06_exempt=jnp.zeros_like(live)\n        if table.locked_moves is not None:\n            _w06_exempt=locks.pp_exempt(active_lock(work,side))\n        acts &= charge_locked | _w06_exempt | struggle[rows,side] | (old_pp>0)\n        used_pp = 1\n',
     '        old_pp = work.pp[rows, side, active, chosen_slot]\n        acts &= charge_locked | struggle[rows,side] | (old_pp>0)\n        used_pp = 1\n'),
    ('        work = work._replace(pp=work.pp.at[rows, side, active, chosen_slot].set(\n            jnp.where(acts & ~charge_locked & ~_w06_exempt & ~struggle[rows, side], jnp.maximum(0, old_pp - used_pp), old_pp)))\n        work=work._replace(last_move=_set_active(work.last_move,work,side,\n',
     '        work = work._replace(pp=work.pp.at[rows, side, active, chosen_slot].set(\n            jnp.where(acts & ~charge_locked & ~struggle[rows, side], jnp.maximum(0, old_pp - used_pp), old_pp)))\n        work=work._replace(last_move=_set_active(work.last_move,work,side,\n'),
    ('            device_public.move(_device_public,work,side,caller_move,caller_acts,locked_continuation=charge_locked | _w06_exempt,\n                pp_use=~charge_locked & ~_w06_exempt & ~struggle[rows,side],original=not False,pressure_table=table.pressure)\n        # Gen 3 batch W14 (M09c.R2, X3): the move AfterMove names is the one ACTUALLY executed, battle.activeMove\n',
     '            device_public.move(_device_public,work,side,caller_move,caller_acts,\n                pp_use=~charge_locked & ~struggle[rows,side],original=not False,pressure_table=table.pressure)\n        # Gen 3 batch W14 (M09c.R2, X3): the move AfterMove names is the one ACTUALLY executed, battle.activeMove\n'),
    ('                work=work._replace(pp=work.pp.at[rows,side,active,chosen_slot].set(\n                    jnp.where(acts & sleep_usable & ~charge_locked & ~_w06_exempt & ~struggle[rows,side],\n                        jnp.maximum(0,caller_pp-called_extra),caller_pp)))\n',
     '                work=work._replace(pp=work.pp.at[rows,side,active,chosen_slot].set(\n                    jnp.where(acts & sleep_usable & ~charge_locked & ~struggle[rows,side],\n                        jnp.maximum(0,caller_pp-called_extra),caller_pp)))\n'),
    ("                        jnp.maximum(0,caller_pp-called_extra),caller_pp)))\n        if table.locked_moves is not None:\n            # Gen 3 batch W06 (M03): Rollout / Ice Ball onModifyMove in useMoveInner's ModifyMove (data/mods/gen3/scripts.ts:\n            # 163; data/moves.ts:15396-15400, :9270-9274), after BeforeMove and PP, before TryMove and accuracy, for the\n            # EXECUTED move (a Sleep Talk call included): with no volatile of its own id, a user that is not asleep and has a\n            # target adds it (duration 1, hitCount 0), so a miss still leaves it to end at this turn's residual.\n            work=_lock_put(work,side,locks.modify_move(table.locked_moves,move,active_lock(work,side),acts=acts,\n                asleep=_active(work.status,work,side)==m.SLP,has_target=_active(work.hp,work,foe)>0))\n        # Gen 3 batch W16 (M09d.R1, X3): the EXECUTED move reaches runMove's AfterMove (sim/battle-actions.ts:365-369; the\n",
     "                        jnp.maximum(0,caller_pp-called_extra),caller_pp)))\n        # Gen 3 batch W16 (M09d.R1, X3): the EXECUTED move reaches runMove's AfterMove (sim/battle-actions.ts:365-369; the\n"),
    ("                unsupported=charge_locked | ((sleep_usable | ~acts) & ~(_sleep_failure if _lifecycle_trace else jnp.zeros_like(acts))))\n        # Gen 3 batch W06 (M03.R4; X7 scope): an opposing-source Bide release enters tryMoveHit from inside BeforeMove, so\n        # it skipped PP, moveUsed, the move line, the caller's ModifyMove and TryMove / Try gates above (caller_acts stays\n        # False: no AfterMove, White Herb or Choice lock follows). From here it runs the ordinary hit pipeline as the Bide\n        # move against the current foe active: accuracy 100 with the ordinary stages and items on draws[s][6], Protect,\n        # Wonder Guard, the Normal-type immunity, Substitute, then 2 x totalDamage of fixed damage (no crit, no roll).\n        if table.locked_moves is not None:\n            move=jnp.where(_w06_release,_w06_bide_move,move)\n            acts=acts | _w06_release\n        if _lifecycle_trace:\n",
     '                unsupported=charge_locked | ((sleep_usable | ~acts) & ~(_sleep_failure if _lifecycle_trace else jnp.zeros_like(acts))))\n        if _lifecycle_trace:\n'),
    ("                    | table.gated_moves.smelling_salts[move] | table.gated_moves.fake_out[move]))\n        if table.locked_moves is not None:\n            # Gen 3 batch W06 (M03.R3): Rollout / Ice Ball basePowerCallback, basePower * 2^hitCount (contactType volatile's\n            # hitCount, x2 more after Defense Curl), read BEFORE the BasePower chain below; the volatile is not advanced\n            # here (the damage step below advances it only on a landed hit). The observers read static power: UNKNOWN.\n            _w06_static_power=power\n            power,_=locks.rollout_base_power(table.locked_moves,move,active_lock(work,side),power=power,\n                asleep=_active(work.status,work,side)==m.SLP,defense_curl=locks.defense_curl_active(_active(work.volatile,work,side)),\n                eligible=jnp.ones_like(acts))\n            if _lifecycle_trace:_public_trace=status_callbacks.unknown(_public_trace,acts & (power!=_w06_static_power))\n        # Struggle's ??? (gen4 struggle onModifyMove) is resolved before the stat events: no type item matches it.\n",
     "                    | table.gated_moves.smelling_salts[move] | table.gated_moves.fake_out[move]))\n        # Struggle's ??? (gen4 struggle onModifyMove) is resolved before the stat events: no type item matches it.\n"),
    ("            critical=random_power.critical(_w15.heal,critical)\n        if table.locked_moves is not None:\n            # Gen 3 batch W06 (M03.R4): Bide's release moveData carries `damage`, so getDamage returns it before the crit\n            # roll (sim/battle-actions.ts:1664-1670): no critical hit.\n            critical=critical & ~_w06_release\n        _w04_screen=False\n",
     '            critical=random_power.critical(_w15.heal,critical)\n        _w04_screen=False\n'),
    ("            damage=random_power.damage(_w15.heal,damage)\n        if table.locked_moves is not None:\n            # Gen 3 batch W06 (M03.R4): the release deals 2 x totalDamage as fixed damage (no roll, no modifiers), 0 on the\n            # Normal-type immunity (a Ghost) or Wonder Guard (`immune`). Substitute and Endure caps below apply unchanged.\n            damage=jnp.where(_w06_release,jnp.where(immune,0,_w06_bide.damage),damage)\n            if _lifecycle_trace:_public_trace=status_callbacks.unknown(_public_trace,_w06_release)\n        # Bonemerang's second hit (design R.2): every hit of Gen 3's multihit loop is its own moveHit, so it\n",
     "            damage=random_power.damage(_w15.heal,damage)\n        # Bonemerang's second hit (design R.2): every hit of Gen 3's multihit loop is its own moveHit, so it\n"),
    ("                | table.stockpile.spit_up[move] | table.stockpile.swallow[move]))\n        _w06_bide_use=jnp.zeros_like(acts);_w06_bide_hit=jnp.zeros_like(acts)\n        if table.locked_moves is not None:\n            # Gen 3 batch W06 (M03.R4): using Bide (not a release) is a self-targeted move with Gen 3 accuracy 100\n            # (data/mods/gen3/moves.ts:59): tryMoveHit(user, user) rolls draws[s][6] against the user's OWN accuracy and\n            # evasion stages with its own Hustle / Compound Eyes / Sand Veil (data/mods/gen3/scripts.ts:342-389). It never\n            # targets the foe: no foe accuracy, Protect, TryHit, Substitute or damage, so `hit` is cleared and the start\n            # (locks.bide_start) reads `_w06_bide_hit` instead. Fail closed on the public tape.\n            _w06_bide_use=acts & ~_w06_release & (table.locked_moves.kind[move]==locks.KIND_BIDE)\n            _w06_bide_veil=(table.weather.sand_veil[_active(work.ability,work,side)] & (effective_weather==climate.SAND)\n                if table.weather is not None else jnp.zeros_like(acts))\n            _w06_bide_hit=m.accuracy_hit(accuracy,attack_boosts[:,5],attack_boosts[:,6],chance[:,6],always_hit=always_hit,\n                hustle=hustle_accuracy,compound_eyes=compound_eyes,sand_veil=_w06_bide_veil)\n            hit&=~_w06_bide_use\n            if _lifecycle_trace:_public_trace=status_callbacks.unknown(_public_trace,_w06_bide_use)\n        if _direct_hit_context is not None and _direct_hit_registered:\n",
     '                | table.stockpile.spit_up[move] | table.stockpile.swallow[move]))\n        if _direct_hit_context is not None and _direct_hit_registered:\n'),
    ('                device_public.port_protect(_device_public,side,acts,hit,protected[rows,foe],table.effects.protectable[move])\n            if table.locked_moves is not None:\n                # Gen 3 batch W06 (M03.R2): Protect / Detect blocking a lockedmove holder resets its duration to 2\n                # (data/mods/gen4/moves.ts:1045-1056), whatever move it is using.\n                work=_lock_put(work,side,locks.protect_blocked(table.locked_moves,active_lock(work,side),\n                    blocked=acts & hit & protected[rows,foe] & table.effects.protectable[move]))\n            hit &= ~(protected[rows,foe] & table.effects.protectable[move])\n',
     '                device_public.port_protect(_device_public,side,acts,hit,protected[rows,foe],table.effects.protectable[move])\n            hit &= ~(protected[rows,foe] & table.effects.protectable[move])\n'),
    ("                _w04_break.removed_reflect | _w04_break.removed_light_screen)\n        if table.locked_moves is not None:\n            # Gen 3 batch W06 (M03.R4, contract C4): Uproar's onTryHit wakes every sleeping active on both sides\n            # (data/moves.ts:20229-20237). It runs after accuracy, every TryHit (Protect, Soundproof, Wonder Guard) and the\n            # natural immunity, BEFORE the Substitute check and damage, so a Substitute does not stop it. cureStatus clears\n            # SLP with its counters and Rest origin; Nightmare (bit 18) ends with the sleep (_nightmare_sync).\n            _w06_wakes=locks.uproar_wakes(table.locked_moves,move,try_hit_passed=acts & hit & ~immune)\n            _nightmare_before=work\n            for _w06_side in range(2):\n                _w06_cure=_w06_wakes & (_active(work.status,work,_w06_side)==m.SLP)\n                work=work._replace(**{name:_set_active(getattr(work,name),work,_w06_side,\n                    jnp.where(_w06_cure,jnp.zeros_like(_active(getattr(work,name),work,_w06_side)),\n                        _active(getattr(work,name),work,_w06_side)))\n                    for name in ('status','status_counter','sleep_skipped','rest_origin')})\n                if _device_public is not None:device_public.observe(_device_public,work,_w06_cure)\n            work=_nightmare_sync(_nightmare_before,work,_device_public=_device_public)\n            if _lifecycle_trace:_public_trace=status_callbacks.unknown(_public_trace,_w06_wakes)\n        hp = _active(work.hp, work, foe)\n",
     '                _w04_break.removed_reflect | _w04_break.removed_light_screen)\n        hp = _active(work.hp, work, foe)\n'),
    ('                _w03b_psywave_hit.numerator//formula_rules.PSYWAVE_DENOMINATOR),damage)\n        if table.locked_moves is not None:\n            # Gen 3 batch W06 (M03.R3): the basePowerCallback advance (hitCount++, duration 2 while hitCount < 5) happens\n            # only where getDamage runs: accuracy, Protect, TryHit and the immunity passed (a Substitute hit counts). The\n            # power was read above from the volatile BEFORE this advance.\n            _,_w06_rolled=locks.rollout_base_power(table.locked_moves,move,active_lock(work,side),power=table.power[move],\n                asleep=_active(work.status,work,side)==m.SLP,defense_curl=jnp.zeros_like(acts),eligible=acts & hit & ~immune)\n            work=_lock_put(work,side,_w06_rolled)\n        dealt =jnp.where(acts & hit,jnp.minimum(capacity,damage),0)\n        foe_hp = hp - jnp.where(hits_sub,0,dealt)\n',
     '                _w03b_psywave_hit.numerator//formula_rules.PSYWAVE_DENOMINATOR),damage)\n        dealt = jnp.where(acts & hit,jnp.minimum(capacity,damage),0)\n        foe_hp = hp - jnp.where(hits_sub,0,dealt)\n'),
    ("                sub_hp - jnp.where(hits_sub,dealt,0)))\n        if table.locked_moves is not None:\n            # Gen 3 batch W06 (M03.R4): Bide's onDamage (priority -101) on the foe holder adds this Move hit's relay and\n            # records the attacker's party index (last source wins). A Substitute hit runs no Damage event; a relay of 0\n            # (Endure / False Swipe at 1 HP) stops dispatch first. Where the holder survives the relay equals `dealt`; a\n            # fainting holder loses every lock leaf in the faint union, so the pre-clamp amount is never observed.\n            # This is hit 1 of a W05 multi-hit move too; its hits 2+ accumulate inside the W05 loop below.\n            work=_lock_put(work,foe,locks.bide_accumulate(table.locked_moves,active_lock(work,foe),damage=dealt,\n                source=work.active[rows,side],landed=acts & hit & ~hits_sub & (dealt>0)))\n            if _lifecycle_trace:_public_trace=status_callbacks.unknown(_public_trace,\n                acts & locks.present(active_lock(work,foe))[:,locks.SLOT_BIDE])\n        if _device_public is not None:\n",
     '                sub_hp - jnp.where(hits_sub,dealt,0)))\n        if _device_public is not None:\n'),
    ("                    acts & hit & (dealt>0),sub_before=sub_hp,sub_after=sub_hp-jnp.where(hits_sub,dealt,0),\n                    # Gen 3 batch W06: a locked continuation's line carries [from] lockedmove as Solar Beam's release does\n                    # (sim/battle-actions.ts:336-347), so set_posterior refuses it as `called` too.\n                    hit_by=_law_hit_by[rows,side],locked=charge_locked | _w06_exempt)\n                _law_hit_by=_law_hit_by.at[rows,foe].set(_law_hit_by[rows,foe] | (acts & hit & (dealt>0)))\n",
     '                    acts & hit & (dealt>0),sub_before=sub_hp,sub_after=sub_hp-jnp.where(hits_sub,dealt,0),\n                    hit_by=_law_hit_by[rows,side],locked=charge_locked)\n                _law_hit_by=_law_hit_by.at[rows,foe].set(_law_hit_by[rows,foe] | (acts & hit & (dealt>0)))\n'),
    ('            _rage_landed=acts & hit & ~immune\n            _rage_attack=~(table.combat.status_move[move] if table.combat is not None else ((table.power[move]<=0) & ~_w06_release))\n            work,_rage_raised=_rage_hit(work,table,foe,_rage_landed & _rage_attack & ~_w15_no_hit & ~hits_sub,\n',
     '            _rage_landed=acts & hit & ~immune\n            _rage_attack=~(table.combat.status_move[move] if table.combat is not None else table.power[move]<=0)\n            work,_rage_raised=_rage_hit(work,table,foe,_rage_landed & _rage_attack & ~_w15_no_hit & ~hits_sub,\n'),
    ("            _taken2=_second & ~_sub2 & (_dealt2>0)\n            if table.locked_moves is not None:\n                # Gen 3 batch W06 (M03.R4): Bonemerang's second hit is its own Damage event on a Bide holder.\n                work=_lock_put(work,foe,locks.bide_accumulate(table.locked_moves,active_lock(work,foe),damage=_dealt2,\n                    source=work.active[rows,side],landed=_taken2))\n            _taken_amount=_taken_amount.at[rows,foe].set(jnp.where(_taken2,_dealt2,_taken_amount[rows,foe]))\n",
     '            _taken2=_second & ~_sub2 & (_dealt2>0)\n            _taken_amount=_taken_amount.at[rows,foe].set(jnp.where(_taken2,_dealt2,_taken_amount[rows,foe]))\n'),
    ('                _w05_taken=_w05_run & ~_w05_hits_sub & (_w05_dealt>0)\n                if table.locked_moves is not None:\n                    # Gen 3 batch W06 on W05 (M03.R4 x M01.R3): each hit 2+ is its own Damage event on a Bide holder, so\n                    # it adds its own relay (hit 1 was added at the shared damage site). A hit the Substitute took adds\n                    # nothing; the hits after it breaks do.\n                    work=_lock_put(work,foe,locks.bide_accumulate(table.locked_moves,active_lock(work,foe),\n                        damage=_w05_dealt,source=work.active[rows,side],landed=_w05_taken))\n                _taken_amount=_taken_amount.at[rows,foe].set(jnp.where(_w05_taken,_w05_dealt,_taken_amount[rows,foe]))\n',
     '                _w05_taken=_w05_run & ~_w05_hits_sub & (_w05_dealt>0)\n                _taken_amount=_taken_amount.at[rows,foe].set(jnp.where(_w05_taken,_w05_dealt,_taken_amount[rows,foe]))\n'),
    ("            rest &= ~_rest_immune\n            if table.locked_moves is not None:\n                # Gen 3 batch W06 (M03.R4, contract C5): Rest's onHit setStatus('slp') fails while any active holds Uproar\n                # (onAnySetStatus, data/moves.ts:20260-20269); onHit returns before the heal, so neither HP nor status moves.\n                _w06_rest_blocked=rest & locks.sleep_blocked(locks.holds_uproar(active_lock(work)))\n                rest &= ~_w06_rest_blocked\n                if _lifecycle_trace:_public_trace=status_callbacks.unknown(_public_trace,_w06_rest_blocked)\n            if _lifecycle_trace:\n",
     '            rest &= ~_rest_immune\n            if _lifecycle_trace:\n'),
    ('            apply_status &= ~_sleep_clause\n            if table.locked_moves is not None:\n                # Gen 3 batch W06 (M03.R4, contract C5): a primary sleep (Hypnosis, Spore, Sleep Powder, ...) fails while\n                # any active holds Uproar (onAnySetStatus returns null for slp, data/moves.ts:20260-20269).\n                _w06_sleep_blocked=apply_status & (status==m.SLP) & locks.sleep_blocked(locks.holds_uproar(active_lock(work)))\n                apply_status &= ~_w06_sleep_blocked\n                if _lifecycle_trace:_public_trace=status_callbacks.unknown(_public_trace,_w06_sleep_blocked)\n            if _toxic_context is not None:\n',
     '            apply_status &= ~_sleep_clause\n            if _toxic_context is not None:\n'),
    ("                work=_nightmare_sync(_nightmare_before,work,_device_public=_device_public)\n        if table.locked_moves is not None:\n            # Gen 3 batch W06 (M03.R2, R5, R4, R7): the self volatiles. Thrash / Outrage / Petal Dance lockedmove and Uproar\n            # come from selfDrops on a landed hit (a Substitute hit and a KO included; not a miss, Protect or immunity),\n            # each on its own slot, reading draws[s][7] (trueDuration 2 + (v & 1); Uproar 2 + v). Bide starts on its own\n            # self-accuracy result (above). Defense Curl adds its bit whenever it executes (its Def +1 is the effects row).\n            _w06_landed=acts & hit & ~immune\n            _w06_lock=locks.after_hit(table.locked_moves,move,active_lock(work,side),landed=_w06_landed,\n                true_roll=chance[:,7],uproar_roll=chance[:,7])\n            _w06_lock=locks.bide_start(table.locked_moves,move,_w06_lock,landed=_w06_bide_use & _w06_bide_hit)\n            work=_lock_put(work,side,_w06_lock)\n            _w06_curl=acts & ~_w06_release & table.locked_moves.defense_curl[move]\n            work=work._replace(volatile=_set_active(work.volatile,work,side,locks.set_defense_curl(table.locked_moves,move,\n                _active(work.volatile,work,side),acts=acts & ~_w06_release)))\n            # Defense Curl's own boosts {def: 1} (data/moves.ts:3428-3445; locked_moves.DEFENSE_CURL_BOOSTS). effects.py's\n            # row for it is still empty at A2 (tests/test_gpu_engine_gen3_r2.py pins that) and effects.py is not this\n            # batch's file, so the +1 is applied here, once, on the lanes that execute it; +6 is the ceiling (no change).\n            work=work._replace(boosts=_set_active(work.boosts,work,side,jnp.clip(_active(work.boosts,work,side)\n                + jnp.where(_w06_curl[:,None],jnp.asarray(locks.DEFENSE_CURL_BOOSTS,jnp.int32),0),-6,6)))\n            if _lifecycle_trace:_public_trace=status_callbacks.unknown(_public_trace,\n                _w06_curl | (acts & (table.locked_moves.kind[move]!=locks.KIND_NONE)))\n            if _device_public is not None:device_public.observe(_device_public,work,_w06_curl)\n            # M03.R8 P3: a twoturnmove (charging.try_move) or mustrecharge (_recharge_set) started in this action takes its\n            # stamp from the same per-mon clock, so getLockedMove() orders it against the lock volatiles by age.\n            work=_lock_stamp_starts(_w06_action_before,work,side)\n        if table.sustain is not None:\n",
     '                work=_nightmare_sync(_nightmare_before,work,_device_public=_device_public)\n        if table.sustain is not None:\n'),
    ("                    sleep_roll=effect_draws[rows,side,2],infatuation_table=table.infatuation)\n            # Gen 3 batch W06 (contract C5): an Effect Spore sleep while either active holds Uproar is refused inside\n            # secondaries.apply_contact itself (no write, no berry), so every caller of it (W05's per-hit one too) is gated.\n        work=_nightmare_sync(_nightmare_before,work,_device_public=_device_public)\n",
     '                    sleep_roll=effect_draws[rows,side,2],infatuation_table=table.infatuation)\n        work=_nightmare_sync(_nightmare_before,work,_device_public=_device_public)\n'),
    ('        residual_tie_draws[:,0,None] ^ sides,residual_tie_draws[:,1,None] ^ sides,\n        residual_tie_draws[:,2,None] ^ sides,\n        # Gen 3 batch W06 (M03.R5; WAVE-PLAN v3.1 W13 residual_ties column 3 = Uproar): events 20-21, the Uproar pair\n        # (order 10, subOrder 11), on residual_ties column 3 (UPROAR_RESIDUAL_TIE_COLUMN); no fresh stream.\n        residual_tie_draws[:,UPROAR_RESIDUAL_TIE_COLUMN,None] ^ sides),axis=1)\n    event_keys = residual_order.event_key(end_speed[:,event_sides],event_suborder[None,:],tie)\n',
     '        residual_tie_draws[:,0,None] ^ sides,residual_tie_draws[:,1,None] ^ sides,\n        residual_tie_draws[:,2,None] ^ sides),axis=1)\n    event_keys = residual_order.event_key(end_speed[:,event_sides],event_suborder[None,:],tie)\n'),
    ("        curse_event = residual_order.is_kind(event,'curse')\n        uproar_event = residual_order.is_kind(event,'uproar')\n        battle_continues = jnp.all(jnp.any(work.hp > 0, axis=2), axis=1)\n",
     "        curse_event = residual_order.is_kind(event,'curse')\n        battle_continues = jnp.all(jnp.any(work.hp > 0, axis=2), axis=1)\n"),
    ("        # Since Gen 3 batch W13, position 0 always holds an Ingrain event (its subOrder 1 is the lowest) and\n        # POSITIONS['ability'] is 1, 2, 3, 12 (11 before W06), so lifecycle mode also emits this gate at position 0. There ability_event is\n        # all false: Speed Boost's accounting call only performs that OR, before any position-0 reader of the tape refusal\n",
     "        # Since Gen 3 batch W13, position 0 always holds an Ingrain event (its subOrder 1 is the lowest) and\n        # POSITIONS['ability'] is 1, 2, 3, 11, so lifecycle mode also emits this gate at position 0. There ability_event is\n        # all false: Speed Boost's accounting call only performs that OR, before any position-0 reader of the tape refusal\n"),
    ("                _yawn_sleep&=~table.secondary.ability_immunity[_active(work.ability,work,side),m.SLP]\n            if table.locked_moves is not None:\n                # Gen 3 batch W06 (M03.R4, contract C5): Yawn's end trySetStatus('slp') fails while any active holds Uproar;\n                # the Yawn volatile still ends (its counter fell above).\n                _w06_yawn_blocked=_yawn_sleep & locks.sleep_blocked(locks.holds_uproar(active_lock(work)))\n                _yawn_sleep&=~_w06_yawn_blocked\n                if _lifecycle_trace:_public_trace=status_callbacks.unknown(_public_trace,_w06_yawn_blocked)\n            work=work._replace(status=_set_active(work.status,work,side,jnp.where(_yawn_sleep,m.SLP,_active(work.status,work,side))),\n",
     '                _yawn_sleep&=~table.secondary.ability_immunity[_active(work.ability,work,side),m.SLP]\n            work=work._replace(status=_set_active(work.status,work,side,jnp.where(_yawn_sleep,m.SLP,_active(work.status,work,side))),\n'),
    ("                    device_public.hp_line(_device_public,work,side,_curse.amount>0,source_class=device_public.HP_POST_ITEM)\n        if order in residual_order.POSITIONS['uproar']:   # W06: elsewhere no uproar event sorts here\n            # Gen 3 batch W06 (M03.R5): Uproar's residual at order 10, subOrder 11 (data/mods/gen4/moves.ts:1487-1488): the\n            # duration falls; at 0 onEnd (-end|X|Uproar); else onResidual deletes it after Struggle and prints [upkeep].\n            if table.locked_moves is not None:\n                _w06_uproar_live=eligible & uproar_event & (_active(work.hp,work,side)>0)\n                if _lifecycle_trace:_public_trace=status_callbacks.unknown(_public_trace,\n                    _w06_uproar_live & locks.holds_uproar(active_lock(work,side)))\n                _w06_uproar,_=locks.uproar_residual(table.locked_moves,active_lock(work,side),eligible=_w06_uproar_live,\n                    used_struggle=_active(work.last_move,work,side)==table.struggle)\n                work=_lock_put(work,side,_w06_uproar)\n        # R2: in lifecycle mode Encore runs at every position (its kernel-risk branch counts each visit).\n",
     '                    device_public.hp_line(_device_public,work,side,_curse.amount>0,source_class=device_public.HP_POST_ITEM)\n        # R2: in lifecycle mode Encore runs at every position (its kernel-risk branch counts each visit).\n'),
    ('                hp=_set_active(work.hp,work,side,_w08_hp-_w08_dealt))\n            if table.locked_moves is not None:\n                # Gen 3 batch W06 on W08 (M03.R4 x M07): a landed delayed hit is a Move Damage event on a Bide holder\n                # (data/moves.ts:1286-1291), adding dealt HP and recording the original caster party index (_w08_source);\n                # a Substitute hit adds nothing and a fainting holder is cleared by the faint union below.\n                work=_lock_put(work,side,locks.bide_accumulate(table.locked_moves,active_lock(work,side),\n                    damage=_w08_dealt,source=_w08_source,landed=_w08_r.hits_mon & (_w08_dealt>0)))\n            if table.power_markers is not None:   # Rage: delayed Future Sight / Doom Desire Hit event\n',
     '                hp=_set_active(work.hp,work,side,_w08_hp-_w08_dealt))\n            if table.power_markers is not None:   # Rage: delayed Future Sight / Doom Desire Hit event\n'),
    ("        work.recharge_counter-1,work.recharge_counter))\n    if table.locked_moves is not None:\n        # Gen 3 batch W06 (M03.R2, R3, R4, R6): lockedmove, rollout, iceball and bide have no onResidualOrder, so they run in\n        # the same unnumbered tail as mustrecharge. Each handler touches only its own slot (the speedSort shuffle of a tie\n        # changes only the log order), so each side's slots tick in one pass. A lockedmove that ends with trueDuration <= 1\n        # adds confusion: 2 + lock_fatigue_draws[s] (the holder side's fatigue draw, never draws[s][7]), read only where\n        # confusion's Start runs (not already confused, no Own Tempo).\n        for _w06_side in range(2):\n            _w06_tail_live=_recharge_tick & (_active(work.hp,work,_w06_side)>0)\n            if _lifecycle_trace:_public_trace=status_callbacks.unknown(_public_trace,\n                _w06_tail_live & jnp.any(locks.present(active_lock(work,_w06_side)),axis=-1))\n            _w06_tail,_w06_tail_res=locks.tail_residual(table.locked_moves,active_lock(work,_w06_side),eligible=_w06_tail_live,\n                asleep=_active(work.status,work,_w06_side)==m.SLP,\n                used_struggle=_active(work.last_move,work,_w06_side)==table.struggle)\n            work=_lock_put(work,_w06_side,_w06_tail)\n            _w06_tempo=(table.secondary.own_tempo[_active(work.ability,work,_w06_side)] if table.secondary is not None\n                else jnp.zeros_like(_w06_tail_live))\n            _w06_confusion=locks.fatigue_confusion(_w06_tail_res.fatigue,_active(work.confusion_counter,work,_w06_side),\n                own_tempo=_w06_tempo,roll=lock_fatigue_draws[:,_w06_side])\n            work=work._replace(confusion_counter=_set_active(work.confusion_counter,work,_w06_side,_w06_confusion))\n            if _device_public is not None:device_public.observe(_device_public,work,_w06_tail_res.fatigue)\n    work=linking.prune(work)\n",
     '        work.recharge_counter-1,work.recharge_counter))\n    work=linking.prune(work)\n'),
    ("    work=work._replace(recharge_counter=jnp.where(work.hp>0,work.recharge_counter,0))\n    # Gen 3 batch W06 (M03.R10): and every lock volatile with its payload, stamps and clock (lockedmove, rollout, iceball,\n    # uproar, bide; bide_source back to -1), the external charge / recharge stamps with their payloads, and defensecurl.\n    work=work._replace(**{name:jnp.where((work.hp>0)[...,None],getattr(work,name),0) for name in LOCK_SLOT_LEAVES},\n        **{name:jnp.where(work.hp>0,getattr(work,name),0) for name in LOCK_MON_LEAVES if name!='bide_source'},\n        bide_source=jnp.where(work.hp>0,work.bide_source,locks.BIDE_SOURCE_NONE),\n        volatile=jnp.where(work.hp>0,work.volatile,work.volatile & jnp.uint32(~locks.DEFENSE_CURL & 0xffffffff)))\n    work=_lock_stamp_ends(work)\n    # Fidelity M2: and perishsong, yawn and partiallytrapped (design 2.4). A trapper's faint leaves its target's trap\n",
     "    work=work._replace(recharge_counter=jnp.where(work.hp>0,work.recharge_counter,0))\n    # Fidelity M2: and perishsong, yawn and partiallytrapped (design 2.4). A trapper's faint leaves its target's trap\n"),
    ('    work = work._replace(delayed_accuracy_draws=jnp.where(defer_residual[:,None],delayed_accuracy_draws,0))\n    # Gen 3 batch W06 (M03.R8 P4): and of the lock_fatigue stream (the original copy through repeated suspension), zero\n    # otherwise: a completed turn leaves no stale draw.\n    work = work._replace(lock_fatigue_draws=jnp.where(defer_residual[:,None],lock_fatigue_draws,0))\n    if _lifecycle_trace:\n',
     '    work = work._replace(delayed_accuracy_draws=jnp.where(defer_residual[:,None],delayed_accuracy_draws,0))\n    if _lifecycle_trace:\n'),
    ("        work=charging.residual(work,eligible=ordinary)\n    # Gen 3 batch W06 (M03.R10): an external stamp ends with its payload (charge expiry above, recharge tick, faint).\n    work=_lock_stamp_ends(work)\n    # Gen 3 batch W09 (WIRE-RULINGS I1 rule 4, X7.16; berries.py WIRE CONTRACT 3): the residual action's closing Update\n",
     "        work=charging.residual(work,eligible=ordinary)\n    # Gen 3 batch W09 (WIRE-RULINGS I1 rule 4, X7.16; berries.py WIRE CONTRACT 3): the residual action's closing Update\n"),
    ('    # battle continues and both actives are alive. Lum and infatuation run their onUpdate at the same event, then the I1\n    # berries (a Chesto holder put to sleep by Yawn or a Persim holder fatigued by Thrash at the residual cures this\n    # turn). Its lines follow |upkeep, after the device turn_end observation order, so the device carry does not project\n    # them: a lane where this Update changed anything is refused by name (device_public.w09_unprojected), never dropped.\n    _w09_post_residual=(residual_ready & ~work.done\n',
     '    # battle continues and both actives are alive. Lum and infatuation run their onUpdate at the same event, then the I1\n    # berries (a Chesto holder put to sleep by Yawn at the residual wakes this turn). Its lines follow |upkeep, after the\n    # device turn_end observation order, so the device carry does not project them: a lane where this Update changed\n    # anything is refused by name (device_public.w09_unprojected), never dropped.\n    _w09_post_residual=(residual_ready & ~work.done\n'),
)
# Gen 3 wave 6 (W07 two-turn, W19 I2 berries + item_pick, W23 Rain Dish, plus W07xW08/W07xW06 interactions): undone FIRST; reaches BEFORE_WAVE6_TRANSITION_SHA256.
GEN3_WAVE6_TRANSITION_DELTA = (
    ('from . import items as held\nfrom . import berries as berry_rules   # Gen 3 batch W19: the I2 residual 10/4 berries and the nature provenance check\nfrom . import weather as climate\n',
     'from . import items as held\nfrom . import weather as climate\n'),
    ('from .markers import FORESIGHT as _W05_FORESIGHT\nfrom . import two_turn as two_turn_rules   # Gen 3 batch W07 (WIRE-RULINGS M04; module two_turn.py frozen)\nfrom . import request_law\n',
     'from .markers import FORESIGHT as _W05_FORESIGHT\nfrom . import request_law\n'),
    ('    stockpile: stockpiling.StockpileTable | None = None\n    # Gen 3 batch W06 (WIRE-RULINGS M03): locked_moves.LockTable (kind, slot, Defense Curl), appended at index 46.\n    # None keeps every old trajectory (no lock is ever added); the M03 state leaves then stay neutral apart from the\n',
     '    stockpile: stockpiling.StockpileTable | None = None\n    # Gen 3 batch W06 (WIRE-RULINGS M03): locked_moves.LockTable (kind, slot, Defense Curl), appended last (index 46).\n    # None keeps every old trajectory (no lock is ever added); the M03 state leaves then stay neutral apart from the\n'),
    ('    locked_moves: locks.LockTable | None = None\n    # Gen 3 batch W07 (WIRE-RULINGS M04, X6, X9), appended after W06\'s field (indices 47-48): the two-turn rows\n    # (two_turn.TwoTurnTable) and the complete simulator-derived move-target column (MoveTargets). Both None exactly\n    # when the vocabulary holds no two-turn member (_w07_tables): then no Pokemon can hold a semi-invulnerable charge\n    # and every old trajectory is kept.\n    two_turn: two_turn_rules.TwoTurnTable | None = None\n    move_targets: "MoveTargets | None" = None\n\n',
     '    locked_moves: locks.LockTable | None = None\n\n'),
    ('W14_MOVES = frozenset(power_markers.USER_VOLATILE_MOVES) | power_markers.RAGE_MOVES\n\n\nclass MoveTargets(NamedTuple):\n    """Gen 3 batch W07 (M04.R1): the move-target column the Invulnerability event needs, by vocabulary move id.\n\n    foe: [M] bool, two_turn.foe_targeted over the Showdown `target` strings (Dex.forGen(3) move.target: the metadata\n    row\'s, emitted by generate_teams.cjs, else the committed simulator census\'s, _w07_target_column); an absent entry for\n    a real move, an unknown target string or a row / census disagreement raises at table build.\n    retarget: [M] bool, two_turn.retarget_self_unless_ghost (non-Ghost Curse becomes `self` at ModifyMove,\n    data/mods/gen4/moves.ts:271-276; useMoveInner re-picks the target, data/mods/gen3/scripts.ts:163-174).\n    ghost_type: [] int32, the vocabulary\'s \'ghost\' type id (-1 when absent), for the user\'s CURRENT types at use."""\n    foe: jax.Array\n    retarget: jax.Array\n    ghost_type: jax.Array\n\n\n# Gen 3 batch W07 (M04.R3; design note g03 section 1.2): the release-only 30% secondaries, Showdown 24c80eef. Bounce\n# secondary {chance: 30, status: \'par\'} (data/moves.ts:1743-1746); Sky Attack secondary {chance: 30, volatileStatus:\n# \'flinch\'} (data/moves.ts:16676-16679). They are rows of the ONE SecondaryTable (secondary.apply reads them like Body\n# Slam\'s and Rock Slide\'s), installed only with the two-turn table, so they are reached only by a release: the charge\n# turn removes the move from `acts` before any hit (two_turn.try_move `starts`). (chance, status, flinch)\nW07_SECONDARIES = {"bounce": (30, m.PAR, False), "skyattack": (30, m.NONE, True)}\n\n\n# Gen 3 batch W07 (M04.R1): the committed simulator census of every Gen 3 move key, Dex.forGen(3) (pokezero\'s\n# damage_calc_extension.MOVE_REGISTRY_PATH; a test there rebuilds it from the pinned simulator and requires the same\n# text). Its `census.target` is the same Showdown move.target generate_teams.cjs now emits per row: the column for a pool\n# generated before the row field existed. Read on the host at table build only.\nW07_MOVE_REGISTRY = ("src", "pokezero", "data", "gen3_move_mechanics.json")   # relative to the repository root\n_W07_REGISTRY_TARGETS = None\n\n\ndef _w07_registry_targets():\n    global _W07_REGISTRY_TARGETS\n    if _W07_REGISTRY_TARGETS is None:\n        import json\n        from pathlib import Path\n        path = Path(__file__).resolve().parents[1].joinpath(*W07_MOVE_REGISTRY)\n        doc = json.loads(path.read_text(encoding="utf-8"))\n        if doc.get("schema") != "pokezero.calc_move_registry.v3":\n            raise ValueError(f"TARGET_COLUMN_REQUIRED: {path.name} has schema {doc.get(\'schema\')!r}")\n        _W07_REGISTRY_TARGETS = {key: record["census"].get("target") for key, record in doc["moves"].items()}\n    return _W07_REGISTRY_TARGETS\n\n\ndef _w07_target_column(names, rows):\n    """The Showdown move.target column, one entry per vocabulary move. A metadata row\'s own `target` is used when present\n    (generate_teams.cjs); otherwise the committed simulator census\'s (W07_MOVE_REGISTRY). A row target that disagrees\n    with the census raises ValueError (TARGET_COLUMN_MISMATCH). A real move in neither stays None, and\n    two_turn.foe_targeted then rejects it: never defaulted (WIRE-RULINGS M04.R1)."""\n    census = _w07_registry_targets()\n    column = []\n    for name, row in zip(names, rows):\n        own = None if row is None else row.get("target")\n        known = census.get(name)\n        if own is not None and known is not None and own != known:\n            raise ValueError(f"TARGET_COLUMN_MISMATCH: move {name!r} row target {own!r} != simulator census {known!r}")\n        column.append(own if own is not None else known)\n    return column\n\n\ndef _w07_tables(metadata, secondary):\n    """(two_turn table, MoveTargets, SecondaryTable) for Gen 3 batch W07.\n\n    When the vocabulary holds a two-turn member (two_turn.TWO_TURN_MOVES) the target column is REQUIRED for every real\n    move (M04.R1: a missing target silently disables the invulnerability check, so it is rejected, never defaulted):\n    each row\'s own `target`, else the committed simulator census\'s (_w07_target_column); a move in neither makes\n    two_turn.foe_targeted raise ValueError naming it. When no member is in the vocabulary nobody can charge a\n    semi-invulnerable move, so the tables are None (the column is still validated if any row carries one): the step is\n    then exactly the pre-W07 step."""\n    names = list(metadata["vocabulary"]["moves"])\n    rows = metadata["moves"]\n    members = any(name in two_turn_rules.TWO_TURN_MOVES for name in names)\n    supplied = any(row is not None and "target" in row for row in rows)\n    if not members and not supplied:\n        return None, None, secondary\n    column = _w07_target_column(names, rows)\n    foe = two_turn_rules.foe_targeted(column, names)\n    if not members:\n        return None, None, secondary\n    types = list(metadata["vocabulary"].get("types", ()))\n    targets = MoveTargets(foe, two_turn_rules.retarget_self_unless_ghost(names),\n                          jnp.asarray(types.index("ghost") if "ghost" in types else -1, jnp.int32))\n    if secondary is not None:\n        chance, status, flinch = (np.asarray(secondary.chance).copy(), np.asarray(secondary.status).copy(),\n                                  np.asarray(secondary.flinch).copy())\n        for i, name in enumerate(names):\n            if name in W07_SECONDARIES:\n                chance[i], status[i], flinch[i] = W07_SECONDARIES[name]\n        secondary = secondary._replace(chance=jnp.asarray(chance, jnp.int32), status=jnp.asarray(status, jnp.int32),\n                                       flinch=jnp.asarray(flinch, bool))\n    return two_turn_rules.from_metadata(metadata), targets, secondary\n\n',
     'W14_MOVES = frozenset(power_markers.USER_VOLATILE_MOVES) | power_markers.RAGE_MOVES\n\n'),
    ("        _secondary_rows = gated.with_flinch_rows(_secondary_rows, gated_table)\n    # Gen 3 batch W07: the two-turn rows, the target column and the release-only secondary rows (_w07_tables), chained\n    # after W12's flinch rows so Fake Out / Snore and Bounce / Sky Attack all share the ONE SecondaryTable.\n    _w07_two_turn,_w07_targets,_secondary_rows=_w07_tables(metadata,_secondary_rows)\n    return MoveTable(\n",
     '        _secondary_rows = gated.with_flinch_rows(_secondary_rows, gated_table)\n    return MoveTable(\n'),
    ('        stockpile=stockpiling.from_metadata(metadata),\n        locked_moves=locks.from_metadata(metadata),\n        two_turn=_w07_two_turn,move_targets=_w07_targets)\n\n',
     '        stockpile=stockpiling.from_metadata(metadata),\n        locked_moves=locks.from_metadata(metadata))\n\n'),
    ('        values["happiness"] = jnp.asarray(pool["happiness"][indices], jnp.int32)\n    # Gen 3 batch W19 (WIRE-RULINGS "W19: I2", State): `nature` is immutable constructor metadata loaded from the pool\n    # (team_pool.FIELDS "nature", vocabulary "natures"). Unlike happiness above there is NO silent default for a real\n    # holder: any battle holding an I2 berry must carry a verified known nature for every member (any member can\n    # receive the berry by Trick), else berries.verify_nature_provenance raises I2_NATURE_PROVENANCE_MISSING /\n    # I2_NATURE_UNKNOWN. The I2 ids come from the engine table, or from the pool\'s own metadata when no table is given.\n    # The leaf is loaded for exactly those battles; every other battle keeps 0 (the registered neutral value), so no\n    # existing trajectory, state digest or stored layout changes for a battle without an I2 berry. A pool with neither a\n    # table nor metadata is an authored fixture: its leaf stays 0, which is lawful only while it holds no I2 berry.\n    natures = np.asarray(pool["nature"])[indices] if "nature" in pool else None\n    i2_table = table.items if table is not None and table.items is not None else berry_rules.i2_columns_from_pool(pool)\n    if i2_table is not None:\n        needs = berry_rules.verify_nature_provenance(i2_table, np.asarray(pool["item"])[indices], natures)\n        if needs.any():\n            values["nature"] = jnp.asarray(np.where(needs[:, None, None], natures, 0), jnp.int32)\n    hp = values["stats"][..., 0]\n',
     '        values["happiness"] = jnp.asarray(pool["happiness"][indices], jnp.int32)\n    hp = values["stats"][..., 0]\n'),
    ('    return after._replace(volatile=volatile)\n\n\ndef _w19_i2_eat_site_hook(work,side,result):\n    """Gen 3 batch W19: the ONE named I2 eat site (berries.I2_EAT_SITE), called right after the residual 10/4 I2 item write.\n\n    eatItem sets lastItem (sim/pokemon.ts:1791-1829 as WIRE-RULINGS W19 cites it). W19 precedes W24, so W24 must retrofit\n    its last_item write HERE (WIRE-RULINGS W19 restriction 1; M10.R3; wave plan v3.1 wave 10): `result.eaten` is the [B]\n    mask of holders that ate and `result.berry` the eaten item id, on the active of `side`. Until W24 nothing is written\n    (no last_item leaf exists yet); Recycle is not admitted before W24."""\n    del side,result\n    return work\n\n',
     '    return after._replace(volatile=volatile)\n\n'),
    ('    lock_fatigue: jax.Array | None = None  # [B,2]; None means the value sample_chance_inputs draws\n    # Gen 3 batch W19 (WIRE-RULINGS "W19: I2", Draws; g01_multi_hit.md 3.3 row item_pick): [B,2] bound ITEM_PICK_BOUND (60),\n    # salt ITEM_PICK_SALT (4123105), indexed by the residual holder\'s side. A flavour-berry confusion Start at residual 10/4\n    # reads 2 + v % 4 iff the Start runs; Oran and Sitrus read nothing. Appended after W06\'s lock_fatigue (wave-6\n    # integration, position 13); read by name only. W20\'s Starf pick reuses this ONE stream.\n    item_pick: jax.Array | None = None  # [B,2]; None means the value sample_chance_inputs draws\n\n',
     '    lock_fatigue: jax.Array | None = None  # [B,2]; None means the value sample_chance_inputs draws\n\n'),
    ('LOCK_FATIGUE_BOUND = 4\n# Gen 3 batch W19: ChanceInputs.item_pick, fold_in(step key, ITEM_PICK_SALT) (g01_multi_hit.md 3.3 row item_pick; wave plan v3.1\n# section 4 wave 6), its own fold_in from the same split key, so no existing field and no key advance reads it. Distinct\n# from 271828, 1618033, 1414213, 314159, 982451653+n, 1732050, 2236067, 2449489, 2828427, 3872983, 2645751, 3741657 and\n# 4358898 (lock_fatigue). 60 is divisible by 4, so the confusion duration 2 + v % 4 is unbiased (G01 3.2 rule 3).\nITEM_PICK_SALT = 4123105\nITEM_PICK_BOUND = 60\n# The appended, key-derived ChanceInputs streams: None means "the value sample_chance_inputs draws". The six original\n# fields are always required. Every name-keyed consumer of ChanceInputs reads this tuple rather than a positional cut.\nOPTIONAL_CHANCE_FIELDS = (\n    \'effect\',\'shed_skin\',\'random_power\',\'residual_ties\',\'multihit\',\'delayed_accuracy\',\'lock_fatigue\',\'item_pick\')\n\n',
     'LOCK_FATIGUE_BOUND = 4\n\n'),
    ('        LOCK_FATIGUE_BOUND))(keys)\n\n\ndef item_pick_chance(keys):\n    """Gen 3 batch W19: ChanceInputs.item_pick [B,2] in [0, 60) from the step\'s split keys (split(state.keys,2)[:,1])."""\n    return jax.vmap(lambda key:jax.random.randint(jax.random.fold_in(key,ITEM_PICK_SALT),(2,),0,ITEM_PICK_BOUND))(keys)\n\n',
     '        LOCK_FATIGUE_BOUND))(keys)\n\n'),
    ('        delayed_accuracy=delayed_accuracy_chance(keys),\n        lock_fatigue=lock_fatigue_chance(keys),\n        item_pick=item_pick_chance(keys))\n\n',
     '        delayed_accuracy=delayed_accuracy_chance(keys),\n        lock_fatigue=lock_fatigue_chance(keys))\n\n'),
    ("    batch = state.hp.shape[0]\n    # Name-keyed (Gen 3 batch W19: no positional reads of ChanceInputs); a ChanceInputs field without a declared shape fails.\n    # W05's multihit is [B,2,20] (bounds multihit.MULTIHIT_BOUNDS), W08's delayed_accuracy [B,2] (bound DELAYED_ACCURACY_BOUND),\n    # W06's lock_fatigue [B,2] (bound LOCK_FATIGUE_BOUND) and W19's item_pick [B,2] (bound ITEM_PICK_BOUND), optional like\n    # effect / shed_skin / random_power / residual_ties; no bounds table exists here for any stream, so only the shape is checked.\n    shapes = dict(draws=(batch,2,12),phazing=(batch,2),secondary=(batch,2),sleep_talk=(batch,2),entry_ties=(batch,2),\n        initial_tie=(batch,),effect=(batch,2,5),shed_skin=(batch,2),random_power=(batch,2),residual_ties=(batch,8),\n        multihit=(batch,2,multihit_rules.MULTIHIT_WIDTH),delayed_accuracy=(batch,2),lock_fatigue=(batch,2),item_pick=(batch,2))\n    if getattr(chance_inputs,'_fields',None)!=tuple(shapes):\n        raise ValueError('chance inputs must have declared integer batch shapes')\n    for name,shape in shapes.items():\n        value=getattr(chance_inputs,name)\n        if value is None and name in OPTIONAL_CHANCE_FIELDS:continue   # optional streams derive from keys\n        compatible=(name=='effect' and value is not None and value.shape==(batch,2,4))\n        if value is None or (value.shape != shape and not compatible) or not jnp.issubdtype(value.dtype,jnp.integer):\n",
     "    batch = state.hp.shape[0]\n    # Gen 3 batch W05: the ELEVENTH entry (index 10, after W13's residual_ties (batch,8) at index 9) is ChanceInputs.multihit\n    # [B,2,20] (bounds multihit.MULTIHIT_BOUNDS), optional like effect/shed_skin/random_power/residual_ties; no bounds table\n    # exists here for any stream, so only its shape is checked. Gen 3 batch W08: the TWELFTH (index 11) is\n    # ChanceInputs.delayed_accuracy [B,2] (bound DELAYED_ACCURACY_BOUND), optional the same way. Gen 3 batch W06: the\n    # THIRTEENTH entry (index 12, after W08's delayed_accuracy) is ChanceInputs.lock_fatigue [B,2] (bound LOCK_FATIGUE_BOUND).\n    shapes = ((batch,2,12),(batch,2),(batch,2),(batch,2),(batch,2),(batch,),(batch,2,5),(batch,2),(batch,2),(batch,8),\n              (batch,2,multihit_rules.MULTIHIT_WIDTH),(batch,2),(batch,2))\n    for index,(value,shape) in enumerate(zip(chance_inputs,shapes,strict=True)):\n        if value is None and index>=6:continue   # optional streams derive from keys\n        compatible=(index==6 and value is not None and value.shape==(batch,2,4))\n        if value is None or (value.shape != shape and not compatible) or not jnp.issubdtype(value.dtype,jnp.integer):\n"),
    ('    lock_fatigue_draws=jnp.where(resuming[:,None],state.lock_fatigue_draws,lock_fatigue_draws)\n    # Gen 3 batch W19: the item_pick stream, the same way. A resumed suspended turn replays its saved copy\n    # (state.item_pick_draws) and the suspension save below re-saves that replayed value, so a turn that suspends, resumes and\n    # suspends again keeps the ORIGINAL draw (wave plan v3.1 section 4, amended "saved" policy); never fresh input on resume.\n    item_pick_draws=chance_inputs.item_pick\n    if item_pick_draws is None:item_pick_draws=item_pick_chance(splits[:,1])\n    item_pick_draws=jnp.where(resuming[:,None],state.item_pick_draws,item_pick_draws)\n    # Replacement requests do not consume another ordinary-turn chance block.\n',
     '    lock_fatigue_draws=jnp.where(resuming[:,None],state.lock_fatigue_draws,lock_fatigue_draws)\n    # Replacement requests do not consume another ordinary-turn chance block.\n'),
    ("        moves_cancelled |= eligible & (hp == 0)\n        if table.solar_beam is not None or table.two_turn is not None:\n            # twoturnmove's onMoveAborted (data/conditions.ts:320-322; sim/battle-actions.ts:314): a BeforeMove failure\n            # (sleep, freeze, flinch, Truant, confusion self-hit, attraction, full paralysis) clears the charge. Gen 3 batch\n            # W07 (M04.R2): the same shared leaves and the same clear for the seven two-turn members as for Solar Beam.\n            if _lifecycle_trace and table.two_turn is not None:_public_trace=status_callbacks.unknown(_public_trace,\n                eligible & ~before.can_act & table.two_turn.charge[_active(work.charge_move,work,side)])\n            work=charging.clear(work,side,eligible=eligible & ~before.can_act)\n",
     '        moves_cancelled |= eligible & (hp == 0)\n        if table.solar_beam is not None:\n            work=charging.clear(work,side,eligible=eligible & ~before.can_act)\n'),
    ("                hustle=_w06_self_hustle,compound_eyes=_w06_self_eyes,sand_veil=_w06_self_veil)\n            if table.two_turn is not None:\n                # Gen 3 batch W07 x W06: holder's own Invulnerability event on self-source Bide release.\n                _w06_self_hit=_w06_self_hit & ~two_turn_rules.semi_invulnerable(table.two_turn,_active(work.charge_move,work,side))\n            _w06_self_hp=_active(work.hp,work,side)\n",
     '                hustle=_w06_self_hustle,compound_eyes=_w06_self_eyes,sand_veil=_w06_self_veil)\n            _w06_self_hp=_active(work.hp,work,side)\n'),
    ('        _w14_aborted=_w14_aborted | (eligible & ~before.can_act) | _w06_bide_aborted\n        if table.solar_beam is not None or table.two_turn is not None:\n            # Gen 3 batch W07 x W06: Bide duration-1 BeforeMove false runs MoveAborted, clearing any held twoturnmove.\n            work=charging.clear(work,side,eligible=_w06_bide_aborted)\n        active = work.active[rows, side]\n',
     '        _w14_aborted=_w14_aborted | (eligible & ~before.can_act) | _w06_bide_aborted\n        active = work.active[rows, side]\n'),
    ("            acts &= ~starts\n        if table.two_turn is not None:\n            # Gen 3 batch W07 (M04.R2): each member's onTryMove at the Solar Beam site, after PP and the Sleep Talk / Counter /\n            # Damp gates (data/moves.ts:5912-5922 Fly, :3600-3610 Dig, :3765-3779 Dive, :1718-1728 Bounce, :16639-16650 Skull\n            # Bash, :14795-14805 Razor Wind, :16665-16675 Sky Attack). removeVolatile(move.id) succeeds on the release turn\n            # (both shared leaves clear, the move proceeds, no PP: charge_locked above); otherwise -prepare, twoturnmove\n            # (charge_move = move, charge_counter = CHARGE_DURATION 2) and the move ends (no accuracy, no hit, no secondary).\n            # Solar Beam is not a two_turn row, so the two sites are disjoint. Skull Bash's this.boost({def: 1})\n            # (:16644) runs on the charge turn before twoturnmove, capped at +6. The move-specific release is this\n            # try_move; the two-turn LOCK is the request / PP lock of the same leaves (state.usable_moves).\n            _w07_try=two_turn_rules.try_move(table.two_turn,_active(work.charge_move,work,side),\n                _active(work.charge_counter,work,side),move,eligible=acts)\n            _w07_boosts=_active(work.boosts,work,side)\n            _w07_skull=two_turn_rules.skull_bash_boost(table.two_turn,move,_w07_boosts[:,two_turn_rules.DEF_INDEX],\n                starts=_w07_try.starts)\n            work=work._replace(charge_move=_set_active(work.charge_move,work,side,_w07_try.charge_move),\n                charge_counter=_set_active(work.charge_counter,work,side,_w07_try.charge_counter),\n                boosts=_set_active(work.boosts,work,side,_w07_boosts.at[:,two_turn_rules.DEF_INDEX].set(_w07_skull.stage)))\n            if _device_public is not None:device_public.observe(_device_public,work,_w07_skull.attempted)\n            # -prepare (and Skull Bash's -boost) and the locked release have no owned public event: fail closed.\n            if _lifecycle_trace:_public_trace=status_callbacks.unknown(_public_trace,_w07_try.starts | _w07_try.release)\n            acts &= ~_w07_try.starts\n        if table.self_destruct is not None:\n",
     '            acts &= ~starts\n        if table.self_destruct is not None:\n'),
    ("            phase1_num,phase1_den = absorb.damage_phase1(table.absorption,typ,_active(work.volatile,work,side))\n        _w07_final_num,_w07_final_den=(1,1)\n        if table.two_turn is not None:\n            # Gen 3 batch W07 (M04.R4): Bounce's onSourceBasePower chainModify(2) for Gust / Twister (data/moves.ts:1737-1741),\n            # a BasePower change applied before the step's other BasePower handlers (two_turn.base_power's contract); and\n            # the Fly / Dig / Dive onSourceModifyDamage x2 (data/moves.ts:5931-5935, :3622-3626, :3791-3794) as the one X9\n            # final-stage pair mechanics.gen3_damage(final_num=, final_den=) (two_turn.damage_modifier). W11's Minimize\n            # factor MULTIPLIES into _w07_final_num / _w07_final_den here (its join point); no second final scaling.\n            # W15's Magnitude power is already resolved above, so Dig's x2 applies to the drawn power's damage. The step's\n            # later hits (Bonemerang's second hit, W05's hits 2+) read the same power and the same pair.\n            _w07_target_charge=_active(work.charge_move,work,foe)\n            _w07_power=power\n            power=two_turn_rules.base_power(table.two_turn,_w07_target_charge,move,power)\n            _w07_final_num,_w07_final_den=two_turn_rules.damage_modifier(table.two_turn,_w07_target_charge,move)\n            # The lifecycle observers read the static power and no final factor: fail closed on a changed hit.\n            if _lifecycle_trace:_public_trace=status_callbacks.unknown(_public_trace,\n                acts & ((power!=_w07_power) | (_w07_final_num!=_w07_final_den)))\n        # Gen 3 batch W05: the base power before the BasePower chain, which each later hit of a multi-hit move re-enters\n",
     '            phase1_num,phase1_den = absorb.damage_phase1(table.absorption,typ,_active(work.volatile,work,side))\n        # Gen 3 batch W05: the base power before the BasePower chain, which each later hit of a multi-hit move re-enters\n'),
    ('            guts=guts,\n            final_num=_w07_final_num,final_den=_w07_final_den,\n            effectiveness_num=num, effectiveness_den=den, immune=immune, roll=85 + chance[:, 5], screen=_w04_screen)\n',
     '            guts=guts,\n            effectiveness_num=num, effectiveness_den=den, immune=immune, roll=85 + chance[:, 5], screen=_w04_screen)\n'),
    ('            guts=guts,\n            final_num=_w07_final_num,final_den=_w07_final_den,\n            effectiveness_num=num, effectiveness_den=den, immune=immune, roll=85 + _effect[:, 1], screen=_w04_screen)\n',
     '            guts=guts,\n            effectiveness_num=num, effectiveness_den=den, immune=immune, roll=85 + _effect[:, 1], screen=_w04_screen)\n'),
    ('            guts=guts,\n            final_num=_w07_final_num,final_den=_w07_final_den,\n            effectiveness_num=_num_cc, effectiveness_den=_den_cc, immune=immune, roll=85 + _effect[:, 1], screen=_w04_screen)\n',
     '            guts=guts,\n            effectiveness_num=_num_cc, effectiveness_den=_den_cc, immune=immune, roll=85 + _effect[:, 1], screen=_w04_screen)\n'),
    ("            compound_eyes=compound_eyes,sand_veil=sand_veil)\n        # Gen 3 batch W07 (X7.6, M04.R5, X6): the Invulnerability event (data/mods/gen3/scripts.ts:322-327) for every move\n        # that reaches tryMoveHit's per-target path, read from the target's REAL charging state (charge_move; no new bit).\n        # _w07_semi is the RAW isSemiInvulnerable() (two_turn.semi_invulnerable; sim/pokemon.ts:2185-2188), the operand of\n        # the OHKO block's skip (:369). _w07_invulnerable is the POST-Lock-On result (two_turn.invulnerable_miss): only\n        # `false` misses, and Lock-On / Mind Reader's onSourceInvulnerability returns 0 (data/moves.ts:10420-10423). Lock-On\n        # is W11's: sure_hit stays the module default False here, and W11 passes markers.sure_hit_pair as the SAME\n        # `sure_hit=` keyword to both two_turn.invulnerable_miss and ohko.accuracy below (its join point). The target\n        # column is the effective one: non-Ghost Curse is `self` (two_turn.effective_targeted, the user's CURRENT types).\n        _w07_semi=jnp.zeros_like(acts)\n        _w07_invulnerable=jnp.zeros_like(acts)\n        if table.two_turn is not None:\n            _w07_foe_charge=_active(work.charge_move,work,foe)\n            _w07_semi=two_turn_rules.semi_invulnerable(table.two_turn,_w07_foe_charge)\n            _w07_targeted=(two_turn_rules.effective_targeted(table.move_targets.foe,table.move_targets.retarget,move,\n                jnp.any(own_types==table.move_targets.ghost_type,axis=1)) | _w06_release)\n            _w07_invulnerable=two_turn_rules.invulnerable_miss(table.two_turn,_w07_foe_charge,move,targeted=_w07_targeted)\n            # -miss with no accuracy roll has no owned public event here: fail closed on every such lane.\n            if _lifecycle_trace:_public_trace=status_callbacks.unknown(_public_trace,acts & _w07_invulnerable)\n        _w07_ordinary_hit=hit\n        if table.ohko is not None:\n",
     '            compound_eyes=compound_eyes,sand_veil=sand_veil)\n        if table.ohko is not None:\n'),
    ("                chance[:,6],ordinary_hit=hit).hit\n            if table.two_turn is not None:\n                # Gen 3 batch W07 (X6): the RAW semi-invulnerable lanes skip the level gate and the 30 + level accuracy\n                # (data/mods/gen3/scripts.ts:369): the same ohko.accuracy call with semi_invulnerable=_w07_semi on those\n                # lanes (the W02 call above is kept verbatim). Without Lock-On (sure_hit False, W11's keyword) such a lane\n                # already missed at the Invulnerability event; W11 adds sure_hit= to this call (its join point).\n                hit=jnp.where(_w07_semi,ohko_rules.accuracy(table.ohko,move,_active(work.level,work,side),\n                    _active(work.level,work,foe),chance[:,6],ordinary_hit=_w07_ordinary_hit,\n                    semi_invulnerable=_w07_semi).hit,hit)\n        # Gen 3 batch W07: the Invulnerability miss removes the hit before Protect, immunity, TryHit and every on-hit\n        # effect (two_turn.invulnerable_miss's caller contract). PP, last_move and the move line already happened. A W05\n        # multi-hit lane is one tryMoveHit, so this one miss stops its whole loop (_w05_ran below reads `hit`).\n        hit &= ~_w07_invulnerable\n        if table.formula_moves is not None:\n",
     '                chance[:,6],ordinary_hit=hit).hit\n        if table.formula_moves is not None:\n'),
    ('                    burned=_active(work.status,work,side)==m.BRN,guts=guts,\n                    final_num=_w07_final_num,final_den=_w07_final_den,\n                    effectiveness_num=_w05_num,effectiveness_den=_w05_den,immune=_w05_num==0,\n',
     '                    burned=_active(work.status,work,side)==m.BRN,guts=guts,\n                    effectiveness_num=_w05_num,effectiveness_den=_w05_den,immune=_w05_num==0,\n'),
    ('        if _device_public is not None:\n            device_public.public_move_state(_device_public,_device_move_before,work,side,move,caller_acts,\n                w07_charge=None if table.two_turn is None else table.two_turn.charge)\n            _device_drag_before=work\n',
     '        if _device_public is not None:\n            device_public.public_move_state(_device_public,_device_move_before,work,side,move,caller_acts)\n            _device_drag_before=work\n'),
    ("            if _device_public is not None:_device_weather_old_hp=_active(work.hp,work,side)\n            _w07_chip_eligible=ordinary\n            if table.two_turn is not None:\n                # Gen 3 batch W07 (M04.R2): a Dig / Dive holder's onImmunity skips sandstorm and hail damage\n                # (data/moves.ts:3613-3615, :3782-3784; sim/battle.ts:2150), read from its REAL charge_move. The lifecycle\n                # observers do not model the skip: fail closed on a skipped holder in any weather.\n                _w07_weather_immune=two_turn_rules.weather_immune(table.two_turn,_active(work.charge_move,work,side))\n                _w07_chip_eligible=ordinary & ~_w07_weather_immune\n                if _lifecycle_trace:_public_trace=status_callbacks.unknown(_public_trace,ordinary & _w07_weather_immune)\n            hp = climate.chip(table.weather,effective_weather,_active(work.types,work,side),\n                _active(work.ability,work,side),_active(work.hp,work,side),\n                _active(work.max_hp,work,side),eligible=_w07_chip_eligible)\n            work = work._replace(hp=_set_active(work.hp,work,side,hp))\n",
     '            if _device_public is not None:_device_weather_old_hp=_active(work.hp,work,side)\n            hp = climate.chip(table.weather,effective_weather,_active(work.types,work,side),\n                _active(work.ability,work,side),_active(work.hp,work,side),\n                _active(work.max_hp,work,side),eligible=ordinary)\n            work = work._replace(hp=_set_active(work.hp,work,side,hp))\n'),
    ('                    device_public.observe(_device_public,work,_shed_skin_cure)\n            # Gen 3 batch W23 (A2; WIRE-RULINGS "W23: A2", X12 "Rain Dish, 10/3"): Rain Dish\'s onResidual (order 10, subOrder\n            # 3, onWeather undefined: data/mods/gen3/abilities.ts:189-199) is the third handler of this ability pair, no new\n            # event or tie. The weather is evaluated HERE, on the current actives (the order-8 clock above has already run,\n            # so Rain Dance\'s last turn gives none; a living Air Lock / Cloud Nine on either side suppresses it), as is the\n            # holder\'s current ability. A living holder in effective rain heals baseMaxhp/16: battle.heal raises it to 1 and\n            # caps it at the missing HP, nothing at full HP (sim/battle.ts:2294-2336). No activeTurns gate. A positive heal\n            # alone prints -heal|X|hp|[from] ability: Rain Dish (pre-item), so it alone reveals the ability.\n            if table.entry is not None and table.entry.rain_dish is not None and table.weather is not None:\n                _rain_dish_weather=climate.effective(table.weather,work.weather,work.ability[rows[:,None],sides,work.active],\n                    work.hp[rows[:,None],sides,work.active])\n                _rain_dish_old=_active(work.hp,work,side);_rain_dish_max=_active(work.max_hp,work,side)\n                _rain_dish_attempt=(eligible & ability_event & (_rain_dish_old>0) & (_rain_dish_weather==climate.RAIN)\n                    & table.entry.rain_dish[_active(work.ability,work,side)])\n                _rain_dish_heal=_rain_dish_attempt & (_rain_dish_old<_rain_dish_max)\n                _rain_dish_new=jnp.where(_rain_dish_heal,\n                    jnp.minimum(_rain_dish_max,_rain_dish_old+jnp.maximum(1,_rain_dish_max//16)),_rain_dish_old)\n                if _lifecycle_trace:\n                    # No owned emitter: the attempt (a full-HP one too) is recorded unhandled, as Speed Boost\'s is.\n                    _public_trace=execution_accounting.unhandled_attempt(_public_trace,\n                        execution_accounting.Site.RAIN_DISH,side,active=_rain_dish_attempt)\n                work=work._replace(hp=_set_active(work.hp,work,side,_rain_dish_new))\n                # The shared heal/status HP write below stores where(heal_event, healed, hp) at this position (its elif\n                # included): refresh the local so it carries the heal. The identity wherever Rain Dish did not heal. The\n                # holder\'s 10/4 berry (Gen 3 batch W19) is a LATER event of this loop, so its threshold reads this healed HP.\n                hp=jnp.where(_rain_dish_heal,_rain_dish_new,hp)\n                if _device_public is not None:\n                    device_public.reveal_ability(_device_public,work,side,_rain_dish_heal)\n                    device_public.hp_line(_device_public,work,side,_rain_dish_heal,source_class=device_public.HP_PRE_ITEM)\n        healed = hp\n',
     '                    device_public.observe(_device_public,work,_shed_skin_cure)\n        healed = hp\n'),
    ('                    boosts=_set_active(work.boosts,work,side,boosts))\n                # Gen 3 batch W19 (WIRE-RULINGS "W19: I2"; X7 position 17): Oran, Sitrus and the five flavour berries in the\n                # SAME existing residual 10/4 "heal" event pair as Leftovers and the pinch berries (residual_order.py:30-40):\n                # one handler per side, both tied orders, no new event and no new tie. One held item per holder, so this\n                # never meets a Leftovers heal or a pinch eat on the same holder. Eat at hp*2 <= max_hp on a living active;\n                # heal through the shared HP write below; a disliked flavour starts confusion through the existing start\n                # (2 + item_pick[side] % 4, read iff the Start runs; Own Tempo and an existing confusion block it, Safeguard\n                # does not). The item clears through the existing residual item write.\n                _w19_item_before=_active(work.item,work,side)\n                _w19=berry_rules.consume_i2_berry(table.items,_w19_item_before,hp,_active(work.max_hp,work,side),\n                    _active(work.nature,work,side),_active(work.confusion_counter,work,side),\n                    (table.secondary.own_tempo[_active(work.ability,work,side)] if table.secondary is not None\n                        else jnp.zeros(hp.shape,jnp.bool_)),\n                    item_pick_draws[rows,side],eligible=eligible & heal_event)\n                healed=jnp.where(_w19.eaten,_w19.hp,healed)\n                if _device_public is not None:\n                    device_public.reveal_item(_device_public,work,side,_w19_item_before,_w19.eaten)\n                work=work._replace(item=_set_active(work.item,work,side,_w19.item),\n                    confusion_counter=_set_active(work.confusion_counter,work,side,_w19.confusion))\n                work=_w19_i2_eat_site_hook(work,side,_w19)\n                if _device_public is not None:\n                    device_public.volatile(_device_public,work,side,\'confusion\',jnp.ones_like(_w19.started),_w19.started)\n                if _lifecycle_trace:\n                    # No owning lifecycle receipt exists for the I2 eat lines yet: every eat is UNKNOWN (fail closed).\n                    _public_trace=status_callbacks.unknown(_public_trace,_w19.eaten)\n                # Gen 3 batch W20 (I3, provisional until W18+W24): Lansat and Starf, the same residual 10/4 handler slot\n                # (held_extra.consume_pinch_extra). Kept provisional (_w20_item_pick=None, Starf uneaten) while W20\'s\n                # fragment refuses all holders and before W18/W24 + planner item_pick Starf cut land.\n                if table.held_extra is not None:\n',
     "                    boosts=_set_active(work.boosts,work,side,boosts))\n                # Gen 3 batch W20 (I3): Lansat and Starf, the same residual 10/4 handler slot (held_extra.consume_pinch_extra).\n                # Starf's draw is the holder's side of W19's item_pick. This base has no such stream, so the pick is None and\n                # Starf is not eaten; at the W19 rebase it becomes item_pick_draws[rows,side] (the saved copy on a resumed turn).\n                if table.held_extra is not None:\n"),
    ("                _w08_sand_veil=table.weather.sand_veil[_active(work.ability,work,side)] & (_w08_weather==climate.SAND)\n            # Gen 3 batch W07 on W08 (M04 x M07): a semi-invulnerable occupant (Fly / Dig / Dive / Bounce) blocks the\n            # order-11 impact at trySpreadMoveHit's Invulnerability event; no Lock-On bit until W11 (wave 7). Foresight\n            # is read from the occupant's volatile bit, as the W05 loop reads it.\n            _w08_invulnerable=(two_turn_rules.semi_invulnerable(table.two_turn,_active(work.charge_move,work,side))\n                if table.two_turn is not None else jnp.zeros_like(_w08_live))\n            _w08_r=delayed.residual(_w08_table,delayed_accuracy_draws[rows,side],\n",
     '                _w08_sand_veil=table.weather.sand_veil[_active(work.ability,work,side)] & (_w08_weather==climate.SAND)\n            # No semi-invulnerable state exists at this base (W07, wave 6) and no Lock-On bit (W11, wave 7): the real state\n            # for both is "off". Foresight is read from the occupant\'s volatile bit, as the W05 loop reads it (no admitted\n            # move sets it at this base either).\n            _w08_r=delayed.residual(_w08_table,delayed_accuracy_draws[rows,side],\n'),
    ('                target_hp=_active(work.hp,work,side),target_substitute_hp=_active(work.substitute_hp,work,side),\n                eligible=_w08_continues,invulnerable=_w08_invulnerable,\n                target_foresight=(_active(work.volatile,work,side) & jnp.uint32(_W05_FORESIGHT))!=0,\n',
     '                target_hp=_active(work.hp,work,side),target_substitute_hp=_active(work.substitute_hp,work,side),\n                eligible=_w08_continues,invulnerable=jnp.zeros_like(_w08_live),\n                target_foresight=(_active(work.volatile,work,side) & jnp.uint32(_W05_FORESIGHT))!=0,\n'),
    ('    work = work._replace(lock_fatigue_draws=jnp.where(defer_residual[:,None],lock_fatigue_draws,0))\n    # Gen 3 batch W19: and of the item_pick stream (both sides), zero otherwise (turn completion zeroes it).\n    work = work._replace(item_pick_draws=jnp.where(defer_residual[:,None],item_pick_draws,0))\n    if _lifecycle_trace:\n',
     '    work = work._replace(lock_fatigue_draws=jnp.where(defer_residual[:,None],lock_fatigue_draws,0))\n    if _lifecycle_trace:\n'),
    ("                volatile=work.volatile.at[rows,side,active].set(jnp.where(tick,next_vol,old_vol)))\n    if table.solar_beam is not None or table.two_turn is not None:\n        # Gen 3 batch W07 (M04.R2): twoturnmove's duration 2 (data/conditions.ts:290) is the same residual tick and expiry\n        # on the shared charge leaves for the seven members as for Solar Beam (no second counter).\n        work=charging.residual(work,eligible=ordinary)\n",
     '                volatile=work.volatile.at[rows,side,active].set(jnp.where(tick,next_vol,old_vol)))\n    if table.solar_beam is not None:\n        work=charging.residual(work,eligible=ordinary)\n'),
)
# Gen 3 wave 7 (W10 M08 restrictions + W11 M09a Lock-On/Foresight/Minimize, plus W07xW11 X6): undone after W17; reaches BEFORE_WAVE7_TRANSITION_SHA256.
GEN3_WAVE7_TRANSITION_DELTA = (
    ('from . import two_turn as two_turn_rules   # Gen 3 batch W07 (WIRE-RULINGS M04; module two_turn.py frozen)\nfrom . import markers as marker_rules   # Gen 3 batch W11: Lock-On, Mind Reader, Foresight, Odor Sleuth, Minimize (M09a module, frozen)\nfrom . import request_law\nfrom . import restrictions as restriction_rules   # Gen 3 batch W10: Taunt, Torment, Disable, Imprison, Spite, Grudge (M08 module, frozen)\nfrom .effects import MoveEffects, from_metadata as effects_from_metadata, stall_success, cure_team, weather_healing\n',
     'from . import two_turn as two_turn_rules   # Gen 3 batch W07 (WIRE-RULINGS M04; module two_turn.py frozen)\nfrom . import request_law\nfrom .effects import MoveEffects, from_metadata as effects_from_metadata, stall_success, cure_team, weather_healing\n'),
    ('    move_targets: "MoveTargets | None" = None\n    # Gen 3 batch W10 (WIRE-RULINGS M08): restrictions.RestrictionTable (kind, is_status, canon with every Hidden Power\n    # alias folded, the Struggle id), appended after Wave 6\'s fields (index 49). None keeps every old trajectory.\n    restrictions: restriction_rules.RestrictionTable | None = None\n    # Gen 3 batch W11 (WIRE-RULINGS M09a): the markers module\'s name-keyed rows, appended last (index 50). None keeps\n    # every old trajectory (no lockon / foresight / minimize read or written).\n    markers: marker_rules.MarkerTable | None = None\n\n',
     '    move_targets: "MoveTargets | None" = None\n\n'),
    ('\n# Gen 3 batch W11 (WIRE-RULINGS X9, M09a.R2; verdict section 6 obligation 2): the NAMED refusal standing in for W07\'s\n# final-stage pair. Until W07\'s one `final_num` / `final_den` keyword on mechanics.gen3_damage is wired for Minimize, a\n# hit by a flags.minimize move (Astonish, Extrasensory, Needle Arm, Stomp) on a minimized target cannot take its x2:\n# this batch adds no second final-stage scaling. The x2 itself is computed by ONE helper, markers.final_factor (frozen\n# module), whose (num, den) W07\'s keyword takes at refit (step: `_w11_final`). Admission refuses the combination by this\n# name (gpu_engine/ported/m09a.json, conditional `minimize`), and the lifecycle writer marks a reached lane UNKNOWN.\nMINIMIZE_FINAL_PAIR_PENDING_W07 = \'MINIMIZE_FINAL_PAIR_PENDING_W07\'\n\n\ndef minimize_final_pair(table, move, target_volatile):\n    """([B] num, [B] den): the final ModifyDamage factor a minimized target adds (markers.final_factor; 2/1 or 1/1), and\n    [B] bool lanes where it is not 1/1 (the MINIMIZE_FINAL_PAIR_PENDING_W07 lanes). Pure: applies nothing to damage."""\n    num, den = marker_rules.final_factor(table, move, target_volatile)\n    return num, den, num != den\n\n\ndef tables_from_metadata(metadata: dict) -> MoveTable:\n',
     '\ndef tables_from_metadata(metadata: dict) -> MoveTable:\n'),
    ('        locked_moves=locks.from_metadata(metadata),\n        two_turn=_w07_two_turn,move_targets=_w07_targets,\n        restrictions=restriction_rules.from_metadata(metadata),markers=marker_rules.from_metadata(metadata))\n\n',
     '        locked_moves=locks.from_metadata(metadata),\n        two_turn=_w07_two_turn,move_targets=_w07_targets)\n\n'),
    ('# (residual_order.FUTURE_TIE_COLUMN, the order-11 slot pair); W06 reads column 3 (UPROAR_RESIDUAL_TIE_COLUMN);\n# W10 adds column 4 ("taunt") below; 5 and 7 stay reserved\n# Gen 3 batch W08 (M07): the impact\'s accuracy roll (data/mods/gen4/scripts.ts:169 randomChance(accuracy, 100), reached\n',
     "# (residual_order.FUTURE_TIE_COLUMN, the order-11 slot pair); W06 reads column 3 (UPROAR_RESIDUAL_TIE_COLUMN);\n# 4, 5 and 7 belong to later waves\n# Gen 3 batch W08 (M07): the impact's accuracy roll (data/mods/gen4/scripts.ts:169 randomChance(accuracy, 100), reached\n"),
    ('    \'effect\',\'shed_skin\',\'random_power\',\'residual_ties\',\'multihit\',\'delayed_accuracy\',\'lock_fatigue\',\'item_pick\')\n# Gen 3 batch W10 (WIRE-RULINGS M08.R5, X12): Taunt\'s 10/15 pair reads the frozen column 4. Disable has no residual order\n# in Gen 3 (unnumbered tail, subOrder 2) and its tick is state-inert per holder, so column 5 stays unread (reserved).\nRESIDUAL_TIE_COLUMN = {**RESIDUAL_TIE_COLUMN, "taunt": 4}\n\n',
     "    'effect','shed_skin','random_power','residual_ties','multihit','delayed_accuracy','lock_fatigue','item_pick')\n\n"),
    ("    mask = legal_actions(state)\n    restrictions = getattr(table,'restrictions',None)   # a caller may pass a view holding `combat` alone\n    if restrictions is not None:\n        # Gen 3 batch W10 (WIRE-RULINGS M08.R1): dispatch legality is the validator's PRIVATE set (request_law.move_offers:\n        # Taunt, Torment and a foe's hidden Imprison on top of PP, the derived Disable slots, Choice and Encore). With no\n        # legal slot every move choice the request shows is accepted and becomes Struggle (sim/side.ts:709-720). This mask\n        # is PRIVATE: an observation or public request must use observed_action_mask instead.\n        offers = request_law.move_offers(state,restrictions,usable=usable_moves(state))\n        moves = jnp.where(offers.forced_struggle[...,None],offers.observed.at[...,0].set(True),offers.legal_private)\n        moves &= ~forced_seats(state)[...,None] & ~state.done[:,None,None]\n        mask = jnp.concatenate((moves,mask[...,4:]),axis=-1)\n    if table.combat is None:\n",
     '    mask = legal_actions(state)\n    if table.combat is None:\n'),
    ('    return jnp.concatenate((mask[...,:4],mask[...,4:] & ~(trapped & ~forced)[...,None]),axis=-1)\n\n\ndef observed_action_mask(state,table):\n    """Gen 3 batch W10 (WIRE-RULINGS M08.R1): the PUBLIC request mask. Equal to action_mask except that a foe\'s Imprison\n    is hidden (sim/pokemon.ts:1046-1048: the singles active is the last active), so the opposing imprisoner\'s moves never\n    leak; returns (mask [B,2,9], maybe_disabled [B,2]). Without the restriction table it is action_mask with no flag."""\n    mask = action_mask(state,table)\n    restrictions = getattr(table,\'restrictions\',None)\n    if restrictions is None:\n        return mask,jnp.zeros(state.active.shape,jnp.bool_)\n    offers = request_law.move_offers(state,restrictions,usable=usable_moves(state))\n    moves = offers.observed.at[...,0].set(offers.observed[...,0] | ~jnp.any(offers.observed,axis=-1))\n    moves &= ~forced_seats(state)[...,None] & ~state.done[:,None,None]\n    return jnp.concatenate((moves,mask[...,4:]),axis=-1),offers.maybe_disabled & ~state.done[:,None]\n\n',
     '    return jnp.concatenate((mask[...,:4],mask[...,4:] & ~(trapped & ~forced)[...,None]),axis=-1)\n\n'),
    ("    struggle = ~jnp.any(usable_moves(state), axis=-1)\n    if table.restrictions is not None:\n        # Gen 3 batch W10 (WIRE-RULINGS M08.R1): the dispatched move follows the validator's PRIVATE legality, so a side\n        # whose every slot is removed by Taunt, Torment, a hidden Imprison or the derived Disable slots uses Struggle,\n        # whichever shown slot it chose (sim/side.ts:709-720; action_mask accepts every shown slot in that case).\n        struggle = request_law.move_offers(state,table.restrictions,usable=usable_moves(state)).forced_struggle\n    moves = state.moves[rows[:, None], sides, state.active, slot]\n",
     '    struggle = ~jnp.any(usable_moves(state), axis=-1)\n    moves = state.moves[rows[:, None], sides, state.active, slot]\n'),
    ("            else:work=_w09_update(work,table,_w09_pursuit,_device_public=_device_public)\n            if table.restrictions is not None:\n                # Gen 3 batch W10 (WIRE-RULINGS M08.R2, X21): Grudge at the intercept faint. The interception is not a\n                # runMove, so its Faint event fires in faint processing (runPursuitActivation's resolveFaints, sim/battle-\n                # actions.ts:62-69; Gen <= 4 sim/battle.ts:2611-2615), before the holder departs. The effect is the\n                # Pursuit Move (no futuremove) and the source's THEN-CURRENT lastMove is Pursuit (the intercept's own\n                # moveUsed, pursuit.intercept). Every source slot with that id goes to 0 PP, permanently. Destiny Bond and\n                # Grudge cannot both be held (each is removed at its holder's next move attempt), so the order between\n                # this hook and the bond below never matters.\n                _w10_grudge=restriction_rules.grudge_on_faint(table.restrictions,\n                    holder_volatile=_active(work.volatile,work,1-side),\n                    cause=jnp.where(fainted,restriction_rules.FAINT_PURSUIT_INTERCEPT,restriction_rules.FAINT_OTHER),\n                    source_hp=_active(work.hp,work,side),source_last_move=_active(work.last_move,work,side),\n                    source_moves=_active(work.moves,work,side),source_pp=_active(work.pp,work,side))\n                work=work._replace(pp=work.pp.at[rows,side,work.active[rows,side]].set(_w10_grudge.pp))\n                if _lifecycle_trace:_public_trace=status_callbacks.unknown(_public_trace,_w10_grudge.activated)\n            # Destiny Bond holds through a switch until switch-out (gen4 pursuit's onBeforeSwitchOut,\n",
     "            else:work=_w09_update(work,table,_w09_pursuit,_device_public=_device_public)\n            # Destiny Bond holds through a switch until switch-out (gen4 pursuit's onBeforeSwitchOut,\n"),
    ("            power_markers.clear_before_move(_active(work.volatile,work,side),attempted=eligible).volatile))\n        if table.restrictions is not None:\n            # Gen 3 batch W10 (WIRE-RULINGS M08.R4, X7.2 item 1): Grudge's onBeforeMove, priority 100, the first gate: it is\n            # removed at EVERY move attempt of its holder, a recharge turn included (restrictions.grudge_clear), before the\n            # recharge gate (11). runMove only: the Pursuit interception above runs no BeforeMove (X21).\n            work=work._replace(volatile=_set_active(work.volatile,work,side,\n                restriction_rules.grudge_clear(_active(work.volatile,work,side),attempt=eligible)))\n        # Fidelity M1: mustrecharge's onBeforeMove (data/conditions.ts, priority 11) runs before sleep (10),\n",
     "            power_markers.clear_before_move(_active(work.volatile,work,side),attempted=eligible).volatile))\n        # Fidelity M1: mustrecharge's onBeforeMove (data/conditions.ts, priority 11) runs before sleep (10),\n"),
    ("        _defrost=table.effects.defrost[move] if table.effects is not None else False\n        # Gen 3 batch W10 (WIRE-RULINGS M08.R4, X7.2; restrictions.before_move_block): Disable (priority 7) and a foe's\n        # Imprison (4) run after flinch (8) and before confusion (3); Taunt (0) after paralysis (1). `move` is the outer move\n        # after Encore's OverrideAction (a Sleep Talk call is not re-checked: useMove runs no BeforeMove). Disable compares\n        # the CANONICAL id with disable_move, never a slot. Nothing sits between flinch and Disable, so a Disable or Imprison\n        # failure enters mechanics.before_move as a flinch-position block: sleep, freeze and Truant above it still run,\n        # and confusion, attraction and paralysis below it do not tick or roll. Each block is a BeforeMove false, so it runs\n        # the existing MoveAborted cleanup (Destiny Bond above; the two-turn charge via charging.clear and W06's Bide via\n        # bide_before_move(can_act=) below) and reaches neither PP nor moveUsed: last_move keeps the previous identity.\n        _w10_block=None\n        _w10_flinched=(_active(work.volatile, work, side) & FLINCH) != 0\n        if table.restrictions is not None:\n            _w10_block=restriction_rules.before_move_block(table.restrictions,move,\n                taunt_counter=_active(work.taunt_counter,work,side),disable_move=_active(work.disable_move,work,side),\n                disable_counter=_active(work.disable_counter,work,side),foe_volatile=_active(work.volatile,work,foe),\n                foe_moves=_active(work.moves,work,foe),foe_alive=_active(work.hp,work,foe)>0)\n            _w10_flinched=_w10_flinched | (eligible & (_w10_block.disable | _w10_block.imprison))\n        before = m.before_move(_active(work.status, work, side), _active(work.status_counter, work, side),\n",
     '        _defrost=table.effects.defrost[move] if table.effects is not None else False\n        before = m.before_move(_active(work.status, work, side), _active(work.status_counter, work, side),\n'),
    ('            paralysis_roll=chance[:, 2], confusion_roll=chance[:, 3],\n            flinched=_w10_flinched,\n            sleep_usable=_sleep_eligible,early_bird=early_bird,loafing=loafing,defrost_move=_defrost,\n',
     '            paralysis_roll=chance[:, 2], confusion_roll=chance[:, 3],\n            flinched=(_active(work.volatile, work, side) & FLINCH) != 0,\n            sleep_usable=_sleep_eligible,early_bird=early_bird,loafing=loafing,defrost_move=_defrost,\n'),
    ('                & (_active(work.hp,work,foe)>0),attract_roll=effect_draws[rows,side,4])\n        if _w10_block is not None:\n            # Taunt (priority 0) fails a Status move that passed every earlier gate (paralysis included).\n            _w10_taunt=eligible & before.can_act & _w10_block.taunt\n            before=before._replace(can_act=before.can_act & ~_w10_taunt)\n            if _lifecycle_trace:\n                # No owning lifecycle receipt exists for the three cant lines: UNKNOWN there (fail closed).\n                _public_trace=status_callbacks.unknown(_public_trace,eligible & _w10_block.blocked)\n        if _lifecycle_trace and table.effects is not None:\n',
     '                & (_active(work.hp,work,foe)>0),attract_roll=effect_draws[rows,side,4])\n        if _lifecycle_trace and table.effects is not None:\n'),
    ('            jnp.where(acts & ~charge_locked & ~_w06_exempt & ~struggle[rows, side], jnp.maximum(0, old_pp - used_pp), old_pp)))\n        # moveUsed (sim/battle-actions.ts:348; the state.py last_move contract, Gen 3 batch W10): the OUTER move after the\n        # Encore OverrideAction and the BeforeMove / PP gates (`acts`), before any Sleep Talk selection below and before\n        # accuracy, Protect or immunity, so none of those can undo it. Struggle records its own id.\n        work=work._replace(last_move=_set_active(work.last_move,work,side,\n',
     '            jnp.where(acts & ~charge_locked & ~_w06_exempt & ~struggle[rows, side], jnp.maximum(0, old_pp - used_pp), old_pp)))\n        work=work._replace(last_move=_set_active(work.last_move,work,side,\n'),
    ("        den = table.type_den[typ, foe_types[:, 0]] * table.type_den[typ, foe_types[:, 1]]\n        _w11_negated=jnp.zeros_like(acts)\n        if table.markers is not None:\n            # Gen 3 batch W11 (WIRE-RULINGS M09a.R4, X2): foresight's onNegateImmunity (data/moves.ts:6117-6119, read by\n            # sim/pokemon.ts:2272-2275) removes a Ghost holder's immunity to Normal and Fighting; the Ghost pairing then\n            # counts as neutral (markers.effectiveness: the same products as above everywhere else). This is the ONE\n            # resolved effectiveness: `immune`, Wonder Guard, Counter, the damage and every observer below read it.\n            _w11_num,_w11_den=marker_rules.effectiveness(table.markers,table.type_num,table.type_den,typ,foe_types,\n                _active(work.volatile,work,foe))\n            _w11_negated=(num==0) & (_w11_num!=0)\n            num,den=_w11_num,_w11_den\n        immune = num == 0\n",
     '        den = table.type_den[typ, foe_types[:, 0]] * table.type_den[typ, foe_types[:, 1]]\n        immune = num == 0\n'),
    ("            & (effective_weather == climate.SAND) if table.weather is not None else jnp.zeros_like(acts))\n        _w11_sure,_self_always_hit=jnp.zeros_like(acts),always_hit   # always_hit BEFORE the foe-pair lock: Bide's self check\n        _w11_evasion,_self_evasion=defense_boosts[:, 6],attack_boosts[:, 6]\n        if table.markers is not None:\n            # Gen 3 batch W11 (WIRE-RULINGS M09a.R1, X6, X7.6-7, X11). Sure-hit BY PAIR: the acting user's own lockon,\n            # read from the whole-state leaves at (side, its party index), covers this hit only when its locked target is\n            # the party index the hit lands on (data/moves.ts:10421-10426); never a side flag. `targeted` is True: the\n            # one self-targeted move with a Gen 3 accuracy roll, using Bide, reads `_self_always_hit` below instead.\n            # - The Accuracy event (X7 position 7, after ModifyBoost and ModifyAccuracy): onSourceAccuracy returns true,\n            #   so the roll draws[s][6] is not read (OR-ed into always_hit below; the planners declare it, X20).\n            # - The Invulnerability bypass (X7 position 6): onSourceInvulnerability returns 0. JOIN POINT for W07: the\n            #   same `_w11_sure` is two_turn.invulnerable_miss(sure_hit=...), threaded by W07's semi-invulnerable lanes\n            #   (X6); this batch adds no invulnerability check and no semi_invulnerable value of its own.\n            # - Later accuracy checks (X11): W05's Triple Kick loop below (data/mods/gen3/scripts.ts:436-462) reads this\n            #   same pair value, never a recomputed side flag. JOIN POINT for W08 (a delayed impact's source pair,\n            #   markers.sure_hit_pair with the stored future_source).\n            _w11_sure=marker_rules.sure_hit_pair(work.volatile,work.lock_on_target,side,work.active[rows,side],\n                work.active[rows,foe],targeted=jnp.ones_like(acts))\n            # ModifyBoost (data/mods/gen3/scripts.ts:358-366): the hit target's own foresight reads its positive stage as 0.\n            _self_evasion=marker_rules.evasion_stage(_active(work.volatile,work,side),attack_boosts[:, 6])\n            _w11_evasion=marker_rules.evasion_stage(_active(work.volatile,work,foe),defense_boosts[:, 6])\n            always_hit=always_hit | _w11_sure\n            if _lifecycle_trace:\n                # No owning lifecycle receipt exists for a locked-on or foresight-adjusted accuracy yet (fail closed).\n                _public_trace=status_callbacks.unknown(_public_trace,acts & (_w11_sure | (_w11_evasion!=defense_boosts[:, 6])\n                    | _w11_negated))\n        hit = m.accuracy_hit(accuracy, attack_boosts[:, 5], _w11_evasion,\n            chance[:,6],always_hit=always_hit,hustle=hustle_accuracy,\n",
     '            & (effective_weather == climate.SAND) if table.weather is not None else jnp.zeros_like(acts))\n        hit = m.accuracy_hit(accuracy, attack_boosts[:, 5], defense_boosts[:, 6],\n            chance[:,6],always_hit=always_hit,hustle=hustle_accuracy,\n'),
    ('                jnp.any(own_types==table.move_targets.ghost_type,axis=1)) | _w06_release)\n            _w07_invulnerable=two_turn_rules.invulnerable_miss(table.two_turn,_w07_foe_charge,move,targeted=_w07_targeted,\n                sure_hit=_w11_sure)\n            # -miss with no accuracy roll has no owned public event here: fail closed on every such lane.\n',
     '                jnp.any(own_types==table.move_targets.ghost_type,axis=1)) | _w06_release)\n            _w07_invulnerable=two_turn_rules.invulnerable_miss(table.two_turn,_w07_foe_charge,move,targeted=_w07_targeted)\n            # -miss with no accuracy roll has no owned public event here: fail closed on every such lane.\n'),
    ("                chance[:,6],ordinary_hit=hit).hit\n            if table.markers is not None:\n                # Gen 3 batch W11 (X6, M09a.R1): the OHKO rows again through the ONE OHKO accuracy function with the\n                # pair's sure-hit (ohko.accuracy(sure_hit=...)): the Accuracy event's true replaces the roll, while a\n                # lower-level user still fails the level check before it (data/mods/gen3/scripts.ts:368-377, :384).\n                hit=ohko_rules.accuracy(table.ohko,move,_active(work.level,work,side),_active(work.level,work,foe),\n                    chance[:,6],ordinary_hit=hit,sure_hit=_w11_sure).hit\n            if table.two_turn is not None:\n                # Gen 3 batch W07 x W11 (X6): the RAW semi-invulnerable lanes skip the level gate and the 30 + level\n                # accuracy (data/mods/gen3/scripts.ts:369), reading the pair's sure_hit=_w11_sure (so a lower-level\n                # locked-on OHKO hits a Fly / Dig / Dive / Bounce target, while a non-locked-on one still misses via\n                # `_w07_invulnerable` below).\n                hit=jnp.where(_w07_semi,ohko_rules.accuracy(table.ohko,move,_active(work.level,work,side),\n                    _active(work.level,work,foe),chance[:,6],ordinary_hit=_w07_ordinary_hit,sure_hit=_w11_sure,\n                    semi_invulnerable=_w07_semi).hit,hit)\n",
     "                chance[:,6],ordinary_hit=hit).hit\n            if table.two_turn is not None:\n                # Gen 3 batch W07 (X6): the RAW semi-invulnerable lanes skip the level gate and the 30 + level accuracy\n                # (data/mods/gen3/scripts.ts:369): the same ohko.accuracy call with semi_invulnerable=_w07_semi on those\n                # lanes (the W02 call above is kept verbatim). Without Lock-On (sure_hit False, W11's keyword) such a lane\n                # already missed at the Invulnerability event; W11 adds sure_hit= to this call (its join point).\n                hit=jnp.where(_w07_semi,ohko_rules.accuracy(table.ohko,move,_active(work.level,work,side),\n                    _active(work.level,work,foe),chance[:,6],ordinary_hit=_w07_ordinary_hit,\n                    semi_invulnerable=_w07_semi).hit,hit)\n"),
    # Review of PR #2160: Bide's self-targeted accuracy check reads neither the foe-pair lock nor a raw evasion stage.
    ('            _w06_bide_hit=m.accuracy_hit(accuracy,attack_boosts[:,5],_self_evasion,chance[:,6],always_hit=_self_always_hit,\n',
     '            _w06_bide_hit=m.accuracy_hit(accuracy,attack_boosts[:,5],attack_boosts[:,6],chance[:,6],always_hit=always_hit,\n'),
    ("            if _lifecycle_trace:_public_trace=status_callbacks.unknown(_public_trace,_w06_bide_use)\n        if table.markers is not None:\n            # Gen 3 batch W11 (M09a.R2, X9): Minimize's x2 for a flags.minimize move into a minimized target is ONE factor of\n            # the final ModifyDamage stage (data/moves.ts:11940-11944; data/mods/gen3/scripts.ts:126-130), computed here by\n            # the one helper (minimize_final_pair -> markers.final_factor). JOIN POINT for W07: `_w11_final` is the\n            # (num, den) W07's single final_num / final_den keyword on mechanics.gen3_damage takes at refit (multiplied\n            # with W07's own Fly / Dig / Dive factor). Until then it is NOT applied (no second final-stage scaling) and a\n            # reached lane is refused by name, MINIMIZE_FINAL_PAIR_PENDING_W07: admission refuses the pool\n            # (ported/m09a.json) and the lifecycle writer marks the lane UNKNOWN (fail closed).\n            _w11_final_num,_w11_final_den,_w11_final_pending=minimize_final_pair(table.markers,move,\n                _active(work.volatile,work,foe))\n            _w11_final=(_w11_final_num,_w11_final_den)\n            if _lifecycle_trace:_public_trace=status_callbacks.unknown(_public_trace,acts & _w11_final_pending)\n        if _direct_hit_context is not None and _direct_hit_registered:\n",
     '            if _lifecycle_trace:_public_trace=status_callbacks.unknown(_public_trace,_w06_bide_use)\n        if _direct_hit_context is not None and _direct_hit_registered:\n'),
    ("                if _w05_h<=3:\n                    # Gen 3 batch W11 (X11): Lock-On / Mind Reader's sure hit is the SAME (holder, locked target) pair value\n                    # hit 1 read (_w11_sure; neither active can change inside the loop), so a covered later hit reads no\n                    # draw. Foresight is read from the target's volatile bit at this hit.\n                    _w05_run&=multihit_rules.later_hit_accuracy(table.multihit,move,_w05_h,accuracy,\n",
     "                if _w05_h<=3:\n                    # Lock-On / Mind Reader's sure hit (markers.sure_hit_pair) needs a lock_on_target leaf this base does\n                    # not carry, and no admitted move sets lockon: False here (W11 binds it). Foresight is read from the\n                    # target's volatile bit (no admitted move sets it at this base either).\n                    _w05_run&=multihit_rules.later_hit_accuracy(table.multihit,move,_w05_h,accuracy,\n"),
    ('                        foresight=(_active(work.volatile,work,foe) & jnp.uint32(_W05_FORESIGHT))!=0,\n                        sure_hit=_w11_sure,hustle=hustle_accuracy,compound_eyes=compound_eyes,sand_veil=sand_veil)\n                _w05_as=_active(work.stats,work,side);_w05_ds=_active(work.stats,work,foe)\n',
     '                        foresight=(_active(work.volatile,work,foe) & jnp.uint32(_W05_FORESIGHT))!=0,\n                        sure_hit=jnp.zeros_like(acts),hustle=hustle_accuracy,compound_eyes=compound_eyes,sand_veil=sand_veil)\n                _w05_as=_active(work.stats,work,side);_w05_ds=_active(work.stats,work,foe)\n'),
    ("                _w05_den=table.type_den[typ,_w05_types[:,0]]*table.type_den[typ,_w05_types[:,1]]\n                if table.markers is not None:\n                    # Gen 3 batch W11 (M09a.R4, X2): the same resolved effectiveness as hit 1, on this hit's types: an\n                    # identified Ghost takes every Normal / Fighting hit (`immune` below reads this product).\n                    _w05_num,_w05_den=marker_rules.effectiveness(table.markers,table.type_num,table.type_den,typ,\n                        _w05_types,_active(work.volatile,work,foe))\n                _w05_crit_roll,_w05_damage_roll=multihit_rules.hit_rolls(_w05_h,chance,_w05_effect,_w05_rows)\n",
     '                _w05_den=table.type_den[typ,_w05_types[:,0]]*table.type_den[typ,_w05_types[:,1]]\n                _w05_crit_roll,_w05_damage_roll=multihit_rules.hit_rolls(_w05_h,chance,_w05_effect,_w05_rows)\n'),
    ("                        | _w13.memento[move] | _w13_curse.ghost))\n            if table.restrictions is not None:\n                # Gen 3 batch W10 (WIRE-RULINGS M08; restrictions' lane functions). `move` is the post-Sleep-Talk move;\n                # `hit` already holds the accuracy roll and Protect (Taunt, Torment, Disable and Spite are protectable,\n                # data/mods/gen4/moves.ts:300,1279,1403,1438; Imprison and Grudge are self-targeted with accuracy true).\n                # All six have bypasssub, and Status moves ignore type immunity (data/mods/gen3/scripts.ts:329-331).\n                _w10=table.restrictions\n                _w10_kind=_w10.kind[move]\n                _w10_target=acts & hit & (_active(work.hp,work,foe)>0)\n                # Taunt: duration 2 on the target; an active Taunt fails it (no onRestart).\n                _w10_taunt_start=restriction_rules.taunt_start(hit=_w10_target & (_w10_kind==restriction_rules.TAUNT),\n                    counter=_active(work.taunt_counter,work,foe))\n                work=work._replace(taunt_counter=_set_active(work.taunt_counter,work,foe,_w10_taunt_start.value))\n                # Torment: bit 20 on the target; an active Torment fails it. It has no BeforeMove: it removes the target's\n                # lastMove from the NEXT request (request_law.move_offers), never a move already chosen this turn.\n                _w10_torment=restriction_rules.torment_start(_active(work.volatile,work,foe),\n                    hit=_w10_target & (_w10_kind==restriction_rules.TORMENT_MOVE))\n                work=work._replace(volatile=_set_active(work.volatile,work,foe,_w10_torment.value))\n                # Disable (restrictions.disable_start): no lastMove or a Struggle lastMove fails BEFORE the draw; an existing\n                # Disable rejects before the roll; otherwise the user's draws[s][7] is CONSUMED, and a missing slot or a\n                # first matching slot at 0 PP then fails Start. +1 when the target will not move again this turn: its move\n                # action is still in the real queue only when this actor moved first in an ordinary turn, the target\n                # neither switched nor was intercepted, and no faint has cancelled the queue (queue.willMove).\n                _w10_foe_context=~replacement | (state.pending_residual & (saved_actor==foe))\n                _w10_will=((order==0) & live & _w10_foe_context & ~moves_cancelled & ~switches[rows,foe]\n                    & ~pursuit_used[rows,foe] & ~displaced[rows,foe] & (_active(work.hp,work,foe)>0))\n                _w10_disable=restriction_rules.disable_start(_w10,chance[:,7],\n                    hit=_w10_target & (_w10_kind==restriction_rules.DISABLE),last_move=_active(work.last_move,work,foe),\n                    move_ids=_active(work.moves,work,foe),pp=_active(work.pp,work,foe),\n                    counter=_active(work.disable_counter,work,foe),disable_move=_active(work.disable_move,work,foe),\n                    will_move=_w10_will)\n                work=work._replace(disable_counter=_set_active(work.disable_counter,work,foe,_w10_disable.counter),\n                    disable_move=_set_active(work.disable_move,work,foe,_w10_disable.move),\n                    disabled=_set_active(work.disabled,work,foe,jnp.where(_w10_disable.succeeded[:,None],\n                        _w10_disable.disabled,_active(work.disabled,work,foe))))\n                # Spite: random(2,6) is rolled FIRST (the user's draws[s][7]) whenever onHit runs, then the target's\n                # lastMove's first slot loses up to 2+roll PP; the message reports the roll, not the clamped amount.\n                _w10_spite=restriction_rules.spite(_w10,chance[:,7],hit=_w10_target & (_w10_kind==restriction_rules.SPITE),\n                    last_move=_active(work.last_move,work,foe),move_ids=_active(work.moves,work,foe),\n                    pp=_active(work.pp,work,foe))\n                work=work._replace(pp=_set_active(work.pp,work,foe,_w10_spite.pp))\n                # Imprison: bit 21 on the user; fails when already set or no living foe knows a move the user knows.\n                _w10_imprison=restriction_rules.imprison_start(_w10,_active(work.volatile,work,side),\n                    acts=acts & (_w10_kind==restriction_rules.IMPRISON_MOVE),user_moves=_active(work.moves,work,side),\n                    foe_moves=_active(work.moves,work,foe),foe_alive=_active(work.hp,work,foe)>0)\n                work=work._replace(volatile=_set_active(work.volatile,work,side,_w10_imprison.value))\n                # Grudge: bit 22 on the user (its own BeforeMove cleared any earlier one at priority 100).\n                _w10_grudge_set=restriction_rules.grudge_start(_active(work.volatile,work,side),\n                    acts=acts & (_w10_kind==restriction_rules.GRUDGE_MOVE))\n                work=work._replace(volatile=_set_active(work.volatile,work,side,_w10_grudge_set.value))\n                if _device_public is not None:\n                    device_public.volatile(_device_public,work,foe,'taunt',_w10_taunt_start.started,_w10_taunt_start.started)\n                    device_public.volatile(_device_public,work,foe,'torment',_w10_torment.started,_w10_torment.started)\n                    device_public.volatile(_device_public,work,foe,'disable',_w10_disable.succeeded,_w10_disable.succeeded)\n                    device_public.volatile(_device_public,work,side,'imprison',_w10_imprison.started,_w10_imprison.started)\n                    device_public.volatile(_device_public,work,side,'grudge',_w10_grudge_set.started,_w10_grudge_set.started)\n                if _lifecycle_trace:\n                    # No owning lifecycle receipt exists for these lines yet: every executing member is UNKNOWN (fail closed).\n                    _public_trace=status_callbacks.unknown(_public_trace,acts & (_w10_kind!=restriction_rules.NONE))\n            if table.markers is not None:\n                # Gen 3 batch W11 (WIRE-RULINGS M09a): the five members' set sites, through markers' lane functions. `move`\n                # is the post-Sleep-Talk move; `hit` already holds the accuracy-100 roll (Lock-On, Mind Reader, Foresight,\n                # Odor Sleuth: data/mods/gen3/moves.ts:387-390, :399-402, :321-324, :462-465) and Protect (all four carry\n                # the protect flag); Status moves ignore type immunity (data/mods/gen3/scripts.ts:329-331).\n                _w11=table.markers\n                _w11_foe_alive=_active(work.hp,work,foe)>0\n                # Lock-On / Mind Reader on the USER (data/moves.ts:10401-10432, :11905-11926): no bypasssub, so a Substitute\n                # fails them (data/mods/gen4/moves.ts:1309-1318); a user already holding lockon fails and keeps its lock.\n                # The locked target is the foe's PARTY index (lock_on_target), counter 2 (LOCK_ON_DURATION).\n                _w11_lock=marker_rules.set_lock_on(_w11,move,_active(work.volatile,work,side),\n                    _active(work.lock_on_counter,work,side),_active(work.lock_on_target,work,side),work.active[rows,foe],\n                    eligible=acts & hit & _w11_foe_alive\n                        & ((_active(work.substitute_hp,work,foe)==0) | effects.bypass_sub[move]))\n                work=work._replace(volatile=_set_active(work.volatile,work,side,_w11_lock.volatile),\n                    lock_on_counter=_set_active(work.lock_on_counter,work,side,_w11_lock.counter),\n                    lock_on_target=_set_active(work.lock_on_target,work,side,_w11_lock.target))\n                # Foresight / Odor Sleuth on the TARGET (data/moves.ts:6098-6130, :13000-13018): bypasssub; an existing\n                # foresight fails unchanged (no onRestart).\n                _w11_sight=marker_rules.set_foresight(_w11,move,_active(work.volatile,work,foe),\n                    eligible=acts & hit & _w11_foe_alive)\n                work=work._replace(volatile=_set_active(work.volatile,work,foe,_w11_sight.volatile))\n                # Minimize on the USER (data/moves.ts:11927-11954; evasion +1, data/mods/gen4/moves.ts:906-911): target self,\n                # accuracy true, no protect flag; the boost (capped at +6) then the volatile (onRestart null). In Gen 3 the\n                # volatile makes nothing sure-hit (onAccuracy deleted, data/mods/gen5/moves.ts:563-570).\n                _w11_min=marker_rules.set_minimize(_w11,move,_active(work.volatile,work,side),\n                    _active(work.boosts,work,side),eligible=acts)\n                work=work._replace(volatile=_set_active(work.volatile,work,side,_w11_min.volatile),\n                    boosts=_set_active(work.boosts,work,side,_w11_min.boosts))\n                if _device_public is not None:\n                    # Minimize's evasion stage is public (-boost); the volatile bags are B2's (src/pokezero/showdown.py\n                    # TRACKED_VOLATILES) and are written only where the lifecycle receipt exists (none yet).\n                    device_public.observe(_device_public,work,_w11_min.boosted)\n                if _lifecycle_trace:\n                    # No owning lifecycle receipt exists for these lines yet: every executing member is UNKNOWN (fail closed).\n                    _public_trace=status_callbacks.unknown(_public_trace,acts & (_w11.lock_on[move] | _w11.foresight[move]\n                        | _w11.minimize[move]))\n            if effects.confuse is not None and table.secondary is not None:\n",
     '                        | _w13.memento[move] | _w13_curse.ghost))\n            if effects.confuse is not None and table.secondary is not None:\n'),
    ("            if _lifecycle_trace:_public_trace=status_callbacks.unknown(_public_trace,_w14_cleared.ended)\n        if table.restrictions is not None:\n            # Gen 3 batch W10 (WIRE-RULINGS M08.R2, X7 position 15): Grudge's onFaint in runMove's Gen <= 4 Faint loop\n            # (sim/battle-actions.ts:404-410). The holder (the foe) fainted from this actor's move (every foe HP loss in the\n            # actor's action is its move's, as for Destiny Bond below): effect = that Move, no futuremove. The source must\n            # still have HP after its own recoil (`hp`, data/moves.ts:7905: an Explosion user or a recoil KO does not\n            # trigger) and the source's THEN-CURRENT lastMove decides (the caller for a Sleep Talk call). The PP loss is\n            # final: nothing later restores it, so a source that later faints keeps it. Residual, future, self and\n            # other faints never reach this hook (the cause is FAINT_OTHER here). A W05 multi-hit move reaches it once,\n            # after its whole hit loop, whichever hit fainted the holder.\n            _w10_cause=jnp.where(acts & (_bond_foe_hp>0) & (_active(work.hp,work,foe)==0),\n                restriction_rules.FAINT_DIRECT_MOVE,restriction_rules.FAINT_OTHER)\n            _w10_grudge=restriction_rules.grudge_on_faint(table.restrictions,holder_volatile=_active(work.volatile,work,foe),\n                cause=_w10_cause,source_hp=_active(work.hp,work,side),source_last_move=_active(work.last_move,work,side),\n                source_moves=_active(work.moves,work,side),source_pp=_active(work.pp,work,side))\n            work=work._replace(pp=_set_active(work.pp,work,side,_w10_grudge.pp))\n            if _lifecycle_trace:_public_trace=status_callbacks.unknown(_public_trace,_w10_grudge.activated)\n        # Destiny Bond onFaint: the bonded foe fainted from this actor's move (every foe HP loss in\n",
     "            if _lifecycle_trace:_public_trace=status_callbacks.unknown(_public_trace,_w14_cleared.ended)\n        # Destiny Bond onFaint: the bonded foe fainted from this actor's move (every foe HP loss in\n"),
    ("    # (20 events), each pair tied by its own residual_ties column; the multiplier 64 still exceeds the span 2*19+1-2 = 37.\n    # Gen 3 batch W10 (M08.R5): Taunt (subOrder 15) joins as events 22-23 (24 events), its pair tied by column 4.\n    _all_positions = _lifecycle_trace and table.entry is None   # R2: lifecycle mode without Speed Boost's accounting call\n",
     "    # (20 events), each pair tied by its own residual_ties column; the multiplier 64 still exceeds the span 2*19+1-2 = 37.\n    _all_positions = _lifecycle_trace and table.entry is None   # R2: lifecycle mode without Speed Boost's accounting call\n"),
    ('        # (order 10, subOrder 11), on residual_ties column 3 (UPROAR_RESIDUAL_TIE_COLUMN); no fresh stream.\n        residual_tie_draws[:,UPROAR_RESIDUAL_TIE_COLUMN,None] ^ sides,\n        # Gen 3 batch W10 (X12): events 22-23, Taunt (10/15), on the frozen residual_ties column 4 (RESIDUAL_TIE_COLUMN).\n        residual_tie_draws[:,4,None] ^ sides),axis=1)\n    event_keys = residual_order.event_key(end_speed[:,event_sides],event_suborder[None,:],tie)\n',
     '        # (order 10, subOrder 11), on residual_ties column 3 (UPROAR_RESIDUAL_TIE_COLUMN); no fresh stream.\n        residual_tie_draws[:,UPROAR_RESIDUAL_TIE_COLUMN,None] ^ sides),axis=1)\n    event_keys = residual_order.event_key(end_speed[:,event_sides],event_suborder[None,:],tie)\n'),
    ("        uproar_event = residual_order.is_kind(event,'uproar')\n        taunt_event = residual_order.is_kind(event,'taunt')   # Gen 3 batch W10\n        battle_continues = jnp.all(jnp.any(work.hp > 0, axis=2), axis=1)\n",
     "        uproar_event = residual_order.is_kind(event,'uproar')\n        battle_continues = jnp.all(jnp.any(work.hp > 0, axis=2), axis=1)\n"),
    ("        # Since Gen 3 batch W13, position 0 always holds an Ingrain event (its subOrder 1 is the lowest) and\n        # POSITIONS['ability'] is 1, 2, 3, 13 (12 before W10's Taunt pair; 11 before W06), so lifecycle mode also emits\n        # this gate at position 0. There ability_event is all false: Speed Boost's accounting call only performs that OR,\n        # before any position-0 reader of the tape refusal (Encore's kernel-risk branch below), and Shed Skin cures,\n        # boosts and reveals nothing (step_with_chance refuses a device observer in lifecycle mode). Without the entry\n        # table _all_positions keeps them all.\n        if (order in residual_order.POSITIONS['ability'] or _all_positions or (_lifecycle_trace and order == 0)):\n",
     "        # Since Gen 3 batch W13, position 0 always holds an Ingrain event (its subOrder 1 is the lowest) and\n        # POSITIONS['ability'] is 1, 2, 3, 12 (11 before W06), so lifecycle mode also emits this gate at position 0. There ability_event is\n        # all false: Speed Boost's accounting call only performs that OR, before any position-0 reader of the tape refusal\n        # (Encore's kernel-risk branch below), and Shed Skin cures, boosts and reveals nothing (step_with_chance refuses a\n        # device observer in lifecycle mode). Without the entry table _all_positions keeps them all.\n        if (order in residual_order.POSITIONS['ability'] or _all_positions or (_lifecycle_trace and order == 0)):\n"),
    ("                work=_lock_put(work,side,_w06_uproar)\n        if order in residual_order.POSITIONS['taunt']:   # W10: elsewhere no taunt event sorts here\n            # Gen 3 batch W10 (WIRE-RULINGS M08.R5): Taunt's residual, order 10 / subOrder 15 (data/mods/gen4/moves.ts:\n            # 1413-1414): the duration falls; at 0 it ends silently (gen3 :629-631). A fainted holder is skipped. Each\n            # tick touches only its holder, so the pair's order (residual_ties column 4) changes no state.\n            if table.restrictions is not None:\n                _w10_tauntee=eligible & taunt_event & (_active(work.hp,work,side)>0) & (_active(work.taunt_counter,work,side)>0)\n                _w10_tick=restriction_rules.taunt_tick(_active(work.taunt_counter,work,side),\n                    eligible=eligible & taunt_event & (_active(work.hp,work,side)>0))\n                work=work._replace(taunt_counter=_set_active(work.taunt_counter,work,side,_w10_tick.counter))\n                # The counter BEFORE the tick decides: the tick that ends the Taunt is UNKNOWN too (fail closed).\n                if _lifecycle_trace:_public_trace=status_callbacks.unknown(_public_trace,_w10_tauntee)\n        # R2: in lifecycle mode Encore runs at every position (its kernel-risk branch counts each visit).\n",
     '                work=_lock_put(work,side,_w06_uproar)\n        # R2: in lifecycle mode Encore runs at every position (its kernel-risk branch counts each visit).\n'),
    # W11 x W08: the stored source's Lock-On on the order-11 impact.
    ("            # order-11 impact at trySpreadMoveHit's Invulnerability event, unless the stored source is locked on (below).\n            # Foresight is read from the occupant's volatile bit, as the W05 loop reads it.\n            _w08_invulnerable=(two_turn_rules.semi_invulnerable(table.two_turn,_active(work.charge_move,work,side))\n                if table.two_turn is not None else jnp.zeros_like(_w08_live))\n            _w11_delayed_sure=jnp.zeros_like(_w08_live)\n            if table.markers is not None:\n                # Gen 3 batch W11 on W08 (WIRE-RULINGS M09a.R1, X11): the lock of the STORED source against the slot's\n                # CURRENT occupant bypasses Invulnerability and the accuracy roll (data/moves.ts:10420-10426). A source that\n                # left the field or whose faint has resolved holds no lock (clearVolatile), though its bit is only cleared\n                # at the end of this step. Lock-On itself expires in the unnumbered tail, after this order-11 impact.\n                _w11_delayed_sure=marker_rules.sure_hit_pair(work.volatile,work.lock_on_target,_w08_source_side,\n                    _w08_source_slot,work.active[rows,side],targeted=_w08_source_on_field)\n                _w08_invulnerable=_w08_invulnerable & ~_w11_delayed_sure\n",
     "            # order-11 impact at trySpreadMoveHit's Invulnerability event; no Lock-On bit until W11 (wave 7). Foresight\n            # is read from the occupant's volatile bit, as the W05 loop reads it.\n            _w08_invulnerable=(two_turn_rules.semi_invulnerable(table.two_turn,_active(work.charge_move,work,side))\n                if table.two_turn is not None else jnp.zeros_like(_w08_live))\n"),
    ('                compound_eyes=_w08_compound_eyes,sand_veil=_w08_sand_veil,sure_hit=_w11_delayed_sure)\n',
     '                compound_eyes=_w08_compound_eyes,sand_veil=_w08_sand_veil)\n'),
    ("            if _device_public is not None:device_public.observe(_device_public,work,_w06_tail_res.fatigue)\n    if table.restrictions is not None:\n        # Gen 3 batch W10 (WIRE-RULINGS M08.R5, X12): Disable has no residual order in Gen 3 (gen3 :210-211 deletes Gen 4's\n        # 10/13), so its duration falls in the unnumbered tail with mustrecharge's (Pokemon-condition subOrder 2). At 0 it\n        # ends (-end|X|Disable) and the recorded id clears. Each tick touches only its own holder and cannot end the battle,\n        # so the order inside the tail group changes no state: residual_ties column 5 stays unread (X12 closure's proof\n        # alternative). Only the living actives' volatiles are visited; departure and faint already zeroed the others.\n        _w10_alive=work.hp[rows[:,None],sides,work.active]>0\n        _w10_counter=work.disable_counter[rows[:,None],sides,work.active]\n        _w10_dtick=restriction_rules.disable_tick(_w10_counter,work.disable_move[rows[:,None],sides,work.active],\n            eligible=_recharge_tick[:,None] & _w10_alive)\n        work=work._replace(disable_counter=work.disable_counter.at[rows[:,None],sides,work.active].set(_w10_dtick.counter),\n            disable_move=work.disable_move.at[rows[:,None],sides,work.active].set(_w10_dtick.move))\n        if _lifecycle_trace:_public_trace=status_callbacks.unknown(_public_trace,jnp.any(_recharge_tick[:,None] & _w10_alive\n            & (_w10_counter>0),axis=1))\n    # Gen 3 batch W11 (WIRE-RULINGS M09a.R3, X12): lockon is a duration-only condition with no residual order (unnumbered\n    # tail, Pokemon subOrder 2; data/moves.ts:10417-10427, data/mods/gen4/moves.ts:763-768), so it ticks here with\n    # mustrecharge and Disable, on the same eligibility. At 0 it ends silently (bit and both leaves cleared:\n    # markers.residual_tick). Its tick touches only its own holder and prints nothing, so its place inside the tied tail\n    # changes no outcome or line (X12 closure: no tie draw). Set at duration 2, it covers the holder's next turn and\n    # expires at that residual.\n    _w11_tick=marker_rules.residual_tick(work.volatile,work.lock_on_counter,work.lock_on_target,eligible=_recharge_tick)\n    work=work._replace(volatile=_w11_tick.volatile,lock_on_counter=_w11_tick.counter,lock_on_target=_w11_tick.target)\n    work=linking.prune(work)\n",
     '            if _device_public is not None:device_public.observe(_device_public,work,_w06_tail_res.fatigue)\n    work=linking.prune(work)\n'),
    ('    work=work._replace(volatile=power_markers.clear_all(work.volatile,where=work.hp<=0))\n    if table.restrictions is not None:\n        # Gen 3 batch W10 (WIRE-RULINGS X8 faint union, M08.R4): the same clearVolatile ends torment, imprison and grudge\n        # (bits 20-22) and the taunt and disable volatiles (their three leaves). The derived disabled slots of a holder\n        # whose Disable was live are re-derived below (all False once disable_move is 0).\n        _w10_bits=restriction_rules.TORMENT|restriction_rules.IMPRISON|restriction_rules.GRUDGE\n        _w10_was=(state.disable_move>0) | (work.disable_move>0)\n        work=work._replace(volatile=jnp.where(work.hp>0,work.volatile,work.volatile & jnp.uint32(~_w10_bits&0xffffffff)),\n            **{name:jnp.where(work.hp>0,getattr(work,name),0) for name in ("taunt_counter","disable_counter","disable_move")})\n        # P11: the disabled slot mask is DERIVED. Re-derive it from the canonical disable_move wherever a Disable was or is\n        # live at this step (a Transform or a revert this step changed the slots: transform.py writes all-False, and the\n        # recorded id restores the mask on the new slots, including a Transform into a foe that knows the move again).\n        # A mon that never had a live Disable keeps its stored slots untouched.\n        work=work._replace(disabled=jnp.where(_w10_was[...,None],restriction_rules.disable_mask(table.restrictions,\n            work.moves,disable_move=work.disable_move,counter=work.disable_counter),work.disabled))\n    # Gen 3 batch W11 (X8 faint union, M09a.R3): and minimize, foresight and lockon (bits 10, 12, 13; markers.MARKER_BITS)\n    # with lockon\'s two leaves (counter 0, target -1), through markers.faint_clear.\n    _w11_volatile,_w11_counter,_w11_target=marker_rules.faint_clear(work.volatile,work.lock_on_counter,work.lock_on_target,\n        work.hp)\n    work=work._replace(volatile=_w11_volatile,lock_on_counter=_w11_counter,lock_on_target=_w11_target)\n    # Fidelity M1: and mustrecharge (design 2.4).\n',
     '    work=work._replace(volatile=power_markers.clear_all(work.volatile,where=work.hp<=0))\n    # Fidelity M1: and mustrecharge (design 2.4).\n'),
)
# Gen 3 batch W17 (M11d special damage + G1 party_order + W05 6th hit + W06 crash seam): undone FIRST; reaches BEFORE_W17_TRANSITION_SHA256.
GEN3_W17_TRANSITION_DELTA = (
    ('from . import stockpile as stockpiling   # Gen 3 batch W16: Stockpile, Spit Up, Swallow (M09d module, frozen)\nfrom . import special_damage   # Gen 3 batch W17: Low Kick, Fury Cutter, Beat Up, High Jump Kick, Jump Kick (M11d)\nfrom . import party_order      # Gen 3 batch W17: the one current party order (gate G1)\nfrom .markers import FORESIGHT as _W05_FORESIGHT\n',
     'from . import stockpile as stockpiling   # Gen 3 batch W16: Stockpile, Spit Up, Swallow (M09d module, frozen)\nfrom .markers import FORESIGHT as _W05_FORESIGHT\n'),
    ("    restrictions: restriction_rules.RestrictionTable | None = None\n    # Gen 3 batch W11 (WIRE-RULINGS M09a): the markers module's name-keyed rows, appended after W10's field (index 50).\n    # None keeps every old trajectory (no lockon / foresight / minimize read or written).\n    markers: marker_rules.MarkerTable | None = None\n    # Gen 3 batch W17 (WIRE-RULINGS M11d): the five special-damage rows and their species columns (index 51). None runs none of them.\n    special_damage: special_damage.SpecialDamageTable | None = None\n\n",
     "    restrictions: restriction_rules.RestrictionTable | None = None\n    # Gen 3 batch W11 (WIRE-RULINGS M09a): the markers module's name-keyed rows, appended last (index 50). None keeps\n    # every old trajectory (no lockon / foresight / minimize read or written).\n    markers: marker_rules.MarkerTable | None = None\n\n"),
    ('        two_turn=_w07_two_turn,move_targets=_w07_targets,\n        restrictions=restriction_rules.from_metadata(metadata),markers=marker_rules.from_metadata(metadata),\n        special_damage=special_damage.wire_from_metadata(metadata))\n\n',
     '        two_turn=_w07_two_turn,move_targets=_w07_targets,\n        restrictions=restriction_rules.from_metadata(metadata),markers=marker_rules.from_metadata(metadata))\n\n'),
    ('\ndef _reachable_moves(state,table,flag,actions,requested,replacement):\n    """[B,2] bool: a move with `flag` [M] can execute for that seat in this step. Decided before any work or draw.\n\n    A seat acts with its requested move slot, or, on a resumed suspended turn, with its saved one (queued_actor,\n    queued_actions). From there: a charge or M03 lock (get_locked_move), an Encore already in force or landed first by\n    the foe this turn (its last move), and every slot a Sleep Talk may call, whatever the pick would be. A Struggle or a\n    recharge turn runs no such move. W25\'s callers must extend this function (Assist\'s candidates lie outside the user\'s\n    own moves)."""\n    rows=jnp.arange(state.hp.shape[0])[:,None];sides=jnp.arange(2)[None,:];active=state.active\n    resumed=state.pending_residual[:,None] & (state.queued_actor[:,None]==sides)\n    acting=resumed | (~replacement[:,None] & requested & (actions<4))\n    own=state.moves[rows,sides,active]\n    slot=jnp.clip(jnp.where(resumed,state.queued_actions,actions),0,3)\n    lock_choice=get_locked_move(state)\n    chosen=jnp.where(lock_choice.held & (lock_choice.move>0),lock_choice.move,own[rows,sides,slot])\n    acting&=~request_law.dispatches_struggle(state,table.restrictions,usable=usable_moves(state)) & ~(lock_choice.held & (lock_choice.move==0))\n\n    def executes(candidate,wanted):\n        found=wanted[candidate]\n        if table.sleep_talk is not None:\n            called=jnp.any(table.sleep_talk.callable[own] & wanted[own],axis=-1)\n            found|=table.sleep_talk.move[candidate] & called\n        return found\n    reach=executes(chosen,flag)\n    if table.encore is not None:\n        index=state.last_action_index\n        last=own[rows,sides,jnp.clip(index,0,3)]\n        recorded=(state.last_action_kind==2) & (index>=0) & (index<4)\n        foe_encore=(acting & executes(chosen,table.encore.move))[:,::-1]\n        locked=recorded & ((state.encore_counter[rows,sides,active]>0) | (foe_encore & table.encore.allowed_last[last]))\n        reach|=locked & executes(last,flag)\n    return acting & reach\n\n\ndef _w17_refused(state,table,actions,requested,replacement):\n    """[B] bool: the step must not run (Gen 3 batch W17; gate G1 ruling 3C). A reachable Beat Up whose side has no valid\n    party order, or a reachable Low Kick / Beat Up without simulator species data. The caller adds it to\n    `invalid_actions`, so the whole row is returned unchanged."""\n    rules=table.special_damage\n    if rules is None:return jnp.zeros(state.hp.shape[0],jnp.bool_)\n    order_reader=_reachable_moves(state,table,rules.beat_up,actions,requested,replacement)\n    species_reader=_reachable_moves(state,table,rules.low_kick|rules.beat_up,actions,requested,replacement)\n    return jnp.any((order_reader & ~party_order.state_valid(state))\n        | (species_reader & ~jnp.asarray(rules.species_ready,bool)),axis=1)\n\n\ndef step(state: BattleState, actions: jax.Array, table: MoveTable) -> StepResult:\n',
     '\ndef step(state: BattleState, actions: jax.Array, table: MoveTable) -> StepResult:\n'),
    ('    valid = jnp.take_along_axis(action_mask(state,table), jnp.clip(actions, 0, 8)[..., None], axis=2)[..., 0]\n    # Gen 3 batch W17 (gate G1): a reachable party-order reader on an invalid order freezes the row like an invalid action.\n    invalid = ~state.done & (jnp.any(requested & (~valid | (actions < 0) | (actions > 8)), axis=1) | _requests.refused\n        | _w17_refused(state,table,actions,requested,replacement))\n    live = ~state.done & ~invalid\n',
     '    valid = jnp.take_along_axis(action_mask(state,table), jnp.clip(actions, 0, 8)[..., None], axis=2)[..., 0]\n    invalid = ~state.done & (jnp.any(requested & (~valid | (actions < 0) | (actions > 8)), axis=1) | _requests.refused)\n    live = ~state.done & ~invalid\n'),
    ("            _lifecycle=_lifecycle_trace,_device_public=_device_public)\n        # Gen 3 batch W17 (gate G1): this installation (voluntary, replacement, Baton Pass or a resumed queued switch) swaps\n        # the incoming member's party position with position 0 (sim/battle-actions.ts:145, :151-153), once, in this order.\n        work = party_order.install_side(work,side,target[rows,side],eligible=do_switch)\n        work = work._replace(active=work.active.at[rows,side].set(jnp.where(do_switch,target[rows,side],old_active)),\n",
     '            _lifecycle=_lifecycle_trace,_device_public=_device_public)\n        work = work._replace(active=work.active.at[rows,side].set(jnp.where(do_switch,target[rows,side],old_active)),\n'),
    ("            if _lifecycle_trace:_public_trace=status_callbacks.unknown(_public_trace,acts & (power!=_w06_static_power))\n        # Gen 3 batch W17 (M11d). Low Kick's power reads the target's weight (a Transform's donor weight included) and Fury\n        # Cutter's reads the user's multiplier before this use (data/moves.ts:10453-10471, :6315-6322). Beat Up's\n        # onModifyMove (data/mods/gen3/moves.ts:31-56) freezes the hitters here, once, in current party order, and makes the\n        # move Special and '???': no STAB, type effectiveness, Wonder Guard, absorption or type item applies.\n        _w17=table.special_damage\n        _beat_up=jnp.zeros_like(acts);_beat_up_count=jnp.zeros_like(move)\n        if _w17 is not None:\n            if table.multihit is None or table.damage_moves is None:\n                raise ValueError('W17: MoveTable.special_damage requires multihit and damage_moves (Beat Up hit loop)')\n            power=special_damage.resolve_power(_w17,move,power,\n                target_weight=special_damage.target_weight_hg(_w17,_active(work.species,work,foe),\n                    work.transformed[rows,foe],work.transform_species[rows,foe]),\n                fury_cutter_multiplier=_active(work.fury_cutter_mult,work,side))\n            _beat_up=_w17.beat_up[move]\n            _party=party_order.members(work,side)\n            _hitters=special_damage.beat_up_hitters(jnp.where(_party.present,_party.index,-1),\n                work.hp[rows,side],work.status[rows,side])\n            _beat_up_count=jnp.where(_beat_up,_hitters.count,0)\n            _beat_up_attack,_beat_up_defense=special_damage.beat_up_stats(_w17,work.species[rows,side],_hitters,\n                _active(work.species,work,foe))\n            typ=jnp.where(_beat_up,0,typ)\n            physical=physical & ~_beat_up\n            # No owning public-tape event covers these moves' resolved power, hits or crash: UNKNOWN there (fail closed).\n            if _lifecycle_trace:_public_trace=status_callbacks.unknown(_public_trace,acts & (_beat_up\n                | _w17.low_kick[move] | _w17.fury_cutter[move] | _w17.crash[move]))\n        # Struggle's ??? (gen4 struggle onModifyMove) is resolved before the stat events: no type item matches it.\n",
     "            if _lifecycle_trace:_public_trace=status_callbacks.unknown(_public_trace,acts & (power!=_w06_static_power))\n        # Struggle's ??? (gen4 struggle onModifyMove) is resolved before the stat events: no type item matches it.\n"),
    ("            num,den=_w11_num,_w11_den\n        if _w17 is not None:\n            # Gen 3 batch W17 (M11d.R5): High Jump Kick and Jump Kick read target.runImmunity('Fighting') after Foresight's\n            # NegateImmunity (sim/pokemon.ts:2272-2275). With table.markers present, num is already Foresight-resolved; when\n            # markers is None (hand-built fixture), resolved_fighting_immunity applies the same rule for the two kicks.\n            _kick_immune=special_damage.resolved_fighting_immunity(num==0,\n                (_active(work.volatile,work,foe) & jnp.uint32(_W05_FORESIGHT))!=0)\n            _kick_num=(jnp.maximum(1,table.type_num[typ,foe_types[:,0]])*jnp.maximum(1,table.type_num[typ,foe_types[:,1]]))\n            num=jnp.where(_w17.crash[move] & (num==0) & ~_kick_immune,_kick_num,num)\n        immune = num == 0\n",
     '            num,den=_w11_num,_w11_den\n        immune = num == 0\n'),
    ('            critical=critical & ~_w06_release\n        # Gen 3 batch W17: a Beat Up without a hitter returns from getDamage before the crit roll.\n        critical=critical & ~(_beat_up & (_beat_up_count==0))\n        _w04_screen=False\n',
     '            critical=critical & ~_w06_release\n        _w04_screen=False\n'),
    ("            if _lifecycle_trace:_public_trace=status_callbacks.unknown(_public_trace,_w08_future)\n        if _w17 is not None:\n            # Gen 3 batch W17. Beat Up hit 1: the first hitter's species base Atk against the target's species base Def; the\n            # stat events replace the whole stat, so stages, items and abilities do not apply. No hitter: no damage.\n            damage=jnp.where(_beat_up,jnp.where(_beat_up_count>0,special_damage.beat_up_hit_damage(\n                level=_active(work.level,work,side),attack=_beat_up_attack[:,0],defense=_beat_up_defense,\n                critical=critical,roll=85+chance[:,5],phase1_num=phase1_num,phase1_den=phase1_den,screen=_w04_screen),0),damage)\n            # The kicks' onMoveFail calls getDamage(source, target, move) itself (data/mods/gen3/moves.ts:357-382). A failed\n            # kick rolled no hit damage, so it reads the same crit and damage draws; TryHit blocks (Wonder Guard) and the\n            # accuracy result do not enter it.\n            _crash_full=m.gen3_damage(level=_active(work.level,work,side),power=power,\n                attack=attack_stats[:,1],defense=defense_stats[:,2],\n                attack_stage=attack_boosts[:,0],defense_stage=defense_boosts[:,1],\n                physical=True,critical=critical,hustle=hustle,\n                attack_num=attack_num,attack_den=attack_den,defense_num=defense_num,defense_den=defense_den,\n                weather_num=weather_num,weather_den=weather_den,phase1_num=phase1_num,phase1_den=phase1_den,\n                stab=jnp.any(own_types==typ[:,None],axis=1) & (typ!=0),typeless=typ==0,\n                burned=_active(work.status,work,side)==m.BRN,guts=guts,\n                effectiveness_num=_kick_num,effectiveness_den=den,roll=85+chance[:,5],screen=_w04_screen)\n        if table.damage_moves is not None:\n",
     '            if _lifecycle_trace:_public_trace=status_callbacks.unknown(_public_trace,_w08_future)\n        if table.damage_moves is not None:\n'),
    ("            hit &= ~absorbed.blocked\n        # Gen 3 batch W17: with no eligible hitter Beat Up's getDamage returns null, so its moveHit fails after accuracy and\n        # TryHit (data/mods/gen3/scripts.ts:415, :477-479): no damage, Substitute damage, Hit event or later roll.\n        hit &= ~(_beat_up & (_beat_up_count==0))\n        if table.side_conditions is not None:\n",
     '            hit &= ~absorbed.blocked\n        if table.side_conditions is not None:\n'),
    ("        if table.multihit is not None and table.damage_moves is not None:\n            # Gen 3 batch W17: Beat Up runs the same loop; its count is its frozen hitters, never the count draw.\n            _w05_move=(table.multihit.hits[move]!=0) | table.multihit.contact_per_hit[move] | _beat_up\n        if _w17 is not None:\n            # Gen 3 batch W17 (M11d.R3): Fury Cutter's volatile. getDamage ran (a Substitute hit included): it starts at 1.\n            # onHit ran (not on a Substitute hit; a KO still runs it): it doubles, up to 16, and lasts 2 again.\n            _fury_ran=acts & hit & ~immune\n            _fury=special_damage.fury_cutter_use(_w17,move,_active(work.fury_cutter_mult,work,side),\n                _active(work.fury_cutter_turns,work,side),damage_calculated=_fury_ran,on_hit=_fury_ran & ~hits_sub)\n            work=work._replace(fury_cutter_mult=_set_active(work.fury_cutter_mult,work,side,_fury.multiplier),\n                fury_cutter_turns=_set_active(work.fury_cutter_turns,work,side,_fury.turns))\n            # High Jump Kick / Jump Kick (M11d.R5, R6): a kick that reached tryMoveHit and did not land (a miss, Protect or\n            # Wonder Guard) damages its user, unless the target is immune to Fighting. The cap is half the TARGET's max HP.\n            _crash_hp=_active(work.hp,work,side)\n            _w17_crash=special_damage.crash_event(_crash_hp,\n                special_damage.crash_damage(_crash_full,_active(work.max_hp,work,foe)),\n                applies=special_damage.crash_applies(_w17,move,reached_try_move_hit=acts & (hp>0),landed=hit & ~immune,\n                    resolved_fighting_immune=_kick_immune))\n            # Gen 3 batch W06 + W17 (WIRE-RULINGS M03.R7, R9; X25): wire W06's Bide crash seam with this CrashEvent.\n            # Its `applies` (a 0-HP crash included), not a positive HP loss, is the Damage event a Bide accumulator sees.\n            # Focus Band's crash roll is W21's: ported/m11d.json refuses Focus Band with kicks until then.\n            work=_lock_kick_crash(work,side,table,_w17_crash,focus_band=jnp.zeros_like(_w17_crash.applies),user_hp=_crash_hp)\n            _crash_new=jnp.where(_w17_crash.applies,jnp.maximum(0,_crash_hp-_w17_crash.amount),_crash_hp)\n            work=work._replace(hp=_set_active(work.hp,work,side,_crash_new))\n            if _device_public is not None:\n                device_public.hp_line(_device_public,work,side,_w17_crash.applies,source_class=device_public.HP_ACTION)\n        if table.damage_moves is not None:\n",
     '        if table.multihit is not None and table.damage_moves is not None:\n            _w05_move=(table.multihit.hits[move]!=0) | table.multihit.contact_per_hit[move]\n        if table.damage_moves is not None:\n'),
    ('                default=table.damage_moves.hits[move])\n            _w05_count=jnp.where(_beat_up,_beat_up_count,_w05_count)\n            _w05_total_damage=jnp.where(_w05_ran & ~hits_sub,dealt,0)\n',
     '                default=table.damage_moves.hits[move])\n            _w05_total_damage=jnp.where(_w05_ran & ~hits_sub,dealt,0)\n'),
    ("                        work=_nightmare_sync(_nightmare_before,work,_device_public=_device_public)\n                    if h<=multihit_rules.MAX_HITS:   # W17: hit 6 is Beat Up's only; it is no contact move and has no column\n                        _ce=multihit_rules.contact_event(table.multihit,move,h,ran,dealt_h,sub_h,phazing_draws[rows,side],\n                            _w05_effect,_w05_rows)\n                        _nightmare_before=work   # Gen 3 batch W05 (Q5 site b): a per-hit contact status, an Effect Spore sleep included\n                        work=secondaries.apply_contact(work,side,move,_ce.roll,table.secondary,eligible=_ce.eligible,\n                            item_table=table.items,_device_public=_device_public,sleep_roll=_ce.sleep_roll,\n                            infatuation_table=table.infatuation)\n                        work=_nightmare_sync(_nightmare_before,work,_device_public=_device_public)\n                    work=secondaries.apply_color_change(work,side,typ,table.secondary,\n",
     '                        work=_nightmare_sync(_nightmare_before,work,_device_public=_device_public)\n                    _ce=multihit_rules.contact_event(table.multihit,move,h,ran,dealt_h,sub_h,phazing_draws[rows,side],\n                        _w05_effect,_w05_rows)\n                    _nightmare_before=work   # Gen 3 batch W05 (Q5 site b): a per-hit contact status, an Effect Spore sleep included\n                    work=secondaries.apply_contact(work,side,move,_ce.roll,table.secondary,eligible=_ce.eligible,\n                        item_table=table.items,_device_public=_device_public,sleep_roll=_ce.sleep_roll,\n                        infatuation_table=table.infatuation)\n                    work=_nightmare_sync(_nightmare_before,work,_device_public=_device_public)\n                    work=secondaries.apply_color_change(work,side,typ,table.secondary,\n'),
    ('            _w05_running=_w05_ran\n            # Gen 3 batch W17: a table with Beat Up runs a sixth iteration, on Beat Up lanes only (every W05 count is <= 5).\n            _w05_last=multihit_rules.MAX_HITS if _w17 is None else multihit_rules.MAX_ROLL_HIT\n            for _w05_h in range(2,_w05_last+1):\n                _w05_run=multihit_rules.next_hit(_w05_h,_w05_count,_w05_running,target_hp=_active(work.hp,work,foe),\n                    user_hp=_active(work.hp,work,side),user_asleep=_active(work.status,work,side)==m.SLP,\n                    sleep_usable=sleep_usable,last=_w05_last)\n                if _w05_h>multihit_rules.MAX_HITS:_w05_run&=_beat_up\n                if _w05_h<=3:\n',
     '            _w05_running=_w05_ran\n            for _w05_h in range(2,multihit_rules.MAX_HITS+1):\n                _w05_run=multihit_rules.next_hit(_w05_h,_w05_count,_w05_running,target_hp=_active(work.hp,work,foe),\n                    user_hp=_active(work.hp,work,side),user_asleep=_active(work.status,work,side)==m.SLP,\n                    sleep_usable=sleep_usable)\n                if _w05_h<=3:\n'),
    ("                    roll=85+_w05_damage_roll,screen=_w04_screen)\n                if _w17 is not None:\n                    # Gen 3 batch W17: hit h is the h-th frozen hitter's own getDamage, with this hit's crit and damage rolls.\n                    _w05_damage=jnp.where(_beat_up,special_damage.beat_up_hit_damage(level=_active(work.level,work,side),\n                        attack=_beat_up_attack[:,_w05_h-1],defense=_beat_up_defense,critical=_w05_crit,\n                        roll=85+_w05_damage_roll,phase1_num=phase1_num,phase1_den=phase1_den,screen=_w04_screen),_w05_damage)\n                _w05_hp=_active(work.hp,work,foe);_w05_sub=_active(work.substitute_hp,work,foe)\n",
     '                    roll=85+_w05_damage_roll,screen=_w04_screen)\n                _w05_hp=_active(work.hp,work,foe);_w05_sub=_active(work.substitute_hp,work,foe)\n'),
    ("    work=work._replace(volatile=_w11_tick.volatile,lock_on_counter=_w11_tick.counter,lock_on_target=_w11_tick.target)\n    if table.special_damage is not None:\n        # Gen 3 batch W17 (M11d.R3): Fury Cutter's duration, the same way (no residual handler): at 0 the volatile ends.\n        _fury=special_damage.fury_cutter_residual(work.fury_cutter_mult,work.fury_cutter_turns,\n            eligible=_recharge_tick[:,None,None] & (work.hp>0))\n        work=work._replace(fury_cutter_mult=_fury.multiplier,fury_cutter_turns=_fury.turns)\n    work=linking.prune(work)\n",
     '    work=work._replace(volatile=_w11_tick.volatile,lock_on_counter=_w11_tick.counter,lock_on_target=_w11_tick.target)\n    work=linking.prune(work)\n'),
    ("    work=_lock_stamp_ends(work)\n    # Gen 3 batch W17: and furycutter. The party order does not change at a faint, only at the next installation.\n    _fury=special_damage.fury_cutter_clear(work.fury_cutter_mult,work.fury_cutter_turns,eligible=work.hp<=0)\n    work=work._replace(fury_cutter_mult=_fury.multiplier,fury_cutter_turns=_fury.turns)\n    # Fidelity M2: and perishsong, yawn and partiallytrapped (design 2.4). A trapper's faint leaves its target's trap\n",
     "    work=_lock_stamp_ends(work)\n    # Fidelity M2: and perishsong, yawn and partiallytrapped (design 2.4). A trapper's faint leaves its target's trap\n"),
)
GEN3_TRANSITION_DELTA = GEN3_W17_TRANSITION_DELTA + GEN3_WAVE7_TRANSITION_DELTA + GEN3_WAVE6_TRANSITION_DELTA + GEN3_WAVE5_TRANSITION_DELTA + GEN3_WAVE4_TRANSITION_DELTA + GEN3_W3_TRANSITION_DELTA + GEN3_BEFORE_WAVE3_TRANSITION_DELTA

# Mutants of the anchor amendment's declared statement (good text occurring once in the current transition.py, bad
# replacement): the clause dropped, not lifecycle-gated, at the wrong position, or conditioned on more than the mode.
GEN3_INT1_ANCHOR_MUTANTS = {
    'anchor clause removed': ('or _all_positions or (_lifecycle_trace and order == 0)):', 'or _all_positions):'),
    'anchor emitted outside lifecycle mode': ('(_lifecycle_trace and order == 0)', '(order == 0)'),
    'anchor at position 1': ('(_lifecycle_trace and order == 0)', '(_lifecycle_trace and order == 1)'),
    'anchor conditioned on the Speed Boost table': (
        '(_lifecycle_trace and order == 0)', '(_lifecycle_trace and order == 0 and table.entry.speed_boost is not None)'),
}

# Mutants of the declared Gen 3 statements: each edit inside a declared statement must break the declaration.
GEN3_MUTANTS = {
    'W01 Soundproof gate dropped': ('            hit &= ~_sound_blocked\n', ''),
    'W01 Roar reveal ignores accuracy and Protect': ('acts & hit & (hp>0) & table.phazing.move[move]', 'acts & (hp>0) & table.phazing.move[move]'),
    'W01 Limber revealed on a Ghost again': (' & ~_glare_type_immune)', ')'),
    'W01 Glare immunity back to Ground only': ('jnp.any(target_types == effects.immune_type[move][:,None],axis=1)',
                                               'effects.thunderwave[move] & jnp.any(target_types == effects.ground_type,axis=1)'),
    'W02 Sturdy gate dropped': ('            hit &= ~_sturdy_blocked\n', ''),
    'W02 OHKO damage dropped': ('            damage=ohko_rules.damage(', '            damage=(lambda *a,**k:a[3])('),
    'W03 Endeavor Try dropped': ('            hit &= ~_endeavor_try.failed\n', ''),
    'W03 False Swipe cap dropped': ('            capacity=formula_rules.false_swipe_capacity(table.formula_moves,move,capacity,hp,hits_sub)\n', ''),
    'W03 fixed-damage crit kept': ('            critical=critical & ~_w03_fixed\n', ''),
    'W04 first-hit screen dropped': (', roll=85 + chance[:, 5], screen=_w04_screen)', ', roll=85 + chance[:, 5])'),
    'W04 Brick Break removal dropped': ('            work=side_rules.to_state(work,_w04_break.counters)\n', ''),
    'W04 Brick Break shatters on an immunity': ('                eligible=acts & hit & ~immune)\n', '                eligible=acts & hit)\n'),
    'W04 Safeguard status gate dropped': ('                apply_status &= ~_w04_guard.blocked\n', ''),
    'W04 Mist gate dropped': ('                _drop_applied=jnp.where(_drop_lands[:,None],_w04_mist.boosts,_drop_applied)\n', ''),
    'W04 side residual dropped': ('        work=side_rules.to_state(work,_w04_tick.counters)\n', ''),
    'W03b Substitute truncate dropped': ('                _w03b_psywave_hit.numerator//formula_rules.PSYWAVE_DENOMINATOR),damage)\n',
                                         '                _w03b_psywave_hit.hp_damage),damage)\n'),
    'W03b Psywave crit kept': ('            critical=critical & ~_w03b_psywave\n', ''),
    'W03b Psywave immunity ignored': ('jnp.where(_w03b_psywave,jnp.where(immune,0,_w03b_psywave_hit.hp_damage),damage)',
                                      'jnp.where(_w03b_psywave,_w03b_psywave_hit.hp_damage,damage)'),
    'W03b saved copy dropped': ('jnp.where(resuming[:,None],state.random_power_draws,random_power_draws)', 'random_power_draws'),
    'W03b target level read': ('psywave_exact(_active(work.level,work,side),', 'psywave_exact(_active(work.level,work,foe),'),
}

# Mutants of the W13 merge's declared statements (good text occurring once in the current transition.py, bad replacement):
# saved-tie restoration, save / clear, residual consumption and the volatile lifecycle. Each lies inside a
# GEN3_W13_TRANSITION_DELTA region and outside every GEN3_W15_TRANSITION_DELTA region.
GEN3_W13_MUTANTS = {
    'W13 saved ties not replayed on a resumed turn': (
        'jnp.where(resuming[:,None],state.residual_tie_draws,residual_tie_draws)', 'residual_tie_draws'),
    'W13 ties not saved while suspended': (
        'residual_tie_draws=jnp.where(defer_residual[:,None],residual_tie_draws,0))',
        'residual_tie_draws=jnp.zeros_like(residual_tie_draws))'),
    'W13 ties not cleared on a closed turn': (
        'residual_tie_draws=jnp.where(defer_residual[:,None],residual_tie_draws,0))', 'residual_tie_draws=residual_tie_draws)'),
    'W13 Curse pair tied on the Nightmare column': (
        'residual_tie_draws[:,2,None] ^ sides),axis=1)', 'residual_tie_draws[:,1,None] ^ sides),axis=1)'),
    'W13 Ingrain residual on every event': ('eligible=eligible & ingrain_event)', 'eligible=eligible)'),
    'W13 Nightmare residual consumed at the Curse event': (
        'eligible=eligible & nightmare_event)', 'eligible=eligible & curse_event)'),
    'W13 fainted holder keeps ingrain, nightmare and curse': ('TRUANT|residual_volatiles.FAINT_CLEAR)', 'TRUANT)'),
    "W13 Rest's new sleep keeps Nightmare": (
        '            work=_nightmare_sync(_nightmare_before,work,_device_public=_device_public)\n'
        '            # Refresh (data/moves.ts:14924-14927)',
        '            # Refresh (data/moves.ts:14924-14927)'),
    'W13 a new sleep does not end Nightmare': (
        'sleep_started=(before.status!=m.SLP)&(after.status==m.SLP))', 'sleep_started=jnp.zeros_like(after.status==m.SLP))'),
    'W13 Ingrain bit never written': ('_w13_ingrain.volatile))', '_active(work.volatile,work,side)))'),
    'W13 Ghost Curse costs nothing': (
        '                work=work._replace(hp=_set_active(work.hp,work,side,_w13_curse.user_hp))\n', ''),
}

# Mutants of the W15 merge's declared statements: resolved power, Present's no-hit / heal handling, secondary outcomes.
GEN3_W15_MUTANTS = {
    'W15 resolved power not applied': ('            power=_w15.power\n', ''),
    'W15 power read from the other seat': (
        'random_power_draws[rows,side])\n            power=_w15.power', 'random_power_draws[rows,1-side])\n            power=_w15.power'),
    'W15 Present heal crits': ('            critical=random_power.critical(_w15.heal,critical)\n', ''),
    'W15 Present heal deals damage': ('            damage=random_power.damage(_w15.heal,damage)\n', ''),
    'W15 Present heal not written': ('_active(work.hp,work,foe)+_w15_heal.amount))', '_active(work.hp,work,foe)))'),
    'W15 Present heals through a miss or immunity': ('            _w15_landed=acts & hit & ~immune\n', '            _w15_landed=acts\n'),
    'W15 full-HP failure still a Hit for Focus Punch': (' & ~hits_sub & ~_w15_no_hit)', ' & ~hits_sub)'),
    'W15 Tri Attack status from the static row': (
        'item_table=table.items,_device_public=_device_public,\n                    random_power_table=table.random_power,\n',
        'item_table=table.items,_device_public=_device_public,\n                    random_power_table=None,\n'),
    'W15 Tri Attack status from the other seat (lifecycle)': (
        'else None,_device_public=_device_public,\n                    random_power_table=table.random_power,\n'
        '                    random_power_draw=None if table.random_power is None else random_power_draws[rows,side])',
        'else None,_device_public=_device_public,\n                    random_power_table=table.random_power,\n'
        '                    random_power_draw=None if table.random_power is None else random_power_draws[rows,1-side])'),
}

# Mutants of the wave-2 W05 declared statements (good text occurring once in the current, merged transition.py; bad
# replacement): the saved copy, its save / clear, the eleventh shape, the W05 lane gates, the two Q5 Nightmare syncs, the
# per-hit Update and its source test, and the Substitute exclusion of the total damage. Each lies inside a
# GEN3_W05_TRANSITION_DELTA region, so GEN3_W05_TRANSITION_DELTA's reversal no longer reaches K's identity.
GEN3_W05_MUTANTS = {
    'W05 saved multihit copy not replayed on a resumed turn': (
        'jnp.where(resuming[:,None,None],state.multihit_draws,multihit_draws)', 'multihit_draws'),
    'W05 multihit copy not saved while suspended': (
        'multihit_draws=jnp.where(defer_residual[:,None,None],multihit_draws,0))',
        'multihit_draws=jnp.zeros_like(multihit_draws))'),
    'W05 shapes tuple without the multihit entry': (
        '(batch,8),\n              (batch,2,multihit_rules.MULTIHIT_WIDTH))', '(batch,8))'),
    'W05 Bonemerang path also takes W05 lanes': (
        ' & (table.damage_moves.hits[move]>1) & ~_w05_move\n', ' & (table.damage_moves.hits[move]>1)\n'),
    'W05 post-move secondary re-runs on W05 lanes': (
        '                    eligible=acts & hit & ~immune & ~_w05_move,effective_weather=effective_weather,\n'
        '                    substitute_hit=hits_sub,item_table=table.items,_device_public=_device_public,\n',
        '                    eligible=acts & hit & ~immune,effective_weather=effective_weather,\n'
        '                    substitute_hit=hits_sub,item_table=table.items,_device_public=_device_public,\n'),
    'W05 Q5 site a sync dropped': (
        '                            _device_public=_device_public)\n'
        '                        work=_nightmare_sync(_nightmare_before,work,_device_public=_device_public)\n',
        '                            _device_public=_device_public)\n'),
    'W05 Q5 site b sync dropped': (
        '                        infatuation_table=table.infatuation)\n'
        '                    work=_nightmare_sync(_nightmare_before,work,_device_public=_device_public)\n',
        '                        infatuation_table=table.infatuation)\n'),
    'W05 per-hit Update dropped': (
        '                return _w05_update(work,table,ran,_device_public=_device_public)\n', '                return work\n'),
    'W05 per-hit Update without the infatuation source test': ('        _source_update=eligible)\n', '        _source_update=None)\n'),
    'W05 total damage counts Substitute hits': (
        '_w05_total_damage+jnp.where(_w05_run & ~_w05_hits_sub,_w05_dealt,0)', '_w05_total_damage+jnp.where(_w05_run,_w05_dealt,0)'),
}


def _sha256(text):
    return hashlib.sha256(text.encode()).hexdigest()


def undo(text, delta=None):
    """`text` with each declared edit undone in order: pairs (current, previous) and regions (first, last, previous)."""
    steps = (GEN3_TRANSITION_DELTA + PART3_TRANSITION_DELTA + SPEED_DELTA) if delta is None else delta
    for current, *last, previous in steps:
        if text.count(current) != 1:
            raise AssertionError(f'declared edit not found exactly once: {current[:60]!r}')
        if last:
            start = text.index(current)
            end = text.find(last[0], start + len(current))
            if end < 0:
                raise AssertionError(f'declared region has no end: {current[:60]!r}')
            text = text[:start] + previous + text[end + len(last[0]):]
        else:
            text = text.replace(current, previous)
    return text


def _restoration(text, delta):
    """sha256 of `text` with `delta` undone, or None when a declared edit is not found exactly once."""
    try:
        return _sha256(undo(text, delta))
    except AssertionError:
        return None


# Every reversal from main's W20 source down to the stored-speed anchor (undo's default chain without its wave-3 head).
BEFORE_WAVE3_CHAIN = GEN3_BEFORE_WAVE3_TRANSITION_DELTA + PART3_TRANSITION_DELTA + SPEED_DELTA
# Every reversal after the wave-1 merges' two, in order, down to the stored-speed anchor.
_AFTER_W13 = (GEN3_W03B_TRANSITION_DELTA + GEN3_W04_TRANSITION_DELTA + GEN3_W03_TRANSITION_DELTA + GEN3_W02_TRANSITION_DELTA
              + GEN3_W01_TRANSITION_DELTA + PART3_TRANSITION_DELTA + SPEED_DELTA)


def _class_fields(text, name):
    """The annotated field names of the top-level class `name` in `text`, in order (no import of the source)."""
    tree = ast.parse(text)
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == name)
    return [s.target.id for s in cls.body if isinstance(s, ast.AnnAssign)]


class DeclaredSpeedDeltaTests(unittest.TestCase):
    def setUp(self):
        # `live` is the Wave 4 source on disk; `wave3` is Wave 3 (origin/main 08140498e) with Wave 4 undone;
        # `current` is main's W20 source every pre-wave-3 control runs on: `wave3` with wave 3 undone.
        self.live = (ROOT / 'gpu_engine/transition.py').read_text()
        self.wave7 = undo(self.live, GEN3_W17_TRANSITION_DELTA)
        self.assertEqual(_sha256(self.wave7), BEFORE_W17_TRANSITION_SHA256)
        self.wave6 = undo(self.wave7, GEN3_WAVE7_TRANSITION_DELTA)
        self.assertEqual(_sha256(self.wave6), BEFORE_WAVE7_TRANSITION_SHA256)
        self.wave5 = undo(self.wave6, GEN3_WAVE6_TRANSITION_DELTA)
        self.assertEqual(_sha256(self.wave5), BEFORE_WAVE6_TRANSITION_SHA256)
        self.wave4 = undo(self.wave5, GEN3_WAVE5_TRANSITION_DELTA)
        self.assertEqual(_sha256(self.wave4), BEFORE_WAVE5_TRANSITION_SHA256)
        self.wave3 = undo(self.wave4, GEN3_WAVE4_TRANSITION_DELTA)
        self.assertEqual(_sha256(self.wave3), BEFORE_WAVE4_TRANSITION_SHA256)
        self.current = undo(self.wave3, GEN3_W3_TRANSITION_DELTA)
        self.assertEqual(_sha256(self.current), BEFORE_WAVE3_TRANSITION_SHA256)

    def rage_leppa_source(self):
        """The Rage / Leppa transition.py: the W20 source with GEN3_W20_TRANSITION_DELTA undone (identity asserted)."""
        rage_leppa = undo(self.current, GEN3_W20_TRANSITION_DELTA)
        self.assertEqual(_sha256(rage_leppa), BEFORE_W20_TRANSITION_SHA256)
        return rage_leppa

    def w05_source(self):
        """The W05 transition.py: the Rage / Leppa source with GEN3_RAGE_LEPPA_TRANSITION_DELTA undone (identity asserted)."""
        w05 = undo(self.rage_leppa_source(), GEN3_RAGE_LEPPA_TRANSITION_DELTA)
        self.assertEqual(_sha256(w05), BEFORE_RAGE_LEPPA_TRANSITION_SHA256)
        return w05

    def k_source(self):
        """K a99c37495e's exact transition.py: the W05 source with GEN3_W05_TRANSITION_DELTA undone (identity asserted)."""
        k = undo(self.w05_source(), GEN3_W05_TRANSITION_DELTA)
        self.assertEqual(_sha256(k), BEFORE_W05_TRANSITION_SHA256)
        return k

    def assertRefusedAt(self, text, delta, pair):
        """Undoing `delta` on `text` refuses, and the refusal names `pair` (the intended edit, not an unrelated one)."""
        with self.assertRaises(AssertionError) as caught:
            undo(text, delta)
        self.assertIn(repr(pair[0][:60]), str(caught.exception))

    def test_transition_differs_from_its_previous_certification_only_by_the_declared_edits(self):
        self.assertEqual(hashlib.sha256(undo(self.live).encode()).hexdigest(), PREVIOUS_TRANSITION_SHA256)

    def test_current_source_is_the_measured_amended_source(self):
        # FAILS (never skips) until the measured identity of the wave-3 transition.py is filled in.
        self.assertIsNotNone(CURRENT_TRANSITION_SHA256,
                             'CURRENT_TRANSITION_SHA256 is unfilled: fill it with the measured sha256 of the wave-3 '
                             'gpu_engine/transition.py (W08 and W12 merged on W20)')
        self.assertEqual(_sha256(self.live), CURRENT_TRANSITION_SHA256)
        # The live source is not any predecessor's: wave 3, W20, the Rage / Leppa batch, W05 and the anchor amendment are
        # real, declared changes.
        self.assertNotIn(CURRENT_TRANSITION_SHA256, (BEFORE_WAVE4_TRANSITION_SHA256, BEFORE_WAVE3_TRANSITION_SHA256,
                                                     BEFORE_W20_TRANSITION_SHA256, BEFORE_RAGE_LEPPA_TRANSITION_SHA256,
                                                     AFTER_W15_TRANSITION_SHA256, BEFORE_W05_TRANSITION_SHA256))

    def test_wave3_reversal_gives_the_exact_w20_source_and_its_chain_continues_unchanged(self):
        self.assertEqual(GEN3_W3_TRANSITION_DELTA, GEN3_W12_TRANSITION_DELTA + GEN3_W08_TRANSITION_DELTA)
        self.assertEqual(GEN3_TRANSITION_DELTA, GEN3_W17_TRANSITION_DELTA + GEN3_WAVE7_TRANSITION_DELTA + GEN3_WAVE6_TRANSITION_DELTA
                         + GEN3_WAVE5_TRANSITION_DELTA + GEN3_WAVE4_TRANSITION_DELTA + GEN3_W3_TRANSITION_DELTA
                         + GEN3_W20_TRANSITION_DELTA + GEN3_RAGE_LEPPA_TRANSITION_DELTA
                         + GEN3_W05_TRANSITION_DELTA + GEN3_K_TRANSITION_DELTA)
        self.assertNotEqual(_sha256(self.wave3), BEFORE_WAVE3_TRANSITION_SHA256)
        w08_only = undo(self.wave3, GEN3_W12_TRANSITION_DELTA)
        # Complete per batch: after W12's reversal none of its names is left (W08's are); after W08's neither's is.
        for name in ('gated_moves', '_w12_', 'active_move_actions', '_sleep_eligible'):
            self.assertNotIn(name, w08_only)
        self.assertIn('_w08_', w08_only)
        self.assertEqual(_class_fields(w08_only, 'MoveTable')[41:], ['power_markers', 'berries', 'future_attack'])
        self.assertEqual(undo(w08_only, GEN3_W08_TRANSITION_DELTA), self.current)
        for name in ('_w08_', 'delayed_accuracy', 'future_attack', 'future_counter'):
            self.assertNotIn(name, self.current)
        self.assertEqual(undo(self.live), undo(self.current, BEFORE_WAVE3_CHAIN))

    def test_wave3_declaration_refuses_missing_duplicate_and_out_of_order_edits(self):
        for label, stage, delta in (('W12', self.wave3, GEN3_W12_TRANSITION_DELTA),
                                    ('W08', undo(self.wave3, GEN3_W12_TRANSITION_DELTA), GEN3_W08_TRANSITION_DELTA)):
            target = _sha256(undo(stage, delta))
            for index, edit in enumerate(delta):
                with self.subTest(delta=label, edit=index):
                    self.assertEqual(stage.count(edit[0]), 1)
                    self.assertRefusedAt(undo(stage, (edit,)), delta, edit)                         # missing
                    self.assertNotEqual(_restoration(stage, delta[:index] + delta[index + 1:]), target)   # undeclared
                    self.assertRefusedAt(stage + edit[0], delta, edit)                              # duplicated text
                    self.assertRefusedAt(stage, delta + (edit,), edit)                              # declared twice
        # W12 extended W08's tables_from_metadata line, so W08 cannot be undone first. W08 extended the Rage / Leppa batch's
        # last tables_from_metadata line, so the chain below wave 3 cannot be undone first either (W20's own edit can).
        self.assertRefusedAt(self.wave3, GEN3_W08_TRANSITION_DELTA, GEN3_W08_TRANSITION_DELTA[2])
        self.assertRefusedAt(self.wave3, BEFORE_WAVE3_CHAIN, GEN3_RAGE_LEPPA_TRANSITION_DELTA[2])

    def test_wave3_mutants_are_rejected_by_the_reversal(self):
        for name, (good, bad) in GEN3_W3_MUTANTS.items():
            with self.subTest(mutant=name):
                self.assertEqual(self.wave3.count(good), 1)
                self.assertNotEqual(good, bad)
                changed = self.wave3.replace(good, bad)
                self.assertNotEqual(_restoration(changed, GEN3_W3_TRANSITION_DELTA), BEFORE_WAVE3_TRANSITION_SHA256)
                self.assertNotEqual(_restoration(changed, GEN3_W3_TRANSITION_DELTA + BEFORE_WAVE3_CHAIN),
                                    PREVIOUS_TRANSITION_SHA256)
        # A region whose end is missing is refused by name.
        first, last, _ = GEN3_W12_TRANSITION_DELTA[1]
        with self.assertRaisesRegex(AssertionError, 'declared region has no end'):
            undo(self.wave3.replace(last, ''), GEN3_W12_TRANSITION_DELTA)

    def test_wave3_live_layout(self):
        chance = _class_fields(self.live, 'ChanceInputs')
        self.assertEqual((len(chance), chance[9:]), (14, ['residual_ties', 'multihit', 'delayed_accuracy', 'lock_fatigue', 'item_pick']))
        moves = _class_fields(self.wave3, 'MoveTable')
        self.assertEqual((len(moves), moves[39:]), (45, ['multihit', 'held_extra', 'power_markers', 'berries',
                                                         'future_attack', 'gated_moves']))
        live_moves = _class_fields(self.live, 'MoveTable')
        self.assertEqual((len(live_moves), live_moves[39:]), (52, ['multihit', 'held_extra', 'power_markers', 'berries',
                                                                   'future_attack', 'gated_moves', 'stockpile', 'locked_moves',
                                                                   'two_turn', 'move_targets', 'restrictions', 'markers',
                                                                   'special_damage']))

    def test_each_reversal_gives_the_actual_intermediate_source(self):
        # Byte equality (sha256) with the actual git source after EACH reversal: wave 3 first (main's W20 source, asserted in
        # setUp), then W20 (the Rage / Leppa source), then the Rage / Leppa batch (W05's source), then wave 2's W05 (K's
        # source), then each wave-1 reversal, then the existing anchor. The live identity itself is checked by
        # test_current_source_is_the_measured_amended_source.
        self.assertNotEqual(_sha256(self.current), BEFORE_W20_TRANSITION_SHA256)
        rage_leppa = undo(self.current, GEN3_W20_TRANSITION_DELTA)
        self.assertEqual(_sha256(rage_leppa), BEFORE_W20_TRANSITION_SHA256)   # the Rage / Leppa batch, W20's predecessor
        self.assertNotEqual(_sha256(rage_leppa), BEFORE_RAGE_LEPPA_TRANSITION_SHA256)
        w05 = undo(rage_leppa, GEN3_RAGE_LEPPA_TRANSITION_DELTA)
        self.assertEqual(_sha256(w05), BEFORE_RAGE_LEPPA_TRANSITION_SHA256)   # W05, the Rage / Leppa batch's predecessor
        self.assertNotEqual(_sha256(w05), BEFORE_W05_TRANSITION_SHA256)
        k = undo(w05, GEN3_W05_TRANSITION_DELTA)
        self.assertEqual(_sha256(k), BEFORE_W05_TRANSITION_SHA256)   # K a99c37495e, W05's predecessor
        self.assertNotEqual(_sha256(k), AFTER_W15_TRANSITION_SHA256)
        undone_anchor = undo(k, GEN3_INT1_RESIDUAL_ANCHOR_TRANSITION_DELTA)
        self.assertEqual(_sha256(undone_anchor), AFTER_W15_TRANSITION_SHA256)   # the explicit W15 intermediate
        undone_w15 = undo(undone_anchor, GEN3_W15_TRANSITION_DELTA)
        self.assertEqual(_sha256(undone_w15), BEFORE_W15_TRANSITION_SHA256)
        undone_w13 = undo(undone_w15, GEN3_W13_TRANSITION_DELTA)
        self.assertEqual(_sha256(undone_w13), BEFORE_W13_TRANSITION_SHA256)
        restored = undo(undone_w13, _AFTER_W13)
        self.assertEqual(_sha256(restored), PREVIOUS_TRANSITION_SHA256)
        self.assertEqual(restored, undo(self.current, BEFORE_WAVE3_CHAIN))
        self.assertEqual(restored, undo(self.live))

    def test_mutants_of_the_declared_statements_are_caught_by_the_declaration(self):
        current = self.current
        # The unmutated restoration through the very path each mutant takes (outside assertRaises).
        self.assertEqual(_sha256(undo(current, BEFORE_WAVE3_CHAIN)), PREVIOUS_TRANSITION_SHA256)
        for name, (good, bad) in MUTANTS.items():
            with self.subTest(mutant=name):
                self.assertEqual(current.count(good), 1)
                self.assertNotEqual(bad, good)
                changed = current.replace(good, bad)
                self.assertNotEqual(changed, current)
                with self.assertRaises(AssertionError):
                    self.assertEqual(_sha256(undo(changed, BEFORE_WAVE3_CHAIN)), PREVIOUS_TRANSITION_SHA256)

    def test_mutants_of_the_declared_gen3_statements_are_caught_by_the_declaration(self):
        current = self.current
        # The unmutated restoration through the very path each mutant takes (outside assertRaises).
        self.assertEqual(_sha256(undo(current, BEFORE_WAVE3_CHAIN)), PREVIOUS_TRANSITION_SHA256)
        for name, (good, bad) in {**GEN3_W20_MUTANTS, **GEN3_W05_MUTANTS, **GEN3_INT1_ANCHOR_MUTANTS, **GEN3_W15_MUTANTS, **GEN3_W13_MUTANTS,
                                  **GEN3_MUTANTS}.items():
            with self.subTest(mutant=name):
                self.assertEqual(current.count(good), 1)
                self.assertNotEqual(bad, good)
                changed = current.replace(good, bad)
                self.assertNotEqual(changed, current)
                with self.assertRaises(AssertionError):
                    self.assertEqual(_sha256(undo(changed, BEFORE_WAVE3_CHAIN)), PREVIOUS_TRANSITION_SHA256)

    def test_anchor_mutants_are_rejected_by_their_own_reversal(self):
        # Wave 2: on K's exact source (W05 undone first, its identity asserted), K's control unchanged.
        current = self.k_source()
        # Unmutated: the anchor amendment's reversal reaches the W15 merge's bytes (outside assertRaises).
        self.assertEqual(_sha256(undo(current, GEN3_INT1_RESIDUAL_ANCHOR_TRANSITION_DELTA)), AFTER_W15_TRANSITION_SHA256)
        for name, (good, bad) in GEN3_INT1_ANCHOR_MUTANTS.items():
            with self.subTest(mutant=name):
                self.assertEqual(current.count(good), 1)
                self.assertNotEqual(bad, good)
                changed = current.replace(good, bad)
                self.assertNotEqual(changed, current)
                with self.assertRaises(AssertionError):
                    self.assertEqual(_sha256(undo(changed, GEN3_INT1_RESIDUAL_ANCHOR_TRANSITION_DELTA)),
                                     AFTER_W15_TRANSITION_SHA256)
                # Nor does the whole wave-1 chain from the mutant reach the W13 merge's first parent.
                with self.assertRaises(AssertionError):
                    self.assertEqual(_sha256(undo(changed, GEN3_INT1_RESIDUAL_ANCHOR_TRANSITION_DELTA
                                                  + GEN3_W15_TRANSITION_DELTA + GEN3_W13_TRANSITION_DELTA)),
                                     BEFORE_W13_TRANSITION_SHA256)

    def test_w15_and_w13_mutants_are_rejected_by_their_own_reversal(self):
        # Wave 2: on K's exact source (W05 undone first, its identity asserted), K's control unchanged.
        current = self.k_source()
        # Unmutated: each reversal reaches its actual intermediate source (the anchor amendment is undone first).
        undone_anchor = undo(current, GEN3_INT1_RESIDUAL_ANCHOR_TRANSITION_DELTA)
        self.assertEqual(_sha256(undone_anchor), AFTER_W15_TRANSITION_SHA256)
        undone_w15 = undo(undone_anchor, GEN3_W15_TRANSITION_DELTA)
        self.assertEqual(_sha256(undone_w15), BEFORE_W15_TRANSITION_SHA256)
        self.assertEqual(_sha256(undo(undone_w15, GEN3_W13_TRANSITION_DELTA)), BEFORE_W13_TRANSITION_SHA256)
        for name, (good, bad) in GEN3_W15_MUTANTS.items():
            with self.subTest(mutant=name):
                self.assertEqual(current.count(good), 1)
                self.assertNotEqual(bad, good)
                # The W15 mutants lie outside the anchor amendment's region: its reversal succeeds first.
                changed = undo(current.replace(good, bad), GEN3_INT1_RESIDUAL_ANCHOR_TRANSITION_DELTA)
                self.assertNotEqual(_sha256(changed), AFTER_W15_TRANSITION_SHA256)
                with self.assertRaises(AssertionError):
                    self.assertEqual(_sha256(undo(changed, GEN3_W15_TRANSITION_DELTA)), BEFORE_W15_TRANSITION_SHA256)
        for name, (good, bad) in GEN3_W13_MUTANTS.items():
            with self.subTest(mutant=name):
                self.assertEqual(current.count(good), 1)
                self.assertNotEqual(bad, good)
                # The W13 mutants lie outside every anchor and W15 region: both reversals succeed, and their identity
                # checks see them.
                changed = undo(current.replace(good, bad), GEN3_INT1_RESIDUAL_ANCHOR_TRANSITION_DELTA)
                self.assertNotEqual(_sha256(changed), AFTER_W15_TRANSITION_SHA256)
                changed = undo(changed, GEN3_W15_TRANSITION_DELTA)
                self.assertNotEqual(_sha256(changed), BEFORE_W15_TRANSITION_SHA256)
                with self.assertRaises(AssertionError):
                    self.assertEqual(_sha256(undo(changed, GEN3_W13_TRANSITION_DELTA)), BEFORE_W13_TRANSITION_SHA256)

    def test_wave1_declarations_refuse_missing_duplicate_and_out_of_order_edits(self):
        # Wave 2: on K's exact source (W05 undone first, its identity asserted), K's control unchanged.
        current = self.k_source()
        undone_anchor = undo(current, GEN3_INT1_RESIDUAL_ANCHOR_TRANSITION_DELTA)
        undone_w15 = undo(undone_anchor, GEN3_W15_TRANSITION_DELTA)
        undone_w13 = undo(undone_w15, GEN3_W13_TRANSITION_DELTA)
        # Each negative starts from its delta's correct predecessor stage, so it cannot succeed or fail on a newer edit.
        for label, stage, delta, target in (('anchor', current, GEN3_INT1_RESIDUAL_ANCHOR_TRANSITION_DELTA,
                                             AFTER_W15_TRANSITION_SHA256),
                                            ('W15', undone_anchor, GEN3_W15_TRANSITION_DELTA, BEFORE_W15_TRANSITION_SHA256),
                                            ('W13', undone_w15, GEN3_W13_TRANSITION_DELTA, BEFORE_W13_TRANSITION_SHA256)):
            self.assertEqual(_restoration(stage, delta), target)   # unmutated
            for index, pair in enumerate(delta):
                with self.subTest(delta=label, pair=index):
                    self.assertEqual(stage.count(pair[0]), 1)
                    # Missing edit: a source that lacks this declared edit is refused at that edit.
                    self.assertRefusedAt(undo(stage, (pair,)), delta, pair)
                    # Incomplete declaration: leaving this edit undeclared does not reach the intermediate identity.
                    self.assertNotEqual(_restoration(stage, delta[:index] + delta[index + 1:]), target)
                    # Duplicate edit: a second copy of the declared text in the source is refused at that edit.
                    self.assertRefusedAt(stage + pair[0], delta, pair)
                    # Duplicated declaration: the same edit cannot be undone twice.
                    self.assertRefusedAt(stage, delta + (pair,), pair)
        # Out of order. The anchor amendment and W15 touch disjoint regions (they commute as text), so the order proof
        # is the intermediate identity: undoing W15 first succeeds as text but gives neither the W13 merge's bytes nor
        # the W15 merge's (the W15 merge's bytes exist only between the two reversals, in the declared order).
        out_of_order = undo(current, GEN3_W15_TRANSITION_DELTA)
        self.assertNotEqual(_sha256(out_of_order), BEFORE_W15_TRANSITION_SHA256)
        self.assertNotEqual(_sha256(out_of_order), AFTER_W15_TRANSITION_SHA256)
        self.assertEqual(undo(out_of_order, GEN3_INT1_RESIDUAL_ANCHOR_TRANSITION_DELTA), undone_w15)
        # W15's tables_from_metadata hunk rewrites W13's last keyword line, so W13 cannot be undone first (from the
        # amended source and from the W15 merge's source alike).
        self.assertRefusedAt(current, GEN3_W13_TRANSITION_DELTA, GEN3_W13_TRANSITION_DELTA[2])
        self.assertRefusedAt(undone_anchor, GEN3_W13_TRANSITION_DELTA, GEN3_W13_TRANSITION_DELTA[2])
        # From the W13 merge's source: W13 extended W03b's sample_chance_inputs line, and W13's tables_from_metadata line
        # follows W04's, so neither W03b nor W04 can be undone before W13.
        self.assertRefusedAt(undone_w15, GEN3_W03B_TRANSITION_DELTA, GEN3_W03B_TRANSITION_DELTA[1])
        self.assertRefusedAt(undone_w15, GEN3_W04_TRANSITION_DELTA, GEN3_W04_TRANSITION_DELTA[2])
        # No wave-1 delta can be undone twice.
        self.assertRefusedAt(undone_anchor, GEN3_INT1_RESIDUAL_ANCHOR_TRANSITION_DELTA,
                             GEN3_INT1_RESIDUAL_ANCHOR_TRANSITION_DELTA[0])
        self.assertRefusedAt(undone_w15, GEN3_W15_TRANSITION_DELTA, GEN3_W15_TRANSITION_DELTA[0])
        self.assertRefusedAt(undone_w13, GEN3_W13_TRANSITION_DELTA, GEN3_W13_TRANSITION_DELTA[0])

    def test_each_gen3_batch_delta_is_declared_separately_and_undone_latest_first(self):
        # W02's Sturdy block follows W01's last Soundproof line, so undoing W01 first would not find W02's context.
        current = self.current
        # Wave 4 is the head of the chain, then Wave 3 (W12, then W08), W20, the Rage / Leppa batch and W05, and the rest is K's chain.
        self.assertEqual(GEN3_TRANSITION_DELTA, GEN3_W17_TRANSITION_DELTA + GEN3_WAVE7_TRANSITION_DELTA + GEN3_WAVE6_TRANSITION_DELTA
                         + GEN3_WAVE5_TRANSITION_DELTA + GEN3_WAVE4_TRANSITION_DELTA + GEN3_W12_TRANSITION_DELTA + GEN3_W08_TRANSITION_DELTA
                         + GEN3_W20_TRANSITION_DELTA + GEN3_RAGE_LEPPA_TRANSITION_DELTA
                         + GEN3_W05_TRANSITION_DELTA + GEN3_K_TRANSITION_DELTA)
        self.assertEqual(GEN3_K_TRANSITION_DELTA, GEN3_INT1_RESIDUAL_ANCHOR_TRANSITION_DELTA
                         + GEN3_W15_TRANSITION_DELTA + GEN3_W13_TRANSITION_DELTA
                         + GEN3_W03B_TRANSITION_DELTA + GEN3_W04_TRANSITION_DELTA
                         + GEN3_W03_TRANSITION_DELTA + GEN3_W02_TRANSITION_DELTA + GEN3_W01_TRANSITION_DELTA)
        self.assertEqual(len(GEN3_INT1_RESIDUAL_ANCHOR_TRANSITION_DELTA), 1)
        k = self.k_source()
        undone_anchor = undo(k, GEN3_INT1_RESIDUAL_ANCHOR_TRANSITION_DELTA)
        self.assertEqual(_sha256(undone_anchor), AFTER_W15_TRANSITION_SHA256)
        undone_w15 = undo(undone_anchor, GEN3_W15_TRANSITION_DELTA)
        self.assertEqual(_sha256(undone_w15), BEFORE_W15_TRANSITION_SHA256)
        undone_w13 = undo(undone_w15, GEN3_W13_TRANSITION_DELTA)
        self.assertEqual(_sha256(undone_w13), BEFORE_W13_TRANSITION_SHA256)
        undone_w03b = undo(undone_w13, GEN3_W03B_TRANSITION_DELTA)
        self.assertEqual(undo(self.live), undo(undo(undo(undo(undo(undone_w03b, GEN3_W04_TRANSITION_DELTA),
                                                            GEN3_W03_TRANSITION_DELTA), GEN3_W02_TRANSITION_DELTA),
                                                  GEN3_W01_TRANSITION_DELTA), PART3_TRANSITION_DELTA + SPEED_DELTA))
        # W05 rewrites W15's tables_from_metadata random_power line (its closing `)`), so K's chain cannot be undone
        # before W05.
        with self.assertRaises(AssertionError):
            undo(current, GEN3_K_TRANSITION_DELTA)
        # W15 rewrites W13's tables_from_metadata line, so W13 cannot be undone before W15.
        with self.assertRaises(AssertionError):
            undo(k, GEN3_W13_TRANSITION_DELTA)
        # W13 extends W03b's sample_chance_inputs and ChanceInputs-shape lines, so W03b cannot be undone before W13.
        with self.assertRaises(AssertionError):
            undo(undone_w15, GEN3_W03B_TRANSITION_DELTA)
        # W03b's crit lines follow W03's crit line inside W04's declared screen context, so W04 cannot be undone before
        # W03b (from the correct predecessor stage: W15 and W13 already undone).
        with self.assertRaises(AssertionError):
            undo(undone_w13, GEN3_W04_TRANSITION_DELTA)
        # W04 edits W03's import, MoveTable and tables_from_metadata lines (and uses W03's crit line as context), so W03
        # cannot be undone before W04.
        with self.assertRaises(AssertionError):
            undo(undo(undone_w03b, GEN3_W03_TRANSITION_DELTA), GEN3_W04_TRANSITION_DELTA)
        undone_w04 = undo(undone_w03b, GEN3_W04_TRANSITION_DELTA)
        with self.assertRaises(AssertionError):
            undo(undo(undone_w04, GEN3_W02_TRANSITION_DELTA), GEN3_W03_TRANSITION_DELTA)
        undone_w03 = undo(undone_w04, GEN3_W03_TRANSITION_DELTA)
        with self.assertRaises(AssertionError):
            undo(undo(undone_w03, GEN3_W01_TRANSITION_DELTA), GEN3_W02_TRANSITION_DELTA)

    # Gen 3 wave 2: the W05 delta's own controls.

    def test_w05_reversal_gives_ks_exact_source_and_ks_chain_continues_unchanged(self):
        current = self.w05_source()   # W20, then the Rage / Leppa batch, undone first
        self.assertEqual(len(GEN3_W05_TRANSITION_DELTA), 20)
        from_w05 = GEN3_TRANSITION_DELTA[len(GEN3_W17_TRANSITION_DELTA + GEN3_WAVE7_TRANSITION_DELTA + GEN3_WAVE6_TRANSITION_DELTA + GEN3_WAVE5_TRANSITION_DELTA
                                             + GEN3_WAVE4_TRANSITION_DELTA + GEN3_W3_TRANSITION_DELTA
                                             + GEN3_W20_TRANSITION_DELTA + GEN3_RAGE_LEPPA_TRANSITION_DELTA):]
        self.assertEqual(from_w05[:len(GEN3_W05_TRANSITION_DELTA)], GEN3_W05_TRANSITION_DELTA)
        self.assertEqual(from_w05[len(GEN3_W05_TRANSITION_DELTA):], GEN3_K_TRANSITION_DELTA)
        self.assertNotEqual(_sha256(current), BEFORE_W05_TRANSITION_SHA256)
        k = undo(current, GEN3_W05_TRANSITION_DELTA)
        self.assertEqual(_sha256(k), BEFORE_W05_TRANSITION_SHA256)
        # K's whole chain then runs unchanged from K's bytes to the stored-speed anchor.
        rest = GEN3_K_TRANSITION_DELTA + PART3_TRANSITION_DELTA + SPEED_DELTA
        self.assertEqual(_sha256(undo(k, rest)), PREVIOUS_TRANSITION_SHA256)
        self.assertEqual(undo(current, GEN3_W05_TRANSITION_DELTA + rest), undo(k, rest))
        self.assertEqual(undo(self.live), undo(k, rest))

    def test_w05_declaration_refuses_missing_duplicate_and_out_of_order_edits(self):
        current = self.w05_source()   # W20, then the Rage / Leppa batch, undone first
        delta, target = GEN3_W05_TRANSITION_DELTA, BEFORE_W05_TRANSITION_SHA256
        self.assertEqual(_restoration(current, delta), target)   # unmutated
        for index, pair in enumerate(delta):
            with self.subTest(pair=index):
                self.assertEqual(current.count(pair[0]), 1)
                self.assertNotEqual(pair[0], pair[1])
                # Missing edit: a source that lacks this declared edit is refused at that edit.
                self.assertRefusedAt(undo(current, (pair,)), delta, pair)
                # Incomplete declaration: leaving this edit undeclared does not reach K's identity.
                self.assertNotEqual(_restoration(current, delta[:index] + delta[index + 1:]), target)
                # Duplicate edit: a second copy of the declared text in the source is refused at that edit.
                self.assertRefusedAt(current + pair[0], delta, pair)
                # Duplicated declaration: the same edit cannot be undone twice.
                self.assertRefusedAt(current, delta + (pair,), pair)
        k = undo(current, delta)
        # W05 cannot be undone twice: K's source has none of its edits (refused at the first, the imports).
        self.assertRefusedAt(k, delta, delta[0])
        # W05 is undone first: K's chain on the merged source is refused at W15's tables_from_metadata hunk, whose last
        # line W05 extended (the anchor amendment and W15's first two hunks lie outside every W05 region).
        self.assertRefusedAt(current, GEN3_K_TRANSITION_DELTA, GEN3_W15_TRANSITION_DELTA[2])
        # Nor can W13 be undone first on the merged source: its tables_from_metadata hunk's last line was extended by W15
        # and that line again by W05 (refused at that hunk, as on K's source).
        self.assertRefusedAt(current, GEN3_W13_TRANSITION_DELTA, GEN3_W13_TRANSITION_DELTA[2])

    def test_w05_mutants_are_rejected_by_their_own_reversal(self):
        current = self.w05_source()   # W20, then the Rage / Leppa batch, undone first
        rest = GEN3_W05_TRANSITION_DELTA + GEN3_K_TRANSITION_DELTA + PART3_TRANSITION_DELTA + SPEED_DELTA
        self.assertEqual(_restoration(current, rest), PREVIOUS_TRANSITION_SHA256)
        # Unmutated: W05's reversal reaches K's bytes (outside assertRaises).
        self.assertEqual(_restoration(current, GEN3_W05_TRANSITION_DELTA), BEFORE_W05_TRANSITION_SHA256)
        for name, (good, bad) in GEN3_W05_MUTANTS.items():
            with self.subTest(mutant=name):
                self.assertEqual(current.count(good), 1)
                self.assertNotEqual(bad, good)
                changed = current.replace(good, bad)
                self.assertNotEqual(changed, current)
                self.assertNotEqual(_restoration(changed, GEN3_W05_TRANSITION_DELTA), BEFORE_W05_TRANSITION_SHA256)
                # Nor does the whole remaining chain reach the stored-speed anchor.
                self.assertNotEqual(_restoration(changed, rest), PREVIOUS_TRANSITION_SHA256)

    def test_w20_reversal_gives_rage_leppa_source_and_refuses_other_edits(self):
        current, delta = self.current, GEN3_W20_TRANSITION_DELTA
        self.assertEqual(len(delta), 1)
        self.assertEqual(_restoration(current, delta), BEFORE_W20_TRANSITION_SHA256)   # unmutated
        rage_leppa = self.rage_leppa_source()
        self.assertRefusedAt(rage_leppa, delta, delta[0])                # missing edit; W20 cannot be undone twice
        self.assertRefusedAt(current + delta[0][0], delta, delta[0])     # duplicate edit
        self.assertNotEqual(_restoration(current, ()), BEFORE_W20_TRANSITION_SHA256)   # undeclared edit
        for name, (good, bad) in GEN3_W20_MUTANTS.items():
            with self.subTest(mutant=name):
                self.assertEqual(current.count(good), 1)
                self.assertNotEqual(bad, good)
                self.assertNotEqual(_restoration(current.replace(good, bad), delta), BEFORE_W20_TRANSITION_SHA256)

    def test_rage_leppa_reversal_gives_the_w05_source_and_refuses_every_partial_declaration(self):
        current = self.rage_leppa_source()   # W20 undone first
        delta, target = GEN3_RAGE_LEPPA_TRANSITION_DELTA, BEFORE_RAGE_LEPPA_TRANSITION_SHA256
        self.assertEqual(len(delta), 15)
        self.assertEqual(_restoration(current, delta), target)
        for index, pair in enumerate(delta):
            with self.subTest(pair=index):
                self.assertEqual(current.count(pair[0]), 1)
                self.assertRefusedAt(undo(current, (pair,)), delta, pair)                       # missing edit
                self.assertNotEqual(_restoration(current, delta[:index] + delta[index + 1:]), target)   # undeclared
                self.assertRefusedAt(current + pair[0], delta, pair)                            # duplicated edit
        # W05 cannot be undone first: this batch extended its imports.
        self.assertRefusedAt(current, GEN3_W05_TRANSITION_DELTA, GEN3_W05_TRANSITION_DELTA[0])
        moves = _class_fields(current, 'MoveTable')
        self.assertEqual((len(moves), moves[41:]), (43, ['power_markers', 'berries']))

    def test_w05_live_layout_and_zero_initialisation(self):
        # On the W05 source (test_wave3_live_layout has the live one).
        # The frozen layout (VERDICT-W05-DESIGN; ChanceInputs.multihit at position 10, MoveTable multihit 39 and
        # held_extra 40), read from the source text by ast (no import). K's layout is checked on K's restored text.
        current, k = self.w05_source(), self.k_source()
        chance =_class_fields(current, 'ChanceInputs')
        self.assertEqual(len(chance), 11)
        self.assertEqual(chance[9:], ['residual_ties', 'multihit'])
        self.assertEqual(_class_fields(k, 'ChanceInputs')[9:], ['residual_ties'])
        self.assertEqual(len(_class_fields(k, 'ChanceInputs')), 10)
        moves = _class_fields(current, 'MoveTable')
        self.assertEqual(len(moves), 41)
        self.assertEqual(moves[37:], ['residual_volatiles', 'random_power', 'multihit', 'held_extra'])
        self.assertEqual(_class_fields(k, 'MoveTable')[37:], ['residual_volatiles', 'random_power'])
        self.assertEqual(len(_class_fields(k, 'MoveTable')), 39)
        # Zero initialisation: a closed turn saves a zero multihit copy (a suspended one its bank), right after K's
        # residual_ties save; a resumed turn replays the saved copy. K's source has neither.
        save_ties = '    work = work._replace(residual_tie_draws=jnp.where(defer_residual[:,None],residual_tie_draws,0))\n'
        save_multihit = '    work = work._replace(multihit_draws=jnp.where(defer_residual[:,None,None],multihit_draws,0))\n'
        resume_multihit = '    multihit_draws=jnp.where(resuming[:,None,None],state.multihit_draws,multihit_draws)\n'
        for text in (save_ties, save_multihit, resume_multihit):
            self.assertEqual(current.count(text), 1)
        self.assertLess(current.index(save_ties), current.index(save_multihit))
        self.assertEqual(k.count(save_ties), 1)
        self.assertEqual(k.count(save_multihit), 0)
        self.assertEqual(k.count(resume_multihit), 0)


if __name__ == '__main__':
    unittest.main()
