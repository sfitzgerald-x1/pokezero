"""The reviewed delta of transition.py from its previous certification (23dc6d8d) to runSwitch's stored speeds.

runSwitch's speedSort reads each active's STORED speed (every active's at the request's commit, an entrant's own when
its runSwitch is queued, after its hazards and weather), instead of recomputing speeds on the installed state; the
White Herb docstring describes the engine revision's switch-in timing. This test declares that change exactly:
undoing the declared edits on the current source must give the previously certified text, byte for byte. Any other
edit, or any edit inside the declared statements, fails here. Mutants of the declared statements are shown to be
caught by the declaration; tests/test_gpu_engine_runswitch_stored_speed.py catches them by behaviour.

Later reviewed transition.py batches are declared here too, each as its own named delta and undone latest first before
the Part-3 and stored-speed deltas: Gen 3 W03b (GEN3_W03B_TRANSITION_DELTA), Gen 3 W04 (GEN3_W04_TRANSITION_DELTA),
Gen 3 W03 (GEN3_W03_TRANSITION_DELTA),
Gen 3 W02 (GEN3_W02_TRANSITION_DELTA), then Gen 3 W01 as amended (GEN3_W01_TRANSITION_DELTA). The historical anchor
below is unchanged.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]
PREVIOUS_TRANSITION_SHA256 = 'fc175ee0cc49e82cc3fa957773b0209b0ec7ff07e15c4c87e61a04896a780732'  # sha256 of transition.py before stored speeds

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

# Each Gen 3 batch's delta, named separately; the latest batch is undone first.
GEN3_TRANSITION_DELTA = (GEN3_W03B_TRANSITION_DELTA + GEN3_W04_TRANSITION_DELTA + GEN3_W03_TRANSITION_DELTA
                         + GEN3_W02_TRANSITION_DELTA + GEN3_W01_TRANSITION_DELTA)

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


def undo(text, delta=None):
    steps = (GEN3_TRANSITION_DELTA + PART3_TRANSITION_DELTA + SPEED_DELTA) if delta is None else delta
    for current, previous in steps:
        if text.count(current) != 1:
            raise AssertionError(f'declared edit not found exactly once: {current[:60]!r}')
        text = text.replace(current, previous)
    return text


class DeclaredSpeedDeltaTests(unittest.TestCase):
    def test_transition_differs_from_its_previous_certification_only_by_the_declared_edits(self):
        current = (ROOT / 'gpu_engine/transition.py').read_text()
        self.assertEqual(hashlib.sha256(undo(current).encode()).hexdigest(), PREVIOUS_TRANSITION_SHA256)

    def test_mutants_of_the_declared_statements_are_caught_by_the_declaration(self):
        current = (ROOT / 'gpu_engine/transition.py').read_text()
        for name, (good, bad) in MUTANTS.items():
            with self.subTest(mutant=name):
                self.assertEqual(current.count(good), 1)
                with self.assertRaises(AssertionError):
                    self.assertEqual(hashlib.sha256(undo(current.replace(good, bad)).encode()).hexdigest(), PREVIOUS_TRANSITION_SHA256)

    def test_mutants_of_the_declared_gen3_statements_are_caught_by_the_declaration(self):
        current = (ROOT / 'gpu_engine/transition.py').read_text()
        for name, (good, bad) in GEN3_MUTANTS.items():
            with self.subTest(mutant=name):
                self.assertEqual(current.count(good), 1)
                with self.assertRaises(AssertionError):
                    self.assertEqual(hashlib.sha256(undo(current.replace(good, bad)).encode()).hexdigest(), PREVIOUS_TRANSITION_SHA256)

    def test_each_gen3_batch_delta_is_declared_separately_and_undone_latest_first(self):
        # W02's Sturdy block follows W01's last Soundproof line, so undoing W01 first would not find W02's context.
        current = (ROOT / 'gpu_engine/transition.py').read_text()
        self.assertEqual(GEN3_TRANSITION_DELTA, GEN3_W03B_TRANSITION_DELTA + GEN3_W04_TRANSITION_DELTA
                         + GEN3_W03_TRANSITION_DELTA + GEN3_W02_TRANSITION_DELTA + GEN3_W01_TRANSITION_DELTA)
        undone_w03b = undo(current, GEN3_W03B_TRANSITION_DELTA)
        self.assertEqual(undo(current), undo(undo(undo(undo(undo(undone_w03b, GEN3_W04_TRANSITION_DELTA),
                                                            GEN3_W03_TRANSITION_DELTA), GEN3_W02_TRANSITION_DELTA),
                                                  GEN3_W01_TRANSITION_DELTA), PART3_TRANSITION_DELTA + SPEED_DELTA))
        # W03b's crit lines follow W03's crit line inside W04's declared screen context, so W04 cannot be undone before
        # W03b.
        with self.assertRaises(AssertionError):
            undo(current, GEN3_W04_TRANSITION_DELTA)
        # W04 edits W03's import, MoveTable and tables_from_metadata lines (and uses W03's crit line as context), so W03
        # cannot be undone before W04.
        with self.assertRaises(AssertionError):
            undo(undo(undone_w03b, GEN3_W03_TRANSITION_DELTA), GEN3_W04_TRANSITION_DELTA)
        undone_w04 = undo(undone_w03b, GEN3_W04_TRANSITION_DELTA)
        with self.assertRaises(AssertionError):
            undo(undo(undone_w04, GEN3_W02_TRANSITION_DELTA), GEN3_W03_TRANSITION_DELTA)
        with self.assertRaises(AssertionError):
            undo(undo(current, GEN3_W01_TRANSITION_DELTA), GEN3_W02_TRANSITION_DELTA)


if __name__ == '__main__':
    unittest.main()
