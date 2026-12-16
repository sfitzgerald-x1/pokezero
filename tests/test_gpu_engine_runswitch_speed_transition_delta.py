"""The reviewed delta of transition.py from its previous certification (23dc6d8d) to runSwitch's stored speeds.

runSwitch's speedSort reads each active's STORED speed (every active's at the request's commit, an entrant's own when
its runSwitch is queued, after its hazards and weather), instead of recomputing speeds on the installed state; the
White Herb docstring describes the engine revision's switch-in timing. This test declares that change exactly:
undoing the declared edits on the current source must give the previously certified text, byte for byte. Any other
edit, or any edit inside the declared statements, fails here. Mutants of the declared statements are shown to be
caught by the declaration; tests/test_gpu_engine_runswitch_stored_speed.py catches them by behaviour.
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


def undo(text, delta=None):
    steps = (PART3_TRANSITION_DELTA + SPEED_DELTA) if delta is None else delta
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


if __name__ == '__main__':
    unittest.main()
