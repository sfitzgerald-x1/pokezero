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


def undo(text, delta=None):
    for current, previous in (SPEED_DELTA if delta is None else delta):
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
