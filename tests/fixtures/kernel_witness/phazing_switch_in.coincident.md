# phazing_switch_in: the two values coincide in the admitted format

Field: `phazing_switch_in` (engine-only). April f76228a1: `phazed_via_queued_run_switch`. December 24c80eef:
`phazed_at_once_on_retained_speed`. Admitted format: `gen3randombattle` (Gen 3 singles; the declared set source's
format, `pokezero.set_source`).

Claim: on every Gen 3 singles path, a drag that queues its runSwitch (April) and a drag that runs it at once
(December) reach the same battle state, in the same order, with the same random draws, at the next decision point.

## Source (read from the verified checkouts)

| file | April f76228a1 sha256 | December 24c80eef sha256 |
|---|---|---|
| sim/battle-actions.ts | d46d88f745059e40cda771beda7f834f6b1120a2ff73a68040aafbd0e89c39ba | b9ccc12accdaa1189dcfdd6807c8d4a955756d46f8299ac9b0ab08edb38f7236 |
| sim/battle.ts | b5958545c4539ca60aead0280f5eadad9e098777d38e0d56a50f143e22a5cc6d | 1dce17358654dc2d0448468724666e0d703749d4cedb855412b137e5192afc09 |
| sim/battle-queue.ts | cf462e9d63fa1e910608329e11fb4e5ed8a8f8215392aee48ef541518b670590 | 029c257b2a8ef4ada6c96d63319b4d2290ad3f6b4ee168b18c232e4d05b98b87 |
| dist/sim/battle-actions.js | a88494530b8c454baa39501f0ec6526010cd721de6377750db876e598c6c9109 | 8a3943b14034bcf050d57d748c366ee2ac01ed441818fcc7cb569e9ff3bc2a6c |
| dist/sim/battle.js | 3b2d22e90d30286c5b31c227cbb14d2812b92cdcd122a0e03040542eb5f0ded5 | 28a64a3b5ac2e3f6210b4ee3cbf398e7fbe01e86af320275ed7f574edcd57b24 |
| dist/sim/battle-queue.js | fa3217fe246261851df8e0978903fc1e356cd745dbeb440a0367a64e2237e12b | c9b60a9c45bd686a544f2134b639523b9077e6d3db0b72ff72ca8228b5d69beb |

1. The difference. April `battle-actions.ts:153-158`, end of `switchIn`:
   `if (isDrag && this.battle.gen >= 5) { this.runSwitch(pokemon); } else { this.battle.queue.insertChoice({ choice: 'runSwitch', pokemon }); }`.
   December `battle-actions.ts:208-212`: `if (isDrag) { this.runSwitch(pokemon); } else { ...insertChoice... }`.
   In Gen 3 a drag queues its runSwitch at April and runs it at once at December. The same December function also moves
   Gen 3 `EntryHazard` and `AfterEntryHazard` into `switchIn`; those are other fields (entry-hazard and weather timing),
   witnessed separately, and are not part of this one.

2. Where a drag happens. Both: `battle.ts` `runAction`, the "phazing (Roar, etc)" loop after the action's own case
   (April :2842, December :2881): each active with `forceSwitchFlag` set is dragged (`dragIn` → `switchIn(..., isDrag)`).
   In Gen 3 singles only Roar and Whirlwind set it, and they are priority −6 moves.

3. Nothing else can run between the drag and the queued runSwitch.
   a. Queue order (`battle-queue.ts:182, :194`, identical): `runSwitch` is order 101; every remaining `move` is order
      200 and `residual` is 300. `insertChoice` places the queued runSwitch before all of them, so it is the very
      next action.
   b. The rest of the dragging action (April `battle.ts` after :2842): `clearActiveMove`, `faintMessages`, then
      `checkFainted` only if the next queued choice is `move` or `residual` (it is `runSwitch`, so skipped), the
      switch-request block (no `switchFlag` is set by Roar or Whirlwind), then `if (this.gen < 5) this.eachEvent('Update')`.
   c. Speed. `updateSpeed` is called only at the residual action, before the turn and at the start (April :1631, :2835,
      :2942 (Gen 8+ only), :3020). None is on this path. `runSwitch`'s `speedSort(allActive)` sees the same retained
      `.speed` values and draws the same tie coin in both versions; `speedOrder`, which later handler ties read
      (`battle.ts:1012`), is the same.
   d. Faints. In Gen 3 singles Roar and Whirlwind deal no damage and trigger no contact or damage effect, so nothing
      faints during the dragging action and `faintMessages` before the runSwitch does nothing.
   e. Update. April runs one `eachEvent('Update')` between the drag and the queued runSwitch (b), and another at the
      end of the runSwitch action. December runs runSwitch inside the dragging action and one `Update` at its end.
      After the switch-in, both run one Update pass. April's extra pass comes BEFORE the entrant's switch-in handlers,
      on the state right after the drag. In Gen 3 an Update handler that can fire there acts on a condition the drag
      itself created (for example an infatuation whose source was dragged out, or the entrant's status-curing berry).
      The same handler fires in December's single pass after the switch-in, on a condition the switch-in handlers do
      not undo. So the state at the next decision point is the same.
      Caveat, stated as such: the RELATIVE ORDER of that Update handler's protocol line and the entrant's switch-in
      lines can differ within the drag. No recorded case below shows such a reordering (`attract_failures_phaze`, where
      the dragged-out Pokemon is an infatuation source, has the same line order at both revisions).

So the runSwitch April queues runs immediately after the dragging action, on the same state, with the same speeds,
order and draws as the runSwitch December runs inside it.

## Recorded evidence (both simulators, identical inputs)

Every drag/Roar/Whirlwind effect probe in `gpu_engine/effect_probes/`, all axis cases, recorded on the April and the
December simulator on the same probe case (held run N90/20261215T014318Z, tool record_coincident.py; committed as
`phazing_case.*.json` and `phazing_control.*.json` beside this file, each with one recording per revision):
- 43 cases: the 7 equal-Speed drag-in probes (`pin_n14_dragin_equal_speed_*`, 30 cases) and 13 other drag cases
  (Natural Cure, Forecast, Transform, Hyper Beam, Wrap trapper, Spikes drag-back and non-proc, White Herb + Intimidate,
  Attract with a phazer, and the source-cleanup drag cases). April and December record the same actives, our PP and
  attract state at every step. The December engine reproduces every December recording (all EXACT).
- 4 controls, recorded for another rule (hazard_ko_source_cleanup): `pin_attract_drag_spikes_ko_source_returns` and
  `_first_seat`, both `cant` cases. The same comparison flags each (attract state; April MISMATCH against the engine).
  Its counterpart `pin_attract_drag_control_entrant_survives` is a case above and does not differ.
- Not used: `pin_n4_knockoff_trick_drag_and_baton` (knocked_off_item) differs between the revisions only in protocol
  line order, which these consequences do not read.
- Earlier run N90/20261215T012121Z compared the same probes on switch/drag/ability line order as well: identical for
  every case above.
