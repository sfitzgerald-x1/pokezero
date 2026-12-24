"""Gen 3 wave 10 (W24 M10 Thief/Covet/Recycle/Mail + W20 Lansat/Starf unrefusal): declared deltas of
gpu_engine/transition.py and gpu_engine/state.py from Wave 9 (`HEAD` = 7a745b8ef9).

Each entry is `(before, after)` in file order. Undoing every entry in reverse order on the live source must reproduce
Wave 9's exact bytes (`BEFORE_WAVE10_TRANSITION_SHA256`, `BEFORE_WAVE10_STATE_SHA256`).
"""
from __future__ import annotations

import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

BEFORE_WAVE10_TRANSITION_SHA256 = 'd013a90f6c9bf20ac2f4c53e4115be936d655746d833f82ec0ca9b24fe32b454'
CURRENT_TRANSITION_SHA256 = 'c0cdf4ae2b1e7508d4ac0c6228be31538426462773111f42e8d0f8369da13274'
BEFORE_WAVE10_STATE_SHA256 = 'f7ed4ac1eac491d953868ab033eef044284cd7f65b0f605053af8cc7d86953e6'
CURRENT_STATE_SHA256 = 'fa634f6ff76148f8ee6ccf59bd1094a0165805c2e75a5eaf5f41f2e15212a91a'

W24_W20_TRANSITION_DELTA = (
    ('from . import berries   # Gen 3 batch W09 (WIRE-RULINGS I1): status-cure berries, Persim, Leppa (module I1-mod)\nfrom . import future_attack as delayed\n',
     'from . import berries   # Gen 3 batch W09 (WIRE-RULINGS I1): status-cure berries, Persim, Leppa (module I1-mod)\nfrom . import item_transfer   # Gen 3 batch W24 (WIRE-RULINGS M10): Thief, Covet, Recycle, Mail and the lastItem write\nfrom . import future_attack as delayed\n'),
    ('    its last_item write HERE (WIRE-RULINGS W19 restriction 1; M10.R3; wave plan v3.1 wave 10): `result.eaten` is the [B]\n    mask of holders that ate and `result.berry` the eaten item id, on the active of `side`. Until W24 nothing is written\n    (no last_item leaf exists yet); Recycle is not admitted before W24."""\n    del side,result\n    return work\n\n',
     '    its last_item write HERE (WIRE-RULINGS W19 restriction 1; M10.R3; wave plan v3.1 wave 10): `result.eaten` is the [B]\n    mask of holders that ate and `result.berry` the eaten item id, on the active of `side`.\n    Gen 3 batch W24 (site 3): the hook writes last_item = result.berry where result.eaten, called right after the I2 item\n    write with no observer between (the same transition)."""\n    return _w24_record(work,side,result.berry,result.eaten)\n\n\ndef _w24_record(state,side,item_before,consumed):\n    """Gen 3 batch W24 (WIRE-RULINGS M10.R1-R3; reviewer ruling: the SAME consumption state transition): eatItem / useItem\n    set lastItem = the item before clearing it (sim/pokemon.ts:1823-1824, :1864-1865) on `side`\'s active POSITION.\n\n    Each real eat / use site calls this immediately after its own item write, inside the same function and before any\n    observer, with the item it read before that write and its own site-local eaten / used mask (never a union mask), so no\n    later handler sees the cleared item with stale history. Never called for a Knock Off, Thief, Covet, Trick or drag\n    removal (takeItem leaves lastItem alone). Persistent: no switch, faint, Baton Pass or drag writes it."""\n    return state._replace(last_item=item_transfer.record_at(state.last_item,side,item_before,consumed=consumed))\n\n'),
    ('                eligible=result.item!=old_item)\n        for name,value in zip(("item","status","status_counter","confusion_counter"),result):\n',
     '                eligible=result.item!=old_item)\n        _w24_lum_before=_active(state.item,state,side)\n        for name,value in zip(("item","status","status_counter","confusion_counter"),result):\n'),
    ('            state = state._replace(**{name:_set_active(getattr(state,name),state,side,value)})\n        state=state._replace(sleep_skipped=_set_active(state.sleep_skipped,state,side,\n',
     "            state = state._replace(**{name:_set_active(getattr(state,name),state,side,value)})\n        state=_w24_record(state,side,_w24_lum_before,result.item!=_w24_lum_before)   # W24: Lum's eatItem (site 5)\n        state=state._replace(sleep_skipped=_set_active(state.sleep_skipped,state,side,\n"),
    ('        old_status=_active(state.status,state,side)\n        cure=berries.consume_status_berry(table.berries,_active(state.item,state,side),old_status,\n            _active(state.status_counter,state,side),_active(state.confusion_counter,state,side),\n',
     '        old_status=_active(state.status,state,side)\n        _w24_cure_before=_active(state.item,state,side)\n        cure=berries.consume_status_berry(table.berries,_w24_cure_before,old_status,\n            _active(state.status_counter,state,side),_active(state.confusion_counter,state,side),\n'),
    ('            rest_origin=_set_active(state.rest_origin,state,side,_active(state.rest_origin,state,side) & ~slept))\n        slots=_active(state.moves,state,side)\n',
     "            rest_origin=_set_active(state.rest_origin,state,side,_active(state.rest_origin,state,side) & ~slept))\n        state=_w24_record(state,side,_w24_cure_before,cure.eaten)   # W24: a status berry's / Persim's eatItem (site 1)\n        slots=_active(state.moves,state,side)\n"),
    ('        slots=_active(state.moves,state,side)\n        leppa=berries.consume_leppa(table.berries,_active(state.item,state,side),slots,_active(state.pp,state,side),\n            berries.slot_max_pp(table.berries,slots,state.transformed[:,side],state.transform_moves[:,side]),\n',
     '        slots=_active(state.moves,state,side)\n        _w24_leppa_before=_active(state.item,state,side)\n        leppa=berries.consume_leppa(table.berries,_w24_leppa_before,slots,_active(state.pp,state,side),\n            berries.slot_max_pp(table.berries,slots,state.transformed[:,side],state.transform_moves[:,side]),\n'),
    ('            pp=_set_active(state.pp,state,side,leppa.pp))\n        _w09_eaten=_w09_eaten | cure.eaten | leppa.eaten\n',
     "            pp=_set_active(state.pp,state,side,leppa.pp))\n        state=_w24_record(state,side,_w24_leppa_before,leppa.eaten)   # W24: Leppa's eatItem (site 2)\n        _w09_eaten=_w09_eaten | cure.eaten | leppa.eaten\n"),
    ('    state=state._replace(item=_set_active(state.item,state,side,item),boosts=_set_active(state.boosts,state,side,boosts))\n    if _device_public is not None:device_public.white_herb(_device_public,before,state,side,used)\n',
     "    state=state._replace(item=_set_active(state.item,state,side,item),boosts=_set_active(state.boosts,state,side,boosts))\n    state=_w24_record(state,side,_active(before.item,before,side),used)   # W24: White Herb's useItem (site 6)\n    if _device_public is not None:device_public.white_herb(_device_public,before,state,side,used)\n"),
    ('        state.hp[rows,sides,active],eligible=jnp.broadcast_to(jnp.asarray(eligible),(state.hp.shape[0],))[:,None])\n    state=state._replace(item=state.item.at[rows,sides,active].set(item),boosts=state.boosts.at[rows,sides,active].set(boosts))\n    if _device_public is not None:\n',
     "        state.hp[rows,sides,active],eligible=jnp.broadcast_to(jnp.asarray(eligible),(state.hp.shape[0],))[:,None])\n    state=state._replace(item=state.item.at[rows,sides,active].set(item),boosts=state.boosts.at[rows,sides,active].set(boosts),\n        # W24: White Herb's useItem (site 6, the pair form): each position's own pre-write item and own `used` mask.\n        last_item=item_transfer.record_consumption(before.last_item,before.item[rows,sides,active],consumed=used))\n    if _device_public is not None:\n"),
    ('        mid=before._replace(item=jnp.where(own[:,:,None],state.item,before.item),\n            boosts=jnp.where(own[:,:,None,None],state.boosts,before.boosts))\n        r=rows[:,0]\n',
     '        mid=before._replace(item=jnp.where(own[:,:,None],state.item,before.item),\n            boosts=jnp.where(own[:,:,None,None],state.boosts,before.boosts),\n            last_item=jnp.where(own,state.last_item,before.last_item))\n        r=rows[:,0]\n'),
    ('                # The Choice lock follows the current item: the lock site below and the end-of-turn unlock.\n                _trick=(acts & hit & table.items.trick[move] & (_active(work.hp,work,side)>0) & (_active(work.hp,work,foe)>0)\n                    & ((_active(work.substitute_hp,work,foe)==0) | effects.bypass_sub[move])\n',
     "                # The Choice lock follows the current item: the lock site below and the end-of-turn unlock.\n                # Gen 3 batch W24 (g09 section 4.2): Mail on either side refuses Trick's TakeItem (data/items.ts:3766-3769 via\n                # data/moves.ts:19885-19899): -fail, no swap (item_transfer.trick_fails).\n                _trick_reaches=(acts & hit & table.items.trick[move] & (_active(work.hp,work,side)>0) & (_active(work.hp,work,foe)>0)\n                    & ((_active(work.substitute_hp,work,foe)==0) | effects.bypass_sub[move])\n"),
    ('                    & ((_active(work.item,work,side)>0) | (_active(work.item,work,foe)>0)))\n                if _device_public is not None:_device_trick_before=work\n',
     '                    & ((_active(work.item,work,side)>0) | (_active(work.item,work,foe)>0)))\n                _trick_mail=_trick_reaches & item_transfer.trick_fails(table.items,move,_active(work.item,work,side),\n                    _active(work.item,work,foe))\n                _trick=_trick_reaches & ~_trick_mail\n                if _lifecycle_trace:_public_trace=status_callbacks.unknown(_public_trace,_trick_mail)\n                if _device_public is not None:device_public.w24_unprojected(_device_public,_trick_mail)\n                if _device_public is not None:_device_trick_before=work\n'),
    ('                        herb_used=_herb)\n            if table.transform is not None:\n',
     "                        herb_used=_herb)\n                # Gen 3 batch W24 (WIRE-RULINGS M10; g09 section 4.3): Recycle (data/moves.ts:14826-14846; Gen 3's flags are\n                # data/mods/gen4/moves.ts:1122-1125, no snatch). Accuracy true and target self: `acts` alone gates it, as the\n                # other self-target status moves above. onHit fails when the user holds an item or its position's lastItem\n                # is empty; otherwise lastItem = 0 and setItem gives the user that item (item_transfer.recycle), whose Start\n                # runs at once (sim/pokemon.ts:1908-1910): a restored White Herb is used on a negative stage there, writing\n                # lastItem again (site 6). No other Gen 3 item's Start acts; a restored berry waits for its own trigger.\n                _recycle=item_transfer.recycle(table.items,move,_active(work.item,work,side),work.last_item[rows,side],\n                    eligible=acts)\n                work=work._replace(item=_set_active(work.item,work,side,_recycle.item),\n                    last_item=work.last_item.at[rows,side].set(_recycle.last_item))\n                if _lifecycle_trace:_public_trace=status_callbacks.unknown(_public_trace,_recycle.restored|_recycle.failed)\n                if _device_public is not None:device_public.w24_unprojected(_device_public,_recycle.restored|_recycle.failed)\n                work,_recycle_herb=_white_herb(work,table,side,_recycle.restored,_device_public=_device_public)\n                if _lifecycle_trace:_public_trace=status_callbacks.unknown(_public_trace,_recycle_herb)\n            if table.transform is not None:\n"),
    ('                device_public.knock_off(_device_public,_device_knock_before,work,foe,_knocked)\n        if table.absorption is not None:\n',
     "                device_public.knock_off(_device_public,_device_knock_before,work,foe,_knocked)\n            # Gen 3 batch W24 (WIRE-RULINGS M10.R4-R5; g09 section 4.1): Thief and Covet (data/moves.ts:19318-19333, :3111-3127;\n            # Gen 3 Thief data/mods/gen5/moves.ts:926-930, Gen 3 Covet data/mods/gen3/moves.ts:184-187, NO contact flag)\n            # take at AfterHit, the Knock Off gate's AfterHit above: after the secondaries and before DamagingHit, for a\n            # damaged non-Substitute target with the attacker still up; a target KO'd by the hit still loses its item. The\n            # attacker must hold nothing; Sticky Hold blocks (-activate, gen4 abilities.ts); Mail lets them through\n            # (item_transfer.take). takeItem never writes lastItem. setItem runs the received item's Start at once (a\n            # received White Herb is used on a negative stage); a received Choice Band locks at this move's AfterMove\n            # (data/mods/gen4/items.ts:33-39) onto the ORIGINAL caller's move, as the lock site above.\n            _take=item_transfer.take(table.items,move,_active(work.item,work,side),_active(work.item,work,foe),\n                _active(work.ability,work,foe),_active(work.hp,work,side),after_hit=acts & hit & ~immune & ~hits_sub)\n            work=work._replace(item=_set_active(work.item,work,side,_take.user_item))\n            work=work._replace(item=_set_active(work.item,work,foe,_take.target_item))\n            if _lifecycle_trace:_public_trace=status_callbacks.unknown(_public_trace,_take.taken|_take.sticky_blocked)\n            if _device_public is not None:\n                device_public.reveal_ability(_device_public,work,foe,_take.sticky_blocked)\n                device_public.w24_unprojected(_device_public,_take.taken)\n            work,_take_herb=_white_herb(work,table,side,_take.taken,_device_public=_device_public)\n            if _lifecycle_trace:_public_trace=status_callbacks.unknown(_public_trace,_take_herb)\n            _take_locked=_active(work.choice_move,work,side)\n            _take_lock=(_take.taken & caller_acts & (caller_move!=table.struggle)\n                & table.items.choice_band[_active(work.item,work,side)] & (_take_locked==0))\n            work=work._replace(choice_move=_set_active(work.choice_move,work,side,jnp.where(_take_lock,caller_move,_take_locked)))\n        if table.absorption is not None:\n"),
    ('                    device_public.reveal_item(_device_public,work,side,_active(work.item,work,side),eligible & heal_event & (healed>hp))\n                item,boosts=held.consume_pinch(table.items,_active(work.item,work,side),\n                    _active(work.boosts,work,side),hp,_active(work.max_hp,work,side),\n',
     '                    device_public.reveal_item(_device_public,work,side,_active(work.item,work,side),eligible & heal_event & (healed>hp))\n                _w24_pinch_before=_active(work.item,work,side)\n                item,boosts=held.consume_pinch(table.items,_w24_pinch_before,\n                    _active(work.boosts,work,side),hp,_active(work.max_hp,work,side),\n'),
    ('                    boosts=_set_active(work.boosts,work,side,boosts))\n                # Gen 3 batch W19 (WIRE-RULINGS "W19: I2"; X7 position 17): Oran, Sitrus and the five flavour berries in the\n',
     '                    boosts=_set_active(work.boosts,work,side,boosts))\n                work=_w24_record(work,side,_w24_pinch_before,item!=_w24_pinch_before)   # W24: a pinch berry\'s eatItem (site 4)\n                # Gen 3 batch W19 (WIRE-RULINGS "W19: I2"; X7 position 17): Oran, Sitrus and the five flavour berries in the\n'),
    ("                    _public_trace=status_callbacks.unknown(_public_trace,_w19.eaten)\n                # Gen 3 batch W20 (I3, provisional until W18+W24): Lansat and Starf, the same residual 10/4 handler slot\n                # (held_extra.consume_pinch_extra). Kept provisional (_w20_item_pick=None, Starf uneaten) while W20's\n                # fragment refuses all holders and before W18/W24 + planner item_pick Starf cut land.\n                if table.held_extra is not None:\n",
     "                    _public_trace=status_callbacks.unknown(_public_trace,_w19.eaten)\n                # Gen 3 batch W20 (I3, unrefused now that W18 FOCUS_ENERGY, W19 item_pick and W24 last_item are all wired):\n                # Lansat and Starf, the same residual 10/4 handler slot (held_extra.consume_pinch_extra). Starf reads W19's\n                # item_pick stream (replayed on resume); every real eat writes last_item (W24 site 9).\n                if table.held_extra is not None:\n"),
    ('                if table.held_extra is not None:\n                    _w20_item_pick=None\n                    _w20=held_rules.consume_pinch_extra(table.held_extra,_active(work.item,work,side),\n                        _active(work.boosts,work,side),_active(work.volatile,work,side),hp,_active(work.max_hp,work,side),\n',
     '                if table.held_extra is not None:\n                    _w20_item_before=_active(work.item,work,side)\n                    _w20=held_rules.consume_pinch_extra(table.held_extra,_w20_item_before,\n                        _active(work.boosts,work,side),_active(work.volatile,work,side),hp,_active(work.max_hp,work,side),\n'),
    ('                        _active(work.boosts,work,side),_active(work.volatile,work,side),hp,_active(work.max_hp,work,side),\n                        _w20_item_pick,eligible=eligible & heal_event)\n                    work=work._replace(item=_set_active(work.item,work,side,_w20.item),\n',
     '                        _active(work.boosts,work,side),_active(work.volatile,work,side),hp,_active(work.max_hp,work,side),\n                        item_pick_draws[rows,side],eligible=eligible & heal_event)\n                    work=work._replace(item=_set_active(work.item,work,side,_w20.item),\n'),
    ('                        volatile=_set_active(work.volatile,work,side,_w20.volatile))\n                    if _lifecycle_trace:   # no FULL callback for these eats: the frame is refused, never silently admitted\n',
     "                        volatile=_set_active(work.volatile,work,side,_w20.volatile))\n                    work=_w24_record(work,side,_w20_item_before,_w20.eaten)   # W20 + W24: Lansat / Starf eatItem (site 9)\n                    if _device_public is not None:\n                        device_public.volatile(_device_public,work,side,'focusenergy',\n                            (_active(work.volatile,work,side)&jnp.uint32(FOCUS_ENERGY))!=0,_w20.focus_started)\n                    if _lifecycle_trace:   # no FULL callback for these eats: the frame is refused, never silently admitted\n"),
)

W24_STATE_DELTA = (
    ('    crit_third_draws: jax.Array        # [B,2,6] int32, saved ChanceInputs.crit_third while suspended; 0 otherwise\n\n',
     "    crit_third_draws: jax.Array        # [B,2,6] int32, saved ChanceInputs.crit_third while suspended; 0 otherwise\n    # Gen 3 batch W24 (WIRE-RULINGS M10.R1-R3; docs/gen3/g09_item_state.md section 2, amended). Appended after W18's\n    # crit_third_draws (wave-10 integration on the complete Wave 9 layout). No consumer reads it by position.\n    # Showdown's pokemon.lastItem of the Pokemon in each ACTIVE POSITION, as a frozen engine item id (0 = none). Written only\n    # at a real eatItem / useItem site, from that site's pre-write item and its own mask, inside the same state transition\n    # (item_transfer.record_consumption; never on a Knock Off, Thief, Covet, Trick or switch-in strip). Recycle restores it\n    # and clears it. Kept by the position through switching, faint replacement, phazing and Baton Pass (Gen 3 moves it to\n    # the incoming Pokemon, sim/battle-actions.ts:145-150): no departure, faint or Baton handler touches it. PERSISTENT\n    # state, not turn-local.\n    last_item: jax.Array               # [B,2] int32, item id of the position's lastItem; 0 = none\n\n"),
    ('        held_extra_draws=jnp.zeros((b,2,15),jnp.int32),\n        crit_third_draws=jnp.zeros((b,2,6),jnp.int32))\n\n',
     '        held_extra_draws=jnp.zeros((b,2,15),jnp.int32),\n        crit_third_draws=jnp.zeros((b,2,6),jnp.int32),\n        last_item=side())\n\n'),
)


def sha256(text: str) -> str:
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def undo(text: str, delta) -> str:
    for before, after in reversed(delta):
        if text.count(after) != 1:
            raise AssertionError(f'wave-10 edit not found exactly once: {after.splitlines()[0]!r}')
        text = text.replace(after, before, 1)
    return text


def live(name: str) -> str:
    from tests.gpu_engine_gen3_wave11_delta import before_wave11_state, before_wave11_transition
    if name == 'transition.py':
        return before_wave11_transition()
    if name == 'state.py':
        return before_wave11_state()
    return (ROOT / 'gpu_engine' / name).read_text(encoding='utf-8')


def _restored(text: str, delta, expected: str, label: str) -> str:
    out = undo(text, delta)
    got = sha256(out)
    if got != expected:
        raise AssertionError(f'{label}: undoing wave 10 gave {got}, expected Wave 9 {expected}')
    return out


def before_wave10_transition() -> str:
    """Wave 9's exact transition.py: live source with Wave 10 edits undone, identity asserted."""
    return _restored(live('transition.py'), W24_W20_TRANSITION_DELTA, BEFORE_WAVE10_TRANSITION_SHA256, 'transition.py')


def before_wave10_state() -> str:
    """Wave 9's exact state.py: live source with Wave 10 edits undone, identity asserted."""
    return _restored(live('state.py'), W24_STATE_DELTA, BEFORE_WAVE10_STATE_SHA256, 'state.py')
