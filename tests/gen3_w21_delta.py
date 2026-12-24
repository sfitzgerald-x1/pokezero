"""Gen 3 batch W21's declared source deltas of gpu_engine/transition.py and gpu_engine/state.py (WIRE-RULINGS X24).

Each (current, previous) pair reverses one W21 edit. The two delta tests bind the resulting W17 sources
to their measured identities before reversing earlier waves.
"""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

GEN3_W21_TRANSITION_DELTA = (
    # _speeds: Macho Brace and Quick Claw.
    ('''    if table.held_extra is not None:
        # Gen 3 batch W21 (WIRE-RULINGS I4.R3, P8): Macho Brace inside the one ModifySpe chain and Quick Claw's 65535 for a
        # holder, alive or fainted, while quick_claw_draw is 0 (held_extra.action_speed; data/mods/gen3/scripts.ts:36-47),
        # with the CURRENT items. No activation line exists. Without either item it equals the composition below.
        doubled = jnp.zeros(speed.shape,bool)
        if table.entry is not None:
            ability = state.ability[rows,sides,state.active]
            weather = state.weather
            if table.weather is not None:
                weather = climate.effective(table.weather,weather,ability,state.hp[rows,sides,state.active])
            doubled = arrival.speed_modifier(table.entry,ability,weather[:,None],1) == 2
        return held_rules.action_speed(table.held_extra,state.item[rows,sides,state.active],speed,doubled=doubled,
            paralyzed=status == m.PAR,quick_claw_draw=state.quick_claw_draw[:,None],
            alive=state.hp[rows,sides,state.active] > 0,fainted_speed=stats[...,5])
''', ''),
    # ChanceInputs: the two appended streams.
    ('''    # Gen 3 batch W21 (WIRE-RULINGS I4.R3/R5, P8): battle.quickClawRoll, one uniform [0,5) per battle and turn (lucky at 0),
    # salt 3464101 (held_extra.quick_claw_chance). Read only on a step that answers a move request.
    quick_claw: jax.Array | None = None  # [B]; None means the value sample_chance_inputs draws
    # Gen 3 batch W21 (WIRE-RULINGS I4.R5, P9, X22): the held_extra stream, salt 4242640, column bounds
    # held_extra.HELD_EXTRA_BOUNDS. The ACTING side's row: 0-5 King's Rock hits 1-6, 6-11 its target's Focus Band hits 1-6;
    # the holder's own row: 12 a delayed impact (W08), 13 its confusion self-hit, 14 its kick crash (W17).
    held_extra: jax.Array | None = None  # [B,2,15]; None means the value sample_chance_inputs draws
''', ''),
    ('''    'effect','shed_skin','random_power','residual_ties','multihit','delayed_accuracy','lock_fatigue','item_pick',
    'quick_claw','held_extra')
''', '''    'effect','shed_skin','random_power','residual_ties','multihit','delayed_accuracy','lock_fatigue','item_pick')
'''),
    ('''        item_pick=item_pick_chance(keys),
        quick_claw=held_rules.quick_claw_chance(keys),held_extra=held_rules.held_extra_chance(keys))
''', '''        item_pick=item_pick_chance(keys))
'''),
    ('''    # W06's lock_fatigue [B,2] (bound LOCK_FATIGUE_BOUND), W19's item_pick [B,2] (bound ITEM_PICK_BOUND), and W21's
    # quick_claw [B] and held_extra [B,2,15], optional like effect / shed_skin / random_power / residual_ties; no bounds
    # table exists here for any stream, so only the shape is checked.
    shapes = dict(draws=(batch,2,12),phazing=(batch,2),secondary=(batch,2),sleep_talk=(batch,2),entry_ties=(batch,2),
        initial_tie=(batch,),effect=(batch,2,5),shed_skin=(batch,2),random_power=(batch,2),residual_ties=(batch,8),
        multihit=(batch,2,multihit_rules.MULTIHIT_WIDTH),delayed_accuracy=(batch,2),lock_fatigue=(batch,2),item_pick=(batch,2),
        quick_claw=(batch,),held_extra=(batch,2,held_rules.HELD_EXTRA_WIDTH))
''', '''    # W06's lock_fatigue [B,2] (bound LOCK_FATIGUE_BOUND) and W19's item_pick [B,2] (bound ITEM_PICK_BOUND), optional like
    # effect / shed_skin / random_power / residual_ties; no bounds table exists here for any stream, so only the shape is checked.
    shapes = dict(draws=(batch,2,12),phazing=(batch,2),secondary=(batch,2),sleep_talk=(batch,2),entry_ties=(batch,2),
        initial_tie=(batch,),effect=(batch,2,5),shed_skin=(batch,2),random_power=(batch,2),residual_ties=(batch,8),
        multihit=(batch,2,multihit_rules.MULTIHIT_WIDTH),delayed_accuracy=(batch,2),lock_fatigue=(batch,2),item_pick=(batch,2))
'''),
    # Resume.
    ('''    # Gen 3 batch W21 (I4.R5, P9): the held_extra stream, the same way. quick_claw (I4.R3, P8) is one battle-wide roll per
    # turn: fresh only on a step that answers a move request, else the saved draw (a resumed turn, replacement choices).
    held_extra_draws=chance_inputs.held_extra
    if held_extra_draws is None:held_extra_draws=held_rules.held_extra_chance(splits[:,1])
    held_extra_draws=jnp.where(resuming[:,None,None],state.held_extra_draws,held_extra_draws)
    quick_claw_draw=chance_inputs.quick_claw
    if quick_claw_draw is None:quick_claw_draw=held_rules.quick_claw_chance(splits[:,1])
    quick_claw_draw=held_rules.turn_quick_claw_draw(state.quick_claw_draw,quick_claw_draw,ordinary_turn=live & ~replacement)
''', ''),
    ('''    # Gen 3 batch W21: installed AFTER initialize, so a lead entry resolved inside this step still sees -1 (I4.R3).
    work=work._replace(quick_claw_draw=quick_claw_draw)
''', ''),
    # Pursuit's interception.
    ('''                sleep_roll=effect_draws[:,side,2],_reveal_masks=True,   # tier D: an Effect Spore sleep's 2+effect[s][2]
                held_row=held_extra_draws[:,side])   # Gen 3 batch W21 (I4.R4): Focus Band hit 1, then Shell Bell
            _w21_pursuit_band,_w21_pursuit_bell=(_contact_reveals[2:] if len(_contact_reveals)==4
                else (jnp.zeros_like(used),jnp.zeros_like(used)))
''', '''                sleep_roll=effect_draws[:,side,2],_reveal_masks=True)   # tier D: an Effect Spore sleep's 2+effect[s][2]
'''),
    ('''                    _w21_pursuit_band,jnp.where(_sp_sub,''', '''                    jnp.zeros_like(used),jnp.where(_sp_sub,'''),
    ('''                    _w21_pursuit_band,jnp.where(_lw_sub,''', '''                    jnp.zeros_like(used),jnp.where(_lw_sub,'''),
    ('''                # Gen 3 batch W21: -heal|USER|..|[from] item: Shell Bell names the item (public_items INLINE); Focus Band's
                # -activate|..|item: Focus Band does not (no -enditem and no [from] item tag), so nothing is revealed there.
                device_public.reveal_item(_device_public,work,side,_active(work.item,work,side),_w21_pursuit_bell)
                device_public.hp_line(_device_public,work,side,_w21_pursuit_bell,source_class=device_public.HP_ACTION)
''', ''),
    # The confusion self-hit.
    ('''        _w21_confusion_band = jnp.zeros_like(eligible)
        if table.held_extra is not None:
            # Gen 3 batch W21 (WIRE-RULINGS I4.R1): the self-hit is Move damage (data/mods/gen4/conditions.ts:77-84), so the
            # holder's own Focus Band can leave it at 1 HP (its own row's column 13). Nothing then faints, so the queue is
            # not cancelled below. `enduring` is the holder's own Endure this turn, which would cap the hit first.
            _w21_confusion_band = held_rules.focus_band_event(table.held_extra,_active(work.item,work,side),hp,confusion_damage,
                held_rules.focus_band_confusion_roll(held_extra_draws[rows,side]),enduring=enduring[rows,side],
                eligible=eligible & before.confusion_self_hit).activated
            if _lifecycle_trace:_public_trace=status_callbacks.unknown(_public_trace,_w21_confusion_band)
        hp = jnp.where(eligible & before.confusion_self_hit,
            jnp.maximum(_w21_confusion_band.astype(hp.dtype), hp - confusion_damage), hp)
''', '''        hp = jnp.where(eligible & before.confusion_self_hit, jnp.maximum(0, hp - confusion_damage), hp)
'''),
    # W06 Bide self-target release accuracy and Focus Band.
    ('''            if table.held_extra is None:
                _w06_self_hit=m.accuracy_hit(jnp.full_like(move,100),_w06_self_boosts[:,5],_w06_self_boosts[:,6],chance[:,6],
                    hustle=_w06_self_hustle,compound_eyes=_w06_self_eyes,sand_veil=_w06_self_veil)
            else:
                _w06_self_hit=held_rules.accuracy_hit(table.held_extra,_active(work.item,work,side),jnp.full_like(move,100),
                    _w06_self_boosts[:,5],_w06_self_boosts[:,6],chance[:,6],
                    hustle=_w06_self_hustle,compound_eyes=_w06_self_eyes,sand_veil=_w06_self_veil)
''', '''            _w06_self_hit=m.accuracy_hit(jnp.full_like(move,100),_w06_self_boosts[:,5],_w06_self_boosts[:,6],chance[:,6],
                hustle=_w06_self_hustle,compound_eyes=_w06_self_eyes,sand_veil=_w06_self_veil)
'''),
    ('''            _w06_self_cap=_w06_self_hp
            if table.held_extra is not None:
                # Gen 3 batch W21 x W06: Focus Band on self-source Bide release (Move damage on the holder, hit 1).
                _w06_self_band=held_rules.focus_band_event(table.held_extra,_active(work.item,work,side),_w06_self_hp,
                    _w06_bide.damage,held_rules.focus_band_roll(1,held_extra_draws[rows,side]),
                    enduring=enduring[rows,side],eligible=_w06_self & _w06_self_hit & ~_w06_self_immune).activated
                _w06_self_cap=jnp.where(_w06_self_band,held_rules.capacity(_w06_self_hp,focus_band=True),_w06_self_cap)
            _w06_self_dealt=jnp.where(_w06_self & _w06_self_hit & ~_w06_self_immune,
                jnp.minimum(_w06_self_cap,_w06_bide.damage),0)
''', '''            _w06_self_dealt=jnp.where(_w06_self & _w06_self_hit & ~_w06_self_immune,
                jnp.minimum(_w06_self_hp,_w06_bide.damage),0)
'''),
    # The move: King's Rock's item at ModifyMove, accuracy, Focus Band on hit 1.
    ('''        # Gen 3 batch W21 (WIRE-RULINGS I4.R2, X18): King's Rock is appended at ModifyMove from the user's item then, once per
        # move: an item lost or gained later in the move changes nothing. Shell Bell reads the item after the move instead.
        _w21_rock_item=_active(work.item,work,side)
        _w21_row=held_extra_draws[rows,side]
''', ''),
    ('''        if table.held_extra is None:
            hit = m.accuracy_hit(accuracy, attack_boosts[:, 5], _w11_evasion,
                chance[:,6],always_hit=always_hit,hustle=hustle_accuracy,
                compound_eyes=compound_eyes,sand_veil=sand_veil)
        else:
            # Gen 3 batch W21 (X19): the target's current Bright Powder / Lax Incense; no item is mechanics.accuracy_hit.
            hit = held_rules.accuracy_hit(table.held_extra,_active(work.item,work,foe),accuracy,attack_boosts[:, 5],
                _w11_evasion,chance[:,6],always_hit=always_hit,hustle=hustle_accuracy,
                compound_eyes=compound_eyes,sand_veil=sand_veil)
''', '''        hit = m.accuracy_hit(accuracy, attack_boosts[:, 5], _w11_evasion,
            chance[:,6],always_hit=always_hit,hustle=hustle_accuracy,
            compound_eyes=compound_eyes,sand_veil=sand_veil)
'''),
    ('''            if table.held_extra is None:
                _w06_bide_hit=m.accuracy_hit(accuracy,attack_boosts[:,5],_self_evasion,chance[:,6],always_hit=_self_always_hit,
                    hustle=hustle_accuracy,compound_eyes=compound_eyes,sand_veil=_w06_bide_veil)
            else:
                _w06_bide_hit=held_rules.accuracy_hit(table.held_extra,_active(work.item,work,side),accuracy,attack_boosts[:,5],
                    _self_evasion,chance[:,6],always_hit=_self_always_hit,hustle=hustle_accuracy,compound_eyes=compound_eyes,
                    sand_veil=_w06_bide_veil)
''', '''            _w06_bide_hit=m.accuracy_hit(accuracy,attack_boosts[:,5],_self_evasion,chance[:,6],always_hit=_self_always_hit,
                hustle=hustle_accuracy,compound_eyes=compound_eyes,sand_veil=_w06_bide_veil)
'''),
    ('before Focus Band (-40; Gen 3 batch W21, below). It', 'before Focus Band (-40; refused with these moves, ported/m11a.json). It'),
    ('''        _w21_band=jnp.zeros_like(acts)
        if table.held_extra is not None:
            # Gen 3 batch W21 (WIRE-RULINGS I4.R2/R5, X19): Focus Band's -40 Damage handler on hit 1, after Endure (-10) and
            # False Swipe (-20): it sees the capped relay and is not reached by a relay of 0 (a 1-HP target of either).
            _w21_relay,_w21_reached=damage,jnp.ones_like(acts)
            if table.formula_moves is not None:
                _w21_relay=jnp.where(table.formula_moves.false_swipe[move],_false_swipe.damage,damage)
                _w21_reached=~table.formula_moves.false_swipe[move] | _false_swipe.focus_band_reached
            _w21_band=held_rules.focus_band_event(table.held_extra,_active(work.item,work,foe),hp,_w21_relay,
                held_rules.focus_band_roll(1,_w21_row),enduring=enduring[rows,foe],substitute_hit=hits_sub,
                eligible=acts & hit & ~immune & _w21_reached).activated
            capacity=jnp.where(_w21_band,held_rules.capacity(hp,focus_band=True),capacity)
            # An activation has no public-tape owner: UNKNOWN (fail closed), like a False Swipe cap.
            if _lifecycle_trace:_public_trace=status_callbacks.unknown(_public_trace,_w21_band)
''', ''),
    ('''                    (acts & hit & ~hits_sub & enduring[rows,foe] & (damage>=hp)) | _w21_band,jnp.where(hits_sub,0,dealt),hp,foe_hp,num,den,
                    acts & hit & (dealt>0),hit_by=''',
     '''                    acts & hit & ~hits_sub & enduring[rows,foe] & (damage>=hp),jnp.where(hits_sub,0,dealt),hp,foe_hp,num,den,
                    acts & hit & (dealt>0),hit_by='''),
    ('''                    (acts & hit & ~hits_sub & enduring[rows,foe] & (damage>=hp)) | _w21_band,jnp.where(hits_sub,0,dealt),hp,foe_hp,num,den,
                    acts & hit & (dealt>0),sub_before=''',
     '''                    acts & hit & ~hits_sub & enduring[rows,foe] & (damage>=hp),jnp.where(hits_sub,0,dealt),hp,foe_hp,num,den,
                    acts & hit & (dealt>0),sub_before='''),
    ('''            # Gen 3 batch W21: a Focus Band activated at 1 HP relays 0, which stops the event before those -101 handlers.
            _taken &= ~(_w21_band & (hp==1))
''', ''),
    # Shell Bell's total and King's Rock's per-hit flinch.
    ('''        # Gen 3 batch W21 (I4.R4): the real HP the target lost to this move, over all its hits, for Shell Bell.
        _w21_total=jnp.where(acts & hit & ~immune & ~hits_sub,dealt,0)

        def _w21_kings_rock(work,h,ran,sub_h):
            """Gen 3 batch W21 (I4.R2, X22): King's Rock's own 10% flinch secondary of hit `h` (1-based, static), pushed
            last, so after the move's own secondaries. Its roll is this hit's column of the acting side's held_extra row,
            never the move's secondary roll. Flinch is private: no line is written. Returns (work, flinched)."""
            if table.held_extra is None or table.secondary is None:return work,jnp.zeros_like(acts)
            _ability=_active(work.ability,work,foe);_bits=_active(work.volatile,work,foe)
            _flinched=held_rules.kings_rock_event(table.held_extra,_w21_rock_item,move,held_rules.kings_rock_roll(h,_w21_row),
                serene_grace=table.secondary.grace[_active(work.ability,work,side)],eligible=ran,
                target_alive=_active(work.hp,work,foe)>0,shield_dust=table.secondary.dust[_ability],substitute_hit=sub_h,
                inner_focus=table.secondary.inner_focus[_ability],focus_punch=(_bits & FOCUS_PUNCH)!=0,
                bide_release=_w06_release).flinched
            return work._replace(volatile=_set_active(work.volatile,work,foe,
                jnp.where(_flinched,_bits | jnp.uint32(FLINCH),_bits))),_flinched

''', ''),
    # W17 x W21 kick crash Focus Band (column 14).
    ('''            # Gen 3 batch W06 + W17 + W21 (WIRE-RULINGS M03.R7, R9; I4.R1/R5; X25): Focus Band's crash roll (column 14,
            # holder's own row) runs at priority -40 on the Move-effect crash Damage event, before Bide's -101 handler.
            _w21_crash_band=jnp.zeros_like(_w17_crash.applies)
            if table.held_extra is not None:
                _w21_crash_band=held_rules.focus_band_event(table.held_extra,_active(work.item,work,side),_crash_hp,
                    _w17_crash.amount,held_rules.focus_band_crash_roll(held_extra_draws[rows,side]),
                    enduring=enduring[rows,side],eligible=_w17_crash.applies).activated
                if _lifecycle_trace:_public_trace=status_callbacks.unknown(_public_trace,_w21_crash_band)
            work=_lock_kick_crash(work,side,table,_w17_crash,focus_band=_w21_crash_band,user_hp=_crash_hp)
            _crash_new=jnp.where(_w17_crash.applies,
                jnp.maximum(_w21_crash_band.astype(_crash_hp.dtype),_crash_hp-_w17_crash.amount),_crash_hp)
            work=work._replace(hp=_set_active(work.hp,work,side,_crash_new))
            if _device_public is not None:
                device_public.hp_line(_device_public,work,side,_w17_crash.applies & ~(_w21_crash_band & (_crash_hp==1)),
                    source_class=device_public.HP_ACTION)
''', '''            # Gen 3 batch W06 + W17 (WIRE-RULINGS M03.R7, R9; X25): wire W06's Bide crash seam with this CrashEvent.
            # Its `applies` (a 0-HP crash included), not a positive HP loss, is the Damage event a Bide accumulator sees.
            # Focus Band's crash roll is W21's: ported/m11d.json refuses Focus Band with kicks until then.
            work=_lock_kick_crash(work,side,table,_w17_crash,focus_band=jnp.zeros_like(_w17_crash.applies),user_hp=_crash_hp)
            _crash_new=jnp.where(_w17_crash.applies,jnp.maximum(0,_crash_hp-_w17_crash.amount),_crash_hp)
            work=work._replace(hp=_set_active(work.hp,work,side,_crash_new))
            if _device_public is not None:
                device_public.hp_line(_device_public,work,side,_w17_crash.applies,source_class=device_public.HP_ACTION)
'''),
    # Bonemerang's second hit.
    ('''            # Gen 3 batch W21: hit 1's King's Rock on a move that goes on to a second hit; a move that stops after hit 1
            # takes it at the post-move secondaries below, which then read hit 1's column.
            work,_w21_flinch=_w21_kings_rock(work,1,_second,hits_sub)
            if _lifecycle_trace:_public_trace=status_callbacks.unknown(_public_trace,_w21_flinch)
''', ''),
    ('''            if table.held_extra is not None:
                # Gen 3 batch W21: Focus Band on hit 2, its own column and the CURRENT item and HP.
                _w21_band2=held_rules.focus_band_event(table.held_extra,_active(work.item,work,foe),_hp1,damage2,
                    held_rules.focus_band_roll(2,_w21_row),enduring=enduring[rows,foe],substitute_hit=_sub2,
                    eligible=_second).activated
                _capacity2=jnp.where(_w21_band2,held_rules.capacity(_hp1,focus_band=True),_capacity2)
''', ''),
    ('''            _w21_total=_w21_total+jnp.where(_second & ~_sub2,_dealt2,0)
            work,_w21_flinch=_w21_kings_rock(work,2,_second,_sub2)
            if _lifecycle_trace:_public_trace=status_callbacks.unknown(_public_trace,_w21_flinch)
''', ''),
    # The W17 hit loop.
    ('            # / Focus Band (W21, held_extra col 5+h); then', '            # (Focus Band is refused, ported/m01.json); then'),
    ('''Shell Bell
            # reads it, W21);''', '''Shell Bell is
            # W21's and refused here);'''),
    ('''                    # Gen 3 batch W21: King's Rock after the move's own secondary (Twineedle is not on its list; Beat Up
                    # hit 6 reads column 5). The lane is already UNKNOWN on the lifecycle tape.
                    work,_=_w21_kings_rock(work,h,ran,sub_h)
''', ''),
    ('''                # Gen 3 batch W21 (X22): Focus Band per hit, column 5+h, with the CURRENT item and HP (X18).
                _w21_band_h=held_rules.focus_band_event(table.held_extra,_active(work.item,work,foe),_w05_hp,_w05_damage,
                    held_rules.focus_band_roll(_w05_h,_w21_row),enduring=enduring[rows,foe],substitute_hit=_w05_hits_sub,
                    eligible=_w05_run & ((_w05_num!=0) | _beat_up)).activated
                _w05_capacity=jnp.where(_w21_band_h,held_rules.capacity(_w05_hp,focus_band=True),_w05_capacity)
''', ''),
    ('            _w21_total=jnp.where(_w05_move,_w05_total_damage,_w21_total)\n', ''),
    # After the move: hit 1's King's Rock of a one-hit move, then Shell Bell after recoil.
    ('''            # Gen 3 batch W21: hit 1's King's Rock of every move that stopped after one hit, last of its secondaries and
            # before AfterHit (Knock Off). W05 lanes and a completed second hit had theirs per hit above.
            _w21_single=acts & hit & ~immune & ~_w05_move
            if table.damage_moves is not None:_w21_single&=~_second
            work,_w21_flinch=_w21_kings_rock(work,1,_w21_single,hits_sub)
            if _lifecycle_trace:_public_trace=status_callbacks.unknown(_public_trace,_w21_flinch)
''', ''),
    ('''            # Focus Band at 1 HP preserves DamagingHit even when it caps damage at zero.
            thawed = (((dealt > 0) | _w21_band) & ~hits_sub & table.absorption.fire_thaws[move]
''', '''            thawed = ((dealt > 0) & ~hits_sub & table.absorption.fire_thaws[move]
'''),
    ('''        if table.held_extra is not None:
            # Gen 3 batch W21 (WIRE-RULINGS I4.R4, X18): Shell Bell at AfterMoveSecondarySelf (data/items.ts:5682-5687), with
            # the user's CURRENT item and its HP after recoil: max(1, total // 8) of the HP the target lost over all hits,
            # nothing at 0 HP or full HP. It is a plain heal: Liquid Ooze answers only drain and Leech Seed effects.
            # Bide's release runs inside BeforeMove (bide_release=_w06_release), so no AfterMoveSecondarySelf runs.
            _w21_bell_hp,_w21_bell=held_rules.shell_bell(table.held_extra,_active(work.item,work,side),_w21_total,
                _active(work.hp,work,side),_active(work.max_hp,work,side),eligible=acts & hit & ~immune,
                bide_release=_w06_release)
            work=work._replace(hp=_set_active(work.hp,work,side,_w21_bell_hp))
            hp=jnp.where(_w21_bell,_w21_bell_hp,hp)
            if _lifecycle_trace:_public_trace=status_callbacks.unknown(_public_trace,_w21_bell)
            if _device_public is not None:
                device_public.reveal_item(_device_public,work,side,_active(work.item,work,side),_w21_bell)
                device_public.hp_line(_device_public,work,side,_w21_bell,source_class=device_public.HP_ACTION)
''', ''),
    # The residual's registered Speed guards.
    ('''    # Gen 3 batch W21 (WIRE-RULINGS I4.R4): the registered residual guards know the queue's Speeds when each is a live Speed
    # up to the 10000 cap or Quick Claw's 65535, and distinct unless both holders are lucky (the frozen tie coin orders them).
    _w21_lucky_speed = end_speed==held_rules.QUICK_CLAW_SPEED
    _w21_speeds_known = (jnp.all((end_speed>0)&((end_speed<=held_rules.SPEED_CAP)|_w21_lucky_speed),axis=1)
        & ((end_speed[:,0]!=end_speed[:,1]) | jnp.all(_w21_lucky_speed,axis=1)))
''', ''),
    ('            _status_cached_speed_ok=(_w21_speeds_known\n',
     '''            _status_cached_speed_ok=(jnp.all((end_speed>0)&(end_speed<=10000),axis=1)
                & (end_speed[:,0]!=end_speed[:,1])
'''),
    ('            _leftovers_cached_speed_ok=(_w21_speeds_known\n',
     '''            _leftovers_cached_speed_ok=(jnp.all((end_speed>0)&(end_speed<=10000),axis=1)
                & (end_speed[:,0]!=end_speed[:,1])
'''),
    # W08 x W21 delayed impact Focus Band (column 12).
    ('''            # Gen 3 batch W21 x W08 (I4.R1/R5): Focus Band on the delayed impact (column 12, landing target's own row;
            # Endure skips futuremove, so enduring=False; Substitute hits do not run Damage, so eligible=_w08_r.hits_mon).
            _w08_band=held_rules.focus_band_event(table.held_extra,_active(work.item,work,side),_w08_hp,_w08_r.mon_damage,
                held_rules.focus_band_delayed_roll(held_extra_draws[rows,side]),enduring=jnp.zeros_like(_w08_live),
                substitute_hit=jnp.zeros_like(_w08_live),eligible=_w08_r.hits_mon).activated
            _w08_cap=jnp.where(_w08_band,held_rules.capacity(_w08_hp,focus_band=True),_w08_hp)
            _w08_dealt=jnp.where(_w08_r.hits_mon,jnp.minimum(_w08_cap,_w08_r.mon_damage),0)
''', '''            _w08_dealt=jnp.where(_w08_r.hits_mon,jnp.minimum(_w08_hp,_w08_r.mon_damage),0)
'''),
    # Suspension save.
    ('''    # Gen 3 batch W21 (P9, X28): and of the held_extra stream, zero otherwise. quick_claw_draw is not reset here (P8): the
    # turn's roll stays until the next step that answers a move request.
    work = work._replace(held_extra_draws=jnp.where(defer_residual[:,None,None],held_extra_draws,0))
''', ''),
)

GEN3_W21_STATE_FIELDS = ('quick_claw_draw', 'held_extra_draws')
GEN3_W21_STATE_DELTA = (
    ('''    # Gen 3 batch W21 (WIRE-RULINGS I4.R3/R5, P8; g13_nature_quick_claw.md section 2): battle.quickClawRoll, one roll per
    # battle and turn. -1 (held_extra.NO_QUICK_CLAW_ROLL) until the first step that answers a move request, so lead entry
    # never sees a lucky roll; 0 is lucky, 1-4 are not. It is replaced only by such a step and is NOT zeroed when a turn
    # ends: a resumed turn, the residual and the replacement sorts all read the same value. No Baton copy, no faint reset.
    quick_claw_draw: jax.Array         # [B] int32, saved ChanceInputs.quick_claw of the current turn; -1 = no roll yet
    # Gen 3 batch W21 (WIRE-RULINGS I4.R5, P9, X28): the saved suspended-turn copy of the held_extra stream ([B,2,15], salt
    # 4242640; column bounds held_extra.HELD_EXTRA_BOUNDS). Saved like multihit_draws when a turn is suspended, zero
    # otherwise; a resumed step replays it.
    held_extra_draws: jax.Array        # [B,2,15] int32, saved ChanceInputs.held_extra while suspended; 0 otherwise
''', ''),
    ('''        party_order=jnp.broadcast_to(jnp.arange(6,dtype=jnp.int32),(b,2,6)),
        quick_claw_draw=jnp.full((b,),-1,jnp.int32),
        held_extra_draws=jnp.zeros((b,2,15),jnp.int32))
''', '''        party_order=jnp.broadcast_to(jnp.arange(6,dtype=jnp.int32),(b,2,6)))
'''),
)


def undo(text, delta):
    """`text` with every (current, previous) edit reversed in order; an edit not found exactly once is refused."""
    for current, previous in delta:
        if text.count(current) != 1:
            raise AssertionError(f'declared W21 edit not found exactly once: {current[:60]!r}')
        text = text.replace(current, previous)
    return text


def before_w21_transition(text=None):
    """The W17 transition.py: the live source (with wave 9 undone first) or `text` with GEN3_W21_TRANSITION_DELTA undone."""
    if text is None:
        from tests.gpu_engine_gen3_wave9_delta import before_wave9_transition
        text = before_wave9_transition()
    return undo(text, GEN3_W21_TRANSITION_DELTA)


def before_w21_state(text=None):
    """The W17 state.py: the live source (with wave 9 undone first) or `text` with GEN3_W21_STATE_DELTA undone."""
    if text is None:
        from tests.gpu_engine_gen3_wave9_delta import before_wave9_state
        text = before_wave9_state()
    return undo(text, GEN3_W21_STATE_DELTA)
