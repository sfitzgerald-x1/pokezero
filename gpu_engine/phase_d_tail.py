"""Final bounded Phase D tail: positive public facts, no truth donor."""
from dataclasses import replace

import numpy as np
from pokezero.dex import normalize_id
from . import party_order as party_orders


def replay_rules_of(simulator_revision):
    """The one lookup of this module's replay rules: the registry record of the revision the root's ledger replays
    (its actor contract bound it when the root was captured). The Spikes-KO replacement rule is that record's
    ``spikes_ko_replacement`` field ('replacement_queued_behind_entry' at 24c80eef, 'other_entry_skipped' at f76228a1;
    src/pokezero/replay_rules.py cites the simulator source). An unregistered or missing revision is refused by name."""
    from pokezero import replay_rules
    try:return replay_rules.described_rules(simulator_revision)
    except replay_rules.ReplayRuleError:raise ValueError('PUBLIC_REPLACEMENT_SIMULATOR_REVISION_REQUIRED') from None


def _replacement_queue(window,owner,payload,simulator_revision):
    """Per seat, whether an installed replacement's runSwitch is still queued (``state.queued_run_switch``).

    Read from the public window only, and only where the rule differs between revisions: inside the current
    simultaneous replacement episode (after the last ``|upkeep|`` if residual has completed, otherwise after the
    turn's latest double faint with no subsequent move action), the owner's replacement switch(es) suffered a
    positive Spikes knock-out (``|-damage|<owner>a:...|0 fnt|[from] Spikes`` followed by ``|faint|``), while the
    other side also entered this episode fainted. A replacement installed before a completed residual (``|upkeep|``)
    already drained its ``runSwitch`` batch and is never pending after it. Then, at 24c80eef:
      - the other side shows no switch line in this episode: its switch is suspended in the queue and its target is
        the other side's private choice, which no public line names. That root is REFUSED by name,
        PUBLIC_REPLACEMENT_SUSPENDED_SWITCH_UNAVAILABLE; the search request is answered constructor_refused and no world
        is built (depthn_live_search causes);
      - the other side's surviving replacement installed in this episode before the owner's first replacement switch:
        its runSwitch waits for the owner's next replacement, so that seat's queued_run_switch is True (and
        queued_switch_target stays -1 on both seats).
    At f76228a1 neither leaf is set, as before.
    """
    queued=[False,False]
    foe='p2' if owner=='p1' else 'p1'
    def side_of(row):
        if len(row)>2 and row[2][:3] in ('p1a','p2a'):return row[2][:2]
        return None
    upkeeps=[i for i,row in enumerate(window) if len(row)>1 and row[1]=='upkeep']
    if upkeeps:
        u=upkeeps[-1];dead={'p1':False,'p2':False}
        for row in window[:u]:
            if len(row)>2 and row[1] in ('switch','faint'):
                s=side_of(row)
                if s is not None:dead[s]=row[1]=='faint'
        if not (dead[owner] and dead[foe]):return tuple(queued)
        ep=window[u+1:]
    else:
        dead={'p1':False,'p2':False};ep_start=None
        for i,row in enumerate(window):
            if len(row)>1 and (row[1] in ('move','cant')
                    or row[1]=='-activate' and len(row)>3 and normalize_id(row[3])=='confusion'):
                ep_start=None
            elif len(row)>2 and row[1] in ('switch','faint'):
                s=side_of(row)
                if s is not None:
                    dead[s]=row[1]=='faint'
                    if dead['p1'] and dead['p2'] and ep_start is None:ep_start=i+1
        if ep_start is None:return tuple(queued)
        ep=window[ep_start:]
    def ep_rows(side,kinds):
        return [i for i,row in enumerate(ep) if len(row)>2 and row[1] in kinds and row[2][:3]==side+'a']
    own_switches=ep_rows(owner,('switch',))
    if not own_switches:return tuple(queued)
    for k,entered in enumerate(own_switches):
        hi=own_switches[k+1] if k+1<len(own_switches) else len(ep)
        ident=ep[entered][2]
        spikes_ko=[i for i in range(entered+1,hi) if len(ep[i])>4 and ep[i][1]=='-damage'
            and ep[i][2]==ident and ep[i][3].split()==['0','fnt'] and '[from] Spikes' in ep[i][4:]]
        if not spikes_ko:return tuple(queued)
        if not any(len(ep[i])>2 and ep[i][1]=='faint' and ep[i][2]==ident for i in range(spikes_ko[-1]+1,hi)):
            return tuple(queued)
    rules=replay_rules_of(simulator_revision)
    if rules.spikes_ko_replacement!='replacement_queued_behind_entry':return tuple(queued)
    foe_switches=ep_rows(foe,('switch',));foe_faints=ep_rows(foe,('faint',))
    if not foe_switches and not foe_faints:raise ValueError('PUBLIC_REPLACEMENT_SUSPENDED_SWITCH_UNAVAILABLE')
    if any(i>own_switches[0] for i in foe_faints):raise ValueError('PUBLIC_REPLACEMENT_QUEUE_UNAVAILABLE')
    after=foe_faints[-1] if foe_faints else -1
    installed=[i for i in foe_switches if i>after]
    members=[row for row in payload['sides'][foe]['pokemon'] if row.get('active')is True]
    if len(installed)!=1 or installed[0]>own_switches[0] or len(members)!=1 or str(members[0].get('condition','')).split()[:1]==['0']:
        raise ValueError('PUBLIC_REPLACEMENT_QUEUE_UNAVAILABLE')
    queued[int(foe[1])-1]=True
    return tuple(queued)


def replacement_phase(request,payload,lines,*,simulator_revision=None):
    if not any(request.get('forceSwitch',())):return None
    party=request.get('side',{}).get('pokemon',());owner=request.get('side',{}).get('id')
    active=[row for row in party if row.get('active')is True]
    if (request.get('forceSwitch')!=[True] or request['forceSwitch'][0] is not True or request.get('active') or request.get('wait') or request.get('teamPreview')
            or len(party)!=6 or len(active)!=1 or str(active[0].get('condition','')).split()!=['0','fnt']
            or payload.get('selfRequestKind')!='force-switch' or payload.get('selfPlayer')!=owner):
        raise ValueError('PUBLIC_REPLACEMENT_PHASE_UNAVAILABLE')
    if payload.get('pendingBatonPassSides'):raise ValueError('PUBLIC_REPLACEMENT_PIVOT_UNSUPPORTED')
    turns=[i for i,line in enumerate(lines) if line.startswith('|turn|')]
    if not turns or lines[turns[-1]]!='|turn|'+str(payload['turn']):raise ValueError('PUBLIC_REPLACEMENT_TURN_UNAVAILABLE')
    window=[line.split('|') for line in lines[turns[-1]+1:] if not line.startswith('|request|')]
    paid=any(len(row)>1 and row[1]=='upkeep' for row in window)
    if any(len(row)>1 and row[1] in ('drag','replace') for row in window):raise ValueError('PUBLIC_REPLACEMENT_QUEUE_UNAVAILABLE')
    if not paid and any(len(row)>1 and (row[1]=='-weather' and '[upkeep]' in row or
            any(tag in '|'.join(row) for tag in ('[from] item: Leftovers','[from] psn','[from] brn','[from] Sandstorm','[from] Hail'))) for row in window):
        raise ValueError('PUBLIC_REPLACEMENT_PARTIAL_RESIDUAL_UNSUPPORTED')
    for side in ('p1','p2'):
        members=[row for row in payload['sides'][side]['pokemon'] if row.get('active')is True]
        if len(members)!=1:raise ValueError('PUBLIC_REPLACEMENT_ACTIVE_UNAVAILABLE')
        condition=str(members[0].get('condition','')).split()
        if not condition:raise ValueError('PUBLIC_REPLACEMENT_ACTIVE_UNAVAILABLE')
        dead=condition==['0','fnt']
        if side==owner and not dead:raise ValueError('PUBLIC_REPLACEMENT_PHASE_DISAGREEMENT')
        acted=any(len(row)>2 and row[2].startswith(side+'a:') and
            (row[1] in ('cant','switch') or row[1]=='move' and not any(x.startswith('[from]') and x!='[from] lockedmove' for x in row[4:])
             or row[1]=='-activate' and len(row)>3 and normalize_id(row[3])=='confusion') for row in window)
        if not paid and not dead and not acted:raise ValueError('PUBLIC_REPLACEMENT_QUEUE_UNAVAILABLE')
    ages=[None,None]
    for line in lines:
        p=line.split('|')
        if len(p)>2 and p[1] in ('switch','drag','replace'):ages[int(p[2][1])-1]=0
        elif len(p)>1 and p[1]=='turn':ages=[None if age is None else age+1 for age in ages]
    if any(age is None for age in ages):raise ValueError('PUBLIC_REPLACEMENT_AGE_UNAVAILABLE')
    queued_run_switch=_replacement_queue(window,owner,payload,simulator_revision)
    # The seats this boundary requests, from public facts: the owner (its own forceSwitch request), and the other side
    # when its active has fainted too (an ordinary double replacement; a suspended one was refused above).
    dead={side:str([r for r in payload['sides'][side]['pokemon'] if r.get('active')is True][0].get('condition','')).split()==['0','fnt'] for side in ('p1','p2')}
    forced_seats=tuple(side==owner or dead[side] for side in ('p1','p2'))
    return dict(pending_residual=not paid,queued_actor=-1,turn=payload['turn'],ages=tuple(ages),queued_run_switch=queued_run_switch,
        forced_seats=forced_seats)


def fresh_substitutes(payload,lines,origins=None):
    """Sides whose live substitute is full and public: started on the active, or
    started on a passer and received whole by Baton Pass (then origins[side] is
    the passer, whose max HP // 4 is the substitute's HP)."""
    active={};stints={};passing={};passed={}
    for line in lines:
        if line.startswith('|request|'):continue
        p=line.split('|')
        if len(p)<3:continue
        side=p[2][:2]
        if side not in ('p1','p2'):continue
        if p[1] in ('switch','drag','replace'):
            active[side]=normalize_id(p[3].split(',')[0]);stints.pop(side,None);passed.pop(side,None);origin=passing.pop(side,None)
            if p[1]=='switch' and '[from] Baton Pass' in p[4:] and origin is not None:stints[side]=origin;passed[side]=active[side]
        elif len(p)>3 and p[1]=='move' and normalize_id(p[3])=='batonpass':
            origin=stints.pop(side,None)
            if origin is not None:passing[side]=origin
        elif len(p)>3 and normalize_id(p[3])=='substitute':
            if p[1]=='-start':stints[side]=active.get(side)
            elif p[1] in ('-activate','-end'):stints.pop(side,None)
        elif p[1]=='faint':stints.pop(side,None);passing.pop(side,None)
    result={}
    for side,data in payload['sides'].items():
        if 'substitute' not in data.get('volatiles',()):continue
        rows=[row for row in data['pokemon'] if row.get('active')is True]
        name=normalize_id(rows[0]['species']) if len(rows)==1 else ''
        origin=normalize_id(data.get('substituteOriginSpecies') or '')
        if (not name or data.get('substituteHealthState')!='full' or type(data.get('substituteDepletion'))is not int
                or data['substituteDepletion']!=0 or type(data.get('substituteMinDepletion'))is not int or data['substituteMinDepletion']!=0
                or not origin or stints.get(side)!=origin or origin!=name and passed.get(side)!=name):
            raise ValueError('PUBLIC_SUBSTITUTE_NOT_FRESH_OR_PASSED')
        result[side]=name
        if origin!=name and origins is not None:origins[side]=origin
    return result


def wish_facts(payload):
    result={}
    for side,start in payload.get('wishSetTurns',{}).items():
        if side not in ('p1','p2') or type(start)is not int or type(payload['turn'])is not int or payload['turn']-start not in (0,1):
            raise ValueError('PUBLIC_WISH_TIMING_UNAVAILABLE')
        result[side]=start
    return result


def inspect_facts(request,payload,lines,*,simulator_revision=None):
    checks=[];result=dict(turn=payload.get('turn'))
    for key,kind,fn in (
            ('replacement','PUBLIC_REPLACEMENT_PHASE',lambda:replacement_phase(request,payload,lines,simulator_revision=simulator_revision)),
            ('wish_set_turns','PUBLIC_WISH_TIMING',lambda:wish_facts(payload))):
        try:result[key]=fn()
        except (ValueError,KeyError,IndexError,TypeError) as error:
            result[key]=None;checks.append(dict(kind=str(error),status='TRIGGERED',fatal=True))
        else:checks.append(dict(kind=kind,status='CLEAR',fatal=True))
    result['fresh_substitutes']={};result['substitute_origins']={}
    for side,data in payload['sides'].items():
        try:result['fresh_substitutes'].update(fresh_substitutes(dict(sides={side:data}),lines,result['substitute_origins']))
        except (ValueError,KeyError,IndexError,TypeError) as error:checks.append(dict(kind=str(error),status='TRIGGERED',fatal=True,side=side))
        else:checks.append(dict(kind='PUBLIC_FRESH_SUBSTITUTE',status='CLEAR',fatal=True,side=side))
    return checks,result


def simulator_revision(public):
    """The simulator revision whose rules the public root replays: its belief engine's. A root that carries none gives
    None, which replacement_phase refuses by name wherever the replacement-queue rule applies (and nowhere else)."""
    try:return public.context.public_materialization_state.belief_engine.simulator_revision
    except AttributeError:return None


def facts(public,request,lines):
    checks,result=inspect_facts(request,public.materialization_payload,lines,simulator_revision=simulator_revision(public))
    for check in checks:
        if check['status']=='TRIGGERED':raise ValueError(check['kind'])
    return result


def defer_substitutes(payload,fresh):
    import copy
    projected=copy.deepcopy(payload)
    for side in fresh:
        data=projected['sides'][side];data['volatiles']=[v for v in data['volatiles'] if v!='substitute']
        data.update(substituteHealthState='absent',substituteOriginSpecies=None,substituteDepletion=None,substituteMinDepletion=0)
    return projected


def mapping_spec(spec,phase):
    """Storage-only projection; no invented HP and no new party member.

    The generic mapper requires an ordinary living cursor. Select an existing
    living bench solely while mapping storage, keeping every party HP/status
    literal. Restore the actual cursor and its effects before any exposure.
    """
    if phase is None:return spec,()
    sides=[];cursors=[]
    for side in (spec.side_one,spec.side_two):
        if side.baton_passing or side.slow_uturn_move or side.switch_out_move_second_saved_move:
            raise ValueError('PUBLIC_REPLACEMENT_QUEUE_UNAVAILABLE')
        index=side.active_index;cursors.append(index)
        if side.pokemon[index].hp<=0:
            living=[k for k,mon in enumerate(side.pokemon) if mon.hp>0]
            if not living:raise ValueError('PUBLIC_REPLACEMENT_NO_LIVING_MEMBER')
            # Effects belong to the actual fainted cursor, never the temporary
            # storage cursor. Showdown's faintMessages already ran clearVolatile
            # on the fainted member before this request: its boosts, volatiles
            # and their clocks and its substitute are gone (the toxic counter
            # resets on switch-in). They are cleared, never moved to storage.
            conditions={k:v for k,v in side.side_conditions.items() if k not in ('protect','toxic_count')}
            side=replace(side,active_index=living[0],side_conditions=conditions,last_used_move='',
                boosts={k:0 for k in side.boosts},volatile_statuses=type(side.volatile_statuses)(),
                volatile_status_durations=type(side.volatile_status_durations)(),substitute_health=0)
        sides.append(replace(side,force_switch=False))
    return replace(spec,side_one=sides[0],side_two=sides[1]),tuple(cursors)


def _put(array,index,value):
    """array.at[index].set(value): a host (NumPy) array is copied and set, with NumPy's cast to the array's dtype; a device
    array uses its own scatter. A host-built world (phase_d_protocol_world) stays on the host until its one transfer."""
    if isinstance(array,np.ndarray):
        out=np.array(array,copy=True);out[index]=value;return out
    return array.at[index].set(value)


def _check_requests(state,phase,j):
    """The replacement root's requests, read from the request law (gpu_engine/request_law.py), must be the boundary
    public history shows: exactly phase['forced_seats'] forced and requested, any other seat waiting, nothing suspended
    or refused, and a legal switch for every forced seat. Refused by name otherwise."""
    from .request_law import RequestBoundaryError,check_boundary,seat_requests
    from .state import legal_actions
    expected=phase['forced_seats']
    if type(expected) is not tuple or len(expected)!=2 or any(type(x) is not bool for x in expected) or not any(expected):
        raise ValueError('PUBLIC_REPLACEMENT_REQUEST_LAW_DISAGREEMENT')
    law=seat_requests(state,done=j.asarray(state.done),xp=j)
    forced=tuple(bool(x) for x in np.asarray(law.forced)[0])
    suspended=law.suspended is not None and bool(np.asarray(law.suspended).any())
    refused=law.refused is not None and bool(np.asarray(law.refused).any())
    if forced!=expected or suspended or refused or not bool(np.asarray(law.replacement)[0]):
        raise ValueError('PUBLIC_REPLACEMENT_REQUEST_LAW_DISAGREEMENT')
    try:check_boundary(law,np.asarray(legal_actions(state)),live=~np.asarray(state.done),xp=np)
    except RequestBoundaryError:raise ValueError('PUBLIC_REPLACEMENT_REQUEST_LAW_DISAGREEMENT') from None


# The pending-residual tail's saved operands beyond the original six copies: (state leaf, ChanceInputs stream).
# Gen 3 batch W05 (wave-2 refit, VERDICT-W05-DESIGN Q3-Q4 "Missing writer scope"): the multihit copy (BattleState 83
# multihit_draws, per lane (2,20); ChanceInputs 10 multihit) appended after K's two, in the state's leaf order.
# Gen 3 batch W08 (wave-3 integration): the delayed_accuracy copy (BattleState 88, per lane (2,); ChanceInputs 11) after it.
# Gen 3 batch W06 (wave 5): the lock_fatigue copy (BattleState 100, per lane (2,); ChanceInputs 12) appended after it.
# Gen 3 batch W19 (wave 6): the item_pick copy (BattleState 102, per lane (2,); ChanceInputs 13) appended after it. `nature`
# is immutable constructor metadata, not a chance operand.
# Gen 3 batch W21 (P8, P9): the Quick Claw draw ([1]) and the held_extra copy ([1,2,15]), appended after it.
# Gen 3 batch W18 (G8): the saved crit_third copy ([1,2,6]) joins them, from the same sample, replayed and re-saved alike.
# Gen 3 batch W26 (M13): conversion_type_draws (BattleState 119, per lane (2,); ChanceInputs 17 conversion_type) is appended.
# Gen 3 batch W27 (M15.R6 / G9): bounce_accuracy_draws (BattleState 120, per lane (2,); ChanceInputs 18 bounce_accuracy) is appended.
# Gen 3 batch W25 (M12.R7): caller_pick_draws and metronome_draws ([1,2] each; BattleState 125-126, ChanceInputs 19-20) are appended last.
SAVED_OPERANDS=(('random_power_draws','random_power'),('residual_tie_draws','residual_ties'),('multihit_draws','multihit'),
    ('delayed_accuracy_draws','delayed_accuracy'),('lock_fatigue_draws','lock_fatigue'),('item_pick_draws','item_pick'),
    ('quick_claw_draw','quick_claw'),('held_extra_draws','held_extra'),('crit_third_draws','crit_third'),
    ('conversion_type_draws','conversion_type'),('bounce_accuracy_draws','bounce_accuracy'),
    ('caller_pick_draws','caller_pick'),('metronome_draws','metronome'))
SAVED_OPERAND_UNAVAILABLE='PUBLIC_REPLACEMENT_SAVED_OPERAND_UNAVAILABLE'


def restore(state,original_spec,cursors,tail,*,metadata,checks):
    import jax.numpy as jnp
    j=np if isinstance(state.hp,np.ndarray) else jnp   # the host build keeps NumPy (same values and dtypes)
    phase=tail['replacement']
    if phase is not None:
        for seat,(side,cursor) in enumerate(zip((original_spec.side_one,original_spec.side_two),cursors)):
            # The cursor names the actual active; it is not evidence of the bench order. The mapped state must already
            # carry that order for this cursor (map_spec party_order, cursors), or the world is refused by name.
            order=getattr(state,'party_order',None)
            if order is None:raise party_orders.PartyOrderError(party_orders.UNAVAILABLE)
            if not party_orders.host_valid(np.asarray(order)[0,seat],cursor,np.asarray(state.species)[0,seat]):
                raise party_orders.PartyOrderError(party_orders.INVALID,f'side {seat}, active {cursor}')
            state=state._replace(active=_put(state.active,(0,seat),cursor))
            if side.pokemon[cursor].hp<=0 and side.last_used_move:
                last=side.last_used_move
                if last=='move:struggle':
                    try:mid=metadata['vocabulary']['moves'].index('struggle')
                    except ValueError:raise ValueError('PUBLIC_REPLACEMENT_LAST_MOVE_UNAVAILABLE')
                    state=state._replace(last_action_kind=_put(state.last_action_kind,(0,seat),3),last_move=_put(state.last_move,(0,seat,cursor),mid))
                elif last.startswith('move:'):
                    index=int(last.split(':')[1])
                    if not 0<=index<4 or int(state.moves[0,seat,cursor,index])<=0:raise ValueError('PUBLIC_REPLACEMENT_LAST_MOVE_UNAVAILABLE')
                    mid=state.moves[0,seat,cursor,index]
                    state=state._replace(last_action_kind=_put(state.last_action_kind,(0,seat),2),last_action_index=_put(state.last_action_index,(0,seat),index),last_move=_put(state.last_move,(0,seat,cursor),mid))
                    if normalize_id(side.pokemon[cursor].item or '')=='choiceband':state=state._replace(choice_move=_put(state.choice_move,(0,seat,cursor),mid))
                elif last.startswith('switch:'):state=state._replace(last_action_kind=_put(state.last_action_kind,(0,seat),1),last_action_index=_put(state.last_action_index,(0,seat),cursor))
                else:raise ValueError('PUBLIC_REPLACEMENT_LAST_MOVE_UNAVAILABLE')
        alive=j.any(state.hp>0,axis=2);hp=j.take_along_axis(state.hp,state.active[...,None],axis=2)[...,0]
        queued_run_switch=phase['queued_run_switch']
        if type(queued_run_switch) is not tuple or len(queued_run_switch)!=2 or any(type(x) is not bool for x in queued_run_switch):
            raise ValueError('PUBLIC_REPLACEMENT_QUEUE_UNAVAILABLE')
        if any(queued_run_switch) and 'queued_run_switch' not in state._fields:raise ValueError('PUBLIC_REPLACEMENT_QUEUE_UNAVAILABLE')
        if 'queued_run_switch' in state._fields:
            state=state._replace(queued_run_switch=j.array([queued_run_switch],bool),
                queued_switch_target=j.full_like(state.queued_switch_target,-1))
        state=state._replace(forced_switch=(hp<=0)&alive,pending_residual=j.array([phase['pending_residual']]),
            queued_actor=j.array([-1],j.int32),queued_actions=j.zeros_like(state.queued_actions),queued_stall=j.zeros_like(state.queued_stall),
            turn=j.array([phase['turn']],j.int32),active_turns=j.array([phase['ages']],j.int32))
        _check_requests(state,phase,j)
        if phase['pending_residual']:
            # Unchanged finite law, same kernel key. This is a hypothetical
            # future capsule; it is NEVER labeled recovered original draws.
            from .pending_chance import sample_chance_inputs
            chance=sample_chance_inputs(state)
            state=state._replace(residual_draws=chance.draws,phazing_draws=chance.phazing,
                secondary_draws=chance.secondary,sleep_talk_draws=chance.sleep_talk)
            if 'effect_draws' in state._fields:state=state._replace(effect_draws=chance.effect)
            if 'shed_skin_draws' in state._fields:state=state._replace(shed_skin_draws=chance.shed_skin)
            # Gen 3 wave 1 (J-carry finding 2): the W03b random_power and W13 residual_ties saved operands, from the SAME
            # sample. The resumed step replays both verbatim (transition.step_with_chance: random_power_draws /
            # residual_tie_draws = where(resuming, state.<copy>, ..)) and re-saves them on a repeated suspension. Never the
            # state's prior value: a sample without the operand, or of another shape or a non-integer dtype, is refused.
            # Gen 3 batch W05 (wave-2 refit): likewise the multihit operand (multihit_draws = where(resuming,
            # state.multihit_draws, ..)), from this SAME sampled hypothetical block, never a prior state leaf or a second
            # draw: a sample without `multihit` (a ten-field ChanceInputs or K's eight-field _Residual), of another shape
            # than the leaf's [1,2,20], or of a non-integer (float or boolean) dtype refuses by the same name.
            for leaf,stream in SAVED_OPERANDS:
                if leaf not in state._fields:continue
                value=getattr(chance,stream,None);held=getattr(state,leaf)
                if (value is None or tuple(value.shape)!=tuple(held.shape)
                        or not np.issubdtype(np.dtype(value.dtype),np.integer)):
                    raise ValueError(SAVED_OPERAND_UNAVAILABLE)
                state=state._replace(**{leaf:value})
        elif 'quick_claw_draw' in state._fields and 'quickclaw' in metadata['vocabulary']['items'] and bool(np.any(
                np.asarray(state.item)==metadata['vocabulary']['items'].index('quickclaw'))):
            # Gen 3 batch W21 (I4.R3): the finished turn's Quick Claw roll still sorts this replacement (battle.quickClawRoll
            # changes only at the next endTurn). Public history does not show it, so it is sampled from its law by the
            # same kernel key, only when a party holds the item; otherwise the leaf keeps -1 and nothing reads it.
            from .pending_chance import sample_chance_inputs
            value=getattr(sample_chance_inputs(state),'quick_claw',None);held=state.quick_claw_draw
            if (value is None or tuple(value.shape)!=tuple(held.shape)
                    or not np.issubdtype(np.dtype(value.dtype),np.integer)):
                raise ValueError(SAVED_OPERAND_UNAVAILABLE)
            state=state._replace(quick_claw_draw=value)
        checks.append(dict(kind='PUBLIC_REPLACEMENT_PHASE',status='CLEAR',fatal=True,**phase,
            randomness='SAMPLED_HYPOTHETICAL_FUTURE_FROZEN_CHANCE_LAW_SAME_KERNEL_KEY'))
    for side,name in tail['fresh_substitutes'].items():
        seat=int(side[1])-1;slot=int(state.active[0,seat]);actual=normalize_id(metadata['vocabulary']['species'][int(state.species[0,seat,slot])])
        if actual!=name:raise ValueError('PUBLIC_SUBSTITUTE_ACTIVE_DISAGREEMENT')
        hp_slot=slot;origin=tail.get('substitute_origins',{}).get(side)
        if origin is not None:
            names=[normalize_id(metadata['vocabulary']['species'][int(x)]) for x in state.species[0,seat]]
            if names.count(origin)!=1:raise ValueError('PUBLIC_SUBSTITUTE_ORIGIN_UNAVAILABLE')
            hp_slot=names.index(origin)
        state=state._replace(substitute_hp=_put(state.substitute_hp,(0,seat,slot),state.max_hp[0,seat,hp_slot]//4))
        checks.append(dict(kind='PUBLIC_FRESH_SUBSTITUTE',status='CLEAR',fatal=True,side=seat,slot=slot))
    for side,start in tail['wish_set_turns'].items():
        seat=int(side[1])-1;slot=int(state.active[0,seat]);remaining=2-(tail['turn']-start)
        state=state._replace(wish_counter=_put(state.wish_counter,(0,seat),remaining),
            wish_amount=_put(state.wish_amount,(0,seat),j.maximum(1,state.max_hp[0,seat,slot]//2)))
        checks.append(dict(kind='PUBLIC_WISH_RECIPIENT_STATE',status='CLEAR',fatal=True,side=seat,remaining=remaining,
            amount_semantics='CURRENT_RECIPIENT_COMPATIBILITY_FIELD;FROZEN_RESIDUAL_USES_RESOLVING_RECIPIENT'))
    return state


def carry_current_damage(history,dealt,taken,owner):
    """Only known B2 cells: shown foe damage and victim-owned exact fractions."""
    foe=1-owner
    return history._replace(taken=history.taken.at[0,owner,1].set(taken[0,owner]).at[0,foe,0].set(taken[0,foe]),
        dealt=history.dealt.at[0,owner,0].set(dealt[0,owner]).at[0,foe,1].set(dealt[0,foe]))
