"""Pure Phase D request-order and public-percent rules; no engine changes."""


def public_hp_bin(maximum, shown):
    """Inverse of Gen3 public ceil percent, capped at99 below full HP.

    100 is exactly full; 99 also includes the below-full ceil100 tail.
    No sampled maximum or exact opponent HP is accepted as public evidence.
    """
    if type(maximum)is not int or maximum<=0 or type(shown)is not int or not 0<=shown<=100:
        raise ValueError('literal positive maxHP and public0..100percent required')
    if shown==0:return 0,0
    if shown==100:return maximum,maximum
    lower=((shown-1)*maximum)//100+1
    upper=maximum-1 if shown==99 else(shown*maximum)//100
    if lower>upper:raise ValueError('sampled maximum has no HP in public bin')
    return lower,upper


def request_ordered_packed(packed, sampled_names, request_names):
    """Move whole literal packed entries, preserving IVs, gender and happiness."""
    entries=packed.split(']');a=tuple(sampled_names);b=tuple(request_names)
    if len(entries)!=len(a)or len(a)!=len(b)or len(a)!=6 or len(set(a))!=6 or len(set(b))!=6 or set(a)!=set(b):
        raise ValueError('same-six-unique-own-species-required-for-request-order')
    by_name=dict(zip(a,entries))
    return ']'.join(by_name[name]for name in b)


def literal_hidden_power_agrees(literals, resolved):
    """The typed own request is evidence before static-identity uniqueness."""
    return all(resolved is not None and resolved.startswith(literal)for literal in literals)


def _move_key(value):
    from pokezero.dex import normalize_id
    from pokezero.tier2 import canonical_move_id
    value=normalize_id(value)
    return 'hiddenpower' if value.startswith('hiddenpower') else canonical_move_id(value)


def _identity(value):
    return str(value).split(':',1)[-1].strip().casefold()


def _end_transform(ledger,base,identity):
    """The member's ledger from its -transform line (its base slots after paying for Transform) replaces the transformed one."""
    value=base.pop(identity)
    if value is None:ledger.pop(identity,None)
    else:ledger[identity]=value


def own_pp_carry(lines,request,maximum_pp,*,pressure_species,simulator_revision,transform_base=False):
    """Latest owning active PP, plus only public costs after that snapshot.

    Costs before a later owning request are overwritten by that exact packet.
    The full-max case is a member that never chose a move: no own move request
    showed it active and no own move line names it (never active, or switched
    in and fainted before its first request). A Transform's own ledger is kept
    from the -transform line and restored when the member leaves the field
    (switch, drag or faint), as Showdown restores its base move slots.
    No peer request, sampled ability, or hidden PP is used. A foe's Pressure is public when announced or when its
    species' every set in the bound set source has it (`pressure_species`, own_moves.pressure_species(source), required:
    Gen 3 never announces Pressure on switch-in).

    `transform_base` (Transform's constructor, gpu_engine/transform.py) also returns the base ledger of a CURRENTLY
    transformed own active: (result, base), base a list in request party order, None for every other member and for
    that active [(move, pp), ...] in its base slot order, the ledger at its -transform line (Transform's own cost paid),
    which the engine's transform_moves/transform_pp hold. Its own refusal code raises, as the copied ledger's does.

    `simulator_revision` is the revision of the simulator that wrote `lines`: a foe-targeted move called by Sleep Talk
    into public Pressure charges Sleep Talk one extra PP exactly where the registry's pressure_extra_pp for that revision
    is charged_to_pp_bearing_caller (pokezero.replay_rules, read through belief.replay_rules_of). Without one, that event raises
    SimulatorRevisionError('OWN_PP_SIMULATOR_REVISION_REQUIRED').

    Pressure's extra PP follows the move's target AT ITS DECLARATION (own_moves.pressure_targets_foe): Curse reaches the
    foe only when its user is Ghost by its public types at that |move| line (own_moves.FieldTypes, folded line by line:
    species typing, a standing typechange, Transform's copy), never by the final type; where the history cannot say, the
    member's ledger refuses (OWN_PP_CURSE_TARGET_UNAVAILABLE). A transformed member's copied ledger pays by its copied
    types; its base (the -transform line's ledger) is untouched, as before.
    """
    from pokezero.live_protocol_actor import _packet
    from pokezero.belief import _called_move_source,_CALLER_MOVES
    from pokezero.belief import SimulatorRevisionError,_registered_simulator_revision,replay_rules_of
    simulator_revision=_registered_simulator_revision(simulator_revision)
    from pokezero.own_moves import FieldAbilities,FieldTypes,pressure_targets_foe,CURSE_TARGET_UNAVAILABLE
    from pokezero.dex import normalize_id
    owner=request['side']['id'];party=request['side']['pokemon']
    identities=[_identity(p.get('ident','')) for p in party]
    if len(identities)!=6 or not all(identities) or len(set(identities))!=6 or '|start' not in lines:
        raise ValueError('OWN_PP_COMPLETE_UNIQUE_START_HISTORY_REQUIRED')
    ledger={};seen=set();active={};last=None;moved=set();base={}
    # The abilities the owner knows on the field, its own members' included (own_moves.FieldAbilities).
    abilities=FieldAbilities(owner,pressure_species=pressure_species)
    types=FieldTypes()   # each active's public Ghost status at this point of the lines (Curse's Pressure target)
    for line in lines:
        p=line.split('|');kind=p[1] if len(p)>1 else ''
        abilities.line(p);types.line(p)
        if kind=='request':
            packet=_packet(line,owner);last=packet
            rows=packet['side']['pokemon'];abilities.request(rows)
            if {_identity(r.get('ident','')) for r in rows}!=set(identities):
                raise ValueError('OWN_PP_REQUEST_IDENTITY_CHANGED')
            current=[r for r in rows if r.get('active')is True]
            if len(current)!=1:continue
            identity=_identity(current[0]['ident']);seen.add(identity)
            if packet.get('wait') or any(packet.get('forceSwitch',())) or packet.get('teamPreview'):continue
            moves=packet.get('active',());moves=moves[0].get('moves',()) if len(moves)==1 else ()
            expected=list(map(_move_key,current[0].get('moves',())))
            values={}
            for row in moves:
                key=_move_key(row.get('id',''));pp=row.get('pp');maximum=row.get('maxpp')
                if key in values or type(pp)is not int or type(maximum)is not int or not 0<=pp<=maximum:
                    values={};break
                values[key]=pp
            if values and len(expected)==len(set(expected)) and set(values)==set(expected):ledger[identity]=values
            elif not moves or any(_move_key(row.get('id','')) not in ('struggle','recharge','solarbeam') for row in moves):
                ledger[identity]='OWN_PP_LAST_ACTIVE_REQUEST_UNAVAILABLE'
            # Source-proven pp-less locked Solar Beam/recharge/Struggle packets
            # retain the previous exact PP; public primary/locked move tags
            # below distinguish the one paid declaration from free continuations.
        elif kind in ('switch','drag','replace') and len(p)>3:
            side=p[2][:2];identity=_identity(p[2])
            if side==owner and active.get(side) in base and active[side]!=identity:_end_transform(ledger,base,active[side])
            active[side]=identity
            if side==owner:
                if identity not in identities:raise ValueError('OWN_PP_PUBLIC_IDENTITY_UNAVAILABLE')
                seen.add(identity)
        elif kind=='-transform' and len(p)>3 and p[2][:2]==owner:
            # A re-transform (a copied Transform: transformInto keeps baseMoveSlots) keeps the first -transform's base.
            identity=_identity(p[2]);value=ledger.get(identity)
            if identity not in base:base[identity]=dict(value) if isinstance(value,dict) else value
        elif kind=='faint' and len(p)>2 and p[2][:2]==owner and _identity(p[2]) in base:
            _end_transform(ledger,base,_identity(p[2]))
        elif kind=='move' and len(p)>3 and p[2][:2]==owner:
            identity=_identity(p[2]);seen.add(identity);moved.add(identity);value=ledger.get(identity)
            if not isinstance(value,dict):continue
            move=_move_key(p[3]);caller=_called_move_source(line)
            # Pressure's target at THIS declaration; None (Curse, Ghost status unknown) refuses only a charge that needs it.
            targets_foe=(pressure_targets_foe(move,types.is_ghost(owner))
                         if abilities.foe_has_pressure() and move!='struggle' else False)
            if targets_foe is None and (caller=='sleeptalk' or caller is None or (caller=='pursuit' and move=='pursuit')):
                ledger[identity]=CURSE_TARGET_UNAVAILABLE;continue
            if caller=='sleeptalk' and targets_foe:
                # Sleep Talk pays Pressure's extra PP for its called foe-targeted move where the registry says the caller pays.
                if simulator_revision is None:raise SimulatorRevisionError('OWN_PP_SIMULATOR_REVISION_REQUIRED')
                rules=replay_rules_of(simulator_revision,needed_for="Pressure's PP charge on Sleep Talk")
                if rules.pressure_extra_pp=='charged_to_pp_bearing_caller':
                    if active.get(owner)!=identity or 'sleeptalk' not in value:
                        ledger[identity]='OWN_PP_MOVE_SLOT_UNAVAILABLE';continue
                    value['sleeptalk']=max(0,value['sleeptalk']-1)
                continue
            if move=='struggle' or caller in _CALLER_MOVES|{'sleeptalk','lockedmove'}:continue
            # A Pursuit hitting a switching foe (`[from] Pursuit`) is the Pokemon's own paid Pursuit use, Pressure included.
            if caller is not None and not (caller=='pursuit' and move=='pursuit'):
                ledger[identity]='OWN_PP_MOVE_COST_UNAVAILABLE';continue
            if active.get(owner)!=identity or move not in value:
                ledger[identity]='OWN_PP_MOVE_SLOT_UNAVAILABLE';continue
            cost=1+int(targets_foe)
            value[move]=max(0,value[move]-cost)
        if any(token in line.lower() for token in ('spite','grudge','leppaberry','leppa berry')):
            identity=active.get(owner)
            if identity in ledger:ledger[identity]='OWN_PP_NONMOVE_CHANGE_UNAVAILABLE'
    if last!=request:raise ValueError('OWN_PP_CURRENT_OWN_REQUEST_REQUIRED')
    result=[]
    for row,identity in zip(party,identities):
        moves=list(map(_move_key,row['moves']));value=ledger.get(identity)
        if identity not in ledger and identity not in moved:value={move:maximum_pp[move] for move in moves}
        if not isinstance(value,dict):raise ValueError(value or 'OWN_PP_LAST_ACTIVE_REQUEST_UNAVAILABLE')
        if set(value)!=set(moves):raise ValueError('OWN_PP_REQUEST_MOVESET_DIFFERS')
        result.append([value[move] for move in moves]+[0]*(4-len(moves)))
    if not transform_base:return result
    saved=[]
    for identity in identities:
        value=base.get(identity) if identity in base else None
        if identity in base and not isinstance(value,dict):raise ValueError(value or 'OWN_PP_LAST_ACTIVE_REQUEST_UNAVAILABLE')
        saved.append(None if value is None else list(value.items()))
    return result,saved


def sleep_support(count,rest,*,early_bird=False,skipped=0,pending=False,refunded=0,attempt_rates=None,attempt_refunds=None):
    """Public posterior in the frozen engine's PRE-attempt clock convention."""
    if type(count)is not int or type(skipped)is not int or type(refunded)is not int or min(count,skipped,refunded)<0 or skipped>count+refunded or type(rest)is not bool or type(early_bird)is not bool or type(pending)is not bool:
        raise ValueError('PUBLIC_SLEEP_EVIDENCE_INVALID')
    if pending:raise ValueError('PUBLIC_SLEEP_ATTEMPT_UNSETTLED')
    if attempt_rates is None:attempt_rates=(2 if early_bird else 1,)*(count+refunded)
    if len(attempt_rates)!=count+refunded or any(type(rate)is not int or rate not in (1,2) for rate in attempt_rates):
        raise ValueError('PUBLIC_SLEEP_ATTEMPT_HISTORY_INVALID')
    # B2 count has one unit removed per refunded skipped attempt, even under
    # Early Bird. A refund adds ONE clock unit per attempt; it never refunds two.
    # The refund is revision-timed (next switch-in at f76228a1, departure at
    # 24c80eef); refunded/attempt_refunds carry that chronology from the
    # caller (phase_d_protocol_world._sleep_origins), so this support is
    # the same function at both revisions.
    if attempt_refunds is None:
        if refunded:raise ValueError('PUBLIC_SLEEP_REFUND_CHRONOLOGY_UNAVAILABLE')
        attempt_refunds=(0,)*len(attempt_rates)
    if (len(attempt_refunds)!=len(attempt_rates) or any(type(n)is not int or not 0<=n<=refunded for n in attempt_refunds)
            or tuple(attempt_refunds)!=tuple(sorted(attempt_refunds))):
        raise ValueError('PUBLIC_SLEEP_REFUND_CHRONOLOGY_INVALID')
    # Every observed cant|slp proves the post-decrement clock was positive.
    # A later one-unit refund cannot erase that earlier survival constraint.
    lower=3 if rest else 2;upper=3 if rest else 5;spent=0
    for rate,prior_refunds in zip(attempt_rates,attempt_refunds):
        spent+=rate;lower=max(lower,spent-prior_refunds+1)
    used=spent-refunded;lo,hi=lower-used,upper-used
    if lo<1 or hi<lo:raise ValueError('PUBLIC_SLEEP_POSTERIOR_EMPTY')
    return tuple(range(lo,hi+1))
