"""Fixed unfiltered 200-pair, first-divergence diagnostic; no state repair.

Known semantic chance inputs are coupled, not native PRNG streams. Unmapped
roles stop a trajectory as unresolved and stay in the fixed denominator.
"""
import argparse
from collections import Counter
from collections.abc import Mapping
import dataclasses
import hashlib
import io
import json
from pathlib import Path
import random
import re
import subprocess
import sys
import tempfile
from types import SimpleNamespace

import jax
import jax.numpy as j
import numpy as np

from . import request_view, transition

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from pokezero.env import BattleStartOverride
from pokezero.local_showdown import LocalShowdownEnv,LocalShowdownConfig,LocalShowdownError
from pokezero.observation import ObservationFeatureMasks
from pokezero.showdown import _legal_action_mask,showdown_choice_for_action

STATUS=['','par','brn','psn','tox','slp','frz']
# Comparator formats. Sleep Clause Mod (design 3.A1.5) is the default; the plain
# Custom Game format is kept only to record the before/after re-baseline.
SLEEP_CLAUSE_FORMAT='gen3customgame@@@sleepclausemod'
FORMATS={SLEEP_CLAUSE_FORMAT:'gen3customgame@@@sleepclausemod; Sleep Clause Mod, no Freeze Clause',
    'gen3customgame':'gen3customgame; no Sleep/Freeze Clause'}
# Tape v6 combines v4's entry coordinates with v5's infatuation coordinate.
TAPE_SCHEMA='pokezero.gpu_chance_tape.v6'
PHAZING_SALT=271828
# The appended ChanceInputs.effect stream (design 2.1), derived here independently of
# transition.effect_chance so a drift between the two shows as a divergence. Fidelity R
# consumes [s][0..1] (Bonemerang's second hit); the residual roles arrive with M2.
EFFECT_SALT=1732050
EFFECT_BOUNDS=(16,16,4,2,2)
INFATUATION_SALT=2236067
SHED_SKIN_SALT=2449489
# Gen 3 batch W03b (X10): ChanceInputs.random_power, restated here independently of random_power.random_power_chance
# (fold_in(split key, 2828427), uniform [0, 30300)) so a drift between the two shows as a divergence.
RANDOM_POWER_SALT,RANDOM_POWER_BOUND=2828427,30300
# Gen 3 batch W13 (X12): ChanceInputs.residual_ties, restated here independently of transition.residual_ties_chance
# (fold_in(split key, 3872983), [8] uniform {0, 1}; columns 0 Ingrain, 1 Nightmare, 2 Curse, 3-7 later waves).
RESIDUAL_TIES_SALT,RESIDUAL_TIES_COLUMNS,RESIDUAL_TIES_BOUND=3872983,8,2
# Gen 3 batch W05 (M01.R1/R5): ChanceInputs.multihit, restated here independently of multihit.multihit_chance
# (fold_in(split key, 2645751), [2,20] with column bounds 8 | 16 x8 | 100 x3 | 60 x4 | 4 x4) so a drift shows as a divergence.
MULTIHIT_SALT=2645751
MULTIHIT_BOUNDS=(8,)+(16,)*8+(100,)*3+(60,)*4+(4,)*4
# Gen 3 batch W08 (M07): ChanceInputs.delayed_accuracy, restated here independently of transition.delayed_accuracy_chance
# (fold_in(split key, 3741657), [2] uniform [0, 100), by the landing target's side) so a drift shows as a divergence.
DELAYED_ACCURACY_SALT,DELAYED_ACCURACY_BOUND=3741657,100
# Gen 3 batch W06 (M03.R8 P4): ChanceInputs.lock_fatigue, restated here independently of transition.lock_fatigue_chance
# (fold_in(split key, 4358898), [2] uniform [0, 4); the holder side's fatigue confusion lasts 2+v).
LOCK_FATIGUE_SALT,LOCK_FATIGUE_BOUND=4358898,4
# Gen 3 batch W19 (wave 6; G01 3.3 amendment mirror): ChanceInputs.item_pick, restated here independently of
# transition.item_pick_chance (fold_in(split key, ITEM_PICK_SALT), [2] uniform [0, 60); the flavour-berry confusion duration
# is 2 + item_pick[side] % 4). A suspended turn replays state.item_pick_draws.
ITEM_PICK_SALT,ITEM_PICK_BOUND=4123105,60
# Gen 3 batch W21 (I4.R5): ChanceInputs.quick_claw and .held_extra, restated here independently of held_extra.py
# (fold_in(split key, 3464101), uniform [0, 5); fold_in(split key, 4242640), [2,15] with column bounds 100 x6 | 10 x9).
QUICK_CLAW_SALT,QUICK_CLAW_BOUND=3464101,5
HELD_EXTRA_SALT,HELD_EXTRA_BOUNDS=4242640,(100,)*6+(10,)*9
# Gen 3 batch W18 (G8; G01 3.2 rule 5): ChanceInputs.crit_third, restated here independently of
# critical.crit_third_chance (fold_in(split key, 3605551), [2,6] uniform {0, 1, 2}; row side, column hit-1).
CRIT_THIRD_SALT,CRIT_THIRD_HITS,CRIT_THIRD_BOUND=3605551,6,3
# Gen 3 batch W26 (M13): ChanceInputs.conversion_type, restated here independently of copy_moves.conversion_type_chance
# (fold_in(split key, 4472135), [2] uniform [0, 12252240), the lcm of 1..17 so every candidate count divides it).
CONVERSION_TYPE_SALT,CONVERSION_TYPE_BOUND=4472135,12252240
# Gen 3 batch W27 (M15.R6 / G9): ChanceInputs.bounce_accuracy, restated here independently of
# transition.bounce_accuracy_chance (fold_in(split key, 4582575), [2] uniform [0, 100), indexed by the Magic Coat holder).
BOUNCE_ACCURACY_SALT,BOUNCE_ACCURACY_BOUND=4582575,100
# Gen 3 batch W25 (M12.R7): ChanceInputs.caller_pick and metronome, restated here independently of callers.py
# (fold_in(split key, salt), [2] uniform [0, bound)): Assist reads caller_pick % candidates, Metronome its num rank.
CALLER_PICK_SALT,CALLER_PICK_BOUND=3162277,232792560
METRONOME_SALT,METRONOME_BOUND=3316624,336
# The first 50000..50199 panel is immutable historical evidence. Following
# its authored adapter correction, use one disjoint fixed panel, not a replay.
FIRST_GAME=50200
canonical=lambda name:'hiddenpower' if name.startswith('hiddenpower') else name
toid=lambda name:''.join(x for x in name.lower() if x.isalnum())
# A request move outside the moveset is a lock the engine plays from slot 0
# (Struggle; fidelity M1: Hyper Beam's Recharge turn, state.usable_moves).
LOCK_MOVES=('struggle','recharge')
PACKED_CHUNK=400
WEATHER_FROM_SHOWDOWN={'':'_none','raindance':'rain','sunnyday':'sun','sandstorm':'sand','hail':'hail'}
WEATHER_NAMES=('_none','rain','sun','sand','hail')


def is_matched_status(status):
    return status=='MATCHED_TERMINAL' or (isinstance(status,str) and status.startswith('MATCHED_THROUGH_TURN'))


def request_slot(name,own):
    return own.index(name) if name in own else 0 if name in LOCK_MOVES else -1


def reconstruct(pool,metadata,showdown,node,*,first_game=FIRST_GAME,games=200):
    """Verify all stored fields against the original generator before play."""
    start=2*first_game;count=2*games
    if games<=0 or start<0 or start+count>len(pool['seeds']):raise ValueError('invalid roster range for pool')
    seeds=pool['seeds'][start:start+count].tolist()
    if seeds!=list(range(seeds[0],seeds[0]+count)):raise ValueError('contiguous original seeds required')
    command=[node,str(ROOT/'gpu_engine/generate_teams.cjs'),str(showdown),str(count),str(seeds[0]),metadata['source_commit_label']]
    raw=subprocess.check_output(command,text=True)
    records=[json.loads(x) for x in raw.splitlines()];header=records[0]
    for key in ('compiled_tree','rng_dependency','vocabulary','node_version'):
        if header[key]!=metadata[key]:raise ValueError(f'generator binding differs: {key}')
    if len(records)!=count+2 or records[-1]!={'kind':'terminal','team_count':count}:raise ValueError('incomplete regeneration')
    fields=('species','level','types','stats','moves','pp','item','ability','nature','ivs','evs','hidden_power_type','hidden_power_power')
    for index,row in enumerate(records[1:-1]):
        if row['kind']!='team' or row['index']!=index or row['seed']!=seeds[index]:raise ValueError('regenerated roster differs')
        for field in fields:
            if [mon[field] for mon in row['members']]!=pool[field][start+index].tolist():
                raise ValueError(f'accepted tensor differs: team {start+index}/{field}')
    packed=[]
    for lo in range(0,len(seeds),PACKED_CHUNK):
        chunk=seeds[lo:lo+PACKED_CHUNK]
        packed.extend(json.loads(subprocess.check_output(
            [node,str(ROOT/'gpu_engine/regenerate_packed.cjs'),str(showdown)],input=json.dumps(chunk),text=True)))
    if [r['seed'] for r in packed]!=seeds or any(not r['packed'] for r in packed):raise ValueError('packed roster differs')
    return packed,dict(first_game=first_game,games=games,team_indices=[start,start+count],original_seed_range=[seeds[0],seeds[-1]],
        regeneration_sha256=hashlib.sha256(raw.encode()).hexdigest(),all_stored_fields_reconciled=list(fields),
        packed_sets_sha256=hashlib.sha256(json.dumps(packed,sort_keys=True).encode()).hexdigest())


def effect_draws(keys):
    """ChanceInputs.effect exactly as design 2.1 derives it from the step's split keys."""
    old=jax.vmap(lambda key:jax.random.randint(jax.random.fold_in(key,EFFECT_SALT),(2,4),0,
        j.array(EFFECT_BOUNDS[:4],j.int32)))(keys)
    attract=jax.vmap(lambda key:jax.random.randint(jax.random.fold_in(key,INFATUATION_SALT),(2,1),0,2))(keys)
    return j.concatenate((old,attract),axis=-1)


def initialize_comparison_genders(state,metadata,showdown,node,root_ids):
    """Fresh, addressed constructor values coupled to actual Showdown samples.

    This is a prospective comparison cohort, never a reconstruction of genders
    missing from an old recorded battle. Existing pool tensors/turn keys stay
    unchanged. The original fixed-gender sets are checked again by the JS hook.
    """
    from .gender import initialize_genders
    policy=json.loads(subprocess.check_output([node,str(ROOT/'gpu_engine/comparison_gender_policy.cjs'),str(showdown)],
        input=json.dumps(metadata),text=True))
    return initialize_genders(state,policy,metadata['vocabulary']['species'],
        seed=719,domain=1129595218,root_ids=np.asarray(root_ids,dtype=np.uint32))


def gender_initialization(state):
    values=np.asarray(state.gender)
    if values.shape!=(1,2,6) or not np.isin(values,[0,1,2]).all():
        raise ValueError('comparison requires retained per-party gender')
    return dict(genders=values[0].tolist(),allow_inert_gender=False)


def chance_tape(state,game,index,saved_effect=None):
    """Tape v6. A suspended turn replays its saved block, except fresh entry ties;
    `effect` comes from the
    engine's saved effect_draws (fidelity R), else (an engine without the leaf) from
    the caller's copy of the suspended turn's tape (saved_effect), else it is freshly derived."""
    split=jax.vmap(lambda key:jax.random.split(key,2))(state.keys)[:,1]
    draws=jax.vmap(lambda key:jax.random.randint(key,(2,12),0,j.array([2,100,100,100,16,16,100,4,8,2,2,2],j.int32)))(split)
    secondary=jax.vmap(lambda key:jax.random.randint(jax.random.fold_in(key,1618033),(2,),0,100))(split)
    sleep=jax.vmap(lambda key:jax.random.randint(jax.random.fold_in(key,1414213),(2,),0,60))(split)
    phazing=jax.vmap(lambda key:jax.random.randint(jax.random.fold_in(key,PHAZING_SALT),(2,),0,60))(split)
    effect=np.asarray(effect_draws(split))[0].tolist()
    shed_skin=jax.vmap(lambda key:jax.random.randint(jax.random.fold_in(key,SHED_SKIN_SALT),(2,),0,100))(split)
    random_power=jax.vmap(lambda key:jax.random.randint(jax.random.fold_in(key,RANDOM_POWER_SALT),(2,),0,
        RANDOM_POWER_BOUND))(split)
    residual_ties=jax.vmap(lambda key:jax.random.randint(jax.random.fold_in(key,RESIDUAL_TIES_SALT),(RESIDUAL_TIES_COLUMNS,),0,
        RESIDUAL_TIES_BOUND))(split)
    multihit=jax.vmap(lambda key:jax.random.randint(jax.random.fold_in(key,MULTIHIT_SALT),(2,len(MULTIHIT_BOUNDS)),0,
        j.array(MULTIHIT_BOUNDS,j.int32)))(split)
    delayed_accuracy=jax.vmap(lambda key:jax.random.randint(jax.random.fold_in(key,DELAYED_ACCURACY_SALT),(2,),0,
        DELAYED_ACCURACY_BOUND))(split)
    lock_fatigue=jax.vmap(lambda key:jax.random.randint(jax.random.fold_in(key,LOCK_FATIGUE_SALT),(2,),0,
        LOCK_FATIGUE_BOUND))(split)
    item_pick=jax.vmap(lambda key:jax.random.randint(jax.random.fold_in(key,ITEM_PICK_SALT),(2,),0,
        ITEM_PICK_BOUND))(split)
    quick_claw=jax.vmap(lambda key:jax.random.randint(jax.random.fold_in(key,QUICK_CLAW_SALT),(),0,QUICK_CLAW_BOUND))(split)
    held_extra=jax.vmap(lambda key:jax.random.randint(jax.random.fold_in(key,HELD_EXTRA_SALT),(2,len(HELD_EXTRA_BOUNDS)),0,
        j.array(HELD_EXTRA_BOUNDS,j.int32)))(split)
    # The battle-wide roll changes only on a move request: a replacement or resumed step keeps the state's own (-1: none).
    if hasattr(state,'quick_claw_draw') and (bool(np.asarray(state.pending_residual)[0]) or bool(np.asarray(state.forced_switch)[0].any())):
        quick_claw=state.quick_claw_draw
    crit_third=jax.vmap(lambda key:jax.random.randint(jax.random.fold_in(key,CRIT_THIRD_SALT),(2,CRIT_THIRD_HITS),0,
        CRIT_THIRD_BOUND))(split)
    conversion_type=jax.vmap(lambda key:jax.random.randint(jax.random.fold_in(key,CONVERSION_TYPE_SALT),(2,),0,
        CONVERSION_TYPE_BOUND))(split)
    bounce_accuracy=jax.vmap(lambda key:jax.random.randint(jax.random.fold_in(key,BOUNCE_ACCURACY_SALT),(2,),0,
        BOUNCE_ACCURACY_BOUND))(split)
    caller_pick=jax.vmap(lambda key:jax.random.randint(jax.random.fold_in(key,CALLER_PICK_SALT),(2,),0,CALLER_PICK_BOUND))(split)
    metronome=jax.vmap(lambda key:jax.random.randint(jax.random.fold_in(key,METRONOME_SALT),(2,),0,METRONOME_BOUND))(split)
    entry=jax.vmap(lambda key,count:jax.random.randint(jax.random.fold_in(
        key,j.uint32(982451653)+count.astype(j.uint32)),(2,),0,2))(state.keys,state.replacement_count)
    resuming=bool(np.asarray(state.pending_residual)[0])
    if resuming:
        draws=state.residual_draws;secondary=state.secondary_draws;sleep=state.sleep_talk_draws
        phazing=state.phazing_draws
        if hasattr(state,'shed_skin_draws'):shed_skin=state.shed_skin_draws
        if hasattr(state,'random_power_draws'):random_power=state.random_power_draws
        if hasattr(state,'residual_tie_draws'):residual_ties=state.residual_tie_draws
        if hasattr(state,'multihit_draws'):multihit=state.multihit_draws
        if hasattr(state,'delayed_accuracy_draws'):delayed_accuracy=state.delayed_accuracy_draws
        if hasattr(state,'lock_fatigue_draws'):lock_fatigue=state.lock_fatigue_draws
        if hasattr(state,'item_pick_draws'):item_pick=state.item_pick_draws
        if hasattr(state,'held_extra_draws'):held_extra=state.held_extra_draws
        # Gen 3 batch W18: a resumed turn replays the saved copy, exactly as the lines above do for the older banks.
        if hasattr(state,'crit_third_draws'):crit_third=state.crit_third_draws
        if hasattr(state,'conversion_type_draws'):conversion_type=state.conversion_type_draws
        if hasattr(state,'bounce_accuracy_draws'):bounce_accuracy=state.bounce_accuracy_draws
        if hasattr(state,'caller_pick_draws'):caller_pick,metronome=state.caller_pick_draws,state.metronome_draws
        if hasattr(state,'effect_draws'):effect=np.asarray(state.effect_draws)[0].tolist()
        elif saved_effect is not None:effect=[list(row) for row in saved_effect]
    return dict(schema=TAPE_SCHEMA,nonce=f'{game}:{index}',draws=np.asarray(draws)[0].tolist(),
        secondary=np.asarray(secondary)[0].tolist(),sleep_talk=np.asarray(sleep)[0].tolist(),effect=effect,
        phazing=np.asarray(phazing)[0].tolist(),entry_ties=np.asarray(entry)[0].tolist(),resuming=resuming,
        shed_skin=np.asarray(shed_skin)[0].tolist(),random_power=np.asarray(random_power)[0].tolist(),
        residual_ties=np.asarray(residual_ties)[0].tolist(),
        multihit=np.asarray(multihit)[0].tolist(),
        delayed_accuracy=np.asarray(delayed_accuracy)[0].tolist(),
        lock_fatigue=np.asarray(lock_fatigue)[0].tolist(),
        item_pick=np.asarray(item_pick)[0].tolist(),
        quick_claw=int(np.asarray(quick_claw)[0]),held_extra=np.asarray(held_extra)[0].tolist(),
        crit_third=np.asarray(crit_third)[0].tolist(),
        conversion_type=np.asarray(conversion_type)[0].tolist(),
        bounce_accuracy=np.asarray(bounce_accuracy)[0].tolist(),
        caller_pick=np.asarray(caller_pick)[0].tolist(),metronome=np.asarray(metronome)[0].tolist())


def initial_chance(state, *, allow_inert_gender):
    """Compose the unsplit initial tie with retained per-party constructor genders.

    Older states with no retained gender keep the legacy initializer contract.
    A supplied gender row must be complete and valid; it never uses inert draws.
    """
    tie=jax.vmap(lambda key:jax.random.randint(jax.random.fold_in(key,314159),(),0,2))(state.keys)
    initial=dict(allow_inert_gender=allow_inert_gender,initial_tie=int(np.asarray(tie)[0]))
    if hasattr(state,'gender'):
        values=np.asarray(state.gender)
        if values.shape!=(1,2,6):raise ValueError('comparison requires retained per-party gender')
        if not np.all(values==-1):initial.update(gender_initialization(state))
    return initial


def native_view(snapshot,original,vocab):
    battle=snapshot.bridge_snapshot['battle'];parties=[];active=[]
    for side in range(2):
        rows=battle['sides'][side]['pokemon'];ordered={}
        for mon in rows:
            identity=toid(mon['set']['species'])
            if identity not in original[side] or identity in ordered:raise ValueError('party identity not stable/unique')
            ordered[identity]=mon
        if len(ordered)!=6:raise ValueError('six original party identities required')
        active.append(original[side].index(toid(rows[0]['set']['species'])))
        parties.append([ordered[name] for name in original[side]])
    return battle,parties,active


def _attract_source(battle,original,side,relation):
    """The attract condition's effectState.source as the opposing side's original party index (-1 without one)."""
    if not relation:return -1
    reference=relation.get('source') if isinstance(relation,dict) else None
    match=re.fullmatch(r'\[Pokemon:p([12])([a-f])\]',reference) if isinstance(reference,str) else None
    if match is None:return 'UNRESOLVED'
    owner=int(match[1])-1;current=ord(match[2])-ord('a')
    if owner!=1-side:return 'SAME_SIDE'
    rows=battle['sides'][owner]['pokemon']
    return original[owner].index(toid(rows[current]['set']['species']))


def compare(state,snapshot,original,vocab,*,initial=False,full_state=False,checked=None):
    """Differences between the reference and the tensor state. ``checked``, when a list, receives the name of
    every field this call compared (whether or not it differed); the comparison itself is unchanged."""
    battle,parties,active=native_view(snapshot,original,vocab)
    differences=[]
    def check(field,native,gpu):
        if checked is not None:checked.append(field)
        if native!=gpu:differences.append(dict(field=field,showdown=native,gpu=gpu))
    check('active_party_indices',active,np.asarray(state.active)[0].tolist())
    if initial or full_state:
        expected=WEATHER_NAMES[int(state.weather[0])]
        raw_weather=(battle.get('field') or {}).get('weather','')
        check('initial_weather' if initial else 'weather',WEATHER_FROM_SHOWDOWN.get(raw_weather,raw_weather),expected)
    for side in range(2):
        for slot,mon in enumerate(parties[side]):
            prefix=f'{side}:{slot}:'
            check(prefix+'hp',mon['hp'],int(state.hp[0,side,slot]))
            if int(state.gender[0,side,slot])>=0:
                check(prefix+'gender',{'':0,'N':0,'M':1,'F':2}[mon.get('gender','')],int(state.gender[0,side,slot]))
            check(prefix+'attract','attract' in mon.get('volatiles',{}),bool(int(state.volatile[0,side,slot])&128))
            if hasattr(state,'attract_source'):
                # The relation's recorded source, mapped from the simulator's own reference ([Pokemon:pNx], x its
                # current position) to the opposing original party index; -1 without the relation.
                relation=mon.get('volatiles',{}).get('attract')
                check(prefix+'attract_source',_attract_source(battle,original,side,relation),
                    int(state.attract_source[0,side,slot]))
            # Showdown serializes a KO as status="fnt"; the tensor keeps
            # major status separate from HP/faint. Compare major status only
            # while either representation is alive, retaining independent KO
            # checks. This never resumes a previously stopped trajectory.
            if mon['hp']>0 or int(state.hp[0,side,slot])>0:
                check(prefix+'status',mon['status'],STATUS[int(state.status[0,side,slot])])
            check(prefix+'fainted',bool(mon['fainted']),int(state.hp[0,side,slot])<=0)
            if initial:
                check(prefix+'max_hp',mon['maxhp'],int(state.max_hp[0,side,slot]))
                check(prefix+'stats',[mon['maxhp']]+[mon['storedStats'][s] for s in ('atk','def','spa','spd','spe')],state.stats[0,side,slot].tolist())
                check(prefix+'ability',mon['ability'],vocab['abilities'][int(state.ability[0,side,slot])])
                check(prefix+'boosts',[mon['boosts'][s] for s in ('atk','def','spa','spd','spe','accuracy','evasion')],state.boosts[0,side,slot].tolist())
                check(prefix+'item',mon['item'],vocab['items'][int(state.item[0,side,slot])] if int(state.item[0,side,slot]) else '')
                expected=[canonical(vocab['moves'][int(x)]) for x in state.moves[0,side,slot] if int(x)]
                check(prefix+'moves',[x['id'] for x in mon['moveSlots']],expected)
                check(prefix+'pp',[x['pp'] for x in mon['moveSlots']],state.pp[0,side,slot,:len(expected)].tolist())
            elif full_state:
                if (mon['hp']>0 or int(state.hp[0,side,slot])>0) and mon['status']=='slp':
                    check(prefix+'status_counter',(mon.get('statusState') or {}).get('time'),int(state.status_counter[0,side,slot]))
                check(prefix+'item',mon.get('item',''),vocab['items'][int(state.item[0,side,slot])] if int(state.item[0,side,slot]) else '')
                if hasattr(state,'item_knocked'):
                    check(prefix+'item_knocked',bool(mon.get('itemKnockedOff',False)),bool(state.item_knocked[0,side,slot]))
                n_moves=len(mon['moveSlots'])
                check(prefix+'pp',[x['pp'] for x in mon['moveSlots']],[int(x) for x in state.pp[0,side,slot,:n_moves]])
        if full_state and not initial:
            slot=active[side]
            if slot==int(state.active[0,side]):
                mon=parties[side][slot]
                if mon['hp']>0 and int(state.hp[0,side,slot])>0:
                    prefix=f'{side}:{slot}:'
                    check(prefix+'boosts',[mon['boosts'][s] for s in ('atk','def','spa','spd','spe','accuracy','evasion')],
                        state.boosts[0,side,slot].tolist())
                    check(prefix+'ability',mon['ability'],vocab['abilities'][int(state.ability[0,side,slot])])
                    if mon.get('types') is not None:
                        check(prefix+'types',[t.lower() for t in mon['types']],
                            [vocab['types'][int(x)] for x in state.types[0,side,slot] if int(x)])
                    vols=mon.get('volatiles',{})
                    enc=vols.get('encore') or {}
                    check(prefix+'encore_counter',enc.get('duration') or 0,int(state.encore_counter[0,side,slot]))
                    enc_move=int(state.encore_move[0,side,slot])
                    check(prefix+'encore_move',canonical(enc.get('move') or ''),canonical(vocab['moves'][enc_move]) if enc_move else '')
                    cl=vols.get('choicelock') or {}
                    cm=int(state.choice_move[0,side,slot])
                    check(prefix+'choice_move',canonical(cl.get('move') or ''),canonical(vocab['moves'][cm]) if cm else '')
                    sub=vols.get('substitute') or {}
                    check(prefix+'substitute_hp',sub.get('hp') or 0,int(state.substitute_hp[0,side,slot]))
    return differences


def requested_seats(state):
    """The kernel's own request law, independent of the reference requests."""
    from .request_law import seat_requests
    names=('hp','active','forced_switch','done','queued_switch_target')
    host=SimpleNamespace(**{name:np.asarray(getattr(state,name)) for name in names if getattr(state,name,None) is not None})
    return seat_requests(host,done=host.done,xp=np).requested[0]


def completion(state,terminal,*,turn_cap=20):
    """Never pass a one-sided terminal or an unfinished capped turn."""
    native_done=terminal is not None;gpu_done=bool(state.done[0])
    if native_done!=gpu_done:
        return 'TERMINAL_MISMATCH',[dict(field='terminal',showdown=native_done,gpu=gpu_done)]
    if native_done:
        native_winner={'p1':0,'p2':1,None:2}[terminal.winner]
        if terminal.capped or native_winner!=int(state.winner[0]):
            return 'TERMINAL_MISMATCH',[dict(field='winner_or_cap',showdown=[native_winner,terminal.capped],gpu=[int(state.winner[0]),False])]
        return 'MATCHED_TERMINAL',None
    if turn_cap is not None and turn_cap>0:
        hp=np.take_along_axis(np.asarray(state.hp),np.asarray(state.active)[...,None],axis=2)[...,0]
        queued=getattr(state,'queued_switch_target',None)
        has_queued=False if queued is None else bool(np.any(np.asarray(queued)[0]>=0))
        boundary=not bool(state.pending_residual[0]) and not has_queued and not np.any(np.asarray(state.forced_switch)[0] | (hp[0]<=0))
        if int(state.turn[0])>=turn_cap and boundary:
            return ('MATCHED_THROUGH_TURN20' if turn_cap==20 else f'MATCHED_THROUGH_TURN{turn_cap}'),None
    return None,None


def boundary_projection(state,snapshot,original,vocab):
    """Bounded context retained at the stopped boundary, never used as repair."""
    try:
        battle,parties,active=native_view(snapshot,original,vocab)
        fields=('hp','maxhp','status','statusState','boosts','ability','item','moveSlots','volatiles','fainted')
        return dict(gpu={name:np.asarray(getattr(state,name))[0].tolist() for name in state._fields},
            showdown=dict(turn=battle.get('turn'),field=battle.get('field'),active=active,
                parties=[[{k:mon.get(k) for k in fields} for mon in party] for party in parties],
                requests=snapshot.bridge_snapshot.get('boundaryRequests'),log_tail=battle.get('log',[])[-80:]))
    except Exception as error:return dict(capture_error=str(error))


_MISSING_TRAPPED=object()


def _validated_trapped(mon,player):
    """Strictly validate the serialized simulator active-Pokemon trapped field."""
    raw=mon.get('trapped',_MISSING_TRAPPED) if isinstance(mon,Mapping) else _MISSING_TRAPPED
    if raw is _MISSING_TRAPPED:
        raise ValueError(f'{player}: missing simulator trapped state')
    if type(raw) is bool:
        return raw
    if type(raw) is str and raw=='hidden':
        return raw
    raise ValueError(f'{player}: invalid simulator trapped state: {raw!r}')


def _optional_request_bool(active_req,key,player):
    """Validate an optional player-facing request boolean flag strictly (rejecting non-bools such as 0 or 1)."""
    if key not in active_req:
        return False
    value=active_req[key]
    if type(value) is not bool:
        raise ValueError(f'{player}: invalid request {key} flag: {value!r}')
    return value


def _simulator_truth_mask(env,player,request,active_mon):
    """Return the simulator's executable legal mask and any newly-legal voluntary switches.

    Called only for requested seats (player in env.requested_players()). Refuses by name
    when the snapshot request for that requested seat is missing, malformed, waiting, or
    inconsistent with an actionable ordinary or forced-replacement request.
    """
    env_mask=tuple(bool(x) for x in env.legal_actions(player))
    if not isinstance(request,Mapping):
        raise ValueError(f'{player}: missing or malformed snapshot request')
    if 'wait' in request:
        wait_val=request['wait']
        if type(wait_val) is not bool:
            raise ValueError(f'{player}: invalid request wait flag: {wait_val!r}')
        if wait_val is True:
            raise ValueError(f'{player}: requested seat has waiting snapshot request')
    if 'forceSwitch' in request:
        if 'active' in request:
            raise ValueError(f'{player}: contradictory snapshot request has both forceSwitch and active')
        force_switch=request['forceSwitch']
        if not (isinstance(force_switch,list) and len(force_switch)==1 and force_switch[0] is True):
            raise ValueError(f'{player}: malformed forceSwitch in snapshot request: {force_switch!r}')
        return env_mask,frozenset()
    active_rows=request.get('active')
    if not (isinstance(active_rows,list) and active_rows and isinstance(active_rows[0],Mapping)):
        raise ValueError(f'{player}: requested seat missing actionable active[0] in snapshot request')
    active_req=active_rows[0]
    req_trapped=_optional_request_bool(active_req,'trapped',player)
    req_maybe=_optional_request_bool(active_req,'maybeTrapped',player)
    raw=_validated_trapped(active_mon,player)
    hp=active_mon.get('hp') if isinstance(active_mon,Mapping) else None
    active_fainted=bool(active_mon.get('fainted')) or (
        isinstance(hp,(int,float)) and not isinstance(hp,bool) and hp<=0)
    if raw is False and req_trapped:
        raise ValueError(f'{player}: contradictory trapped boundary: request trapped=True with simulator trapped=False')
    allow_maybe=(raw is False) and (not active_fainted)
    sim_mask=tuple(bool(x) for x in _legal_action_mask(request,allow_maybe_trapped=allow_maybe))
    if raw is True or raw=='hidden' or active_fainted:
        sim_mask=sim_mask[:4]+(False,)*(len(sim_mask)-4)
    exceptional=frozenset(a for a in range(len(sim_mask)) if sim_mask[a] and not env_mask[a])
    if exceptional:
        if (not allow_maybe) or (not req_maybe) or req_trapped or any(a<4 for a in exceptional):
            raise ValueError(f'{player}: invalid exceptional action expansion: {sorted(exceptional)}')
    return sim_mask,exceptional


def _step_reference(env,native,snapshot,original,vocab):
    """Submit chosen reference actions, using env.step on every default path.

    Calls env._submit_step_choices directly only when a requested seat chose a
    voluntary switch newly legal because simulator trapped is False while the
    player-facing request carried maybeTrapped without a visible trap.
    """
    requested=tuple(env.requested_players())
    needs_bypass=False
    for player in requested:
        if player in native:
            action=native[player]
            env_mask=env.legal_actions(player)
            if type(action) is int and 0<=action<len(env_mask) and not env_mask[action]:
                needs_bypass=True
                break
    if not needs_bypass:
        return env.step(native)
    if not requested:
        raise LocalShowdownError('Cannot step without requested players.')
    missing=[player for player in requested if player not in native]
    if missing:
        raise LocalShowdownError(f"Missing actions for requested players: {', '.join(missing)}.")
    extra=[player for player in native if player not in requested]
    if extra:
        raise LocalShowdownError(f"Unexpected actions for unrequested players: {', '.join(extra)}.")
    if env._battle_token is None:
        raise LocalShowdownError('Cannot step without an active battle token.')
    _,parties,active=native_view(snapshot,original,vocab)
    requests=snapshot.bridge_snapshot.get('boundaryRequests')
    choices={}
    for player in requested:
        side=0 if player=='p1' else 1
        action=native[player]
        if type(action) is not int:
            raise ValueError(f'{player}: action_index must be an int.')
        local=env._state_for_player(player)
        env_mask=tuple(bool(x) for x in local.legal_action_mask)
        if 0<=action<len(env_mask) and env_mask[action]:
            try:
                choices[player]=showdown_choice_for_action(local,action)
            except ValueError as exc:
                raise ValueError(f'{player}: {exc}') from exc
            continue
        req=requests.get(player) if isinstance(requests,Mapping) else None
        sim_mask,exceptional=_simulator_truth_mask(env,player,req,parties[side][active[side]])
        if action not in exceptional:
            raise ValueError(f'{player}: action_index {action} is not an eligible exceptional voluntary switch.')
        try:
            choices[player]=showdown_choice_for_action(dataclasses.replace(local,legal_action_mask=sim_mask),action)
        except ValueError as exc:
            raise ValueError(f'{player}: {exc}') from exc
    payload={'type':'choices','battleId':env._battle_token,'choices':choices}
    return env._submit_step_choices(choices=choices,payload=payload)


def reference_actions(env,state,snapshot,original,vocab,rng,*,choose=True):
    """Map full reference legal sets to original-party/canonical-move identities."""
    battle,parties,active=native_view(snapshot,original,vocab)
    mask=np.asarray(transition.action_mask(state,reference_actions.table))[0]
    req_mask=np.asarray(request_view.request_mask(state,reference_actions.table))[0]
    gpu={};native={};maps={};differences=[]
    requested=requested_seats(state)
    native_requested=set(env.requested_players())
    expected_requested={p for s,p in enumerate(('p1','p2')) if requested[s]}
    if native_requested!=expected_requested:
        differences.append(dict(field='requested_players',showdown=sorted(native_requested),gpu=sorted(expected_requested)))
    requests=snapshot.bridge_snapshot.get('boundaryRequests')
    def _translate(a,local_choice,request,side,player,*,record_identity_error):
        choice=showdown_choice_for_action(local_choice,a);kind,number=choice.split();number=int(number)-1
        if kind=='switch':
            identity=toid(battle['sides'][side]['pokemon'][number]['set']['species'])
            target=original[side].index(identity)
            return 4+[s for s in range(6) if s!=active[side]].index(target)
        name=canonical(request['active'][0]['moves'][number]['id'])
        own=[canonical(vocab['moves'][int(x)]) for x in state.moves[0,side,active[side]]]
        translated=request_slot(name,own)
        if translated<0:
            if record_identity_error:
                differences.append(dict(field=player+':action_identity',showdown=name,gpu=own))
            return -1  # e.g. unsupported Transform: first mismatch, never a harness retry
        return translated
    for side,player in enumerate(('p1','p2')):
        mapping={};actual_req=set()
        if player in native_requested:
            local=env._state_for_player(player)
            request=requests.get(player) if isinstance(requests,Mapping) else None
            sim_mask,_=_simulator_truth_mask(env,player,request,parties[side][active[side]])
            local_mask=tuple(bool(x) for x in local.legal_action_mask)
            local_for_choice=local if sim_mask==local_mask else dataclasses.replace(local,legal_action_mask=sim_mask)
            for a,legal in enumerate(sim_mask):
                if not legal:continue
                translated=_translate(a,local_for_choice,request,side,player,record_identity_error=True)
                if translated<0:continue
                mapping[a]=translated
            req_view_mask=tuple(bool(x) for x in _legal_action_mask(request,allow_maybe_trapped=True))
            local_for_req=local if req_view_mask==local_mask else dataclasses.replace(local,legal_action_mask=req_view_mask)
            for a,legal in enumerate(req_view_mask):
                if not legal:continue
                if a in mapping:
                    actual_req.add(mapping[a])
                else:
                    translated=_translate(a,local_for_req,request,side,player,record_identity_error=False)
                    if translated>=0:
                        actual_req.add(translated)
        expected=set(np.flatnonzero(mask[side]).tolist()) if requested[side] else set();actual=set(mapping.values())
        if expected!=actual:differences.append(dict(field=player+':legal_actions',showdown=sorted(actual),gpu=sorted(expected)))
        expected_req=set(np.flatnonzero(req_mask[side]).tolist()) if requested[side] else set()
        if expected_req!=actual_req:
            differences.append(dict(field=player+':request_legal_actions',showdown=sorted(actual_req),gpu=sorted(expected_req)))
        if mapping and choose:
            chosen=rng.choice(sorted(mapping));native[player]=chosen;gpu[side]=mapping[chosen]
        maps[player]=mapping
    return native,j.array([[gpu.get(0,0),gpu.get(1,0)]],j.int32),differences,maps


def protocol_completed(rows,*,expected=200):
    return len(rows)==expected and all(row['status']!='HARNESS_ERROR' for row in rows)


def run_one_game(state,packed_p1,packed_p2,metadata,showdown,node,format_id,advance,*,
                 game,seed_offset,turn_cap=20,request_cap=200,full_state=False,compact=False,
                 step_observer=None,warm=None):
    """Run one coupled game between Showdown and the GPU engine; never repairs state."""
    original=[[metadata['vocabulary']['species'][int(x)] for x in state.species[0,s]] for s in range(2)]
    row=dict(game_id=game,team_ids=[2*game,2*game+1],steps=[],request_steps=0,status='REQUEST_CAP',first_divergence=None)
    rng=random.Random(f'gpu-fidelity-actions-v1:{game}')
    own_temp=warm is None
    temp_ctx=tempfile.TemporaryDirectory(prefix='pokezero-fidelity-') if own_temp else None
    needs_reset=False
    try:
        if own_temp:
            folder=Path(temp_ctx.__enter__());bridge=folder/'bridge.mjs'
            # LocalShowdownConfig resolves symlinks, so use a tiny owned
            # launcher whose argv path still identifies this temp directory.
            bridge.write_text('await import('+json.dumps((ROOT/'gpu_engine/fidelity_bridge.mjs').as_uri())+');\n')
            control=folder/'chance.json';audit=folder/'chance-audit.jsonl';initializing=folder/'initializing.json'
            env=LocalShowdownEnv(LocalShowdownConfig(showdown_root=showdown,node_binary=node,bridge_path=bridge,
                feature_masks=ObservationFeatureMasks(transition_token_budget=0)))
        else:
            folder,control,audit,initializing,env=warm
            control.unlink(missing_ok=True);audit.unlink(missing_ok=True);initializing.unlink(missing_ok=True)
        # Retain the addressed constructor genders and the unsplit initial entry coin.
        initial=initial_chance(state,allow_inert_gender=False)
        initial.update(gender_initialization(state))
        if hasattr(state,'quick_claw_draw'):initial['quick_claw_deferred']=True
        initializing.write_text(json.dumps(initial))
        try:
            # Only the battle format carries the clause; the parsed observation
            # (unused here beyond legal sets) keeps the plain Custom Game format.
            env.reset_with_start_override(seed=670000000+seed_offset,start_override=BattleStartOverride(
                player_teams={'p1':packed_p1,'p2':packed_p2},
                format_id=format_id,observation_format_id='gen3customgame'))
            initializing.unlink(missing_ok=True)
            initial_events=[json.loads(line) for line in audit.read_text().splitlines()] if audit.exists() else []
            if not compact:row['initial_chance_audit']=initial_events
            if audit.exists():audit.unlink()
            snapshot=env.snapshot()
            if step_observer is not None:
                step_observer.on_initial(game,snapshot,initial_events,original,metadata['vocabulary'])
            checked=[]
            diff=compare(state,snapshot,original,metadata['vocabulary'],initial=True,full_state=full_state,checked=checked)
            compared=getattr(step_observer,'on_compared',None)
            if compared is not None:compared(game,-1,state,None,initial_events,checked)
            if any(e['kind']=='INITIAL_RANDOM' for e in initial_events):
                row.update(status='UNRESOLVED_INITIAL_CHANCE',first_divergence=diff or None)
                if compact:row['initial_chance_audit']=initial_events
                needs_reset=True
            elif diff:
                row.update(status='INITIAL_CONTRACT_MISMATCH',first_divergence=diff)
                if compact:
                    row['initial_chance_audit']=initial_events
                    row['native_log_tail']=snapshot.bridge_snapshot['battle'].get('log',[])[-80:]
            else:
                saved_effect=None
                prev_log_len=len(snapshot.bridge_snapshot['battle'].get('log',[]))
                for index in range(request_cap):
                    native,actions,diff,maps=reference_actions(env,state,snapshot,original,metadata['vocabulary'],rng)
                    if diff:
                        row.update(status='LEGAL_ACTION_MISMATCH',first_divergence=diff)
                        if compact:
                            row['mismatch_step']=index
                            row['native_log_tail']=snapshot.bridge_snapshot['battle'].get('log',[])[-80:]
                        break
                    if not native:row['status']='NO_REFERENCE_REQUEST';break
                    pre_snapshot=snapshot
                    if not compact:
                        row.pop('post_boundary',None);row.pop('native_log_tail',None)
                        row['pre_boundary']=boundary_projection(state,snapshot,original,metadata['vocabulary'])
                    tape=chance_tape(state,game,index,saved_effect);control.write_text(json.dumps(tape))
                    if not bool(np.asarray(state.pending_residual)[0]):saved_effect=tape['effect']
                    step=dict(index=index,showdown_actions=native,gpu_actions=actions.tolist(),identity_maps=maps,chance=tape)
                    failure=None
                    try:_step_reference(env,native,pre_snapshot,original,metadata['vocabulary'])
                    except Exception as error:failure=str(error)
                    finally:control.unlink(missing_ok=True)
                    events=[json.loads(line) for line in audit.read_text().splitlines()] if audit.exists() else []
                    step['chance_audit']=events;step['reference_error']=failure
                    # Audit is retained per request, never reparsed into a repaired state.
                    if audit.exists():audit.unlink()
                    if not compact:row['steps'].append(step)
                    if any(e['kind']=='UNRESOLVED' for e in events):
                        if step_observer is not None:
                            step_observer.on_step_error(game,index,pre_snapshot,native,events,failure,original,metadata['vocabulary'])
                        row['status']='UNRESOLVED_CHANCE_ROLE'
                        if compact:
                            row['mismatch_step']=index;row['last_step']=step
                            row['native_log_tail']=pre_snapshot.bridge_snapshot['battle'].get('log',[])[-80:]
                        needs_reset=True;break
                    if failure:
                        if step_observer is not None:
                            step_observer.on_step_error(game,index,pre_snapshot,native,events,failure,original,metadata['vocabulary'])
                        row['status']='HARNESS_ERROR';row['error']=failure
                        if compact:row['mismatch_step']=index;row['last_step']=step
                        needs_reset=True;break
                    result=jax.block_until_ready(advance(state,actions));state=result.state
                    if bool(np.asarray(result.invalid_actions)[0]):
                        row['status']='GPU_INVALID_ACTION'
                        if compact:row['mismatch_step']=index;row['last_step']=step
                        break
                    snapshot=env.snapshot()
                    full_log=snapshot.bridge_snapshot['battle'].get('log',[])
                    step_log=full_log[prev_log_len:]
                    prev_log_len=len(full_log)
                    if step_observer is not None:
                        step_observer.on_step(game,index,pre_snapshot,snapshot,step_log,native,events,original,metadata['vocabulary'])
                    checked=[]
                    diff=compare(state,snapshot,original,metadata['vocabulary'],full_state=full_state,checked=checked)
                    compared=getattr(step_observer,'on_compared',None)
                    if compared is not None:compared(game,index,state,maps,events,checked)
                    if not compact:
                        row['post_boundary']=boundary_projection(state,snapshot,original,metadata['vocabulary'])
                        row['native_log_tail']=full_log[-80:]
                    if diff:
                        row.update(status='STATE_MISMATCH',first_divergence=diff)
                        if compact:
                            row['mismatch_step']=index;row['last_step']=step
                            row['native_log_tail']=full_log[-80:]
                        break
                    status,diff=completion(state,env.terminal(),turn_cap=turn_cap)
                    if status is not None and status.startswith('MATCHED_THROUGH_TURN'):
                        _,_,boundary_diff,_=reference_actions(env,state,snapshot,original,metadata['vocabulary'],rng,choose=False)
                        if boundary_diff:status,diff='LEGAL_ACTION_MISMATCH',boundary_diff
                    if status:
                        row.update(status=status,first_divergence=diff)
                        if compact and not is_matched_status(status):
                            row['mismatch_step']=index;row['last_step']=step
                            row['native_log_tail']=full_log[-80:]
                        break
                row['request_steps']=index+1 if 'index' in locals() else 0
        except Exception as error:
            row.update(status='HARNESS_ERROR',error=str(error));needs_reset=True
        finally:
            initializing.unlink(missing_ok=True);control.unlink(missing_ok=True)
            if own_temp:
                try:env.close()
                except Exception as error:row.update(status='HARNESS_ERROR',close_error=str(error))
    finally:
        if temp_ctx is not None:temp_ctx.__exit__(None,None,None)
    row['gpu_ordinary_turns']=int(state.turn[0])
    if own_temp:return row
    return row,needs_reset


def run(pool_path,expected_sha,showdown,node,out,format_id=SLEEP_CLAUSE_FORMAT,*,
        games=200,first_game=FIRST_GAME,turn_cap=20,request_cap=200,full_state=False,
        compact=False,stop_on_harness_error=True,step_observer=None):
    if format_id not in FORMATS:raise ValueError(f'unsupported comparator format: {format_id}')
    blob=Path(pool_path).read_bytes();pool_sha=hashlib.sha256(blob).hexdigest()
    if expected_sha is not None and pool_sha!=expected_sha:raise ValueError('accepted pool digest differs')
    with np.load(io.BytesIO(blob),allow_pickle=False) as archive:
        metadata=json.loads(archive['metadata_utf8'].tobytes());pool={k:archive[k] for k in archive.files if k!='metadata_utf8'}
    git=lambda *args:subprocess.check_output(['git','-C',str(ROOT),*args],text=True).strip()
    bound=('gpu_engine','tests','src','scripts')
    if git('status','--porcelain','--',*bound):raise RuntimeError('dirty diagnostic source')
    source=git('rev-parse','HEAD');paths=sorted((ROOT/'gpu_engine').glob('*'))+sorted((ROOT/'scripts').glob('battle_bridge*.mjs'))+sorted((ROOT/'src').rglob('*.py'))
    hashes=lambda:{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths if p.is_file()}
    before=hashes();packed,roster=reconstruct(pool,metadata,showdown,node,first_game=first_game,games=games)
    table=transition.tables_from_metadata(metadata);reference_actions.table=table
    base=transition.state_from_pool(pool,np.arange(2*first_game,2*(first_game+games)).reshape(games,2),seed=719)
    base=base._replace(keys=jax.vmap(lambda n:jax.random.fold_in(jax.random.PRNGKey(719),n))(j.arange(first_game,first_game+games)))
    base=initialize_comparison_genders(base,metadata,showdown,node,np.arange(first_game,first_game+games))
    base=jax.block_until_ready(transition.initialize(base,table));advance=jax.jit(lambda s,a:transition.step(s,a,table))
    header=dict(schema='pokezero.gpu_fidelity_trace.v1',source_commit=source,source_sha256=before,pool_sha256=pool_sha,
        roster=roster,format=FORMATS[format_id],format_id=format_id,chance_tape_schema=TAPE_SCHEMA,ordinary_turn_cap=turn_cap,request_cap=request_cap,
        action_law='Uniform over complete reference legal actions, per-game string-seeded RNG; no mask intersection or state repair',
        chance='Known semantic raw inputs coupled; unknown/repeated/raw native roles stop unresolved; initialization RNG separately audited and unresolved except documented inert gender/QuickClaw setup; no native PRNG-stream parity',
        scope='Unfiltered original real teams; HP/status/faints/active identities at each normalized request; full original tensor regeneration and initial represented-state contract',
        jax=jax.__version__,backend=jax.default_backend())
    rows=[];journal=out.with_suffix('.jsonl')
    with journal.open('x') as stream:
        stream.write(json.dumps(dict(kind='ENTRY',**header))+'\n');stream.flush()
        for offset in range(games):
            game=first_game+offset;state=jax.tree.map(lambda x:x[offset:offset+1],base)
            row=run_one_game(state,packed[2*offset]['packed'],packed[2*offset+1]['packed'],metadata,showdown,node,
                format_id,advance,game=game,seed_offset=offset,turn_cap=turn_cap,request_cap=request_cap,
                full_state=full_state,compact=compact,step_observer=step_observer)
            if not compact:row.pop('request_steps',None)
            rows.append(row)
            stream.write(json.dumps(dict(kind='GAME',**row))+'\n');stream.flush()
            print(json.dumps(dict(game_id=game,status=row['status'],ordinary_turns=row['gpu_ordinary_turns'])),flush=True)
            if stop_on_harness_error and row['status']=='HARNESS_ERROR':break
    if git('rev-parse','HEAD')!=source or git('status','--porcelain','--',*bound) or hashes()!=before:
        raise RuntimeError('bound source changed during trace')
    counts=Counter(r['status'] for r in rows)
    matched=sum(counts[s] for s in counts if is_matched_status(s))
    result=dict(**header,protocol_completed=protocol_completed(rows,expected=games),status_counts=dict(counts),rows=rows,
        matched=matched,remaining_or_nonmatched=games-matched,
        upper_nonmatch_fraction=(games-matched)/games,gate='NOT_QUALIFIED_PENDING_MECHANIC_CLASSIFICATION')
    with out.open('x') as target:json.dump(result,target,sort_keys=True,indent=2);target.write('\n')
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--team-pool',required=True)
    p.add_argument('--expected-pool-sha',required=True,help='sha256 of --team-pool; the pool is refused when it differs');p.add_argument('--showdown-root',required=True)
    p.add_argument('--node',default='node');p.add_argument('--out',required=True)
    p.add_argument('--format',default=SLEEP_CLAUSE_FORMAT,choices=sorted(FORMATS),
        help='comparator battle format (default: Sleep Clause Mod)')
    p.add_argument('--games',type=int,default=200,help='number of team pairs to compare (default: 200)')
    p.add_argument('--first-game',type=int,default=FIRST_GAME,help='first game index in the pool (default: 50200)')
    p.add_argument('--turn-cap',type=int,default=20,help='ordinary turn cap; 0 runs to battle end (default: 20)')
    p.add_argument('--request-cap',type=int,default=200,help='maximum request steps per game (default: 200)')
    p.add_argument('--full-state',action='store_true',help='also compare weather, PP, items, boosts, types, ability and Encore every step')
    p.add_argument('--compact',action='store_true',help='omit per-step traces on matched games to bound memory/JSON size')
    a=p.parse_args();out=Path(a.out)
    if out.exists() or out.with_suffix('.jsonl').exists():raise FileExistsError('exclusive result/journal required')
    result=run(a.team_pool,a.expected_pool_sha,Path(a.showdown_root),a.node,out,format_id=a.format,
        games=a.games,first_game=a.first_game,turn_cap=(None if a.turn_cap<=0 else a.turn_cap),
        request_cap=a.request_cap,full_state=a.full_state,compact=a.compact)
    raise SystemExit(0 if result['protocol_completed'] else 1)
