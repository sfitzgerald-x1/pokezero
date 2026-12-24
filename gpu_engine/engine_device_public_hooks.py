"""Opt-in device public writes alongside the original numerical transition.

Each hook consumes operands from its actual operation, never selected actions
or a sampled opponent world. This is a knowledge carry, not an event log or a
capture/admission system. Hard source masks are not refilled on inconsistency.
"""
from typing import NamedTuple
import jax
import jax.numpy as j
from . import encoder_numeric as en
from . import engine_device_trackers as tr
from . import engine_device_negative_items as negative_items
from .absorption import FLASH_FIRE
from .public_active import NAMES as VOLATILE_NAMES
from . import engine_device_damage_history as damage_history
from . import engine_device_public_port as port
from . import engine_device_visible_belief as visible_belief
from . import lane_index as _li
from pokezero.replay_rules import engine_rules

# Same-write HP notification classes for the separate public negative-item
# updater. These are static provenance labels, not an event/witness roster.
HP_ACTION,HP_PRE_ITEM,HP_POST_ITEM,HP_UNKNOWN=range(4)

MON_KEYS=('turns_active','turns_active_total','sleep_turns','rest_sleep','toxic_stage',
          'sleep_skipped_turns','sleep_cant_pending','sleep_usable_pending',
          'confusion_turns','encore_turns','stall_counter','sub_present','meanlook_trap',
          'last_damage_dealt','last_damage_taken','switched_before_attack','stayed_and_attacked',
          'moves_shown','switches','item_swapped',
          # Fidelity M1 (design 2.5). B2's per-stint active flags (public_active: ITEM_SET from a Trick -item line,
          # ITEM_END from any -enditem, CHOICE_MOVE from the holder's own move line; ARRIVE and FAINT reset):
          # item_swapped (column 41) beside them, choice_public and choice_locked (column 40). B2's per-mon item
          # ledger (public_items: mutated, original), which survives switches: item_mutated, item_original.
          'choice_public','choice_locked','item_mutated','item_original',
          # Fidelity M2 (design 2.5): B2's WRAP_TRAP_TURNS (column 33), public turns elapsed while partiallytrapped is
          # in the bag: +1 per TURN line, reset by -end (WRAP_END), a faint or an arrival without Baton Pass.
          'wrap_trap_turns')
# Per-stint flags: zeroed at every arrival (B2 ARRIVE), a faint and an -enditem (ITEM_END).
STINT_ITEM_KEYS=('item_swapped','choice_public','choice_locked')
DEFERRED={
 'confusion_self_damage':'Ordinary direct-damage fractions are recorded; confusion self-hit damage metric remains deferred.',
}

class Context:
    # Trace-local builder only. No shared/global object and no validity cache;
    # wrappers return the immutable arrays, never this Python object.
    __slots__=('trackers','belief_tables','port_tables')
    def __init__(self,trackers,belief_tables=None,port_tables=None):
        self.trackers=trackers;self.belief_tables=belief_tables;self.port_tables=port_tables
    def _replace(self,**values):
        for key,value in values.items():setattr(self,key,value)
        return self

class PublicStepResult(NamedTuple):
    step:object
    trackers:object

class Initialized(NamedTuple):
    state:object
    trackers:object


def _r(state):return j.arange(state.hp.shape[0])
def _get(state,name,side):return _li.take(getattr(state,name),_r(state),side,_li.take(state.active,_r(state),side))
def _mask(mask,b):return j.broadcast_to(j.asarray(mask,j.bool_),(b,))

def _write(t,name,side,physical,value,use):
    r=j.arange(len(t.error));p=j.clip(physical,0,5);slot=_li.take(t.physical_to_public,r,side,p);at=j.clip(slot,0,5)
    use=use&(physical>=0)&(physical<6)&(slot>=0)&(slot<6)
    old=getattr(t,name);gate=use.reshape(use.shape+(1,)*(old.ndim-3))
    return t._replace(**{name:_li.update(old,r,(side,at),lambda v,gate,value:j.where(gate,value,v),gate,value)})

def feature(c,side,physical,name,value,use,*,add=False):
    t=c.trackers;r=j.arange(len(t.error));slot=_li.take(t.physical_to_public,r,side,j.clip(physical,0,5));at=j.clip(slot,0,5)
    use=use&(slot>=0)&(slot<6)&(physical>=0)&(physical<6)
    values=t.mon_features;old=values[name];capped=name in ('switched_before_attack','stayed_and_attacked','turns_active_total')
    def write(v,use,value):
        new=j.where(use,v+value if add else value,v)
        return j.minimum(64,new) if capped else new
    return c._replace(trackers=t._replace(mon_features={**values,name:_li.update(old,r,(side,at),write,use,value)}))

def _refresh(c,side,physical,use):
    """One actual subject's source upsert/replace; no endpoint-wide refresh."""
    physical=j.broadcast_to(j.asarray(physical,j.int32),(len(c.trackers.error),))
    return c._replace(trackers=visible_belief.refresh(c.trackers,c.belief_tables,side,physical,use))


def _narrow(c,side,physical,fact,use,kind):
    if c.belief_tables is None:return c
    t=c.trackers;r=j.arange(len(t.error));p=j.clip(physical,0,5);slot=_li.take(t.physical_to_public,r,side,p);at=j.clip(slot,0,5)
    species=_li.take(t.species,r,side,at);table=getattr(c.belief_tables,kind+'_mask')
    good=(species>=0)&(species<table.shape[0])&(fact>=0)&(fact<table.shape[1])
    bits=table[j.clip(species,0,table.shape[0]-1),j.clip(fact,0,table.shape[1]-1)]
    bits=j.where(good[:,None],bits,j.uint32(0))
    # Zero means no public fact, not evidence for a missing source variant.
    bits=j.where((fact==0)[:,None],j.uint32(0xffffffff),bits)
    use=use&(slot>=0)&(slot<6)
    c=c._replace(trackers=t._replace(belief_mask=_li.update(t.belief_mask,r,(side,at),lambda v,use,bits:j.where(use,v&bits,v),use[:,None],bits)))
    return _refresh(c,side,physical,use&(fact!=0))


def _reset_item_narrowing(c,side,physical,use):
    """B2 stops narrowing by a mutated item (design 13 item 4).

    public_items.matching_item gives key 0 once an item is mutated while
    item_belief_narrowing is False (src/pokezero/observation.py:403), so B2's
    full belief is rebuilt from the facts that still narrow it: the species
    pool, the original ability, the revealed moves and the standing ability/
    item exclusions. _narrow's AND cannot be undone, so the subject's hard mask
    is recomputed from exactly those retained facts (the same tables and gates
    as _narrow and visible_belief.exclude), then its visible basis refreshed as
    B2's mutation callback does.
    """
    if c.belief_tables is None or c.trackers.belief_mask is None:return c
    t=c.trackers;tables=c.belief_tables;b=len(t.error);r=j.arange(b)
    physical=j.broadcast_to(j.asarray(physical,j.int32),(b,))
    slot=_li.take(t.physical_to_public,r,side,j.clip(physical,0,5));at=j.clip(slot,0,5)
    use=_mask(use,b)&(slot>=0)&(slot<6)&(physical>=0)&(physical<6)
    pools=tables.species_initial_mask;species=_li.take(t.species,r,side,at)
    known=(species>0)&(species<pools.shape[0]);sp=j.clip(species,0,pools.shape[0]-1)
    hard=j.where(known[:,None],pools[sp],j.uint32(0))
    def narrowed(kind,fact):
        table=getattr(tables,kind+'_mask')
        good=(species>=0)&(species<table.shape[0])&(fact>=0)&(fact<table.shape[1])
        bits=j.where(good[:,None],table[j.clip(species,0,table.shape[0]-1),j.clip(fact,0,table.shape[1]-1)],j.uint32(0))
        return j.where((fact==0)[:,None],j.uint32(0xffffffff),bits)
    if t.original_ability is not None:hard&=narrowed('ability',_li.take(t.original_ability,r,side,at))
    if t.observed_moves is not None:
        moves=_li.take(t.observed_moves,r,side,at)
        for k in range(moves.shape[-1]):hard&=narrowed('move',moves[:,k])
    carry=t.visible_belief
    if carry is not None:
        for kind,ledger in (('ability',carry.excluded_abilities),('item',carry.excluded_items)):
            table=getattr(tables,kind+'_mask');names=_li.take(ledger,r,side,at)
            ids=j.arange(table.shape[1])
            excluded=((names[:,ids//32]>>(ids%32).astype(j.uint32)[None,:])&j.uint32(1))!=0
            rows=table[j.clip(species,0,table.shape[0]-1)]
            hard&=~j.bitwise_or.reduce(j.where(excluded[...,None],rows,j.uint32(0)),axis=1)
    c=c._replace(trackers=t._replace(belief_mask=_li.update(t.belief_mask,r,(side,at),
        lambda v,use,hard:j.where(use,hard,v),use[:,None],hard)))
    return _refresh(c,side,physical,use)


def initialize(state,belief_tables=None,*,port_tables=None):
    t=tr.initialize(state);b=len(t.error);z=j.zeros((b,2,6),j.int32)
    t=t._replace(observed_moves=j.zeros((b,2,6,4),j.int32),pp_used=j.zeros((b,2,6,4),j.int32),
        negative_items=negative_items.empty(b),
        last_moves=z,tendencies=j.zeros((b,2,6,2),j.int32),belief_mask=j.zeros((b,2,6,2),j.uint32),
        shown_ability=z,original_ability=z,shown_item=z,item_removed=j.zeros_like(z,bool),shown_types=j.zeros((b,2,6,2),j.int32),borrowed_ability=z,
        mon_features={key:(z.astype(j.float32) if key.startswith('last_damage') else z) for key in MON_KEYS},
        damage_exact_dealt=z.astype(j.float32),damage_exact_taken=z.astype(j.float32),
        tendency=tr.Tendency(j.zeros((b,2),bool),j.full((b,2),-1,j.int32),j.zeros((b,2),j.int32),
            j.zeros((b,2),j.int32),j.zeros((b,2,6,6,2),j.int32)),
        public_volatiles=j.zeros((b,2,6,len(VOLATILE_NAMES)),bool),field_features={'weather_upkeeps':j.zeros(b,j.int32),
            'weather_permanent':j.zeros(b,bool),'wish_turns':j.zeros((b,2),j.int32),'wish_pending':j.zeros((b,2),bool),
            'wish_set_turn':j.full((b,2),-1,j.int32),'items_removed_credit':j.zeros((b,2),j.int32)})
    t=t._replace(damage_history=damage_history.initialize(state),public_port=port.initialize(b))
    # Transform (B2's ctx.abilities transformed/transform_species; the copied-slot uses for device worlds).
    t=t._replace(transformed=j.zeros((b,2,6),bool),transform_species=z,copied_pp_used=j.zeros((b,2,4),j.int32),
        transform_own_view=z,transform_borrowed=j.zeros((b,2,6),bool))
    if belief_tables is not None and getattr(belief_tables,'law_strike',None) is not None:
        from . import engine_device_law
        t=t._replace(law=engine_device_law.empty(b))   # set_posterior_law 3's device fold
    c=Context(t,belief_tables,port_tables)
    for side in range(2):c=install(c,state,side,j.ones(b,bool),initial=True)
    # Original startup emits switches, then TURN1 before the first request.
    return public_turn(c,state,~state.done,state.turn+1)


def public_turn(c,state,use,turn):
    """Actual next ordinary-request boundary, not the private engine counter."""
    t=c.trackers
    c=c._replace(trackers=port.turn(c.trackers,use,turn))
    for side in range(2):
        p=_li.take(state.active,_r(state),side)
        for name in ('turns_active','turns_active_total'):
            c=feature(c,side,p,name,j.ones_like(p),use,add=True)
        # Original public Toxic stage advances on TURN, not on residual work.
        t=c.trackers;slot=j.clip(_li.take(t.active_slot,_r(state),side),0,5)
        stage=_li.take(t.mon_features['toxic_stage'],_r(state),side,slot)
        c=feature(c,side,p,'toxic_stage',j.minimum(16,stage+1),use&(stage>0))
    if c.trackers.damage_history is not None:
        history,taken,dealt=damage_history.settle(c.trackers.damage_history,use)
        c=c._replace(trackers=c.trackers._replace(damage_history=history))
        for side in range(2):
            p=_li.take(state.active,_r(state),side)
            for name,value in (('last_damage_taken',taken[:,side,0]),('last_damage_dealt',dealt[:,side,0])):
                c=feature(c,side,p,name,value,use)
            for name,value in (('damage_exact_taken',taken[:,side,1]),('damage_exact_dealt',dealt[:,side,1])):
                c=c._replace(trackers=_write(c.trackers,name,side,p,value,use))
    c=c._replace(trackers=c.trackers._replace(turn=j.where(use,turn,t.turn)))
    # Original TURN replaces each living active belief, even if hard bits did
    # not change. A snapshot read itself never performs this operation.
    for side in range(2):
        slot=j.clip(_li.take(c.trackers.active_slot,_r(state),side),0,5)
        c=_refresh(c,side,_li.take(state.active,_r(state),side),use&~_li.take(c.trackers.fainted,_r(state),side,slot))
    return c


def opportunity(c,side,use):
    t=c.trackers;td=t.tendency;r=j.arange(len(t.error))
    fresh=use&(_li.take(td.opportunity_turn,r,side)!=t.turn)
    turns=_li.put(td.opportunity_turn,r,(side,),j.where(use,t.turn,_li.take(td.opportunity_turn,r,side)))
    counts=_li.put(td.opportunities,r,(side,),j.minimum(64,_li.take(td.opportunities,r,side)+fresh))
    return c._replace(trackers=t._replace(tendency=td._replace(opportunity_turn=turns,opportunities=counts)))


def switch_decision(c,state,side,use,*,baton):
    """Same actual switch before departure; forced/Baton are not decisions."""
    t=c.trackers;td=t.tendency;r=_r(state);p=_li.take(state.active,r,side)
    voluntary=use&~baton&(_get(state,'hp',side)>0)
    bail=voluntary&~_li.take(td.moved,r,side)
    c=feature(c,side,p,'switched_before_attack',j.ones_like(p),bail,add=True)
    c=matchup(c,side,bail,0)
    t=c.trackers;td=t.tendency
    counts=_li.put(td.switches,r,(side,),j.minimum(64,_li.take(td.switches,r,side)+voluntary))
    c=c._replace(trackers=t._replace(tendency=td._replace(switches=counts)))
    return opportunity(c,side,voluntary)


def matchup(c,side,use,kind):
    t=c.trackers;td=t.tendency;r=j.arange(len(t.error));a=_li.take(t.active_slot,r,side);f=_li.take(t.active_slot,r,1-side)
    good=use&(a>=0)&(f>=0);a=j.clip(a,0,5);f=j.clip(f,0,5)
    old=_li.take(td.matchup,r,side,a,f,kind)
    values=_li.put(td.matchup,r,(side,a,f,kind),j.minimum(8,old+good))
    return c._replace(trackers=t._replace(tendency=td._replace(matchup=values)))


def knocked_item_lost_on_switch_in():
    """Whether the engine strips a knocked-off mon's held item at each switch-in and drag-in. The hooks mirror the
    engine's own battle, so the rule is the engine's record in the replay-rule registry (engine_rules)."""
    return engine_rules().knocked_off_item == 'stripped_on_switch_in'


def strip_knocked_on_arrival(t,state,side,use):
    """The engine's switch-in strip on the public carry (transition.py's _knock_strip on a switch, _drag_strip on a drag;
    Showdown prints only a -hint). Called by install, after the arrival is installed, only where
    knocked_item_lost_on_switch_in() holds. A knocked-off arrival (the engine's item_knocked mark, set with the knock_off
    hook) that publicly holds an item again (item_removed False: Trick, Thief or Covet gave it one) now holds none.
    shown_item (the revealed name), the item ledger and the mark stay, as B2's public_items.strip_knocked_on_arrival
    leaves them."""
    r=j.arange(len(t.error));p=_li.take(state.active,r,side);at=j.clip(_li.take(t.active_slot,r,side),0,5)
    knocked=_get(state,'item_knocked',side)
    holding=~_li.take(t.item_removed,r,side,at)
    return _write(t,'item_removed',side,p,j.ones_like(use),use&knocked&holding)


def _sleep_refund_at_departure():
    """These hooks' sleep-refund rule, the registry's sleep_skipped_time_refund for the ENGINE's own battle (they
    mirror only the engine): True refunds skippedTime when the sleeper departs (entry.depart), False at its next
    arrival."""
    return engine_rules().sleep_skipped_time_refund=='refund_at_switch_out'


def _refund_skipped_on_departure(c,state,side,use):
    """24c80eef slp.onSwitchOut, as entry.depart applies it: the living sleeper this install replaces gives its
    trailing Sleep Talk/Snore attempts back, one per attempt (Early Bird included), before it reaches the bench. A
    pending cant saw no sleepUsable move, so its run is already cleared: refund nothing (upkeep retires the count).
    `state` is the arrival's: the departing mon is the trackers' active, its engine status and HP are unchanged."""
    t=c.trackers;b=len(t.error);use=_mask(use,b);r=j.arange(b);old=_li.take(t.active_physical,r,side);at=j.clip(old,0,5)
    slot=j.clip(_li.take(t.physical_to_public,r,side,at),0,5);facts=t.mon_features
    count=_li.take(facts['sleep_turns'],r,side,slot);skipped=_li.take(facts['sleep_skipped_turns'],r,side,slot)
    refund=(use&(old>=0)&(old<6)&(old!=_li.take(state.active,r,side))&(_li.take(state.hp,r,side,at)>0)
            &(_li.take(state.status,r,side,at)==5)&(_li.take(facts['sleep_cant_pending'],r,side,slot)==0)&(skipped>0))
    c=feature(c,side,old,'sleep_turns',j.maximum(0,count-skipped),refund)
    return feature(c,side,old,'sleep_skipped_turns',j.zeros(b,j.int32),refund)


def install(c,state,side,use,*,initial=False):
    departure_refund=_sleep_refund_at_departure()
    if departure_refund and not initial:c=_refund_skipped_on_departure(c,state,side,use)
    t=c.trackers;b=len(t.error);use=_mask(use,b);r=j.arange(b);p=_li.take(state.active,r,side)
    history=j.zeros((b,2),bool) if t.type_changed is None else t.type_changed
    t=t._replace(type_changed=_li.put(history,r,(side,),j.where(use,False,_li.take(history,r,side))))
    old=_li.take(t.active_physical,r,side);fresh=_li.take(t.physical_to_public,r,side,j.clip(p,0,5))<0
    if not initial:
        # One actual installation, including intermediate drag/Baton installs.
        order=_li.take(t.own_order,r,side);position=j.argmax(order==p[:,None],axis=1)
        swapped=_li.put(order,r,(position,),order[:,0]).at[:,0].set(p)
        t=t._replace(own_order=_li.put(t.own_order,r,(side,),j.where(use[:,None],swapped,order)))
    t=tr._install(t,state,side,use);slot=_li.take(t.active_slot,r,side);at=j.clip(slot,0,5)
    # A newly revealed member already holds its public slot here; every actual
    # install (switch, replacement, drag, Baton target) moves it to the front.
    if not initial:t=tr.public_order_install(t,side,use)
    t=port.arrival(t,c.port_tables,state,side,use)
    if not initial and t.item_removed is not None and knocked_item_lost_on_switch_in():
        t=strip_knocked_on_arrival(t,state,side,use)
    if t.transformed is not None:
        # Transform: B2's arrival clears the incoming encounter's running override (public_abilities.arrive), which a
        # transformed departure kept (depart); the shown ability returns to the known original. Every other carry has no
        # running override on an arriving mon (depart cleared it), so this is a no-op there.
        kept=use&(_li.take(t.borrowed_ability,r,side,at)!=0)
        t=_write(t,'shown_ability',side,p,_li.take(t.original_ability,r,side,at),kept)
        t=_write(t,'borrowed_ability',side,p,j.zeros_like(p),kept)
        if t.transform_own_view is not None:t=_write(t,'transform_own_view',side,p,j.zeros_like(p),use)
        if t.transform_borrowed is not None:t=_write(t,'transform_borrowed',side,p,j.zeros_like(use),use)
    t=negative_items.hp_line(t,state,side,use,source_class=negative_items.HP_ACTION)
    c=c._replace(trackers=t)
    if c.trackers.damage_history is not None:
        c=c._replace(trackers=c.trackers._replace(damage_history=damage_history.arrive(
            c.trackers.damage_history,state,side,use)))
        for name in ('last_damage_dealt','last_damage_taken'):
            c=feature(c,side,p,name,j.zeros(b,j.float32),use)
        for name in ('damage_exact_dealt','damage_exact_taken'):
            c=c._replace(trackers=_write(c.trackers,name,side,p,j.zeros(b,j.float32),use))
    if c.belief_tables is not None:
        species=_get(state,'species',side);tab=c.belief_tables.species_initial_mask
        known=(species>0)&(species<tab.shape[0]);bits=tab[j.clip(species,0,tab.shape[0]-1)]
        bits=j.where(known[:,None],bits,j.uint32(0))
        prev=_li.take(c.trackers.belief_mask,r,side,at)
        # Initial call already installed the active encounter in tr.initialize.
        first=use&(fresh|j.asarray(initial))
        c=c._replace(trackers=_write(c.trackers,'belief_mask',side,p,j.where(first[:,None],bits,prev),use))
        if hasattr(c.belief_tables,'species_types'):
            types=c.belief_tables.species_types[j.clip(species,0,tab.shape[0]-1)]
            c=c._replace(trackers=_write(c.trackers,'shown_types',side,p,j.where(known[:,None],types,0),use))
    # switch resets public volatiles, not cumulative shown move/PP knowledge.
    t=c.trackers;at=j.clip(_li.take(t.active_slot,r,side),0,5)
    if not departure_refund:
        # f76228a1 slp.onSwitchIn: the arriving sleeper's stored run goes back to its timer now.
        count=_li.take(t.mon_features['sleep_turns'],r,side,at)
        skipped=_li.take(t.mon_features['sleep_skipped_turns'],r,side,at)
        c=feature(c,side,p,'sleep_turns',j.maximum(0,count-skipped),use&(_get(state,'status',side)==5))
    for name in ('turns_active','confusion_turns','encore_turns','stall_counter','sub_present','meanlook_trap',
                 'sleep_skipped_turns','sleep_cant_pending','sleep_usable_pending','toxic_stage'):
        c=feature(c,side,p,name,j.zeros(b,j.int32),use)
    # Fidelity M2: ARRIVE resets the partial-trap clock unless Baton Pass carries the bag entry (baton_copy follows).
    if 'wrap_trap_turns' in c.trackers.mon_features:c=feature(c,side,p,'wrap_trap_turns',j.zeros(b,j.int32),use)
    # Fidelity M1: B2's ARRIVE resets the seat's Trick/Choice flags (the item ledger stays per mon).
    for name in STINT_ITEM_KEYS:
        if name in c.trackers.mon_features:c=feature(c,side,p,name,j.zeros(b,j.int32),use)
    # Every arrival (switch, replacement, drag, Baton target) clears the public Mean
    # Look flag on BOTH seats, matching B2 (public_active.py:246, ARRIVE ignores
    # baton_pass) and the champion parser (src/pokezero/showdown.py:2756-2774).
    # Known B2 quirk, kept deliberately (lead decision, as for the stale recharge
    # bit): Showdown is right to release the trap on a switch or drag (the linked
    # trapped/trapper volatiles drop), but gen3 keeps it through Baton Pass in
    # both directions (gen4 conditions trapped/trapper noCopy:false, copied and
    # relinked by sim/pokemon.ts copyVolatileFrom:1247-1262), and the engine
    # follows Showdown there (baton.py:29-35). baton_copy therefore never carries it.
    c=feature(c,1-side,_li.take(state.active,r,1-side),'meanlook_trap',j.zeros(b,j.int32),use)
    c=c._replace(trackers=_write(c.trackers,'last_moves',side,p,j.full((b,),-1,j.int32),use))
    td=c.trackers.tendency
    c=c._replace(trackers=c.trackers._replace(tendency=td._replace(
        moved=_li.put(td.moved,r,(side,),j.where(use,False,_li.take(td.moved,r,side))))))
    c=c._replace(trackers=_write(c.trackers,'public_volatiles',side,p,j.zeros((b,len(VOLATILE_NAMES)),bool),use))
    if not initial:c=feature(c,side,p,'switches',j.ones(b,j.int32),use,add=True)
    if law3_enabled(c):
        # Set-posterior law 3: a new stay (H5's first move; the side's fresh-Substitute mark).
        from . import engine_device_law
        at=j.clip(_li.take(c.trackers.active_slot,r,side),0,5)
        c=c._replace(trackers=engine_device_law.arrival(c.trackers,side,at,use))
    return _refresh(c,side,p,use)


def observe(c,state,use,*,record_damage=True,rest_side=None,rest_mask=False):
    """Actual current public HP/status/stages/field only; never poll benches."""
    use=_mask(use,len(c.trackers.error));r=_r(state)
    if c.trackers.damage_history is not None:
        c=c._replace(trackers=c.trackers._replace(damage_history=damage_history.observe(
            c.trackers.damage_history,state,use,tr._percent,record_damage=record_damage)))
    for side in range(2):
        t=c.trackers;p=state.active[:,side];slot=j.clip(_li.take(t.physical_to_public,r,side,p),0,5)
        hp=_get(state,'hp',side);maximum=_get(state,'max_hp',side)
        # No status change is public at 0 HP (tr._observe): a Fire KO's thaw of a frozen target prints no -curestatus.
        status=j.where(hp==0,_li.take(t.status,r,side,slot),_get(state,'status',side))
        changed=use&(_li.take(t.status,r,side,slot)!=status)
        valid=(maximum>0)&(hp>=0)&(hp<=maximum)&(status>=0)&(status<=6)
        condition_changed=changed|(use&(_li.take(t.hp_percent,r,side,slot)!=tr._percent(hp,maximum)))
        rest=j.zeros_like(use)if rest_side is None else (j.asarray(rest_side)==side)&j.asarray(rest_mask)
        c=_early_bird_pin(c,state,side,slot,_li.take(t.status,r,side,slot),status,changed)
        t=c.trackers
        c=c._replace(trackers=port.condition(t,side,p,_li.take(t.status,r,side,slot),status,use,
            rest=rest,faint=_get(state,'hp',side)==0))
        for key in ('sleep_turns','rest_sleep','sleep_skipped_turns','sleep_cant_pending','sleep_usable_pending'):
            c=feature(c,side,p,key,j.zeros_like(p),changed)
        c=feature(c,side,p,'toxic_stage',j.where(status==4,1,0),changed)
        c=feature(c,side,p,'toxic_stage',j.zeros_like(p),use&(hp==0))
        c=c._replace(trackers=tr._observe(c.trackers,state,side,p,use,identity=False))
        c=_refresh(c,side,p,condition_changed&valid)
    t=c.trackers
    return c._replace(trackers=t._replace(weather=j.where(use,state.weather,t.weather),
        spikes=j.where(use[:,None],state.spikes,t.spikes)))


def _early_bird_pin(c,state,side,slot,old,new,changed):
    """B2's lifecycle claim (public_belief_lifecycle: CURE of an active Rest sleeper after exactly one sleep turn) and the
    Python belief's pin: Rest sleeps two turns in Gen 3 and only Early Bird halves it, so a one-turn Rest wake reveals
    Early Bird. Not for a mon whose original ability is already known (a Shed Skin cure reveals Shed Skin first), nor a
    borrowing or Transformed mon (it wakes on its running ability). A no-op without the belief tables' Early Bird id."""
    tables=c.belief_tables;t=c.trackers
    if (tables is None or getattr(tables,'early_bird',None) is None or getattr(tables,'engine_ability',None) is None
            or t.mon_features is None or 'rest_sleep' not in t.mon_features or t.original_ability is None):
        return c
    r=_r(state);b=len(t.error)
    match=tables.engine_ability==tables.early_bird
    vocab=j.where(j.any(match)&(tables.early_bird>0),j.argmax(match),0).astype(j.int32)
    take=lambda x:_li.take(x,r,side,slot)
    transformed=j.zeros(b,bool) if t.transformed is None else take(t.transformed)
    pin=(changed&(old==5)&(new==0)&(take(t.mon_features['rest_sleep'])!=0)&(take(t.mon_features['sleep_turns'])==1)
         &(take(t.original_ability)==0)&(take(t.borrowed_ability)==0)&~transformed&(vocab>0))
    return reveal_ability(c,state,side,pin,ability=j.broadcast_to(vocab,(b,)))


def hp_line(c,state,side,use,*,source_class,record_damage=True):
    """Actual HP-line write cutpoint; use is original line emission eligibility.

    Notify the public-only negative-item updater BEFORE observe updates the
    public HP snapshot. No classification is guessed
    from a final state or from a shown-percent difference. Pain Split's -sethp
    updates the baseline with record_damage=False; self-faint has no HP line.
    """
    c=negative_hp_line(c,state,side,use,source_class=source_class)
    c=observe(c,state,use,record_damage=record_damage)
    if source_class==HP_POST_ITEM:
        # A newly arrived poisoned member starts at known public stage0.
        # Its first actual living poison-residual line exposes stage1; STATUS
        # already initialized other new poison to1. Never tick here again.
        r=_r(state);p=_li.take(state.active,r,side);slot=j.clip(_li.take(c.trackers.active_slot,r,side),0,5)
        stage=_li.take(c.trackers.mon_features['toxic_stage'],r,side,slot)
        hp=_get(state,'hp',side);maximum=_get(state,'max_hp',side)
        first=_mask(use,len(r))&(_get(state,'status',side)==4)&(stage==0)&(hp>0)&(maximum>=hp)
        c=feature(c,side,p,'toxic_stage',j.ones_like(p),first)
    # A literal HP/-sethp line upserts its subject even when the rounded
    # percentage is unchanged. Never refresh the other seat just because this
    # operation also polls its endpoint.
    hp=_get(state,'hp',side);maximum=_get(state,'max_hp',side)
    return _refresh(c,side,_li.take(state.active,_r(state),side),_mask(use,len(c.trackers.error))&(maximum>0)&(hp>=0)&(hp<=maximum))


def reveal_ability(c,state,side,use,*,ability=None,original=True):
    p=_li.take(state.active,_r(state),side);ability=_get(state,'ability',side) if ability is None else ability
    use=_mask(use,len(c.trackers.error));r=_r(state);slot=j.clip(_li.take(c.trackers.physical_to_public,r,side,p),0,5)
    if c.trackers.transformed is not None:
        # Transform: any ability line about a transformed mon names the copy, so B2 records nothing (public_abilities.reveal
        # ignores the claim; a Trace of a transformed donor reveals no original either: trace_copy).
        use=use&~_li.take(c.trackers.transformed,r,side,slot)
    borrowed=_li.take(c.trackers.borrowed_ability,r,side,slot)
    c=c._replace(trackers=_write(c.trackers,'shown_ability',side,p,ability,use))
    if original:
        c=c._replace(trackers=_write(c.trackers,'original_ability',side,p,ability,use&(borrowed==0)))
        c=_narrow(c,side,p,ability,use&(borrowed==0),'ability')
    else:c=c._replace(trackers=port.trace(c.trackers,c.port_tables,side,ability,use))
    return _refresh(c,side,p,use)


def _mon_fact(c,name,side,physical):
    """[B] one mon_features entry of `physical` on `side` (zeros when the carry lacks the key)."""
    t=c.trackers;r=j.arange(len(t.error))
    if t.mon_features is None or name not in t.mon_features:return j.zeros(len(r),j.int32)
    slot=j.clip(_li.take(t.physical_to_public,r,side,j.clip(physical,0,5)),0,5)
    return _li.take(t.mon_features[name],r,side,slot)


def reveal_item(c,state,side,item,use,*,original=True):
    p=_li.take(state.active,_r(state),side);use=_mask(use,len(c.trackers.error))
    c=c._replace(trackers=_write(c.trackers,'shown_item',side,p,item,use))
    if not original:return _refresh(c,side,p,use)
    # Fidelity M1: B2 narrows by public_items.matching_item, which is 0 for a mutated item (Trick, Knock Off)
    # while item_belief_narrowing is False (src/pokezero/observation.py:403): a later reveal of a Tricked-in
    # item (its Leftovers heal, its berry) never narrows the holder's belief.
    mutated=_mon_fact(c,'item_mutated',side,p)!=0
    c=_narrow(c,side,p,item,use&~mutated,'item')
    return _refresh(c,side,p,use&mutated)


def entry_spikes(c,before,after,side,use):
    """Per-entrant EntryHazard (Spikes) public update, matching Showdown 24c80eef sim/battle-actions.ts:197."""
    # Bug K (and J's drag): every install (switch, replacement, drag) precedes this entry, so the install's HP_ACTION
    # non-proc snapshot is the entrant's pre-Spikes HP. B2 updates the snapshot from the entry's |-damage|X|...|[from]
    # Spikes (an action-phase line: belief._hp_snapshot_action UPDATE, "Spikes chip on entry"), so the upkeep's
    # Leftovers and pinch rules read the post-Spikes HP; the entrant's HP drop here is that line.
    use=_mask(use,len(c.trackers.error))
    dropped=use&(_get(after,'hp',side)<_get(before,'hp',side))
    c=negative_hp_line(c,after,side,dropped,source_class=HP_ACTION)
    c=observe(c,after,use)
    return c._replace(trackers=port.spikes(c.trackers,before,after,side,use,tr._percent))


def entry_weather(c,before,after,side,table,use):
    """AfterEntryHazard (or Turn-0 SwitchIn priority 3) weather-ability public reveal and field update."""
    if table is None:return c
    use=_mask(use,len(c.trackers.error))
    ability=_get(before,'ability',side);starts=use&(_get(after,'hp',side)>0)
    requested=table.weather_ability[ability]
    sets_weather=(requested!=0)&((before.weather!=requested)|(before.weather_counter>0))
    c=reveal_ability(c,after,side,starts&sets_weather,ability=ability)
    changed=starts&(requested!=0)&((before.weather!=after.weather)|(before.weather_counter!=after.weather_counter))
    return weather(c,before,after,changed,permanent=True,side=side)


def entry_intimidate(c,before,after,side,table,use):
    """SwitchIn priority 2 Intimidate public reveal and foe stage observation, before Trace and White Herb."""
    if table is None:return c
    use=_mask(use,len(c.trackers.error))
    ability=_get(before,'ability',side);starts=use&(_get(after,'hp',side)>0)
    foe_open=(_get(before,'hp',1-side)>0)&(_get(before,'substitute_hp',1-side)==0)
    reveal=starts&table.intimidate[ability]&foe_open
    c=reveal_ability(c,after,side,reveal,ability=ability)
    blocked=reveal&table.attack_drop_immune[_get(before,'ability',1-side)]
    c=reveal_ability(c,before,1-side,blocked)
    foe_p=_li.take(after.active,_r(after),1-side)
    return c._replace(trackers=_write(c.trackers,'boosts',1-side,foe_p,_get(after,'boosts',1-side),reveal&~blocked))


def entry_trace(c,before,after,side,table,use):
    """SwitchIn priority 1 Trace public reveal (donor + borrowed copy), after Intimidate and before White Herb."""
    if table is None or table.trace is None:return c
    use=_mask(use,len(c.trackers.error))
    ability=_get(before,'ability',side);starts=use&(_get(after,'hp',side)>0)
    copied=starts&table.trace[ability]&(_get(before,'hp',1-side)>0)
    # Trace confirms the donor's ability and the tracer's running copy.
    # B2/Python leave the tracer's original-ability observation untouched.
    c=reveal_ability(c,before,1-side,copied)
    p=_li.take(after.active,_r(after),side)
    c=c._replace(trackers=_write(c.trackers,'borrowed_ability',side,p,_get(after,'ability',side),copied))
    return reveal_ability(c,after,side,copied,original=False)


def entry_cures(c,before,after,side,table,use):
    """Post-SwitchIn Update status-curing ability and Own Tempo public reveals."""
    if table is None:return c
    use=_mask(use,len(c.trackers.error))
    starts=use&(_get(after,'hp',side)>0)
    current=_get(after,'ability',side)
    status_cured=starts&(_get(before,'status',side)!=0)&(_get(after,'status',side)==0)
    cure=status_cured
    if table.own_tempo is not None:
        unconf=starts&table.own_tempo[current]&(_get(before,'confusion_counter',side)>0)
        cure=cure|unconf
        # Fidelity patch B: Own Tempo's onUpdate removes a Baton-passed confusion (-end|X|confusion).
        c=confusion_end(c,after,side,unconf)
    c=reveal_ability(c,after,side,cure)
    return observe(c,after,status_cured)


def entry(c,before,after,side,table,use):
    """Combined single-entrant entry public hook (used by drag and direct unit callers)."""
    c=entry_spikes(c,before,after,side,use)
    if table is None:return c
    c=entry_weather(c,before,after,side,table,use)
    c=entry_intimidate(c,before,after,side,table,use)
    c=entry_trace(c,before,after,side,table,use)
    c=entry_cures(c,before,after,side,table,use)
    # Pressure's Gen3 start line is owner-only; never shared with the foe here.
    return c


def depart(c,before,after,side,table,use):
    p=_li.take(before.active,_r(before),side)
    if table is not None:
        cure=use&(_get(before,'hp',side)>0)&(_get(before,'status',side)!=0)&table.natural_cure[_get(before,'ability',side)]
        c=reveal_ability(c,before,side,cure)
        c=observe(c,after,cure)
    # A borrowed ability ends silently; known original identity is not guessed.
    # Transform: B2's arrival clears the side's Transform mark but keeps the departing encounter's running (copied)
    # ability until that encounter returns (public_abilities.arrive; install clears it then). The shown types return to
    # the species' own (B2's team writer reads the original species once the mark is gone).
    gone=_mask(use,len(c.trackers.error))&_transformed(c,before,side)
    use_borrowed=_mask(use,len(c.trackers.error))&~gone
    c=c._replace(trackers=_write(c.trackers,'shown_ability',side,p,_li.take(c.trackers.original_ability,_r(before),side,j.clip(_li.take(c.trackers.active_slot,_r(before),side),0,5)),use_borrowed&(_li.take(c.trackers.borrowed_ability,_r(before),side,j.clip(_li.take(c.trackers.active_slot,_r(before),side),0,5))!=0)))
    c=c._replace(trackers=_write(c.trackers,'borrowed_ability',side,p,j.zeros_like(use,j.int32),use_borrowed))
    c=type_revert(c,before,after,side,p,use)
    c=_transform_clear(c,before,side,p,gone)
    c=_copied_clear(c,before,side,_mask(use,len(c.trackers.error)))
    return _refresh(c,side,p,use&~_li.take(c.trackers.fainted,_r(before),side,j.clip(_li.take(c.trackers.active_slot,_r(before),side),0,5)))


def type_revert(c,before,after,side,physical,use):
    """A departing mon's public live-type overlay (Color Change) ends.

    B2's public_types overlay belongs to the seat's current encounter and every
    arrival clears it, so a benched mon shows its species base types (the team
    writer's), exactly what install writes. The write follows the actual engine
    departure revert (entry.depart: types <- base_types), the same operand
    color_change wrote; without species tables the overlay is cleared to zero.
    """
    r=_r(before);b=len(r);p=j.clip(physical,0,5)
    reverted=_mask(use,b)&j.any(_li.take(before.types,r,side,p)!=_li.take(after.types,r,side,p),axis=1)
    base=j.zeros((b,2),j.int32)
    if c.belief_tables is not None and hasattr(c.belief_tables,'species_types'):
        species=_li.take(before.species,r,side,p);tab=c.belief_tables.species_initial_mask
        known=(species>0)&(species<tab.shape[0])
        base=j.where(known[:,None],c.belief_tables.species_types[j.clip(species,0,tab.shape[0]-1)],0)
    return c._replace(trackers=_write(c.trackers,'shown_types',side,physical,base,reverted))


def _transformed(c,state,side):
    """[B] the side's active carries B2's Transform mark (False on a carry without the field)."""
    t=c.trackers;r=_r(state)
    if t.transformed is None:return j.zeros(len(r),bool)
    slot=j.clip(_li.take(t.active_slot,r,side),0,5)
    return _li.take(t.transformed,r,side,slot)


def _transform_clear(c,state,side,physical,use):
    """Clear the Transform mark and donor of `physical` and show its own species types again."""
    t=c.trackers
    if t.transformed is None:return c
    b=len(t.error);use=_mask(use,b)
    t=_write(t,'transformed',side,physical,j.zeros(b,bool),use)
    t=_write(t,'transform_species',side,physical,j.zeros(b,j.int32),use)
    c=c._replace(trackers=t)
    if c.belief_tables is not None and hasattr(c.belief_tables,'species_types'):
        r=_r(state);species=_li.take(state.species,r,side,j.clip(physical,0,5));tab=c.belief_tables.species_initial_mask
        known=(species>0)&(species<tab.shape[0])
        types=j.where(known[:,None],c.belief_tables.species_types[j.clip(species,0,tab.shape[0]-1)],0)
        c=c._replace(trackers=_write(c.trackers,'shown_types',side,physical,types,use))
    return c


def _copied_clear(c,state,side,use):
    """The side's copied-slot uses end with its active's Transform (a departure or a faint)."""
    t=c.trackers
    if t.copied_pp_used is None:return c
    r=_r(state);old=_li.take(t.copied_pp_used,r,side)
    return c._replace(trackers=t._replace(copied_pp_used=_li.put(t.copied_pp_used,r,(side,),j.where(_mask(use,len(r))[:,None],0,old))))


def transform(c,before,after,side,use):
    """B2's -transform|X|DONOR on the actual successful copy (transform.apply's `copied`).

    public_abilities.transform marks the transformer, records the donor's public species and sets its running ability to
    the donor's public running-else-original one (an unknown one keeps the current running); public_context upserts the
    transformer's belief record (checkpoint), and public_mon_state copies the donor's public stages (the observe below
    reads them from the state, where transform.apply copied them). The shown types become the donor's species types
    (B2's team writer reads the donor species for a transformed mon). The side's copied-slot ledger restarts.
    """
    t=c.trackers
    if t.transformed is None or t.transform_species is None:return observe(c,after,use)
    r=_r(after);b=len(r);use=_mask(use,b);side=j.broadcast_to(j.asarray(side,j.int32),(b,));foe=1-side
    p=_li.take(after.active,r,side);fp=_li.take(after.active,r,foe)
    fslot=j.clip(_li.take(t.physical_to_public,r,foe,j.clip(fp,0,5)),0,5)
    donor=_li.take(t.species,r,foe,fslot)
    copied=_li.take(t.borrowed_ability,r,foe,fslot)
    copied=j.where(copied>0,copied,_li.take(t.original_ability,r,foe,fslot))
    # The carry's donor entry is the TRANSFORMER's owner's view (side d's facts are read by d's opponent): that fold's
    # running copy. The donor's own fold, which supplies the transformer's facts, also knows the donor's owner-private
    # Gen 3 Pressure start (addSplit, owner only), so there the copy is Pressure when the public entry is unknown.
    if t.transform_own_view is not None:
        t=_write(t,'transform_own_view',side,p,copied,use&(copied>0))
    if c.belief_tables is not None and hasattr(c.belief_tables,'public_pressure'):
        pressure=c.belief_tables.public_pressure;actual=_get(before,'ability',foe)
        private=(copied==0)&(actual>0)&(actual<len(pressure))&pressure[j.clip(actual,0,len(pressure)-1)]
        copied=j.where(private,actual,copied)
    t=_write(t,'transformed',side,p,j.ones(b,bool),use)
    t=_write(t,'transform_species',side,p,donor,use)
    t=_write(t,'borrowed_ability',side,p,copied,use&(copied>0))
    t=_write(t,'shown_ability',side,p,copied,use&(copied>0))
    if t.transform_borrowed is not None:t=_write(t,'transform_borrowed',side,p,j.ones_like(use),use&(copied>0))
    if t.copied_pp_used is not None:
        old=_li.take(t.copied_pp_used,r,side)
        t=t._replace(copied_pp_used=_li.put(t.copied_pp_used,r,(side,),j.where(use[:,None],0,old)))
    c=c._replace(trackers=t)
    if c.belief_tables is not None and hasattr(c.belief_tables,'species_types'):
        tab=c.belief_tables.species_initial_mask;known=(donor>0)&(donor<tab.shape[0])
        types=j.where(known[:,None],c.belief_tables.species_types[j.clip(donor,0,tab.shape[0]-1)],0)
        c=c._replace(trackers=_write(c.trackers,'shown_types',side,p,types,use))
    c=observe(c,after,use)
    return _refresh(c,side,p,use)


def move(c,state,side,move,use,*,pp_use=False,original=True,count_turn=True,preparation=False,from_tag=False,caller_move=None,target_hp=None,
         pressure_table=None,locked_continuation=False,reveals=True):
    """Actual declarations charge public PP, never hidden physical PP cost.

    The ledger for side s is read as opponent knowledge only by seat 1-s.
    That observer knows its OWN active ability, including owner-only Pressure;
    using it for PP accounting does not reveal that ability to the acting seat.
    Original source targeting applies; called Sleep Talk children stay uncharged
    on their own slot. Whether a foe-targeted child against opposing Pressure adds +1 extra PP to caller_move
    is the engine's own rules' pressure_extra_pp (replay_rules.engine_rules(), the registry's engine binding:
    charged_to_pp_bearing_caller charges the caller, charged_to_called_move charges nothing), read once at trace time; it is the only
    world these hooks mirror, and the belief tables they read (engine_device_belief.compile_tables) refuse a
    catalog bound to any other simulator revision.

    from_tag (a static bool): the header line carries a [from] tag, as a Pursuit intercept's
    |move|X|Pursuit|Y|[from] Pursuit does. B2 records a last move only from an untagged line
    (public_moves.record_move: last_kind/last_id gated by ~has_from, gpu_engine/public_moves.py:210-211;
    the Python encoder likewise, src/pokezero/showdown.py:3786), and its CHOICE_MOVE fact is 0 on a
    tagged line (public_active.project_line), so the line neither locks a public Choice item nor anchors
    a Truant holder. The tendency counters still read it as a move line. The champion convention: the
    device copies B2 here (Showdown's lastMove is Pursuit).

    target_hp: optional pre-event HP [B] of the opposing active for Pressure eligibility when this hook
    runs on a post-hit state (Pursuit interception, where the hit can KO the target before the hook runs).

    pressure_table: the step's pressure.PressureTable (transition passes table.pressure), or None. Curse is the one move
    whose Pressure target is not the static column: its onModifyMove (data/mods/gen4/moves.ts:271-281, inherited by Gen 3)
    makes it target 'self' unless the user is Ghost by its CURRENT types, before the DeductPP loop
    (data/mods/gen3/scripts.ts:163-210), and a 'self' target is the user's own pressureTargets (sim/pokemon.ts:867-876),
    where Pressure's onDeductPP returns nothing (data/mods/gen4/abilities.ts:377-380). The static column holds Curse's
    non-Ghost form (pokezero.belief._NEVER_PRESSURED_POOL_MOVES); with the table, a Curse whose user is Ghost by its
    current (public) types is foe-targeted instead, as gpu_engine/pressure.cost decides for the engine's own PP. Without
    it the column alone decides (unchanged).

    locked_continuation: a mask [B] (or the static False: no such row) of rows whose header is |move|...|[from] lockedmove
    (sim/battle-actions.ts:336-347: every LockMove answerer, a two-turn release included). The player selected nothing and
    a Baton recipient may not own the move, so these rows reveal no move, charge no PP, narrow no posterior, write no last
    move, lock no public Choice item, anchor no Truant holder and count no decision opportunity (public_moves.record_move;
    src/pokezero/belief.py's lockedmove return; showdown.py's tagged-line exits). The rest of the move line still counts:
    moves_shown, the stay / matchup counters, the stall chain.

    reveals (a bool or [B]; Gen 3 batch W25): False on a line called by Metronome, Assist, Mirror Move or Nature Power.
    B2 classes that caller RANDOM_CALLER (public_moves.record_move): the line shows no move of the actor's own set, so it
    adds no observed move, charges no public PP and narrows nothing.
    """
    static=locked_continuation is False
    chosen=None if static else ~_mask(locked_continuation,len(_r(state)))
    fresh=lambda mask:mask if static else mask&chosen
    # Gen3 emits cant(slp) even for Sleep Talk/Snore, then an actual usable
    # original MOVE classifies that cant as skippedTime. Called children and
    # preparation-only declarations must not consume it twice.
    r=_r(state);p=_li.take(state.active,r,side);slot=j.clip(_li.take(c.trackers.active_slot,r,side),0,5)
    facts=c.trackers.mon_features
    skipped=use&j.asarray(original)&~j.asarray(preparation)&(_li.take(facts['sleep_cant_pending'],r,side,slot)!=0)&(_li.take(facts['sleep_usable_pending'],r,side,slot)!=0)
    c=feature(c,side,p,'sleep_skipped_turns',j.ones_like(p),skipped,add=True)
    for key in ('sleep_cant_pending','sleep_usable_pending'):c=feature(c,side,p,key,j.zeros_like(p),skipped)
    actual_move=move;move_line=_mask(use,len(r))&(move>0)
    if c.belief_tables is not None and hasattr(c.belief_tables,'public_move'):
        valid=(move>=0)&(move<len(c.belief_tables.public_move))
        at=j.clip(move,0,len(c.belief_tables.public_move)-1)
        evidence=valid&c.belief_tables.source_move_evidence[at]
        move=j.where(valid,c.belief_tables.public_move[at],0)
    else:evidence=j.ones_like(use)
    if reveals is not True:evidence=evidence&j.asarray(reveals)
    t=c.trackers;r=_r(state);p=_li.take(state.active,r,side);slot=j.clip(_li.take(t.physical_to_public,r,side,p),0,5)
    old=_li.take(t.observed_moves,r,side,slot);has=j.any(old==move[:,None],axis=1);empty=j.argmax(old==0,axis=1)
    at=j.where(has,j.argmax(old==move[:,None],axis=1),empty)
    declared=use&(move>0)
    # Struggle is an ordinary MOVE header but is never a real-set reveal or
    # PP charge in the original public_moves.record_move writer.
    room=has|j.any(old==0,axis=1);use=fresh(declared&evidence&room)
    # Transform (B2 public_moves.record_move: reveal = ~transformed): a transformed actor's move line reveals no move,
    # charges no public PP and narrows nothing; its copied slot's uses go to copied_pp_used below (the last move,
    # tendency and opportunity are unchanged).
    copied_actor=_transformed(c,state,side)
    use=use&~copied_actor
    previous=_li.take(t.observed_moves,r,side,slot,at)
    observed=_li.put(t.observed_moves,r,(side,slot,at),j.where(use,move,previous))
    count=_li.take(t.pp_used,r,side,slot,at)
    extra=j.zeros_like(use)
    if (c.belief_tables is not None and hasattr(c.belief_tables,'public_foe_targeted')
            and hasattr(c.belief_tables,'public_pressure')):
        targets=c.belief_tables.public_foe_targeted;pressure=c.belief_tables.public_pressure
        foe=1-side
        # This is the receiving observer's exact owning fact, not the acting
        # seat's hidden opponent fact. Keep all shared reveal arrays untouched.
        running=_get(state,'ability',foe)
        if c.trackers.transform_own_view is not None:
            # Transform: the observer's fold knows its own transformed active only by its public copy (transform_own_view).
            own_slot=j.clip(_li.take(c.trackers.active_slot,r,foe),0,5)
            running=j.where(_transformed(c,state,foe),_li.take(c.trackers.transform_own_view,r,foe,own_slot),running)
        valid_ability=(running>0)&(running<len(pressure))
        foe_hp=_get(state,'hp',foe) if target_hp is None else j.broadcast_to(j.asarray(target_hp,j.int32),(len(r),))
        own_pressure=valid_ability&pressure[j.clip(running,0,len(pressure)-1)]&(foe_hp>0)
        target_known=(actual_move>0)&(actual_move<len(targets))
        foe_move=targets[j.clip(actual_move,0,len(targets)-1)]
        if pressure_table is not None:
            # Gen 3 W13 amend: Curse by the user's CURRENT types (Color Change, Transform write state.types; both are
            # public lines), the same rule as gpu_engine/pressure.cost.
            curse_rows=pressure_table.curse
            curse=((actual_move>0)&(actual_move<len(curse_rows))&curse_rows[j.clip(actual_move,0,len(curse_rows)-1)])
            ghost=j.any(_get(state,'types',side)==pressure_table.ghost_type,axis=-1)
            foe_move=j.where(curse,ghost,foe_move)
        extra=own_pressure&target_known&foe_move
    charge=(use&j.asarray(pp_use)).astype(j.int32)*(1+extra.astype(j.int32))
    pp=_li.put(t.pp_used,r,(side,slot,at),count+charge)
    # The engine's rules decide who pays Pressure's extra PP for a called move: the one registry read in this hook.
    rules=engine_rules()
    if caller_move is not None and rules.pressure_extra_pp=='charged_to_pp_bearing_caller':
        caller_actual=j.broadcast_to(j.asarray(caller_move,j.int32),(len(r),))
        if c.belief_tables is not None and hasattr(c.belief_tables,'public_move'):
            caller_valid=(caller_actual>=0)&(caller_actual<len(c.belief_tables.public_move))
            caller_pub=j.where(caller_valid,c.belief_tables.public_move[j.clip(caller_actual,0,len(c.belief_tables.public_move)-1)],0)
        else:caller_pub=caller_actual
        caller_row=_li.take(observed,r,side,slot)
        caller_match=(caller_row==caller_pub[:,None])&(caller_pub[:,None]>0)
        caller_has=j.any(caller_match,axis=1)
        caller_at=j.argmax(caller_match,axis=1)
        caller_count=_li.take(pp,r,side,slot,caller_at)
        caller_charge=(use&~j.asarray(pp_use)&extra&caller_has).astype(j.int32)
        pp=_li.put(pp,r,(side,slot,caller_at),caller_count+caller_charge)
    c=c._replace(trackers=t._replace(observed_moves=observed,pp_used=pp))
    if c.trackers.copied_pp_used is not None:
        # The copied slot holding the move (a moveset never repeats a move), charged as the public PP would be.
        copied_moves=_li.take(state.moves,r,side,j.clip(p,0,5))
        hit=(copied_moves==actual_move[:,None])&(actual_move[:,None]>0)
        paid=(declared&copied_actor&j.asarray(pp_use)).astype(j.int32)*(1+extra.astype(j.int32))
        delta=j.where(hit,paid[:,None],0)
        if caller_move is not None and rules.pressure_extra_pp=='charged_to_pp_bearing_caller':
            caller_actual=j.broadcast_to(j.asarray(caller_move,j.int32),(len(r),))
            caller_hit=(copied_moves==caller_actual[:,None])&(caller_actual[:,None]>0)
            caller_paid=(declared&copied_actor&~j.asarray(pp_use)&extra).astype(j.int32)
            delta=delta+j.where(caller_hit,caller_paid[:,None],0)
        ledger=c.trackers.copied_pp_used;old_used=_li.take(ledger,r,side)
        c=c._replace(trackers=c.trackers._replace(copied_pp_used=_li.put(ledger,r,(side,),old_used+delta)))
    # The child [from] line and preparation-only -singleturn annotation can
    # reveal a move, but neither is an ordinary MOVE header/decision datum.
    header=count_turn
    if header and not from_tag:
        c=c._replace(trackers=_write(c.trackers,'last_moves',side,p,move,fresh(declared)))
        c=c._replace(trackers=port.anchor(c.trackers,side,fresh(declared),loaf=False))
    if not preparation:
        c=feature(c,side,p,'moves_shown',j.ones_like(move),declared,add=True)
    if header and not from_tag and c.trackers.mon_features is not None and 'choice_locked' in c.trackers.mon_features:
        # Fidelity M1: B2's CHOICE_MOVE (public_active) on the holder's own move line (no [from]: not a
        # called child, not a preparation): a publicly received Choice Band now locks (column 40).
        public=_mon_fact(c,'choice_public',side,p)!=0
        c=feature(c,side,p,'choice_locked',j.ones_like(p),fresh(move_line&public&~j.asarray(preparation)))
    if header:
        t=c.trackers;td=t.tendency;first=declared&~_li.take(td.moved,r,side)
        c=feature(c,side,p,'stayed_and_attacked',j.ones_like(move),first,add=True)
        c=matchup(c,side,first,1)
        t=c.trackers;td=t.tendency
        c=c._replace(trackers=t._replace(tendency=td._replace(moved=_li.put(td.moved,r,(side,),_li.take(td.moved,r,side)|declared))))
        c=opportunity(c,side,fresh(declared&(_get(state,'charge_move',side)==0)))
    c=_narrow(c,side,p,move,fresh(declared&evidence&~copied_actor),'move') if original else c
    stall_moves=None if c.belief_tables is None else getattr(c.belief_tables,'stall_moves',None)
    if stall_moves is not None and not preparation:
        # B2's STALL_ATTEMPT 0 (public_active): any declared non-stall move ends the stall chain, including one that then
        # fails to act (a Focus Punch that lost its focus prints its move line and |cant|).
        safe=j.clip(actual_move,0,stall_moves.shape[0]-1)
        c=feature(c,side,p,'stall_counter',j.zeros_like(p),declared&~stall_moves[safe])
    if law3_enabled(c):
        # Set-posterior law 3, H5: a freely selected move (PP charged: not called, not a locked continuation, not
        # Struggle; not transformed; not a preparation) of this stay (belief._note_choice_lock_selection).
        from . import engine_device_law
        freely=j.asarray(pp_use,bool)&~copied_actor&j.asarray(original,bool)&~j.asarray(preparation,bool)
        c=c._replace(trackers=engine_device_law.note_move(c.trackers,c.belief_tables,side,slot,actual_move,
            freely,declared,c.belief_tables.law_strike.choice_band))
    return _refresh(c,side,p,declared&~j.asarray(preparation))


def w24_unprojected(c,use):
    """Gen 3 batch W24 (WIRE-RULINGS M10; PROVISIONAL): the named refusal for M10 public lines this carry cannot project.

    Marks BAD_PUBLIC_VALUE on the lanes in `use` [B] (the observation refuses them), never a silent drop: Recycle's
    -item|X|<item>|[from] move: Recycle (or its -fail), and Thief's / Covet's -enditem|Y|<item>|[silent]|[from] move: X|[of]
    Z with -item|Z|<item>|[from] move: X (data/moves.ts:19318-19333, :3111-3127). No hook writes the restored or stolen
    item into the public ledger (item_original / item_mutated, the Choice flags) yet; a later public port retires these
    uses. The lastItem itself has no public leaf here."""
    t=c.trackers;use=_mask(use,len(t.error))
    return c._replace(trackers=t._replace(error=t.error|j.where(use,tr.BAD_PUBLIC_VALUE,0)))


def item_changes(c,before,after,use):
    for side in range(2):
        old=_get(before,'item',side);consumed=use&(old>0)&(_get(after,'item',side)==0)
        c=reveal_item(c,before,side,old,consumed)
        c=c._replace(trackers=_write(c.trackers,'item_removed',side,_li.take(after.active,_r(after),side),j.ones_like(consumed),consumed))
        # Fidelity M1: the consumption's -enditem is B2's ITEM_END: the holder's Trick/Choice flags end.
        for name in STINT_ITEM_KEYS:
            if c.trackers.mon_features is not None and name in c.trackers.mon_features:
                p=_li.take(after.active,_r(after),side);c=feature(c,side,p,name,j.zeros_like(p),consumed)
        # Fidelity patch B: a Lum Berry's onEat removes confusion (-end|X|confusion), e.g. one Baton-passed in.
        # States without the leaf (authored fixtures) carry no confusion transition.
        # Fixture-only guard: transition.py and secondary.py callers always pass BattleState, which has the leaf.
        if hasattr(before,'confusion_counter') and hasattr(after,'confusion_counter'):
            c=confusion_end(c,after,side,_mask(use,len(c.trackers.error))&_confusion_ended(before,after,side))
    return observe(c,after,use)


def white_herb(c,before,after,side,use):
    """One White Herb use by `side`'s active (fidelity WH): -enditem|X|White Herb, then -clearnegativeboost|X|[silent]
    (data/items.ts whiteherb: useItem, then onUse).

    B2 folds them as a consumption, like a berry eaten: public_items CONSUME (the item revealed and removed; not a
    mutation, so the item ledger stays), public_active ITEM_END (the per-stint item flags end), and CLEAR_NEGATIVE on
    the holder's public stages. That is item_changes' consumption for this one active, with the holder's stage copy
    observe makes; the lines carry no HP or status, so neither active's condition is polled here.
    """
    b=len(c.trackers.error);use=_mask(use,b);r=_r(after);p=_li.take(after.active,r,side)
    c=reveal_item(c,before,side,_get(before,'item',side),use)
    c=c._replace(trackers=_write(c.trackers,'item_removed',side,p,j.ones_like(use),use))
    for name in STINT_ITEM_KEYS:
        if c.trackers.mon_features is not None and name in c.trackers.mon_features:
            c=feature(c,side,p,name,j.zeros_like(p),use)
    return c._replace(trackers=_write(c.trackers,'boosts',side,p,_get(after,'boosts',side),use))


def knock_off(c,before,after,side,use):
    """One actual Knock Off removal: -enditem|Y|Item|[from] move: Knock Off|[of] X.

    B2: public_items KNOCK_OFF (revealed = the removed item, removed, mutated, knocked), the
    public_active ITEM_END clear of the choice/swap flags, and public_damage's
    removal credit on the victim's side (items_removed[victim] += 1). The
    removed item is shown without narrowing: a mutated item no longer narrows
    (_reset_item_narrowing). Never routed through item_changes, which would
    treat it as a consumption and narrow by it.
    """
    b=len(c.trackers.error);use=_mask(use,b);r=_r(after);p=_li.take(after.active,r,side)
    c=_law_settle(c)   # set_posterior_law 3: H3b reads the item shown before this mutation
    c=c._replace(trackers=_write(c.trackers,'shown_item',side,p,_get(before,'item',side),use))
    c=c._replace(trackers=_write(c.trackers,'item_removed',side,p,j.ones_like(use),use))
    for name in STINT_ITEM_KEYS:
        if c.trackers.mon_features is not None and name in c.trackers.mon_features:
            c=feature(c,side,p,name,j.zeros_like(p),use)
    # Fidelity M1: B2's ledger KNOCK_OFF marks the item mutated and, for an unmutated mon with no recorded
    # original, records the removed item as its original assignment (public_items.record own_removal).
    if c.trackers.mon_features is not None and 'item_mutated' in c.trackers.mon_features:
        lost=_get(before,'item',side)
        fresh=(_mon_fact(c,'item_mutated',side,p)==0)&(_mon_fact(c,'item_original',side,p)==0)
        c=feature(c,side,p,'item_original',lost,use&fresh)
        c=feature(c,side,p,'item_mutated',j.ones_like(p),use)
    c=_reset_item_narrowing(c,side,p,use)
    t=c.trackers;fields=t.field_features
    if fields is not None and 'items_removed_credit' in fields:
        credit=fields['items_removed_credit']
        credit=_li.put(credit,r,(side,),_li.take(credit,r,side)+use.astype(credit.dtype))
        c=c._replace(trackers=t._replace(field_features={**fields,'items_removed_credit':credit}))
    return c


def trick(c,before,after,side,use,choice_items,herb_used=None):
    """One successful Trick by `side` (fidelity M1, design 2.5). Showdown prints -activate|S|move: Trick|[of] T,
    then for T and for S: -item|X|received|[from] move: Trick, or -enditem|X|lost|[silent]|[from] move: Trick
    when nothing comes back (data/moves.ts trick onHit).

    Per mon, as B2 folds those lines: the ledger (public_items.record TRICK_RECEIVE / REMOVE) reveals the
    received item, or the lost one when nothing came back (shown_item, read as the known item); removed
    is "nothing received" (item_removed); the item is mutated; and a mon unmutated with no recorded original
    before this Trick gets the item it held as its original (TRICK_RECEIVE's partner credit or REMOVE's own
    removal). The seat flags (public_active): -item is ITEM_SET (item_swapped, choice_public = a Choice item
    received, choice_locked reset), -enditem is ITEM_END (all three reset). A mutated item no longer narrows
    (design 13 item 4: B2's matching key is 0), so both mons' item narrowing is reset.
    B2's identical-swap quirk: a Band <-> Band Trick leaves the state unchanged but prints the same lines,
    so `use` is the transition's success mask, never a before/after item difference.
    Fidelity WH: herb_used [B,2] (by side) marks a receiver that used a received White Herb inside onHit; its
    -enditem and -clearnegativeboost precede its own -item line (the target's lines first, then the user's), and B2
    ends the Trick pairing at any non-item line (public_items.begin_event), so a partner credit read from a -item line
    after one is lost: the user's from the target's line when the target used it, the target's from the user's line
    when either did. A mon that received nothing keeps its own removal credit (its -enditem [silent]).
    """
    b=len(c.trackers.error);use=_mask(use,b);r=_r(after)
    c=_law_settle(c)   # set_posterior_law 3: H3b reads the items shown before this Trick
    if herb_used is None:herb_user=herb_target=j.zeros(b,bool)
    else:
        herb_used=j.asarray(herb_used,bool);herb_user=herb_used[r,side];herb_target=herb_used[r,1-side]
    for m,broken in ((side,herb_target),(1-side,herb_target|herb_user)):
        p=_li.take(after.active,r,m)
        received=_get(after,'item',m);lost=_get(before,'item',m);got=received>0
        c=c._replace(trackers=_write(c.trackers,'shown_item',m,p,j.where(got,received,lost),use))
        c=c._replace(trackers=_write(c.trackers,'item_removed',m,p,~got,use))
        facts=c.trackers.mon_features
        if facts is not None and 'item_mutated' in facts:
            fresh=(_mon_fact(c,'item_mutated',m,p)==0)&(_mon_fact(c,'item_original',m,p)==0)
            c=feature(c,m,p,'item_original',lost,use&fresh&~(broken&got))
            c=feature(c,m,p,'item_mutated',j.ones_like(p),use)
        choice=got&j.asarray(choice_items)[j.clip(received,0,len(choice_items)-1)]
        for name,value in (('item_swapped',got),('choice_public',choice),('choice_locked',j.zeros_like(got))):
            if c.trackers.mon_features is not None and name in c.trackers.mon_features:
                c=feature(c,m,p,name,value.astype(j.int32),use)
        c=_reset_item_narrowing(c,m,p,use)
    return c


def recharge_turn(c,state,side,use):
    """B2 on cant|X|recharge (fidelity M1): CLEAR_RECHARGE ends the seat's mustrecharge flag, STALL_BREAK
    its stall count (already zero after the Hyper Beam move), EXPIRE_ACTION its Destiny Bond (the
    destiny_bond hook at the same attempt). It is no decision opportunity (public_tendency drops recharge
    cants) and no Truant anchor. A recharge whose action a Gen 3 faint cancels expires silently at the
    residual and B2 keeps the flag: its stale bit, matched on purpose (design 13 item 3); arrival (install)
    and the faint clear end it."""
    use=_mask(use,len(c.trackers.error));p=_li.take(state.active,_r(state),side)
    c=volatile(c,state,side,'mustrecharge',j.zeros_like(use),use)
    return feature(c,side,p,'stall_counter',j.zeros_like(p),use)


def destiny_bond(c,state,side,use):
    """The active's public destinybond bag bit, written from the actual volatile, and the end of its 'rage' bit.

    transition.py calls this at every actual move attempt, before any stop (recharge, sleep, flinch, paralysis), and
    again when Destiny Bond executes. destinybond: B2 expires it (EXPIRE_ACTION) at that attempt's move or cant line
    or confusion self-hit. rage: its onBeforeMove removes it at the same attempt (data/moves.ts:14578-14582) and
    rage_start sets it again if a Rage lands. A switch-time Pursuit is no attempt and never calls this, so it keeps
    'rage'. FAINT and arrival clears are the existing faint_clear/install.
    """
    from .state import DESTINY_BOND
    use=_mask(use,len(c.trackers.error));held=(_get(state,'volatile',side)&j.uint32(DESTINY_BOND))!=0
    c=volatile(c,state,side,'destinybond',held,use)
    return volatile(c,state,side,'rage',j.zeros_like(held),use)


def rage_start(c,state,side,use):
    """The active's public 'rage' bag bit at -singlemove|X|Rage (src/pokezero/showdown.py _update_volatiles).

    The holder's next move attempt ends it without a line: destiny_bond above clears it there, as the host reader does.
    Both therefore agree with the engine's own bit (power_markers.RAGE). The JAX fold (public_active.py) still keeps the
    entry until the mon leaves or faints: its EXPIRE_ACTION mask lacks 'rage', and adding it would change the encoder."""
    use=_mask(use,len(c.trackers.error))
    return volatile(c,state,side,'rage',j.ones_like(use),use)


def party_cure(c,before,after,side,use,table=None):
    # Heal Bell's actual living non-Soundproof write; known slots only. Never
    # reveal unseen bench identity or private status from a scan.
    if table is not None:c=reveal_ability(c,before,side,use&table.soundproof[_get(before,'ability',side)])
    r=_r(before)
    for p in range(6):
        changed=use&(_li.take(before.status,r,side,p)!=_li.take(after.status,r,side,p))
        old=c.trackers.status;slot=_li.take(c.trackers.physical_to_public,r,side,p);at=j.clip(slot,0,5)
        yes=changed&(slot>=0)
        c=c._replace(trackers=c.trackers._replace(status=_li.put(old,r,(side,at),j.where(yes,_li.take(after.status,r,side,p),_li.take(old,r,side,at)))))
        cured=yes&(_li.take(after.status,r,side,p)==0)
        c=c._replace(trackers=port.condition(c.trackers,side,j.full(len(r),p,j.int32),_li.take(before.status,r,side,p),_li.take(after.status,r,side,p),yes))
        for name in ('sleep_turns','rest_sleep','toxic_stage','sleep_skipped_turns','sleep_cant_pending','sleep_usable_pending'):
            c=feature(c,side,p,name,j.zeros(len(r),j.int32),cured)
        c=_refresh(c,side,p,yes)
    c=c._replace(trackers=port.team_cure(c.trackers,side,use))
    return c


def damage(c,state,side,dealt,taken,use):
    # Keep observer-relative fractions; only readout of the OWN victim uses
    # exact HP. Foe-victim public fractions come from shown percentage points.
    r=_r(state);foe=1-side;p=_li.take(state.active,r,foe);slot=j.clip(_li.take(c.trackers.physical_to_public,r,foe,p),0,5)
    previous=_li.take(c.trackers.hp_percent,r,foe,slot)
    current=tr._percent(_get(state,'hp',foe),_get(state,'max_hp',foe))
    shown=en.ratio(j.maximum(0,previous-current),100,limit=100,pair=True)
    exact=en.ratio(taken,_get(state,'max_hp',foe),pair=True)
    if c.trackers.damage_history is not None:
        return c._replace(trackers=c.trackers._replace(damage_history=damage_history.direct(
            c.trackers.damage_history,side,shown,exact,use & (taken>0),pairs=True)))
    shown,exact=en.value(shown),en.value(exact)
    c=c._replace(trackers=_write(c.trackers,'damage_exact_dealt',side,_li.take(state.active,r,side),exact,use))
    c=c._replace(trackers=_write(c.trackers,'damage_exact_taken',foe,p,exact,use))
    c=feature(c,side,_li.take(state.active,r,side),'last_damage_dealt',shown,use)
    return feature(c,foe,p,'last_damage_taken',shown,use)


def law_enabled(c):
    """The shared set-posterior law is declared on these belief tables (engine_device_belief.Tables.law). Static: off, no
    law-only hook is traced and every program is unchanged."""
    return c.belief_tables is not None and getattr(c.belief_tables,'law',None) is not None


def law3_enabled(c):
    """Set-posterior law 3's device fold is carried (engine_device_law; static)."""
    from . import engine_device_law
    return engine_device_law.enabled(c.trackers,c.belief_tables)


def _law_settle(c):
    if not law3_enabled(c):return c
    from . import engine_device_law
    return c._replace(trackers=engine_device_law.settle(c.trackers,c.belief_tables))


def law_settle(c):
    """The law-3 fold's eager ladder (the step's end; a no-op off)."""
    return _law_settle(c)


def law_move_hard(c,state,side,move_id,use):
    """Pursuit's tagged move declaration, evaluated without committing its public writes: the law's hard facts."""
    from . import engine_device_law
    evidence=Context(c.trackers,c.belief_tables,c.port_tables)
    move(evidence,state,side,move_id,use,pp_use=True,from_tag=True)
    return engine_device_law.hard_of(evidence.trackers)


def law_strike(c,state,side,move,caller_move,critical,hits_sub,endured,dealt,hp_before,hp_after,num,den,use,*,
               sub_before,sub_after,pursuit=False,hit_by=None,hard_mask=None,locked=None):
    """Set-posterior law 3 at one damage reveal (engine_device_law.strike: D7 on the attacker, D8 on the defender from
    a shown 100%). Reads only operands the step already computed; no draw. A no-op without the law-3 fold."""
    if not law3_enabled(c):return c
    from . import engine_device_law
    r=_r(state);foe=1-j.broadcast_to(j.asarray(side,j.int32),(len(r),))
    shown=_li.take(c.trackers.hp_percent,r,foe,j.clip(_li.take(c.trackers.active_slot,r,foe),0,5))
    trackers,_=engine_device_law.strike(c.trackers,c.belief_tables,state,side,move,caller_move,critical,hits_sub,endured,
        dealt,hp_before,hp_after,num,den,use,sub_before=sub_before,sub_after=sub_after,shown_before=shown,pursuit=pursuit,
        hit_by=hit_by,hard_mask=hard_mask,locked=locked)
    return c._replace(trackers=trackers)


def set_posterior_enabled(c):
    """Narrowing A: the damage reveal's set_posterior producer exists only with its tables (set_posterior_narrowing;
    engine_device_belief.Tables.posterior). Off, no hook below is traced and every program is unchanged."""
    return (c.belief_tables is not None and getattr(c.belief_tables,'posterior',None) is not None
        and c.trackers.belief_mask is not None)


def posterior_move_hard(c,state,side,move_id,use):
    """Pursuit's tagged move declaration, evaluated without committing its public writes."""
    evidence=Context(c.trackers,c.belief_tables,c.port_tables)
    move(evidence,state,side,move_id,use,pp_use=True,from_tag=True)
    return evidence.trackers.belief_mask


def set_posterior_strike(c,state,side,move,caller_move,critical,hits_sub,endured,dealt,hp_before,hp_after,num,den,use,
                         *,pursuit=False,hit_by=None,hard_mask=None):
    """Narrowing A at one damage reveal: side's move hit the other side's active (device_set_posterior.in_tree). An
    admitted strike's fitting variants narrow the attacker's standing pin (narrow_pin) and refresh it, as B2 installs
    set_posterior's support. Reads only operands the step already computed; no draw."""
    if not set_posterior_enabled(c):return c
    from . import device_set_posterior
    trackers,_=device_set_posterior.in_tree(c.trackers,c.belief_tables,state,side,move,caller_move,critical,hits_sub,
        endured,dealt,hp_before,hp_after,num,den,use,pursuit=pursuit,hit_by=hit_by,hard_mask=hard_mask)
    return c._replace(trackers=trackers)


def negative_hp_line(c,state,side,use,*,source_class):
    # Called before observe at each actual HP-line cutpoint. The shared hp_line
    # hook composes this notification with observer-relative damage history.
    return c._replace(trackers=negative_items.hp_line(c.trackers,state,side,use,source_class=source_class))


FAINT_CLEAR_KEYS=('confusion_turns','encore_turns','wrap_trap_turns','stall_counter','sub_present',
                  'item_swapped','choice_locked','choice_public')


def faint_clear(c,before,after,use):
    """B2's FAINT public clear for an active whose HP reached zero this step.

    public_active.apply(FAINT) empties the fainted seat's volatile bag (recharge
    included), resets its confusion/encore/partial-trap clocks, stall counter
    and choice/swap flags, and clears Mean Look on BOTH seats. The fainted mon
    stays the active token until its replacement arrives, so the replacement
    request must see this. The SUB fraction is the bag's substitute bit in B2.
    Keys absent from this carry (deferred features) are skipped.
    """
    r=_r(after);b=len(r);use=_mask(use,b);hit=[]
    for side in range(2):
        p=_li.take(after.active,r,side)
        hit.append(use&(_li.take(before.hp,r,side,j.clip(p,0,5))>0)&(_get(after,'hp',side)==0))
    for side in range(2):
        p=_li.take(after.active,r,side)
        history=c.trackers.type_changed
        c=c._replace(trackers=c.trackers._replace(type_changed=_li.put(history,r,(side,),
            j.where(hit[side],False,_li.take(history,r,side)))))
        c=c._replace(trackers=_write(c.trackers,'public_volatiles',side,p,j.zeros((b,len(VOLATILE_NAMES)),bool),hit[side]))
        for name in FAINT_CLEAR_KEYS:
            if name in c.trackers.mon_features:c=feature(c,side,p,name,j.zeros_like(p),hit[side])
        c=feature(c,side,p,'meanlook_trap',j.zeros_like(p),hit[0]|hit[1])
        # Transform: B2's FAINT clears the mark (public_abilities.faint keeps the running ability); the engine reverted
        # the fainted active (transform.faint_revert), so read the mark from the carry, not the state.
        c=_transform_clear(c,after,side,p,hit[side]&_transformed(c,after,side))
        c=_copied_clear(c,after,side,hit[side])
    return c


def turn_end(c,before,after,ordinary,*,upkeep=None,leftovers=None,residual=None,upkeep_living=None):
    """End of an actual step: the step's final observation, then its residual/upkeep facts, then the TURN line.

    upkeep: the lanes on which Showdown printed |upkeep (the residual ran to its end without a checkWin inside a handler;
    the caller decides, transition.step_with_chance's F1 mask). residual: the lanes whose residual ran, so printed its
    weather -weather|...|[upkeep] line (None: ordinary, as before). upkeep_living [B,2]: an active whose |faint| line
    follows that |upkeep (a Perish end-path faint), which B2's non-proc sweep still sees alive (None: none)."""
    c=observe(c,after,~before.done)
    c=faint_clear(c,before,after,~before.done)
    c=derived_volatiles(c,after,~before.done)
    c=lock_residual(c,before,after,~before.done)   # Gen 3 batch W06: Uproar end, fatigue confusion
    # A paused action/residual or forced replacement has no next TURN line.
    # A completed replacement may open that line even without residual work.
    ready=(~before.done&~after.done&~after.pending_residual&~j.any(after.forced_switch,axis=1)
        &(c.trackers.turn<after.turn+1))
    for side in range(2):
        p=_li.take(after.active,_r(after),side);alive=ready&(_get(after,'hp',side)>0)
        clocks=[('confusion_turns',_get(after,'confusion_counter',side)>0),('encore_turns',_get(after,'encore_counter',side)>0)]
        # Fidelity M2: WRAP_TRAP_TURNS follows the same TURN rule while partiallytrapped is held.
        if hasattr(after,'partial_trap_counter') and 'wrap_trap_turns' in c.trackers.mon_features:
            clocks.append(('wrap_trap_turns',_get(after,'partial_trap_counter',side)>0))
        for name,active in clocks:
            # BUG F2: B2 advances a held clock only on a |turn| line (public_active.py:240, elapsed += held at TURN): so
            # on `ready`, the TURN line's own gate below, not on every ordinary step. A battle-ending step prints no TURN;
            # a turn whose residual KO requests a replacement prints its TURN at the replacement step.
            c=feature(c,side,p,name,j.ones_like(p),alive&active,add=True)
            c=feature(c,side,p,name,j.zeros_like(p),ordinary&~active)
    t=c.trackers;fields=t.field_features
    # The residual's weather handler prints either an upkeep line for active weather or a clear line when it expires.
    # Match the public field fold and leave the count alone when the step skips residual work.
    weather_tick=ordinary if residual is None else _mask(residual,len(c.trackers.error))
    up=j.where(weather_tick,j.where(after.weather!=0,fields['weather_upkeeps']+1,0),fields['weather_upkeeps'])
    c=c._replace(trackers=t._replace(field_features={**fields,'weather_upkeeps':up}))
    if upkeep is not None:
        facts=c.trackers.mon_features
        pending=facts['sleep_cant_pending']!=0
        on=_mask(upkeep,len(c.trackers.error))[:,None,None]
        c=c._replace(trackers=c.trackers._replace(mon_features={**facts,
            'sleep_skipped_turns':j.where(on&pending,0,facts['sleep_skipped_turns']),
            'sleep_cant_pending':j.where(on,0,facts['sleep_cant_pending']),
            'sleep_usable_pending':j.where(on,0,facts['sleep_usable_pending'])}))
        c=c._replace(trackers=port.upkeep(c.trackers,upkeep))
        c=c._replace(trackers=negative_items.upkeep(c.trackers,c.belief_tables,leftovers,upkeep,current_state=after,
            living=upkeep_living))
    return public_turn(c,after,ready,after.turn+1)


def color_change(c,before,after,side,use):
    changed=use&j.any(_get(before,'types',side)!=_get(after,'types',side),axis=1)
    c=type_event(c,side,changed)
    c=reveal_ability(c,after,side,changed)
    p=_li.take(after.active,_r(after),side)
    return c._replace(trackers=_write(c.trackers,'shown_types',side,p,_get(after,'types',side),changed))


def type_event(c,side,use):
    """Record an emitted typechange or formechange event, even a return to native typing.

    Transform alone is a separate host refusal and does not set this history. Producers pass their actual public
    event mask; identity or current typing cannot reconstruct an earlier event. No inference consumes this yet.
    """
    t=c.trackers;r=j.arange(len(t.error));history=t.type_changed
    return c._replace(trackers=t._replace(type_changed=_li.put(history,r,(side,),
        _li.take(history,r,side)|_mask(use,len(r)))))


def drag(c,before,after,side,table,use):
    # One actual drag operation owns exactly one depart/install/entry. Its
    # pre-entry incoming private operands already exist in the actual before
    # state; only public handler results are exposed.
    # depart reads the departing mon as the active, as on a switch (its depart runs before the active changes): a dragged
    # Natural Cure holder's cure (-curestatus|X|...|[from] ability: Natural Cure, printed before the drag line) is
    # observed on its own slot, not on the incoming mon that `after` already holds as active.
    c=depart(c,before,after._replace(active=before.active),side,table,use)
    # The dragged-out mon's slot drops its stages, as withdraw does for a switch (entry.depart zeroes the engine's), so
    # no stale stages sit on a bench slot: device_public_world_state.py:388 copies every public slot's stages into a
    # materialized foe, bench included.
    c=c._replace(trackers=_write(c.trackers,'boosts',side,_li.take(before.active,_r(before),side),
        j.zeros((len(c.trackers.error),7),j.int32),use))
    # Bug J: install from the pre-entry state, as a switch's install precedes its entry. dragging.drag has already run
    # entry.enter (Spikes) in `after`, so installing from it put the damage history's arrival baseline below the
    # entrant's Spikes damage, which B2 counts in the round's damage taken (last_damage_taken, damage_exact_taken at
    # TURN). The entry below reads `after`: its observe records that loss in the damage history, and it updates the
    # upkeep's non-proc HP snapshot from it (the install's snapshot is pre-Spikes), as for a switch-in.
    incoming=before._replace(active=_li.put(before.active,_r(before),(side,),_li.take(after.active,_r(after),side)))
    c=install(c,incoming,side,use)
    return entry(c,incoming,after,side,table,use) if table is not None else observe(c,after,use)


def public_move_state(c,before,after,side,move,use,*,w07_charge=None):
    """Observable volatile starts/ends, not private remaining durations.

    Gen 3 batch W07: `w07_charge` is the step's TwoTurnTable.charge ([M] bool, the seven generic twoturnmove members,
    Solar Beam excluded). The public 'solarbeam' volatile is B2's prepare record of Solar Beam's -prepare
    (src/pokezero/showdown.py _CHARGE_MOVE_VOLATILES = {"solarbeam"}); the host records no volatile for a Fly / Dig /
    Dive / Bounce / Skull Bash / Razor Wind / Sky Attack -prepare. A charge_move holding one of those members therefore
    does not count as the 'solarbeam' volatile here. None (a table without W07 members) keeps the A2 reading, where
    charge_move can hold Solar Beam only."""
    for target in (side,1-side):
        p=_li.take(after.active,_r(after),target)
        for key,old,new in (
            ('sub_present',_get(before,'substitute_hp',target)>0,_get(after,'substitute_hp',target)>0),
            ('confusion_turns',_get(before,'confusion_counter',target)>0,_get(after,'confusion_counter',target)>0),
            ('encore_turns',_get(before,'encore_counter',target)>0,_get(after,'encore_counter',target)>0),
            ('meanlook_trap',_get(before,'trap_source',target)>=0,_get(after,'trap_source',target)>=0)):
            changed=use&(old!=new)
            # Start at zero elapsed; active presence supplied separately for
            # duration features whose zero could also mean absent.
            value=new.astype(j.int32) if key in ('sub_present','meanlook_trap') else j.zeros_like(p)
            c=feature(c,target,p,key,value,changed)
    for target in (side,1-side):
        for name,field in (('confusion','confusion_counter'),('encore','encore_counter'),('substitute','substitute_hp'),('solarbeam','charge_move')):
            old=_get(before,field,target)>0;new=_get(after,field,target)>0
            if name=='solarbeam' and w07_charge is not None:
                charge=j.asarray(w07_charge,bool);top=charge.shape[0]-1
                old=old&~charge[j.clip(_get(before,field,target),0,top)]
                new=new&~charge[j.clip(_get(after,field,target),0,top)]
            c=volatile(c,after,target,name,new,use&(old!=new))
            if name=='substitute' and law3_enabled(c):
                # Set-posterior law 3: the side's own Substitute starts fresh (set_posterior's fresh_sub, D7's interval fit).
                from . import engine_device_law
                c=c._replace(trackers=engine_device_law.substitute(c.trackers,target,_mask(use,len(c.trackers.error))&~old&new,
                    j.zeros(len(c.trackers.error),bool)))
        old=(_get(before,'volatile',target)&j.uint32(4))!=0;new=(_get(after,'volatile',target)&j.uint32(4))!=0
        c=volatile(c,after,target,'leechseed',new,use&(old!=new))
        # Fidelity M1: -mustrecharge (mustrecharge onStart) is B2's RECHARGE: set when the counter starts (0 -> 2).
        # Never cleared here: B2 clears it only on cant|X|recharge (recharge_turn), arrival or a faint.
        if hasattr(before,'recharge_counter') and hasattr(after,'recharge_counter'):
            started=use&(_get(before,'recharge_counter',target)==0)&(_get(after,'recharge_counter',target)>0)
            c=volatile(c,after,target,'mustrecharge',j.ones_like(started),started)
        # Fidelity M2: a partial trap ended by the move (Rapid Spin's removeVolatile, a Substitute's onStart) prints
        # -end|X|Wrap|[partiallytrapped]: B2's WRAP_END resets the clock at once.
        if (hasattr(before,'partial_trap_counter') and hasattr(after,'partial_trap_counter')
                and 'wrap_trap_turns' in c.trackers.mon_features):
            ended=use&(_li.take(before.active,_r(before),target)==_li.take(after.active,_r(after),target))&(
                _get(before,'partial_trap_counter',target)>0)&(_get(after,'partial_trap_counter',target)==0)
            c=feature(c,target,_li.take(after.active,_r(after),target),'wrap_trap_turns',j.zeros_like(ended,j.int32),ended)
    c=lock_starts(c,before,after,use)
    c=derived_volatiles(c,after,use)
    return observe(c,after,use)


# Gen 3 batch W06 (WIRE-RULINGS M03): the public lock lines, read from the slot leaves BY NAME
# (locked_moves slot order: 0 lockedmove, 1 rollout, 2 iceball, 3 uproar, 4 bide). Only presence and the counter that
# decides an end are read: never bide_damage, bide_source, locked_aux beyond the fatigue gate, lock_fatigue_draws or a
# confusion duration, so no stored Bide amount or fatigue draw reaches the public carry before a line shows it.
LOCK_UPROAR_SLOT,LOCK_BIDE_SLOT,LOCK_LOCKEDMOVE_SLOT=3,4,0


def _lock(state,name,side,slot):
    """[B] the active's slot leaf (a state without the W06 leaves: zeros, an authored fixture)."""
    if not hasattr(state,name):return j.zeros(state.hp.shape[0],j.int32)
    return _li.take(getattr(state,name),_r(state),side,_li.take(state.active,_r(state),side))[:,slot]


def _same_living_active(before,after,side):
    r=_r(after)
    return (_li.take(before.active,r,side)==_li.take(after.active,r,side))&(_get(after,'hp',side)>0)


def lock_starts(c,before,after,use):
    """B2 folds Uproar's onStart -start|X|Uproar and Bide's onStart -start|X|Bide (data/moves.ts:20238-20242, 1280-1285)
    into the bag's uproar / bide entries. Both start inside the holder's own move (selfDrops; Bide's self hit), so
    public_move_state's before/after pair sees the slot go from absent to present on the same active. lockedmove,
    Rollout and Ice Ball start silently, and Defense Curl's volatile has no -start line (only its -boost): no bag entry."""
    if c.trackers.public_volatiles is None:return c
    use=_mask(use,len(c.trackers.error))
    for side in range(2):
        same=_same_living_active(before,after,side)
        for slot,name in ((LOCK_UPROAR_SLOT,'uproar'),(LOCK_BIDE_SLOT,'bide')):
            started=use&same&(_lock(before,'locked_move',side,slot)==0)&(_lock(after,'locked_move',side,slot)>0)
            c=volatile(c,after,side,name,j.ones_like(started),started)
    return c


def lock_residual(c,before,after,use):
    """The residual's public lock lines between a step's start (`before`) and end (`after`), for the same living active:

    - Uproar's onEnd -end|X|Uproar (data/moves.ts:20254-20256): the slot was held with counter 1 at the step's start
      (the duration falls once per residual, and nothing else lowers it) and is gone. B2 discards the bag's uproar.
      A Struggle delete (counter still above 1) prints no -end, and its onResidual still prints -start|X|Uproar|[upkeep]
      after the delete (data/moves.ts:20243-20253), which B2 re-adds: the bag keeps uproar, as here.
    - lockedmove's fatigue confusion -start|X|confusion|[fatigue] (data/conditions.ts:278-281): the lockedmove slot was
      held with counter 1 and trueDuration (locked_aux) <= 1, it is gone, and confusion is live now while the bag does
      not show it (a confusion already shown, or a failed Start: already confused or Own Tempo, prints nothing new).
      B2 adds confusion and starts CONFUSION_TURNS at 0; turn_end's TURN rule then advances it. Only the counter's
      presence is read, never its value (2 + lock_fatigue draw stays private)."""
    if c.trackers.public_volatiles is None or not hasattr(after,'locked_move'):return c
    use=_mask(use,len(c.trackers.error));r=_r(after)
    for side in range(2):
        same=use&_same_living_active(before,after,side)
        ended=same&(_lock(before,'locked_move',side,LOCK_UPROAR_SLOT)>0)&(_lock(before,'locked_counter',side,LOCK_UPROAR_SLOT)==1)&(
            _lock(after,'locked_move',side,LOCK_UPROAR_SLOT)==0)
        c=volatile(c,after,side,'uproar',j.zeros_like(ended),ended)
        p=_li.take(after.active,r,side);slot=j.clip(_li.take(c.trackers.physical_to_public,r,side,p),0,5)
        shown=_li.take(c.trackers.public_volatiles,r,side,slot)[:,VOLATILE_NAMES.index('confusion')]
        fatigue=same&(_lock(before,'locked_move',side,LOCK_LOCKEDMOVE_SLOT)>0)&(
            _lock(before,'locked_counter',side,LOCK_LOCKEDMOVE_SLOT)==1)&(
            _lock(before,'locked_aux',side,LOCK_LOCKEDMOVE_SLOT)<=1)&(_lock(after,'locked_move',side,LOCK_LOCKEDMOVE_SLOT)==0)&(
            _get(after,'confusion_counter',side)>0)&~shown
        c=volatile(c,after,side,'confusion',j.ones_like(fatigue),fatigue)
        c=feature(c,side,p,'confusion_turns',j.zeros_like(p),fatigue)
    return c


def bide_turn(c,state,side,turn,use):
    """Bide's BeforeMove (locked_moves.bide_before_move's BideTurn, from the transition's own call): both duration-1 exits
    print -end|X|Bide (data/mods/gen3/moves.ts:64-98: the -fail exit with no damage or no source, and the release, an
    opposing or a self-target one), which B2 discards from the bag. An aborted holder (onMoveAborted removes Bide
    silently) prints no -end, so B2's bag keeps bide until the holder leaves or faints: unchanged here too. The stored
    amount is not read (the release's damage shows through the ordinary HP lines)."""
    if c.trackers.public_volatiles is None:return c
    use=_mask(use,len(c.trackers.error))&(j.asarray(turn.fail)|j.asarray(turn.release))
    return volatile(c,state,side,'bide',j.zeros_like(use),use)


PERISH_BAG=('perish0','perish1','perish2','perish3')


def derived_volatiles(c,state,use):
    """Fidelity M2 (design 2.5): the actives' perish, yawn, partiallytrapped, encore and flashfire bag bits, from the actual
    state.

    B2 (public_active.project_line) folds -start|X|perishN (PERISH_START: perishN replaces the other perish bits;
    perish3 [silent] at Perish Song, then perishN each residual), -start|X|move: Yawn / -end|X|move: Yawn|[silent],
    and -activate|X|move: Wrap / -end|X|Wrap|[partiallytrapped] (silent or not). Each line comes exactly when the
    engine counter starts, changes or ends, so at every boundary B2's bag is perish{min(counter,3)} (perish0 only
    precedes the faint, whose FAINT clear empties the bag), yawn = counter>0 and partiallytrapped = counter>0.
    A switch-out drops them (withdraw), a Baton target carries perish and partiallytrapped (baton_copy). States
    without the leaves (authored fixtures) are left alone.

    Encore (the device harness's OPEN BUG C): B2 folds -start|X|Encore and -end|X|Encore (Showdown's encore condition
    onEnd prints it both at the residual expiry and when the encored move's PP runs out; gen3 residual order 10,
    subOrder 14), and an Encore's silent ends (switch-out, faint) clear the bag through withdraw and the faint clear.
    The engine's encore_counter starts with the -start and reaches 0 exactly at the -end, so encore = counter>0 is B2's
    bag at every boundary. public_move_state's write at the Encore move stays (it agrees); this is what clears it at
    the residual, where transition.py's Encore block calls no hook. The engine zeroes a fainted holder's encore_counter
    only at the step's end (transition.py's faint clear, after the residuals), so a read between the faint and that
    clear (a public_move_state later in the step, a fixture) sees a live counter on a fainted holder: hence the hp gate,
    as flashfire's. B2's FAINT clear has emptied the bag at the faint.

    Flash Fire (the device harness's OPEN BUG E): Showdown's Flash Fire onTryHit prints -start|X|ability: Flash Fire
    when it adds the flashfire volatile, and B2 folds it into the bag's flashfire entry; a Fire move into a holder that
    already has it adds nothing (-immune, no new -start), and the volatile ends silently: noCopy, so a Baton Pass drops
    it (B2's carry set has no flashfire, baton_copy's neither), a switch-out (withdraw) and a faint (B2's FAINT clear).
    The engine bit absorption.FLASH_FIRE in state.volatile is set by absorption.try_hit exactly then, kept through a
    second activation, cleared by a departure and not copied by baton.copy_to_recipient (LEECH_SEED only); a faint
    does not clear it, so flashfire = bit & hp>0 is B2's bag at every boundary."""
    if not hasattr(state,'perish_counter') or c.trackers.public_volatiles is None:return c
    use=_mask(use,len(c.trackers.error));r=_r(state)
    for side in range(2):
        p=_li.take(state.active,r,side);slot=j.clip(_li.take(c.trackers.physical_to_public,r,side,p),0,5)
        bag=_li.take(c.trackers.public_volatiles,r,side,slot)
        perish=_get(state,'perish_counter',side);shown=j.minimum(perish,3)
        for k,name in enumerate(PERISH_BAG):bag=bag.at[:,VOLATILE_NAMES.index(name)].set((perish>0)&(shown==k))
        bag=bag.at[:,VOLATILE_NAMES.index('yawn')].set(_get(state,'yawn_counter',side)>0)
        bag=bag.at[:,VOLATILE_NAMES.index('partiallytrapped')].set(_get(state,'partial_trap_counter',side)>0)
        bag=bag.at[:,VOLATILE_NAMES.index('encore')].set((_get(state,'encore_counter',side)>0)&(_get(state,'hp',side)>0))
        bag=bag.at[:,VOLATILE_NAMES.index('flashfire')].set(
            ((_get(state,'volatile',side)&j.uint32(FLASH_FIRE))!=0)&(_get(state,'hp',side)>0))
        from .state import ATTRACT
        bag=bag.at[:,VOLATILE_NAMES.index('attract')].set(
            ((_get(state,'volatile',side)&j.uint32(ATTRACT))!=0)&(_get(state,'hp',side)>0))
        # Gen 3 batch W10 (M08): taunt = taunt_counter>0 (-start|X|move: Taunt at the hit, -end at the order-10
        # subOrder-15 residual), disable = disable_move>0 (-start|X|Disable|<move>, -end at its tick), torment / imprison /
        # grudge = bits 20-22 (restrictions.py). Each is hp-gated like encore: the step-end faint clear zeroes them after a
        # read inside the step. States without the leaves (authored fixtures, older layouts) are left alone.
        if hasattr(state,'taunt_counter'):
            alive=_get(state,'hp',side)>0;bits=_get(state,'volatile',side)
            for name,value in (('taunt',_get(state,'taunt_counter',side)>0),('disable',_get(state,'disable_move',side)>0),
                               ('torment',(bits&j.uint32(1<<20))!=0),('imprison',(bits&j.uint32(1<<21))!=0),
                               ('grudge',(bits&j.uint32(1<<22))!=0)):
                if name in VOLATILE_NAMES:bag=bag.at[:,VOLATILE_NAMES.index(name)].set(value&alive)
        c=c._replace(trackers=_write(c.trackers,'public_volatiles',side,p,bag,use))
    return c


def weather(c,before,after,use,*,permanent=False,side=None):
    t=c.trackers;fields=t.field_features
    changed=use&((before.weather!=after.weather)|(before.weather_counter!=after.weather_counter))
    if side is not None:c=c._replace(trackers=port.weather(c.trackers,side,after.weather,changed,ability=permanent))
    c=c._replace(trackers=c.trackers._replace(field_features={**fields,
        'weather_upkeeps':j.where(changed,0,fields['weather_upkeeps']),
        'weather_permanent':j.where(changed,j.asarray(permanent)&(after.weather!=0),fields['weather_permanent'])}))
    return observe(c,after,use)


def wish(c,side,use,*,start=False,resolved=False):
    """Public declaration/actual heal only; silent expiry uses public TURN.

    The original parser stores the declaration turn, not the numerical engine
    counter or elapsed residual ticks. A pending second declaration cannot
    rearm. A full-HP landing has no heal line and stays pending until TURN.
    """
    t=c.trackers;f=t.field_features;r=j.arange(len(t.error));use=_mask(use,len(r))
    old=_li.take(f['wish_set_turn'],r,side);arm=(old<0)|((t.turn-old)>1)
    declared=j.where(use&j.asarray(start)&arm,t.turn,old)
    declared=j.where(use&~j.asarray(start)&_mask(resolved,len(r)),-1,declared)
    elapsed=t.turn-declared
    pending=(declared>=0)&(elapsed<=1)
    remaining=j.where((declared>=0)&(elapsed>=0)&(elapsed<=1),2-elapsed,0)
    return c._replace(trackers=t._replace(field_features={**f,
        'wish_set_turn':_li.put(f['wish_set_turn'],r,(side,),declared),
        'wish_turns':_li.put(f['wish_turns'],r,(side,),j.where(use,remaining,_li.take(f['wish_turns'],r,side))),
        'wish_pending':_li.put(f['wish_pending'],r,(side,),j.where(use,pending,_li.take(f['wish_pending'],r,side)))}))


def before_move(c,state,side,result,use,*,loafing=False,sleep_usable=False):
    p=_li.take(state.active,_r(state),side)
    truant_cant=use&j.asarray(loafing)&((result.status!=5)|j.asarray(sleep_usable))&(result.status!=6)
    c=c._replace(trackers=port.anchor(c.trackers,side,truant_cant,loaf=True))
    asleep=use&(_get(state,'status',side)==5)&(result.status==5)
    # Gen 3 slp.onBeforeMove (priority 10) increments skippedTime for a sleepUsable move BEFORE flinch,
    # Truant, confusion, or Attract can interrupt it; every such interruption prints a public post-sleep
    # BeforeMove line (|cant|...|flinch, |-activate|...|confusion, etc.) without revealing the move.
    # Credit skippedTime once here and clear pending flags so upkeep does not zero it and a following
    # switch-out refunds it cleanly without double-counting.
    interrupted=asleep&j.asarray(sleep_usable)&~result.can_act
    c=feature(c,side,p,'sleep_turns',j.ones_like(p),asleep,add=True)
    c=feature(c,side,p,'sleep_skipped_turns',j.ones_like(p),interrupted,add=True)
    c=feature(c,side,p,'sleep_cant_pending',j.where(interrupted,0,1),asleep)
    c=feature(c,side,p,'sleep_usable_pending',j.where(interrupted,0,j.asarray(sleep_usable,j.int32)),asleep)
    # A printed |cant| line. A confusion self-hit alone prints none, but a sleeping user of a sleep-usable move prints
    # |cant|X|slp first and then reaches confusion (gen3 slp onBeforeMove, priority 10, adds the cant line and returns
    # for move.sleepUsable: data/mods/gen3/conditions.ts:24-41; confusion's onBeforeMove, priority 3, then self-hits:
    # data/mods/gen4/conditions.ts:65-85, data/conditions.ts:179). B2 counts that cant line (public_tendency.apply
    # decision, public_active STALL_BREAK), so the self-hit does not suppress it here either.
    cant=use&~result.can_act&(~result.confusion_self_hit|asleep)
    c=opportunity(c,side,cant)
    # B2's STALL_BREAK on a |cant| line (public_active): a turn the active could not act ends its stall chain, as the
    # Python writer's counter does (Showdown's stall volatile lapses without a stalling move).
    c=feature(c,side,p,'stall_counter',j.zeros_like(p),cant)
    # B2's EXPIRE_ACTION on the cant line or confusion self-hit (public_active): an aborted action ends a two-turn charge
    # (gen3 twoturnmove.onMoveAborted removes the volatile with no -end line), e.g. a full paralysis on Solar Beam's
    # release turn; the engine's charge has ended, but public_move_state never sees an aborted action.
    c=volatile(c,state,side,'solarbeam',j.zeros_like(use),use&~result.can_act)
    # Fidelity patch B (design 2.5): the snap-out (confusion's time reaches 0 at BeforeMove) prints
    # -end|X|confusion; public_move_state cannot see it, its before being the post-BeforeMove state.
    # A result without the field (an authored fixture) carries no confusion transition.
    # Fixture-only guard: transition.py always passes mechanics.BeforeMove, which has the field.
    left=getattr(result,'confusion_counter',None)
    if left is not None:c=confusion_end(c,state,side,use&(_get(state,'confusion_counter',side)>0)&(j.asarray(left)==0))
    return _refresh(c,side,p,use&(_get(state,'status',side)==5)&(result.status==5))


def volatile(c,state,side,name,value,use):
    r=_r(state);p=_li.take(state.active,r,side);slot=j.clip(_li.take(c.trackers.physical_to_public,r,side,p),0,5)
    old=_li.take(c.trackers.public_volatiles,r,side,slot);new=old.at[:,VOLATILE_NAMES.index(name)].set(value)
    return c._replace(trackers=_write(c.trackers,'public_volatiles',side,p,new,use))


def _confusion_ended(before,after,side):
    """[B] the same living active's actual confusion ended between before and after."""
    r=_r(after)
    return ((_li.take(before.active,r,side)==_li.take(after.active,r,side))&(_get(before,'confusion_counter',side)>0)
        &(_get(after,'confusion_counter',side)==0)&(_get(after,'hp',side)>0))


def confusion_end(c,state,side,use):
    """Fidelity patch B: B2's -end|X|confusion on the active of `side`.

    Showdown prints it whenever removeVolatile('confusion') ends a living active's
    confusion: the BeforeMove snap-out, a Lum Berry's onEat, Own Tempo's onUpdate
    (data/mods/gen4/conditions.ts, data/conditions.ts confusion onEnd). B2's REMOVE
    (public_active.apply) drops the bag entry and resets the CONFUSION_TURNS clock.
    A switch-out or a faint ends it silently: install/withdraw and faint_clear.
    """
    use=_mask(use,len(c.trackers.error));p=_li.take(state.active,_r(state),side)
    c=volatile(c,state,side,'confusion',j.zeros_like(use),use)
    return feature(c,side,p,'confusion_turns',j.zeros_like(p),use)


def baton_copy(c,state,side,outgoing,use):
    r=_r(state);p=_li.take(state.active,r,side);src=j.clip(_li.take(c.trackers.physical_to_public,r,side,outgoing),0,5)
    # Fidelity M2: perishN and partiallytrapped are Baton-transferred in B2 (src/pokezero/showdown.py
    # _BATON_PASS_TRANSFERRED_VOLATILES); yawn is noCopy and is not. Gen 3 W13: ingrain and curse are transferred there
    # too (showdown.py:5170-5172; baton.py copies ROOTED and CURSED); nightmare is noCopy (data/moves.ts:12718) and is not.
    # 'rage' is there as well, but Baton Pass's own attempt has already cleared it (destiny_bond), so none is passed.
    # Gen 3 batch W06: bide and uproar are in B2's transferred set as well (showdown.py:5170-5172).
    # Gen 3 batch W10: taunt and grudge are transferred too (showdown.py:5170; baton.py copies taunt_counter and GRUDGE);
    # disable, torment and imprison are not (baton.py drops the disable leaves and bits 20/21).
    # Gen 3 W18 (wave-9 integration): focusenergy likewise (showdown.py:5172; baton.py copies FOCUS_ENERGY).
    names={'confusion','leechseed','substitute','solarbeam','partiallytrapped','ingrain','curse','rage','bide','uproar',
           'taunt','grudge','focusenergy','mudsport','watersport',*PERISH_BAG}
    allowed=j.asarray([name in names for name in VOLATILE_NAMES])
    bag=_li.take(c.trackers.public_volatiles,r,side,src)&allowed[None,:]
    c=c._replace(trackers=_write(c.trackers,'public_volatiles',side,p,bag,use))
    # Not meanlook_trap: B2 clears it at every arrival, Baton included (see install).
    for name in ('confusion_turns','sub_present','wrap_trap_turns'):
        if name not in c.trackers.mon_features:continue
        value=_li.take(c.trackers.mon_features[name],r,side,src)
        c=feature(c,side,p,name,value,use)
    c=c._replace(trackers=_write(c.trackers,'last_moves',side,p,j.full_like(p,-2),use))
    return c


def withdraw(c,state,side,physical,use):
    b=len(c.trackers.error)
    c=c._replace(trackers=_write(c.trackers,'boosts',side,physical,j.zeros((b,7),j.int32),use))
    c=c._replace(trackers=_write(c.trackers,'public_volatiles',side,physical,j.zeros((b,len(VOLATILE_NAMES)),bool),use))
    for name in ('turns_active','confusion_turns','encore_turns','stall_counter','sub_present','meanlook_trap','wrap_trap_turns'):
        if name in c.trackers.mon_features:c=feature(c,side,physical,name,j.zeros(b,j.int32),use)
    return c


def port_count(c,side,use,name):
    return c._replace(trackers=port.count(c.trackers,side,use,name))


def port_protect(c,side,acts,accuracy_pass,protected,protectable):
    return c._replace(trackers=port.protect(c.trackers,side,acts,accuracy_pass,protected,protectable))


def forecast(c,state,changed):
    """Forecast's |-formechange|X|<forme>|[msg]|[from] ability: Forecast for each active the engine re-formed at one
    WeatherChange event (changed [B,2], transition._forecast). B2 folds it as color_change's pair: the active's live-type
    overlay (public_types: a weather forme is a TYPE fact; the forme back to Castform is the species itself, which clears
    the overlay to its base types, the engine's revert value) and the ability reveal ([from] ability:,
    _confirmed_ability_from_event). An arrival (install) and a departure (type_revert) end the overlay as before."""
    for side in range(2):
        use=changed[:,side]
        c=type_event(c,side,use)
        c=reveal_ability(c,state,side,use)
        c=c._replace(trackers=_write(c.trackers,'shown_types',side,_li.take(state.active,_r(state),side),_get(state,'types',side),use))
    return c


def w09_unprojected(c,use):
    """Gen 3 batch W09 (WIRE-RULINGS I1; PROVISIONAL): the named refusal for I1 public lines this carry cannot project.

    Two uses, each marking BAD_PUBLIC_VALUE on the lanes in `use` [B] (the observation refuses them), never a silent drop:
    1. Leppa Berry's -activate|X|item: Leppa Berry|<move>|[consumed] (after its -enditem|X|Leppa Berry|[eat], which
       item_changes writes). No hook writes a PP restore, and the Python observer marks the holder's own PP unavailable
       after it (src/pokezero/own_moves.py OWN_PP_NONMOVE_CHANGE_UNAVAILABLE) while the device reads engine PP.
    2. The residual action's closing Update (transition.step, post-residual): its -enditem / -curestatus / -end lines
       follow |upkeep, but turn_end observes the state before its upkeep sweep, so the order cannot be projected.
    W26 (pp_ups) and a later public port retire these uses; until then this is the only W09 device write besides
    item_changes and the Nightmare volatile end."""
    t=c.trackers;use=_mask(use,len(t.error))
    return c._replace(trackers=t._replace(error=t.error|j.where(use,tr.BAD_PUBLIC_VALUE,0)))


def copy_and_change(c,state,side,use):
    """Gen 3 batch W26 (WIRE-RULINGS M13), PROVISIONAL: an executed Mimic, Sketch, Role Play, Skill Swap, Conversion,
    Conversion 2, Camouflage or Psych Up (transition._copy_and_change's `acting`). No B2 fold is registered for their public
    lines yet (-activate|X|move: Mimic|..., -start|X|typechange|..., the silent Skill Swap, -copyboost), so each acting lane
    is marked BAD_PUBLIC_VALUE (fail closed) instead of carrying a guessed public fact. The actual numerical state is
    observed so the stage / HP readers stay current."""
    b=len(c.trackers.error);use=_mask(use,b)
    c=c._replace(trackers=c.trackers._replace(error=c.trackers.error|j.where(use,tr.BAD_PUBLIC_VALUE,0)))
    return observe(c,state,use)
