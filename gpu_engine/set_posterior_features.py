"""Validated root-evidence payload -> transient source-bound feature inputs."""
from typing import NamedTuple
import hashlib
import json
import numpy as np
import jax.numpy as j


class Inputs(NamedTuple):
    support: object
    active: object
    weights: object
    prior: object
    source_binding: object


def compile_inputs(payload,catalog,state,*,owner,game_sha256):
    """Bind integer source rows to the public encounter axis, never party truth."""
    from pokezero.set_posterior import feature_rows
    rows=feature_rows(payload,catalog.source,game_sha256=game_sha256,require_prior=True)
    species=np.asarray(state.beliefs.species)
    if species.shape!=(1,2,6)or owner not in(0,1):raise ValueError('one owning feature root required')
    support=np.zeros((1,2,6,2),np.uint32);active=np.zeros((1,2,6),bool)
    width=catalog.source.device.variant_valid.shape[-1]
    weights=np.zeros((1,6,width),np.float32);prior=np.zeros_like(weights)
    seen=set()
    for slot,sid in enumerate(species[0,owner]):
        if not sid:continue
        from pokezero.randbat import canonical_gen3_randbat_species_id
        name=canonical_gen3_randbat_species_id(catalog.source.species_names[sid])
        row=rows.get(name)
        if row is None:raise ValueError('feature payload missing revealed source species')
        seen.add(name);active[0,owner,slot]=True
        for i,alive in enumerate(row['support']):
            if alive:support[0,owner,slot,i//32]|=np.uint32(1<<(i%32))
        for destination,values in ((weights,row['weights']),(prior,payload['prior_rows'][name]['weights'])):
            total=sum(values)
            destination[0,slot,:len(values)]=[float(w/total)for w in values]
    if seen!=set(rows):raise ValueError('feature payload contains foreign public species')
    return Inputs(j.asarray(support),j.asarray(active),j.asarray(weights),j.asarray(prior),catalog.source.device.binding)


def apply(summary,inputs,states,tables):
    """Root-local support overlay; retained wire hard masks are unchanged."""
    from . import public_belief
    if inputs.support.shape!=summary.effective.shape or inputs.active.shape!=summary.count.shape:
        raise ValueError('source-order feature support shape mismatch')
    selected=summary.effective&inputs.support
    active=inputs.active
    ok=j.all(inputs.source_binding==tables.binding)&~j.any(active&~j.any(selected!=0,axis=-1))
    effective=j.where(active[...,None],selected,summary.effective)
    import jax
    count=j.sum(jax.lax.population_count(effective),axis=-1).astype(j.int32)
    pool_count=j.sum(jax.lax.population_count(tables.pool[states.species]),axis=-1)
    uncertainty=j.where(active,count/j.maximum(pool_count,1),summary.uncertainty)
    return summary._replace(effective=effective,count=count,uncertainty=uncertainty),ok


def attach_root(root,inputs,*,owner):
    """Carry the admitted owning law to detached root/leaf device readouts."""
    from dataclasses import replace
    from . import device_public_worlds
    foe=1-owner
    support=inputs.support[:,owner]
    active=inputs.active[:,owner]
    carry=root.public
    visible=carry.visible_belief
    if visible is None:raise ValueError('source-bound visible belief required')
    previous=visible.visible_pin[:,foe];previous_active=visible.visible_pin_active[:,foe]
    pin=j.where(previous_active[...,None],previous&support,support)
    visible=visible._replace(visible_pin=visible.visible_pin.at[:,foe].set(pin),
        visible_pin_active=visible.visible_pin_active.at[:,foe].set(active|previous_active))
    padded=lambda x:j.pad(x,((0,0),(0,0),(0,64-x.shape[-1])))
    weights=j.zeros((1,2,6,64),j.float32).at[:,foe].set(padded(inputs.weights))
    prior=j.zeros_like(weights).at[:,foe].set(padded(inputs.prior))
    carry=carry._replace(visible_belief=visible,set_posterior_weights=weights,set_posterior_prior=prior)
    view=dict(root.view,belief_pin=np.asarray(pin),belief_pin_active=np.asarray(active|previous_active),
        set_posterior_weights=np.asarray(padded(inputs.weights)),set_posterior_prior=np.asarray(padded(inputs.prior)))
    return replace(root,public=carry,view=device_public_worlds._freeze(view))


# --------------------------------------------------------------------------- the shared set-posterior law (B2)


class LawInputs(NamedTuple):
    """The host fold's law state for one owning observation (set_posterior_law 2 or 3), on B2's public axes:
    support [B,2,6,2] uint32 source-order bits (the observer's axis, as Inputs), active [B,2,6] (a revealed species the
    fold holds), weights [B,6,W] float32 (the law's lanes as the host fold computed them), conflict [B,2,6] bool, reason
    [B,2,6] int32 (0 resolved, 2 a ladder fallback) and the source binding."""
    support: object
    active: object
    weights: object
    conflict: object
    reason: object
    source_binding: object


def compile_law_inputs(state_payload,catalog,state,*,owner,law,game_sha256=None):
    """Bind the host fold's rows (set_posterior_law_fold.HostFold.state) to B2's public encounter axis. The payload's law
    must be the catalog's, its rows must be exactly the observer's revealed source species and each row's variant ids
    must be the bound source's, in order."""
    from pokezero import set_posterior_law_fold as fold
    from pokezero.randbat import canonical_gen3_randbat_species_id
    if not isinstance(state_payload,dict) or state_payload.get('schema')!=fold.SCHEMA:raise ValueError('host fold law rows required')
    if state_payload.get('law')!=law or law not in (2,3):raise ValueError('host fold law differs from the catalog set_posterior_law')
    if game_sha256 is not None and state_payload.get('game_sha256')!=game_sha256:raise ValueError('host fold rows bind another game prefix')
    species=np.asarray(state.beliefs.species)
    if species.shape!=(1,2,6) or owner not in (0,1):raise ValueError('one owning law root required')
    width=catalog.source.device.variant_valid.shape[-1]
    support=np.zeros((1,2,6,2),np.uint32);active=np.zeros((1,2,6),bool)
    weights=np.zeros((1,6,width),np.float32);conflict=np.zeros((1,2,6),bool);reason=np.zeros((1,2,6),np.int32)
    rows=state_payload['rows'];seen=set()
    for slot,sid in enumerate(species[0,owner]):
        if not sid:continue
        name=canonical_gen3_randbat_species_id(catalog.source.species_names[sid])
        row=rows.get(name)
        if row is None:raise ValueError('host fold rows miss a revealed source species')
        variants=catalog.source.variants[sid]
        if list(row['variant_ids'])!=[v.variant_id for v in variants]:raise ValueError('host fold variant order differs from the bound source')
        seen.add(name);active[0,owner,slot]=True
        for i,alive in enumerate(row['support']):
            if alive:support[0,owner,slot,i//32]|=np.uint32(1<<(i%32))
        lanes=np.asarray(row['weights'],np.float64)
        if lanes.shape!=(len(variants),) or np.any(lanes.astype(np.float32).astype(np.float64)!=lanes):
            raise ValueError('host fold weights are source-order float32 lanes')
        weights[0,slot,:len(variants)]=lanes
        conflict[0,owner,slot]=bool(row['conflict']);reason[0,owner,slot]=int(row['reason'])
    if seen!=set(rows):raise ValueError('host fold rows contain foreign public species')
    return LawInputs(j.asarray(support),j.asarray(active),j.asarray(weights),j.asarray(conflict),j.asarray(reason),
        catalog.source.device.binding)


def apply_law(summary,inputs,states,tables):
    """The law's support REPLACES the summary's effective set on the fold's slots (law 3's hard facts add H5 / H3b and
    its ladder can fall back to the pool, so it is not an intersection): count, uncertainty (1 on a ladder fallback, as
    for today's inconsistent reveals), reason and the conflict bit follow it."""
    import jax
    from . import encoder_numeric as en
    from . import public_belief
    if inputs.support.shape!=summary.effective.shape or inputs.active.shape!=summary.count.shape:
        raise ValueError('source-order law support shape mismatch')
    active=inputs.active
    pool=tables.pool[states.species]
    ok=j.all(inputs.source_binding==tables.binding)
    ok&=~j.any(active&~j.any(inputs.support!=0,axis=-1))
    ok&=~j.any(active[...,None]&((inputs.support&~pool)!=0))
    ok&=~j.any(active&(inputs.reason!=public_belief.RESOLVED)&(inputs.reason!=public_belief.INCONSISTENT_REVEALS))
    effective=j.where(active[...,None],inputs.support,summary.effective)
    count=j.sum(jax.lax.population_count(effective),axis=-1).astype(j.int32)
    total=j.sum(jax.lax.population_count(pool),axis=-1)
    fallback=inputs.reason==public_belief.INCONSISTENT_REVEALS
    uncertainty=j.where(active,j.where(fallback,1,en.ratio(count,total,limit=64)).astype(j.float32),summary.uncertainty)
    reason=j.where(active,inputs.reason,summary.reason).astype(summary.reason.dtype)
    conflict=j.where(active,inputs.conflict,summary.pin_conflict)
    return summary._replace(effective=effective,count=count,uncertainty=uncertainty,reason=reason,pin_conflict=conflict),ok
