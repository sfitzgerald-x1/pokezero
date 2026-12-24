"""Gen 3 Attract and Cute Charm (Showdown 24c80eef data/moves.ts attract; data/abilities.ts cutecharm).

The relation records its source (state.attract_source, an opposing party index) when it starts. It ends only where the
simulator ends it: the holder's own departure or faint (clearVolatile), Oblivious and Mental Herb at an Update, and the
condition's own onUpdate once its source is no longer active (data/moves.ts attract condition). The source leaving does
not end it by itself: the next Update that actually runs does, and a Spikes KO of the entrant inside switchIn runs none
before the replacement request or the battle's end (sim/battle-actions.ts:195-214; sim/battle.ts:2909-2911,2981-2990).
Baton Pass never copies ATTRACT (noCopy).
"""
from typing import NamedTuple

import jax
import jax.numpy as jnp

from . import item_transfer
from .state import ATTRACT


class InfatuationTable(NamedTuple):
    attract: jax.Array
    cute_charm: jax.Array
    oblivious: jax.Array
    mental_herb: jax.Array


def from_metadata(metadata):
    vocab = metadata['vocabulary']
    flags = lambda kind, name: jnp.asarray([value == name for value in vocab[kind]])
    return InfatuationTable(flags('moves', 'attract'), flags('abilities', 'cutecharm'),
        flags('abilities', 'oblivious'), flags('items', 'mentalherb'))


def apply(state, target, table, *, eligible):
    """addVolatile: living recipient, absent volatile, immunity, opposite M/F.

    The caller owns the hit/chance gate. The source may already have zero HP:
    DamagingHit precedes faintMessages, so that activation still reveals its
    ability before Update removes the relation.
    """
    rows = jnp.arange(state.hp.shape[0]); source = 1-target
    own, foe = state.active[rows, target], state.active[rows, source]
    old = state.volatile[rows, target, own]
    gender, other = state.gender[rows, target, own], state.gender[rows, source, foe]
    opposite = ((gender == 1) & (other == 2)) | ((gender == 2) & (other == 1))
    applied = (jnp.asarray(eligible) & (state.hp[rows, target, own] > 0)
        & ((old & jnp.uint32(ATTRACT)) == 0) & opposite
        & ~table.oblivious[state.ability[rows, target, own]])
    # The source is recorded with the bit; a repeated or failed application keeps the original relation.
    return state._replace(volatile=state.volatile.at[rows, target, own].set(
        jnp.where(applied, old | jnp.uint32(ATTRACT), old)),
        attract_source=state.attract_source.at[rows, target, own].set(
            jnp.where(applied, foe, state.attract_source[rows, target, own]))), applied


def clear_holder(state, side, *, eligible):
    """The holder's clearVolatile (switch-out, drag-out, Baton Pass departure): the relation and its source end together."""
    rows = jnp.arange(state.hp.shape[0]); own = state.active[rows, side]
    gate = jnp.broadcast_to(jnp.asarray(eligible), rows.shape)
    return state._replace(
        volatile=state.volatile.at[rows, side, own].set(jnp.where(gate,
            state.volatile[rows, side, own] & ~jnp.uint32(ATTRACT), state.volatile[rows, side, own])),
        attract_source=state.attract_source.at[rows, side, own].set(jnp.where(gate, -1,
            state.attract_source[rows, side, own])))


def clear_fainted(state, *, eligible):
    # A fainted holder's clearVolatile ends its relation. A survivor whose source just fainted keeps it: Gen 3's
    # replacement request (and the terminal return) precede the next Update, which ends it once the source is inactive.
    clear = (jnp.asarray(eligible)[:, None, None] & (state.hp <= 0)
        & ((state.volatile & jnp.uint32(ATTRACT)) != 0))
    return state._replace(volatile=jnp.where(clear, state.volatile & ~jnp.uint32(ATTRACT), state.volatile),
        attract_source=jnp.where(clear, -1, state.attract_source))


def source_inactive(state, side):
    """[B] `side`'s active holds a relation whose recorded source is not the opposing active (sim/pokemon.ts isActive:
    a zero-HP source awaiting faint processing is still active; the engine keeps a fainted active installed until its
    replacement, and no Update runs between that faint and the replacement in Gen 3)."""
    rows = jnp.arange(state.hp.shape[0]); own = state.active[rows, side]
    held = (state.volatile[rows, side, own] & jnp.uint32(ATTRACT)) != 0
    source = state.attract_source[rows, side, own]
    # A relation without a recorded source is never tested here: the step does not rebind or guess one. Saved and
    # reconstructed roots bind the source (or refuse) before they reach a step.
    return held & (source >= 0) & (source != state.active[rows, 1 - side])


def update(state, table, *, eligible, source_update=None, _device_public=None):
    """One Gen 3 Update on each active holder, in the simulator's handler order: the attract condition's own onUpdate
    (a Condition) ends the relation when its recorded source is not active; then Oblivious (an Ability), then Mental
    Herb (an Item) cure what is left. Never Lum.

    `eligible` marks the rows where this Update ran. `source_update` (default `eligible`) marks where the condition's
    source test runs; a caller passes a narrower mask only where an engine-side Update stands for a simulator Update
    that has not run yet (a replacement step's start)."""
    from . import engine_device_public_hooks as public
    rows = jnp.arange(state.hp.shape[0])
    source_update = eligible if source_update is None else source_update
    for side in range(2):
        own = state.active[rows, side]
        departed = (jnp.asarray(source_update) & (state.hp[rows, side, own] > 0) & source_inactive(state, side))
        old = state.volatile[rows, side, own]
        state = state._replace(volatile=state.volatile.at[rows, side, own].set(
            jnp.where(departed, old & ~jnp.uint32(ATTRACT), old)),
            attract_source=state.attract_source.at[rows, side, own].set(
                jnp.where(departed, -1, state.attract_source[rows, side, own])))
        old = state.volatile[rows, side, own]
        held = state.item[rows, side, own]
        active = (jnp.asarray(eligible) & (state.hp[rows, side, own] > 0)
            & ((old & jnp.uint32(ATTRACT)) != 0))
        ability_cure = active & table.oblivious[state.ability[rows, side, own]]
        # Ability Update runs before the item's Update; don't consume a herb
        # when Oblivious has already removed the volatile.
        herb = active & ~ability_cure & table.mental_herb[held]
        before = state
        state = state._replace(
            volatile=state.volatile.at[rows, side, own].set(jnp.where(
                ability_cure | herb, old & ~jnp.uint32(ATTRACT), old)),
            attract_source=state.attract_source.at[rows, side, own].set(jnp.where(
                ability_cure | herb, -1, state.attract_source[rows, side, own])),
            item=state.item.at[rows, side, own].set(jnp.where(herb, 0, held)),
            # Gen 3 batch W24 (WIRE-RULINGS M10.R3; reviewer ruling: the shared write, every caller): Mental Herb's useItem
            # (data/mods/gen4/items.ts:313-317; sim/pokemon.ts:1864-1865) sets lastItem in this same transition.
            last_item=item_transfer.record_at(state.last_item, side, held, consumed=herb))
        if _device_public is not None:
            public.reveal_ability(_device_public, state, side, ability_cure)
            public.item_changes(_device_public, before, state, herb)
    return state
