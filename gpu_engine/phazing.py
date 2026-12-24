"""Direct Gen 3 Roar/Whirlwind subset; not full move/event qualification."""
from typing import NamedTuple

import jax
import jax.numpy as jnp

from . import entry
from . import action_history as history
from . import party_order
from .state import ROOTED


class PhazingTable(NamedTuple):
    move: jax.Array
    roar: jax.Array
    soundproof: jax.Array
    suction_cups: jax.Array
    # Gen 3 batch W01 (appended, default None): the move's pinned flags.sound from the metadata rows.
    sound: jax.Array | None = None


def from_metadata(metadata):
    moves=metadata["vocabulary"]["moves"];abilities=metadata["vocabulary"]["abilities"]
    rows=metadata.get("moves")
    if rows is not None and len(rows)!=len(moves):
        raise ValueError("move metadata/vocabulary mismatch")
    sound=jnp.asarray([bool(row and row.get("flags",{}).get("sound")) for row in rows]) if rows is not None else None
    return PhazingTable(jnp.asarray([x in {"roar","whirlwind"} for x in moves]),
        jnp.asarray([x=="roar" for x in moves]),jnp.asarray([x=="soundproof" for x in abilities]),
        jnp.asarray([x=="suctioncups" for x in abilities]),sound)


def choose_bench(hp,active,roll):
    """One uniform [0,60) roll selects uniformly among 1..5 living benches.

    60 is divisible by every possible bench count. No biased modulo of a
    percentile roll, rejection loop or data-dependent host branch is needed.
    """
    candidates=(hp>0) & (jnp.arange(6)[None,:]!=active[:,None])
    count=jnp.sum(candidates,axis=1,dtype=jnp.int32)
    rank=jnp.cumsum(candidates,axis=1)-1
    chosen=jnp.argmax(candidates & (rank==(roll % jnp.maximum(1,count))[:,None]),axis=1)
    return chosen.astype(jnp.int32),count>0


def soundproof_blocks(table,move,ability):
    """[B] Soundproof's onTryHit blocks a flags.sound move (data/mods/gen7/abilities.ts:98-106, the Gen 3 view): Roar's
    flags.sound (data/mods/gen4/moves.ts:1166-1169), none on Whirlwind. W01 reads the pinned flag; the roar name term is
    kept so authored tables whose rows omit flags (tests/test_gpu_engine_phazing.py:25-26) keep their pinned result.
    drag blocks these lanes, and transition.py reveals the holder's ability on them (W01 amended)."""
    sound=table.roar[move] if table.sound is None else (table.sound[move] | table.roar[move])
    return sound & table.soundproof[ability]


def drag(state,side,move,roll,table,entry_table,*,eligible,_public_trace=None,_whirlwind_pending=None):
    """Install a random living bench, clear outgoing state, then run entry.

    The caller cancels the displaced actor's queued action. Hazard KO is
    returned separately because Gen 3 cancels all remaining moves after a KO.
    """
    rows=jnp.arange(state.hp.shape[0]);old=state.active[rows,side]
    target,exists=choose_bench(state.hp[rows,side],old,roll)
    ability=state.ability[rows,side,old]
    blocked=table.suction_cups[ability] | soundproof_blocks(table,move,ability)
    blocked |= (state.volatile[rows,side,old] & jnp.uint32(ROOTED))!=0
    changed=eligible & table.move[move] & exists & ~blocked & (state.hp[rows,side,old]>0)
    state=entry.depart(state,side,entry_table,eligible=changed)
    # W17 (gate G1): the drag installs `target`, so it swaps party positions with the member it displaces. The selection
    # law above is unchanged (physical-order ranks).
    state=party_order.install_side(state,side,target,eligible=changed)
    state=state._replace(active=state.active.at[rows,side].set(jnp.where(changed,target,old)),
        active_turns=state.active_turns.at[rows,side].set(jnp.where(changed,0,state.active_turns[rows,side])),
        trapped=state.trapped.at[rows,side].set(state.trapped[rows,side] & ~changed),
        baton_pass=state.baton_pass.at[rows,side].set(state.baton_pass[rows,side] & ~changed))
    state=history.record_switch(state,side,target,eligible=changed)
    if _public_trace is not None:
        from . import engine_whirlwind_callbacks as callbacks
        _public_trace,_whirlwind_record=callbacks.install(_public_trace,_whirlwind_pending,state,changed)
    knocked_out=jnp.zeros_like(changed)
    if entry_table is not None:
        if _public_trace is not None:
            state,knocked_out,_public_trace=entry.enter(state,side,entry_table,eligible=changed,_weather_trace=_public_trace)
        else:
            state,knocked_out=entry.enter(state,side,entry_table,eligible=changed)
    else:
        state=entry.switch_in_status(state,side,eligible=changed)
    if _public_trace is not None:
        _public_trace=callbacks.finish(_public_trace,_whirlwind_record,state)
        return state,changed,knocked_out,_public_trace
    return state,changed,knocked_out
