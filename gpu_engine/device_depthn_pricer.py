"""Depth-N selective search prices: D3's turn 1 at full width, then top-k plies under every expanded node.

Programs (compile is flat in depth and, past turn 1, independent of capacity):
- P1 is the depth-2 kernel's turn-1 stage (`device_depth2_pricer.make_turn1_stage`):
  D3's grid and chance, keeping the 81 children's states and trackers, both
  seats' request flags, encoder masks and priors. `t1_value` and the learner's
  child prior are D3's bits. Its shape key is D3's: (capacity, actor rows).
- P_expand(B, K) steps one block of B nodes x K = k_own*k_opp pairs under each
  node's own draw (`executor.sample(node)`), observes both seats at the new
  nodes and runs both prior forwards (learner params on the learner's view,
  opponent params on the opponent's) plus the learner value from the same
  [B*K] geometry. It writes status, value, error, request flags, encoder
  masks, logits and the new states and trackers. Terminal, error and codes 1-6
  follow depth 2 at every ply; a terminal or errored node is never expanded.
- P_leaf(B, K) steps, observes the learner and runs the value forward.
  Both block programs are jitted once per (B, K) and reused across plies,
  capacities and depths; B = block_lanes // K sizes blocks in lanes.
- P_leaf wide (leaf_layout='wide'; make_wide_leaf_program) replaces P_leaf at
  the leaf ply: a call is ONE iteration over blocks_per_call*B*K lanes
  holding only enumerated (node, own slot, opp slot) lanes (pack_wide_leaf),
  with each node's gather, views and one draw as above, the step, masks and
  observe once over every lane, and the forward in blocks_per_call chunks of
  exactly B*K rows. place_wide_leaf writes P_leaf's dense positions (dropped
  lanes stay zero), so placement and digest are P_leaf's by construction
  (per-lane programs, the same inputs per lane), and so are leaf status and
  error except the forward-usability code (error 4 and the status 3 it sets:
  the forward's valid flag, finite outputs and |v| <= 1 on the lane's own
  row). That code and leaf_value equal P_leaf's only while the forward is
  row-position invariant (a lane sits at another row of its 2,187-row
  chunk): that held on the GPU frame gate under the pinned stack and
  autotune cache, NOT on CPU (1 of 429,928 leaf values over 7 CPU-gated roots
  differed, in a root of 102,577 leaves, its digest equal). Re-gate
  (scripts/depthn_wide_leaf_frame_gate.py) after any jax/XLA, cuBLAS or
  autotune-cache change.
Selection is an input to the block programs: per node, each seat's slot ->
action map ([k], -1 padded; a waiting seat [0, -1, ...] with engine action
-1). `prior` ranks each seat's encoder-legal actions by its own logits (the
depth-2 rule, `ranked`); `searched` takes the maps from `selection_maps`
(`searched_maps` builds them from a full-width depth-2 frame).
The host loop over plies 2..N packs the previous ply's expanded nodes into
blocks grouped by actor pair and into calls of `blocks_per_call` blocks; a
call is one jitted gather from the old pool, one block program and one
in-place (donated) slice write into the next pool, preallocated at the call
granularity, so only two plies' pools are ever alive and node fields reach
the host once per ply. The gather and write programs are keyed by the pool's
row count, but they are a bare XLA gather and dynamic-update-slice, so a new
capacity or ply recompiles nothing expensive. Padding (roots, worlds, lanes,
dead slots, block and call slots) is computed but never enumerated.

The evaluator is the forward= seam (default: the V2 head in bf16). Every program
key carries the evaluator's identity (champion_evaluator.program_suffix: nothing
for the V2 default, so its keys are byte-identical to before), so a program table
shared between pricers (the latency tool's) never hands one evaluator's compiled
program to another; digests hash the evaluator's digest view (its own slice of
the inputs; unchanged for the default).

Pre-built worlds (`price(..., worlds=PrebuiltWorlds)`): instead of materializing
D3's two worlds per request, price one given (World, World) pair per request,
e.g. Codex's Phase D protocol constructor worlds (gpu_engine.constructor_worlds
builds them, W = 2K worlds of a root as K requests). `materializer` is then the
pricer side's WorldBinding (source, engine metadata, encoder), which must equal
the binding the worlds were built under; recipe is used for the lane order only
and the quarter selection is not applied (plans must be selected). A world
without a state is pre -1 (`physical-materialization:<refusals>`), as a D3
materialization refusal. Every program key of such a call gains
(('worlds', source tag, carry signature),): the tag names the world source and
the signature hashes the (state, public) pytree structure and leaf shapes and
dtypes, which every constructed world of the frame must share. So a table never
hands a D3 program to pre-built worlds or one carry structure's program to
another. Without `worlds` nothing changes: same keys, programs and frames.

Opponent prior below the root (`price(..., opponent_prior=...)`; the live search's reply_scope 'tree'): a callable
(states, publics, owners) -> (logits [C, 9] float32, usable [C] bool, view_error [C] bool) of `opponent_prior.chunk` = C
gathered node rows, the reply model's policy on the opponent seat's view of each node (depthn_reply_prior.ReplyPrior.tree,
its own views and archive). Before each ply's selection (after P1, and after each expand ply), every expanded node whose
opponent is requested is gathered from the level's pool in calls of C rows (padded with the call's first row) and its
`opp_logits` (at ply 1 the frame's t1_peer_logits) become the reply model's, so the top-k selection of the next ply and the
backup's weighting of the opponent's slots both read the one configured opponent model. A node the reply model cannot price
follows the block programs' rule with their codes: a reply view error is PEER_VIEW_ERROR, an unusable prior (a non-finite
logit or an invalid forward) PEER_PRIOR_REFUSED, status 3 and zero opponent logits (the root refuses through the backups as
for the evaluator's own codes 5/6). No block program changes; the gather is the pricer's keyed gather of C rows and the reply
program is the reply model's own (keyed by its identity). timing['tree_prior'] records nodes, calls and rows per ply.
Without it (the default) nothing changes: same keys, programs and frames.
"""
from dataclasses import dataclass,replace
import hashlib
import math
import time

import jax
import jax.numpy as j
import numpy as np

from pokezero import v5_gumbel as original
from . import device_public_teacher as serial,device_public_teacher_batch as batch,device_public_world_state as mapping
from . import champion_evaluator as evaluators,device_depth2_pricer as depth2,depth2_backups,depth2_digest as digests

LANES=depth2.LANES;UNAVAILABLE=depth2.UNAVAILABLE;INPUT_KEYS=depth2.INPUT_KEYS
PEER_VIEW_ERROR=depth2.PEER_VIEW_ERROR;PEER_PRIOR_REFUSED=depth2.PEER_PRIOR_REFUSED
PRE_REASONS=depth2.PRE_REASONS;ERROR_REASONS=depth2.ERROR_REASONS
SELECTIONS=('prior','searched')
LEAF_LAYOUTS=('blocks','wide')   # the leaf ply's program: blocks (make_block_program, the default) or wide (make_wide_leaf_program)
T1_FIELDS=('pre','root_peer_requested','root_peer_legal','root_peer_logits','t1_status','t1_value','t1_error',
    't1_own_requested','t1_own_legal','t1_own_logits','t1_peer_requested','t1_peer_legal','t1_peer_logits')
NODE_FIELDS=('status','value','error','own_requested','opp_requested','own_legal','opp_legal','own_logits','opp_logits')


@dataclass(frozen=True)
class PlyNodes:
    """One intermediate ply p (2 <= p < N): dense node arrays [R,2,M_p(,...)], node id = parent*K_p + own_slot*k_opp,p + opp_slot.

    `parent`, `parent_own_slot` and `parent_opp_slot` are [M_p] (the dense
    layout makes them the same in every world; the parent of a ply-2 node is
    its turn-1 cell a1*9+r1). `status`: 0 not enumerated, 1 terminal, 2
    expanded, 3 error; `value` exact if terminal else the learner's head
    value; `*_actions` are the selection maps for ply p+1.
    """
    ply:int
    parent:object
    parent_own_slot:object
    parent_opp_slot:object
    status:object
    value:object
    error:object
    own_requested:object
    opp_requested:object
    own_legal:object
    opp_legal:object
    own_logits:object
    opp_logits:object
    own_actions:object
    opp_actions:object
    digest_own:object=None
    digest_opp:object=None


@dataclass(frozen=True)
class DepthNFrame:
    """The dense surface, leading axes [root, world]. Ply 1 keeps the depth-2 `t1_*` fields (action-indexed [R,2,9,9]) plus its
    ply-2 maps; `nodes[p-2]` is ply p for 2 <= p < N; leaves are [R,2,M_{N-1},k_own_N,k_opp_N] (status 1 terminal, 4 head, 3 error)."""
    depth:int
    k_own:tuple
    k_opp:tuple
    pre:object
    root_peer_requested:object
    root_peer_legal:object
    root_peer_logits:object
    t1_status:object
    t1_value:object
    t1_error:object
    t1_own_requested:object
    t1_own_legal:object
    t1_own_logits:object
    t1_peer_requested:object
    t1_peer_legal:object
    t1_peer_logits:object
    t1_own_actions:object
    t1_opp_actions:object
    nodes:tuple
    leaf_status:object
    leaf_value:object
    leaf_error:object
    world_reports:tuple
    timing:dict
    t1_digest_own:object=None
    t1_digest_peer:object=None
    leaf_digest:object=None


@dataclass(frozen=True)
class WorldBinding:
    """What pre-built worlds were built under, and what a pricer prices under; the worlds= seam requires equality of every field.

    The public source (`source_hash`, `source_rows_sha256` and `source_binding_sha256`, device_public_worlds.Source's
    binding over the source and the engine's five namespaces), `metadata_sha256` (sha256 of the canonical JSON of the
    engine metadata the states were mapped with and the executor's tables were compiled from) and `encoder` (the
    encoder catalog: checkpoint sha256, category vocabulary sha256 and size, feature masks, catalog source hash).
    constructor_worlds.binding builds one from (Source, metadata, catalog)."""
    source_hash:str
    source_rows_sha256:str
    source_binding_sha256:str
    metadata_sha256:str
    encoder:tuple


@dataclass(frozen=True)
class PrebuiltWorlds:
    """The worlds= input: `pairs[i]` is request i's two device_public_world_state.World (a world without a state is a
    refusal with named `refusals`), `source` the world-source tag every program key of the call carries, `binding` the
    WorldBinding they were built under."""
    source:str
    binding:WorldBinding
    pairs:tuple


def carry_signature(pairs):
    """sha256[:16] of the (state, public) pytree structure and leaf shapes and dtypes that every constructed world in
    `pairs` shares (None when no world has a state); ValueError when two differ: a frame holds one world source."""
    seen=None
    for pair in pairs:
        for world in pair:
            if world.state is None:continue
            leaves,tree=jax.tree.flatten((world.state,world.public))
            signature=(str(tree),tuple((tuple(np.shape(x)),str(x.dtype if hasattr(x,'dtype')else np.asarray(x).dtype))for x in leaves))
            if seen is None:seen=signature
            elif signature!=seen:raise ValueError('one world source per frame: pre-built worlds with different (state, public) structures')
    return None if seen is None else hashlib.sha256(repr(seen).encode()).hexdigest()[:16]


def validate_world_requests(requests,worlds,binding,recipe,params):
    """The worlds= checks: D3's request checks less the materializer and the quarter selection, plus the binding and the world
    pairs. Returns the frame's carry signature; raises ValueError."""
    if type(recipe)is not original.Recipe or type(worlds)is not PrebuiltWorlds or type(binding)is not WorldBinding:
        raise ValueError('pre-built worlds, the pricer-side WorldBinding and a random recipe required')
    if type(worlds.source)is not str or not worlds.source:raise ValueError('a world-source tag required')
    if type(worlds.binding)is not WorldBinding or worlds.binding!=binding:
        differ=[f for f in WorldBinding.__dataclass_fields__ if getattr(worlds.binding,f,None)!=getattr(binding,f)]
        raise ValueError('pre-built worlds were built under another binding than the pricer\'s: '+', '.join(differ))
    pairs=tuple(tuple(pair)for pair in worlds.pairs)
    if len(pairs)!=len(requests):raise ValueError('one pre-built world pair per request required')
    for request,pair in zip(requests,pairs):
        p=request.plans
        if len(pair)!=2 or any(type(w)is not mapping.World or(w.state is None)!=(w.public is None)or bool(w.refusals)!=(w.state is None)for w in pair):
            raise ValueError('two device_public_world_state.World per request, a world without a state naming its refusals')
        if pair[0].index==pair[1].index:raise ValueError('two distinct worlds per request: one world twice in a pair')
        if p.selected is not True:raise ValueError('selected plans required (the quarter selection is not applied)')
        if len(p.starts)!=2 or tuple(s.world for s in p.starts)!=tuple(w.index for w in pair):
            raise ValueError('plan starts must name the pair\'s worlds, in order')
        if p.source_hash!=binding.source_hash or p.source_rows_sha256!=binding.source_rows_sha256:
            raise ValueError('plan public source differs from the binding\'s')
        if p.root.source_binding_sha256!=binding.source_binding_sha256:raise ValueError('root source binding differs from the binding\'s')
        original._probabilities(tuple(request.root_logits),original._mask(request.root_legal))
        if not request.root_inputs or set(request.root_inputs)-set(INPUT_KEYS):
            raise ValueError('original encoder input keys required')
        if any(type(x)is not int or not 0<=x<len(params)for x in(request.learner_actor,request.opponent_actor)):
            raise ValueError('verified original actor index required')
        depth2.check_child_actor(request,params)
    return carry_signature(pairs)


def arrays(frame):
    """Every array of a frame as (name, array) pairs, plies included; for equality checks."""
    for name in DepthNFrame.__dataclass_fields__:
        value=getattr(frame,name)
        if name in('nodes','world_reports','timing','depth','k_own','k_opp')or value is None:continue
        yield name,value
    for p in frame.nodes:
        for name in PlyNodes.__dataclass_fields__:
            value=getattr(p,name)
            if name=='ply'or value is None:continue
            yield f'ply{p.ply}.{name}',value


def block_nodes(block_lanes,k_own,k_opp):
    """B for a lane budget: blocks are sized in lanes (B*K <= block_lanes), never below one node."""
    return max(1,block_lanes//(k_own*k_opp))


def _make_expand_joint(executor):
    """The depth-2 child joint with both seats' request flags: at plies past turn 1 the learner may be waiting too."""
    def single(state,public,own,peer,owner,requested,pair,chance):
        actions=j.full((1,2),-1,j.int32)
        chosen=executor.dispatch(own,state,owner,pair[:1])
        actions=actions.at[:,owner[0]].set(j.where(requested[owner[0]],chosen,-1))
        reply=executor.dispatch(peer,state,1-owner,pair[1:])
        actions=actions.at[:,1-owner[0]].set(j.where(requested[1-owner[0]],reply,-1))
        after=executor.advance(state,public,actions,chance)
        masks=executor.legal(after.step.state)
        view=executor.observe(after.step.state,after.trackers,owner,masks[:,owner[0]])
        foe=executor.observe(after.step.state,after.trackers,1-owner,masks[:,1-owner[0]])
        return (after.step.invalid_actions,after.step.state.done,after.step.state.winner,view.observation.error,view.inputs,
            after.step.state,after.trackers,masks,view.observation.legal_action_mask,foe.observation.legal_action_mask,foe.observation.error,foe.inputs)
    return jax.vmap(single,in_axes=(None,None,None,None,None,None,0,None))


def make_p1(executor,model,*,params,capacity,k1_own=9,k1_opp=9,digest=False,forward=None):
    """P1: the turn-1 stage's cell-indexed frame, each lane's cell id (81 when not enumerated) and the flat child pools."""
    turn1,forward=depth2.make_turn1_stage(executor,model,params=params,capacity=capacity,k1_own=k1_own,k1_opp=k1_opp,digest=digest,forward=forward)
    n=2*capacity
    def run(a):
        t=turn1(a);flat=lambda x:x.reshape((n*LANES,)+x.shape[2:])
        lane_cell=j.where(t['enumerated'],t['pairs'][...,0]*9+t['pairs'][...,1],LANES).astype(j.int32)
        return dict(t['frame'],lane_cell=lane_cell,states=jax.tree.map(flat,t['child_states']),publics=jax.tree.map(flat,t['child_publics']))
    return jax.jit(run)


def make_block_program(executor,*,params,forward,nodes,blocks,k_own,k_opp,leaf,digest=False):
    """P_expand(B, G, K) (leaf=False) or P_leaf(B, G, K) (leaf=True): G blocks of B nodes in one device call.

    Inputs are one call's gathered batch, [G*B,...]: the nodes' states and
    trackers, `owner`, `requested` [G*B,2] (seat-indexed), both maps [G*B,k],
    `live` [G*B] (a real node, not block or call padding) and the actor
    indices per block [G,2] into the bound bank. Blocks run under jax.lax.map,
    so one block's states, views and leaves are live at a time, and a block
    without a live node is skipped. A dead map slot steps slot 0's action and
    is never enumerated. Outputs are flattened [G*B*K(,...)] in (block, node,
    own slot, opponent slot) order; at the leaf ply status/value/error (and
    the digest) only. The shape key is (B, G, K): nothing here depends on the
    pool, the capacity or the ply. Digests hash the forward's digest view
    (champion_evaluator.digest_view; the inputs unchanged for the default).
    """
    b=nodes;g=blocks;K=k_own*k_opp;seen=depth2._seen(forward)
    joint=(depth2._make_leaf_joint if leaf else _make_expand_joint)(executor);views=depth2._make_views(executor)
    stacked=params[0]if len(params)==1 else jax.tree.map(lambda *xs:j.stack(xs),*params)
    actor_params=lambda actor:params[0]if len(params)==1 else jax.tree.map(lambda x:x[actor],stacked)
    def head(actor,inputs):
        prediction=forward(actor_params(actor),jax.tree.map(lambda x:x.reshape((b*K,)+x.shape[3:]),inputs))
        lg=prediction.policy_logits.reshape(b,K,9).astype(j.float32);v=prediction.value.reshape(b,K).astype(j.float32);ok=prediction.valid.reshape(b,K)
        return lg,v,ok&j.all(j.isfinite(lg),axis=-1)&j.isfinite(v)&(j.abs(v)<=1)
    keep=lambda mask,x:j.where(mask.reshape(mask.shape+(1,)*(x.ndim-2)),x,j.zeros((),x.dtype))
    def block(args):
        states,publics,owner,requested,own_map,opp_map,live,learner_actor,opp_actor=args
        def compute():
            own_act=j.where(own_map>=0,own_map,own_map[:,:1]);opp_act=j.where(opp_map>=0,opp_map,opp_map[:,:1])
            pair=j.stack((j.broadcast_to(own_act[:,:,None],(b,k_own,k_opp)),j.broadcast_to(opp_act[:,None,:],(b,k_own,k_opp))),axis=-1).reshape(b,K,2)
            # Re-observing the node gives the dispatch views its own expansion saw, without holding them in the pool.
            bo,bpe,_,_=jax.vmap(views)(states,publics,owner)
            chance=jax.vmap(executor.sample)(states)
            out=jax.vmap(joint)(states,publics,bo,bpe,owner[:,None],requested,pair,chance)
            invalid,done,winner,error=(x[:,:,0]for x in out[:4]);inputs=out[4]
            lg,v,usable=head(learner_actor,inputs)
            terminal_ok=(winner>=0)&(winner<=2)
            err=j.where(invalid,1,j.where(done&~terminal_ok,2,j.where(~done&(error!=0),3,j.where(~done&~usable,4,0))))
            terminal=j.where(winner==2,0.,j.where(winner==owner[:,None],1.,-1.))
            enumerated=(live[:,None,None]&(own_map>=0)[:,:,None]&(opp_map>=0)[:,None,:]).reshape(b,K)
            # Invariant: each lane's value (v = head(learner_actor, inputs)) and its digest (the leaf digest, or digest_own below) are
            # computed from the SAME `inputs` and leave through this one result dict, so they share one placement. The depth-N gate's
            # GUARD_DEPTHN_RULE relies on it (an exact digest certifies where the value sits): never produce or place them separately.
            if leaf:
                result=dict(status=j.where(~enumerated,0,j.where(err!=0,3,j.where(done,1,4))).astype(j.int8),
                    value=j.where(enumerated&(err==0),j.where(done,terminal,v),0.).astype(j.float32),error=j.where(enumerated,err,0).astype(j.int8))
                if digest:result['digest']=keep(enumerated,digests.batched(seen(inputs),axes=2))
                return result
            new_states,new_publics,masks,own_legal,opp_legal,opp_error,opp_inputs=out[5:]
            values=j.where(done,terminal,v)
            priced=err==0;viewed=priced&~done
            # As at turn 1: request flags from the engine mask, legal masks from each seat's encoder view, the opponent's
            # view held to the root's rule with codes 5/6 so the learner's value and prior survive under them.
            masks=masks[:,:,0];seat=owner[:,None,None,None]
            own_req=j.any(j.take_along_axis(masks,seat,axis=2)[:,:,0],axis=-1);opp_req=j.any(j.take_along_axis(masks,1-seat,axis=2)[:,:,0],axis=-1)
            own_legal=own_legal[:,:,0];opp_legal=opp_legal[:,:,0];opp_error=opp_error[:,:,0]
            plg,_,pusable=head(opp_actor,opp_inputs)
            err=j.where(viewed&opp_req&(opp_error!=0),PEER_VIEW_ERROR,err)
            err=j.where(viewed&(err==0)&opp_req&~pusable,PEER_PRIOR_REFUSED,err)
            priced&=enumerated;viewed&=enumerated
            status=j.where(~enumerated,0,j.where(err!=0,3,j.where(done,1,2))).astype(j.int8);expanded=status==2
            result=dict(status=status,value=j.where(priced,values,0.).astype(j.float32),error=j.where(enumerated,err,0).astype(j.int8),
                own_requested=keep(viewed,own_req),opp_requested=keep(viewed,opp_req),own_legal=keep(viewed,own_legal),opp_legal=keep(viewed,opp_legal),
                own_logits=keep(viewed,j.where(own_req[...,None],lg,0.)),opp_logits=keep(expanded,j.where(opp_req[...,None],plg,0.)),
                states=new_states,publics=new_publics)
            if digest:result.update(digest_own=keep(enumerated,digests.batched(seen(inputs),axes=2)),digest_opp=keep(enumerated,digests.batched(seen(opp_inputs),axes=2)))
            return result
        def empty():
            z=lambda shape,dtype:j.zeros((b,K)+shape,dtype)
            result=dict(status=z((),j.int8),value=z((),j.float32),error=z((),j.int8))
            if leaf:
                if digest:result['digest']=z((2,),j.uint32)
                return result
            result.update(own_requested=z((),bool),opp_requested=z((),bool),own_legal=z((9,),bool),opp_legal=z((9,),bool),own_logits=z((9,),j.float32),opp_logits=z((9,),j.float32),
                states=jax.tree.map(lambda x:z(x.shape[1:],x.dtype),states),publics=jax.tree.map(lambda x:z(x.shape[1:],x.dtype),publics))
            if digest:result.update(digest_own=z((2,),j.uint32),digest_opp=z((2,),j.uint32))
            return result
        return jax.lax.cond(j.any(live),compute,empty)
    def run(states,publics,owner,requested,own_map,opp_map,live,actors):
        per=lambda x:x.reshape((g,b)+x.shape[1:])
        out=jax.lax.map(block,(jax.tree.map(per,states),jax.tree.map(per,publics),per(owner),per(requested),per(own_map),per(opp_map),per(live),actors[:,0],actors[:,1]))
        return jax.tree.map(lambda x:x.reshape((g*b*K,)+x.shape[3:]),out)
    return jax.jit(run)


def make_wide_leaf_program(executor,*,params,forward,nodes,lanes,chunk,digest=False):
    """P_leaf wide (leaf_layout='wide'): one call is ONE iteration of `lanes` packed leaf lanes under `nodes` node slots.

    Inputs: the call's gathered node batch [nodes,...] (states and trackers, `owner`, `requested` [nodes,2] seat-indexed,
    both maps [nodes,k]), then per lane [lanes] its node slot, own and opponent slot and `lane_live` (a packed lane, not
    padding), and the learner actor per forward chunk [lanes // chunk]. Per node, as the blocks program: the dispatch views
    and ONE executor.sample draw. Per lane: the node's state, trackers, views and draw gathered by node slot, its
    (own, opp) action pair, then depth2._leaf_lane (the blocks program's own lane function, mapped over lanes instead of
    over a node's pairs). The engine step, masks and observe run once over all `lanes`; the forward runs in
    lanes // chunk chunks of exactly `chunk` rows under jax.lax.map (`chunk` is the blocks program's B*K, so the forward's
    shapes are its), each chunk skipped (zeros, never enumerated) when it holds no live lane. Status, value, error and
    the digest follow the blocks leaf rules lane for lane; outputs are [lanes(,...)] in lane order. The shape key is
    (nodes, lanes, chunk, k_own, k_opp): k enters through the maps' widths."""
    if any(type(x)is not int or x<=0 for x in(nodes,lanes,chunk))or lanes%chunk:
        raise ValueError('positive node and lane capacities, the lanes a whole number of forward chunks, required')
    C=lanes//chunk;seen=depth2._seen(forward)
    lane_joint=jax.vmap(depth2._leaf_lane(executor));views=depth2._make_views(executor)
    stacked=params[0]if len(params)==1 else jax.tree.map(lambda *xs:j.stack(xs),*params)
    actor_params=lambda actor:params[0]if len(params)==1 else jax.tree.map(lambda x:x[actor],stacked)
    def head(actor,inputs):
        prediction=forward(actor_params(actor),inputs)
        lg=prediction.policy_logits.reshape(chunk,9).astype(j.float32);v=prediction.value.reshape(chunk).astype(j.float32);ok=prediction.valid.reshape(chunk)
        return v,ok&j.all(j.isfinite(lg),axis=-1)&j.isfinite(v)&(j.abs(v)<=1)
    def forward_chunk(args):
        actor,inputs,live=args
        return jax.lax.cond(j.any(live),lambda:head(actor,inputs),lambda:(j.zeros((chunk,),j.float32),j.zeros((chunk,),bool)))
    def run(states,publics,owner,requested,own_map,opp_map,lane_node,lane_own,lane_opp,lane_live,chunk_actor):
        own_act=j.where(own_map>=0,own_map,own_map[:,:1]);opp_act=j.where(opp_map>=0,opp_map,opp_map[:,:1])
        # Per node: the views its own expansion saw (re-observed, as the blocks program) and its one chance draw.
        bo,bpe,_,_=jax.vmap(views)(states,publics,owner)
        chance=jax.vmap(executor.sample)(states)
        at=lambda x:x[lane_node]
        pair=j.stack((own_act[lane_node,lane_own],opp_act[lane_node,lane_opp]),axis=-1)
        lane_owner=owner[lane_node]
        out=lane_joint(jax.tree.map(at,states),jax.tree.map(at,publics),jax.tree.map(at,bo),jax.tree.map(at,bpe),lane_owner[:,None],
            requested[lane_node],pair,jax.tree.map(at,chance))
        invalid,done,winner,error=(x[:,0]for x in out[:4]);inputs=out[4]
        v,usable=jax.lax.map(forward_chunk,(chunk_actor,jax.tree.map(lambda x:x.reshape((C,chunk)+x.shape[2:]),inputs),lane_live.reshape(C,chunk)))
        v=v.reshape(lanes);usable=usable.reshape(lanes)
        terminal_ok=(winner>=0)&(winner<=2)
        err=j.where(invalid,1,j.where(done&~terminal_ok,2,j.where(~done&(error!=0),3,j.where(~done&~usable,4,0))))
        terminal=j.where(winner==2,0.,j.where(winner==lane_owner,1.,-1.))
        enumerated=lane_live&(own_map[lane_node,lane_own]>=0)&(opp_map[lane_node,lane_opp]>=0)
        # The blocks program's invariant, lane for lane: each lane's value (v, from head over this `inputs`' chunk) and its
        # digest are computed from the SAME `inputs` and leave through this one result dict (GUARD_DEPTHN_RULE).
        result=dict(status=j.where(~enumerated,0,j.where(err!=0,3,j.where(done,1,4))).astype(j.int8),
            value=j.where(enumerated&(err==0),j.where(done,terminal,v),0.).astype(j.float32),error=j.where(enumerated,err,0).astype(j.int8))
        if digest:result['digest']=j.where(enumerated[:,None],digests.batched(seen(inputs),axes=1),j.zeros((),j.uint32))
        return result
    return jax.jit(run)


@dataclass(frozen=True)
class WidePack:
    """A leaf ply packed for the wide program (pack_wide_leaf). Parents are indexed in the ply's parent order.

    `node_call`/`node_slot`/`node_lane` [P]: each parent's call, node slot and first lane (-1: a parent with no enumerated
    lane, not packed); `call_nodes` [calls,nodes] (parent per node slot, -1 padding); `lane_node`, `lane_own`,
    `lane_opp` [calls,lanes] (node slot, own and opponent slot; 0 on padding) and `lane_live` [calls,lanes];
    `chunk_group` [calls,lanes//chunk] (the group of the chunk's lanes, -1 for a chunk without one); `lane_parent`,
    `lane_slot_own`, `lane_slot_opp`, `lane_pos` [E]: every packed lane's parent, slots and flat position call*lanes+offset."""
    calls:int
    nodes:int
    lanes:int
    chunk:int
    node_call:object
    node_slot:object
    node_lane:object
    call_nodes:object
    lane_node:object
    lane_own:object
    lane_opp:object
    lane_live:object
    chunk_group:object
    lane_parent:object
    lane_slot_own:object
    lane_slot_opp:object
    lane_pos:object


def pack_wide_leaf(group,own_live,opp_live,*,nodes,lanes,chunk):
    """Pack only the enumerated (parent, own slot, opponent slot) lanes into calls of `lanes` lanes and `nodes` node slots.

    `group` [P] (the forward's actor per parent; equal groups contiguous), `own_live` [P,k_own] and `opp_live` [P,k_opp]
    (the live map slots). Parents are taken in order, greedily: a parent's lanes are contiguous, in (own slot, opponent
    slot) order, and never span calls; a call closes when the next parent's lanes or node slot do not fit; a group change
    starts a new forward chunk, so every chunk holds one group. A parent without an enumerated lane is not packed. Pure
    numpy; raises ValueError on bad capacities or non-contiguous groups."""
    group=np.asarray(group,np.int64);own_live=np.asarray(own_live,bool);opp_live=np.asarray(opp_live,bool)
    P=len(group);k_own,k_opp=own_live.shape[1],opp_live.shape[1];K=k_own*k_opp
    if any(type(x)is not int or x<=0 for x in(nodes,lanes,chunk))or lanes%chunk or chunk<K:
        raise ValueError('positive capacities, lanes a whole number of chunks and a chunk of at least K lanes required')
    if own_live.shape[0]!=P or opp_live.shape[0]!=P:raise ValueError('one map row per parent required')
    starts=np.flatnonzero(np.r_[True,group[1:]!=group[:-1]])if P else np.zeros(0,np.int64)
    if len(starts)!=len(np.unique(group)):raise ValueError('each group\'s parents must be contiguous')
    live=(own_live[:,:,None]&opp_live[:,None,:]).reshape(P,K);count=live.sum(1)
    node_call=np.full(P,-1,np.int64);node_slot=np.full(P,-1,np.int64);node_lane=np.full(P,-1,np.int64)
    packable=np.flatnonzero(count>0);cum=np.concatenate(([0],np.cumsum(count[packable])))
    call=-1;used_lanes=lanes;used_nodes=nodes;i=0;prev=None
    while i<len(packable):
        g=group[packable[i]]
        if g!=prev:
            used_lanes=-(-used_lanes//chunk)*chunk;prev=g   # a new group starts a new forward chunk
        run=i+int(np.searchsorted(group[packable[i:]]!=g,True))   # packable parents of this group from i (contiguous)
        e=min(run,i+nodes-used_nodes,int(np.searchsorted(cum,cum[i]+lanes-used_lanes,'right'))-1)
        if e<=i:call+=1;used_lanes=0;used_nodes=0;continue
        idx=packable[i:e];node_call[idx]=call;node_slot[idx]=used_nodes+np.arange(e-i);node_lane[idx]=used_lanes+cum[i:e]-cum[i]
        used_nodes+=e-i;used_lanes+=int(cum[e]-cum[i]);i=e
    calls=call+1;C=lanes//chunk
    pi,q=np.nonzero(live&(node_call>=0)[:,None])   # row-major: one parent's lanes contiguous, (own, opp) slot order
    # nonzero is parent-major. Each parent's first live lane is its count prefix;
    # gather it once rather than binary-searching the parent array for every lane.
    first=np.cumsum(count)-count
    rank=np.arange(len(pi))-first[pi]
    pos=node_call[pi]*lanes+node_lane[pi]+rank
    flat=lambda dtype:np.zeros(calls*lanes,dtype)
    lane_node=flat(np.int32);lane_own=flat(np.int32);lane_opp=flat(np.int32);lane_live=flat(bool)
    slot_own,slot_opp=q//k_opp,q%k_opp
    lane_node[pos]=node_slot[pi];lane_own[pos]=slot_own;lane_opp[pos]=slot_opp;lane_live[pos]=True
    call_nodes=np.full((calls,nodes),-1,np.int64);packed=np.flatnonzero(node_call>=0);call_nodes[node_call[packed],node_slot[packed]]=packed
    chunk_group=np.full(calls*C,-1,np.int64);chunk_group[pos//chunk]=group[pi]
    # Greedy calls and parent-major lanes make pos strictly increasing. Check
    # adjacent positions instead of sorting all lanes to detect overlaps.
    if np.any(pos[1:]<=pos[:-1])or not np.array_equal(chunk_group[pos//chunk],group[pi]):raise RuntimeError('wide leaf packing overlaps lanes or mixes groups in a chunk')
    shape=lambda x:x.reshape(calls,lanes)
    return WidePack(calls=calls,nodes=nodes,lanes=lanes,chunk=chunk,node_call=node_call,node_slot=node_slot,node_lane=node_lane,call_nodes=call_nodes,
        lane_node=shape(lane_node),lane_own=shape(lane_own),lane_opp=shape(lane_opp),lane_live=shape(lane_live),chunk_group=chunk_group.reshape(calls,C),
        lane_parent=pi.astype(np.int64,copy=False),lane_slot_own=slot_own.astype(np.int64,copy=False),lane_slot_opp=slot_opp.astype(np.int64,copy=False),lane_pos=pos)


def place_wide_leaf(pack,fields,pw,pid,n,M,k_own,k_opp,specs):
    """The dense leaf arrays [n,M,k_own,k_opp(,...)] from a wide ply's flat call outputs (`fields[name]` [calls*lanes(,...)]):
    each packed lane at (world, node, own slot, opponent slot) of its parent; every other position stays zero, as the
    blocks layout leaves non-enumerated lanes. `specs`: (name, trailing shape, dtype)."""
    out={name:np.zeros((n,M,k_own,k_opp)+shape,dtype)for name,shape,dtype in specs}
    if len(pack.lane_pos):
        # Share one dense destination index across the heterogeneous fields.
        # Only their trailing dimensions remain in the scatter, including digests.
        packed=np.flatnonzero(pack.node_call>=0)
        # Index an axis once per parent to retain NumPy's negative-index and
        # bounds behavior, and promote narrow integers before multiplying.
        w,node=np.arange(n,dtype=np.intp)[pw[packed]],np.arange(M,dtype=np.intp)[pid[packed]]
        parent_dest=np.zeros(len(pack.node_call),np.intp);parent_dest[packed]=(w*M+node)*k_own*k_opp
        dest=parent_dest[pack.lane_parent]+pack.lane_slot_own*k_opp+pack.lane_slot_opp
        for name,x in out.items():x.reshape((n*M*k_own*k_opp,)+x.shape[4:])[dest]=np.asarray(fields[name])[pack.lane_pos]
    return out


def make_gather():
    """One call's node batch from a pool by row: a plain XLA gather, keyed by the pool's row count (negligible compile)."""
    return jax.jit(lambda pool,rows:jax.tree.map(lambda x:x[rows],pool))


def make_write():
    """Write one call's flattened new nodes into the next pool at `offset`, in place: the pool buffer is donated, so the
    update is a dynamic-update-slice on the same memory (keyed by the pool's row count; negligible compile)."""
    def write(pool,states,publics,offset):
        update=lambda p,x:jax.lax.dynamic_update_slice_in_dim(p,x,offset,0)
        return jax.tree.map(update,pool[0],states),jax.tree.map(update,pool[1],publics)
    return jax.jit(write,donate_argnums=0)


def prior_maps(legal,logits,requested,k):
    """The `prior` selection: slot -> action maps [...,k] by `ranked` (logit descending, lower action on ties), -1 past the live slots."""
    chosen,live=depth2.ranked(legal,logits,k,requested)
    return j.where(live,chosen,-1).astype(j.int32)


def searched_widths(k_own,k_opp):
    """The fixed map widths `searched_maps` returns for (k_own, k_opp): the learner's k_own plus its prior top-1; the opponent's prior
    top-1 plus one refutation per kept learner move, or the k_opp+1 fill, whichever is wider. Configure the depth-N pricer's ply-2
    widths with these (widths up to 10 are allowed in `searched` mode; nine legal actions bound them at 9)."""
    if any(type(k)is not int or not 1<=k<=9 for k in(k_own,k_opp)):raise ValueError('searched widths are integers in1..9')
    return min(k_own+1,9),min(max(k_opp+1,k_own+2),9)


def _dedupe(items):
    seen=[]
    for x in items:
        if int(x)not in seen:seen.append(int(x))
    return seen


def searched_maps(frame,k_own,k_opp):
    """Iterative-deepening selection from a FULL-WIDTH depth-2 frame: the ply-2 maps (per turn-1 cell) for a `searched` run.

    Definitions, per expanded turn-1 cell (`t1_status == 2`): v(a2, r2) is the
    turn-2 leaf value; a leaf is VALID when its status is 1 or 4 and ERRORED
    when it is 3; pi_opp is the masked softmax of the opponent's child logits
    over every enumerated reply (the full legal set, as `depth2_backups`); a
    seat's prior top-1 is its highest child logit over its encoder-legal
    actions, lower action on ties. Each seat's set is built in this order; a
    slot's position in the returned map is its position in the final list.

    1. The learner's KEPT set (K_own). Every a2 with at least one valid leaf
       gets q(a2) = sum over its valid r2 of pi_opp(r2) v(a2, r2), divided by
       the sum of pi_opp over those same r2 (a softmax over the row's valid
       replies; a row whose leaves are all errored has no q and is not kept
       here). K_own = the k_own highest q (descending, lower action on ties),
       then the learner's prior top-1 appended if not already present. A
       waiting learner has K_own = [0].
    2. The opponent's set, computed over K_own from step 1 ONLY (errored rows
       added in step 3 contribute no refutation and no threat): first its prior
       top-1; then the REFUTATION of each move of K_own in K_own's order,
       argmin over that row's valid r2 of v(a2, r2) (lower reply on ties; a
       row with no valid leaf has none), repeats dropped at their later
       position; then, while the set has fewer than k_opp+1 entries, the fill:
       replies not yet present in ascending threat t(r2) = min over the a2 in
       K_own with a valid leaf at r2 of v(a2, r2) (lower reply on ties; a
       reply with no valid leaf under K_own has no t). If the top-1 and the
       refutations alone reach k_opp+1 there is no fill and all of them stay.
       A waiting opponent has the set [0]. Ranking replies by harm against the
       kept moves, never dropping a kept move's refutation, is what stops a
       maximin over the kept grid from being optimistic.
    3. Errored pairs. The errored (a2, r2) are sorted by (a2, r2); their rows,
       in first-occurrence order, are PREPENDED to the learner's list and their
       columns, in first-occurrence order over the sorted pairs, are PREPENDED
       to the opponent's list; a later duplicate of a prepended entry is
       dropped. Each list is then TRUNCATED to its fixed width, (w_own, w_opp)
       = `searched_widths(k_own, k_opp)`, by dropping entries from the END. So
       errored entries DO occupy slots: the widths reserve no room for them,
       and what they displace is the tail of steps 1-2 (the learner's prior
       top-1, then its lowest-q moves; the opponent's fill, then its last
       refutations, then its top-1). Errored rows beyond w_own, or columns
       beyond w_opp, are cut too; the lexicographically first errored pair is
       always reachable (its row and column lead both lists), so depth 3
       re-steps the same state, pair and chance, re-hits the error and the
       root refuses under D's rule, as depth 2 did. Such a root is flagged in
       the returned `depth2_refused` [R] (`depth2_backups.refusal_summary`);
       its price is moot, which is why the truncation is harmless.

    A cell that is not expanded keeps all -1. Returns int32 maps
    [R,2,9,9,w_own] and [R,2,9,9,w_opp] (-1 past the live slots) and
    `depth2_refused`; `{2: (own, opp)}` is the `selection_maps` input of
    `DepthNPricer(selection='searched', k_own=(k_own, ...), k_opp=(k_opp, ...))`,
    whose ply-2 slot widths are these same `searched_widths` (the pricer
    derives them from the k's it is given, so the two calls must share k).
    Pure: numpy and float64 host arithmetic only. Raises ValueError unless
    every expanded cell enumerates its full legal product (a top-k depth-2
    pass has no complete grid to rank) and on a requested seat with no legal
    action.
    """
    w_own,w_opp=searched_widths(k_own,k_opp)
    R=frame.pre.shape[0];own=np.full((R,2,9,9,w_own),-1,np.int32);opp=np.full((R,2,9,9,w_opp),-1,np.int32)
    refused=np.asarray([x['refused']for x in depth2_backups.refusal_summary(frame)['roots']],bool)
    def top1(logits,legal,where):
        legal=[a for a in range(9)if legal[a]]
        if not legal:raise ValueError(f'requested seat with an empty encoder mask at {where}')
        return min(legal,key=lambda a:(-float(logits[a]),a))
    for r in range(R):
        for w in range(2):
            if int(frame.pre[r,w])!=0:continue
            for a1,r1 in zip(*np.nonzero(frame.t1_status[r,w]==2)):
                where=f'root{r} world{w} cell({a1},{r1})';st=frame.t2_status[r,w,a1,r1];v=frame.t2_value[r,w,a1,r1];valid=(st==1)|(st==4)
                own_req=bool(frame.t1_own_requested[r,w,a1,r1]);opp_req=bool(frame.t1_peer_requested[r,w,a1,r1])
                rows=[a for a in range(9)if st[a].any()];cols=[x for x in range(9)if st[:,x].any()]
                full_rows=np.flatnonzero(frame.t1_own_legal[r,w,a1,r1])if own_req else[0];full_cols=np.flatnonzero(frame.t1_peer_legal[r,w,a1,r1])if opp_req else[0]
                if not len(full_rows)or not len(full_cols):raise ValueError(f'requested seat with an empty encoder mask at {where}')
                if rows!=list(full_rows)or cols!=list(full_cols)or not(st[rows][:,cols]!=0).all():raise ValueError(f'searched maps need a full-width depth-2 frame: {where}')
                if own_req:
                    pi=depth2_backups._softmax(frame.t1_peer_logits[r,w,a1,r1],[x in cols for x in range(9)]);q={}
                    for a in rows:
                        vc=[x for x in cols if valid[a,x]]
                        if vc:q[a]=math.fsum(pi[x]*float(v[a,x])for x in vc)/math.fsum(pi[x]for x in vc)
                    kept_own=_dedupe(sorted(q,key=lambda a:(-q[a],a))[:k_own]+[top1(frame.t1_own_logits[r,w,a1,r1],frame.t1_own_legal[r,w,a1,r1],where)])
                else:kept_own=[0]
                if opp_req:
                    best=top1(frame.t1_peer_logits[r,w,a1,r1],frame.t1_peer_legal[r,w,a1,r1],where)
                    refutations=[min((x for x in cols if valid[a,x]),key=lambda x:(float(v[a,x]),x))for a in kept_own if any(valid[a,x]for x in cols)]
                    t={x:min(float(v[a,x])for a in kept_own if valid[a,x])for x in cols if any(valid[a,x]for a in kept_own)}
                    base=_dedupe([best]+refutations);fill=[x for x in sorted(t,key=lambda x:(t[x],x))if x not in base]
                    kept_opp=base+fill[:max(0,k_opp+1-len(base))]
                else:kept_opp=[0]
                pairs=sorted(zip(*np.nonzero(st==3)))
                kept_own=_dedupe([a for a,_ in pairs]+kept_own)[:w_own];kept_opp=_dedupe([x for _,x in pairs]+kept_opp)[:w_opp]
                own[r,w,a1,r1,:len(kept_own)]=kept_own;opp[r,w,a1,r1,:len(kept_opp)]=kept_opp
    return own,opp,refused


def as_depth2_frame(frame):
    """An N=2 frame on the depth-2 surface: leaves land at [a1][r1][a2][r2] through the turn-1 cells' maps; reports gain D2's turn-2 keys."""
    if frame.depth!=2:raise ValueError('only an N=2 frame has a depth-2 surface')
    R=frame.pre.shape[0];k_own,k_opp=frame.k_own[0],frame.k_opp[0]
    own=frame.t1_own_actions;opp=frame.t1_opp_actions
    valid=(own[...,:,None]>=0)&(opp[...,None,:]>=0)
    r,w,a1,r1,i,x=np.nonzero(valid);a2=own[r,w,a1,r1,i];r2=opp[r,w,a1,r1,x];cell=a1*9+r1
    def place(leaf):
        out=np.zeros((R,2,9,9,9,9)+leaf.shape[5:],leaf.dtype);out[r,w,a1,r1,a2,r2]=leaf[r,w,cell,i,x];return out
    reports=tuple(tuple(dict({k:v for k,v in rep.items()if k not in('ply_required','ply_unknown')},
        turn2_required=None if rep.get('ply_required')is None else rep['ply_required'][2],
        turn2_unknown=None if rep.get('ply_unknown')is None else rep['ply_unknown'][2])for rep in pair)for pair in frame.world_reports)
    digest=dict(t2_digest=None if frame.leaf_digest is None else place(frame.leaf_digest),t1_digest_own=frame.t1_digest_own,t1_digest_peer=frame.t1_digest_peer)
    return depth2.Depth2Frame(**{name:getattr(frame,name)for name in T1_FIELDS},t2_status=place(frame.leaf_status),t2_value=place(frame.leaf_value),
        t2_error=place(frame.leaf_error),world_reports=reports,timing=frame.timing,**digest)


def _ply_widths(k,depth,name,limit):
    if type(k)is int:k=(k,)*(depth-1)
    k=tuple(k)
    if len(k)!=depth-1 or any(type(x)is not int or not 1<=x<=limit for x in k):
        raise ValueError(f'{name}: one integer width in1..{limit} per ply2..{depth} required')
    return k


_SITE_POLICY = ('site-policy-v1', ('root', 'p1'), 'a6a7e25d97c81b85127ba8e538e3f07245e1fc081d6027629ac939acfe92870b')


def _site_binding(forward, site, suffix):
    if not isinstance(forward, evaluators.V2ArchiveEvaluator) or not forward.search_calc13:
        return forward, suffix
    selected = replace(forward, search_calc13=False) if site in _SITE_POLICY[1] else forward
    return selected, (_SITE_POLICY,) + evaluators.program_suffix(selected)


class DepthNPricer:
    def __init__(self,executor,model,*,capacity,depth,k_own,k_opp,k1_own=9,k1_opp=9,block_lanes=2187,blocks_per_call=16,selection='prior',
            fixed_capacity=False,digest=False,forward=None,actor_capacity=33,leaf_layout='blocks',wide_nodes=None,program_cache=None):
        """`k_own`/`k_opp`: one integer per ply 2..N (an int repeats). In `prior` mode they are the slot widths (top-k by prior).
        In `searched` mode the ply-2 entries are the search widths k of `searched_maps(frame, k_own, k_opp)`, and the pricer
        derives the ply-2 SLOT widths from them with `searched_widths` (k_own+1 for the learner, up to k_own+2 for the
        opponent; `self.k_own`/`self.k_opp` hold the slot widths, `self.searched_k` the k's, both logged in `timing`); a
        narrower map pads, a wider one is refused. Plies past 2 are prior widths in both modes. No width exceeds 9. The
        searched selection rule itself (kept set, refutations and fill, errored pairs) is specified on `searched_maps`.

        `block_lanes` sizes every block in lanes (B = block_lanes // K per ply);
        `blocks_per_call` maps G blocks per device call (a ply's last call pads
        with skipped blocks), so a ply costs about 3 dispatches per call and one
        host sync. `fixed_capacity` compiles P1 at exactly `capacity` so a
        shrinking request count never recompiles; the block programs never
        depend on capacity. `digest` adds bit-exact view digests at every ply;
        `forward(params, inputs)` is the only actor seam (default: the v5 head
        in bf16; a champion_evaluator.ChampionEvaluator for champion 9375).
        Every program key gains the forward's identity
        (`evaluator_suffix` = champion_evaluator.program_suffix(forward): () for
        the default), so one evaluator reuses its programs and two never share.

        `leaf_layout` (LEAF_LAYOUTS) is the leaf ply's program: 'blocks' (the
        default; every program and frame as before) or 'wide'
        (make_wide_leaf_program): a call is one iteration of
        blocks_per_call*B*K packed leaf lanes, only enumerated lanes packed
        (pack_wide_leaf), the forward in blocks_per_call chunks of B*K rows;
        `wide_nodes` node slots per call (default lanes//16). Expand plies keep
        the blocks programs. Placement and digest are the blocks layout's by
        construction, and so are status and error except the
        forward-usability code (error 4 / status 3); that code and leaf_value
        match only while the forward is row-position invariant (gated on
        GPU under the pinned stack, not on CPU; module docstring). Its
        program key starts ('leaf','wide',...), so the two layouts never
        share a program.
        """
        if type(capacity)is not int or capacity<=0 or type(actor_capacity)is not int or actor_capacity<=0:
            raise ValueError('finite explicit root/actor capacities required')
        if type(depth)is not int or depth<2:raise ValueError('search depth is an integer >=2')
        if selection not in SELECTIONS:raise ValueError(f'selection in {SELECTIONS} required')
        self.k_own=_ply_widths(k_own,depth,'k_own',9);self.k_opp=_ply_widths(k_opp,depth,'k_opp',9);self.searched_k=None
        if selection=='searched':
            self.searched_k=(self.k_own[0],self.k_opp[0]);w_own,w_opp=searched_widths(*self.searched_k)
            self.k_own=(w_own,)+self.k_own[1:];self.k_opp=(w_opp,)+self.k_opp[1:]
        depth2._widths(9,9,k1_own,k1_opp,1)
        if any(type(x)is not int or x<=0 for x in(block_lanes,blocks_per_call)):raise ValueError('positive block lane budget and blocks per call required')
        if any(type(x)is not bool for x in(fixed_capacity,digest)):raise ValueError('explicit digest/fixed-capacity bools required')
        if leaf_layout not in LEAF_LAYOUTS:raise ValueError(f'leaf_layout in {LEAF_LAYOUTS} required')
        if (isinstance(forward, evaluators.V2ArchiveEvaluator) and forward.search_calc13
                and (depth != 2 or leaf_layout != 'wide')):
            raise ValueError("search_calc13 requires depth=2 and leaf_layout='wide'")
        if wide_nodes is not None and(leaf_layout!='wide'or type(wide_nodes)is not int or wide_nodes<=0):
            raise ValueError('wide_nodes is a positive node capacity of the wide leaf layout')
        self.leaf_layout=leaf_layout;self.wide_nodes=wide_nodes
        self.executor=executor;self.model=model;self.capacity=capacity;self.actor_capacity=actor_capacity;self.depth=depth
        self.k1_own=k1_own;self.k1_opp=k1_opp;self.block_lanes=block_lanes;self.blocks_per_call=blocks_per_call;self.selection=selection;self.fixed_capacity=fixed_capacity
        self.digest=digest;self.forward=forward if forward is not None else depth2.default_forward(model)
        self.evaluator_suffix=evaluators.program_suffix(forward)
        self._p1_forward, self._p1_suffix = _site_binding(self.forward, 'p1', self.evaluator_suffix)
        self._wide_forward, self._wide_suffix = _site_binding(self.forward, 'wide', self.evaluator_suffix)
        self._world_suffix=()  # set per price(): () for D3's own worlds, (('worlds', tag, carry signature),) for pre-built ones
        self.program_cache=program_cache
        self.programs={};self.compiles=();self.param_key=None;self.params=None;self.source_params=None;self.last_timing=None

    def bind(self,params):
        if not 0<len(params)<=self.actor_capacity:raise ValueError('declared actor bank exceeds fixed capacity')
        key=tuple(map(id,params))
        if key!=self.param_key:
            if self.param_key is not None:self.program_cache=None   # the executable namespace pins the original archive
            self.params=tuple(params);self.param_key=key;self.programs={};self.source_params=tuple(params)

    def _program(self,key,build,*args):
        """Lower and compile once per shape key, evaluator and world source (the key gains `evaluator_suffix`, then the call's
        world suffix: nothing for D3's own worlds); later calls reuse the executable (args must keep their shapes and dtypes)."""
        suffix = self.evaluator_suffix
        if key[0] == 'P1':
            suffix = self._p1_suffix
        elif key[:2] == ('leaf', 'wide'):
            suffix = self._wide_suffix
        key = key + suffix + self._world_suffix
        if key not in self.programs:
            if self.program_cache is None:
                clock=time.perf_counter();lowered=build().lower(*args);lower=time.perf_counter()-clock
                clock=time.perf_counter();compiled=lowered.compile();compile_time=time.perf_counter()-clock
                del lowered
            else:
                # P1's capacity and the static input shapes identify its bucket. Calls with identical
                # executable geometry (such as wide leaf calls) share across buckets.
                identity=('pricer',key,self.k1_own,self.k1_opp,self.digest)
                compiled,lower,compile_time=self.program_cache.acquire(identity,build,args)
            self.programs[key]=compiled
            if lower or compile_time:self.compiles+=((key,lower,compile_time),)
        return self.programs[key]

    def _block_program(self,p,b):
        k_own,k_opp=self.k_own[p-2],self.k_opp[p-2];leaf=p==self.depth;g=self.blocks_per_call
        return ('leaf'if leaf else'expand',b,g,k_own,k_opp),lambda:make_block_program(self.executor,params=self.params,forward=self.forward,
            nodes=b,blocks=g,k_own=k_own,k_opp=k_opp,leaf=leaf,digest=self.digest)

    def _wide_geometry(self,p):
        """(node capacity, lane capacity, forward chunk rows) of the wide leaf program at ply p: lanes = blocks_per_call*B*K,
        chunk = B*K (the blocks program's forward rows), nodes = wide_nodes or lanes//16."""
        k_own,k_opp=self.k_own[p-2],self.k_opp[p-2];chunk=block_nodes(self.block_lanes,k_own,k_opp)*k_own*k_opp;lanes=self.blocks_per_call*chunk
        return(self.wide_nodes if self.wide_nodes is not None else max(1,lanes//16)),lanes,chunk

    def _wide_leaf_program(self,p):
        k_own,k_opp=self.k_own[p-2],self.k_opp[p-2];nodes,lanes,chunk=self._wide_geometry(p)
        return ('leaf','wide',nodes,lanes,chunk,k_own,k_opp),lambda:make_wide_leaf_program(self.executor,params=self.params,forward=self._wide_forward,
            nodes=nodes,lanes=lanes,chunk=chunk,digest=self.digest)

    def _wide_leaf(self,level,p,pw,pid,group,own_maps,opp_maps,owners,n):
        """The leaf ply on the wide program: pack the enumerated lanes, one gather and one wide call per call (async), one
        sync, then the dense placement. Returns (leaf arrays, the ply's work stats, host_pack seconds, ply_loop seconds,
        device invocations). At the leaf the group is the learner actor, the forward's actor per chunk. The stats keep the
        blocks fields (blocks = live forward chunks, lanes = evaluated_lanes = calls x lane capacity: every lane a call
        steps) and add the compaction counts: packed nodes and lanes, the capacities, forward chunks (all, live) and rows,
        what the blocks layout would run (dense_blocks, dense_calls, dense_lanes) and the packing's host seconds."""
        k_own,k_opp=self.k_own[p-2],self.k_opp[p-2];K=k_own*k_opp;B=block_nodes(self.block_lanes,k_own,k_opp);G=self.blocks_per_call
        nodes,lanes,chunk=self._wide_geometry(p);M=level['status'].shape[1];clock=time.perf_counter()
        pack=pack_wide_leaf(group,own_maps[pw,pid]>=0,opp_maps[pw,pid]>=0,nodes=nodes,lanes=lanes,chunk=chunk);packing=time.perf_counter()-clock
        chunk_actor=np.where(pack.chunk_group>=0,pack.chunk_group,0).astype(np.int32)
        key,build=self._wide_leaf_program(p);small=[];host_pack=0.;invocations=0;started=time.perf_counter()
        for c in range(pack.calls):
            clock=time.perf_counter()
            f=pack.call_nodes[c];f=np.where(f>=0,f,f[0]);bw,bid=pw[f],pid[f]   # node padding repeats the call's first node, never read by a live lane
            requested=np.zeros((nodes,2),bool);requested[np.arange(nodes),owners[bw]]=level['own_requested'][bw,bid];requested[np.arange(nodes),1-owners[bw]]=level['opp_requested'][bw,bid]
            rows,own_block,opp_block=level['row_of'][bw,bid],own_maps[bw,bid],opp_maps[bw,bid];host_pack+=time.perf_counter()-clock
            states,publics=self._gather(level['pool'],rows)
            args=(states,publics,j.asarray(owners[bw],j.int32),j.asarray(requested),j.asarray(own_block,j.int32),j.asarray(opp_block,j.int32),
                j.asarray(pack.lane_node[c]),j.asarray(pack.lane_own[c]),j.asarray(pack.lane_opp[c]),j.asarray(pack.lane_live[c]),j.asarray(chunk_actor[c]))
            small.append(self._program(key,build,*args)(*args));invocations+=2;del states,publics,args
        level['pool']=None
        small=jax.device_get(small);loop=time.perf_counter()-started
        specs=[('status',(),np.int8),('value',(),np.float32),('error',(),np.int8)]+([('digest',(2,),np.uint32)]if self.digest else[])
        fields={name:np.concatenate([s[name]for s in small])for name,_,_ in specs}if pack.calls else{}
        out=place_wide_leaf(pack,fields,pw,pid,n,M,k_own,k_opp,specs)
        groups=np.unique(group);dense_blocks=int(sum(-(-int(np.count_nonzero(group==g))//B)for g in groups))
        live_chunks=int(np.count_nonzero(pack.chunk_group>=0))
        stats=dict(ply=p,parents=len(pw),blocks=live_chunks,calls=pack.calls,blocks_per_call=G,lanes=pack.calls*lanes,evaluated_lanes=pack.calls*lanes,nodes_per_world=M*K,
            layout='wide',packed_nodes=int(np.count_nonzero(pack.node_call>=0)),packed_lanes=len(pack.lane_pos),node_capacity=nodes,lane_capacity=lanes,
            forward_chunk_rows=chunk,forward_chunks=pack.calls*G,forward_chunks_live=live_chunks,forward_rows=live_chunks*chunk,
            dense_blocks=dense_blocks,dense_calls=-(-dense_blocks//G),dense_lanes=dense_blocks*B*K,pack_seconds=packing)
        return out,stats,host_pack,loop,invocations

    def _gather(self,pool,rows):
        rows=j.asarray(rows,j.int32);key=('gather',jax.tree.leaves(pool)[0].shape[0],rows.shape[0])
        return self._program(key,make_gather,pool,rows)(pool,rows)

    def _write(self,pool,states,publics,offset):
        offset=j.asarray(offset,j.int32);key=('write',jax.tree.leaves(pool)[0].shape[0],jax.tree.leaves(states)[0].shape[0])
        return self._program(key,make_write,pool,states,publics,offset)(pool,states,publics,offset)

    def _select(self,legal,logits,requested,k):
        key=('select',legal.shape,k);args=(j.asarray(legal),j.asarray(logits),j.asarray(requested))
        return np.array(self._program(key,lambda:jax.jit(lambda l,g,r:prior_maps(l,g,r,k)),*args)(*args))

    def _maps(self,level,p,given,count,n):
        """Both seats' slot -> action maps [n,M,k] for the nodes of `level` (ply p-1) expanding into ply p: given or prior; -1 unless expanded."""
        k_own,k_opp=self.k_own[p-2],self.k_opp[p-2];M=level['status'].shape[1];expanded=level['status']==2
        if given is not None and p in given:
            maps=[]
            for name,k,legal,requested in(('own',k_own,level['own_legal'],level['own_requested']),('opp',k_opp,level['opp_legal'],level['opp_requested'])):
                source=np.asarray(given[p][0 if name=='own'else 1])
                shape=(count,2,9,9)if p==2 else(count,2,M)
                # A narrower map (searched_widths below the configured width) pads with -1; a wider one cannot be stepped.
                if source.ndim!=len(shape)+1 or source.shape[:-1]!=shape or source.shape[-1]>k:
                    raise ValueError(f'selection map for ply{p} {name} must have shape {shape+(k,)} (last axis at most {k}), got {source.shape}')
                if source.shape[-1]<k:source=np.concatenate((source,np.full(shape+(k-source.shape[-1],),-1,np.int32)),axis=-1)
                m=np.full((n,M,k),-1,np.int32);m[:2*count]=source.reshape(2*count,M,k)
                # Fail closed on a map the engine could not step as enumerated: an entry outside -1..8, an illegal or
                # repeated action, a hole before the padding, an empty requested seat, or anything but [0,-1,...] for a
                # waiting seat. Non-expanded nodes are not read (their maps are cleared below).
                for w,node in zip(*np.nonzero(expanded)):
                    row=m[w,node];where=f'ply{p} {name} map at world{w} node{node}'
                    if row.min()<-1 or row.max()>8:raise ValueError(f'{where}: entries are actions0..8 or -1 padding')
                    live=row>=0;c=int(live.sum())
                    if live[c:].any():raise ValueError(f'{where}: padding must follow the live slots')
                    if not requested[w,node]:
                        if c!=1 or row[0]!=0:raise ValueError(f'{where}: a waiting seat keeps [0,-1,...]')
                        continue
                    if c==0:raise ValueError(f'{where}: a requested seat keeps at least one action')
                    acts=row[:c]
                    if len(set(acts.tolist()))!=c or not legal[w,node][acts].all():raise ValueError(f'{where}: distinct encoder-legal actions required')
                maps.append(m)
            own,opp=maps
        else:
            own=self._select(level['own_legal'],level['own_logits'],level['own_requested'],k_own)
            opp=self._select(level['opp_legal'],level['opp_logits'],level['opp_requested'],k_opp)
        own[~expanded]=-1;opp[~expanded]=-1
        return own,opp

    def _tree_prior(self,level,errors,owners,prior):
        """The opponent prior below the root (module docstring) on one node level, in place: `level` (ply p-1, before ply p's
        selection) gets the reply model's opp_logits on every expanded node whose opponent is requested; `errors` is the
        level's error array (t1_error at ply 1). Returns the level's record (nodes, calls, rows, refused, seconds)."""
        started=time.perf_counter();C=prior.chunk
        if type(C)is not int or C<=0:raise ValueError('an opponent prior with a positive integer chunk of rows required')
        w,node=np.nonzero((level['status']==2)&level['opp_requested']);m=len(w)
        record=dict(ply=level['ply'],nodes=m,calls=-(-m//C),rows=-(-m//C)*C,refused=0,seconds=0.)
        if not m:return record
        rows=level['row_of'][w,node];seats=owners[w].astype(np.int32)
        if (rows<0).any():raise ValueError(f'ply{level["ply"]}: an expanded node without a pool row')
        out=[]
        for c in range(record['calls']):
            r=rows[c*C:(c+1)*C];o=seats[c*C:(c+1)*C];pad=C-len(r)
            if pad:r=np.concatenate((r,np.full(pad,r[0],r.dtype)));o=np.concatenate((o,np.full(pad,o[0],o.dtype)))
            states,publics=self._gather(level['pool'],r)
            out.append(prior(states,publics,o));del states,publics
        out=jax.device_get(out)
        logits=np.concatenate([np.asarray(x[0],np.float32).reshape(-1,9)for x in out])[:m]
        usable=np.concatenate([np.asarray(x[1],bool).reshape(-1)for x in out])[:m]
        viewed=np.concatenate([np.asarray(x[2],bool).reshape(-1)for x in out])[:m]
        usable&=np.isfinite(logits).all(axis=-1)
        code=np.where(viewed,PEER_VIEW_ERROR,np.where(usable,0,PEER_PRIOR_REFUSED)).astype(errors.dtype)
        good=code==0;bad=~good
        level['opp_logits'][w[good],node[good]]=logits[good]
        if bad.any():
            level['opp_logits'][w[bad],node[bad]]=0.;level['status'][w[bad],node[bad]]=3;errors[w[bad],node[bad]]=code[bad]
        record.update(refused=int(bad.sum()),seconds=time.perf_counter()-started)
        return record

    def price(self,requests,materializer,recipe,params,*,selection_maps=None,worlds=None,depth=None,opponent_prior=None):
        """One frame for `requests`. D3 (worlds=None): `materializer` is the D3 Tables and each request's two worlds are
        materialized here. Pre-built (worlds=PrebuiltWorlds): `materializer` is the pricer-side WorldBinding, the worlds are
        `worlds.pairs[i]` for request i, `world_prepare_seconds` is the check time, and timing and reports gain the world
        source (module docstring). `searched` mode passes the same worlds to the full-width pass and to this call.
        `depth` (None: the pricer's own): 1 prices turn 1 only, i.e. P1 (the same program, key and executable as this pricer's
        depth-N call, so it compiles nothing new) and no ply below it: a depth-1 frame (depth 1, no ply widths, no nodes, empty
        leaves) whose t1_* fields are bitwise the depth-N call's on the same requests and worlds (depthn_backups.backup_depth1
        reads its prices). Prior selection only, without selection maps.
        `opponent_prior` (None: the evaluator's own opponent priors, as before): the reply model below the root (module
        docstring); at depth 1 there is no ply below the root, so it is never called."""
        requests=tuple(requests);count=len(requests)
        N=self.depth if depth is None else depth
        if N not in(1,self.depth):raise ValueError(f'price depth 1 or the pricer\'s {self.depth} required, got {depth!r}')
        if N==1 and(self.selection!='prior'or selection_maps is not None):raise ValueError('depth 1 prices turn 1 alone: prior selection, no maps')
        if self.selection=='prior'and selection_maps is not None:raise ValueError('selection maps belong to the searched mode')
        if self.selection=='searched'and(not isinstance(selection_maps,dict)or 2 not in selection_maps):
            raise ValueError('searched selection needs selection_maps={2: (own, opp), ...}')
        if selection_maps is not None and any(type(p)is not int or not 2<=p<=self.depth for p in selection_maps):raise ValueError('selection map plies are2..N')
        if worlds is not None and(type(worlds)is not PrebuiltWorlds or type(materializer)is not WorldBinding or type(recipe)is not original.Recipe):
            raise ValueError('pre-built worlds need the pricer-side WorldBinding and a random recipe')
        if not count:return self._frame(None,None,0,(),dict(roots=0,device_invocations=0),depth=N)
        if worlds is None and(type(recipe)is not original.Recipe or type(materializer)is not mapping.Tables):
            raise ValueError('original materializer and random recipe required')
        if count>self.capacity:raise ValueError('one frame exceeds declared root capacity')
        capacity=self.capacity if self.fixed_capacity else min(self.capacity,1<<(count-1).bit_length())
        self.bind(params);started=time.perf_counter();self.compiles=()
        if worlds is None:
            self._world_suffix=();source=None
            depth2.validate_requests(requests,materializer,recipe,params)
            worlds=batch._numpy_worlds(requests,materializer,recipe);prepared=time.perf_counter()
        else:
            signature=validate_world_requests(requests,worlds,materializer,recipe,params)
            source=dict(world_source=worlds.source,world_carry=signature);self._world_suffix=(('worlds',worlds.source,signature),)
            worlds=[tuple(pair)for pair in worlds.pairs];prepared=time.perf_counter()
        available=[w for pair in worlds for w in pair if w.state is not None]
        n=2*capacity;device=0.;invocations=0;host={};pool=None
        data=depth2.pack_turn1(requests,worlds,recipe,capacity,params,k1_own=self.k1_own,fixed_capacity=self.fixed_capacity)
        if data is not None:
            key=('P1',capacity,tuple(len(x)for x in data['peer_rows']),tuple(len(x)for x in data['leaf_rows']))+depth2.child_rows_key(data)
            device_data=jax.device_put(data)
            program=self._program(key,lambda:make_p1(self.executor,self.model,params=self.params,capacity=capacity,k1_own=self.k1_own,k1_opp=self.k1_opp,
                digest=self.digest,forward=self._p1_forward),device_data)
            clock=time.perf_counter();out=jax.block_until_ready(program(device_data));device+=time.perf_counter()-clock;invocations=1
            pool=(out.pop('states'),out.pop('publics'));host=jax.device_get(out);device_data=out=None
        node_bytes=self._node_bytes(pool);ply_loop=host_pack=0.
        # Ply 1 as a node level: cell-indexed [n,81] fields, pool rows through each cell's lane.
        shapes=self._shapes()
        t1={name:(np.ascontiguousarray(host[src]).reshape((n,)+shape).astype(dtype)if host else np.full((n,)+shape,UNAVAILABLE if name=='pre'else 0,dtype))
            for name,(src,shape,dtype)in shapes.items()}
        row_of=np.full((n,LANES),-1,np.int32)
        if host:
            w,lane=np.nonzero(host['lane_cell']<LANES);row_of[w,host['lane_cell'][w,lane]]=w*LANES+lane
        level=dict(ply=1,status=t1['t1_status'].reshape(n,LANES),own_requested=t1['t1_own_requested'].reshape(n,LANES),opp_requested=t1['t1_peer_requested'].reshape(n,LANES),
            own_legal=t1['t1_own_legal'].reshape(n,LANES,9),opp_legal=t1['t1_peer_legal'].reshape(n,LANES,9),own_logits=t1['t1_own_logits'].reshape(n,LANES,9),
            opp_logits=t1['t1_peer_logits'].reshape(n,LANES,9),pool=pool,row_of=row_of)
        pool=None  # the level owns the turn-1 children now; the loop drops them once ply 2 has read them
        owners=np.repeat(data['owner']if data is not None else np.zeros(capacity,np.int32),2)
        actors=np.zeros((n,2),np.int32);actors[:2*count]=np.repeat([(r.learner_actor,depth2.child_actor(r))for r in requests],2,axis=0)   # plies >= 2: the opponent's actor below the root
        levels=[level];work=[];leaves=self._empty_leaves(n)if N==1 else None   # depth 1: P1 alone, no ply below it
        tree=[]   # opponent_prior: each node level's record (timing['tree_prior'])
        for p in range(2,N+1):
            k_own,k_opp=self.k_own[p-2],self.k_opp[p-2];K=k_own*k_opp;B=block_nodes(self.block_lanes,k_own,k_opp);leaf=p==N
            if opponent_prior is not None and level['pool']is not None:   # the reply model's opponent prior, before this ply's selection
                tree.append(self._tree_prior(level,t1['t1_error'].reshape(n,LANES)if p==2 else level['error'],owners,opponent_prior))
            own_maps,opp_maps=self._maps(level,p,selection_maps,count,n)
            level['own_actions']=own_maps;level['opp_actions']=opp_maps
            pw,pid=np.nonzero(level['status']==2)
            group=actors[pw,0]*(1 if leaf else len(params))+(0 if leaf else actors[pw,1])
            order=np.lexsort((pid,pw,group));pw,pid,group=pw[order],pid[order],group[order]
            if leaf and self.leaf_layout=='wide':   # the wide leaf program (make_wide_leaf_program); expand plies stay blocks
                leaves,stats,packing,loop,calls=self._wide_leaf(level,p,pw,pid,group,own_maps,opp_maps,owners,n)
                host_pack+=packing;ply_loop+=loop;invocations+=calls;work.append(dict(stats,enumerated=int(np.count_nonzero(leaves['status']))))
                break
            blocks=[]
            for g in np.unique(group):
                members=np.flatnonzero(group==g)
                for start in range(0,len(members),B):
                    blocks.append(members[start:start+B])
            # Calls of G blocks: one gather from the old pool, one block program, one in-place write into the new pool,
            # no host sync until the ply is done. Block g of call c is global block c*G+g; its slot s holds pool rows
            # ((c*G+g)*B+s)*K + lane, which is also each small field's row. The pool is preallocated for the call count
            # rounded up to a power of two, so the gather/write programs (keyed by pool rows) form a bounded, fixed set.
            key,build=self._block_program(p,B);G=self.blocks_per_call;nblocks=len(blocks);calls=-(-nblocks//G)
            pool_rows=(1<<(calls-1).bit_length())*G*B*K if calls else 0
            new_pool=None if leaf or not calls else jax.tree.map(lambda x:j.zeros((pool_rows,)+x.shape[1:],x.dtype),level['pool'])
            small=[];started_ply=time.perf_counter()
            for c in range(calls):
                clock=time.perf_counter()
                fill=np.zeros((G,B),np.int64);live=np.zeros((G,B),bool);call_actors=np.zeros((G,2),np.int32)
                for gi,members in enumerate(blocks[c*G:(c+1)*G]):
                    m=len(members);fill[gi,:m]=members;fill[gi,m:]=members[0];live[gi,:m]=True;call_actors[gi]=actors[pw[members[0]]]
                fill=fill.reshape(-1);bw,bid=pw[fill],pid[fill]
                requested=np.zeros((G*B,2),bool);requested[np.arange(G*B),owners[bw]]=level['own_requested'][bw,bid];requested[np.arange(G*B),1-owners[bw]]=level['opp_requested'][bw,bid]
                rows,own_block,opp_block=level['row_of'][bw,bid],own_maps[bw,bid],opp_maps[bw,bid];host_pack+=time.perf_counter()-clock
                states,publics=self._gather(level['pool'],rows)
                args=(states,publics,j.asarray(owners[bw],j.int32),j.asarray(requested),j.asarray(own_block,j.int32),j.asarray(opp_block,j.int32),
                    j.asarray(live.reshape(-1)),j.asarray(call_actors))
                out=self._program(key,build,*args)(*args);invocations+=2
                if not leaf:new_pool=self._write(new_pool,out.pop('states'),out.pop('publics'),c*G*B*K);invocations+=1
                small.append(out);del states,publics,args,out
            level['pool']=None
            small=jax.device_get(small);ply_loop+=time.perf_counter()-started_ply
            fields={name:np.concatenate([s[name]for s in small])for name in small[0]}if calls else{}
            M=level['status'].shape[1]*K
            # Dense placement: child id = parent*K + own_slot*k_opp + opp_slot; row = global block slot*K + lane.
            slot=np.concatenate([np.arange(len(b))+g*B for g,b in enumerate(blocks)])if nblocks else np.zeros(0,np.int64)
            members=np.concatenate(blocks)if nblocks else np.zeros(0,np.int64);lw,lid=pw[members],pid[members]
            stats=dict(ply=p,parents=len(pw),blocks=nblocks,calls=calls,blocks_per_call=G,lanes=nblocks*B*K,evaluated_lanes=calls*G*B*K,nodes_per_world=M)
            if leaf:
                out={name:np.zeros((n,level['status'].shape[1],k_own,k_opp)+shape,dtype)for name,shape,dtype in(('status',(),np.int8),('value',(),np.float32),('error',(),np.int8))}
                if self.digest:out['digest']=np.zeros((n,level['status'].shape[1],k_own,k_opp,2),np.uint32)
                for name,x in out.items():
                    if nblocks:x[lw,lid]=fields[name].reshape((calls*G*B,k_own,k_opp)+x.shape[4:])[slot]
                leaves=out;work.append(dict(stats,enumerated=int(np.count_nonzero(out['status']))))
                break
            ids=(lid[:,None]*K+np.arange(K)).reshape(-1);rw=np.repeat(lw,K);src=(slot[:,None]*K+np.arange(K)).reshape(-1)
            nxt=dict(ply=p,pool=new_pool,row_of=np.full((n,M),-1,np.int32))
            nxt['row_of'][rw,ids]=src
            specs=self._node_specs()
            if self.digest:specs.update(digest_own=((2,),np.uint32),digest_opp=((2,),np.uint32))
            for name,(shape,dtype)in specs.items():
                x=np.zeros((n,M)+shape,dtype)
                if nblocks:x[rw,ids]=fields[name].reshape((calls*G*B*K,)+shape)[src]
                nxt[name]=x
            work.append(dict(stats,enumerated=int(np.count_nonzero(nxt['status'])),pool_rows=pool_rows))
            levels.append(nxt);level=nxt
        finished=time.perf_counter()
        # Device seconds: P1's synced call plus each ply's loop net of its measured host packing (the loop dispatches
        # every call and syncs once, so device work overlapping the packing of later calls is counted once, not twice).
        timing=dict(roots=count,world_prepare_seconds=prepared-started,batch_pack_and_device_seconds=finished-prepared,device_invocations=invocations,
            device_seconds=device+ply_loop-host_pack,ply_loop_seconds=ply_loop,host_pack_seconds=host_pack,
            timing_notes='device_seconds = synced P1 + sum over plies of (ply_loop_seconds - host_pack_seconds); ply_loop_seconds = host packing, dispatch and the one '
                'sync per ply; host_pack_seconds = numpy call packing (index, request and map arrays) inside the loops',
            lower_seconds=sum(c[1]for c in self.compiles),compile_seconds=sum(c[2]for c in self.compiles),compiled=tuple(c[0]for c in self.compiles),
            programs=tuple(self.programs),actor_strategy='DEPTHN_D3_TURN1_ARCHIVE_BATCHES_BLOCKED_PLIES',root_capacity=capacity,frame_wall_seconds=finished-started,
            depth=N,k_own=self.k_own[:N-1],k_opp=self.k_opp[:N-1],searched_k=self.searched_k,searched_widths=None if self.searched_k is None else(self.k_own[0],self.k_opp[0]),
            k1_own=self.k1_own,k1_opp=self.k1_opp,block_lanes=self.block_lanes,blocks_per_call=self.blocks_per_call,selection=self.selection,
            fixed_capacity=self.fixed_capacity,evaluated_root_slots=0 if data is None else capacity,padding_root_slots=0 if data is None else capacity-count,
            substituted_world_slots=0 if data is None else 2*count-len(available),pre_refused_available_worlds=int(np.count_nonzero(t1['pre'][:2*count]>0)),
            plies=tuple(work),enumerated_leaves=work[-1]['enumerated']if work else 0,evaluated_leaf_lanes=work[-1]['lanes']if work else 0,
            bytes_per_node_state=node_bytes)
        if source is not None:timing.update(source)
        if self.leaf_layout!='blocks':timing.update(leaf_layout=self.leaf_layout)   # the default's timing keys are unchanged
        if opponent_prior is not None:timing.update(tree_prior=tuple(tree))   # without it the timing keys are unchanged
        self.last_timing=timing
        frame=self._frame(t1,levels,count,leaves,timing,depth=N)
        tag=None if source is None else source['world_source']
        reports=tuple(self._reports(i,r,pair,frame,tag)for i,(r,pair)in enumerate(zip(requests,worlds)))
        return replace(frame,world_reports=reports)

    @staticmethod
    def _node_bytes(pool):
        if pool is None:return None
        leaves=jax.tree.leaves(pool)
        return int(sum(x.dtype.itemsize*int(np.prod(x.shape[1:]))for x in leaves))if leaves else 0

    def _shapes(self):
        shapes=dict(pre=('pre',(),np.int32),root_peer_requested=('peer_requested',(),bool),root_peer_legal=('peer_legal',(9,),bool),root_peer_logits=('peer_logits',(9,),np.float32),
            t1_status=('t1_status',(9,9),np.int8),t1_value=('t1_value',(9,9),np.float32),t1_error=('t1_error',(9,9),np.int8),
            t1_own_requested=('t1_own_requested',(9,9),bool),t1_own_legal=('t1_own_legal',(9,9,9),bool),t1_own_logits=('t1_own_logits',(9,9,9),np.float32),
            t1_peer_requested=('t1_peer_requested',(9,9),bool),t1_peer_legal=('t1_peer_legal',(9,9,9),bool),t1_peer_logits=('t1_peer_logits',(9,9,9),np.float32))
        if self.digest:shapes.update(t1_digest_own=('t1_digest_own',(9,9,2),np.uint32),t1_digest_peer=('t1_digest_peer',(9,9,2),np.uint32))
        return shapes

    def _empty_leaves(self,n):
        """A depth-1 frame's leaves: [n,0,1,1] (no ply below turn 1)."""
        out={name:np.zeros((n,0,1,1),dtype)for name,dtype in(('status',np.int8),('value',np.float32),('error',np.int8))}
        if self.digest:out['digest']=np.zeros((n,0,1,1,2),np.uint32)
        return out

    def _frame(self,t1,levels,count,leaves,timing,depth=None):
        """Slice the host levels to the real roots as the dense [R,2,...] surface (zero-size at count 0). `depth` 1: the turn-1
        fields alone (price's depth 1), with zero-width ply-2 maps, no nodes and empty leaves."""
        N=self.depth if depth is None else depth;R=count;rooted=lambda x:np.ascontiguousarray(x[:2*R]).reshape((R,2)+x.shape[1:])
        if N==1:
            if t1 is None:t1={name:np.full((0,)+shape,0,dtype)for name,(_,shape,dtype)in self._shapes().items()};leaves=self._empty_leaves(0)
            fields={name:rooted(x)for name,x in t1.items()}
            fields.update(t1_own_actions=np.zeros((R,2,9,9,0),np.int32),t1_opp_actions=np.zeros((R,2,9,9,0),np.int32))
            return DepthNFrame(depth=1,k_own=(),k_opp=(),nodes=(),leaf_status=rooted(leaves['status']),leaf_value=rooted(leaves['value']),
                leaf_error=rooted(leaves['error']),leaf_digest=rooted(leaves['digest'])if self.digest else None,world_reports=(),timing=timing,**fields)
        if t1 is None:
            t1={name:np.full((0,)+shape,0,dtype)for name,(_,shape,dtype)in self._shapes().items()}
            M=[LANES]
            for p in range(2,N):M.append(M[-1]*self.k_own[p-2]*self.k_opp[p-2])
            levels=[dict(own_actions=np.zeros((0,LANES,self.k_own[0]),np.int32),opp_actions=np.zeros((0,LANES,self.k_opp[0]),np.int32))]
            for p in range(2,N):
                lv={name:np.zeros((0,M[p-1])+shape,dtype)for name,(shape,dtype)in self._node_specs().items()}
                lv.update(own_actions=np.zeros((0,M[p-1],self.k_own[p-1]),np.int32),opp_actions=np.zeros((0,M[p-1],self.k_opp[p-1]),np.int32));levels.append(lv)
            leaves={name:np.zeros((0,M[-1],self.k_own[-1],self.k_opp[-1])+shape,dtype)for name,shape,dtype in(('status',(),np.int8),('value',(),np.float32),('error',(),np.int8))}
            if self.digest:leaves['digest']=np.zeros((0,M[-1],self.k_own[-1],self.k_opp[-1],2),np.uint32)
        fields={name:rooted(x)for name,x in t1.items()}
        fields.update(t1_own_actions=rooted(levels[0]['own_actions']).reshape(R,2,9,9,self.k_own[0]),t1_opp_actions=rooted(levels[0]['opp_actions']).reshape(R,2,9,9,self.k_opp[0]))
        nodes=[]
        for p in range(2,N):
            lv=levels[p-1];K=self.k_own[p-2]*self.k_opp[p-2];M=lv['status'].shape[1];ids=np.arange(M,dtype=np.int32)
            nodes.append(PlyNodes(ply=p,parent=ids//K,parent_own_slot=((ids%K)//self.k_opp[p-2]).astype(np.int8),parent_opp_slot=(ids%self.k_opp[p-2]).astype(np.int8),
                own_actions=rooted(lv['own_actions']),opp_actions=rooted(lv['opp_actions']),**{name:rooted(lv[name])for name in NODE_FIELDS},
                **({'digest_own':rooted(lv['digest_own']),'digest_opp':rooted(lv['digest_opp'])}if self.digest else{})))
        return DepthNFrame(depth=N,k_own=self.k_own,k_opp=self.k_opp,nodes=tuple(nodes),leaf_status=rooted(leaves['status']),leaf_value=rooted(leaves['value']),
            leaf_error=rooted(leaves['error']),leaf_digest=rooted(leaves['digest'])if self.digest else None,world_reports=(),timing=timing,**fields)

    @staticmethod
    def _node_specs():
        return dict(status=((),np.int8),value=((),np.float32),error=((),np.int8),own_requested=((),bool),opp_requested=((),bool),
            own_legal=((9,),bool),opp_legal=((9,),bool),own_logits=((9,),np.float32),opp_logits=((9,),np.float32))

    def _reports(self,index,request,worlds,frame,world_source=None):
        N=frame.depth;reports=[]
        for wi,(start,world)in enumerate(zip(request.plans.starts,worlds)):
            report=dict(world=start.world,posterior_seed=start.seed,kernel_seed=world.kernel_seed,status='REFUSED',reason=None,
                required_pairs=None,completed_pairs=0,unknown_pairs=None,ply_required=None,ply_unknown=None,
                reply_history_approximation=None if world.state is None or world.reply_private_history_available else serial.REPLY_HISTORY_APPROXIMATION)
            if world_source is not None:report['world_source']=world_source
            reports.append(report)
            if world.state is None:report['reason']='physical-materialization:'+','.join(world.refusals);continue
            code=int(frame.pre[index,wi])
            if code<0:report['reason']='no world state';continue
            if code:
                reason=PRE_REASONS.get(code)
                if reason is None:reason='actual learner root input differs: '+tuple(k for k in INPUT_KEYS if k in request.root_inputs)[code-3]
                report['reason']='ValueError: '+reason;continue
            status=frame.t1_status[index,wi];required=int(np.count_nonzero(status));unknown=int(np.count_nonzero(status==3))
            deeper={p:frame.nodes[p-2].status[index,wi]for p in range(2,N)}
            if N>=2:deeper[N]=frame.leaf_status[index,wi]
            ply_required={p:int(np.count_nonzero(s))for p,s in deeper.items()};ply_unknown={p:int(np.count_nonzero(s==3))for p,s in deeper.items()}
            errors=tuple((int(a),int(r),'ValueError: '+ERROR_REASONS[int(frame.t1_error[index,wi,a,r])])for a,r in zip(*np.nonzero(status==3)))
            complete=not unknown and not any(ply_unknown.values())
            report.update(status='COMPLETE'if complete else'REFUSED',required_pairs=required,completed_pairs=required-unknown,unknown_pairs=unknown,
                ply_required=ply_required,ply_unknown=ply_unknown,errors=errors,
                opponent_requested=bool(frame.root_peer_requested[index,wi]),reply_legal=tuple(map(bool,frame.root_peer_legal[index,wi])),
                reply_logits=tuple(map(float,frame.root_peer_logits[index,wi])),reason=None if complete else'unknown-required-public-leaf')
        return tuple(reports)
