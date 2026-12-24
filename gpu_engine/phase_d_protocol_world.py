"""Genuine protocol roots through v5_public_world's pure Showdown mapper.

ProtocolInputs is a separate provenance type. It is not a retained driver,
Session, witness or History. The original materialize route for retained-driver
roots is untouched; its explicit protocol route calls the same typed
battle_spec_from_payload -> map_spec construction and rebases B2 public carry only.
"""
from collections import Counter
from contextlib import contextmanager
import copy
from dataclasses import dataclass,field,replace
from functools import partial
import hashlib
import os
import json
import random
from threading import local

import jax
import jax.numpy as j
import numpy as np

from pokezero.dex import normalize_id
from pokezero.tier2 import canonical_move_id
from pokezero.engine_world import battle_spec_from_payload,EngineWorldUnsupported,unpack_team,_engine_species_id
from pokezero.env import BattleStartOverride
from pokezero.v5_teacher_public_root import PublicRoot,capture_root
from pokezero.determinization import _gen3_randbat_belief_start_override_result,player_belief_view_from_payload
from pokezero import set_posterior
# The game-line rule (and its hash) moved to set_posterior, whose provenance hashes the same lines; re-exported here.
from pokezero.set_posterior import NON_GAME_LINE_TAGS,game_lines_sha256
from . import device_public_worlds as public_worlds,device_public_world_state as states
from . import phase_d_live_worlds as live,phase_d_tail as tail,phase_d_transform as transform_facts
from . import phase_d_oracle as oracle
from . import attract_world_source,party_order as party_orders
from .v5_hypothetical_state import active_move_actions_from_lines, map_spec, stockpile_layers_from_lines
from .phase_d_constructor_rules import public_hp_bin,request_ordered_packed,own_pp_carry,sleep_support
from .state import BattleState,partially_trapped

SCHEMA='pokezero.phase-d.protocol-materialization.v1'


# Each world is built on the host (NumPy, from a host empty-state template and its batched world key) and transferred once
# (_device), instead of ~800 eager device ops per world. False keeps the eager device build, the byte-for-byte reference
# the parity tests compare against.
HOST_WORLDS=True


# set_posterior on the protocol route, three switches:
# - SET_POSTERIOR_DRAW: each revealed foe's set is drawn from set_posterior (its hard facts, today's reveals, times the damage
#   likelihood of its public strikes on our active) instead of uniformly over the hard-fact survivors. With equal weights the
#   draw is today's call, so the worlds of roots without damage narrowing are byte-identical. False: today's uniform draw.
# - SET_POSTERIOR_CHECK: the hard support is checked against B2's public posterior in both directions (_check_set_posterior),
#   beside today's one-way sampled-foe check. False: the one-way check alone.
# - SET_POSTERIOR_CHECK_FATAL: a disagreement refuses the root's worlds (PUBLIC_SET_POSTERIOR_B2_DISAGREEMENT); False writes
#   the same row, non-fatal, and the world goes on.
# Every world either switch touches carries a non-fatal PUBLIC_SET_POSTERIOR row (_set_posterior_row).
SET_POSTERIOR_DRAW=True
SET_POSTERIOR_CHECK=True
SET_POSTERIOR_CHECK_FATAL=True
JOINT_POSTERIOR_DRAW=True


class _StockWorld(local):
    receive = None


_stock_world = _StockWorld()


@contextmanager
def capture_first_world(receive):
    """Observe one mapper input on this thread after its stock restore succeeds."""
    previous = _stock_world.receive
    _stock_world.receive = receive
    try:
        yield
    finally:
        _stock_world.receive = previous


def _device(state):
    """A host-built world state's NumPy leaves as device arrays, as map_spec's own j.asarray made them: same values, dtypes."""
    return jax.tree_util.tree_map(lambda x:j.asarray(x) if isinstance(x,np.ndarray) else x,state)


def _device_carry(carry):
    """_rebase_host's carry with exactly the leaves _rebase writes made device arrays, as _rebase's scatters made them; every
    other leaf is the root's own, unchanged. Equal placement holds because the protocol route's root carry is uncommitted
    (from_b2 builds it with j.asarray/j.zeros and eager scatters): a scatter keeps an uncommitted input on the default device,
    exactly where j.asarray puts the converted leaf. A committed root carry would need its device passed here."""
    history=carry.damage_history
    if history is not None:history=history._replace(hp=j.asarray(history.hp),maximum=j.asarray(history.maximum))
    return carry._replace(damage_history=history,physical_to_public=j.asarray(carry.physical_to_public),
        active_physical=j.asarray(carry.active_physical),own_order=j.asarray(carry.own_order))


@dataclass(frozen=True)
class TrueRoster:
    start:BattleStartOverride
    team:list

    def binding(self):
        return ('oracle-team',hashlib.sha256(json.dumps(self.team,sort_keys=True,separators=(',',':')).encode()).hexdigest())


@dataclass(frozen=True)
class ProtocolInputs:
    root:public_worlds.Root
    lines:tuple
    catalog:object
    metadata:dict
    source:object
    # One root's world-independent line scans, computed once for its worlds (_once); not part of the inputs' identity.
    memo:dict=field(default_factory=dict,compare=False,repr=False)
    joint_plan:object=None
    law_notes:dict=field(default_factory=dict,compare=False,repr=False)
    law_state:bytes|None=None
    truth:TrueRoster|None=None
    condition:oracle.DrawCondition|None=None
    world_prior:str='archived'
    batch_host_states:bool=field(default=False,compare=False,repr=False)
    reuse_materialization_facts:bool=field(default=False,compare=False,repr=False)
    experimental_public_level_worlds:bool=False


def _memo_scope(inputs):
    """What a memoised root fact also depends on beyond the root: the world source's binding, the world prior, the catalog
    and the supplied law snapshot (by identity), so a memo shared across inputs never returns another source's or prior's fact."""
    pin=getattr(inputs.source,'pin',None)
    return (getattr(inputs.source,'binding_sha256',None),getattr(pin,'sha256',None),inputs.world_prior,id(inputs.catalog),
            id(inputs.law_state))


def _once(inputs,root,name,compute,*,shared=False):
    """compute() once per (inputs, root) for every world of one sample(): the same value (a deep copy per world unless shared,
    for read-only results) or the same exception re-raised at the same call site, exactly as computing it in every world."""
    key=(name,id(root))+_memo_scope(inputs)
    if inputs.experimental_public_level_worlds:key+=('experimental_public_level_worlds',)
    if key not in inputs.memo:
        try:inputs.memo[key]=(True,compute())
        except Exception as error:inputs.memo[key]=(False,error)
    ok,value=inputs.memo[key]
    if not ok:raise value.with_traceback(None)   # each raise starts a fresh traceback: the memo keeps one world's frames at most
    return value if shared else copy.deepcopy(value)


@dataclass(frozen=True)
class ProtocolWorld:
    state:object|None
    public:object|None
    refusals:tuple
    source_world:object|None=None
    origin_sha256:str|None=None
    mapper_diagnostics:tuple=()


class _UnplacedWorld(ProtocolWorld):
    """A successful host mapping whose final state and carry transfers belong to this range."""


_STATE_DTYPES = frozenset(np.dtype(t) for t in (np.int32, np.uint32, np.bool_))


def _place_range_states(worlds, slots, *, reuse_state_buffers=False):
    """Place strong, native NumPy state leaves with one device_put under prepare_roots' default device.

    device_put preserves each namedtuple and its per-world shapes. A batch-specific failure
    falls back to the original per-world conversions, in their original order, without sampling again.
    """
    try:
        states = tuple(worlds[slot].state for slot in slots)
        placed_states = None
        if reuse_state_buffers:
            from .search_state_placement import place_distinct
            try:
                placed_states = place_distinct(states, BattleState, _STATE_DTYPES, jax.device_put)
            except (ValueError, KeyError, TypeError, IndexError, RuntimeError):
                pass
        if placed_states is None:
            placed_states = jax.device_put(states)
    except (ValueError, KeyError, TypeError, IndexError, RuntimeError):
        placed_states = (None,) * len(slots)
    for slot, state in zip(slots, placed_states):
        world = worlds[slot]
        try:
            if state is None:
                state = _device(world.state)
            worlds[slot] = replace(world, state=state, public=_device_carry(world.public))
        except (ValueError, KeyError, TypeError, IndexError) as error:
            # All four _downstream_unknowns checks are present by FINAL_PUBLIC_CARRY.
            # A transfer refusal keeps those diagnostics (including a later joint-law row).
            worlds[slot] = replace(world, state=None, public=None, refusals=(str(error),))


def _chronology(lines):
    since=[None,None]
    for line in lines:
        p=line.split('|')
        if p[1]in ('switch','drag','replace'):
            if p[2][:2]not in ('p1','p2'):raise ValueError('public-active-owner-unavailable')
            since[int(p[2][1])-1]=0
        elif p[1]=='turn':since=[None if x is None else x+1 for x in since]
    if any(x is None for x in since):raise ValueError('public-active-arrival-unavailable')
    return tuple(max(0,x-1)for x in since)


def preflight_checks(payload,removed=None):
    """Same predicates used by production and collect-all; missing is UNKNOWN."""
    # A request `trapped` is not probed here: battle_spec_from_payload requires the sampled world to reproduce it
    # (engine_world._require_world_reproduces_trap) and the device derives it per request (transition.action_mask).
    checks=[dict(kind='deferred-baton-phase',status='TRIGGERED' if payload.get('pendingBatonPassSides') else 'CLEAR',fatal=True)]
    for seat,side in payload['sides'].items():
        # Encore's count is drawn from the public posterior; each side's Mean Look flag is linked to this world's
        # opposing active after mapping. An unnamed owner and unclassified trapped/solarbeam volatiles still refuse.
        fail=bool(side.get('meanlookTrap') and payload.get('selfPlayer') not in ('p1','p2') or set(side['volatiles'])&{'trapped','solarbeam'})
        checks.append(dict(kind='native-probed-or-hidden-volatile-clock',status='TRIGGERED' if fail else 'CLEAR',side=seat,fatal=True))
        blockers=side.get('materializationBlockers',())
        failed=[kind for kind in blockers if not (str(kind).startswith('item-state-removed:') and normalize_id(str(kind).split(':',1)[1]) in (removed or {}).get(seat,()))]
        checks.append(dict(kind='public-materialization-blocker',status='TRIGGERED' if failed else 'CLEAR',side=seat,blockers=list(failed),fatal=True))
    return tuple(checks)


def _preflight(payload,removed=None):
    for check in preflight_checks(payload,removed):
        if check['status']=='TRIGGERED':raise ValueError(check['kind'])


def _public_removals(detached,metadata):
    carry=detached.public;removed=np.asarray(carry.item_removed);present=np.asarray(carry.present)
    species=np.asarray(carry.species)
    if removed.shape!=(1,2,6) or removed.dtype!=np.bool_:raise ValueError('PUBLIC_ITEM_REMOVAL_FACTS_UNAVAILABLE')
    return {'p'+str(side+1):tuple(normalize_id(metadata['vocabulary']['species'][int(species[0,side,k])]) for k in range(6) if present[0,side,k] and removed[0,side,k]) for side in (0,1)}


def _removed_items(payload,detached,metadata,lines):
    """Positive public removal only; retain source/reveal posterior unchanged."""
    for line in lines:
        p=line.split('|')
        if len(p)>1 and p[1] in ('-item','-enditem','-activate') and any('[from] move: '+move in line for move in ('Trick','Thief','Covet')):
            raise ValueError('PUBLIC_ITEM_SWAP_NOT_SUPPORTED')
    for side in payload['sides'].values():
        if any('currentItem' in row for row in side['pokemon']):raise ValueError('PUBLIC_ITEM_SWAP_NOT_SUPPORTED')
    return _public_removals(detached,metadata)


def _sleep_refund_at_departure(simulator_revision):
    """The protocol world's sleep-refund rule: the registry's sleep_skipped_time_refund for the world whose wire it
    reads (refuses a missing or unregistered revision)."""
    from pokezero.replay_rules import described_rules
    return described_rules(simulator_revision).sleep_skipped_time_refund=='refund_at_switch_out'


def _refund_skipped(value):
    """One skippedTime refund: the trailing Sleep Talk/Snore run goes back to the timer, one unit per attempt."""
    value['refunded']+=value['skipped'];value['skipped']=0;value['pending']=False


def _sleep_origins(lines,*,simulator_revision):
    """Public attempt/refund history for either origin, with no hidden clock.

    Gen3 refunds one skippedTime unit per skipped attempt; Early Bird consumes two on
    each attempt. Keep these separate (the B2 net count alone loses that
    distinction). Normal prefixes reduce exactly to the declared count rule.
    The refund happens when the sleeper next enters at f76228a1 and when a living
    sleeper departs at 24c80eef (data/mods/gen3/conditions.ts:20-23), read from
    simulator_revision, the world whose wire these lines are.
    """
    from .phase_d_constructor_rules import _identity,_move_key
    from pokezero.belief import _called_move_source
    at_departure=_sleep_refund_at_departure(simulator_revision)
    identities={};origins={};abilities={};active={}
    def settle():
        for value in origins.values():
            if value['pending']:value['pending']=False;value['skipped']=0
    for line in lines:
        p=line.split('|');kind=p[1] if len(p)>1 else ''
        if kind in ('upkeep','turn'):settle()
        if kind=='request':
            raw=json.loads(line[len('|request|'):]);side=raw['side']['id']
            for row in raw['side']['pokemon']:identities[(side,_identity(row['ident']))]=normalize_id(row['details'].split(',')[0])
            if len(raw.get('active',()))==1 and not(raw.get('wait') or any(raw.get('forceSwitch',()))):settle()
        elif kind in ('switch','drag','replace') and len(p)>4:
            identity=(p[2][:2],_identity(p[2]));name=normalize_id(p[3].split(',')[0]);identities[identity]=name
            key=(identity[0],name);abilities.pop(key,None)
            # 24c80eef slp.onSwitchOut: the living sleeper this line replaces is refunded as it leaves (a fainted
            # one was already dropped). A pending cant saw no sleepUsable move: its run is cleared, nothing refunds.
            leaving=active.get(identity[0])
            if at_departure and leaving is not None and leaving!=key and leaving in origins:
                value=origins[leaving]
                if value['pending']:value['skipped']=0
                _refund_skipped(value)
            active[identity[0]]=key
            if key in origins:
                if 'slp' not in p[4].split():origins.pop(key)
                elif not at_departure:_refund_skipped(origins[key])
                else:origins[key]['pending']=False
        if len(p)<3:continue
        key=(p[2][:2],identities.get((p[2][:2],_identity(p[2]))))
        if kind in ('-ability','-endability') and len(p)>3:abilities[key]=normalize_id(p[3]) if kind=='-ability' else ''
        if kind=='-status' and len(p)>3 and p[3]=='slp':
            origins[key]=dict(rest=_called_move_source(line)=='rest',attempt_abilities=[],attempt_refunds=[],refunded=0,skipped=0,pending=False)
        elif kind in ('-curestatus','faint'):origins.pop(key,None)
        elif kind=='-cureteam':
            origins={k:v for k,v in origins.items() if k[0]!=p[2][:2]}
        elif key in origins:
            value=origins[key]
            if kind=='cant' and len(p)>3 and p[3]=='slp':
                if value['pending']:value['skipped']=0
                value['attempt_abilities'].append(abilities.get(key));value['attempt_refunds'].append(value['refunded']);value['pending']=True
            elif value['pending'] and ((kind=='move' and len(p)>3 and _move_key(p[3]) in ('sleeptalk','snore') and _called_move_source(line)is None)
                    or kind=='cant' or(kind=='-activate' and len(p)>3 and normalize_id(p[3]) in ('confusion','moveattract'))):
                value['skipped']+=1;value['pending']=False
    return origins


def _sleep_stints(lines):
    """The (side, species) keys of the current public sleep stints. The refund rule moves units between a stint's
    counts but never adds or drops a stint, so this is the same under every registered rule; both are run and must
    agree (no revision is assumed)."""
    from pokezero.replay_rules import DESCRIBED_REVISIONS
    keys={frozenset(_sleep_origins(lines,simulator_revision=revision)) for revision in DESCRIBED_REVISIONS}
    if len(keys)!=1:raise ValueError('PUBLIC_SLEEP_STINTS_DEPEND_ON_REVISION')
    return keys.pop()


def _defer_sleep(payload):
    """Typed bridge projection, never an admitted healthy world.

    Only literal slp is deferred. Unknown statuses/other guards stay unchanged.
    Every deferred member MUST be restored from public facts before return.
    """
    projected=json.loads(json.dumps(payload));sleepers=[]
    for seat,side in projected['sides'].items():
        for row in side['pokemon']:
            condition=str(row.get('condition','')).split()
            if 'slp' not in condition[1:]:continue
            if condition[0].split('/')[0]=='0':raise ValueError('PUBLIC_SLEEP_FAINT_CONFLICT')
            sleepers.append((int(seat[1])-1,normalize_id(row['species'])))
            row['condition']=' '.join(x for x in condition if x!='slp')
            for key in tuple(row):
                if key.startswith('restSleep'):del row[key]
    return projected,tuple(sleepers)


def _defer_yawn(payload,lines):
    """The payload without its public Yawn volatiles, and (side, count) for each side whose active holds one.

    Showdown's Yawn (data/moves.ts: volatileStatus yawn, duration 2) starts at |-start|<target>|move: Yawn in a move phase;
    each residual decrements the duration (sim/battle.ts residualEvent, the |upkeep| that ends it) and at 0 the holder
    falls asleep. The count is therefore 2 before that turn's residual (a replacement boundary) and 1 after it: public,
    with no hidden roll. The engine holds it as yawn_counter (fidelity M2, the same duration), so the protocol world
    writes it there instead of passing a clock the CPU materializer cannot express exactly.
    """
    projected=json.loads(json.dumps(payload));yawns=[]
    for seat,side in projected['sides'].items():
        if 'yawn' not in side.get('volatiles',()):continue
        rows=[str(x).split('|') for x in lines]
        start=max((i for i,p in enumerate(rows) if len(p)>3 and p[1]=='-start' and p[2].startswith(seat+'a') and p[3]=='move: Yawn'),default=None)
        if start is None:raise ValueError('PUBLIC_YAWN_START_UNAVAILABLE')
        count=2-sum(1 for p in rows[start+1:] if len(p)>1 and p[1]=='upkeep')
        if not 1<=count<=2:raise ValueError('PUBLIC_YAWN_COUNT_UNAVAILABLE')
        side['volatiles']=[v for v in side['volatiles'] if v!='yawn'];yawns.append((int(seat[1])-1,count))
    return projected,tuple(yawns)


def _perish_counts(lines):
    """Per side (p1, p2): the Perish Song duration Showdown holds on that side's active, from the side's latest
    |-start|<side>a: X|perishN line, or None without one.

    Showdown's Perish Song (data/moves.ts) adds volatiles.perishsong with duration 4 and prints a SILENT
    |-start|X|perish3|[silent] at the use; each residual decrements the duration, then prints |-start|X|perishN (not
    silent) before that turn's |upkeep|. So a side whose latest line is the silent use line has had no residual since:
    4 (a replacement boundary in the Song's own turn); otherwise N. A Baton Pass copies the duration to the recipient
    (copyVolatileFrom) with no new line, so the side's latest line still gives the recipient's count.
    """
    counts=[None,None]
    for line in lines:
        p=str(line).split('|')
        if len(p)>3 and p[1]=='-start' and p[2][:3] in ('p1a','p2a') and p[3] in ('perish0','perish1','perish2','perish3'):
            n=int(p[3][-1]);counts[int(p[2][1])-1]=4 if n==3 and '[silent]' in p[4:] else n
    return tuple(counts)


def _encore_world_rules(simulator_revision):
    """Whether Gen 3 Encore's onStart adds one turn when its target has no move queued, at the world's simulator revision: the
    replay-rule registry's encore_without_queued_move for it (pokezero.replay_rules: extra_turn adds it, no_extra_turn does not;
    its sources cite each revision's Encore code). The one lookup of that rule in this module.
    A missing or unregistered revision refuses (SimulatorRevisionError)."""
    from pokezero.belief import SimulatorRevisionError,replay_rules_of
    if simulator_revision is None:
        raise SimulatorRevisionError('PUBLIC_ENCORE_SIMULATOR_REVISION_REQUIRED: Encore\'s count differs between the registered '
            'simulator revisions; got None')
    return replay_rules_of(simulator_revision,needed_for="Encore's count")


def encore_support(k,b,*,simulator_revision):
    """The remaining Encore count Showdown can hold after k residuals since the start, at the world's simulator revision. Gen 3
    rolls D = random(3, 7) (data/mods/gen3/moves.ts); under the registry's extra_turn onStart adds one (e = b) when the target no
    longer has a queued move (data/moves.ts: !this.queue.willMove(target)), which b = 1 stands for: the target had already acted
    that turn (_encore_facts); under no_extra_turn nothing is added (e = 0, whatever b is: _encore_world_rules). Each residual decrements
    before the end check. Still active after k residuals means D + e > k, so the remaining count r = D + e - k is uniform on this
    support (empty: the lines contradict an active Encore). Pre-registered against Showdown's measured counts at both revisions
    (tests/fixtures/phase_d_held_volatiles)."""
    rules=_encore_world_rules(simulator_revision)
    e=b if rules.encore_without_queued_move=='extra_turn' else 0
    return tuple(range(max(1,3+e-k),7+e-k))


def _encore_facts(lines):
    """Per side (p1, p2): (k, b) of the side's latest |-start|<side>a: X|Encore line, or None without one, or when the lines
    show it over (a later |-end|<side>a: ...|Encore) or name another mon than the side's current active. k counts the
    residuals (|upkeep|) since it; b = 1 when that side had already acted earlier in the same turn: its own |move| or |cant|
    line, or a Gen 3 confusion self-hit (|-activate|<side>a: X|confusion, which uses the action and prints neither; the
    replacement phase's rule, phase_d_tail)."""
    rows=[str(x).split('|') for x in lines];out=[None,None]
    for side in (0,1):
        seat=f'p{side+1}a'
        start=max((i for i,p in enumerate(rows) if len(p)>3 and p[1]=='-start' and p[2].startswith(seat) and p[3]=='Encore'),default=None)
        if start is None:continue
        if any(len(p)>3 and p[1]=='-end' and p[2].startswith(seat) and p[3]=='Encore' for p in rows[start+1:]):continue
        active=max((i for i,p in enumerate(rows) if len(p)>2 and p[1] in ('switch','drag','replace') and p[2].startswith(seat)),default=None)
        if active is None or rows[active][2]!=rows[start][2] or active>start:continue
        turn=max((i for i in range(start) if rows[i][1:2]==['turn']),default=-1)
        acted=any(len(p)>2 and p[2].startswith(seat) and (p[1] in ('move','cant') or p[1]=='-activate' and len(p)>3 and normalize_id(p[3])=='confusion')
            for p in rows[turn+1:start])
        out[side]=(sum(1 for p in rows[start+1:] if p[1:2]==['upkeep']),int(acted))
    return tuple(out)


def _mapped_encores(physical):
    """(side, active, locked move, its slot) for each side whose active map_spec marked encored (held_volatiles)."""
    out=[]
    for side in (0,1):
        at=int(physical.active[0,side])
        if int(physical.encore_counter[0,side,at])>0:
            out.append((side,at,int(physical.encore_move[0,side,at]),int(physical.last_action_index[0,side])))
    return tuple(out)


def _write_encores(physical,encored,facts,seed,*,replacement,owner,simulator_revision):
    """The world with each encored active's lock and a remaining count drawn uniformly from encore_support at the world's
    simulator revision (`simulator_revision`, read only when an active is encored). The draw uses
    its own RNG per world and side, so no other draw of the world changes. Refuses: no start line, a support the lines
    rule out, a last action that is not the lock, or the locked move at 0 PP at an ordinary decision (Showdown's residual
    ends an Encore whose move has no PP before any request; a replacement boundary comes before that residual).

    Our own encored active: Showdown's request marks every move but the lock disabled (Encore's onDisableMove), and the own
    update copied those flags into the world, where nothing clears them, so the mon would stay locked after the drawn count
    ends. The engine masks the lock itself (encore_move/encore_counter), Choice (choice_move) and empty PP (pp) on its own,
    so once the request shows exactly that pattern (the lock enabled, every other move disabled or out of PP) the flags are
    cleared; any other pattern refuses."""
    for side,at,move,slot in encored:
        if facts[side] is None:raise ValueError('PUBLIC_ENCORE_START_UNAVAILABLE')
        support=encore_support(*facts[side],simulator_revision=simulator_revision)
        if not support:raise ValueError('PUBLIC_ENCORE_COUNT_UNAVAILABLE')
        if int(physical.last_action_kind[0,side])!=2 or int(physical.last_action_index[0,side])!=slot or int(physical.moves[0,side,at,slot])!=move:
            raise ValueError('PUBLIC_ENCORE_LOCK_DISAGREEMENT')
        if int(physical.pp[0,side,at,slot])==0 and not replacement:raise ValueError('PUBLIC_ENCORE_ZERO_PP')
        if side==owner:
            ids=np.asarray(physical.moves)[0,side,at];off=np.asarray(physical.disabled)[0,side,at];pp=np.asarray(physical.pp)[0,side,at]
            if off[slot] or any(ids[k]>0 and not off[k] and pp[k]>0 for k in range(len(ids)) if k!=slot):
                raise ValueError('PUBLIC_ENCORE_REQUEST_DISAGREEMENT')
            physical=physical._replace(disabled=tail._put(physical.disabled,(0,side,at),False))
        count=random.Random(f'encore:{seed}:{side}').choice(support)
        physical=physical._replace(encore_move=tail._put(physical.encore_move,(0,side,at),move),
            encore_counter=tail._put(physical.encore_counter,(0,side,at),count))
    return physical


def _write_held_counts(physical,yawns,perish):
    """The mapped world with Yawn's public count (_defer_yawn) and Perish Song's duration (_perish_counts) on each side's
    active; neither is an own field. map_spec wrote the shown perishN; a count the lines do not explain refuses."""
    for side,count in yawns:
        physical=physical._replace(yawn_counter=tail._put(physical.yawn_counter,(0,side,int(physical.active[0,side])),count))
    for side in (0,1):
        at=int(physical.active[0,side]);shown=int(physical.perish_counter[0,side,at])
        if not shown:continue
        if perish[side] is None or min(perish[side],3)!=shown:raise ValueError('PUBLIC_PERISH_COUNT_UNAVAILABLE')
        physical=physical._replace(perish_counter=tail._put(physical.perish_counter,(0,side,at),perish[side]))
    return physical


PARTIAL_TRAP_MOVES=frozenset(('wrap','bind','clamp','firespin','whirlpool','sandtomb'))   # pokezero.showdown._PARTIAL_TRAP_MOVES


def wrap_support(k):
    """The remaining partial-trap duration Showdown can hold after k residual ticks since the trap started: Gen 3 inherits
    gen4's partiallytrapped durationCallback, random(3, 7) (data/mods/gen4/conditions.ts:110-118); each residual lowers the
    duration first and at 0 ends it with |-end|X|<move>|[partiallytrapped] and no damage (sim/battle.ts:515-523, onEnd at
    data/conditions.ts:245-247), else its onResidual (data/mods/gen5/conditions.ts:14-22) damages the holder,
    |-damage|X|<hp>|[from] move: <move>|[partiallytrapped] (sim/battle.ts:2140-2141). Still trapped after k ticks means
    D > k, so the remaining duration r = D - k (the engine's partial_trap_counter, transition.py's residual) is uniform on
    this support (empty: the lines contradict a live trap)."""
    return tuple(range(max(1,3-k),7-k))


def _wrap_facts(lines):
    """Per side (p1, p2): that side's live partial trap as the lines show it, or None without one. The trap starts at the
    side's latest |-activate|<side>a: X|move: M|[of] <trapper> (partiallytrapped's onStart, data/conditions.ts:229-232; a
    repeat hit on a trapped mon adds nothing and prints no line); it is over at a later |-end|<side>a: X|M|[partiallytrapped]
    (silent or not: the duration, Rapid Spin, the holder's Substitute, a trapper gone at a residual) or a faint of the
    side, and not this active's when the side's current active arrived after it or is another mon (a Baton Pass carries
    the trap with no new line). The fact: k, the |-damage|<side>a: X|..|[partiallytrapped] ticks since the start; upkeeps,
    the |upkeep| lines since (each residual since ticks or ends it, so a live trap has k == upkeeps); turns, the |turn|
    lines since (B2's wrap_trap_turns, public_active.py's TURN clock); trapper_active, whether the [of] mon is the opposing
    side's current active (its latest switch-in precedes the start)."""
    rows=[str(x).split('|') for x in lines];out=[None,None]
    arrivals=lambda seat:max((i for i,p in enumerate(rows) if len(p)>2 and p[1] in ('switch','drag','replace') and p[2].startswith(seat)),default=None)
    for side in (0,1):
        seat=f'p{side+1}a'
        start=max((i for i,p in enumerate(rows) if len(p)>3 and p[1]=='-activate' and p[2].startswith(seat)
            and p[3].startswith('move: ') and normalize_id(p[3][len('move: '):]) in PARTIAL_TRAP_MOVES),default=None)
        if start is None:continue
        later=rows[start+1:]
        if any(len(p)>3 and p[1]=='-end' and p[2].startswith(seat) and normalize_id(p[3].removeprefix('move: ')) in PARTIAL_TRAP_MOVES
                or len(p)>2 and p[1]=='faint' and p[2].startswith(seat) for p in later):continue
        active=arrivals(seat)
        if active is None or active>start or rows[active][2]!=rows[start][2]:continue
        of=[x[len('[of] '):] for x in rows[start][4:] if x.startswith('[of] ')];trapper=arrivals(f'p{2-side}a')
        out[side]=dict(k=sum(1 for p in later if len(p)>4 and p[1]=='-damage' and p[2].startswith(seat) and '[partiallytrapped]' in p[4:]),
            upkeeps=sum(1 for p in later if p[1:2]==['upkeep']),turns=sum(1 for p in later if p[1:2]==['turn']),
            trapper_active=len(of)==1 and trapper is not None and trapper<start and rows[trapper][2]==of[0])
    return tuple(out)


def _defer_traps(payload,owner):
    """Typed bridge projection: the payload without each side's partiallytrapped volatile (the CPU materializer refuses it,
    volatile_unsupported, as its remaining duration is hidden; _write_wraps draws it per world) and without our own Mean
    Look flag (meanlookTrap: the CPU materializer would add the native-probed trapped volatile; _write_own_meanlook links the
    world's trapper instead). When either cause is ours, our request's `trapped` leaves the projection too: the CPU world no
    longer holds its cause (engine_world._require_world_reproduces_trap would refuse it), and the finished world's root mask
    is checked against the request instead (OWN_REQUEST_TRAP_REPRODUCED). Returns (projection, our Mean Look, wrapped sides);
    the payload itself when there is nothing to defer. Own Ingrain leaves the projected bag after exact ROOTED agreement;
    the original B2 bit is restored after typed mapping, and the final device mask reproduces its request trap."""
    seat=f'p{owner+1}'
    wrapped=tuple(sorted(int(name[1])-1 for name,side in payload['sides'].items() if 'partiallytrapped' in side['volatiles']))
    meanlook=bool(payload['sides'][seat].get('meanlookTrap'))
    rooted='ingrain' in payload['sides'][seat]['volatiles']
    if not wrapped and not meanlook and not rooted:return payload,False,()
    projected=json.loads(json.dumps(payload))
    for name,side in projected['sides'].items():side['volatiles']=[v for v in side['volatiles'] if v!='partiallytrapped' and not (name==seat and v=='ingrain')]
    if meanlook:projected['sides'][seat]['meanlookTrap']=False
    request=projected.get('selfActiveRequestState')
    if (meanlook or rooted or owner in wrapped) and isinstance(request,dict) and request.get('trapped'):request['trapped']=False
    return projected,meanlook,wrapped


def _rooted_agreement(payload,detached,owner):
    """The owning payload and B2's exact active volatile agree before deferring an Ingrain request trap."""
    shown='ingrain' in payload['sides'][f'p{owner+1}']['volatiles']
    at=int(np.asarray(detached.own['active']))
    held=bool(int(np.asarray(detached.own['volatile'])[at])&live.ROOTED)
    if shown!=held:raise ValueError('OWN_INGRAIN_B2_PAYLOAD_DISAGREEMENT')
    return shown


def _defer_foe_meanlook(payload,owner):
    """Remove only the opponent's Mean Look flag for mapping; retain our own request's trap constraint."""
    seat=f'p{2-owner}';held=bool(payload['sides'][seat].get('meanlookTrap'))
    if not held:return payload,False
    projected=json.loads(json.dumps(payload));projected['sides'][seat]['meanlookTrap']=False
    return projected,True


def _wrap_agreement(facts,wrapped,detached,owner):
    """Lines, payload and B2 agree on every side's partial trap: the payload holds partiallytrapped exactly where the lines
    show a live trap (else PUBLIC_WRAP_PAYLOAD_DISAGREEMENT; payload without lines is _write_wraps' START refusal), and B2's
    fold holds it on that active exactly there too, with its wrap_trap_turns (public turns elapsed) equal to the lines'
    |turn| count since the start (else PUBLIC_WRAP_B2_DISAGREEMENT)."""
    view=detached.view;bit=live.hooks.VOLATILE_NAMES.index('partiallytrapped');foe=1-owner
    if any(view.get(name) is None for name in ('active','own_volatiles','volatiles')):
        # A carry without B2's bags holds no partial trap: only lines and a payload that show none agree with it.
        if wrapped or any(fact is not None for fact in facts):raise ValueError('PUBLIC_WRAP_B2_DISAGREEMENT')
        return
    own_at=int(np.asarray(detached.own['active']));shown=np.asarray(view['active'])[0].astype(bool)
    held={owner:bool(np.asarray(view['own_volatiles'])[0,own_at,bit]),foe:bool((np.asarray(view['volatiles'])[0,:,bit]&shown).any())}
    if not wrapped and not any(held.values()) and all(fact is None for fact in facts):return
    clocks={owner:np.asarray(view['own_mon_features']['wrap_trap_turns'])[0,[own_at]],foe:np.asarray(view['mon_features']['wrap_trap_turns'])[0,shown]}
    for side in (0,1):
        if facts[side] is not None and side not in wrapped:raise ValueError('PUBLIC_WRAP_PAYLOAD_DISAGREEMENT')
        if held[side]!=(side in wrapped):raise ValueError('PUBLIC_WRAP_B2_DISAGREEMENT')
        if held[side] and facts[side] is not None and [int(x) for x in clocks[side]]!=[facts[side]['turns']]:
            raise ValueError('PUBLIC_WRAP_B2_DISAGREEMENT')


def _write_wraps(physical,wrapped,facts,seed,*,sources=None):
    """The world with each wrapped active's remaining partial-trap duration drawn uniformly from wrap_support (its own RNG
    per world and side, as _write_encores) and its trapper, the opposing active, as this world's party index (the engine's
    partial_trap_source: transition.py's residual releases the trap once that index is not the foe's living active, and
    state.partially_trapped traps only while it is). Refuses: no live trap on the lines (PUBLIC_WRAP_START_UNAVAILABLE), a
    support the lines rule out (PUBLIC_WRAP_COUNT_UNAVAILABLE), ticks that are not one per residual since the start
    (PUBLIC_WRAP_TICK_DISAGREEMENT), or an inactive trapper without an exact public party join at a pending replacement
    boundary (PUBLIC_WRAP_TRAPPER_NOT_ACTIVE). Such a joined source keeps its identity until the engine's residual."""
    for side in wrapped:
        fact=facts[side]
        if fact is None:raise ValueError('PUBLIC_WRAP_START_UNAVAILABLE')
        support=wrap_support(fact['k'])
        if not support:raise ValueError('PUBLIC_WRAP_COUNT_UNAVAILABLE')
        if fact['k']!=fact['upkeeps']:raise ValueError('PUBLIC_WRAP_TICK_DISAGREEMENT')
        source=int(physical.active[0,1-side]) if fact['trapper_active'] else (sources or {}).get(side)
        if type(source)is not int or not 0<=source<6 or not fact['trapper_active'] and int(physical.hp[0,1-side,source])<=0:raise ValueError('PUBLIC_WRAP_TRAPPER_NOT_ACTIVE')
        at=int(physical.active[0,side]);count=random.Random(f'wrap:{seed}:{side}').choice(support)
        physical=physical._replace(partial_trap_counter=tail._put(physical.partial_trap_counter,(0,side,at),count),
            partial_trap_source=tail._put(physical.partial_trap_source,(0,side,at),source))
    return physical


def _write_own_meanlook(physical,detached,meanlook,owner):
    """Our active's Mean Look / Spider Web / Block trap, linked to this world's trapper. B2's fold and the payload both clear
    the flag at any switch, drag or faint of either active (pokezero.showdown._update_meanlook_trap and its parse loop), so
    a live one was set by the opposing current active, and the trap has no clock (it lasts until either leaves). from_b2
    wrote the link as 0, a coordinate of no world; it becomes the opposing active's party index here, as
    device_public_world_state's materializer rebases it (the engine traps while trap_source is the foe's living active,
    state.legal_actions). Refuses when B2 and the payload disagree (OWN_MEANLOOK_B2_PAYLOAD_DISAGREEMENT)."""
    if bool((np.asarray(detached.own.get('trap_source',-1))>=0).any())!=meanlook:raise ValueError('OWN_MEANLOOK_B2_PAYLOAD_DISAGREEMENT')
    if not meanlook:return physical
    at=int(np.asarray(detached.own['active']))
    if int(np.asarray(detached.own['trap_source'])[at])<0:raise ValueError('OWN_MEANLOOK_B2_PAYLOAD_DISAGREEMENT')
    return physical._replace(trap_source=tail._put(physical.trap_source,(0,owner,at),int(physical.active[0,1-owner])))


def _write_foe_meanlook(physical,detached,meanlook,owner):
    """B2's public opponent flag must agree with the payload; the source is this world's own active, never a donor slot.
    The parser clears the flag when either active leaves, just as for _write_own_meanlook. No hidden clock is needed."""
    features=detached.view.get('mon_features') or {};flags=features.get('meanlook_trap')
    if flags is None:
        if meanlook:raise ValueError('OPPONENT_MEANLOOK_B2_PAYLOAD_DISAGREEMENT')
        return physical
    flags=np.asarray(flags)
    if flags.shape!=(1,6):raise ValueError('OPPONENT_MEANLOOK_B2_PAYLOAD_DISAGREEMENT')
    if not meanlook and not flags.any():return physical
    active=np.asarray(detached.view.get('active')).astype(bool)
    if active.shape!=(1,6) or int(active.sum())!=1 or bool(flags[active].any())!=meanlook or flags[~active].any():
        raise ValueError('OPPONENT_MEANLOOK_B2_PAYLOAD_DISAGREEMENT')
    foe=1-owner;at=int(physical.active[0,foe])
    return physical._replace(trap_source=tail._put(physical.trap_source,(0,foe,at),int(physical.active[0,owner])))


def _engine_sleep_refunds_at_departure():
    """The engine's sleep-refund rule (the world is written for the engine, whatever wire it was read from)."""
    from pokezero.replay_rules import engine_rules
    return engine_rules().sleep_skipped_time_refund=='refund_at_switch_out'


def _engine_sleep_leaves(counter,skipped,*,rest,benched):
    """(status_counter, sleep_skipped) as the engine stores a sleeper. An engine that refunds at departure
    (entry.depart) never refunds a benched sleeper again, so a run still stored for one (a wire whose refund waits
    for the next entry) is folded into its timer now, as entry.depart does (Rest capped at 3). An active sleeper
    keeps its run for the departure refund."""
    if not benched or not skipped or not _engine_sleep_refunds_at_departure():return counter,skipped
    refunded=counter+skipped
    return (min(3,refunded) if rest else refunded),0


def _restore_sleep(physical,detached,metadata,sleepers,origins,rng,base_abilities,*,diagnostics=None):
    """Restore known status and draw hidden clock; no partial world escapes."""
    carry=detached.public;public_species=np.asarray(carry.species);present=np.asarray(carry.present)
    status=np.asarray(carry.status);features=carry.mon_features
    restored=physical;diagnostics=[] if diagnostics is None else diagnostics;restored_slots=set();failures=[]
    for side,name in sleepers:
        try:
            physical_slots=[k for k in range(6) if normalize_id(metadata['vocabulary']['species'][int(physical.species[0,side,k])])==name]
            public_slots=[k for k in range(6) if present[0,side,k] and normalize_id(metadata['vocabulary']['species'][int(public_species[0,side,k])])==name]
            if len(physical_slots)!=1 or len(public_slots)!=1:raise ValueError('PUBLIC_SLEEP_IDENTITY_UNAVAILABLE')
            at=physical_slots[0];public=public_slots[0]
            if status[0,side,public]!=5:raise ValueError('PUBLIC_SLEEP_STATUS_DISAGREEMENT')
            evidence=origins.get(('p'+str(side+1),name))
            if evidence is None:raise ValueError('PUBLIC_SLEEP_STINT_UNAVAILABLE')
            count=int(features['sleep_turns'][0,side,public]);rest=bool(features['rest_sleep'][0,side,public]);skipped=int(features['sleep_skipped_turns'][0,side,public])
            if evidence['rest']!=rest:raise ValueError('PUBLIC_SLEEP_ORIGIN_DISAGREEMENT')
            base=base_abilities[(side,name)]
            early=base=='earlybird'
            attempts=evidence['attempt_abilities'];refunded=evidence['refunded']
            if len(attempts)-refunded!=count:raise ValueError('PUBLIC_SLEEP_COUNTER_HISTORY_DISAGREEMENT')
            # Settle a proven ordinary request boundary on a value copy, just as
            # the original public payload settles pending Rest attempts. Persistent
            # B2 carry and encoder inputs are not modified.
            pending=bool(features['sleep_cant_pending'][0,side,public])
            if skipped!=evidence['skipped'] and not pending:raise ValueError('PUBLIC_SLEEP_SKIPPED_HISTORY_DISAGREEMENT')
            skipped=evidence['skipped']
            rates=tuple(2 if (ability if ability is not None else base)=='earlybird' else 1 for ability in attempts)
            support=sleep_support(count,rest,early_bird=early,skipped=skipped,pending=evidence['pending'],refunded=refunded,attempt_rates=rates,attempt_refunds=evidence['attempt_refunds'])
            counter=support[0] if len(support)==1 else rng.choice(support)
            counter,skipped=_engine_sleep_leaves(counter,skipped,rest=rest,benched=at!=int(physical.active[0,side]))
            restored=restored._replace(status=tail._put(restored.status,(0,side,at),5),status_counter=tail._put(restored.status_counter,(0,side,at),counter),
                rest_origin=tail._put(restored.rest_origin,(0,side,at),rest),sleep_skipped=tail._put(restored.sleep_skipped,(0,side,at),skipped))
            restored_slots.add((side,at))
            diagnostics.append(dict(kind='public-sleep-posterior',status='CLEAR',fatal=False,side=side,slot=at,support=list(support),sampled_counter=counter,rest=rest,skipped=skipped,
                validation='HIDDEN_CLOCK_SUPPORT_NOT_EXACT_OWN_EQUALITY'))
        except (ValueError,KeyError,IndexError,TypeError) as error:
            failures.append(str(error));diagnostics.append(dict(kind=str(error),status='TRIGGERED',fatal=True,side=side,species=name))
    if failures:raise ValueError(failures[0])
    actual={tuple(map(int,x)) for x in np.argwhere(np.asarray(restored.status)[0]==5)}
    if actual!=restored_slots:raise ValueError('PUBLIC_SLEEP_UNRESTORED_STATUS')
    return restored,tuple(diagnostics)


def _own_live_types(own,physical,owner):
    """The own update with our active's live public type (Color Change, Forecast): the mapper wrote the observed live type
    over the original dex base (map_spec live_types), while B2's own packet holds the species types (the donor's when
    transformed). The live type is kept when the two base types agree; otherwise, or without a retype (the two types are
    then equal), `own` is returned as it is. Its arrays are never written in place (they are the detached root's)."""
    at=int(own['active']);live_types=np.asarray(physical.types)[0,owner,at]
    if (not np.array_equal(np.asarray(physical.base_types)[0,owner,at],np.asarray(own['base_types'])[at])
            or np.array_equal(live_types,np.asarray(own['types'])[at])):
        return own
    types=np.array(own['types'],copy=True);types[at]=live_types
    return {**own,'types':types}


def _own_pressure(detached,metadata):
    """Whether a member of our own party has Pressure (own request: base or running ability)."""
    names=metadata['vocabulary']['abilities']
    return any(normalize_id(names[int(x)])=='pressure' for key in ('ability','base_ability') for x in np.asarray(detached.own[key]).ravel() if int(x)>0)


def _leppa_side(lines,side):
    """Whether the lines show a Leppa Berry of that side consumed: Showdown's eat line (|-enditem|<mon>|Leppa Berry|[eat]) or
    its PP restore (|-activate|<mon>|item: Leppa Berry|<move>). A consumed Leppa is always announced and an unconsumed one
    restored nothing, so only these protocol lines (never a belief that it might hold one) turn the PP floor off."""
    seat=f'p{side+1}'
    return any(len(p)>3 and p[2].startswith(seat) and 'leppaberry' in normalize_id(p[3]) and
        (p[1]=='-activate' or p[1]=='-enditem' and '[eat]' in p[4:]) for p in (str(line).split('|') for line in lines))


def _carry_public_foe(physical,detached,metadata,world,foe,rng,diagnostics,*,pressure=False,leppa=True):
    """Original postmap carries; collect every independently evaluable guard.

    A public opponent PP charge of exactly the ledger's PP + 1 is its last point under our Pressure: Showdown's
    Pokemon.deductPP floors at 0 (`if (ppData.pp < 0) { amount += ppData.pp; ppData.pp = 0; }`), so the extra Pressure
    point of a use made at 1 PP is counted by B2's charge but not spent, and a move at 0 PP cannot be used again (ledger + 2
    is impossible). Accepted only with a Pressure member on our side and no Leppa Berry consumed on theirs (it restores
    PP); the move's PP is then 0. The ledger is the one the charge is read against: a transformed active's saved original
    PP (transform_pp), otherwise the slot's own PP. Any other charge above the ledger still refuses.
    """
    assignment={};pp=np.array(physical.pp,copy=True);hp=np.array(physical.hp,copy=True);failures=[]
    saved_pp=np.array(physical.transform_pp,copy=True)
    present=np.asarray(detached.view['present'])[0];species=np.asarray(detached.view['species'])[0]
    moves=np.asarray(detached.view['revealed_moves'])[0];used=np.asarray(detached.view['move_pp_used'])[0]
    move_identity=lambda mid:live._source_move(metadata['vocabulary']['moves'][int(mid)])
    def record(kind,failed,**details):
        diagnostics.append(dict(kind=kind,status='TRIGGERED' if failed else 'CLEAR',fatal=True,**details))
        if failed:failures.append(kind)
    for slot,name in enumerate(world.party_species[f'p{foe+1}']):
        matches=[i for i in range(6)if present[i]and normalize_id(metadata['vocabulary']['species'][int(species[i])])==normalize_id(name)]
        record('ambiguous-public-encounter',len(matches)>1,slot=slot)
        if len(matches)>1:
            diagnostics.append(dict(kind='PUBLIC_FOE_SLOT_CARRIES',status='NOT_EVALUABLE',fatal=True,slot=slot,reason='Ambiguous actual public encounter; no surrogate join'))
            continue
        if not matches:continue
        public=matches[0];assignment[public]=slot
        try:
            lo,hi=public_hp_bin(int(physical.max_hp[0,foe,slot]),int(detached.view['hp_percent'][0,public]))
            hp[0,foe,slot]=rng.randint(lo,hi)
            record('PUBLIC_FOE_HP_BIN',False,slot=slot,lower=lo,upper=hi)
        except (ValueError,KeyError,TypeError,IndexError) as error:record(str(error),True,slot=slot)
        transformed=bool(physical.transformed[0,foe]) and slot==int(physical.active[0,foe])
        base_moves=physical.transform_moves[0,foe] if transformed else physical.moves[0,foe,slot]
        ledger=saved_pp[0,foe] if transformed else pp[0,foe,slot]
        for index,mid in enumerate(np.asarray(base_moves)):
            charge=sum(int(n)for known,n in zip(moves[public],used[public])
                if int(known)>0 and int(mid)>0 and move_identity(known)==move_identity(mid))
            floored=pressure and not leppa and charge==int(ledger[index])+1
            failed=charge>ledger[index] and not floored
            record('public-opponent-PP-charge-exceeds-source-max',failed,slot=slot,move=index,**({'pressure_floor':True}if floored else{}))
            if not failed:ledger[index]=max(0,int(ledger[index])-charge)
        if int(physical.status[0,foe,slot])==4:
            try:
                counter=live._physical_toxic_counter(detached.view['mon_features']['toxic_stage'][0,public])
                physical=physical._replace(status_counter=tail._put(physical.status_counter,(0,foe,slot),counter))
                record('PUBLIC_TOXIC_STAGE_INVALID',False,slot=slot)
            except ValueError as error:record(getattr(error,'kind',str(error)),True,slot=slot)
    active=int(physical.active[0,foe]);active_public=[p for p,v in assignment.items()if v==active]
    record('sampled-active-public-join-unavailable',len(active_public)!=1)
    if len(active_public)==1:
        try:
            counter=live._physical_protect_counter(detached.view['mon_features']['stall_counter'][0,active_public[0]])
            physical=physical._replace(protect_counter=tail._put(physical.protect_counter,(0,foe,active),counter))
            record('PUBLIC_PROTECT_STREAK_INVALID',False)
        except ValueError as error:record(getattr(error,'kind',str(error)),True)
    else:diagnostics.append(dict(kind='PUBLIC_PROTECT_STREAK_INVALID',status='NOT_EVALUABLE',fatal=True,reason='Actual active public join unavailable'))
    host=isinstance(physical.hp,np.ndarray)   # a host-built world keeps NumPy until its one transfer
    return physical._replace(pp=pp if host else j.asarray(pp),hp=hp if host else j.asarray(hp),
        transform_pp=saved_pp if host else j.asarray(saved_pp)),assignment,active,failures


def _downstream_unknowns(diagnostics,reason):
    for kind in ('OWN_MAPPER_FIELDS','PUBLIC_FOE_SLOT_CARRIES','PUBLIC_SLEEP_WORLD_POSTERIOR','FINAL_PUBLIC_CARRY'):
        if not any(row['kind']==kind for row in diagnostics):
            diagnostics.append(dict(kind=kind,status='NOT_EVALUABLE',fatal=True,reason=reason))


def _host_arrays(seed,key):
    """empty_state(1, seed=seed) on the host: the cached constant template and this seed's key (world_keys, computed for all of
    a root's worlds in one call by sample()). The seed is checked as empty_state checks it, and map_spec calls this builder where
    empty_state would run, so a bad seed refuses with the same error at the same point."""
    if type(seed) is not int or not 0<=seed<2**32:raise ValueError('seed must be an unsigned 32-bit integer')
    arrays=states._empty_arrays()
    if key is None:key=states.world_keys([seed])[0]
    arrays['keys']=np.array(key,np.uint32).reshape(arrays['keys'].shape)
    return arrays


def _set_posteriors(inputs,root):
    """The root's set posteriors (set_posterior.posterior over its owning lines and the belief view the start sampler filters
    with), computed once per root and shared by its worlds."""
    if inputs.joint_plan is not None:
        return inputs.joint_plan.posts
    def compute():
        context=root.context
        view=player_belief_view_from_payload(context.observation.metadata.get('belief_view'))
        if view is None:raise ValueError('PUBLIC_SET_POSTERIOR_BELIEF_UNAVAILABLE')
        return set_posterior.posterior(inputs.lines,context.public_materialization_state.self_request,source=inputs.source.original,
            owner=view.self_slot,beliefs=view.opponent_pokemon,format_id=context.format_id,dex=inputs.catalog.dex,
            binding=inputs.source.binding_sha256)
    return _once(inputs,root,'set_posterior',compute,shared=True)


# The world prior: which belief the opponent's hidden team is drawn from. It changes the worlds only, never the root's
# encoding (the belief tokens stay as the model was trained, from the catalog's declared law).
# - archived: today's sampler, exactly: the catalog's declared law on revealed foes (the stage-1 uniform draw over the
#   hard-fact survivors times damage narrowing when it declares none) and a uniform random backline.
# - legacy: the stage-1 uniform draw times damage narrowing (law-off catalogs; under a law catalog use archived).
# - law3: the shared set-posterior law 3 (generator prior x hard facts x damage evidence, set_posterior_law_fold.HostFold)
#   on revealed foes, and the generator's backline: each hidden member drawn as the pinned generator draws it given the
#   team so far (a base by its tokens among the bases its team rules admit, a form, a variant by its generator weights;
#   determinization.GeneratorTeamRules), so no world holds an illegal team or a set of zero generator weight. Any catalog.
# - law3-uncapped: law3 with the earlier generator-weighted backline (species uniform over those of positive weight,
#   blind to the team rules), exactly: reproduces runs recorded as law3 before the team rules.
# - model: follow the archive: law3 when the catalog declares law 3, else the catalog's law as archived.
# - joint: the stage-2 joint team posterior (the constructor's joint generator), the catalog's law on revealed foes.
WORLD_PRIORS=('model','legacy','law3','law3-uncapped','joint','archived')
LAW3_PRIORS=('law3','law3-uncapped')


def check_world_prior(prior,catalog):
    """`prior` if the catalog can serve it (module comment above)."""
    if prior not in WORLD_PRIORS:raise ValueError(f'world prior must be one of {WORLD_PRIORS}, not {prior!r}')
    if prior=='legacy' and getattr(getattr(catalog,'masks',None),'set_posterior_law',None) is not None:
        raise ValueError('the legacy world prior serves law-off catalogs; archived reproduces a law catalog\'s worlds')
    return prior


def draws_as_archived(prior,catalog):
    """Whether `prior` draws exactly the archived worlds for this catalog: archived; model unless the catalog declares
    law 3; legacy (law-off catalogs only). A run record may omit such a prior."""
    declared=getattr(getattr(catalog,'masks',None),'set_posterior_law',None)
    return (check_world_prior(prior,catalog)=='archived' or (prior=='model' and declared!=3)
            or (prior=='legacy' and declared is None))


def _law(inputs):
    """The set-posterior law the worlds are drawn under (2 or 3), None for the stage-1 draw: the law the root's B2 catalog
    declares, but 3 under the law3 world priors and for a law-3 catalog under model (WORLD_PRIORS)."""
    declared=getattr(getattr(inputs.catalog,'masks',None),'set_posterior_law',None)
    if inputs.world_prior in LAW3_PRIORS:return 3
    if inputs.world_prior=='legacy':return None
    return declared


def _generator_backline(inputs):
    """Whether this root's random backline follows the generator prior: under law 3 drawn by a law3 or the model prior."""
    return inputs.world_prior in LAW3_PRIORS+('model',) and _law(inputs)==3


# Search-table pins: another pin's world source carries its verified pin (search_world_source.pin_of); a default source
# carries none, so every default lookup below takes exactly the path it took before pins existed.
from .search_world_source import pin_of,admit as admit_search_tables,PinRefusal


def _team_rules(source):
    from pokezero.determinization import generator_team_rules
    pin=None if source is None else pin_of(source)
    return generator_team_rules() if pin is None else generator_team_rules(pin.team_model_path)


def _world_axis(detached,source):
    """The detached root as the world sampler reads it. Default pin: unchanged. Another pin's registered world source: the B2
    belief mask indexes the ENCODER source's variants, so it is never read by position here; each revealed slot's world support
    is rebuilt as every variant of that species in the world source, and _revealed then keeps only those consistent with the
    public facts (revealed moves, ability, item, level). The law-3 posterior over that source supplies the weights."""
    if pin_of(source) is None:return detached
    view=dict(detached.view)
    species=np.asarray(view['species'])[0];present=np.asarray(view['present'])[0]
    mask=np.zeros((1,6,2),np.uint32)
    for slot in range(6):
        if not present[slot] or not 0<int(species[slot])<len(source.vocabulary['species']):continue
        universe=source.original.universe_for(source.vocabulary['species'][int(species[slot])])
        if universe is None or not universe.variants or len(universe.variants)>64:continue
        bits=(1<<len(universe.variants))-1
        mask[0,slot,0]=bits&0xffffffff;mask[0,slot,1]=bits>>32
    view['belief_mask']=mask
    return replace(detached,view=view)


def origin_document(body,source):
    """A world's origin document: `body` unchanged for the default pin; for another pin's registered world source, the pin's
    sha256 and the bound source's binding join it, so identical sampled teams never share an origin across pins."""
    pin=pin_of(source)
    if pin is None:return body
    return dict(body,search_tables=pin.sha256,world_source_binding=source.binding_sha256)


def backline_record(prior,catalog,source=None):
    """The random backline a run draws under `prior` for `catalog`, for its records (the server header, each response): {}
    unless the backline is generator-weighted (law3, law3-uncapped, model under a law-3 catalog); then backline 'capped' (the
    generator's team rules, with the pinned team model's sha256 as team_model_sha256) or 'uncapped'. law3 and model (law 3)
    drew the uncapped backline before the team rules and recorded no backline, so such a record is the uncapped draw."""
    declared=getattr(getattr(catalog,'masks',None),'set_posterior_law',None)
    if not(prior in LAW3_PRIORS or(prior=='model'and declared==3)):return{}
    if prior=='law3-uncapped':return dict(backline='uncapped')
    return dict(backline='capped',team_model_sha256=_team_rules(source).sha256)


def _backline(inputs,source):
    """The random backline's sampler arguments (determinization._sample_hidden_backline): the generator's draw under its
    team rules (law3, model under law 3), its weights alone (law3-uncapped), or the uniform draw ({})."""
    if not _generator_backline(inputs):return {}
    weights=dict(hidden_weights=_generator_weights(source if pin_of(source) is not None else source.original))
    return weights if inputs.world_prior=='law3-uncapped' else dict(weights,hidden_rules=_team_rules(source))


_GENERATOR_WEIGHTS={}


def _generator_weights(source):
    """The generator weights of every species of a bound source in source order (its K1 prior as floats), once per process
    and prior: the default source's by source hash, another pin's by its verified pin."""
    pin=pin_of(source)
    key=('pin',pin.sha256,pin.k1_prior_sha256) if pin is not None else ('default',getattr(source,'original',source).metadata.source_hash)
    if key not in _GENERATOR_WEIGHTS:
        _GENERATOR_WEIGHTS[key]={species:tuple(float(w) for w in row) for species,row in _k1_prior(source).items()}
    return _GENERATOR_WEIGHTS[key]


_K1_PRIORS={}


def _k1_prior(source):
    """The frozen K1 prior of a bound source: another pin's verified, immutable prior (search_world_source.bind); else the
    default source's (set_posterior_tables.k1_prior, hash-pinned), once per process."""
    pin=pin_of(source)   # a raw or unpinned source of a known non-default hash is refused here
    if pin is not None:return pin.k1_prior
    original=getattr(source,'original',source)   # a bound source, or (callers before pins) the randbat source itself
    key=original.metadata.source_hash
    if key not in _K1_PRIORS:
        from pokezero.set_posterior_tables import k1_prior
        _K1_PRIORS[key]=k1_prior(original)
    return _K1_PRIORS[key]


_PRIOR_DIGESTS={}


def _expected_law_digests(inputs):
    """(prior_sha256, law_sha256) a law snapshot for these inputs must carry: the world source's K1 prior and the law it
    is drawn under, bound to that source (set_posterior_law.law_sha256, as HostFold computes it)."""
    from pokezero import set_posterior_law as LAW
    pin=pin_of(inputs.source)
    key=('pin',pin.sha256) if pin is not None else ('default',inputs.source.original.metadata.source_hash)
    if key not in _PRIOR_DIGESTS:_PRIOR_DIGESTS[key]=LAW.prior_sha256(_k1_prior(inputs.source))
    prior=_PRIOR_DIGESTS[key]
    return prior,LAW.law_sha256(law=_law(inputs),prior_sha256=prior,source_binding=inputs.source.original.metadata.source_hash)


def check_law_state(inputs,state,owner):
    """A supplied owning law snapshot is admitted only for these worlds: the same owner, law and owning lines, and folded
    over exactly the world source's prior and law (prior_sha256 and law_sha256, both ways: neither pin's snapshot serves
    the other's worlds)."""
    if (state.get('owner')!=owner or state.get('law')!=_law(inputs)
            or state.get('game_sha256')!=game_lines_sha256(inputs.lines)):
        raise ValueError('the owning law snapshot belongs to a different world request')
    if (state.get('prior_sha256'),state.get('law_sha256'))!=_expected_law_digests(inputs):
        raise ValueError('the owning law snapshot was folded over another prior or law than these worlds')


def _law_posteriors(inputs,root):
    """The root's law posteriors for the world sampler (P6): the host fold of the shared law over the owning lines (the
    rows the belief tokens read), one determinization.LawPosterior per revealed foe of the root's belief view, keyed as the
    sampler looks them up, sharing one notes counter. Computed once per root and shared by its worlds."""
    def compute():
        from pokezero.determinization import LawPosterior,_normalize_species_id
        from pokezero.randbat import canonical_gen3_randbat_species_id
        from pokezero.set_posterior_law_fold import HostFold
        context=root.context
        view=player_belief_view_from_payload(context.observation.metadata.get('belief_view'))
        if view is None:raise ValueError('PUBLIC_SET_POSTERIOR_BELIEF_UNAVAILABLE')
        state=json.loads(inputs.law_state) if inputs.law_state is not None else None
        if state is None:
            fold=HostFold(source=inputs.source.original,dex=inputs.catalog.dex,prior=_k1_prior(inputs.source),
                owner=view.self_slot,law=_law(inputs),format_id=context.format_id,
                simulator_revision=context.public_materialization_state.belief_engine.simulator_revision)
            state=fold.state(inputs.lines)
        else:check_law_state(inputs,state,view.self_slot)
        notes=inputs.law_notes
        posts={}
        for belief in view.opponent_pokemon:
            row=state['rows'].get(canonical_gen3_randbat_species_id(belief.species))
            if row is not None:posts[_normalize_species_id(belief.species)]=LawPosterior.from_row(row,notes=notes)
        return dict(posts=posts,notes=notes,law_sha256=state['law_sha256'],rows=state['rows'])
    return _once(inputs,root,'set_posterior_law',compute,shared=True)


def _law_row(inputs,root,foes,diagnostics):
    """The non-fatal PUBLIC_SET_POSTERIOR_LAW row of one world: per revealed foe the law support size, the source variants
    the world drew and whether they lie in the support, and the root's sampler notes (unarrangeable draws, draws without a
    fixture). A root whose law the host fold cannot give is NOT_EVALUABLE."""
    try:law=_law_posteriors(inputs,root)
    except (ValueError,KeyError,IndexError,TypeError,AttributeError) as error:
        diagnostics.append(dict(kind='PUBLIC_SET_POSTERIOR_LAW',status='NOT_EVALUABLE',fatal=False,reason=str(error)));return
    from pokezero.randbat import canonical_gen3_randbat_species_id
    species=[]
    for key,row in law['rows'].items():
        drawn=next((_drawn_indices(inputs.source,mon) for mon in foes if canonical_gen3_randbat_species_id(getattr(mon,'species',''))==key),None)
        species.append(dict(species=key,support=sum(map(bool,row['support'])),reason=row['reason'],conflict=row['conflict'],
            drawn=None if drawn is None else list(drawn),in_support=None if not drawn else any(row['support'][i] for i in drawn)))
    outside=[row['species'] for row in species if row['in_support'] is False]
    diagnostics.append(dict(kind='PUBLIC_SET_POSTERIOR_LAW',status='TRIGGERED' if outside or law['notes'] else 'CLEAR',fatal=False,
        law_sha256=law['law_sha256'],drawn_outside_support=outside,notes=dict(law['notes']),species=species))


def _check_set_posterior(inputs,root,rows,diagnostics):
    """The reverse of the sampled-foe check, at root level: set_posterior's hard support must equal B2's public posterior
    (_revealed's eligible variants, `rows`) for every revealed foe species, as full variant identity (the source index, so
    Hidden Power type too), in both directions. A disagreement writes a TRIGGERED row with the species and the variants only
    one side holds; with SET_POSTERIOR_CHECK_FATAL every world of the root then refuses PUBLIC_SET_POSTERIOR_B2_DISAGREEMENT.
    Damage-excluded variants are a strict subset by design, so the hard support is compared, never the weighted one. Returns
    whether the two agree (the caller refuses)."""
    b2={set_posterior.species_key(name):tuple(index for index,_ in candidates) for slot,universe,candidates,gender,name in rows}
    posts=_set_posteriors(inputs,root);checked=set_posterior.two_way(posts,b2)
    bad=[key for key,post in checked.items() if post.refusals]
    if bad:
        ours=lambda key:{i for i,h in enumerate(posts[key].hard) if h} if key in posts else set()
        diagnostics.append(dict(kind=set_posterior.B2_DISAGREEMENT,status='TRIGGERED',fatal=SET_POSTERIOR_CHECK_FATAL,species=[dict(species=key,
            set_posterior_only=sorted(ours(key)-set(b2.get(key,()))),b2_only=sorted(set(b2.get(key,()))-ours(key))) for key in bad]))
    return not bad


def _drawn_indices(source,mon):
    """The source indices of the variants a sampled foe holds (its level, moves, ability and item): one, or several equal
    variants of two roles; () when the start cannot be joined to the source."""
    try:
        moves=sorted(canonical_move_id(x) for x in mon.moves);universe=source.original.universe_for(mon.species)
        return tuple(i for i,v in enumerate(universe.variants) if v.level==mon.level and sorted(canonical_move_id(x) for x in v.moves)==moves
            and normalize_id(v.ability or '')==normalize_id(mon.ability or '') and normalize_id(v.item or '')==normalize_id(mon.item or ''))
    except (AttributeError,KeyError,TypeError,ValueError):return ()


def _set_posterior_row(inputs,root,rows,foes,diagnostics):
    """The non-fatal PUBLIC_SET_POSTERIOR row of one world, for the replay: per revealed foe species set_posterior's hard and
    weighted support sizes, strikes admitted and refused by reason (off-model drops among them), the variants this world
    drew and their weight (0, a zero-weight draw: restrict's off-model fallback under the weighted draw, or a damage-excluded
    set under today's uniform draw; TRIGGERED, still non-fatal), and the root's provenance; then the
    two-way check when SET_POSTERIOR_CHECK. A posterior the root cannot give (no belief view) is NOT_EVALUABLE here unless
    the fatal check needs it."""
    try:posts=_set_posteriors(inputs,root)
    except (ValueError,KeyError,IndexError,TypeError,AttributeError) as error:
        diagnostics.append(dict(kind='PUBLIC_SET_POSTERIOR',status='NOT_EVALUABLE',fatal=False,reason=str(error)))
        if SET_POSTERIOR_CHECK and SET_POSTERIOR_CHECK_FATAL:raise
        return
    species=[]
    for key,post in posts.items():
        row=set_posterior.summary(post);row.pop('provenance')
        drawn=next((_drawn_indices(inputs.source,mon) for mon in foes if set_posterior.species_key(getattr(mon,'species',''))==key),None)
        row.update(drawn=None if drawn is None else list(drawn),drawn_weight=None if not drawn else max(post.weights[i] for i in drawn))
        species.append(row)
    zero=[row['species'] for row in species if row['drawn_weight']==0]
    record=dict(kind='PUBLIC_SET_POSTERIOR',status='TRIGGERED' if zero else 'CLEAR',fatal=False,
        drawn_by='set_posterior' if SET_POSTERIOR_DRAW else 'uniform',zero_weight_draws=zero,
        provenance=next((post.provenance for post in posts.values()),None),species=species,b2_agrees=None)
    diagnostics.append(record)
    if SET_POSTERIOR_CHECK:
        record['b2_agrees']=_check_set_posterior(inputs,root,rows,diagnostics)
        if not record['b2_agrees'] and SET_POSTERIOR_CHECK_FATAL:raise ValueError(set_posterior.B2_DISAGREEMENT)


def _literal_peer_species(physical, order, foe, vocab, *, target=None):
    """Restore exact physical tokens from the literal party in mapper order, including cosmetic Unown."""
    if len(order)!=6 or len(set(order))!=6:
        raise ValueError('ORACLE_TEAM_SPECIES_MISMATCH')
    species=np.array(physical.species[0,foe],copy=True)
    for slot,name in enumerate(order):
        mapped=normalize_id(vocab['species'][int(species[slot])])
        if target is not None and target not in (name,mapped):
            continue
        if mapped!=name:
            if mapped!=_engine_species_id(name):
                raise ValueError('ORACLE_TEAM_SPECIES_MISMATCH: '+name)
            species[slot]=live._lookup(vocab['species'],name)
    return physical._replace(species=tail._put(physical.species,(0,foe),species))


@jax.jit
def _oracle_struggling(state):
    from .state import usable_moves
    return ~usable_moves(state).any(axis=-1)


@jax.jit
def _oracle_request_mask(state, combat_table):
    """One small compiled request-mask call per materialized proposal, shared across roots and arms' vocabularies."""
    from types import SimpleNamespace
    from . import transition
    from .benchmark_device_selfplay import request_seats
    mask=transition.action_mask(state,SimpleNamespace(combat=combat_table)) & request_seats(state)[...,None]
    return mask,_oracle_struggling(state)


def _exact_peer(physical,inputs,world,foe,assignment):
    """Check the materialized roster against all six private entries, then install exact HP and base abilities."""
    from pokezero.determinization import _level_from_details, _gender_from_details
    from pokezero.foulplay_oracle import _hidden_power
    vocab=inputs.metadata['vocabulary']
    team={normalize_id(oracle.species(mon)):mon for mon in inputs.truth.team}
    order=tuple(map(normalize_id,world.party_species[f'p{foe+1}']))
    if len(team)!=6 or set(order)!=set(team):raise ValueError('ORACLE_TEAM_SPECIES_MISMATCH')
    if bool(physical.transformed[0,foe]):raise ValueError('ORACLE_TRANSFORMED_BASE_SET_UNAVAILABLE')
    hp=np.array(physical.hp[0,foe],copy=True)
    base=np.array(physical.base_ability[0,foe],copy=True)
    physical=_literal_peer_species(physical,order,foe,vocab)
    gender=np.array(physical.gender[0,foe],copy=True)
    shown={slot:int(inputs.root.view['hp_percent'][0,public]) for public,slot in assignment.items()}
    active=int(physical.active[0,foe])
    for slot,name in enumerate(order):
        mon=team[name];value,maximum,status=oracle.condition(mon)
        top=int(physical.max_hp[0,foe,slot])
        expected_gender={None:0,'N':0,'M':1,'F':2}[_gender_from_details(mon['details'])]
        if int(gender[slot]) not in ((-1,0) if expected_gender==0 else (expected_gender,)):
            raise ValueError('ORACLE_TEAM_GENDER_MISMATCH: '+name)
        gender[slot]=expected_gender
        if int(physical.level[0,foe,slot])!=(_level_from_details(mon['details']) or 100):
            raise ValueError('ORACLE_TEAM_LEVEL_MISMATCH: '+name)
        if mon['active']!=(slot==active) or maximum is not None and top!=maximum:
            raise ValueError('ORACLE_TEAM_ACTIVE_OR_MAX_HP_MISMATCH: '+name)
        if slot in shown:
            lo,hi=public_hp_bin(top,shown[slot])
            if not lo<=value<=hi:raise ValueError('ORACLE_TEAM_PUBLIC_HP_MISMATCH: '+name)
        stats=tuple(map(int,physical.stats[0,foe,slot,1:]))
        if stats!=tuple(mon['stats'][k] for k in oracle.STATS):raise ValueError('ORACLE_TEAM_STATS_MISMATCH: '+name)
        moves=[vocab['moves'][int(i)] for i in physical.moves[0,foe,slot] if int(i)]
        if [live._source_move(m) for m in moves]!=[live._source_move(m) for m in mon['moves']]:
            raise ValueError('ORACLE_TEAM_MOVES_MISMATCH: '+name)
        for literal in mon['moves']:
            if literal.startswith('hiddenpower'):
                at=(0,foe,slot)
                kind=normalize_id(vocab['types'][int(physical.hidden_power_type[at])])
                if not oracle.hp_matches(_hidden_power(literal),kind,int(physical.hidden_power_power[at])):
                    raise ValueError('ORACLE_TEAM_HIDDEN_POWER_MISMATCH: '+name)
        if int(physical.item[0,foe,slot])!=live._lookup(vocab['items'],mon['item']):raise ValueError('ORACLE_TEAM_ITEM_MISMATCH: '+name)
        if value and int(physical.status[0,foe,slot])!=oracle.STATUS[status]:raise ValueError('ORACLE_TEAM_STATUS_MISMATCH: '+name)
        if mon.get('ability') and int(physical.ability[0,foe,slot])!=live._lookup(vocab['abilities'],mon['ability']):
            raise ValueError('ORACLE_TEAM_ABILITY_MISMATCH: '+name)
        base[slot]=live._lookup(vocab['abilities'],mon.get('baseAbility') or mon['ability'])
        hp[slot]=value
    updates=dict(hp=hp,base_ability=base,gender=gender)
    return physical._replace(**{key:tail._put(getattr(physical,key),(0,foe),value) for key,value in updates.items()})


def _range_fact(inputs, root, compute, *args):
    """Each producer here reads only this capture and has one argument set per range."""
    if not inputs.reuse_materialization_facts:
        return compute(*args)
    key = (compute, id(root)) + _memo_scope(inputs)
    if inputs.experimental_public_level_worlds:key+=('experimental_public_level_worlds',)
    if key not in inputs.memo:
        # Publish only a successful result. A refused slot leaves later slots free to retry.
        inputs.memo[key] = compute(*args)
    return inputs.memo[key]


def _project_effects(payload, tail_facts, lines, detached, owner):
    """Build the public mapper's read-only input and the facts restored after mapping."""
    projected, sleepers = _defer_sleep(payload)
    projected = tail.defer_substitutes(projected, tail_facts['fresh_substitutes'])
    projected, yawns = _defer_yawn(projected, lines)
    own_rooted = _rooted_agreement(projected, detached, owner)
    projected, own_meanlook, wrapped = _defer_traps(projected, owner)
    projected, foe_meanlook = _defer_foe_meanlook(projected, owner)
    return projected, sleepers, yawns, own_rooted, own_meanlook, wrapped, foe_meanlook


def bind_attract_sources(physical):
    """The world's last state change: the source of every ATTRACT bit, bound by attract_world_source to the opposing
    active (it refuses by name where an infatuation faces a fainted opposing active). The same at both revisions."""
    return attract_world_source.bind_state(physical)


def map_protocol_world(root,start,*,inputs,seed,key,diagnostics):
    """materialize_protocol's mapping on its real path: the world, or the mapper's refusal RAISED (EngineWorldUnsupported
    from battle_spec_from_payload, and every other prerequisite error). materialize_protocol calls this and turns a
    raised refusal into a refusal-bearing ProtocolWorld; ``diagnostics`` is its list, appended to here."""
    detached=inputs.root;catalog=inputs.catalog;metadata=inputs.metadata;owner=detached.address.owner;foe=1-owner
    if root.address!=detached.address or root.owner_lines_sha256!=_once(inputs,root,'prefix',lambda:hashlib.sha256(''.join(x+'\n'for x in inputs.lines).encode()).hexdigest()):
        raise ValueError('same genuine owning prefix/address required')
    if catalog.source.source_hash!=root.context.public_materialization_state.belief_engine.set_source.metadata.source_hash:
        raise ValueError('same public source namespace required')
    from . import public_opponent_levels as public_levels
    public_levels.check_mode(inputs.experimental_public_level_worlds)
    if inputs.experimental_public_level_worlds and (inputs.truth is not None or inputs.condition is not None):
        raise ValueError('experimental public level worlds do not support oracle requests')
    state=root.context.public_materialization_state
    tail_facts=_once(inputs,root,'tail_facts',lambda:tail.facts(root,state.self_request,inputs.lines))
    removed=_once(inputs,root,'removed',lambda:_removed_items(root.materialization_payload,detached,metadata,inputs.lines))
    diagnostics.extend(preflight_checks(root.materialization_payload,removed))
    _preflight(root.materialization_payload,removed)
    projected,sleepers,yawns,own_rooted,own_meanlook,wrapped,foe_meanlook = _range_fact(
        inputs,root,_project_effects,root.materialization_payload,tail_facts,inputs.lines,detached,owner)
    origins=_once(inputs,root,'origins',lambda:_sleep_origins(inputs.lines,simulator_revision=state.belief_engine.simulator_revision))
    law=_law(inputs)
    # Under the law the root's public posterior is the law's (its ladder can fall back to the pool, past a zero or
    # law-emptied legacy mask): _revealed keeps its view checks without the legacy refusals (device_public_worlds #9).
    foes=unpack_team(start.player_teams[f'p{foe+1}'])
    if inputs.truth is None:
        rows=_once(inputs,root,'revealed',lambda:tuple(public_worlds._revealed(_world_axis(detached,inputs.source),inputs.source,law=law is not None,
            **(dict(experimental_public_level_worlds=True) if inputs.experimental_public_level_worlds else {}))),shared=True)
    if inputs.truth is not None:
        if start!=inputs.truth.start:raise ValueError('ORACLE_TEAM_START_MISMATCH')
    elif law is not None:
        _law_row(inputs,root,foes,diagnostics)   # the law replaces the stage-1 draw and its checks
        # The sampled foe's set lies in the law's support (the sampler draws only there), not the legacy candidates.
        from pokezero.determinization import _normalize_species_id
        posts=_law_posteriors(inputs,root)['posts']
        for mon in foes:
            post=posts.get(_normalize_species_id(mon.species))
            if post is not None and not any(post.support[i] for i in _drawn_indices(inputs.source,mon)):
                raise ValueError('sampled-foe-outside-b2-public-posterior')
    else:
        if SET_POSTERIOR_DRAW or SET_POSTERIOR_CHECK:_set_posterior_row(inputs,root,rows,foes,diagnostics)
        revealed={normalize_id(name):candidates for slot,universe,candidates,gender,name in rows}
        for mon in foes:
            candidates=revealed.get(normalize_id(mon.species))
            if candidates is None:continue
            move_key=lambda xs:tuple(sorted(live._source_move(x)for x in xs))
            if not any(v.level==mon.level and move_key(v.moves)==move_key(mon.moves)
                    and normalize_id(v.ability or '')==normalize_id(mon.ability or '')
                    and normalize_id(v.item or '')==normalize_id(mon.item or '')for index,v in candidates):
                raise ValueError('sampled-foe-outside-b2-public-posterior')
    # All source/prior membership checks above use the ORIGINAL pinned draw.
    # Only now derive a separate physical start; the posterior and calculator stay pinned.
    source_start=start
    if inputs.experimental_public_level_worlds:
        observed_levels=_once(inputs,root,'public_opponent_levels',lambda:public_levels.checked_levels(
            rows,detached.view['level'],owner=owner,source=inputs.source.original,
            lines=inputs.lines,payload=root.materialization_payload),shared=True)
        start,changes=public_levels.physical_start(start,owner=owner,source=inputs.source.original,
            rows=rows,levels=observed_levels)
        diagnostics.append(dict(kind='EXPERIMENTAL_PUBLIC_LEVEL_WORLDS',status='CLEAR',fatal=False,
            changes=list(changes),warning=public_levels.WARNING))
    state=root.context.public_materialization_state
    own_names=tuple(normalize_id(metadata['vocabulary']['species'][int(x)])for x in detached.own['species'])
    own_key=f'p{owner+1}'
    sampled_names=tuple(normalize_id(mon.species)for mon in unpack_team(start.player_teams[own_key]))
    teams=dict(start.player_teams)
    teams[own_key]=request_ordered_packed(teams[own_key],sampled_names,own_names)
    start=replace(start,player_teams=teams)
    world=battle_spec_from_payload(projected,start,dex=catalog.dex,approximate_sleep_turns=False,
        approximate_substitute_health=False,approximate_partial_trap_turns=False,approximate_hidden_duration_volatiles=False,removed_item_species=removed,
        transformed_slots=_range_fact(inputs,root,transform_facts.public_slots,detached.public,metadata['vocabulary']),
        simulator_revision=state.belief_engine.simulator_revision,
        replay_rules=tail.replay_rules_of(state.belief_engine.simulator_revision))
    if any(len(x.pokemon)!=6 for x in (world.spec.side_one,world.spec.side_two)):raise ValueError('full-source-six-world-required')
    mood=[]
    for seat in ('p1','p2'):
        values=[]
        for member in start.player_teams[seat].split(']'):
            value=member.split('|')[11];values.append(255 if value==''else int(value))
        mood.append(tuple(values))
    mapped_names=tuple(normalize_id(x)for x in world.party_species[f'p{owner+1}'])
    if own_names!=mapped_names:raise ValueError('same-own-request-physical-order-required')
    mood[owner]=tuple(map(int,detached.own['happiness']))
    mapping_spec,cursors=tail.mapping_spec(world.spec,tail_facts['replacement'])
    # Current party order: our members are numbered as our request lists them, which is Showdown's current side.pokemon
    # order, so ours is the identity; theirs is replayed from the whole public history over this world's sampled party.
    switched_in=_once(inputs,root,'party_history',lambda:party_orders.host_public_history(inputs.lines))
    orders=[None,None];orders[owner]=tuple(range(party_orders.PARTY_SIZE))
    orders[foe]=party_orders.host_history_order(switched_in[foe],world.party_species[f'p{foe+1}'])
    mapped=map_spec(mapping_spec,metadata=metadata,dex=catalog.dex,seed=seed,party_order=tuple(orders),cursors=cursors,
        transform_last_moves=tuple(projected['sides'][seat].get('lastUsedMove','') for seat in ('p1','p2')),
        turn=root.materialization_payload['turn'],active_turns=_once(inputs,root,'chronology',lambda:_chronology(inputs.lines)),
        active_move_actions=_once(inputs,root,'active_move_actions',lambda:active_move_actions_from_lines(inputs.lines)),
        stockpile_layers=_once(inputs,root,'stockpile_layers',lambda:stockpile_layers_from_lines(inputs.lines)),
        happiness=tuple(mood),held_volatiles=True,
        arrays=(lambda:_host_arrays(seed,key)) if HOST_WORLDS else None,live_types=True)
    if mapped.state is None:
        _downstream_unknowns(diagnostics,'Typed mapper refused: '+repr(mapped.refusals))
        return ProtocolWorld(None,None,mapped.refusals,mapper_diagnostics=tuple(diagnostics))
    physical=tail.restore(mapped.state,world.spec,cursors,tail_facts,metadata=metadata,checks=diagnostics)
    if (receive := _stock_world.receive) is not None:
        _stock_world.receive = None
        receive(mapped.state)
    physical=_write_held_counts(physical,yawns,_range_fact(inputs,root,_perish_counts,inputs.lines))
    encored=_mapped_encores(physical)   # read before the own update, which writes our own (zero) clock
    maximum_pp={live._source_move(metadata['vocabulary']['moves'][int(mid)]):int(metadata['moves'][int(mid)]['pp'])*8//5 for row in detached.own['moves'] for mid in row if mid}
    from pokezero.own_moves import pressure_species
    own=dict(detached.own);own['pp']=np.asarray(_once(inputs,root,'own_pp',lambda:own_pp_carry(inputs.lines,state.self_request,maximum_pp,transform_base=True,
        simulator_revision=state.belief_engine.simulator_revision,pressure_species=pressure_species(inputs.source.original))[0]),np.int32)
    if bool(own['transformed']):
        from .phase_d_transform import donor_slot,check_donor
        at=int(own['active']);d=donor_slot(physical.species[0,foe],own['transform_species'])
        donor=transform_facts.donor_values(physical._asdict(),foe,d)
        check_donor(own['moves'][at],own['hidden_power_type'][at],own['hidden_power_power'][at],
            donor['moves'],*donor['hidden'],metadata['vocabulary']['moves'])
        for name in ('stats','ability'):
            own[name]=np.array(own[name],copy=True)
        own['stats'][at,1:]=donor['stats']
        own['ability'][at]=donor['ability']
        for name in ('transformed','transform_species','transform_stats','transform_moves','transform_hidden_power'):
            if not np.array_equal(np.asarray(getattr(physical,name))[0,owner],own[name]):
                raise ValueError('own-request-mapper-disagreement:'+name)
    own=_own_live_types(own,physical,owner)
    # Exact facts were read from the owning packet by B2's detached root.
    # Check all mapper-provided literal own fields before preserving the
    # complete own packet state (including exact private request flags).
    failures=[]
    for name in ('species','level','hp','max_hp','stats','moves','item','ability'):
        actual=np.asarray(getattr(physical,name))[0,owner];expected=own[name]
        fail=not np.array_equal(actual,expected)
        if fail and name=='species':
            # The mapper writes the engine id (engine_world._engine_species_id collapses Unown letters); B2 keeps the
            # request's forme. Equal after the same collapse: the own update below writes B2's literal forme.
            engine=lambda xs:[_engine_species_id(normalize_id(metadata['vocabulary']['species'][int(x)]))for x in xs]
            fail=engine(actual)!=engine(expected)
        kind='own-request-mapper-disagreement:'+name
        diagnostics.append(dict(kind=kind,status='TRIGGERED' if fail else 'CLEAR',fatal=True))
        if fail:failures.append(kind)
    diagnostics.append(dict(kind='OWN_MAPPER_FIELDS',status='TRIGGERED' if failures else 'CLEAR',fatal=True))
    pp_fail=not np.array_equal(np.asarray(physical.pp)[0,owner],own['pp'])
    diagnostics.append(dict(kind='own-request-mapper-disagreement:pp',status='TRIGGERED' if pp_fail else 'CLEAR',fatal=False,
        source='LATEST_OWN_ACTIVE_REQUEST_PLUS_PUBLIC_POST_SNAPSHOT_COSTS',
        entries=[dict(slot=int(a),move=int(b),mapped=int(physical.pp[0,owner,a,b]),carried=int(own['pp'][a,b])) for a,b in zip(*np.where(np.asarray(physical.pp)[0,owner]!=own['pp']))]))
    if not failures:
        updates={name:tail._put(getattr(physical,name),(0,owner),np.asarray(own[name]))
            for name in public_worlds.OWN_MON_FIELDS+public_worlds.OWN_SIDE_FIELDS}
        physical=physical._replace(**updates)
    # A known public PP charge subtracts from sampled source max; no
    # unknown peer-private ledger or exact HP history is synthesized.
    hp_rng=random.Random(seed)
    physical,assignment,active,foe_failures=_carry_public_foe(physical,detached,metadata,world,foe,hp_rng,diagnostics,
        pressure=_range_fact(inputs,root,_own_pressure,detached,metadata),
        leppa=_range_fact(inputs,root,_leppa_side,inputs.lines,foe))
    failures.extend(foe_failures)
    diagnostics.append(dict(kind='PUBLIC_FOE_SLOT_CARRIES',status='TRIGGERED' if foe_failures else 'CLEAR',fatal=True))
    base_abilities={(side,normalize_id(mon.species)):normalize_id(mon.ability or '') for side in (0,1) for mon in unpack_team(start.player_teams['p'+str(side+1)])}
    try:physical,_=_restore_sleep(physical,detached,metadata,sleepers,origins,hp_rng,base_abilities,diagnostics=diagnostics)
    except (ValueError,KeyError,IndexError,TypeError) as error:
        failures.append(str(error));diagnostics.append(dict(kind='PUBLIC_SLEEP_WORLD_POSTERIOR',status='TRIGGERED',fatal=True,reason=str(error)))
    else:diagnostics.append(dict(kind='PUBLIC_SLEEP_WORLD_POSTERIOR',status='CLEAR',fatal=True,applicability='CURRENT_SLEEP' if sleepers else 'NO_CURRENT_SLEEP'))
    try:physical=_write_encores(physical,encored,_once(inputs,root,'encore_facts',lambda:_encore_facts(inputs.lines)) if encored else (None,None),
        seed,replacement=tail_facts['replacement'] is not None,owner=owner,simulator_revision=state.belief_engine.simulator_revision)
    except ValueError as error:failures.append(str(error))
    # Traps with no public clock in the payload: our Mean Look link, and each side's partial trap (drawn per world).
    try:
        physical=_write_own_meanlook(physical,detached,own_meanlook,owner)
        physical=_write_foe_meanlook(physical,detached,foe_meanlook,owner)
        wrap_facts=_once(inputs,root,'wrap_facts',lambda:_wrap_facts(inputs.lines),shared=True)
        _wrap_agreement(wrap_facts,wrapped,detached,owner)
        from .phase_d_wrap_source import inactive_sources
        sources=inactive_sources(physical,wrapped,wrap_facts,lines=inputs.lines,request=state.self_request,detached=detached,
            metadata=metadata,assignment=assignment,owner=owner,replacement=tail_facts['replacement'])
        physical=_write_wraps(physical,wrapped,wrap_facts,seed,sources=sources)
    except ValueError as error:
        failures.append(str(error))
        if wrapped:diagnostics.append(dict(kind='PUBLIC_WRAP_WORLD_POSTERIOR',status='TRIGGERED',fatal=True,reason=str(error)))
    else:
        if wrapped:diagnostics.append(dict(kind='PUBLIC_WRAP_WORLD_POSTERIOR',status='CLEAR',fatal=True,
            supports={side:list(wrap_support(wrap_facts[side]['k'])) for side in wrapped},
            drawn={side:int(physical.partial_trap_counter[0,side,int(physical.active[0,side])]) for side in wrapped}))
    if tail_facts['replacement'] is None and ((state.self_request.get('active')or[{}])[0]).get('trapped'):
        # A known request trap must be this world's own: the device's root mask (ability traps, Mean Look's link,
        # Ingrain, a charge) allows no switch. maybeTrapped accepts either outcome (it leaks nothing).
        from types import SimpleNamespace
        from . import combat,transition
        mask=np.asarray(transition.action_mask(physical,SimpleNamespace(combat=combat.from_metadata(metadata))))[0,owner]
        fail=bool(mask[4:].any())
        diagnostics.append(dict(kind='OWN_REQUEST_TRAP_REPRODUCED',status='TRIGGERED' if fail else 'CLEAR',fatal=True))
        if fail:failures.append('OWN_REQUEST_TRAP_NOT_REPRODUCED')
    elif tail_facts['replacement'] is None and (own_meanlook or own_rooted or owner in wrapped and bool(np.asarray(partially_trapped(_device(physical)))[0,owner])):
        # The other direction for a trap written on our active: Showdown traps it (tryTrap: trapped = true) and its
        # request shows `trapped` whenever we have a living bench to switch to (getMoveRequestData's canSwitchIn).
        at=int(physical.active[0,owner])
        if any(int(physical.hp[0,owner,k])>0 for k in range(6) if k!=at):failures.append('OWN_TRAP_REQUEST_DISAGREEMENT')
    if failures:raise ValueError(failures[0])
    if inputs.truth is not None:
        physical=_exact_peer(physical,inputs,world,foe,assignment)
    elif inputs.condition is not None and inputs.condition.required_species is not None:
        order=tuple(map(normalize_id,world.party_species[f'p{foe+1}']))
        physical=_literal_peer_species(physical,order,foe,metadata['vocabulary'],target=inputs.condition.required_species)
    host=isinstance(physical.hp,np.ndarray)
    carry=(states._rebase_host if host else states._rebase)(detached,assignment,active,state=physical)
    if bool(np.asarray(physical.transformed).any()):
        from types import SimpleNamespace
        from . import constructor_worlds as completion
        facts=_once(inputs,root,'transform_line_facts',lambda:completion.line_facts(inputs.lines,owner))
        tables=SimpleNamespace(move_names=metadata['vocabulary']['moves'],simulator_revision=state.belief_engine.simulator_revision)
        physical=completion.fix_copied_pp(physical,owner,facts,tables)
        carry=completion.fill_copied_pp(physical,carry,owner,facts,tables)
        physical=_transform_history(physical,detached,metadata)
    if inputs.condition is not None:
        from . import combat,constructor_worlds as completion
        facts=_once(inputs,root,'transform_line_facts',lambda:completion.line_facts(inputs.lines,owner),shared=True)
        # Completion installs the public recharge counter before pricing. Copied PP was completed above.
        physical=completion.fix_recharge(physical,facts)
        table=_once(inputs,root,'oracle_combat',lambda:combat.from_metadata(metadata),shared=True)
        mask,struggling=map(np.asarray,_oracle_request_mask(physical,table))
        oracle.check_materialized(inputs.condition.action,physical,foe,metadata['vocabulary'],mask[0,foe],struggling[0,foe])
    # After every repair: the own update writes our volatile, and tail.restore puts a fainted cursor back over the
    # mapper's storage cursor. An infatuation facing a fainted active refuses (source unknown until full history).
    physical=bind_attract_sources(physical)
    diagnostics.append(dict(kind='FINAL_PUBLIC_CARRY',status='CLEAR',fatal=True))
    body=dict(schema=SCHEMA,prefix=root.owner_lines_sha256,address=vars(root.address),seed=seed,
        public_source=catalog.source.source_hash,sampled_teams=dict(start.player_teams))
    if inputs.experimental_public_level_worlds:
        body.update(experimental_public_level_worlds=True,source_teams=dict(source_start.player_teams))
    body=origin_document(body,inputs.source)
    digest=hashlib.sha256(json.dumps(body,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    if inputs.batch_host_states and host and type(physical) is BattleState and all(
            type(leaf) is np.ndarray and leaf.dtype in _STATE_DTYPES for leaf in physical):
        return _UnplacedWorld(physical,carry,(),world,digest,tuple(diagnostics))
    return ProtocolWorld(_device(physical) if host else physical,_device_carry(carry) if host else carry,(),world,digest,tuple(diagnostics))


def materialize_protocol(root,start,*,inputs,seed,key=None):
    """Typed mapping of the owning root and either a sampled start or an explicit oracle roster."""
    if type(root)is not PublicRoot or type(start)is not BattleStartOverride or type(inputs)is not ProtocolInputs:
        raise ValueError('typed genuine public root/start/protocol inputs required')
    held=getattr(inputs.root,'source_binding_sha256',None);bound=getattr(inputs.source,'binding_sha256',None)
    if (held is not None and bound is not None and held!=bound) or (pin_of(inputs.source) is not None and (held is None or held!=bound)):
        raise live.Refusal('SAME_PUBLIC_ROOT_SOURCE_BINDING_REQUIRED')
    admit_search_tables(inputs.source,catalog=inputs.catalog,world_prior=inputs.world_prior,joint_plan=inputs.joint_plan,
        law_state=inputs.law_state,truth=inputs.truth,condition=inputs.condition,
        experimental_public_level_worlds=inputs.experimental_public_level_worlds)
    detached=inputs.root;catalog=inputs.catalog;metadata=inputs.metadata;owner=detached.address.owner;foe=1-owner
    diagnostics=[]
    try:
        return map_protocol_world(root,start,inputs=inputs,seed=seed,key=key,diagnostics=diagnostics)
    except EngineWorldUnsupported as error:
        _downstream_unknowns(diagnostics,'Original public mapper refused: '+error.reason)
        return ProtocolWorld(None,None,('original-public-mapper:'+error.reason,),mapper_diagnostics=tuple(diagnostics))
    except (ValueError,KeyError,IndexError,TypeError)as error:
        _downstream_unknowns(diagnostics,'Preceding production prerequisite refused: '+str(error))
        return ProtocolWorld(None,None,(str(error),),mapper_diagnostics=tuple(diagnostics))


def _carried_root(public,detached,lines,metadata,*,pressure_species):
    # pressure_species: the bound world source's always-Pressure species (own_moves.pressure_species(source.original)).
    maximum={live._source_move(metadata['vocabulary']['moves'][int(mid)]):int(metadata['moves'][int(mid)]['pp'])*8//5 for row in detached.own['moves'] for mid in row if mid}
    materialized=public.context.public_materialization_state
    carried,saved=own_pp_carry(lines,materialized.self_request,maximum,transform_base=True,
        simulator_revision=materialized.belief_engine.simulator_revision,pressure_species=pressure_species)
    own={**detached.own,'pp':np.asarray(carried,np.int32)}
    if bool(own['transformed']):
        ledger=saved[int(own['active'])]
        if ledger is None:raise live.Refusal('OWN_TRANSFORM_EVIDENCE_DISAGREES')
        own['transform_pp']=np.asarray([pp for _,pp in ledger]+[0]*(4-len(ledger)),np.int32)
    return replace(detached,own=public_worlds._freeze(own))


def _transform_history(physical,detached,metadata):
    """A transformed side's last action indexes its current copy, except Transform itself (-1)."""
    from .phase_d_transform import restore_truant
    arrays={name:np.array(value,copy=True) for name,value in physical._asdict().items()}
    restore_truant(arrays,detached.public,metadata['vocabulary'])
    # restore_truant writes the copy's clock and the TRUANT volatile together; keep both (the step's before-move check
    # reads the volatile).
    physical=physical._replace(truant_loaf=j.asarray(arrays['truant_loaf']),volatile=j.asarray(arrays['volatile']))
    foe=1-detached.address.owner
    if not bool(physical.transformed[0,foe]):return physical
    slot=int(np.asarray(detached.public.active_slot)[0,foe]);move=int(np.asarray(detached.public.last_moves)[0,foe,slot])
    if move<=0:return physical
    at=int(physical.active[0,foe]);names=metadata['vocabulary']['moves']
    matches=[k for k,m in enumerate(physical.moves[0,foe,at]) if m and live._source_move(names[int(m)])==live._source_move(names[move])]
    index=-1 if live._source_move(names[move])=='transform' else matches[0] if len(matches)==1 else None
    if index is None:raise ValueError('PUBLIC_TRANSFORM_LAST_MOVE_UNAVAILABLE')
    if index>=0:move=int(physical.moves[0,foe,at,index])
    updates={name:tail._put(getattr(physical,name),address,value) for name,address,value in (
        ('last_action_kind',(0,foe),2),('last_action_index',(0,foe),index),('last_move',(0,foe,at),move))}
    if normalize_id(metadata['vocabulary']['items'][int(physical.item[0,foe,at])])=='choiceband':
        updates['choice_move']=tail._put(physical.choice_move,(0,foe,at),move if matches else 0)
    return physical._replace(**updates)


def diagnostic_inputs(public,detached,*,lines,metadata,pressure_species):
    """No sample/spec fabricated: current-source independent input checks.

    World-dependent statuses remain UNKNOWN until production supplies them.
    The caller must combine these with unchanged from_b2 raw checks and each
    actual world's refusals/mapper_diagnostics, never count nonfatal PP as a
    blocking refusal or infer CLEAR from an absent diagnostic row.
    """
    checks=list(tail.inspect_facts(public.context.public_materialization_state.self_request,public.materialization_payload,lines,
        simulator_revision=tail.simulator_revision(public))[0])
    try:_carried_root(public,detached,lines,metadata,pressure_species=pressure_species)
    except (ValueError,KeyError,IndexError,TypeError) as error:checks.append(dict(kind=str(error),status='TRIGGERED',fatal=True))
    else:checks.append(dict(kind='OWN_PP_EXACT_CARRY',status='CLEAR',fatal=False))
    try:removed=_removed_items(public.materialization_payload,detached,metadata,lines)
    except (ValueError,KeyError,IndexError,TypeError) as error:
        checks.append(dict(kind=str(error),status='TRIGGERED',fatal=True));removed={}
    # Positive removal facts remain independently usable behind a mutation
    # refusal; this does not waive the production mutation guard.
    try:independent_removals=_public_removals(detached,metadata)
    except (ValueError,KeyError,IndexError,TypeError):independent_removals=None
    for check in preflight_checks(public.materialization_payload,independent_removals):
        if (independent_removals is None and check['kind']=='public-materialization-blocker'
                and check.get('blockers') and all(str(x).startswith('item-state-removed:') for x in check['blockers'])):
            check={**check,'status':'NOT_EVALUABLE','reason':'Public removal facts unavailable; matching discharge cannot be evaluated'}
        checks.append(check)
    try:_defer_sleep(public.materialization_payload);_sleep_origins(lines,simulator_revision=public.context.public_materialization_state.belief_engine.simulator_revision)
    except (ValueError,KeyError,IndexError,TypeError) as error:checks.append(dict(kind=str(error),status='TRIGGERED',fatal=True))
    checks.append(dict(kind='PUBLIC_SLEEP_WORLD_POSTERIOR',status='NOT_EVALUABLE',fatal=True,reason='Requires actual sampled/effective ability and typed world slots; no surrogate world generated'))
    return tuple(checks)


def world_seeds(root,detached,game_lines,seed,index):
    """World `index`'s (world_seed, kernel_seed): sha256 over the run's seed, the battle, the game content of the owner's lines
    (game_lines = game_lines_sha256(lines), never the exact bytes: |t:| would make the same state draw different worlds in
    each run), the decision address and the index. world_seed drives the start sampler, kernel_seed everything after it."""
    identity=(SCHEMA,seed,root.context.battle_id,game_lines,detached.address.stream,detached.address.frame,detached.address.owner,index)
    digest=hashlib.sha256(json.dumps(identity,separators=(',',':')).encode()).digest()
    return int.from_bytes(digest[:8],'big'),int.from_bytes(digest[8:12],'big')


def sample(root,detached,*,lines,catalog,source,metadata,config,battle_id,seed,count,experimental_public_level_worlds=False):
    """Same public posterior draws and their prefix at all ladder budgets. The default search tables only: this seam names no
    world prior, and another pin's worlds need one (search_world_source.admit)."""
    if pin_of(source) is not None:raise PinRefusal('protocol.sample serves the default search tables only (it names no world prior)')
    from .public_opponent_levels import check_mode
    check_mode(experimental_public_level_worlds)
    if count not in (2,8,16,32,64):raise ValueError('declared2/8/16/32/64 world budget required')
    if detached.source_binding_sha256!=source.binding_sha256:
        raise live.Refusal('SAME_PUBLIC_ROOT_SOURCE_BINDING_REQUIRED')
    from pokezero.own_moves import pressure_species
    detached=_carried_root(root,detached,lines,metadata,pressure_species=pressure_species(source.original))
    return assemble((world_range(root,detached,start=0,stop=count,lines=lines,catalog=catalog,source=source,metadata=metadata,
        config=config,battle_id=battle_id,seed=seed,count=count,
        **(dict(experimental_public_level_worlds=True) if experimental_public_level_worlds else {})),),count=count)


@dataclass(frozen=True)
class WorldRange:
    """Worlds [start, stop), with global indices and one carried root's provenance.

    Completion may replace worlds in this range before assemble; it must retain
    the indices, seeds, diagnostics and binding. Empty ranges are allowed.
    """
    start:int
    stop:int
    binding:tuple
    root:object
    worlds:tuple
    seeds:tuple
    requested_worlds:int
    mapper_diagnostics:tuple
    law_notes:dict=field(default_factory=dict)
    joint_unarrangeable:int=0


def world_range_binding(root, detached, seed, game, joint_plan, *, truth=None, condition=None, world_prior='archived',
                        experimental_public_level_worlds=False):
    binding = (root.context.battle_id, root.owner_lines_sha256, detached.address,
               detached.source_binding_sha256, seed, game)
    from .public_opponent_levels import check_mode
    if check_mode(experimental_public_level_worlds):
        binding += (('experimental_public_level_worlds', True),)
    if joint_plan is not None:
        binding += (joint_plan.diagnostic['law_sha256'],)
    # Worlds drawn under another prior are another world set of the same root (archived keeps the binding it had).
    if world_prior != 'archived':
        binding += (('world_prior', world_prior),)
    # Oracle worlds (gpu_engine.phase_d_oracle) are a different world set of the same root.
    if truth is not None:
        binding += (truth.binding(),)
    if condition is not None:
        binding += (condition,)
    return binding


def validate_world_range_header(part, *, start, stop, count):
    if (type(part) is not WorldRange or any(type(value) is not int for value in
            (part.start, part.stop, part.requested_worlds))
            or (part.start, part.stop, part.requested_worlds) != (start, stop, count)
            or not 0 <= start <= stop <= count):
        raise ValueError('world range header does not match its bounds and budget')
    indices = tuple(range(start, stop))
    diagnostic_indices = tuple(row['world'] for row in part.mapper_diagnostics)
    if (len(part.seeds) != len(indices) or diagnostic_indices != indices
            or any(type(index) is not int for index in diagnostic_indices)):
        raise ValueError('world range seeds and diagnostic indices must align')


def world_range(root,detached,*,start,stop,lines,catalog,source,metadata,config,battle_id,seed,count,joint_plan=None,law_state=None,
                truth=None,condition=None,world_prior='archived',experimental_public_level_worlds=False,
                batch_host_states=False,reuse_materialization_facts=False,reuse_state_buffers=False):
    """Sample [start, stop) of an already carried root, without capture or B2 work.

    Use ProtocolConstructor.prepare_root to obtain the carried root. Each range
    owns its ProtocolInputs memo and batches its keys; the global world index
    determines both seeds independently of the range and total world budget.
    """
    from . import v5_public_world,public_opponent_levels
    public_opponent_levels.check_mode(experimental_public_level_worlds)
    if experimental_public_level_worlds and (truth is not None or condition is not None):
        raise ValueError('experimental public level worlds do not support oracle requests')
    if type(count)is not int or count not in (2,8,16,32,64):raise ValueError('declared2/8/16/32/64 world budget required')
    if type(start)is not int or type(stop)is not int or not 0<=start<=stop<=count:
        raise ValueError('world range must satisfy 0 <= start <= stop <= count')
    if detached.source_binding_sha256!=source.binding_sha256:
        raise live.Refusal('SAME_PUBLIC_ROOT_SOURCE_BINDING_REQUIRED')
    # Another pin's worlds: law 3 under a supported prior only, with no joint plan, encoder snapshot, oracle or level mode.
    admit_search_tables(source,catalog=catalog,world_prior=world_prior,joint_plan=joint_plan,law_state=law_state,truth=truth,
        condition=condition,experimental_public_level_worlds=experimental_public_level_worlds)
    joint_baseline = 0
    if joint_plan is not None:
        from pokezero.joint_serving import validate_plan
        validate_plan(joint_plan, root, detached, lines, source_hash=source.source_hash)
        # Each range starts from the same root diagnostics. Assembly restores
        # the offsets from earlier ranges in global world order.
        joint_plan = replace(joint_plan, diagnostic=dict(joint_plan.diagnostic))
        joint_baseline = joint_plan.diagnostic.get('unarrangeable', 0)
    inputs=ProtocolInputs(detached,tuple(lines),catalog,metadata,source,joint_plan=joint_plan,law_state=law_state,
                        truth=truth,condition=condition,world_prior=check_world_prior(world_prior,catalog),
                        experimental_public_level_worlds=experimental_public_level_worlds,
                        batch_host_states=batch_host_states,reuse_materialization_facts=reuse_materialization_facts)
    backline=_backline(inputs,source)
    pending=[]
    result=[];seeds=[];diagnostics=[];game=game_lines_sha256(lines)
    binding=world_range_binding(root,detached,seed,game,joint_plan,truth=truth,condition=condition,world_prior=world_prior,
        experimental_public_level_worlds=experimental_public_level_worlds)
    pairs=[world_seeds(root,detached,game,seed,index) for index in range(start,stop)]
    keys=states.world_keys([kernel for _,kernel in pairs]) if HOST_WORLDS else [None]*len(pairs)
    sampler_options = {}
    if reuse_materialization_facts and os.getenv('POKEZERO_SEARCH_REUSE_START_FACTS') == '1':
        # Each producer has one input set on this captured root. Keep draws and
        # posterior callbacks at their original per-world call sites.
        sampler_options['_start_fact'] = partial(_range_fact, inputs, root)
    for offset,(world_seed,kernel_seed) in enumerate(pairs):
        index=start+offset
        seeds.append(world_seed)
        try:
            joint = {}
            if joint_plan is not None and joint_plan.teams is not None:
                from pokezero.joint_serving import opponent_team
                joint['joint_opponent_team'] = lambda rng: opponent_team(joint_plan,index,
                    context=root.context,source=source.original,rng=rng)
            rng=random.Random(world_seed)
            def draw(required_species):
                return _gen3_randbat_belief_start_override_result(context=root.context,set_source=source.original,
                    rng=rng,team_size=6,canonicalize_revealed_variants=True,
                    **({} if required_species is None else dict(required_hidden_species=required_species)),
                    **(dict(set_posteriors=lambda:_law_posteriors(inputs,root)['posts']) if _law(inputs) is not None else
                       dict(set_posteriors=lambda:_set_posteriors(inputs,root)) if SET_POSTERIOR_DRAW else {}),**joint,
                    **({} if joint else backline),**sampler_options)
            def materialize(sampled):
                return v5_public_world.materialize(root,sampled,prepared=inputs,history=None,own_static=None,seed=kernel_seed,host_key=keys[offset])
            conditioning=[]
            if condition is not None:
                made,reason,check=oracle.condition_draw(draw,condition,materialize,fixed_team=bool(joint))
                conditioning.append(check)
            else:
                sampled,reason=(truth.start,None) if truth is not None else draw(None)
                made=materialize(sampled) if sampled is not None else None
            if made is None:
                # The ordinary sampler keeps its original diagnostic text; oracle worlds name their own source.
                label='Original public sampler unavailable: ' if condition is None and truth is None else 'Public world unavailable: '
                unknown=[];_downstream_unknowns(unknown,label+str(reason))
                made=ProtocolWorld(None,None,(reason or 'public-sampler-unavailable',),mapper_diagnostics=tuple(unknown))
            checks=list(made.mapper_diagnostics)+conditioning
            if joint_plan is not None:checks.append(dict(joint_plan.diagnostic))
            diagnostics.append(dict(world=index,checks=checks))
            result.append(states.World(index,made.state,made.public,made.refusals,kernel_seed,False))
            if isinstance(made,_UnplacedWorld):pending.append(offset)
        except (ValueError,KeyError,TypeError,IndexError)as error:
            unknown=[];_downstream_unknowns(unknown,'Production sample prerequisite refused: '+str(error))
            diagnostics.append(dict(world=index,checks=unknown))
            result.append(states.World(index,None,None,(str(error),),kernel_seed,False))
    if pending:
        if reuse_state_buffers and len(pending) == count == 32:
            _place_range_states(result,pending,reuse_state_buffers=True)
        else:
            _place_range_states(result,pending)
    joint_delta = 0 if joint_plan is None else joint_plan.diagnostic.get('unarrangeable', 0) - joint_baseline
    return WorldRange(start,stop,binding,detached,tuple(result),tuple(seeds),count,tuple(diagnostics),
                      law_notes=dict(inputs.law_notes), joint_unarrangeable=joint_delta)


def _offset_diagnostics(row, law_notes, joint_unarrangeable):
    checks = []
    for check in row['checks']:
        kind = check.get('kind')
        if law_notes and kind == 'PUBLIC_SET_POSTERIOR_LAW' and 'notes' in check:
            notes = law_notes + Counter(check['notes'])
            check = dict(check, notes=dict(notes), status='TRIGGERED')
        elif joint_unarrangeable and kind == 'PUBLIC_JOINT_POSTERIOR':
            check = dict(check, unarrangeable=check.get('unarrangeable', 0) + joint_unarrangeable)
        checks.append(check)
    return dict(row, checks=checks)


def merge_world_ranges(ranges,*,count):
    """Gather one root's disjoint ranges and cumulative diagnostics in index order.

    Reject gaps, overlaps, mixed roots/budgets and changed world ordering rather
    than silently dropping, duplicating or relabelling helper results.
    """
    ranges=tuple(ranges)
    if type(count)is not int or count not in (2,8,16,32,64):raise ValueError('declared2/8/16/32/64 world budget required')
    if not ranges or any(type(r)is not WorldRange for r in ranges):raise ValueError('WorldRange results required')
    for part in ranges:
        validate_world_range_header(part, start=part.start, stop=part.stop, count=count)
    ranges=sorted(ranges,key=lambda r:(r.start,r.stop));first=ranges[0];cursor=0
    worlds=[];seeds=[];diagnostics=[]
    law_notes = Counter()
    joint_unarrangeable = 0
    for part in ranges:
        if part.binding!=first.binding:raise ValueError('same root and world budget required')
        if cursor!=part.start:
            raise ValueError('world ranges must cover the budget exactly once')
        indices=tuple(range(part.start,part.stop))
        if tuple(w.index for w in part.worlds)!=indices:
            raise ValueError('world range indices must align')
        worlds.extend(part.worlds);seeds.extend(part.seeds);cursor=part.stop
        if law_notes or joint_unarrangeable:
            diagnostics.extend(_offset_diagnostics(row, law_notes, joint_unarrangeable) for row in part.mapper_diagnostics)
        else:
            diagnostics.extend(part.mapper_diagnostics)
        law_notes.update(part.law_notes)
        joint_unarrangeable += part.joint_unarrangeable
    if cursor!=count:raise ValueError('world ranges must cover the budget exactly once')
    return replace(first, start=0, stop=count, worlds=tuple(worlds), seeds=tuple(seeds),
                   mapper_diagnostics=tuple(diagnostics), law_notes=dict(law_notes), joint_unarrangeable=joint_unarrangeable)


def assemble(ranges,*,count):
    """Assemble the same world set as one serial range."""
    merged = merge_world_ranges(ranges, count=count)
    return live.WorldSet(merged.root, merged.worlds, merged.seeds, count, merged.mapper_diagnostics)
