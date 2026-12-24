"""Actual PUBLIC-only depth1 teacher orchestration, never an acting policy.

Two ORIGINAL posterior draws are shared by the entire legal root/reply grid.
Every cell uses the original hypothetical kernel and owning FULL folds. Unknown
positive mass refuses the whole label. Readiness here means source connection;
actual coverage is recorded and a D batch with no usable labels cannot train.
"""
from collections import Counter
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import jax
import jax.numpy as j
import numpy as np

from pokezero import v5_contract as c,v5_gumbel as g,v5_teacher_public_root as planner
from pokezero.live_protocol_actor import ActorContract,_mask_values,_vocab_sha
from pokezero.local_showdown import LocalShowdownConfig
from . import v5_collection as collection,v5_observation,transition
from . import v5_owning_history as capture,v5_public_world as worlds,v5_public_branch as branches
from pokezero.v5_run import MissingDependency

SCHEMA='pokezero.v5.actual_depth1_provider.v1'


def source_binding():
    """Portable source receipt; no model bytes or local paths enter it."""
    root=Path(__file__).resolve().parents[1]
    names=('gpu_engine/v5_depth1_provider.py','gpu_engine/v5_public_world.py',
        'gpu_engine/v5_public_branch.py','gpu_engine/v5_hypothetical_state.py',
        'gpu_engine/v5_hypothetical_profile.py','gpu_engine/v5_owning_history.py',
        'gpu_engine/v5_observation.py','gpu_engine/v5_model.py','gpu_engine/v5_collection.py',
        'gpu_engine/v5_selfplay.py','gpu_engine/v5_collection_data.py','gpu_engine/transition.py',
        'gpu_engine/engine_source_frame_witness.py','src/pokezero/v5_gumbel.py',
        'src/pokezero/v5_teacher_public_root.py','src/pokezero/v5_contract.py',
        'src/pokezero/determinization.py','src/pokezero/engine_world.py')
    values={name:hashlib.sha256((root/name).read_bytes()).hexdigest() for name in names}
    batch='gpu_engine/v5_hypothetical_batch.py'
    values[batch]=hashlib.sha256((root/batch).read_bytes()).hexdigest() if (root/batch).exists() else 'MISSING'
    return c._sha(dict(schema=SCHEMA,files=values))


@dataclass(frozen=True)
class DecisionContext:
    address:c.DecisionAddress
    source_frame_sha256:str
    public_observation:c.V5Observation
    raw_policy_logits:tuple[float,...]
    raw_public_value:float
    actor_archive_sha256:str
    opponent_archive_sha256:str
    history:capture.History|None
    own_static:worlds.OwnStatic|None
    battle_id:str
    battle_seed:int

    def __post_init__(self):
        if (type(self.address) is not c.DecisionAddress or type(self.public_observation) is not c.V5Observation
                or self.public_observation.address!=self.address or self.public_observation.view!='PUBLIC'):
            raise ValueError('same actual PUBLIC observation/address required')
        for value in (self.source_frame_sha256,self.actor_archive_sha256,self.opponent_archive_sha256):c._binding(value)
        logits=tuple(c._real(value,low=-float('inf'),high=float('inf')) for value in self.raw_policy_logits)
        if len(logits)!=9:raise ValueError('actual same-inference nine logits required')
        object.__setattr__(self,'raw_policy_logits',logits)
        object.__setattr__(self,'raw_public_value',c._real(self.raw_public_value,low=-1,high=1))
        if type(self.battle_id) is not str or not self.battle_id or type(self.battle_seed) is not int or not 0<=self.battle_seed<2**32:
            raise ValueError('literal original battle identity required')


@dataclass(frozen=True)
class Label:
    status:str
    improvement:c.RootImprovement|None
    refusal:str|None
    report:dict


@dataclass(frozen=True)
class GridCell:
    address:c.DecisionAddress
    world:int
    root_index:int
    root_action:int
    reply_action:int

    def __post_init__(self):
        if (type(self.address) is not c.DecisionAddress or type(self.world) is not int or self.world not in (0,1)
                or type(self.root_index) is not int or self.root_index<0
                or any(type(a) is not int or not 0<=a<9 for a in (self.root_action,self.reply_action))):
            raise ValueError('exact address/world/root/action/reply grid cell required')


# The appended ChanceInputs streams a step derives from its keys when absent (transition.step_with_chance: effect,
# shed_skin, W03b random_power, W13 residual_ties, W05 multihit, W08 delayed_accuracy, W06 lock_fatigue, W19 item_pick,
# W21 quick_claw and held_extra, W18 crit_third, W26 conversion_type, W27 bounce_accuracy, W25 caller_pick and metronome),
# so None is lawful for these fifteen only; the six original streams are required. A resumed suspended root replays its
# saved copies from its own state, not from here.
KEY_DERIVED_CHANCE=('effect','shed_skin','random_power','residual_ties','multihit','delayed_accuracy','lock_fatigue','item_pick','quick_claw','held_extra','crit_third','conversion_type','bounce_accuracy','caller_pick','metronome')


def grid_chance_shapes():
    """Name-keyed [1,...] shape of every ChanceInputs field; never zipped positionally against the fields."""
    return dict(draws=(1,2,12),phazing=(1,2),secondary=(1,2),sleep_talk=(1,2),entry_ties=(1,2),initial_tie=(1,),
        effect=(1,2,len(transition.EFFECT_BOUNDS)),shed_skin=(1,2),random_power=(1,2),
        residual_ties=(1,transition.RESIDUAL_TIES_COLUMNS),multihit=(1,2,transition.multihit_rules.MULTIHIT_WIDTH),
        delayed_accuracy=(1,2),lock_fatigue=(1,2),item_pick=(1,2),
        quick_claw=(1,),held_extra=(1,2,transition.held_rules.HELD_EXTRA_WIDTH),
        crit_third=(1,2,transition.crits.CRIT_THIRD_HITS),conversion_type=(1,2),bounce_accuracy=(1,2),
        caller_pick=(1,2),metronome=(1,2))


def check_grid_chance(chance):
    """One world's original chance block: every present field by name; a malformed or undeclared field refuses by name."""
    if type(chance) is not transition.ChanceInputs:raise ValueError('original chance block required')
    shapes=grid_chance_shapes()
    if tuple(shapes)!=transition.ChanceInputs._fields:
        undeclared=sorted(set(transition.ChanceInputs._fields)^set(shapes))
        raise ValueError('original B1 finite integer chance layout required: undeclared '+','.join(undeclared))
    for name in transition.ChanceInputs._fields:
        value=getattr(chance,name)
        if value is None and name in KEY_DERIVED_CHANCE:continue
        if getattr(value,'shape',None)!=shapes[name] or getattr(value,'dtype',None)!=j.int32:
            raise ValueError('original B1 finite integer chance layout required: '+name)


MIXED_CHANCE_PRESENCE='mixed-optional-chance-presence-across-grid-worlds'


def check_grid_chance_presence(chances):
    """One grid, one optional-stream presence: every world supplies, or every world key-derives, each appended stream.

    The batched executor stacks the worlds' blocks into one device tree (v5_hypothetical_batch._stack), where an array
    and None are different tree structures, and which worlds share a chunk depends on max_rows. The provider itself
    always supplies whole sampled blocks (label_batch: transition.sample_chance_inputs per world), so a mixed grid is
    outside its contract: it is refused here, by name, before any chunk exists, whatever the chunking or executor.
    Absent streams are never filled from another world's draws or from a saved bank.
    """
    patterns=[tuple(getattr(chance,name) is not None for name in KEY_DERIVED_CHANCE) for chance in chances]
    if len(set(patterns))>1:
        mixed=[name for index,name in enumerate(KEY_DERIVED_CHANCE) if len({p[index] for p in patterns})>1]
        raise ValueError(MIXED_CHANCE_PRESENCE+': '+','.join(mixed))


@dataclass(frozen=True)
class GridBatch:
    roots:tuple
    chance_inputs:tuple
    cells:tuple[GridCell,...]

    def __post_init__(self):
        for name in ('roots','chance_inputs','cells'):object.__setattr__(self,name,tuple(getattr(self,name)))
        if not self.roots or not self.cells or len(self.roots)!=len(self.chance_inputs):
            raise ValueError('nonempty explicit root/world grid and original chance per world required')
        if any(type(root) is not worlds.HypotheticalRoot for root in self.roots):raise ValueError('separate reviewed hypotheses required')
        first=self.roots[0];shared={};worlds_by_root={};seen=set()
        for root,chance in zip(self.roots,self.chance_inputs):
            if root.prepared is not first.prepared or root.history.catalog is not first.history.catalog:
                raise ValueError('one original prepared/catalog grid namespace required')
            address=root.root.address
            if address in shared and root.public is not shared[address]:raise ValueError('same world-independent public root carry required')
            shared[address]=root.public
            check_grid_chance(chance)
        check_grid_chance_presence(self.chance_inputs)
        for cell in self.cells:
            if type(cell) is not GridCell or cell.root_index>=len(self.roots):raise ValueError('typed in-bounds grid root index required')
            root=self.roots[cell.root_index]
            if cell.address!=root.root.address or cell.address.owner!=root.history.owner:raise ValueError('same owning root address required')
            if cell.root_index in worlds_by_root and worlds_by_root[cell.root_index]!=cell.world:raise ValueError('one world per root index required')
            worlds_by_root[cell.root_index]=cell.world
            key=(cell.address,cell.world,cell.root_action,cell.reply_action)
            if key in seen:raise ValueError('no duplicated required grid cell')
            seen.add(key)


@dataclass(frozen=True)
class GridChunk:
    cells:tuple[GridCell,...]
    model_indices:tuple[int,...]
    inputs:dict|None
    admitted:object
    refusals:tuple[tuple[str,...],...]
    diagnostics:object=()
    device_rows:int=0
    active_rows:int=0
    padding:int=0

    def __post_init__(self):
        object.__setattr__(self,'cells',tuple(self.cells));object.__setattr__(self,'model_indices',tuple(self.model_indices))
        object.__setattr__(self,'refusals',tuple(tuple(x) for x in self.refusals))
        mask=np.asarray(self.admitted)
        if (not self.cells or any(type(x) is not GridCell for x in self.cells) or mask.shape!=(len(self.cells),)
                or mask.dtype!=np.bool_ or len(self.refusals)!=len(self.cells)
                or self.model_indices!=tuple(map(int,np.flatnonzero(mask)))):
            raise ValueError('whole declared chunk and exact genuine-model row scatter required')
        if any(type(n) is not int or n<0 for n in (self.device_rows,self.active_rows,self.padding)):
            raise ValueError('literal actual execution row counts required')
        if self.active_rows>len(self.cells) or self.device_rows!=self.active_rows+self.padding:
            raise ValueError('exact actual active/device/padding row accounting required')
        if not self.model_indices:
            if self.inputs is not None:raise ValueError('no fabricated model inputs for refused cells')
        elif (type(self.inputs) is not dict or self.inputs.get('view')!='PUBLIC'
                or any(name not in self.inputs or self.inputs[name].shape[0]!=len(self.model_indices) for name in collection.MODEL_INPUTS)):
            raise ValueError('only genuine original public29 model rows required')


def _scalar_execute(batch,adapter,*,max_rows=128):
    """Correctness component only; real plan execution requires iter_execute.

    This exact grid boundary is shared with the fixed batched executor. There
    is no caller-supplied execution callback or readiness flag.
    """
    if type(batch) is not GridBatch:raise ValueError('exact GridBatch required')
    # Revalidate frozen declaration contents, as iter_execute does, so both executors refuse the same grids.
    batch=GridBatch(batch.roots,batch.chance_inputs,batch.cells)
    for cell in batch.cells:
        root=batch.roots[cell.root_index];choices=[None,None]
        choices[cell.address.owner]=cell.root_action;choices[1-cell.address.owner]=cell.reply_action
        try:
            step=branches.step(root,tuple(choices),chance_inputs=batch.chance_inputs[cell.root_index],hypothetical_profiles=True)
            rows=int(step.raw_frame is not None)
            if step.refusals:
                yield GridChunk((cell,),(),None,np.array([False]),(step.refusals,),step.diagnostics,rows,rows,0);continue
            appended=v5_observation.append_device(step.encoded[cell.address.owner],step.public[cell.address.owner],
                adapter,observer_sides=j.array([cell.address.owner],j.int32))
            if not bool(np.asarray(appended.admitted).all()):raise ValueError('actual-branch-public29-refused')
            yield GridChunk((cell,),(0,),v5_observation.actor_inputs(appended,adapter),np.array([True]),((),),step.diagnostics,rows,rows,0)
        except Exception as error:
            yield GridChunk((cell,),(),None,np.array([False]),((type(error).__name__+': '+str(error),),))


def _grid_executor():
    try:
        from .v5_hypothetical_batch import iter_execute
        return iter_execute,'BATCHED_ORIGINAL_GRID'
    except ModuleNotFoundError as error:
        if error.name!='gpu_engine.v5_hypothetical_batch':raise
        return _scalar_execute,'SCALAR_CORRECTNESS_COMPONENT_NOT_PRODUCTION_READY'


def _actor(actor,prepared):
    """Original registered immutable actor; no live Session/peer facts needed."""
    record=collection._ACTORS.get(actor) if type(actor) is collection.Actor else None
    if (record is None or record['prepared']() is not prepared
            or any(getattr(actor,name) is not record[name] for name in ('params','config','adapter','metadata'))):
        raise ValueError('same original registered public actor required')
    if v5_observation.check_adapter(actor.adapter) is not collection.driver._checked(prepared)['catalog']:
        raise ValueError('same original public actor catalog required')
    return record,json.loads(actor.metadata)['weights_archive_sha256']


def _forward(record,inputs):
    if set(collection.MODEL_INPUTS)-set(inputs):raise ValueError('all original five public tensors required')
    output=jax.block_until_ready(record['forward']({name:inputs[name] for name in collection.MODEL_INPUTS}))
    logits=np.asarray(output.policy_logits);value=np.asarray(output.value);valid=np.asarray(output.valid)
    if (logits.shape!=(1,9) or value.shape!=(1,) or valid.shape!=(1,) or valid.dtype!=np.bool_
            or not valid[0] or not np.isfinite(logits).all() or not np.isfinite(value).all() or abs(value[0])>1):
        raise ValueError('current public actor output refused/nonfinite')
    return tuple(map(float,logits[0])),float(value[0])


def _leaf_values(record,chunk):
    """CURRENT learner value head on genuine chunk rows; scatter is explicit."""
    if type(chunk) is not GridChunk:raise ValueError('original typed grid chunk required')
    if not chunk.model_indices:return {},{},()
    logits,values,valid,batches=_predict(record,chunk.inputs)
    good=valid&np.isfinite(logits).all(-1)&np.isfinite(values)&(np.abs(values)<=1)
    result={};refused={}
    for model_index,cell_index in enumerate(chunk.model_indices):
        if good[model_index]:result[cell_index]=float(values[model_index])
        else:refused[cell_index]='current-public-leaf-head-refused-or-nonfinite'
    return result,refused,batches


def _predict(record,inputs,*,max_rows=128):
    """Bounded current public-head breadth; padding is inactive transport only."""
    if type(max_rows) is not int or max_rows<=0 or max_rows&(max_rows-1):raise ValueError('power-of-two bounded public inference rows required')
    count=inputs['history_mask'].shape[0]
    if not count or any(inputs[name].shape[0]!=count for name in collection.MODEL_INPUTS):
        raise ValueError('genuine same-count five-tensor public input batch required')
    logits=[];values=[];valid=[];batches=[]
    for start in range(0,count,max_rows):
        n=min(max_rows,count-start);size=1<<(n-1).bit_length();selected={}
        for name in collection.MODEL_INPUTS:
            value=inputs[name][start:start+n]
            selected[name]=j.concatenate((value,j.zeros((size-n,*value.shape[1:]),value.dtype)),axis=0)
        output=jax.block_until_ready(record['forward'](selected))
        ls=np.asarray(output.policy_logits);vs=np.asarray(output.value);ok=np.asarray(output.valid)
        if ls.shape!=(size,9) or vs.shape!=(size,) or ok.shape!=(size,) or ok.dtype!=np.bool_:
            raise ValueError('current public head breadth output shape differs')
        logits.append(ls[:n]);values.append(vs[:n]);valid.append(ok[:n])
        batches.append(dict(active_rows=n,device_rows=size,padding=size-n))
    return np.concatenate(logits),np.concatenate(values),np.concatenate(valid),tuple(batches)


def _same_root(view,observation):
    for name in ('categorical_ids','numeric_features','token_type_ids','attention_mask'):
        expected=np.asarray(getattr(observation,name),dtype=np.float32 if name=='numeric_features' else None)
        if not np.array_equal(np.asarray(view.inputs[name])[0,0],expected):raise ValueError('same actual public root input:'+name)
    if not np.array_equal(np.asarray(view.legal_action_mask)[0],observation.legal_action_mask):
        raise ValueError('same actual full legal root denominator required')


@dataclass(frozen=True)
class Provider:
    prepared:object
    public_config:LocalShowdownConfig
    contract:ActorContract
    recipe:g.Recipe
    producer_sha256:str=''

    def __post_init__(self):
        from .mechanics_guard import refuse_regression_fixture_world, require_contract_engine_mechanics
        refuse_regression_fixture_world(self.prepared, self.public_config, self.contract, self.recipe,
            context='v5_depth1_provider.Provider')
        if type(self.recipe) is not g.Recipe or type(self.public_config) is not LocalShowdownConfig or type(self.contract) is not ActorContract:
            raise ValueError('explicit original public parser and bounded teacher recipe required')
        require_contract_engine_mechanics(self.contract, context='v5_depth1_provider.Provider')
        r=collection.driver._checked(self.prepared);catalog=r['catalog']
        if (self.public_config.set_belief_source is not True or self.public_config.category_vocab is not catalog.vocabulary
                or _vocab_sha(catalog.vocabulary)!=self.contract.category_vocab_sha256
                or _mask_values(self.public_config.feature_masks)!=self.contract.feature_masks
                or self.contract.belief_set_source_hash!=catalog.source.source_hash):
            raise ValueError('frozen original v4 public source/category/masks required')
        if self.producer_sha256:raise ValueError('producer binding is computed from actual source, never supplied')
        object.__setattr__(self,'producer_sha256',source_binding())

    def require_ready(self):
        r=collection.driver._checked(self.prepared);collection.driver._checked_witness(r)
        if source_binding()!=self.producer_sha256 or r['speed_profile'] is None:
            raise ValueError('original connected hypothetical source/profile changed or missing')
        _,mode=_grid_executor()
        return dict(schema=SCHEMA,producer_sha256=self.producer_sha256,seed=self.recipe.seed,
            recipe=g.DECISIONS,execution_mode=mode,max_grid_rows=128,
            scope='SOURCE_CONNECTED_RUNTIME_COVERAGE_REQUIRED_NOT_QUALIFICATION')

    def require_batched(self):
        metadata=self.require_ready()
        if metadata['execution_mode']!='BATCHED_ORIGINAL_GRID':
            raise MissingDependency('D has only scalar correctness execution; original batched grid is not connected')
        return metadata

    def label(self,context,*,learner,opponent):
        """Single-root component convenience; production collects label_batch."""
        return self.label_batch((context,),learner=learner,opponents=(opponent,))[0]

    def label_batch(self,contexts,*,learner,opponents):
        """ONE actual actor-frame breadth across roots/worlds/actions/replies.

        Opponent policy forwards are grouped by their original immutable actor.
        Current learner leaf forwards consume genuine bounded executor chunks.
        No caller callback, private peer view, or survivor-only target is used.
        """
        contexts=tuple(contexts);opponents=tuple(opponents)
        if (len(contexts)!=len(opponents) or any(type(x) is not DecisionContext for x in contexts)
                or len({x.address for x in contexts})!=len(contexts)):
            raise ValueError('one ordered original opponent per distinct PUBLIC decision required')
        if not contexts:return ()
        self.require_ready();executor,mode=_grid_executor();runtime=collection.driver._checked(self.prepared)
        batch_id=c._sha(tuple(x.source_frame_sha256 for x in contexts))
        works=[];reply_groups={};root_rows=[]
        left=None;archive=None
        for context,opponent in zip(contexts,opponents,strict=True):
            address=context.address;legal=tuple(context.public_observation.legal_action_mask)
            report=dict(schema=SCHEMA,address=dict(stream=address.stream,frame=address.frame,owner=address.owner),
                source_frame_sha256=context.source_frame_sha256,producer_sha256=self.producer_sha256,
                actor_archive_sha256=context.actor_archive_sha256,opponent_archive_sha256=context.opponent_archive_sha256,
                selected=self.recipe.selected(address),root_actions=sum(legal),world_slots=[],required_pairs=None,
                known_required_pairs=0,unknown_pairs=0,unknown_worlds=0,completed_pairs=0,branch_refusals={},
                required_pairs_known=False,execution=dict(batch_id=batch_id,mode=mode,batch_root_count=len(contexts),
                    chunks=[],reply_policy_batches=[],leaf_head_batches=[],declared_cells=0))
            work=dict(context=context,legal=legal,report=report,reasons=Counter(),grids={},policies={},fatal=None)
            works.append(work)
            if not report['selected']:continue
            report['required_worlds']=2
            report['world_slots']=[dict(index=i,posterior_seed=self.recipe.world_seed(address,i),status='REFUSED',
                required_pairs=None,completed_pairs=0,unknown_pairs=0,reason='not-materialized') for i in (0,1)]
            try:
                if left is None:left,archive=_actor(learner,self.prepared)
                right,peer_archive=_actor(opponent,self.prepared)
                if (archive,peer_archive)!=(context.actor_archive_sha256,context.opponent_archive_sha256):
                    raise ValueError('actual current learner/opponent archive binding differs')
                if learner.config.arm!='D' or opponent.config!=learner.config:
                    raise ValueError('same original D architecture required')
                if context.history is None or context.own_static is None:raise ValueError('missing-owning-history-or-static')
                if ((context.history.stream_id,context.history.frames[-1].number,context.history.owner)!=
                        (address.stream,address.frame,address.owner)):
                    raise ValueError('same current owning history address required')
                order=self.recipe.pricing_order(address,context.raw_policy_logits,legal)
                report['pricing_order']=order
                captured=capture.public_root(context.history,config=self.public_config,contract=self.contract,
                    battle_id=context.battle_id,seed=context.battle_seed)
                if captured.root is None:raise ValueError('owning-history-decoder:'+str(captured.decoded.refusal_counts))
                root=captured.root;source=root.context.public_materialization_state.belief_engine.set_source
                plans=planner.plan_starts(root,self.recipe,set_source=source) # exactly2, once per original context
                shared=worlds.public_carry(context.history,runtime)
                for index,(start,reason) in enumerate(zip(plans.starts,plans.refusals,strict=True)):
                    slot=report['world_slots'][index];slot['reason']=reason
                    if start is None:
                        report['unknown_worlds']+=1;work['reasons'][reason or 'public-sampler-unavailable']+=1;continue
                    seed=int.from_bytes(self.recipe._digest(address,'hypothetical-kernel',index)[:4],'big')
                    result=worlds.materialize(root,start,prepared=self.prepared,history=context.history,
                        own_static=context.own_static,seed=seed,retained=shared)
                    if result.branch is None:
                        reason='materialize:'+','.join(result.refusals);slot['reason']=reason
                        report['unknown_worlds']+=1;work['reasons'][reason]+=1;continue
                    branch=result.branch;slot.update(hypothetical_origin_sha256=branch.origin_sha256,kernel_seed=seed)
                    try:
                        _same_root(branches.policy_observation(branch,learner.adapter,owner=address.owner),context.public_observation)
                        reply=branches.policy_observation(branch,opponent.adapter,owner=1-address.owner)
                        reply_legal=tuple(map(bool,np.asarray(reply.legal_action_mask)[0]))
                        if not any(reply_legal):raise ValueError('unsupported-wait-or-replacement-reply-phase')
                    except Exception as error:
                        reason='root-policy:'+type(error).__name__+': '+str(error);slot['reason']=reason
                        report['unknown_worlds']+=1;work['reasons'][reason]+=1;continue
                    row=dict(work=work,world=index,branch=branch,view=reply,legal=reply_legal,opponent=opponent)
                    root_rows.append(row)
                    group=reply_groups.setdefault(opponent,dict(record=right,archive=peer_archive,rows=[]))
                    group['rows'].append(row)
            except Exception as error:
                work['fatal']=type(error).__name__+': '+str(error);work['reasons'][work['fatal']]+=1
                report['unknown_worlds']=2
        # These are original opponent-own views, grouped only by the actual
        # immutable peer actor. Raw root values/GAE/peer live state never enter.
        for group_index,group in enumerate(reply_groups.values()):
            rows=[row for row in group['rows'] if row['work']['fatal'] is None]
            if not rows:continue
            inputs={name:j.concatenate([row['view'].inputs[name] for row in rows],axis=0) for name in collection.MODEL_INPUTS}
            try:
                logits,values,valid,batches=_predict(group['record'],inputs)
                good=valid&np.isfinite(logits).all(-1)&np.isfinite(values)&(np.abs(values)<=1)
                recorded=set()
                for row,ls,ok in zip(rows,logits,good,strict=True):
                    report=row['work']['report'];slot=report['world_slots'][row['world']]
                    if row['work']['context'].address not in recorded:
                        report['execution']['reply_policy_batches'].append(dict(archive_sha256=group['archive'],
                            group_index=group_index,group_rows=len(rows),shared_across_roots=True,batches=batches))
                        recorded.add(row['work']['context'].address)
                    if not ok:
                        reason='current-opponent-public-policy-refused-or-nonfinite';slot['reason']=reason
                        report['unknown_worlds']+=1;row['work']['reasons'][reason]+=1
                    else:row['logits']=tuple(map(float,ls))
            except Exception as error:
                reason='opponent-public-policy-batch:'+type(error).__name__+': '+str(error)
                for row in rows:
                    row['work']['report']['world_slots'][row['world']]['reason']=reason
                    row['work']['report']['unknown_worlds']+=1;row['work']['reasons'][reason]+=1
        grid_roots=[];grid_chance=[];grid_cells=[];by_address={x['context'].address:x for x in works}
        for row in root_rows:
            work=row['work']
            if work['fatal'] is not None or 'logits' not in row:continue
            address=work['context'].address;index=row['world'];legal=row['legal'];logits=row['logits']
            replies=tuple(i for i,active in enumerate(legal) if active);order=work['report']['pricing_order']
            slot=work['report']['world_slots'][index]
            slot.update(required_pairs=len(order)*len(replies),reply_legal=legal,reply_logits=logits,reason=None)
            work['report']['known_required_pairs']+=slot['required_pairs']
            root_index=len(grid_roots);grid_roots.append(row['branch'])
            grid_chance.append(transition.sample_chance_inputs(row['branch'].state)) # original block shared whole world grid
            work['grids'][index]=[[None]*9 for _ in range(9)];work['policies'][index]=(legal,logits)
            for action in order:
                for reply in replies:grid_cells.append(GridCell(address,index,root_index,action,reply))
        grid_failure=None
        if grid_cells:
            batch=GridBatch(tuple(grid_roots),tuple(grid_chance),tuple(grid_cells));seen=[]
            try:
                for chunk_index,chunk in enumerate(executor(batch,learner.adapter,max_rows=128)):
                    if type(chunk) is not GridChunk:raise ValueError('fixed executor must return original GridChunk')
                    if chunk.cells!=batch.cells[len(seen):len(seen)+len(chunk.cells)]:
                        raise ValueError('executor omitted/duplicated/reordered required grid cells')
                    seen.extend(chunk.cells)
                    touched={cell.address for cell in chunk.cells}
                    chunk_meta=dict(chunk_index=chunk_index,device_rows=chunk.device_rows,active_rows=chunk.active_rows,
                        padding=chunk.padding,declared_cells=len(chunk.cells),model_rows=len(chunk.model_indices),shared_across_roots=True)
                    try:priced,errors,head_batches=_leaf_values(left,chunk)
                    except Exception as error:
                        priced={};errors={i:type(error).__name__+': '+str(error) for i in chunk.model_indices};head_batches=()
                    for address in touched:
                        work=by_address[address];work['report']['execution']['chunks'].append(chunk_meta)
                        if head_batches:work['report']['execution']['leaf_head_batches'].append(
                            dict(chunk_index=chunk_index,shared_across_roots=True,batches=head_batches))
                    for index,cell in enumerate(chunk.cells):
                        work=by_address[cell.address];slot=work['report']['world_slots'][cell.world]
                        if index in priced:
                            work['grids'][cell.world][cell.root_action][cell.reply_action]=priced[index]
                            slot['completed_pairs']+=1;work['report']['completed_pairs']+=1
                        else:
                            reason=errors.get(index) or ','.join(chunk.refusals[index]) or 'unknown-required-public-leaf'
                            slot['unknown_pairs']+=1;work['report']['unknown_pairs']+=1;work['reasons'][reason]+=1
                if tuple(seen)!=batch.cells:raise ValueError('executor omitted/duplicated/reordered required grid cells')
            except Exception as error:grid_failure='grid-execution:'+type(error).__name__+': '+str(error)
        labels=[]
        for work in works:
            context=work['context'];report=work['report'];prices=[]
            if not report['selected']:
                labels.append(Label('UNSELECTED',None,None,report));continue
            report['execution'].update(declared_cells=report['known_required_pairs'],batch_declared_cells=len(grid_cells))
            for index,(legal,logits) in sorted(work['policies'].items()):
                slot=report['world_slots'][index];slot['joint_values']=work['grids'][index]
                # Unexecuted required cells on a fatal iterator failure also
                # remain explicit unknowns; they never become numeric zeros.
                missing=slot['required_pairs']-slot['completed_pairs']-slot['unknown_pairs']
                slot['unknown_pairs']+=missing;report['unknown_pairs']+=missing
                if missing:work['reasons']['unexecuted-required-grid-cell']+=missing
                slot['status']='COMPLETE' if not slot['unknown_pairs'] else 'REFUSED'
                prices.append(g.WorldPrices(True,legal,logits,work['grids'][index]))
            report['branch_refusals']=dict(sorted(work['reasons'].items()))
            fatal=work['fatal'] or grid_failure
            if fatal:
                report['fatal']=fatal;labels.append(Label('REFUSED',None,fatal,report));continue
            if len(prices)!=2:
                labels.append(Label('REFUSED',None,'unknown-required-world-or-reply-denominator',report));continue
            reduced=g.reduce_completed_q(root_logits=context.raw_policy_logits,root_legal=work['legal'],worlds=prices)
            report.update(required_pairs=reduced.required_pairs,required_pairs_known=True,
                unknown_pairs=reduced.unknown_pairs,unknown_reply_mass=reduced.unknown_reply_mass)
            if reduced.improvement is not None:
                scores=tuple(logit+(q or 0.) for logit,q in zip(context.raw_policy_logits,reduced.improvement.completed_q))
                report['gumbel_argmax_diagnostic']=self.recipe.pricing_order(context.address,scores,work['legal'])[0]
            labels.append(Label(reduced.status,reduced.improvement,reduced.reason,report))
        return tuple(labels)
