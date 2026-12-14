"""The reviewed genuine protocol constructor, independent of an evaluator.

This class owns only the existing B2 compiled functions, public sessions and
fixed sampling inputs. Search shares these exact holders. Constructing worlds
requires neither a champion archive nor a forward, search object or GPU.
"""
import hashlib
import json
import os
from pathlib import Path
import time
from dataclasses import dataclass,replace
from pokezero.joint_budget import defer_joint_gc,new_joint_deadline

from pokezero.live_protocol_actor import ActorContract,_packet
from pokezero.recorded_encoder_runner import JaxRecordedAdapter,literal_history
from pokezero.live_protocol_runtime import CompiledEncoderFunctions
from . import search_world_source
from pokezero.phase_d_search_server import SCHEMA
from pokezero.v5_contract import DecisionAddress
from collections import OrderedDict
from pokezero.v5_teacher_public_root import RootSession,capture_root
from . import public_wire
from . import phase_d_live_worlds as worlds,phase_d_protocol_world as protocol
from . import phase_d_oracle


HELD_ROOTS=64   # roots kept for classify, most recent first (a batch larger than this recomputes the oldest, same value)


@dataclass(frozen=True)
class PreparedRoot:
    """Per-decision inputs for helper processes; no live adapter or session.

    Helpers supply their own constructor with the same catalog/source/config.
    Sampling this value never captures or folds the request again. The frozen
    root includes mapping proxies and read-only arrays; process transport must
    preserve those, as the engine's prepared-world serializer does (plain
    multiprocessing pickle is insufficient).
    """
    public:object
    root:object
    lines:tuple
    legal:tuple
    count:int
    seed:int
    joint_plan:object=None
    law_state:bytes|None=None
    truth:object=None
    condition:object=None
    experimental_public_level_worlds:bool=False


class ProtocolConstructor:
    def __init__(self,*,catalog,source,metadata,owning_config,count,seed=20261103,
                 rung='R1',saved_root_admission=True,functions=None,seen=None,sessions=None,incremental_roots=False,eager_peer_fold=False,
                 team_producer='shared-battle',joint_generator=False,allow_oracle=False,world_prior='archived',
                 experimental_public_level_worlds=False,encoder_source=None,set_source=None,mechanics_revision=None):
        if count not in (2,8,16,32,64)or type(seed)is not int or type(saved_root_admission)is not bool:
            raise ValueError('original fixed world budget, seed and saved-root mode required')
        if type(incremental_roots)is not bool or(incremental_roots and saved_root_admission):
            raise ValueError('incremental roots need per-battle sessions (saved-root admission off)')
        if type(eager_peer_fold)is not bool:raise ValueError('eager_peer_fold must be a bool')
        from .public_opponent_levels import check_mode
        self.experimental_public_level_worlds=check_mode(experimental_public_level_worlds)
        if experimental_public_level_worlds and allow_oracle:
            raise ValueError('experimental public level worlds do not support oracle requests')
        self.catalog,self.source,self.metadata=catalog,source,metadata
        # The encoder-bound source B2 admits against (default: the world source itself, as before search-table pins). Another
        # pin's world source (a verified bound source) is admitted once here (search_world_source.admit): a separate default
        # encoder source and catalog, law 3, a supported world prior, and no joint, oracle or public-level mode.
        self.encoder_source=source if encoder_source is None else encoder_source
        # The home set source (pokezero.set_source; search_world_source module docstring): the set source the root encoder is
        # built on, declared by the served archive (None: the default, everything as before). The encoder source must carry
        # exactly it (a declared home's bound source, bind_home), a home source serves as its own world source only, and the
        # modes not verified for a declared home refuse by name.
        from pokezero import set_source as declared_source
        self.set_source=declared_source.check(set_source,context='protocol constructor')
        # The served archive's declared mechanics revision (pokezero.mechanics_revision; None: the champion's, everything as
        # before). The default set source on a declared revision is refused by name.
        from pokezero import mechanics_revision as declared_mechanics
        self.mechanics_revision=declared_mechanics.check(mechanics_revision,context='protocol constructor')
        declared_mechanics.require_supported(self.set_source,self.mechanics_revision,context='protocol constructor')
        declared_source.require_equal(search_world_source.home_name(self.encoder_source),self.set_source,
            context='protocol constructor encoder source')
        if self.set_source is not None:
            if self.encoder_source is not source and search_world_source.home_name(source) is not None:
                raise ValueError(f"set source '{self.set_source}': a home source serves as its own world source only")
            unserved=[label for label,value in (('joint generation',joint_generator or world_prior=='joint'),
                ('oracle requests',allow_oracle),('public-level worlds',bool(experimental_public_level_worlds))) if value]
            if unserved:
                raise ValueError(f"set source '{self.set_source}': a declared home does not serve "+', '.join(unserved))
        self.search_pin=protocol.admit_search_tables(source,catalog=catalog,world_prior=world_prior,encoder_source=self.encoder_source,
            joint_generator=joint_generator,allow_oracle=allow_oracle,experimental_public_level_worlds=experimental_public_level_worlds)
        if self.search_pin is None and self.encoder_source is not source:
            raise ValueError('a separate encoder source serves only a verified non-default world source')
        self.owning_config,self.count,self.seed,self.rung=owning_config,count,seed,rung
        self.saved_root_admission=saved_root_admission
        self.functions=CompiledEncoderFunctions(catalog)if functions is None else functions
        if self.functions.catalog is not catalog:raise ValueError('same original compiled B2 catalog required')
        self.seen=set()if seen is None else seen
        self.sessions={}if sessions is None else sessions
        # Incremental public roots (off by default): one RootSession per session key, and the roots prepare captured, by address,
        # for classify (public_root). Outputs are capture_root's; only the cost changes.
        self.incremental_roots=incremental_roots;self.root_sessions={};self.roots=OrderedDict()
        # Eager peer fold (off by default): constructor_worlds.prepare_roots advances each battle's peer wire fold on every root
        # (advance_peer_fold), so a battle's first private reveal folds only its new lines. The same fold; only the cost moves.
        self.eager_peer_fold=eager_peer_fold
        if team_producer not in ('shared-battle','independent-teams'):raise ValueError('explicit supported team producer required')
        self.team_producer,self.joint_session=team_producer,None
        if type(joint_generator)is not bool:raise ValueError('joint_generator must be bool')
        if type(allow_oracle)is not bool:raise ValueError('allow_oracle must be bool')
        # The world prior (phase_d_protocol_world.WORLD_PRIORS) changes the worlds only; 'joint' is the joint generator.
        self.world_prior=protocol.check_world_prior(world_prior,catalog)
        if self.world_prior in protocol.LAW3_PRIORS or (self.world_prior=='model' and not protocol.draws_as_archived('model',catalog)):
            protocol._generator_weights(protocol.table_source(source))   # the backline's K1 prior, checked once (a pin's or home's own)
            if self.world_prior!='law3-uncapped':
                protocol._team_rules(source)               # and its team rules (sha256-checked; the pin's for pinned world tables)
        if world_prior=='joint':joint_generator=True
        self.joint_generator=joint_generator
        self.allow_oracle=allow_oracle
        from pokezero.live_protocol_actor import _mask_values
        self.actor_contract=(ActorContract.champion() if self.set_source is None and self.mechanics_revision is None
            else ActorContract.for_set_source(self.set_source,self.mechanics_revision))
        if getattr(getattr(catalog,'masks',None),'set_posterior_narrowing',False):
            self.actor_contract=replace(self.actor_contract,feature_masks=_mask_values(catalog.masks))

    def prepare(self,request,index,*,reuse_state_buffers=False):
        """The original serial prepare, using one full world range."""
        prepared=self.prepare_root(request,index)
        options = {'reuse_state_buffers': True} if reuse_state_buffers else {}
        made=protocol.assemble((self.sample_range(prepared,0,self.count,**options),),count=self.count)
        return made.root,made,prepared.legal

    def prepare_root(self,request,index=0):
        """Capture, fold B2 and carry one decision, once, before sampling ranges."""
        required={'schema','request_id','battle_id','owner','stream_id','decision_index','generation','prefix_sha256','lines','own_request_line'}
        optional={'oracle'} if getattr(self,'allow_oracle',False) else set()
        optional.add(search_world_source.REQUEST_KEY)
        home=getattr(self,'set_source',None)
        if home is not None:optional.add(search_world_source.HOME_KEY)   # a declared home's requests name it (home_problem)
        if set(request)-optional!=required or request['schema']!=SCHEMA or request['owner']not in ('p1','p2'):
            raise worlds.Refusal('MALFORMED_SEARCH_REQUEST')
        problem=search_world_source.request_problem(request,self.source)   # the request names exactly the tables served
        if problem is not None:raise worlds.Refusal(*problem.split(': ',1))
        problem=search_world_source.home_problem(request,home,getattr(self,'mechanics_revision',None))   # a declared home's requests name exactly it (None: never asked)
        if problem is not None:raise worlds.Refusal(*problem.split(': ',1))
        if 'oracle' in request:
            phase_d_oracle.validate(request['oracle'],request['owner'])
        if (type(request['stream_id'])is not int or not 0<request['stream_id']<2**31
                or type(request['decision_index'])is not int or request['decision_index']<0
                or type(request['battle_id'])is not str or not request['battle_id'].strip()
                or type(request['generation'])is not int or request['generation']<=0):
            raise worlds.Refusal('MALFORMED_SEARCH_ADDRESS')
        lines=tuple(request['lines']);prefix=hashlib.sha256(''.join(x+'\n'for x in lines).encode()).hexdigest()
        if prefix!=request['prefix_sha256']or not lines or lines[-1]!=request['own_request_line']:
            raise worlds.Refusal('SEARCH_PREFIX_OR_REQUEST_MISMATCH')
        # Requests are dropped before the public fold below: refuse a held activation they would cross.
        if public_wire.held_across_request(lines):raise worlds.Refusal('HELD_PUBLIC_LINE_ACROSS_REQUEST')
        key=(self.rung,request['battle_id'],request['owner'],request['stream_id']);address=(key,request['decision_index'],prefix)
        if address in self.seen:raise worlds.Refusal('SEARCH_REQUEST_ALREADY_ATTEMPTED')
        self.seen.add(address)
        owner=int(request['owner'][1])-1
        prior=None if self.saved_root_admission else self.sessions.get(key)
        if prior is None:
            adapter=JaxRecordedAdapter(self.catalog,owner_side=owner,compiled_functions=self.functions)
            old=()
        else:adapter,old=prior
        if lines[:len(old)]!=old or len(lines)<=len(old):raise worlds.Refusal('SEARCH_PREFIX_NOT_ORIGINAL_SUCCESSOR')
        with adapter.checked_catalog():   # the compiled catalog's structure walk once per request, not on every feed/encode
            if prior is None:adapter.reset(stream_id=request['stream_id'],battle_id=request['battle_id'])
            # reset clears own_lines; install this decision's history afterwards and clear it on every exit.
            with literal_history(adapter,lines,successor=not self.saved_root_admission):
                # Original Python public-root capture checks literal owning request and
                # exact-foe/split contamination before either constructor can consume it.
                public=self._capture(key,address,request,lines,owner)
                packet=_packet(request['own_request_line'],request['owner'])
                adapter.feed(tuple(x for x in lines[len(old):]if not x.startswith('|request|')))
                if not self.saved_root_admission:self.sessions[key]=(adapter,lines)
                facts=protocol.tail.facts(public,packet,lines)
                joint_plan=None
                if protocol.JOINT_POSTERIOR_DRAW and self.joint_generator:
                    with defer_joint_gc():
                        deadline=new_joint_deadline()
                        from pokezero.joint_serving import JointSession
                        if self.joint_session is None:
                            self.joint_session=JointSession(self.source.original,producer=self.team_producer,deadline=deadline)
                        joint_seed=int.from_bytes(hashlib.sha256(json.dumps(('joint-v1',self.seed,request['battle_id'],
                            request['owner'],protocol.game_lines_sha256(lines)),separators=(',',':')).encode()).digest()[:8],'big')
                        joint_plan=self.joint_session.prepare(public.context,lines,dex=self.catalog.dex,seed=joint_seed,count=self.count,
                            binding=self.source.binding_sha256,address=public.address,
                            features=getattr(self.catalog.masks,'set_posterior_narrowing',False),deadline=deadline,
                            **({} if getattr(self.catalog.masks,'set_posterior_law',None) is None else
                               dict(law=self.catalog.masks.set_posterior_law)))
                        elapsed,remaining=deadline.elapsed_seconds,deadline.remaining_seconds
                    joint_plan=JointSession.finish_handoff(joint_plan,deadline,elapsed_seconds=elapsed,remaining_seconds=remaining)
                narrowing=getattr(getattr(self.catalog,'masks',None),'set_posterior_narrowing',False)
                if narrowing:
                    if joint_plan is None:raise ValueError('joint feature producer required')
                    adapter.bind_set_posterior(joint_plan.feature_payload,game_sha256=joint_plan.game_sha256)
                detached=worlds.from_b2(adapter,packet,self.source,self.metadata,address=public.address,
                    **({} if self.encoder_source is self.source else dict(encoder_source=self.encoder_source)),
                    defer_sleep=True,protocol_facts=facts,lines=lines,bind_joint_root=joint_plan is not None)
                if detached.source_binding_sha256!=self.source.binding_sha256:
                    raise worlds.Refusal('SAME_PUBLIC_ROOT_SOURCE_BINDING_REQUIRED')
                detached=protocol._carried_root(public,detached,lines,self.metadata)
                if narrowing:
                    from .set_posterior_features import compile_inputs,attach_root
                    feature_inputs=compile_inputs(joint_plan.feature_payload,self.catalog,adapter.state,
                        owner=owner,game_sha256=joint_plan.game_sha256)
                    detached=attach_root(detached,feature_inputs,owner=owner)
                # from_b2 retains the admitted encoding of this exact request; a root that carries none is encoded here.
                view=getattr(detached,'view',None)
                encoded=view.get('_b2_root_inputs') if hasattr(view,'get') else None
                if encoded is None:
                    encoded=adapter.encode(packet,owner_side=owner,**(dict(set_posterior_payload=joint_plan.feature_payload,
                        game_sha256=joint_plan.game_sha256) if narrowing else {}))
                legal=tuple(map(bool,encoded['legal_action_mask']))
                # The normal sampler uses the same bound source, default K1 prior and format as this owning encoder.
                # Keep its snapshot independent of later decisions and safe to pass to a helper sampling this root.
                law_state=None
                declared=getattr(getattr(self.catalog,'masks',None),'set_posterior_law',None)
                # The owner's fold snapshot serves worlds drawn under the catalog's own law; another world law folds the lines.
                # Only when the worlds are drawn from the encoder's own source: the snapshot's rows index that source's variants,
                # so worlds from another search-table pin fold the lines over their own source instead.
                if (declared is not None and adapter.law_prior is None and public.context.format_id=='gen3randombattle'
                        and (self.world_prior not in protocol.LAW3_PRIORS or declared==3)
                        and self.search_pin is None):
                    law_state=json.dumps(adapter.last_law_state,separators=(',',':'),allow_nan=False).encode()
                truth=condition=None
                team=request.get('oracle',{}).get('team')
                if team is not None:
                    from .constructor_worlds import line_facts
                    switches=line_facts(lines,owner).peer_switches
                    start=phase_d_oracle.true_start(public,team,switches,self.source.original,owner,lines)
                    truth=protocol.TrueRoster(start,team)
                elif 'action' in request.get('oracle',{}):
                    condition=phase_d_oracle.draw_condition(request['oracle']['action'],public,lines,owner)
                return PreparedRoot(public,detached,lines,legal,self.count,self.seed,joint_plan,law_state,truth,condition,
                    experimental_public_level_worlds=getattr(self,'experimental_public_level_worlds',False))

    def sample_range(self,prepared,start,stop,*,complete=None,reuse_state_buffers=False):
        """Build [start, stop) of prepare_root's decision with global world seeds.

        Optional complete(world) runs here, on each constructed world, so a
        helper can apply constructor_worlds' existing completion chain before
        returning the range. Leave it unset for prepare's original raw worlds.
        """
        if type(prepared)is not PreparedRoot or (prepared.count,prepared.seed)!=(self.count,self.seed):
            raise ValueError('prepared root with the same world budget and seed required')
        from .public_opponent_levels import check_mode
        mode=check_mode(getattr(self,'experimental_public_level_worlds',False))
        if check_mode(prepared.experimental_public_level_worlds)!=mode:
            raise ValueError('prepared root uses another experimental public level world mode')
        options = dict(experimental_public_level_worlds=True) if mode else {}
        if (os.getenv('POKEZERO_SEARCH_BATCH_HOST_STATES') == '1'
                and self.rung == 'DN2W32' and start == 0 and stop == self.count == 32):
            options['batch_host_states'] = True
            if reuse_state_buffers and complete is None:
                options['reuse_state_buffers'] = True
        if (os.getenv('POKEZERO_SEARCH_REUSE_MATERIALIZATION_FACTS') == '1' and protocol.HOST_WORLDS
                and self.rung == 'DN2W32' and type(start) is int and type(stop) is int
                and start == 0 and stop == self.count == 32):
            options['reuse_materialization_facts'] = True
        part=protocol.world_range(prepared.public,prepared.root,start=start,stop=stop,lines=prepared.lines,**options,
            catalog=self.catalog,source=self.source,metadata=self.metadata,config=self.owning_config,
            battle_id=prepared.public.context.battle_id,seed=self.seed,count=self.count,
            **({} if prepared.joint_plan is None else dict(joint_plan=prepared.joint_plan)),
            **({} if prepared.law_state is None else dict(law_state=prepared.law_state)),
            **({} if prepared.truth is None else dict(truth=prepared.truth)),
            **({} if prepared.condition is None else dict(condition=prepared.condition)),
            **({} if self.world_prior=='archived' else dict(world_prior=self.world_prior)))
        if complete is not None:
            part=replace(part,worlds=tuple(w if w.state is None else complete(w)for w in part.worlds))
        return part


    def _capture(self,key,address,request,lines,owner):
        """capture_root's PublicRoot for this request: from scratch, or with incremental_roots through the key's RootSession (a
        new one, folding from the start, when there is none or the request does not extend it; any error drops it)."""
        kwargs=dict(contract=self.actor_contract,lines=lines,address=DecisionAddress(request['stream_id'],request['decision_index'],owner),
            battle_id=request['battle_id'],seed=self.seed&0xffffffff)
        if not self.incremental_roots:return capture_root(config=self.owning_config,**kwargs)
        session=self.root_sessions.get(key)
        if session is None or not session.extends(lines):
            if session is not None:session.close()
            session=self.root_sessions[key]=RootSession(config=self.owning_config,contract=kwargs['contract'],battle_id=request['battle_id'],
                owner=request['owner'],stream_id=request['stream_id'])
        try:public=session.root(**kwargs)
        except BaseException:
            self.root_sessions.pop(key,None);raise
        self.roots[address]=public;self.roots.move_to_end(address)
        while len(self.roots)>HELD_ROOTS:self.roots.popitem(last=False)
        return public

    def public_root(self,request):
        """The PublicRoot of a protocol request (classify's): the one prepare captured for this very address when it is held
        (incremental_roots), else capture_root's, recomputed. The same value either way."""
        lines=tuple(request['lines']);prefix=hashlib.sha256(''.join(x+'\n'for x in lines).encode()).hexdigest()
        if type(request['stream_id'])is int and type(request['decision_index'])is int:   # True == 1: a bool never matches a held root
            held=self.roots.get(((self.rung,request['battle_id'],request['owner'],request['stream_id']),request['decision_index'],prefix))
            if held is not None:return held
        return capture_root(config=self.owning_config,contract=self.actor_contract,lines=lines,battle_id=request['battle_id'],
            address=DecisionAddress(request['stream_id'],request['decision_index'],int(request['owner'][1])-1),seed=self.seed&0xffffffff)

    def drop_roots(self,battles=None):
        """Close and forget the incremental root sessions and held roots of these battle ids (every one when None)."""
        for key in[k for k in self.root_sessions if battles is None or k[1]in battles]:self.root_sessions.pop(key).close()
        for address in[a for a in self.roots if battles is None or a[0][1]in battles]:del self.roots[address]

    def construct(self,request,index=0):
        """Same full-world test as Search's constructor-only path; no evaluator. Its receipts are OFFLINE constructor
        diagnostics, never server responses; a non-default search-table pin's receipts name it (search_tables)."""
        started=time.monotonic();made=None
        pin={}if getattr(self,'search_pin',None)is None else{search_world_source.REQUEST_KEY:self.search_pin.identity()}
        pin.update(search_world_source.home_field(getattr(self,'set_source',None),getattr(self,'mechanics_revision',None)))   # a declared home's receipts name it
        try:
            detached,made,legal=self.prepare(request,index)
            if not made.fully_constructed:
                raise worlds.Refusal('WORLD_CONSTRUCTOR_REFUSED',';'.join(sorted({r for w in made.worlds for r in w.refusals})))
            return dict(schema=SCHEMA,request_id=request.get('request_id'),status='COMPLETE',
                action_index=None,q_values=None,refusal=None,requested_worlds=self.count,
                constructed_worlds=self.count,decision_seconds=None,constructor_seconds=time.monotonic()-started,
                mapper_diagnostics=list(getattr(made,'mapper_diagnostics',())),
                scope='HOST_CONSTRUCTOR_ONLY_NO_MODEL_FORWARD_SEARCH_TIME_OR_GPU_CLAIM',**pin)
        except (ValueError,KeyError,TypeError,IndexError,AttributeError)as error:
            return dict(schema=SCHEMA,request_id=request.get('request_id'),status='REFUSED',
                action_index=None,q_values=None,refusal=str(error),requested_worlds=self.count,
                constructed_worlds=0 if made is None else sum(w.state is not None for w in made.worlds),decision_seconds=None,
                mapper_diagnostics=[] if made is None else list(getattr(made,'mapper_diagnostics',())),
                world_refusals=[]if made is None else[dict(world=w.index,kinds=list(w.refusals))for w in made.worlds if w.refusals],
                scope='HOST_CONSTRUCTOR_ONLY_NO_MODEL_FORWARD_SEARCH_TIME_OR_GPU_CLAIM',**pin)


def read_bound(path,digest):
    raw=Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest()!=digest:raise ValueError('original bound startup input differs')
    return json.loads(raw)


def vocabulary_from_document(document,contract):
    """Resolve the original worker's provenance-wrapped vocabulary format."""
    from pokezero.category_vocab import CategoryVocabulary
    from pokezero.live_protocol_actor import _vocab_sha
    if (document['checkpoint_sha256']!=contract.checkpoint_sha256
            or document['category_vocab_sha256']!=contract.category_vocab_sha256
            or document['source_hash']!=contract.belief_set_source_hash):
        raise ValueError('original champion category/source provenance differs')
    # Provenance fields are not CategoryVocabulary constructor arguments.
    # Keep the ordered tokens, aliases and OOV band exactly as published.
    vocab=CategoryVocabulary(tuple(document['tokens']),document['oov_buckets'],document['aliases'])
    if (_vocab_sha(vocab)!=contract.category_vocab_sha256 or vocab.size!=contract.categorical_vocab_size
            or type(document['size'])is not int or document['size']!=vocab.size):
        raise ValueError('literal original category vocabulary differs')
    return vocab


def _lineage_vocabulary(document,home,tables,expected):
    """A declared home's category vocabulary. Private: load_home_inputs feeds it only what it has just loaded itself
    (search_world_source.bind_home of `home`: `tables` from one set_source.load, and `expected`, the lineage's runtime
    vocabulary document recomputed from the vocabulary just loaded). The --vocabulary document must declare the home and
    equal `expected`; the vocabulary served is the loaded one, its tokens digest and size recomputed and held to the lineage
    record."""
    from pokezero import set_source as declared_source
    from pokezero.live_protocol_actor import _vocab_sha
    if type(document) is not dict:raise ValueError('a category vocabulary document object required')
    declared_source.require_equal(declared_source.read_declaration(document,context='category vocabulary document')[0],home,
        context='category vocabulary document')
    if document!=expected:
        raise ValueError(f"category vocabulary document: not set source '{home}''s lineage vocabulary")
    vocab=tables.category_vocabulary;record=declared_source.lineage(home)
    if _vocab_sha(vocab)!=record.category_vocabulary_sha256 or vocab.size!=record.category_vocab_size:
        raise ValueError(f"category vocabulary: not set source '{home}''s lineage vocabulary")
    return vocab


def load_inputs(args):
    """Same pinned static catalog/source/config for host coverage and GPU search."""
    # Search-side set-table pins: load_inputs serves the default only; load_inputs_separated serves another pin's worlds.
    name=getattr(args,'search_tables',None)
    if name not in (None,'pinned') or getattr(args,'search_tables_root',None) is not None:
        raise ValueError('load_inputs serves the default search-table pin only; use load_inputs_separated for another pin')
    # A declared home set source (args.set_source, the served archive's): its own inputs (load_home_inputs). Absent: below,
    # exactly as before.
    home=getattr(args,'set_source',None)
    # A declared mechanics revision goes with a declared home only (the default set source is read from the mechanics checkout).
    from pokezero import mechanics_revision as declared_mechanics
    declared_mechanics.require_supported(home,getattr(args,'mechanics_revision',None),context='protocol constructor')
    if home is not None:return load_home_inputs(args,home)
    if getattr(args,'set_source_root',None) is not None:raise ValueError('a set-source checkout needs a declared set source')
    import subprocess
    from pokezero.live_protocol_actor import ActorContract
    from pokezero.dex import load_showdown_dex_cached
    from pokezero.randbat import load_gen3_randbat_source_cached
    from pokezero.local_showdown import LocalShowdownConfig
    from pokezero.observation import ObservationFeatureMasks
    from pokezero import v5_contract
    from gpu_engine import public_belief,v4_encoder,device_public_worlds
    contract=ActorContract.champion();revision=subprocess.check_output(['git','-C',args.showdown_root,'rev-parse','HEAD'],text=True).strip()
    dirty=subprocess.check_output(['git','-C',args.showdown_root,'status','--porcelain','--untracked-files=no'],text=True)
    if revision!=contract.showdown_revision or dirty:raise ValueError('original clean pinned Showdown required')
    vocab=vocabulary_from_document(read_bound(args.vocabulary,args.expected_vocabulary_sha256),contract)
    metadata=read_bound(args.metadata,args.expected_metadata_sha256)
    source=load_gen3_randbat_source_cached(args.showdown_root)
    # The served archive's set_posterior_law (2 or 3; None off, the champion's masks unchanged): the B2 catalog encodes the
    # root under it and the protocol worlds draw from its posterior (phase_d_protocol_world._law_posteriors).
    encoder_masks=contract.encoder_masks();law=getattr(args,'set_posterior_law',None)
    if law is not None:
        from pokezero import posterior_law_flag
        encoder_masks['set_posterior_law']=posterior_law_flag.check(law,context='protocol constructor')
    if getattr(args,'self_moves',False)is True:encoder_masks['self_moves']=True   # the served archive's self_moves: B2 encodes own moves/PP
    catalog=v4_encoder.compile_encoder(public_belief.compile_source(source),load_showdown_dex_cached(args.showdown_root),
        vocab,checkpoint_sha256=contract.checkpoint_sha256,feature_masks=encoder_masks)
    bound=device_public_worlds.compile_source(source,metadata,expected_source_hash=contract.belief_set_source_hash,
        expected_source_rows_sha256=v5_contract.source_variant_census(source)['source_rows_sha256'])
    masks=contract.encoder_masks();masks['opponent_tendency_stats_block']=masks.pop('stats_block')
    config=LocalShowdownConfig(showdown_root=args.showdown_root,node_binary=args.node_binary,observation_spec=v5_contract.V4_SPEC,
        category_vocab=vocab,feature_masks=ObservationFeatureMasks(**masks),set_belief_source=True)
    return catalog,bound,metadata,config


def load_home_inputs(args,home):
    """load_inputs for a declared home set source `home`: every table from set_source.load(home) on the set-source checkout
    (args.set_source_root), never the shared cached loader; dex, engine metadata and battle mechanics from the mechanics
    checkout (args.showdown_root, clean and at the contract's showdown_revision: the champion's, or the archive's declared
    mechanics revision, args.mechanics_revision, refused by name either way). The two checkouts are separate arguments and
    neither is inferred from the other. One call, search_world_source.bind_home(home, roots), loads the tables (one
    set_source.load), recomputes the lineage's vocabulary document from the vocabulary just loaded, and binds the home's
    source; the --vocabulary document must equal that document (_lineage_vocabulary), and the owning config's belief source
    is the verified source itself (local_showdown.DeclaredSourceConfig)."""
    import subprocess
    from pokezero import set_source as declared_source, mechanics_revision as declared_mechanics
    from pokezero.live_protocol_actor import ActorContract
    from pokezero.dex import load_showdown_dex_cached
    from pokezero.local_showdown import DeclaredSourceConfig
    from pokezero.observation import ObservationFeatureMasks
    from pokezero import v5_contract
    from gpu_engine import public_belief,v4_encoder,device_set_posterior
    home=declared_source.check(home,context='protocol constructor')
    root=getattr(args,'set_source_root',None)
    if home is None:raise ValueError('load_home_inputs needs a declared set source')
    if root is None:raise ValueError(f"set source '{home}' needs its own checkout (set_source_root)")
    mechanics=declared_mechanics.check(getattr(args,'mechanics_revision',None),context='protocol constructor')
    contract=ActorContract.for_set_source(home,mechanics);revision=subprocess.check_output(['git','-C',args.showdown_root,'rev-parse','HEAD'],text=True).strip()
    # The mechanics checkout is at the declared contract's revision, both ways: a declared revision's server on the champion's
    # checkout and an undeclared server on another revision's checkout are refused, naming both.
    if revision!=contract.showdown_revision:
        raise ValueError(f'--showdown-root: the mechanics checkout is at {revision!r}, but the server is built on mechanics '
                         f'revision {declared_mechanics.describe(mechanics)}')
    dirty=subprocess.check_output(['git','-C',args.showdown_root,'status','--porcelain','--untracked-files=no'],text=True)
    if dirty:raise ValueError('original clean pinned Showdown required')
    document=read_bound(args.vocabulary,args.expected_vocabulary_sha256)
    metadata=read_bound(args.metadata,args.expected_metadata_sha256)
    tables,expected,bound=search_world_source.bind_home(home,set_source_root=root,mechanics_root=args.showdown_root,metadata=metadata)
    vocab=_lineage_vocabulary(document,home,tables,expected)
    source=device_set_posterior.register_source(tables.world.source)   # the law fold's bound source (never the shared cache)
    encoder_masks=contract.encoder_masks();law=getattr(args,'set_posterior_law',None)
    if law is not None:
        from pokezero import posterior_law_flag
        encoder_masks['set_posterior_law']=posterior_law_flag.check(law,context='protocol constructor')
    if getattr(args,'self_moves',False)is True:encoder_masks['self_moves']=True
    catalog=v4_encoder.compile_encoder(public_belief.compile_source(source),load_showdown_dex_cached(args.showdown_root),
        vocab,checkpoint_sha256=contract.checkpoint_sha256,feature_masks=encoder_masks)
    masks=contract.encoder_masks();masks['opponent_tendency_stats_block']=masks.pop('stats_block')
    config=DeclaredSourceConfig(showdown_root=args.showdown_root,node_binary=args.node_binary,observation_spec=v5_contract.V4_SPEC,
        category_vocab=vocab,feature_masks=ObservationFeatureMasks(**masks),set_belief_source=True,
        declared_set_source=home,declared_belief_source=source)
    return catalog,bound,metadata,config


def load_inputs_separated(args):
    """(catalog, world source, encoder source, metadata, config). Every encoder input is load_inputs' (the server's home: the
    default pin, or a declared home set source, args.set_source). The world source is the home's own bound source for the
    default search tables (load_inputs itself, unchanged); else the verified bound source of args.search_tables from
    args.search_tables_root (search_world_source.bind, the only way to obtain one). Under a declared home, naming the home
    itself as the search tables is refused."""
    from types import SimpleNamespace
    name=getattr(args,'search_tables',None);root=getattr(args,'search_tables_root',None)
    home=getattr(args,'set_source',None)
    # A declared home set source: the worlds default to the home's own source (search_tables absent or pinned, the model's
    # own tables); naming the home itself is refused (its worlds are already the home's); another pin follows the separated
    # rules below with the home's encoder inputs.
    if home is not None and name==home:
        raise ValueError(f"search tables '{name}' are the home set source's own: omit --search-tables (the worlds are the home's)")
    if name in (None,'pinned'):
        if root is not None:raise ValueError('a search-table checkout needs a non-default search-table pin')
        catalog,source,metadata,config=load_inputs(args)
        return catalog,source,source,metadata,config
    if root is None:raise ValueError('a non-default search-table pin needs its own Showdown checkout (search_tables_root)')
    default=SimpleNamespace(**{k:v for k,v in vars(args).items() if k not in ('search_tables','search_tables_root')})
    catalog,encoder,metadata,config=load_inputs(default)   # the home's encoder inputs (the default's when none is declared)
    world=search_world_source.bind(name,root,metadata)
    return catalog,world,encoder,metadata,config
