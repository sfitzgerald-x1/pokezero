"""One shared JAX prefix per battle, then only each actor's private request.

This module does not attest files, select rows, start games or qualify player
visibility. Its caller must stream the complete fixed, hash-attested roster.
Terminal records are validated separately and never become decision inputs.
"""
from contextlib import contextmanager
import hashlib
import json
import numpy as np

from .recorded_encoder_corpus import RecordedEncoderCursor
from .recorded_encoder_parity import SHAPES


def compare_battle(rows,*,battle,stream_id,adapter,tally,with_forward):
    """Consume every boundary, including asymmetric and empty public deltas."""
    if type(with_forward) is not bool:raise ValueError('explicit forward mode required')
    if type(stream_id) is not int or not 0<stream_id<2**31:raise ValueError('registered positive stream ID required')
    cursor=RecordedEncoderCursor(battle_id=battle['battle_id'],seed=battle['seed'])
    adapter.reset(stream_id=stream_id,battle_id=battle['battle_id'])
    boundaries=views=0
    for row in rows:
        if not isinstance(row,dict) or cursor.closed:raise ValueError('invalid or post-terminal record')
        if row.get('event')=='end':
            cursor.close(row);continue
        projection=cursor.advance(row)
        adapter.feed(projection.trusted_nonrequest_delta)
        boundaries+=1
        for view in projection.views:
            actual=adapter.encode(json.loads(view.own_request_json),owner_side=int(view.seat[1])-1)
            kwargs={}
            if with_forward:
                reference=json.loads(view.own_reference_json)
                # Only the owning observation tensors enter either graph.
                kwargs=dict(actual_forward=adapter.forward(actual),
                    reference_forward=adapter.forward({k:reference[k] for k in SHAPES}))
            tally.add(view,actual,**kwargs);views+=1
    if not cursor.closed:raise ValueError('complete terminal record required')
    return dict(battle_id=battle['battle_id'],boundaries=boundaries,views=views,
        source_lines=cursor.source_lines,source_prefix_sha256=cursor.source_prefix_sha256,
        terminal_validated_not_encoded=True)


@contextmanager
def literal_history(adapter,lines,*,successor=False):
    """V2 self_moves: a block in which `adapter`'s encodes read `lines` (the owner's literal history, requests included,
    ending with the encoded request) as its own_lines. Cleared on exit, also when the block raises, so a session adapter
    kept across requests never encodes a later request with this root's stale history. A function over any adapter (the
    protocol constructor's, phase_d_search's, the guard diagnostic's), not a method: their test doubles need no twin."""
    adapter.own_lines=tuple(lines)
    adapter._literal_successor=successor
    try:yield adapter
    finally:
        adapter.own_lines=None
        adapter._literal_successor=False


_K1_PRIORS={}


def _k1_prior(source):
    """The hash-pinned K1 prior of a bound source, built once per process (set_posterior_tables.k1_prior reads and hashes
    the generator table and refuses unless the result hashes to K1_PRIOR_SHA256); every owner fold of every game reuses
    it read-only (the reference copies its rows)."""
    from . import set_posterior_tables
    build=set_posterior_tables.k1_prior
    key=(source.metadata.source_hash,build)   # the builder too: a test that substitutes it never sees another's rows
    from gpu_engine.declared_device_source import declared,require_source
    name=declared(source.metadata.source_hash)
    if name is not None:   # a declared hash: the content is re-checked on every use, not only by the first build
        require_source(source,name,context='recorded encoder K1 prior')
    if key not in _K1_PRIORS:_K1_PRIORS[key]=build(source)
    if name is not None:   # and the cached prior is the lineage's, whoever wrote the cache entry
        from gpu_engine.declared_device_source import require_prior
        require_prior(_K1_PRIORS[key],name,context='recorded encoder K1 prior')
    return _K1_PRIORS[key]


class JaxRecordedAdapter:
    """Actual device fold/encode with atomic public-boundary host commitment."""
    def __init__(self,catalog,*,model=None,torch_module=None,owner_side=None,compiled_functions=None,law_prior=None):
        import jax
        from gpu_engine import v4_encoder
        self.jax=jax;self.encoder=v4_encoder;self.catalog=catalog
        # set_posterior_law: the host fold's prior (None: the hash-pinned K1 prior of the catalog's bound source; a dict of
        # source-order Fractions only for a literal test source K1 does not cover).
        self.law_prior=law_prior
        # The revision of the simulator that wrote the folded lines; the law fold's belief ledger replays its rules.
        # Authenticate the whole catalog and require every rule alias to hold one interned record, never a caller's
        # argument, so the host law fold and the device fold cannot replay different worlds.
        rules=v4_encoder.catalog_rules(catalog)
        self._admitted_rules=rules
        self._bound_catalog=catalog
        self.simulator_revision=rules.revision
        self._law_log=[];self._law_requests=[];self._law_folds={};self.last_law_inputs=None;self.last_law_fold=None;self.last_law_state=None
        self.model=model;self.torch=torch_module;self.registered={}
        if owner_side is not None and (type(owner_side) is not int or owner_side not in (0,1)):
            raise ValueError('absolute owning side must be zero or one')
        self.owner_side=owner_side
        if (model is None)!=(torch_module is None):raise ValueError('model and Torch supplied together')
        if model is not None:
            if model.training or any(p.dtype!=torch_module.float32 or p.device.type!='cpu' for p in model.parameters()):
                raise ValueError('CPU eval FP32 champion required')
        self.compiled_functions=compiled_functions
        if compiled_functions is None:
            self.step=jax.jit(lambda state,chunk:v4_encoder.fold_chunk(state,chunk,catalog))
            self.encode_step=jax.jit(lambda state,own,side:v4_encoder.encode(state,own,catalog,observer_sides=side))
            # set_posterior_law: the encode that also takes the host fold's law inputs (compiled on its first law call).
            self.law_encode_step=None
        else:
            compiled_functions.require_catalog(catalog)
            self.step,self.encode_step=compiled_functions.step,compiled_functions.encode_step
            # The compiled-function seam's law encode (live_protocol_runtime.CompiledEncoderFunctions; None when the law
            # is off or the functions predate it).
            self.law_encode_step=getattr(compiled_functions,'law_encode_step',None)

    def _check_catalog_rules(self):
        if self.catalog is not self._bound_catalog:
            raise ValueError('recorded encoder catalog identity drift')
        if not getattr(self,'_catalog_checked',False):
            rules=self.encoder.catalog_rules(self.catalog)
        else:
            from gpu_engine import replay_rules_device
            replay_rules_device._not_tracing()
            paths=replay_rules_device.rule_paths(self.encoder.Catalog)
            rules=replay_rules_device.require_compiled(replay_rules_device._resolve(self.catalog,paths[0]))
            replay_rules_device._require_aliases(self.catalog,paths,rules)
            if self.catalog.self_moves is not None and self.catalog.self_moves.moves.device.rules is not rules:
                raise replay_rules_device.ReplayRuleError(
                    'catalog alias self_moves.moves.device.rules does not hold the admitted rules')
        if rules is not self._admitted_rules or self.simulator_revision != rules.revision:
            raise ValueError('recorded encoder catalog replay-rule drift')
        return rules

    def _check_compiled_functions(self):
        if self.compiled_functions is not None:
            if not getattr(self,'_catalog_checked',False):self.compiled_functions.require_catalog(self.catalog)
            if (self.step is not self.compiled_functions.step
                    or self.encode_step is not self.compiled_functions.encode_step
                    or self.law_encode_step is not getattr(self.compiled_functions,'law_encode_step',None)):
                raise ValueError('compiled encoder function binding drift')

    @contextmanager
    def checked_catalog(self):
        """A block (one live request) in which the compiled catalog's full structure walk runs once, here on entry, instead of on
        every reset/feed/encode inside it; the function-binding identity check still runs on every call. Outside it, every
        call checks in full as before."""
        self._check_compiled_functions();self._check_catalog_rules();self._catalog_checked=True
        try:yield self
        finally:self._catalog_checked=False

    def reset(self,*,stream_id,battle_id):
        from gpu_engine import public_wire
        self._check_compiled_functions()
        self._check_catalog_rules()
        if (type(stream_id) is not int or not 0<stream_id<2**31 or stream_id in self.registered
                or not isinstance(battle_id,str) or not battle_id.strip() or battle_id in self.registered.values()):
            raise ValueError('fresh unique stream/battle registration required')
        self.stream_ids=np.array([stream_id],np.int32);self.battle_id=battle_id
        # V2 self_moves: the owner's protocol history (fed lines plus the requests it encodes, in order) and an explicit
        # override a caller sets for one block (literal_history); both read only under masks.self_moves.
        self._own_log=[];self._own_requests=[];self.own_lines=None
        self._switch_log=[]   # every fed line that shows an installation or orders one (switch_history)
        from .own_moves import OwnMoveHistory, pressure_species
        self._move_history=(OwnMoveHistory(simulator_revision=self.simulator_revision,
                                           pressure_species=pressure_species(self.catalog.source))
                            if getattr(self.catalog,'self_moves',None) is not None else None)
        self._root_set_posterior=None
        # Workstream P's set_posterior_law: the owner's history for the host fold (fed lines plus encoded requests).
        self._law_log=[];self._law_requests=[];self._law_folds={};self.last_law_inputs=None;self.last_law_fold=None;self.last_law_state=None
        owners=None if self.owner_side is None else np.array([self.owner_side],np.int32)
        self.state=self.encoder.initialize(self.catalog,stream_ids=self.jax.numpy.asarray(self.stream_ids),owner_sides=owners)
        self.host=public_wire.WireState();self.bindings=None;self.registered[stream_id]=battle_id

    def feed(self,lines):
        from gpu_engine import public_inputs,public_wire
        self._check_compiled_functions()
        self._check_catalog_rules()
        if not isinstance(lines,tuple) or any(not isinstance(line,str) or line.startswith('|request|') for line in lines):
            raise ValueError('non-request source delta required')
        host=self.host;projections=[]
        for index,line in enumerate(lines):
            try:host,projection=public_wire.project_line(host,line,**self.encoder.wire_kwargs(self.catalog))
            except ValueError as error:
                kind=line.split('|')[1] if line.startswith('|') else 'malformed'
                raise ValueError('wire refused kind='+kind+' offset='+str(index)+' sha256='+hashlib.sha256(line.encode()).hexdigest()) from error
            projections.append(projection)
        bindings=self.bindings
        if projections:
            bindings={name:np.asarray(getattr(projections[0],name),np.uint32) for name in (
                'species_binding','ability_binding','move_binding','item_binding','context_binding','field_binding',
                'active_binding','damage_binding','type_binding','sleep_binding','toxic_binding','tendency_binding')}
        if bindings is None:raise ValueError('complete source prefix must precede first decision')
        events=[event for projection in projections for event in projection.events]
        state=self.state
        for chunk in public_inputs.pack_chunks(self.stream_ids,[events],source_binding=self.catalog.source.device.binding,**bindings):
            state,error=self.step(state,chunk)
            if np.any(np.asarray(error)!=0):raise ValueError('JAX public fold refused boundary')
        # A late host/device failure leaves both previous public cursors intact.
        self.state,self.host,self.bindings=state,host,bindings
        self._root_set_posterior=None
        self._switch_log.extend(line for line in lines if line.split('|')[1:2] and line.split('|')[1] in ('switch','drag','replace','turn','move'))
        if getattr(self.catalog,'self_moves',None) is not None:self._own_log.extend(lines)
        if getattr(self.catalog.masks,'set_posterior_law',None) is not None:self._law_log.extend(lines)

    def switch_history(self):
        """This stream's switch, drag, turn and move lines since reset, in order: the whole installation history of the
        folded state, which a B2 root's public party order is replayed from (gpu_engine/party_order.host_public_history)."""
        return tuple(self._switch_log)

    def own_history(self,request):
        """V2 self_moves: the owner's protocol history up to and including `request`: the caller's literal own_lines inside
        a literal_history(adapter, lines) block (the protocol constructor, phase_d_search, the guard diagnostic), else this adapter's log of
        fed lines and encoded requests. The log is exact when every own move request is encoded in order (the recorded and
        live actor flows)."""
        if self.own_lines is not None:return tuple(self.own_lines)
        if not (self._own_requests and self._own_requests[-1]==request):
            self._own_log.append('|request|'+json.dumps(request,separators=(',',':')));self._own_requests.append(request)
        return tuple(self._own_log)

    def law_history(self,request):
        """set_posterior_law: the owner's protocol history up to and including `request` for the host fold: the caller's
        literal own_lines inside a literal_history block, else this adapter's log of fed lines and encoded requests."""
        if getattr(self,'own_lines',None) is not None:return tuple(self.own_lines)
        if not (self._law_requests and self._law_requests[-1]==request):
            self._law_log.append('|request|'+json.dumps(request,separators=(',',':')));self._law_requests.append(request)
        return tuple(self._law_log)

    def law_fold(self,owner_side,*,fresh=False):
        """The host fold of the shared set-posterior law for one owner (K1 prior, the catalog's bound source and dex). One per
        game (reset clears them): the reference's strike cache is keyed by line index within a history, so a literal
        history (fresh=True) gets its own fold."""
        fold=None if fresh else self._law_folds.get(owner_side)
        if fold is None:
            from gpu_engine.device_set_posterior import bound_source
            from .set_posterior_law_fold import HostFold
            source=bound_source(self.catalog.source.source_hash)
            from gpu_engine.declared_device_source import declared,refuse_prior_override
            if self.law_prior is not None and (name:=declared(source.metadata.source_hash)) is not None:
                refuse_prior_override(name,context='recorded encoder host fold')
            prior=self.law_prior if self.law_prior is not None else _k1_prior(source)
            fold=HostFold(source=source,dex=self.catalog.dex,prior=prior,
                owner=('p1','p2')[owner_side],law=self.catalog.masks.set_posterior_law,
                simulator_revision=self.simulator_revision)
            if not fresh:self._law_folds[owner_side]=fold
        return fold

    def bind_set_posterior(self,payload,*,game_sha256):
        """Bind a fresh owning-root payload before B2 root extraction encodes it."""
        from pokezero.set_posterior import feature_rows
        feature_rows(payload,self.catalog.source,game_sha256=game_sha256)
        self._root_set_posterior=(json.loads(json.dumps(payload)),game_sha256)

    def encode(self,request,*,owner_side,set_posterior_payload=None,game_sha256=None):
        self._check_compiled_functions()
        self._check_catalog_rules()
        if getattr(getattr(self,'host',None),'deferred_activation',None) is not None:
            # A held line must be completed by its very next public line, never by a decision.
            raise ValueError('public wire holds an incomplete Destiny Bond sequence at a decision boundary')
        if self.owner_side is not None and owner_side != self.owner_side:
            raise ValueError('request owner differs from owning stream')
        own_lines=None if getattr(self.catalog,'self_moves',None) is None else [self.own_history(request)]
        history={} if own_lines is None else dict(move_histories=[self._move_history])
        own=self.encoder.parse_own_requests(self.catalog,[request],owner_sides=[owner_side],own_lines=own_lines,**history)
        side=self.jax.numpy.array([owner_side],self.jax.numpy.int32)
        law=getattr(self.catalog.masks,'set_posterior_law',None)
        if law is not None:
            from gpu_engine.set_posterior_features import compile_law_inputs
            if self.law_encode_step is None:
                # The compiled-function seam (the live actor's) must carry the law encode; never a private recompile there.
                if self.compiled_functions is not None:raise ValueError('compiled encoder functions carry no set_posterior_law encode')
                self.law_encode_step=self.jax.jit(lambda state,own,side,post:
                    self.encoder.encode(state,own,self.catalog,observer_sides=side,set_posterior=post))
            # Only the constructor can certify a literal prefix as the successor of this session.
            fresh=self.own_lines is not None and not getattr(self,'_literal_successor',False)
            fold=self.law_fold(owner_side,fresh=fresh)
            history=self.law_history(request)
            try:
                rows=fold.state(history)
            except Exception:
                if not fresh:self._law_folds.pop(owner_side,None)
                raise
            self.last_law_state=rows
            # The fold and history this encode used: a law-3 search root (phase_d_live_worlds.from_b2) seeds its device fold
            # from the same host fold state (HostFold.views of the same lines is a cached read).
            self.last_law_fold=(fold,history)
            inputs=compile_law_inputs(rows,self.catalog,self.state,owner=owner_side,law=law,prior=self.law_prior)
            out=self.law_encode_step(self.state,own,side,inputs);self.last_law_inputs=inputs
        elif self.catalog.masks.set_posterior_narrowing:
            from gpu_engine.set_posterior_features import compile_inputs
            if set_posterior_payload is None and getattr(self,'_root_set_posterior',None) is not None:
                set_posterior_payload,game_sha256=self._root_set_posterior
            if set_posterior_payload is None:raise ValueError('root set posterior payload required')
            inputs=compile_inputs(set_posterior_payload,self.catalog,self.state,owner=owner_side,game_sha256=game_sha256)
            if not hasattr(self,'_set_posterior_encode'):
                self._set_posterior_encode=self.jax.jit(lambda state,own,side,post:
                    self.encoder.encode(state,own,self.catalog,observer_sides=side,set_posterior=post))
            out=self._set_posterior_encode(self.state,own,side,inputs)
        else:out=self.encode_step(self.state,own,side)
        observation=out.observation
        valid=bool(np.asarray(observation.admitted).all()) and not np.asarray(out.pending_numeric_columns).size
        for name,coverage in (('numeric_features','numeric_written'),('categorical_ids','categorical_written')):
            values=np.asarray(getattr(observation,name));written=np.asarray(getattr(observation,coverage))
            # Masks name applicable writer cells. Other token/column pairs
            # retain source zero defaults; every column must still be installed
            # somewhere, and an unwritten nonzero cell can never be admitted.
            valid &= bool(written.any(axis=(0,1)).all()) and not np.any(values[~written]!=0)
        if not valid:raise ValueError('incomplete or refused JAX observation')
        return {name:np.asarray(getattr(observation,name))[0] for name in SHAPES}

    def forward(self,observation):
        if self.model is None:raise ValueError('no frozen champion supplied')
        torch=self.torch
        tensors={}
        for name in ('numeric_features','categorical_ids','token_type_ids','attention_mask'):
            dtype=np.float32 if name=='numeric_features' else np.bool_ if name=='attention_mask' else np.int64
            value=np.array(observation[name],dtype=dtype,copy=True)[None,None]
            tensors[name]=torch.from_numpy(value)
        with torch.no_grad():out=self.model(**tensors,history_mask=torch.ones((1,1),dtype=torch.bool))
        return dict(policy_logits=out.policy_logits.detach().cpu().numpy()[0],value=out.value.detach().cpu().numpy()[0])
