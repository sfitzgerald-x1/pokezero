"""Explicit v5 raw actor over the original owning protocol encoder.

No runner/CLI dispatch changes. A factory owns immutable archived weights and
pure JITs; each game owns a fresh original public fold and only its own request.
The original V4 observation remains authoritative for routing. The SAME actual
encode_step result supplies the reviewed six public belief rows exactly once.
"""
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, replace
import json
import math
import threading
from types import MappingProxyType
import time
import weakref

import jax
import jax.numpy as j
import numpy as np

from pokezero import live_protocol_actor as live, v5_contract as c
from pokezero.live_protocol_runtime import CompiledEncoderFunctions
from pokezero.neural_policy import _greedy_action_index, _sample_action
from pokezero.policy import PolicyDecision
from . import v5_model as model, v5_observation as observation
from .v5_evaluation_sampling import EvaluationDraw


@dataclass(frozen=True,eq=False)
class Factory:
    contract:object
    catalog:object
    params:object
    config:object
    adapter:object
    metadata:str
    encoder:object
    append:object
    forward:object
    learner_seconds:float
    deterministic:bool
    compute_dtype:str
    allow_maybe_trapped_switches: bool = False
    # A per-game backend class in place of _Backend (with_backend): the Foul Play search arm's actor, or the raw arm's
    # timing backend. None is the raw actor.
    backend: object = None

    @property
    def encoder_kind(self):return 'jax-owning'

    def actor(self,runtime):
        if runtime is not self:raise ValueError('explicit original v5 factory runtime required, no legacy tuple')
        return self.create_actor()

    def create_actor(self):
        _checked(self)
        holder={}
        backend_class=_Backend if self.backend is None else self.backend
        def backend(contract,**game):
            result=backend_class(self,contract,**game);holder['backend']=result;return result
        def policy(contract):
            current=holder['backend']
            select,reset=current.select_action,current.reset_policy
            class V5Policy(live.RawPolicy):
                def reselect(self, original, observation, *, rng):
                    self._validate()
                    decision = current.reselect(original, observation, rng=rng)
                    self._validate()
                    return decision

            result=V5Policy(contract,select,reset)
            def validate():
                _checked(self);current._check_namespace()
                if (current.factory is not self or not live._same_callable(result._select_action,select)
                        or not live._same_callable(result.reset,reset)):
                    raise ValueError('original v5 raw callback/owning provider drift')
            result._validate=validate;return result
        return Actor(self,backend_factory=backend,policy_factory=policy)


_FACTORIES=weakref.WeakKeyDictionary()


def _host():
    if isinstance(j.zeros((),j.int32),jax.core.Tracer):raise ValueError('v5 protocol host boundary cannot be traced')


def catalog_law_declaration(catalog):
    """The (version, law hash) a serving B2 catalog encodes with: its masks' set_posterior_law over the frozen K1 prior and
    the catalog's own bound source (posterior_law_flag.declaration); (None, None) when the law is off."""
    from pokezero.posterior_law_flag import check,declaration
    law=check(getattr(catalog.masks,'set_posterior_law',None),context='serving catalog')
    if law is None:return None,None
    # The prior is the catalog source's own: the frozen K1 prior for the default source, a declared set source's lineage
    # prior for its source (pokezero.set_source).
    from pokezero.set_source import law_inputs,name_of_source_hash
    prior_sha256=law_inputs(name_of_source_hash(catalog.source.source_hash))[0]
    return declaration(law,prior_sha256=prior_sha256,source_binding=catalog.source.source_hash)


def archive_law(path):
    """The set_posterior_law version an actor archive's metadata declares (None when off), read before its digest check so
    an evaluator can compile the matching serving catalog. load_factory then binds the digest and refuses any (version,
    law hash) that differs from that catalog's (take_declaration), so this read only chooses the catalog."""
    from pokezero.posterior_law_flag import read_declaration
    with np.load(path,allow_pickle=False) as archive:
        metadata=json.loads(archive['metadata_json'].tobytes())
    return read_declaration(metadata,context='v5 archive')[0]


def archive_set_source(path):
    """The set source an actor archive's metadata declares (None = the default), read before its digest check so an
    evaluator or server can build that set source's catalog and contract. load_factory then binds the digest and refuses
    any archive whose set source is not the contract's (v5_model.load and take_declaration): this read only chooses."""
    from pokezero.set_source import read_declaration
    with np.load(path,allow_pickle=False) as archive:
        metadata=json.loads(archive['metadata_json'].tobytes())
    return read_declaration(metadata,context='v5 archive')[0]


def archive_mechanics_revision(path):
    """The mechanics revision an actor archive's metadata declares (None = the champion's), read like archive_set_source:
    it only chooses the contract; load_factory binds the digest and refuses any difference."""
    from pokezero.mechanics_revision import read_declaration
    with np.load(path,allow_pickle=False) as archive:
        metadata=json.loads(archive['metadata_json'].tobytes())
    return read_declaration(metadata,context='v5 archive')


def take_declaration(metadata,*,contract,catalog):
    """V2 self_moves: the serving contract and B2 catalog for an archive with this metadata. Its declared self_moves
    (v5_model.export writes metadata['self_moves'] only when on; absent = off) is TAKEN, never refused: an on archive is
    served and evaluated on, an off archive off. The catalog is recompiled from its own source, dex and vocabulary only
    when the declaration differs (self_moves is encode-only, so the fold binding is unchanged).

    The set-posterior law is REFUSED on any difference, never taken: the archive's (set_posterior_law,
    set_posterior_law_sha256) must equal the serving catalog's (catalog_law_declaration) and the contract's version the
    catalog's. A law-3 archive on a law-off catalog, a law-off archive on a law catalog and a law hash bound to another
    prior or source all refuse; a law-off archive on a law-off catalog (neither key) is served exactly as before."""
    from . import v4_encoder
    from pokezero.posterior_law_flag import read_declaration,require_equal_declaration
    # A declared set source is REFUSED on any difference, never taken: the archive's must be the contract's, and the
    # catalog's source the contract's (both absent: the default, served exactly as before).
    from pokezero import set_source as declared_source
    declared_source.require_equal(declared_source.read_declaration(metadata,context='v5 archive')[0],getattr(contract,'set_source',None),
        context='v5 serving contract')
    if getattr(contract,'set_source',None) is not None and catalog.source.source_hash!=contract.belief_set_source_hash:
        raise ValueError(f"v5 serving catalog: its source is not set source '{contract.set_source}''s")
    from pokezero import mechanics_revision as declared_mechanics   # likewise refused, never taken
    declared_mechanics.require_equal(declared_mechanics.read_declaration(metadata,context='v5 archive'),
        getattr(contract,'mechanics_revision',None),context='v5 serving contract')
    if contract.set_posterior_law!=getattr(catalog.masks,'set_posterior_law',None):
        raise ValueError('serving contract and catalog set_posterior_law differ')
    require_equal_declaration(read_declaration(metadata,context='v5 archive'),catalog_law_declaration(catalog),
        context='v5 serving catalog')
    declared=metadata.get('self_moves',False)
    if type(declared) is not bool:raise ValueError('v5 archive self_moves must be a bool')
    if contract.self_moves==declared and bool(getattr(catalog.masks,'self_moves',False))==declared:return contract,catalog
    v4_encoder.check_catalog(catalog)
    contract=replace(contract,self_moves=declared)
    catalog=v4_encoder.compile_encoder(catalog.source,catalog.dex,catalog.vocabulary,simulator_revision=v4_encoder.catalog_rules(catalog).revision,checkpoint_sha256=catalog.checkpoint_sha256,
        feature_masks=contract.encoder_masks())
    return contract,catalog


# The serving catalogs this module ISSUED for a declared contract (compile_declared_catalog): issuance lookup by the
# catalog's id, holding a weak reference to the catalog object (evicted when collected so issued catalogs are never
# retained forever and recycled ids are never accepted) and the record it was compiled under. load_factory serves a
# declared contract only on a catalog it finds here, by `is`.
_ISSUED_CATALOGS={}


def _evict_issued_catalog(key,ref):
    entry=_ISSUED_CATALOGS.get(key)
    if entry is not None and entry[0] is ref:
        _ISSUED_CATALOGS.pop(key,None)


def compile_declared_catalog(contract,*,checkout,source,vocabulary,checkpoint_sha256):
    """The serving catalog of a DECLARED contract, compiled HERE from verified inputs only, and issued.

    ``checkout``: the verified mechanics checkout (pokezero.declared_binding), at the contract's Showdown revision; the
    catalog's dex is the verifier's. ``source``: the belief set source, whose hash is the contract's and, for a declared
    set source, whose payload (recomputed from its content) is the lineage's. ``vocabulary``: exactly a
    CategoryVocabulary whose tokens digest is the contract's and, for a declared set source, whose full binding and
    size are the lineage's. A caller-built catalog is never accepted for a declared contract: load_factory refuses any
    catalog this function did not issue, and any issued for another contract."""
    from . import public_belief,v4_encoder
    from pokezero import declared_binding,set_source as declared_source
    from pokezero.category_vocab import CategoryVocabulary
    from pokezero.randbat import Gen3RandbatSource
    live.ActorContract.require_set_source_fields(contract)
    name,revision=contract.set_source,contract.mechanics_revision
    if name is None and revision is None:
        raise ValueError('declared serving catalog: the contract declares neither a set source nor a mechanics revision')
    checked=declared_binding.check_checkout(checkout,context='declared serving catalog')
    if checked.revision!=contract.showdown_revision:
        raise ValueError("declared serving catalog: the verified checkout is not at the contract's Showdown revision")
    if type(source) is not Gen3RandbatSource or type(source.metadata.source_hash) is not str:
        raise ValueError('declared serving catalog: the belief source is exactly a Gen3RandbatSource')
    if source.metadata.source_hash!=contract.belief_set_source_hash:
        raise ValueError("declared serving catalog: the belief source is not the contract's")
    if type(vocabulary) is not CategoryVocabulary or live._vocab_sha(vocabulary)!=contract.category_vocab_sha256:
        raise ValueError("declared serving catalog: the category vocabulary is not the contract's")
    if name is not None:
        record=declared_source.lineage(name)
        if declared_source.source_payload_sha256(source)!=record.source_payload_sha256:
            raise ValueError(f"declared serving catalog: the belief source's content is not set source '{name}''s")
        if declared_source.vocabulary_identities(vocabulary)!=(record.category_vocabulary_sha256,
                record.category_vocabulary_binding,record.category_vocab_size):
            raise ValueError(f"declared serving catalog: the category vocabulary is not set source '{name}''s")
    if type(checkpoint_sha256) is not str or len(checkpoint_sha256)!=64:
        raise ValueError('declared serving catalog: an exact sha256 checkpoint digest is required')
    dex=declared_binding.checked_dex(checked,context='declared serving catalog')   # a fresh copy of the verifier's own
    # The fold replays this verified checkout's protocol stream, so its ledger is bound to that checkout's revision.
    catalog=v4_encoder.compile_encoder(public_belief.compile_source(source),dex,vocabulary,
        simulator_revision=checked.revision,checkpoint_sha256=checkpoint_sha256,feature_masks=contract.encoder_masks())
    key=id(catalog)
    ref=weakref.ref(catalog,lambda dead,k=key:_evict_issued_catalog(k,dead))
    _ISSUED_CATALOGS[key]=(ref,contract,checked,declared_binding.dex_sha256(dex))
    return catalog


def _issued_catalog(catalog,contract):
    """Refuse a declared contract's catalog this module did not issue, or issued for another contract or checkout."""
    from . import v4_encoder
    from pokezero import declared_binding
    entry=_ISSUED_CATALOGS.get(id(catalog))
    if entry is None or entry[0]() is not catalog:
        raise ValueError('v5 factory: a declared contract is served only on a catalog compile_declared_catalog issued')
    if entry[1]!=contract:
        raise ValueError('v5 factory: the declared catalog was issued for another contract')
    declared_binding.check_checkout(entry[2],context='v5 factory')
    if declared_binding.dex_sha256(catalog.dex)!=entry[3]:
        raise ValueError("v5 factory: the declared catalog's dex was changed after it was issued")
    v4_encoder.check_catalog(catalog)


def load_factory(archive,*,catalog,contract,expected_archive_sha256,expected_checkpoint_sha256,
        expected_category_vocabulary_sha256,expected_label_vocabulary_sha256,compute_dtype='float32',
        learner_seconds=60.,deterministic=True,enable_v5=False,allow_maybe_trapped_switches=False,expected_set_source=None,
        expected_mechanics_revision=None,expected_v5_calc_sha256=None,expected_set_posterior_law=model.UNSTATED):
    """Load only the externally digest-bound explicit v5 archive, never legacy. ``expected_set_source``: the declared set
    source the catalog and contract are built on (None = the default); the archive must declare exactly it.
    ``expected_mechanics_revision`` likewise (None = the champion's). ``expected_set_posterior_law``: the run's law
    version (None = off), which a declared archive requires and is compared with (v5_model.load); unstated, only an
    undeclared archive loads, exactly as before."""
    _host()
    if enable_v5 is not True:raise ValueError('explicit v5 protocol enablement required')
    if (type(contract) is not live.ActorContract or type(deterministic) is not bool or compute_dtype not in ('float32','bfloat16')
            or type(allow_maybe_trapped_switches) is not bool
            or isinstance(learner_seconds,bool) or not isinstance(learner_seconds,(int,float))
            or not math.isfinite(learner_seconds) or not 0<learner_seconds<=60):
        raise ValueError('original owning contract and learner budget<=60s required')
    params,config,metadata=model.load(archive,enable_v5=True,
        expected_archive_sha256=expected_archive_sha256,expected_checkpoint_sha256=expected_checkpoint_sha256,
        expected_category_vocabulary_sha256=expected_category_vocabulary_sha256,
        expected_label_vocabulary_sha256=expected_label_vocabulary_sha256,expected_set_source=expected_set_source,
        expected_mechanics_revision=expected_mechanics_revision,
        **({} if expected_v5_calc_sha256 is None else dict(expected_v5_calc_sha256=expected_v5_calc_sha256)),
        **({} if expected_set_posterior_law is model.UNSTATED else dict(expected_set_posterior_law=expected_set_posterior_law)))
    # Revalidate the contract and check expectation types before any comparison.
    live.ActorContract.require_set_source_fields(contract)
    if expected_set_source is not None and type(expected_set_source) is not str:
        raise ValueError(f'v5 factory: expected_set_source must be None or an exact str, '
                         f'not {type(expected_set_source).__name__}')
    if expected_mechanics_revision is not None and type(expected_mechanics_revision) is not str:
        raise ValueError(f'v5 factory: expected_mechanics_revision must be None or an exact str, '
                         f'not {type(expected_mechanics_revision).__name__}')
    declared=contract.set_source
    if declared!=expected_set_source:
        raise ValueError(f"v5 factory: the contract's set source {declared!r} is not the expected {expected_set_source!r}")
    mechanics=contract.mechanics_revision
    if mechanics!=expected_mechanics_revision:
        raise ValueError(f"v5 factory: the contract's mechanics revision {mechanics!r} is not the expected "
                         f"{expected_mechanics_revision!r}")
    if (declared is not None or mechanics is not None) and expected_set_posterior_law is not model.UNSTATED:
        if expected_set_posterior_law is not None and type(expected_set_posterior_law) is not int:
            raise ValueError(f'v5 factory: expected_set_posterior_law must be None or an exact int, '
                             f'not {type(expected_set_posterior_law).__name__}')
        if contract.set_posterior_law!=expected_set_posterior_law:
            raise ValueError(f"v5 factory: the contract's set_posterior_law {contract.set_posterior_law!r} is not the "
                             f"expected {expected_set_posterior_law!r}")
    if declared is not None or mechanics is not None:
        # ...and is served only on a catalog this module compiled from verified inputs and issued for that contract
        _issued_catalog(catalog,contract)
    # V2 self_moves: the digest-bound archive's declaration is taken (take_declaration), so every V5 serving and evaluation
    # builder (v5_evaluation, v5_endpoint, v5_foulplay.load_and_run) serves an on archive on and an off archive off; the
    # factory's contract and catalog are the taken ones. The encoder functions are compiled for that catalog.
    contract,catalog=take_declaration(metadata,contract=contract,catalog=catalog)
    encoder=CompiledEncoderFunctions(catalog)
    if (contract.checkpoint_sha256!=expected_checkpoint_sha256
            or contract.model_config_sha256!=c._sha(config.metadata())
            # The original routing contract hashes literal tokens. V5's model
            # namespace additionally hashes aliases/OOV settings; the original
            # append compiler checks that full hash against THIS same catalog.
            or contract.category_vocab_sha256!=live._vocab_sha(catalog.vocabulary)
            or config.category_vocabulary_sha256!=expected_category_vocabulary_sha256
            or contract.belief_set_source_hash!=catalog.source.source_hash
            or contract.categorical_vocab_size!=config.category_vocab_size
            or catalog.checkpoint_sha256!=expected_checkpoint_sha256
            or metadata['weights_archive_sha256']!=expected_archive_sha256):
        raise ValueError('same explicit v5 archive/config/source/encoder namespace required')
    # The catalog's move ledger must replay the contract's own world: refuse rules of another revision.
    from .public_moves import require_simulator_revision
    # catalog_rules: the authenticated catalog's one record, held by every rule alias it consumes, not one alias's.
    from .v4_encoder import catalog_rules
    require_simulator_revision(catalog_rules(catalog),contract.showdown_revision,world="the serving contract's Showdown checkout")
    adapter=observation.compile_adapter(catalog,model_config=config)
    # JAX arrays are immutable. No mutable NumPy tensor can drift underneath a
    # cached inference closure after the original archive digest check.
    params=MappingProxyType({name:j.asarray(value) for name,value in params.items()})
    if getattr(catalog.masks,'set_posterior_law',None) is None:
        append=jax.jit(lambda encoded,state,side:observation.append_device(encoded,state,adapter,observer_sides=side))
    else:
        # set_posterior_law: the v5 tail from the SAME host-fold law inputs the captured B2 encode consumed.
        append=jax.jit(lambda encoded,state,side,post:observation.append_law_device(encoded,state,adapter,
            observer_sides=side,law_inputs=post))
    forward=jax.jit(lambda inputs:model.forward(params,inputs,config,compute_dtype=compute_dtype))
    result=Factory(contract,catalog,params,config,adapter,json.dumps(metadata,sort_keys=True,allow_nan=False),
        encoder,append,forward,float(learner_seconds),deterministic,compute_dtype,allow_maybe_trapped_switches)
    _FACTORIES[result]=tuple(getattr(result,name) for name in result.__dataclass_fields__)
    from pokezero.owning_worker_runtime import register_factory
    register_factory(result,lambda:dict(fold=encoder.step,
        encode=encoder.encode_step if encoder.law_encode_step is None else encoder.law_encode_step,append=append,forward=forward))
    _checked(result);return result


def with_backend(factory,backend):
    """The same immutable factory (weights, catalog, compiled functions, flags) whose actors use `backend`, a _Backend
    subclass, for each game: the Foul Play search arm's owning actor over the raw actor's encode, forward and choice routing
    (gpu_engine.v5_live_search), or a raw arm's per-decision timing backend."""
    _checked(factory)
    if type(backend) is not type or not issubclass(backend,_Backend):raise ValueError('a _Backend subclass required')
    result=replace(factory,backend=backend)
    _FACTORIES[result]=tuple(getattr(result,name) for name in result.__dataclass_fields__)
    # The same compiled functions as the factory it wraps: reuse its registered lookup (owning_worker_runtime), so a law
    # catalog's law encode step is counted exactly as for the raw actor.
    from pokezero.owning_worker_runtime import _ENCODERS,register_factory
    register_factory(result,_ENCODERS[factory])
    return _checked(result)


_REQUEST=threading.local()


@contextmanager
def _request_scope(factory):
    """One live request (a decision) on this thread: the factory's full checks run once, here on entry (the compiled
    catalog's structure walk, its encoder plan and the adapter); inside the block `_checked` keeps every identity check
    of the factory record and skips only the repeated walks, which nothing in one request can make differ. A refusal of
    any kind still raises at the next request's entry."""
    _checked(factory)
    previous=getattr(_REQUEST,'factory',None)
    _REQUEST.factory=factory
    try:yield factory
    finally:_REQUEST.factory=previous


def _checked(factory):
    _host();record=_FACTORIES.get(factory) if type(factory) is Factory else None
    if record is None or any(getattr(factory,name) is not value for name,value in zip(factory.__dataclass_fields__,record)):
        raise ValueError('original immutable v5 protocol factory required')
    if getattr(_REQUEST,'factory',None) is factory:return factory   # walked at this request's entry (_request_scope)
    factory.encoder.require_catalog(factory.catalog)
    if observation.check_adapter(factory.adapter) is not factory.catalog:
        raise ValueError('same original retained catalog required')
    return factory


def check_factory(factory):return _checked(factory)


def prime_evaluation(factory, *, battle_id, seed, owner_lines):
    """Compile on isolated opening requests without selecting or submitting a choice."""
    _checked(factory)
    with jax.default_matmul_precision('highest'),jax.enable_x64(False):
        for seat in ('p1','p2'):
            actor=factory.create_actor()
            actor.begin_game(battle_id=battle_id, owner=seat, seed=seed, stream_id=1)
            try:
                actor.accept_owner_stream(battle_id=battle_id, owner=seat, generation=actor.generation,
                    prefix_sha256=actor.prefix_sha256, lines=tuple(owner_lines[seat]))
                snapshot=actor.snapshot_boundary()
                # This disposable actor never enters an assay. It only lowers
                # the owning encode and forward and is closed before play.
                backend=actor._backend
                backend.deadline=math.inf
                backend.encode(snapshot)
                jax.block_until_ready(factory.forward(backend.pending[2]))
            finally:
                actor.close_game()


class _CaptureFunctions:
    """Per-game read-only capture at the existing compiled-function API seam."""
    def __init__(self,backend,encoder):
        self.encoder=encoder;self.catalog=encoder.catalog;self.step=encoder.step;self.calls=0
        def encode(state,own,side):
            # The original JaxRecordedAdapter calls THIS once, then validates
            # admission/column coverage and returns the identical V4 prefix.
            result=encoder.encode_step(state,own,side)
            self.calls+=1
            backend.captured=(state,result,side,None)
            return result
        self.encode_step=encode;self._encode=encode
        self.law_encode_step=self._law_encode=None
        law=getattr(encoder,'law_encode_step',None)
        if law is not None:
            def law_encode(state,own,side,post):
                # set_posterior_law: the adapter's incremental host fold supplies `post` (LawInputs); the same inputs
                # then give the v5 tail (Factory.append), so the capture keeps them.
                result=law(state,own,side,post)
                self.calls+=1
                backend.captured=(state,result,side,post)
                return result
            self.law_encode_step=self._law_encode=law_encode

    def require_catalog(self,catalog):
        self.encoder.require_catalog(catalog)
        if (catalog is not self.catalog or self.step is not self.encoder.step or self.encode_step is not self._encode
                or self.law_encode_step is not self._law_encode
                or (self.law_encode_step is None)!=(getattr(self.encoder,'law_encode_step',None) is None)):
            raise ValueError('owning encode capture function drift')


class _Backend(live.JaxBackend):
    def __init__(self,factory,contract,**game):
        _checked(factory)
        self.factory=factory;self.captured=None;self.pending=None;self.deadline=None;self.last_inputs=None
        self.pending_capture=None;self.last_capture=None
        self.last_policy = None
        functions=_CaptureFunctions(self,factory.encoder)
        super().__init__(contract,catalog=factory.catalog,compiled_functions=functions,**game)

    def ingest(self,lines):
        # The caller supplies one owning stream. Reject the available definite
        # violations before the original fold; do not turn an omniscient split
        # or an exact peer-HP packet into public actor facts.
        peer='p2' if self.owner=='p1' else 'p1'
        for line in lines:
            parts=line.split('|')
            if len(parts)>1 and parts[1]=='split':raise ValueError('isolated owning stream required')
            health=[]
            if len(parts)>4 and parts[1] in ('switch','drag','replace'):health.append((parts[2],parts[4]))
            elif len(parts)>3 and parts[1] in ('-damage','-heal','-sethp'):
                health.append((parts[2],parts[3]))
                if parts[1]=='-sethp' and len(parts)>5:health.append((parts[4],parts[5]))
            if any(ident.startswith(peer) and '/' in hp and hp.split()[0].split('/',1)[1]!='100' for ident,hp in health):
                raise ValueError('exact peer HP cannot enter owning public actor')
        self.pending=None;self.last_inputs=None;self.pending_capture=None;self.last_capture=None
        self.last_policy = None
        super().ingest(lines)

    def budget(self):
        if self.deadline is None or time.monotonic()>=self.deadline:
            raise TimeoutError('v5 learner encode/forward/choice exceeded declared budget')

    def reset_policy(self):
        self.pending=None;self.last_inputs=None;self.pending_capture=None;self.last_capture=None
        self.last_policy = None

    def encode(self,snapshot):
        self.budget();_checked(self.factory);self.captured=None;self.pending=None
        self.pending_capture=None;self.last_capture=None
        self.last_policy = None
        arrays,targets=super().encode(snapshot)
        self.budget()
        if self.captured is None:raise ValueError('original same-call EncodedReport capture missing')
        state,encoded,side,post=self.captured;self.captured=None
        if state is not self.adapter.state:raise ValueError('owning public state changed during encode')
        if (post is None)!=(getattr(self.catalog.masks,'set_posterior_law',None) is None):
            raise ValueError('set_posterior_law encode capture differs from the serving catalog')
        if post is not None and post is not self.adapter.last_law_inputs:raise ValueError('law inputs changed during encode')
        appended=jax.block_until_ready(self.factory.append(encoded,state,side) if post is None
            else self.factory.append(encoded,state,side,post));self.budget()
        if not bool(np.asarray(appended.admitted).all()):
            raise ValueError('v5 public observation refused: '+str(np.asarray(appended.error).tolist()))
        columns=observation.actor_inputs(appended,self.factory.adapter)
        inputs={name:columns[name] for name in model.MODEL_INPUTS}
        for name in live.SHAPES:
            value=appended.legal_action_mask if name=='legal_action_mask' else getattr(appended,name)[:,:23]
            if not np.array_equal(np.asarray(value)[0],arrays[name]):
                raise ValueError('original V4 routing prefix differs from v5 actor input')
        self.pending_capture=(snapshot,state,encoded,appended,side)
        self.pending=(snapshot,arrays,inputs);return arrays,targets

    def select_action(self,routing,*,rng):
        self.budget();_checked(self.factory)
        if self.pending is None:raise ValueError('original owning encode must precede v5 raw policy')
        snapshot,arrays,inputs=self.pending
        expected_mask = arrays['legal_action_mask']
        if self.factory.allow_maybe_trapped_switches:
            from pokezero.showdown import _legal_action_mask
            request = live._packet(snapshot.own_request_line, self.owner)
            expected_mask = _legal_action_mask(request, allow_maybe_trapped=True)
        if (routing.metadata.get('owner_prefix_sha256')!=snapshot.prefix_sha256
                or routing.metadata.get('generation')!=snapshot.generation
                or routing.perspective.player_id!=self.owner
                or not np.array_equal(routing.legal_action_mask, expected_mask)
                or any(not np.array_equal(np.asarray(getattr(routing,name)),arrays[name])
                       for name in live.SHAPES if name != 'legal_action_mask')):
            raise ValueError('same original owning routing observation required')
        self.pending=None
        output=jax.block_until_ready(self.factory.forward(inputs));self.budget()
        logits=np.asarray(output.policy_logits)[0];value=float(np.asarray(output.value)[0])
        if (np.asarray(output.valid).shape!=(1,) or not bool(np.asarray(output.valid)[0])
                or logits.shape!=(9,) or not np.isfinite(logits).all() or not math.isfinite(value) or not -1<=value<=1):
            raise ValueError('finite valid v5 raw public policy/value required')
        if (type(rng) is EvaluationDraw and output.value_logits is not None
                and not np.isfinite(np.asarray(output.value_logits)).all()):
            raise ValueError('sampled S0 evaluation requires finite value logits')
        self.last_inputs=inputs
        self.last_capture=self.pending_capture;self.pending_capture=None
        if self.factory.allow_maybe_trapped_switches:
            self.last_policy = (routing, snapshot, logits, value)
        return self._decision(routing.legal_action_mask, snapshot, logits, value, rng=rng)

    def reselect(self, original, observation, *, rng):
        self.budget()
        _checked(self.factory)
        if self.last_policy is None or self.last_policy[0] is not original:
            raise ValueError('same completed v5 decision required for trapped fallback')
        _, snapshot, logits, value = self.last_policy
        self.last_policy = None
        if observation.legal_action_mask != original.legal_action_mask[:4] + (False,) * 5:
            raise ValueError('v5 trapped fallback requires precisely the original moves')
        return self._decision(observation.legal_action_mask, snapshot, logits, value, rng=rng)

    def _decision(self, mask, snapshot, logits, value, *, rng):
        legal=np.asarray(mask,bool)
        if type(rng) is EvaluationDraw:
            if self.factory.deterministic or self.factory.compute_dtype != 'bfloat16':
                raise ValueError('sampled S0 evaluation requires the bf16 stochastic v5 factory')
            action,probabilities=rng.choose(logits,legal)
        else:
            probabilities=np.asarray(jax.nn.softmax(j.where(j.asarray(legal),j.asarray(logits),-j.inf))).tolist()
            legal_actions=tuple(np.flatnonzero(legal).tolist())
            action=(_greedy_action_index(probabilities=probabilities,legal=legal_actions,family_gated=False)
                if self.factory.deterministic else _sample_action(probabilities,legal_actions,rng))
        self.budget()
        metadata=json.loads(self.factory.metadata)
        return PolicyDecision(action,'v5-raw-'+metadata['weights_archive_sha256'][:12],1. if self.factory.deterministic else probabilities[action],
            dict(policy_family='v5-raw-owning-protocol',actor='RAW_POLICY',view='PUBLIC',
                deterministic=self.factory.deterministic,inference_precision=self.factory.compute_dtype,
                archive_sha256=metadata['weights_archive_sha256'],policy_distribution=tuple(probabilities),
                source_prefix_sha256=snapshot.prefix_sha256),value)


class Actor(live.LiveProtocolActor):
    """Original routing/lifecycle with one wall budget over the whole decision.

    No late result is accepted. A synchronous blocked device call itself must
    be interrupted by the game runner's existing owned-worker watchdog; this
    in-process adapter cannot kill or preempt a library call.
    """
    def __init__(self,factory,**providers):
        self.factory=self._original_factory=factory;self._request_started=None;self._ingest_seconds=0.
        super().__init__(factory.contract,allow_maybe_trapped_switches=factory.allow_maybe_trapped_switches,**providers)
        self._original_factories=(self.backend_factory,self.policy_factory);self._providers=None

    def _check_providers(self):
        if (self.factory is not self._original_factory or self.backend_factory is not self._original_factories[0]
                or self.policy_factory is not self._original_factories[1]):
            raise ValueError('original v5 owning factory callbacks required')
        if self._providers is not None:
            backend,policy,select,reset,validate=self._providers
            if (self._backend is not backend or self._policy is not policy or policy._select_action is not select
                    or policy.reset is not reset or policy._validate is not validate):
                raise ValueError('original v5 raw callback/owning provider drift')

    def begin_game(self,**game):
        self._check_providers();self._request_started=None;self._ingest_seconds=0.;self._providers=None
        result=super().begin_game(**game)
        self._providers=(self._backend,self._policy,self._policy._select_action,self._policy.reset,self._policy._validate)
        return result

    def decision_v5_observation(self,snapshot,*,frame):
        """Serialize the SAME successful public encode, without another call.

        The trusted collector supplies its shared pre-step frame ordinal. No
        simulator state, peer request, hidden label or new forward is accepted.
        A new wire packet, failed decision or closed game invalidates access.
        """
        routing=self.decision_observation(snapshot)
        self._check_providers();_checked(self.factory)
        capture=self._backend.last_capture
        if capture is None or capture[0] is not snapshot:
            raise ValueError('same completed original v5 encode capture required')
        _,state,encoded,appended,side=capture
        from .v5_collection_data import public_observation
        observer=int(np.asarray(side)[0])
        species=np.asarray(state.beliefs.species)[0,observer]
        old,public=public_observation(encoded,appended,row=0,owner=int(self.owner[1])-1,
            address=c.DecisionAddress(self.stream_id,frame,int(self.owner[1])-1),
            adapter=self.factory.adapter,public_species=species)
        if self.factory.allow_maybe_trapped_switches:
            # The serializer checked the native encoder output. Use the exact
            # mask passed to the serving policy for the captured decision.
            old = replace(old, legal_action_mask=routing.legal_action_mask)
            public = replace(public, legal_action_mask=routing.legal_action_mask)
        for name in live.SHAPES:
            if not np.array_equal(np.asarray(getattr(old,name)),np.asarray(getattr(routing,name))):
                raise ValueError('captured v5 prefix differs from original routing input')
        return old,public

    def accept_owner_stream(self,**chunk):
        self._check_providers()
        started=time.monotonic()
        result=super().accept_owner_stream(**chunk)
        requests=[line for line in chunk['lines'] if line.startswith('|request|')]
        if requests:
            self._request_started=(started-self._ingest_seconds
                if live._actionable(live._packet(requests[-1],self.owner)) else None)
        self._ingest_seconds+=time.monotonic()-started
        return result

    def decide(self,snapshot,*,rng):
        # The original FP transport runs decisions in asyncio.to_thread; JAX
        # precision contexts are thread-local. Establish the factory's explicit
        # matched recipe in that worker, restoring its prior context afterwards.
        # One request scope: the catalog walks run once at its entry, not at every check inside the decision.
        with jax.default_matmul_precision('highest'),jax.enable_x64(False),self._request():
            return self._decide(snapshot,rng=rng)

    @contextmanager
    def _request(self):
        """The decision's request scope (_request_scope) and, once the game has a backend, its adapter's checked_catalog
        block: the factory's and the adapter's catalog walks run once each, at the request's entry."""
        try:
            with _request_scope(self.factory):
                adapter=getattr(self._backend,'adapter',None)
                with (adapter.checked_catalog() if adapter is not None else nullcontext()):
                    yield
        except live.NoAction:
            raise
        except BaseException as error:
            if self.status=='ACTIVE':self._poison(error)
            raise

    def retry_trapped_switch(self, snapshot, *, rng):
        with jax.default_matmul_precision('highest'), jax.enable_x64(False):
            self._check_providers()
            return super().retry_trapped_switch(snapshot, rng=rng)

    def _decide(self,snapshot,*,rng):
        started=time.monotonic() if self._request_started is None else self._request_started
        try:
            _checked(self.factory);self._check_providers();self._current(snapshot)
            self._backend.deadline=started+self.factory.learner_seconds
            decision=super().decide(snapshot,rng=rng)
            self._backend.budget();self._ingest_seconds=0.;self._request_started=None
            return decision
        except live.NoAction:
            raise  # A legitimate waiting/terminal boundary does not poison the actor.
        except BaseException as error:
            self._poison(error);raise
