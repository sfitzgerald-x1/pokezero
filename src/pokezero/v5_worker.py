"""Private opt-in Phase C worker binding, without job or bank generation.

Inputs are immutable caller-selected declarations. Import and inspection do not
construct an engine/model. The CLI has no default panel executor: production
execution requires the separately reviewed original evaluation hook.
"""
import argparse
from collections import Counter
from dataclasses import dataclass,fields,replace
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

SCHEMA='pokezero.phasec.runtime.v1'
ENV_KEYS=('XLA_PYTHON_CLIENT_PREALLOCATE','XLA_PYTHON_CLIENT_MEM_FRACTION','XLA_PYTHON_CLIENT_ALLOCATOR')


def _keys(value,names):
    if type(value) is not dict or set(value)!=set(names):raise ValueError('complete exact runtime declaration fields required')


def _digest(value):
    if type(value) is not str or re.fullmatch('[0-9a-f]{64}',value) is None:raise ValueError('explicit SHA256 required')


def _file_sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


def _absolute(path):
    if type(path) is not str or not Path(path).is_absolute():raise ValueError('explicit absolute artifact path required')
    return path


def _record(record,*,json_value=True):
    _keys(record,('path','sha256'));_absolute(record['path']);_digest(record['sha256'])
    if not json_value:
        if _file_sha(record['path'])!=record['sha256']:raise ValueError('bound artifact digest differs')
        return None
    blob=Path(record['path']).read_bytes()
    if hashlib.sha256(blob).hexdigest()!=record['sha256']:raise ValueError('bound artifact digest differs')
    from .mixture_layers import loads
    return loads(blob)


@dataclass(frozen=True)
class Inputs:
    plan:object
    profile:object
    runtime_json:str
    vocabulary_json:str
    gender_policy_json:str
    declaration_sha256:str

    @property
    def runtime(self):return json.loads(self.runtime_json)
    @property
    def vocabulary(self):return json.loads(self.vocabulary_json)
    @property
    def gender_policy(self):return json.loads(self.gender_policy_json)


# The model dimensions a declaration must state (spelled out here; V5ModelConfig.from_metadata reads the same names and
# would raise KeyError on an omitted one).
_MODEL_KEYS=('category_vocab_size','category_vocabulary_sha256','arm','replicate','width','layers','attention_heads',
    'expert_width','value_hidden','value_bins','value_sigma_ratio','norm_epsilon','dropout','label_vocabulary')


def _plan(document,profile,arm,category_vocabulary,set_source=None,mechanics_revision=None,set_source_mixture=None,
          smoke=False,row_permutation_seed=None,packed_child=False,calc_profile=False):
    from . import v5_run as run,v5_training as training,v5_phasec as phase
    from .v5_model import V5ModelConfig
    from .v5_loss import V5LossConfig
    declared=document['model']
    if type(declared) is not dict:raise ValueError('declared model metadata must be an object')
    missing=[k for k in _MODEL_KEYS if k not in declared]
    if missing:raise ValueError('declared model omits '+', '.join(missing))
    model=V5ModelConfig.from_metadata(declared)
    if set(model.metadata())!=set(declared):raise ValueError('declared model keys differ from its metadata')
    if model.arm+str(model.replicate)!=arm:raise ValueError('selected arm differs from original declaration')
    loss=V5LossConfig(**{f.name:document['loss'][f.name] for f in fields(V5LossConfig)})
    # These controls are mandatory production choices, never dataclass defaults.
    _keys(document['train'],(f.name for f in fields(training.TrainConfig)))
    train=training.TrainConfig(**document['train'])
    iterations=[]
    for iteration in document['iterations']:
        batches=[]
        for batch in iteration:
            if type(batch['games']) is dict:
                _keys(batch, (f.name for f in fields(run.CampaignBatch)))
                _keys(batch['games'], (f.name for f in fields(run.GameRange)))
                batches.append(run.CampaignBatch(**dict(batch, games=run.GameRange(**batch['games']))))
                continue
            _keys(batch,(f.name for f in fields(run.Batch)))
            games=[]
            for game in batch['games']:
                _keys(game,(f.name for f in fields(run.Game)));games.append(run.Game(**game))
            batches.append(run.Batch(**dict(batch,games=tuple(games))))
        iterations.append(tuple(batches))
    extras={}
    if 'historical_anchor_slots' in document:
        extras['historical_anchor_slots']=document['historical_anchor_slots']
    if 'opponent_pool' in document:   # a present null is refused, as any other malformed pool
        from .opponent_pool import OpponentPool
        pool=OpponentPool.from_metadata(document['opponent_pool'])
        if pool.frozen_ancestors is not None:
            if not packed_child:raise ValueError('frozen ancestors require a packed specialize child')
            pool.check_cut(phase.CAMPAIGN_GAMES_PER_ROUND)
        extras['opponent_pool']=pool
    if 'train_both_seats' in document:
        extras['train_both_seats']=document['train_both_seats']
    if 'evaluation' in document:
        if not hasattr(run,'EvaluationProtocol'):raise run.MissingDependency('reviewed milestone source is not integrated')
        evaluation = document['evaluation']
        extras['evaluation'] = run.EvaluationProtocol(
            evaluation['protocol_sha256'], evaluation['interval_games'],
            evaluation.get('execution', 'legacy'), evaluation.get('route_declaration_sha256'))
    result=run.Plan(document['run_id'],model,loss,train,tuple(iterations),document['pool_sha256'],
        document['selection_seed'],document['historical_fraction'],document['historical_window'],
        document['max_requests'],run.Watchdog(**document['watchdog']),
        checkpoint_updates=document['checkpoint_updates'],discount=document['discount'],**extras)
    if run._json(result.manifest())!=run._json(document):raise ValueError('full original plan differs; no default or discarded fields')
    if set_source_mixture is not None and not result.compact:raise ValueError('a set-source mixture requires a compact plan')
    bind = phase.bind_campaign_plan if result.compact else phase.bind_plan
    expected=bind(profile,model.label_vocabulary,category_vocabulary=category_vocabulary,run_id=result.run_id,arm=model.arm,
        replicate=model.replicate,iterations=result.iterations,pool_sha256=result.pool_sha256,selection_seed=result.selection_seed,
        **({} if set_source is None else dict(set_source=set_source)),
        **({} if mechanics_revision is None else dict(mechanics_revision=mechanics_revision)),
        **({} if set_source_mixture is None else dict(set_source_mixture=set_source_mixture,smoke=smoke,
                                                    row_permutation_seed=row_permutation_seed)))
    if result.compact:
        expected=replace(expected,model=phase.compact_model(expected.model,layers=model.layers,
            expert_width=model.expert_width,calc_profile=calc_profile))
    if packed_child:
        # Plan validates the child history bounds, slot rule and outsider model digests.
        extras.update(historical_fraction=result.historical_fraction, historical_window=result.historical_window)
    if extras:expected=replace(expected,**extras)
    # The Phase C builders carry the set source and mechanics revision they were given; the document compared here has
    # them removed (its caller, _declared_plan, restores every declared key and compares the whole manifest).
    declared={k:v for k,v in (('set_source',set_source),('mechanics_revision',mechanics_revision),
        ('set_source_mixture',set_source_mixture)) if v is not None}
    if smoke:declared['smoke']=True
    if row_permutation_seed is not None:declared['row_permutation_seed']=row_permutation_seed
    if expected!=(replace(result,**declared) if declared else result):
        raise ValueError('declared controls differ from Phase C direct9375 recipe')
    return result


def _runtime_metadata(runtime_document,*,expected_pool_sha256, verify_pool_file=True, require_engine_mechanics=False):
    """Shared original artifact validation, without a training Plan."""
    from gpu_engine.mechanics_guard import refuse_regression_fixture_world, require_metadata_engine_mechanics
    refuse_regression_fixture_world(runtime_document, context='v5_worker._runtime_metadata')
    from . import set_source as declared_source, mechanics_revision as declared_mechanics
    # A declared set source adds one key, {name, root} (pokezero.set_source), and a declared mechanics revision one key
    # (pokezero.mechanics_revision); an undeclared runtime is exactly as before.
    _keys(runtime_document,('schema','source_commit','control_inventory','category_vocabulary','constructor_pool',
        'gender_policy','showdown','versions','memory_policy','precision_policy')
        +((declared_source.KEY,) if declared_source.KEY in runtime_document else ())
        +((declared_mechanics.KEY,) if declared_mechanics.KEY in runtime_document else ()))
    set_source,_=declared_source.runtime_declaration(runtime_document)
    mechanics=declared_mechanics.read_declaration(runtime_document,context='runtime')
    declared_mechanics.require_supported(set_source,mechanics,context='runtime')   # before any source is loaded
    if require_engine_mechanics:
        require_metadata_engine_mechanics(runtime_document, context='v5_worker._runtime_metadata')
    if runtime_document['schema']!=SCHEMA or re.fullmatch('[0-9a-f]{40}',runtime_document['source_commit']) is None:
        raise ValueError('explicit original worker source commit required')
    from . import v5_phasec as phase
    inventory=runtime_document['control_inventory'];_record(inventory)
    profile=phase.ChampionProfile.read(inventory['path'],expected_sha256=inventory['sha256'])
    vocabulary=_record(runtime_document['category_vocabulary'])
    if verify_pool_file:
        _record(runtime_document['constructor_pool'],json_value=False)
    if runtime_document['constructor_pool']['sha256']!=expected_pool_sha256:
        raise ValueError('original declared constructor pool differs')
    gender=None if runtime_document['gender_policy'] is None else _record(runtime_document['gender_policy'])
    show=runtime_document['showdown'];_keys(show,('root','commit','compiled_tree_sha256','node'))
    _absolute(show['root']);_digest(show['compiled_tree_sha256']);_record(show['node'],json_value=False)
    from .live_protocol_actor import ActorContract
    from .live_protocol_actor import _vocab_sha
    from .category_vocab import CategoryVocabulary
    contract=ActorContract.for_set_source(set_source,mechanics)
    if type(show['commit']) is not str or show['commit']!=contract.showdown_revision:
        # both directions, by name: a declared revision on another checkout, and a checkout at a revision not declared
        raise ValueError(f"runtime: the mechanics checkout is at {show['commit']!r}, but the run is built on mechanics "
                         f"revision {declared_mechanics.describe(mechanics)}")
    if set_source is None:
        if (show['commit']!=contract.showdown_revision or vocabulary['checkpoint_sha256']!=contract.checkpoint_sha256
                or vocabulary['category_vocab_sha256']!=contract.category_vocab_sha256
                or vocabulary['source_hash']!=contract.belief_set_source_hash):
            raise ValueError('original champion category/source provenance differs')
    else:
        # The lineage's vocabulary document (set_source.vocabulary_document): no checkpoint provenance, its lineage's.
        _keys(vocabulary,('tokens','oov_buckets','aliases','category_vocab_sha256','source_hash',declared_source.KEY,
            declared_source.SHA_KEY))
        declared_source.require_equal(declared_source.read_declaration(vocabulary,context='category vocabulary')[0],
            set_source,context='category vocabulary')
        if (show['commit']!=contract.showdown_revision or vocabulary['category_vocab_sha256']!=contract.category_vocab_sha256
                or vocabulary['source_hash']!=contract.belief_set_source_hash):
            raise ValueError(f"set source '{set_source}': category/source provenance differs from its lineage")
    resolved=CategoryVocabulary(tuple(vocabulary['tokens']),vocabulary['oov_buckets'],vocabulary['aliases'])
    if _vocab_sha(resolved)!=contract.category_vocab_sha256 or resolved.size!=contract.categorical_vocab_size:
        raise ValueError('literal original category vocabulary differs')
    if set_source is not None:
        from .v5_phasec import category_binding
        if category_binding(resolved)!=declared_source.lineage(set_source).category_vocabulary_binding:
            raise ValueError(f"set source '{set_source}': the category vocabulary's rows, spare rows or aliases differ from its lineage")
    _runtime_policies(runtime_document)
    return profile,vocabulary,gender,resolved


def _runtime_policies(runtime_document):
    """The version, memory and precision policies every runtime document states (single-source and mixture)."""
    _keys(runtime_document['versions'],('python','jax','numpy','torch','torch_cuda'))
    if any(type(v) is not str or not v for v in runtime_document['versions'].values()):raise ValueError('explicit runtime versions required')
    _memory(runtime_document['memory_policy'],apply=False)
    precision=runtime_document['precision_policy'];_keys(precision,('training','inference','jax_x64','jax_matmul','torch_matmul'))
    if (precision['training']!='bfloat16' or precision['inference']!='bfloat16'
            or precision['jax_x64'] is not False or precision['jax_matmul']!='highest'
            or precision['torch_matmul'] not in ('highest','high','medium')):
        raise ValueError('explicit common bf16 precision/runtime arithmetic policy required')


def _declared_plan(document,profile,arm,category_vocabulary):
    """_plan of the declaration, with V2 self_moves: an on declaration records `self_moves: true` (Plan.manifest writes the
    key only when on). The rest of the document is the reviewed Phase C recipe _plan checks; the declared plan's manifest
    must reproduce the whole document, so a present false or non-bool value is refused (no default or discarded field)."""
    from . import v5_run as run
    optional=('self_moves','set_posterior_law','set_source','mechanics_revision','v5_calc_sha256','learner_token_backward',   # set_posterior_law: workstream P's law (2 or 3), recorded only when on
        'lr_trunk','fork_tail_end_lr','learner_matmul_precision','set_source_mixture','pool_addressing','smoke',
        'continuous_schedule','row_permutation_seed','checkpoint_retention')
    derived=('mixture_calc','mixture_law','set_posterior_law_sha256','set_source_sha256','set_source_mixture_sha256')    # derived by the manifest, so a stale one is refused below
    if not any(k in document for k in optional+derived):
        return _plan(document,profile,arm,category_vocabulary,mechanics_revision=None)
    rest={k:v for k,v in document.items() if k not in optional+derived}
    values={k:document[k] for k in optional if k in document}
    from .multimeta_trunk import read_options
    values.update(read_options(values, rounds=len(document['iterations'])))
    mechanics=document.get('mechanics_revision')
    packed_child = False
    if 'set_source_mixture' in values:
        from .set_source_mixture import read_declaration as read_mixture
        from .mixture_layers import calc_options
        values.update(calc_options(document))
        values['set_source_mixture']=read_mixture(document,context='declaration')
        packed_child = (len(values['set_source_mixture'].formats) > 1 and values.get('pool_addressing') == 'packed'
                        and values.get('fork_tail_end_lr') is not None)
        if values['set_source_mixture'].has_overrides and not packed_child:
            raise ValueError('target/replay routing requires a packed linear-tail child')
    # The recipe is rebuilt with the mixture, whose shared vocabularies are not the champion's.
    mixture={k:values[k] for k in ('set_source_mixture','smoke','row_permutation_seed') if k in values}
    plan=replace(_plan(rest,profile,arm,category_vocabulary,set_source=document.get('set_source'),
        mechanics_revision=mechanics,packed_child=packed_child,calc_profile="mixture_calc" in values,**mixture),**values)
    if mixture.get('set_source_mixture') is not None:
        from .mixture_layers import read_layers
        read_layers(document,plan,'declaration')
    if run._json(plan.manifest())!=run._json(document):raise ValueError('full original plan differs; no default or discarded fields')
    return plan


def load_inputs(*,declaration,expected_declaration_sha256,runtime,expected_runtime_sha256,arm,enable_v5=False,material=None,require_engine_mechanics=False):
    """Hash/read only; no source compiler, engine constructor or model allocation."""
    from gpu_engine.mechanics_guard import refuse_regression_fixture_world, require_engine_mechanics_revision
    refuse_regression_fixture_world(declaration, runtime, material, context='v5_worker.load_inputs')
    if enable_v5 is not True:raise ValueError('explicit v5 worker enablement required before artifact access')
    declaration_document=_record(dict(path=str(declaration),sha256=expected_declaration_sha256))
    runtime_document=_record(dict(path=str(runtime),sha256=expected_runtime_sha256))
    from . import set_source_mixture as mixtures
    if mixtures._declares(declaration_document):
        return _load_mixture_inputs(declaration_document,runtime_document,arm,expected_declaration_sha256,material=material)
    pool_sha = declaration_document['pool_sha256']
    if material is not None:
        plan_sha, base, segment = material
        if (pool_sha != plan_sha or runtime_document['constructor_pool'] != base['parent_pool']
                or runtime_document['gender_policy'] != base['gender_policy']
                or runtime_document['showdown'] != base['showdown']):
            raise ValueError('the declared runtime differs from the material plan')
        pool_sha = base['parent_pool']['sha256']
    profile,vocabulary,gender,resolved=_runtime_metadata(
        runtime_document, expected_pool_sha256=pool_sha, verify_pool_file=material is None,
        require_engine_mechanics=require_engine_mechanics)
    if material is not None:
        segment_gender = _record(segment['gender_policy'])
        from gpu_engine.v2_material_contract import gender_semantics
        if gender_semantics(gender, pool_sha) != gender_semantics(segment_gender, segment['pool']['sha256']):
            raise ValueError('segment changes the original gender assignment policy')
        gender = segment_gender
    plan=_declared_plan(declaration_document,profile,arm,resolved)
    from .v2_fused_state import check_runtime_matmul
    check_runtime_matmul(plan,runtime_document)
    from . import set_source as declared_source, mechanics_revision as declared_mechanics
    declared_source.require_equal(declared_source.runtime_declaration(runtime_document)[0],plan.set_source,context='runtime')
    declared_mechanics.require_equal(declared_mechanics.read_declaration(runtime_document,context='runtime'),
        plan.mechanics_revision,context='runtime')
    if require_engine_mechanics:
        require_engine_mechanics_revision(plan.mechanics_revision, context='v5_worker.load_inputs')
    uses_gender=any(b.gender_seed is not None for iteration in plan.iterations for b in iteration)
    if uses_gender!=(gender is not None):raise ValueError('explicit gender policy must match declared gender recipe')
    return Inputs(plan,profile,json.dumps(runtime_document,sort_keys=True,allow_nan=False),
        json.dumps(vocabulary,sort_keys=True,allow_nan=False),json.dumps(gender,sort_keys=True,allow_nan=False),expected_declaration_sha256)


def _load_mixture_inputs(declaration_document,runtime_document,arm,expected_declaration_sha256,*,material,verify_pool_files=True):
    """load_inputs for a declaration with a set-source mixture (pokezero.mixture_runtime): one runtime record per format.
    verify_pool_files=False is for a reader that plays no training game (gpu_engine.mixture_evaluation)."""
    from . import mixture_runtime, mechanics_revision as declared_mechanics
    if material is not None:raise ValueError('a set-source mixture cannot use segment material: it binds one constructor pool; '
        'its runtime document names a pool_segments manifest per format instead')
    profile,vocabulary,genders,resolved=mixture_runtime.metadata(runtime_document,declaration_document,
        verify_pool_files=verify_pool_files)
    plan=_declared_plan(declaration_document,profile,arm,resolved)
    mixture_runtime.check_plan(plan,context='v5_worker.load_inputs')
    from .v2_fused_state import check_runtime_matmul
    check_runtime_matmul(plan,runtime_document)
    declared_mechanics.require_equal(declared_mechanics.read_declaration(runtime_document,context='runtime'),
        plan.mechanics_revision,context='runtime')
    uses_gender=any(b.gender_seed is not None for iteration in plan.iterations for b in iteration)
    if uses_gender!=(genders is not None):raise ValueError('explicit gender policy must match declared gender recipe')
    return Inputs(plan,profile,json.dumps(runtime_document,sort_keys=True,allow_nan=False),
        json.dumps(vocabulary,sort_keys=True,allow_nan=False),json.dumps(genders,sort_keys=True,allow_nan=False),expected_declaration_sha256)


def _memory(policy,*,apply):
    """No guessed JAX/Torch sharing policy; bind literal environment and fraction."""
    _keys(policy,('environment','torch_fraction'));env=policy['environment'];_keys(env,ENV_KEYS)
    if env[ENV_KEYS[0]] not in ('true','false'):raise ValueError('explicit JAX preallocation choice required')
    fraction=env[ENV_KEYS[1]]
    if fraction is not None:
        if type(fraction) is not str or not math.isfinite(float(fraction)) or not 0<float(fraction)<=1:raise ValueError('explicit JAX memory fraction required')
    if env[ENV_KEYS[2]] not in (None,'default','platform'):raise ValueError('explicit supported JAX allocator choice required')
    tf=policy['torch_fraction']
    if tf is not None and (type(tf) not in (int,float) or not math.isfinite(tf) or not 0<tf<=1):raise ValueError('explicit Torch memory fraction required')
    if apply:
        if sys.modules.get('jax') is not None:raise ValueError('bound memory policy must precede JAX imports')
        # pokezero.__init__ legitimately imports Torch through neural_policy.
        # A cold module import allocates no CUDA state; initialized/unknown
        # device state cannot accept a late memory policy.
        torch_module=sys.modules.get('torch')
        if torch_module is not None:
            initialized=getattr(getattr(torch_module,'cuda',None),'is_initialized',None)
            if not callable(initialized) or initialized() is not False:
                raise ValueError('bound memory policy must precede Torch CUDA initialization')
        for key,value in env.items():
            if key in os.environ and os.environ[key]!=value:raise ValueError('runtime memory environment differs from declaration')
            if value is not None:os.environ[key]=value


def _probe(runtime):
    import jax,numpy as np,torch
    from . import cluster_env as cluster
    versions=dict(python='.'.join(map(str,sys.version_info[:3])),jax=jax.__version__,numpy=np.__version__,
        torch=torch.__version__,torch_cuda=torch.version.cuda)
    if versions!=runtime['versions']:raise ValueError('bound combined JAX/Torch runtime differs')
    devices=jax.devices()
    if (len(devices)!=1 or devices[0].platform!='gpu' or not cluster.device_kind_matches(devices[0].device_kind)
            or not torch.cuda.is_available() or torch.cuda.device_count()!=1
            or not cluster.device_kind_matches(torch.cuda.get_device_name(0))
            or not torch.cuda.is_bf16_supported()):
        raise ValueError('one same visible GPU matching POKEZERO_EXPECTED_DEVICE_KIND per worker required')
    precision=runtime['precision_policy']
    jax.config.update('jax_enable_x64',precision['jax_x64']);jax.config.update('jax_default_matmul_precision',precision['jax_matmul'])
    torch.set_float32_matmul_precision(precision['torch_matmul'])
    fraction=runtime['memory_policy']['torch_fraction']
    if fraction is not None:torch.cuda.set_per_process_memory_fraction(fraction,0)


def _source(runtime):
    root=Path(__file__).resolve().parents[2]
    git=lambda *args:subprocess.check_output(['git','-C',str(root),*args],text=True).strip()
    if git('rev-parse','HEAD')!=runtime['source_commit'] or git('status','--porcelain','--','gpu_engine','src/pokezero'):
        raise ValueError('original clean worker/engine source differs')
    show=runtime['showdown']
    _record(show['node'],json_value=False)
    found=shutil.which('node')
    if found is None or Path(found).resolve()!=Path(show['node']['path']).resolve():
        raise ValueError('PATH Node must be the declared digest-bound executable')
    if subprocess.check_output(['git','-C',show['root'],'rev-parse','HEAD'],text=True).strip()!=show['commit']:
        raise ValueError('original Showdown source differs')


def verify_mechanics_checkout(runtime,contract,*,context='runtime'):
    """pokezero.declared_binding.verify_mechanics_checkout: the mechanics checkout itself (git, Node, a fresh dex) for
    every DECLARED route; returns the VerifiedCheckout every declared consumer takes its dex from, through
    declared_binding.checked_dex (a fresh copy of the verifier's own)."""
    from .declared_binding import verify_mechanics_checkout as verify
    return verify(runtime,contract,context=context)


def prepare_runtime(inputs):
    """Retired legacy retained-FULL training wrapper on the December GPU tree.

    The GPU engine implements December mechanics only: undeclared April runs fail with
    EngineMechanicsMismatch (run April-world work from its frozen tree), and declared December
    runs collect via prepare_device_runtime.
    """
    from gpu_engine.mechanics_guard import refuse_regression_fixture_world, require_engine_mechanics_revision
    refuse_regression_fixture_world(inputs, getattr(inputs, 'plan', None), context='v5_worker.prepare_runtime')
    require_engine_mechanics_revision(getattr(inputs.plan,'mechanics_revision',None), context='v5_worker.prepare_runtime')
    if getattr(inputs.plan,'self_moves',False):raise ValueError(SELF_MOVES_DEVICE_ONLY)
    if getattr(inputs.plan,'set_posterior_law',None) is not None:raise ValueError(LAW_DEVICE_ONLY)
    if getattr(inputs.plan,'set_source',None) is not None:raise ValueError(SET_SOURCE_DEVICE_ONLY)
    if getattr(inputs.plan,'mechanics_revision',None) is not None:raise ValueError(MECHANICS_DEVICE_ONLY)
    return _prepare_runtime(inputs.runtime,inputs.vocabulary,expected_pool_sha256=inputs.plan.pool_sha256)


# V2 self_moves: a run that declares it collects on the device route only. The Python routes (prepare_runtime and
# v5_python_backend) encode with the champion contract's off masks and do not thread the owner's line history.
SELF_MOVES_DEVICE_ONLY='a self_moves plan collects on the device route only (prepare_device_runtime); the Python routes are not threaded'
# Workstream P's set-posterior law: likewise device-route only until the Python routes thread it (P5: B2 and numeric_row).
LAW_DEVICE_ONLY='a set_posterior_law plan collects on the device route only (prepare_device_runtime); the Python routes are not threaded'
# A declared set source: likewise device-route only; the Python routes load the champion contract's source.
SET_SOURCE_DEVICE_ONLY='a plan declaring a set source collects on the device route only (prepare_device_runtime)'
# A declared mechanics revision: likewise; the Python routes build the champion contract.
MECHANICS_DEVICE_ONLY='a plan declaring a mechanics revision collects on the device route only (prepare_device_runtime)'


def declared_tables(runtime,vocabulary,*,checkout=None):
    """The declared set source's tables for a runtime document (pokezero.set_source.load: every table rebuilt from the
    pin's checkout and the mechanics checkout and compared with the lineage), after checking that the runtime's category
    vocabulary is exactly the rebuilt one; None for an undeclared runtime. The source is registered for the device
    belief tables, which find it by hash (device_set_posterior.bound_source); its K1 prior follows from its hash
    (set_posterior_tables.k1_prior reads a declared source's own tables)."""
    from . import set_source as declared_source
    name,root=declared_source.runtime_declaration(runtime)
    if name is None:return None
    # load builds every table here and compares it with the lineage record; this function uses what it has just built.
    from .declared_binding import check_association,checked_dex,checked_node
    # the verified mechanics checkout, against the verifier's record, and the record against THIS runtime's own
    # mechanics checkout (root, commit, compiled tree, Node executable)
    checkout=check_association(checkout,runtime,context=f"set source '{name}': declared tables")
    # the dex is a fresh copy of the verifier's own, never the object's field; every Node step of the build (the pin's
    # executed generator build, its resolved dex metadata) runs the verifier's Node executable, never PATH node
    tables=declared_source.load(name,set_source_root=root,mechanics_root=checkout.root,
        dex=checked_dex(checkout,context='declared tables'),node=checked_node(checkout,context='declared tables'))
    # ...and the executable that just ran is still the verified one: its identity and bytes again, after the build
    checked_node(checkout,context='declared tables, after the build')
    built=tables.category_vocabulary
    if (tuple(vocabulary['tokens']),vocabulary['oov_buckets'],dict(vocabulary['aliases']))!=(tuple(built.tokens),built.oov_buckets,dict(built.aliases)):
        raise ValueError(f"set source '{name}': the runtime's category vocabulary is not the one its lineage builds")
    from gpu_engine import device_set_posterior
    device_set_posterior.register_source(tables.world.source)
    return tables


def prepare_device_runtime(inputs, *, material_pool=None, checkout=None):
    """Static device preparation only; no retained-FULL driver or actor load."""
    from gpu_engine.mechanics_guard import (refuse_regression_fixture_world, require_contract_engine_mechanics,
        require_engine_mechanics_revision, require_metadata_engine_mechanics)
    refuse_regression_fixture_world(inputs, getattr(inputs, 'plan', None), material_pool, context='v5_worker.prepare_device_runtime')
    from .category_vocab import CategoryVocabulary
    from .dex import load_showdown_dex_cached
    from .randbat import load_gen3_randbat_source_cached
    from .live_protocol_actor import ActorContract
    from gpu_engine import source_provenance,public_belief,v4_encoder,v5_device_backend
    # V2 self_moves: the plan declares it (absent = off: gate scripts pass a bare pool binding); the catalog, and so the
    # prepared device tables every collector encodes with, follow it.
    runtime=inputs.runtime;v=inputs.vocabulary;show=runtime['showdown']
    refuse_regression_fixture_world(runtime, v, show, context='v5_worker.prepare_device_runtime')
    from . import set_source as declared_source, mechanics_revision as declared_mechanics
    set_source=getattr(inputs.plan,'set_source',None);mechanics=getattr(inputs.plan,'mechanics_revision',None)
    require_metadata_engine_mechanics(runtime, context='v5_worker.prepare_device_runtime runtime')
    require_engine_mechanics_revision(mechanics, context='v5_worker.prepare_device_runtime plan')
    require_engine_mechanics_revision(show.get('commit'), context='v5_worker.prepare_device_runtime showdown')
    declared_source.require_equal(declared_source.runtime_declaration(runtime)[0],set_source,context='runtime')
    declared_mechanics.require_equal(declared_mechanics.read_declaration(runtime,context='runtime'),mechanics,context='runtime')
    from .set_source_mixture import refuse_device_collection
    refuse_device_collection(inputs.plan,context='v5_worker.prepare_device_runtime')
    contract=replace(ActorContract.for_set_source(set_source,mechanics),self_moves=bool(getattr(inputs.plan,'self_moves',False)),
        set_posterior_law=getattr(inputs.plan,'set_posterior_law',None))
    require_contract_engine_mechanics(contract, context='v5_worker.prepare_device_runtime contract')
    if set_source is not None or mechanics is not None:
        # A declared run's mechanics checkout is verified itself (git, Node, a fresh dex) before anything is read from it,
        # and every declared consumer below takes its dex from that one verified object (never the path-keyed cache). A
        # caller that verified it already (the fused launch) hands it in; it is re-checked here, not trusted.
        expected=ActorContract.for_set_source(set_source,mechanics)
        if checkout is None:
            checkout=verify_mechanics_checkout(runtime,expected,context='device runtime')
        else:
            from .declared_binding import check_association
            # against the verifier's record, and the record against this runtime (root, commit, tree, Node)
            check_association(checkout,runtime,context='device runtime')
            if checkout.revision!=expected.showdown_revision:
                raise ValueError('device runtime: the verified checkout is not this runtime\'s mechanics checkout')
    elif checkout is not None:
        raise ValueError('device runtime: an undeclared run takes no verified checkout')
    vocabulary=CategoryVocabulary(tuple(v['tokens']),v['oov_buckets'],v['aliases'])
    tables=declared_tables(runtime,v,checkout=checkout)
    # Dex data and mechanics are always the runtime's own (mechanics) checkout; the set source is the declared pin's.
    source=load_gen3_randbat_source_cached(show['root']) if tables is None else tables.world.source
    if checkout is None:
        dex=load_showdown_dex_cached(show['root'])
    else:   # a fresh copy of the verifier's own dex, never the object's field
        from .declared_binding import checked_dex
        dex=checked_dex(checkout,context='device runtime')
    if source.metadata.source_hash!=contract.belief_set_source_hash:
        raise ValueError('original public belief source differs' if set_source is None else
                         f"set source '{set_source}': the loaded belief source is not its lineage's")
    from gpu_engine.mechanics_pin import ENGINE_MECHANICS_REVISION
    catalog=v4_encoder.compile_encoder(public_belief.compile_source(source),dex,vocabulary,
        simulator_revision=ENGINE_MECHANICS_REVISION,checkpoint_sha256=contract.checkpoint_sha256,feature_masks=contract.encoder_masks())
    pool_ref = runtime['constructor_pool'] if material_pool is None else material_pool
    expected = inputs.plan.pool_sha256 if material_pool is None else pool_ref['sha256']
    pool=source_provenance.load_constructor_pool(pool_ref['path']);metadata=pool.metadata()
    if (source_provenance._pool(pool,rehash=True)['pool_sha256']!=expected
            or metadata['compiled_tree']['sha256']!=show['compiled_tree_sha256']):
        raise ValueError('original constructor source binding differs')
    if set_source is not None:
        # The pool's teams must be drawn by the declared pin's own generator (its header's set_generator); its engine
        # metadata stays the mechanics checkout's (compiled_tree above).
        declared_source.check_bank_generator(metadata,set_source,context='constructor pool')
    else:
        # An undeclared run: a pool drawn by a declared pin's generator is refused by name (the absent direction).
        if type(metadata) is dict and (declared_source.BANK_KEY in metadata or declared_source.BANK_SHA_KEY in metadata):
            raise ValueError("constructor pool: drawn by a declared set source's generator, but this run declares no "
                             "set source")
    prepared=v5_device_backend.prepare(catalog,source,pool,source_commit=runtime['source_commit'],
        mechanics_revision=contract.mechanics_revision)
    return prepared,pool,None,None


def prepare_capture_runtime(bank_reference,*,runtime,expected_runtime_sha256,enable_v5=False):
    """Retired legacy retained-FULL nontraining capture wrapper on the December GPU tree.

    Calls _prepare_runtime, which refuses both undeclared April (EngineMechanicsMismatch) and
    declared December (SET_SOURCE_DEVICE_ONLY / MECHANICS_DEVICE_ONLY); non-functional as a
    December capture route on this tree (April capture runs from its frozen tree).
    """
    from gpu_engine.mechanics_guard import refuse_regression_fixture_world, require_metadata_engine_mechanics
    refuse_regression_fixture_world(bank_reference, runtime, context='v5_worker.prepare_capture_runtime')
    if enable_v5 is not True:raise ValueError('explicit v5 capture enablement required before artifact access')
    runtime_document=_record(dict(path=str(runtime),sha256=expected_runtime_sha256))
    from . import v5_evaluation_capture as capture
    bank=capture.load_bank(bank_reference)
    heldout=capture._artifact(bank.document['heldout_roster']).document()
    _,vocabulary,gender,_=_runtime_metadata(runtime_document,expected_pool_sha256=heldout['pool_sha256'])
    require_metadata_engine_mechanics(runtime_document, context='v5_worker.prepare_capture_runtime')
    uses_gender=any(b.gender_seed is not None for b in bank.batches)
    if uses_gender!=(gender is not None):raise ValueError('explicit gender policy must match declared gender recipe')
    _source(runtime_document);_memory(runtime_document['memory_policy'],apply=True);_probe(runtime_document)
    prepared,pool,public,contract=_prepare_runtime(runtime_document,vocabulary,expected_pool_sha256=heldout['pool_sha256'])
    return prepared,pool,public,contract,gender


def _prepare_runtime(runtime,vocabulary,*,expected_pool_sha256):
    """Original checked compilation only. Never load champion weights or teams."""
    from gpu_engine.mechanics_guard import refuse_regression_fixture_world, require_metadata_engine_mechanics
    refuse_regression_fixture_world(runtime, vocabulary, context='v5_worker._prepare_runtime')
    require_metadata_engine_mechanics(runtime, context='v5_worker._prepare_runtime')
    from .category_vocab import CategoryVocabulary
    from .dex import load_showdown_dex_cached
    from .randbat import load_gen3_randbat_source_cached
    from .live_protocol_actor import ActorContract
    from .observation import ObservationFeatureMasks
    from .showdown import V4_REPLAY_OBSERVATION_SPEC
    from .local_showdown import LocalShowdownConfig
    from gpu_engine import (source_provenance,public_belief,v4_encoder,transition,
        engine_public_events as events,engine_request_source as requests,engine_own_facts as own,
        engine_leftovers_callbacks as leftovers,engine_status_residual_callbacks as status,
        engine_direct_hit_controls as hit,engine_substitute_callbacks as substitute,engine_toxic_callbacks as toxic,
        engine_recoil_callbacks as recoil,engine_calm_mind_callbacks as calm,engine_swords_dance_callbacks as sword,
        engine_spikes_callbacks as spikes,engine_thunder_wave_callbacks as thunder,engine_sleep_powder_callbacks as powder,engine_retained_encoder_driver as driver)
    import jax.numpy as j
    from gpu_engine.mechanics import SLP
    from . import set_source as declared_source
    if declared_source.runtime_declaration(runtime)[0] is not None:raise ValueError(SET_SOURCE_DEVICE_ONLY)
    from . import mechanics_revision as declared_mechanics
    if declared_mechanics.read_declaration(runtime,context='runtime') is not None:raise ValueError(MECHANICS_DEVICE_ONLY)
    show=runtime['showdown'];contract=ActorContract.champion();v=vocabulary
    vocabulary=CategoryVocabulary(tuple(v['tokens']),v['oov_buckets'],v['aliases'])
    belief=load_gen3_randbat_source_cached(show['root']);dex=load_showdown_dex_cached(show['root'])
    if belief.metadata.source_hash!=contract.belief_set_source_hash:raise ValueError('original public belief source differs')
    from gpu_engine.mechanics_pin import ENGINE_MECHANICS_REVISION
    catalog=v4_encoder.compile_encoder(public_belief.compile_source(belief),dex,vocabulary,
        simulator_revision=ENGINE_MECHANICS_REVISION,checkpoint_sha256=contract.checkpoint_sha256,feature_masks=contract.encoder_masks())
    pool=source_provenance.load_constructor_pool(runtime['constructor_pool']['path'])
    metadata=pool.metadata()
    if (source_provenance._pool(pool,rehash=True)['pool_sha256']!=expected_pool_sha256
            or metadata['compiled_tree']['sha256']!=show['compiled_tree_sha256']):
        raise ValueError('original constructor source binding differs')
    tables=transition.tables_from_metadata(metadata)
    lifecycle=events.compile_catalog(metadata,tables,public_moves=catalog.moves,dex=dex,
        exposure=events.HealthExposure(requests.SHOWDOWN,'gen3randombattle',True,False))
    rules=requests.load_source_rules(show['root'],metadata,node=show['node']['path'])
    request=requests.compile_request_source(metadata,vocabulary=catalog.vocabulary,dex=dex,
        checkpoint_sha256=contract.checkpoint_sha256,rules=rules,lifecycle_catalog=lifecycle)
    facts=own.compile_own_facts(request,catalog)
    helpers=dict(leftovers_compiled=leftovers.compile_leftovers(metadata,engine_catalog=lifecycle),leftovers_mode='retained',
        status_residual_compiled=status.compile_status_residual(metadata,engine_catalog=lifecycle,source_rules=rules),status_residual_mode='kernel-event',
        direct_hit_compiled=hit.compile_direct_hit_controls(engine_catalog=lifecycle,metadata=metadata,source_rules=rules),direct_hit_mode='kernel-event',
        substitute_compiled=substitute.compile_substitute(engine_catalog=lifecycle,metadata=metadata,source_rules=rules),substitute_mode='kernel-event',
        toxic_compiled=toxic.compile_toxic(engine_catalog=lifecycle,metadata=metadata,source_rules=rules),toxic_mode='kernel-event')
    for name,move,module,function in (('recoil','doubleedge',recoil,'compile_recoil'),('calm_mind','calmmind',calm,'compile_calm_mind'),
            ('swords_dance','swordsdance',sword,'compile_swords_dance'),('spikes','spikes',spikes,'compile_spikes'),
            ('thunder_wave','thunderwave',thunder,'compile_thunder_wave')):
        helper=getattr(module,function)(engine_catalog=lifecycle,metadata=metadata,**({'source_rules':rules} if name in ('recoil','thunder_wave') else {})) if move in metadata['vocabulary']['moves'] else None
        helpers[name+'_compiled']=helper;helpers[name+'_mode']='kernel-event' if helper is not None else 'closed'
    # Explicit family compiler: actual numerical SLP setters determine whether
    # there is a capability to compile; verified source descriptors determine
    # its exact supported rows. Never fall back to the legacy one-hot helper.
    sleep_helper=None
    if tables.effects is not None and bool(j.any(tables.effects.status==SLP)):
        sleep_helper=powder.compile_primary_sleep(engine_catalog=lifecycle,metadata=metadata,source_rules=rules)
    helpers['sleep_powder_compiled']=sleep_helper
    helpers['sleep_powder_mode']='kernel-event' if sleep_helper is not None else 'closed'
    def source_spy(_):return driver.FakeScores(j.zeros(9,j.float32),j.array(0,j.int32))
    prepared=driver.prepare(request,facts,fake_forward=source_spy,public_mode='retained-full',account_source_sites=True,
        track_kernel_risks=True,frame_input_mode='source-witness',**helpers)
    masks=dict(catalog.masks.__dict__);masks['opponent_tendency_stats_block']=masks.pop('stats_block')
    public=LocalShowdownConfig(showdown_root=show['root'],node_binary=show['node']['path'],
        observation_spec=V4_REPLAY_OBSERVATION_SPEC,feature_masks=ObservationFeatureMasks(**masks),
        category_vocab=catalog.vocabulary,set_belief_source=True)
    from .live_protocol_actor import require_contract_simulator_revision
    require_contract_simulator_revision(contract,showdown_root=show['root'],context='v5_worker._prepare_runtime')
    return prepared,pool,public,contract


def execute(inputs,run_root,*,resume=False,evaluation_hook=None,device_rollout=False,device_teacher=False,cache_workers=0,teacher_frame_batch=False,
        raw_retention_every=1,transient_raw_root=None,resident_cache_bytes=None,teacher_queue_chunks=0,iteration_policy_lag=0,teacher_vectorized=False,
        python_rollout=False,python_workers=1,teacher_batched_prep=False):
    from . import v5_run as run,v5_phasec as phase
    _absolute(str(run_root))
    if type(resume) is not bool:raise ValueError('explicit resume choice required')
    if type(raw_retention_every)is not int or raw_retention_every<=0:raise ValueError('positive fixed raw retention interval required')
    if resident_cache_bytes is not None and (type(resident_cache_bytes)is not int or resident_cache_bytes<=0):
        raise ValueError('positive resident cache byte budget required')
    if type(device_rollout)is not bool:raise ValueError('explicit device rollout choice required')
    if type(python_rollout)is not bool or python_rollout and device_rollout:
        raise ValueError('explicit mutually exclusive Python/device rollout choice required')
    if type(python_workers)is not int or python_workers<1 or not python_rollout and python_workers!=1:
        raise ValueError('positive Python game workers require the explicit Python route')
    if python_rollout and (inputs.plan.model.arm=='D'or device_teacher or teacher_frame_batch
            or teacher_vectorized or teacher_batched_prep or teacher_queue_chunks or cache_workers or raw_retention_every!=1 or transient_raw_root is not None):
        raise ValueError('Python route is raw A/B; device teacher/cache/spool options do not apply')
    if type(teacher_vectorized)is not bool or teacher_vectorized and(not device_teacher or not teacher_frame_batch):
        raise ValueError('vectorized labeling requires the explicit D frame teacher')
    if type(teacher_batched_prep)is not bool or teacher_batched_prep and not teacher_vectorized:
        raise ValueError('batched preparation requires the explicit vectorized D teacher')
    if type(iteration_policy_lag)is not int or iteration_policy_lag not in (0,1) or iteration_policy_lag and not(device_rollout or python_rollout):
        raise ValueError('one-iteration lag requires an explicit device or Python route')
    if type(device_teacher)is not bool or device_teacher and (not device_rollout or inputs.plan.model.arm!='D'):
        raise ValueError('explicit D device teacher route required')
    if device_rollout and inputs.plan.model.arm=='D' and not device_teacher:
        raise run.MissingDependency('device D teacher is default closed; no FULL fallback')
    # No fake/default executor, zero-result success or panel bypass.
    if inputs.plan.evaluation is None or not (inputs.plan.evaluation.deferred or callable(evaluation_hook)):
        raise run.MissingDependency('declared reviewed evaluation protocol and genuine panel executor required')
    _source(inputs.runtime);_memory(inputs.runtime['memory_policy'],apply=True);_probe(inputs.runtime)
    if python_rollout:
        from . import v5_python_backend
        backend=v5_python_backend.RuntimeBackend(v5_python_backend.prepare(inputs),workers=python_workers)
    else:
        prepared,pool,public,contract=prepare_device_runtime(inputs) if device_rollout else prepare_runtime(inputs)
    options=dict(device_rollout=True) if device_rollout else {}
    if cache_workers:options['cache_workers']=cache_workers
    if teacher_frame_batch:options['teacher_frame_batch']=True
    if teacher_vectorized:options['teacher_vectorized']=True
    if teacher_batched_prep:options['teacher_batched_prep']=True
    if teacher_queue_chunks:options['teacher_queue_chunks']=teacher_queue_chunks
    if device_teacher:options['device_teacher']=True
    if raw_retention_every!=1 or transient_raw_root is not None:
        options.update(raw_retention_every=raw_retention_every,transient_raw_root=transient_raw_root)
    if not python_rollout:
        backend=phase.build_backend(inputs.plan,prepared,pool,public_config=public,actor_contract=contract,gender_policy=inputs.gender_policy,**options)
    from contextlib import nullcontext
    from .v5_training import resident_cache_policy
    with (nullcontext()if resident_cache_bytes is None else resident_cache_policy(resident_cache_bytes)):
        return run.run(inputs.plan,run_root,backend=backend,resume=resume,enable_v5=True,evaluation_hook=evaluation_hook,
            **(dict(iteration_policy_lag=iteration_policy_lag)if iteration_policy_lag else{}))


def main(argv=None,*,evaluation_hook=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--enable-v5',action='store_true');parser.add_argument('--inspect-only',action='store_true')
    parser.add_argument('--arm',required=True,choices=('A0','B0','D0','B1'))
    for name in ('declaration','expected-declaration-sha256','runtime','expected-runtime-sha256','run-root'):parser.add_argument('--'+name,required=True)
    parser.add_argument('--evaluation-protocol');parser.add_argument('--expected-evaluation-protocol-sha256')
    parser.add_argument('--resume',action='store_true');parser.add_argument('--device-rollout',action='store_true');parser.add_argument('--device-teacher',action='store_true')
    parser.add_argument('--python-rollout',action='store_true',help='Explicit owning Showdown A/B backend; never enabled automatically')
    parser.add_argument('--python-workers',type=int,default=1)
    parser.add_argument('--external-evaluation',action='store_true',help='Publish frozen CPU panel requests and continue training')
    parser.add_argument('--cache-workers',type=int,default=0)
    parser.add_argument('--teacher-frame-batch',action='store_true')
    parser.add_argument('--teacher-vectorized',action='store_true')
    parser.add_argument('--teacher-batched-prep',action='store_true',help='Batch root/world preparation for the explicit vectorized D teacher')
    parser.add_argument('--teacher-queue-chunks',type=int,default=0)
    parser.add_argument('--raw-retention-every',type=int,default=1)
    parser.add_argument('--transient-raw-root')
    parser.add_argument('--resident-cache-bytes',type=int)
    parser.add_argument('--iteration-policy-lag',type=int,choices=(0,1),default=0)
    args=parser.parse_args(argv)
    inputs=load_inputs(declaration=args.declaration,expected_declaration_sha256=args.expected_declaration_sha256,
        runtime=args.runtime,expected_runtime_sha256=args.expected_runtime_sha256,arm=args.arm,enable_v5=args.enable_v5)
    if (args.evaluation_protocol is None)!=(args.expected_evaluation_protocol_sha256 is None):
        raise ValueError('explicit evaluation protocol path and digest required together')
    if args.external_evaluation and args.evaluation_protocol is None and not (inputs.plan.evaluation and inputs.plan.evaluation.deferred):
        raise ValueError('external CPU panels require the original declared evaluation protocol')
    if args.evaluation_protocol is not None and inputs.plan.evaluation and inputs.plan.evaluation.deferred:
        raise ValueError('deferred plans consume the bound protocol in the separate evaluator')
    if args.evaluation_protocol is not None:
        from .v5_evaluation import Artifact,EvaluationHook
        if (evaluation_hook is not None or inputs.plan.evaluation is None
                or inputs.plan.evaluation.protocol_sha256!=args.expected_evaluation_protocol_sha256):
            raise ValueError('original declared evaluation hook required; no executor override')
        from .v5_run import _sha
        hook_type=EvaluationHook
        if args.external_evaluation:
            from .v5_deferred_evaluation import DetachedEvaluationHook
            hook_type=DetachedEvaluationHook
        evaluation_hook=hook_type(Artifact(args.evaluation_protocol,args.expected_evaluation_protocol_sha256),_sha(inputs.plan.manifest()))
    if args.inspect_only:
        print(json.dumps(dict(status='BOUND_INPUTS_ONLY_NO_RUNTIME_OR_MODEL',arm=args.arm,declaration_sha256=inputs.declaration_sha256)))
        return 0
    options=dict(device_rollout=True) if args.device_rollout else {}
    if args.python_rollout:options['python_rollout']=True
    if args.python_workers!=1:options['python_workers']=args.python_workers
    if args.cache_workers:options['cache_workers']=args.cache_workers
    if args.teacher_frame_batch:options['teacher_frame_batch']=True
    if args.teacher_vectorized:options['teacher_vectorized']=True
    if args.teacher_batched_prep:options['teacher_batched_prep']=True
    if args.teacher_queue_chunks:options['teacher_queue_chunks']=args.teacher_queue_chunks
    if args.device_teacher:options['device_teacher']=True
    if args.raw_retention_every!=1 or args.transient_raw_root is not None:
        options.update(raw_retention_every=args.raw_retention_every,transient_raw_root=args.transient_raw_root)
    if args.resident_cache_bytes is not None:options['resident_cache_bytes']=args.resident_cache_bytes
    if args.iteration_policy_lag:options['iteration_policy_lag']=args.iteration_policy_lag
    result=execute(inputs,_absolute(args.run_root),resume=args.resume,evaluation_hook=evaluation_hook,**options)
    print(json.dumps(dict(status=result['status'],steps=result.get('steps'),rows=result.get('rows'),
        reason=result.get('reason'),disposition_counts=dict(Counter(result.get('statuses',{}).values())),
        scientific_qualification=False),allow_nan=False))
    return 0 if result['status']=='COMPLETE_DECLARATION' else 1


if __name__=='__main__':raise SystemExit(main())
