"""Explicit finite v5 raw-vs-FP dispatch; legacy loaders/defaults stay separate.

This is callable source, not an experiment declaration or launch. The caller
supplies original catalog/archive/seed bank. All planned cells retain their
places and failures, with no replay or outcome-based replacement. A blocked
device thread needs the owned-worker supervisor below, not another game in the
same process. No legacy bridge score for a cap becomes a v5 observed tie.
"""
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import time
import uuid


SCHEMA='pokezero.v5.raw_foulplay_panel.v1'


def _json_default(value):
    if isinstance(value,Path):return str(value)
    raise TypeError('explicit panel JSON value required')


def _sha(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False,
        default=_json_default).encode()).hexdigest()


class _TransportOnly:
    policy_id='v5-original-owning-actor-routes-all-learner-choices'
    def reset(self):pass
    def select_action(self,*args,**kwargs):raise RuntimeError('legacy policy must never decide a v5 owning action')


def _score(config,game):
    """Only literal actual terminal evidence supplies an observed panel score."""
    if game['capped']:return None
    witness=game.get('terminal_witness')
    if not isinstance(witness,dict):raise ValueError('actual owner terminal witness missing')
    if witness.get('capped',False):raise ValueError('capped terminal cannot become observed outcome')
    winner=witness.get('winner_player');line=witness.get('public_terminal_line')
    if witness.get('status')=='PUBLIC_TIE' and winner is None and line in ('|tie','|tie|'):
        if game.get('winner') is not None or game.get('pokezero_won') or not game.get('tied'):
            raise ValueError('original tie outcome fields disagree')
        return .5
    if witness.get('status')=='PUBLIC_WIN' and winner in ('p1','p2'):
        name=config.pokezero_username if winner==config.pokezero_player else config.foulplay_username
        if line=='|win|'+name:
            if (game.get('winner')!=name or game.get('tied')
                    or game.get('pokezero_won')!=(winner==config.pokezero_player)):
                raise ValueError('original winner outcome fields disagree')
            return float(winner==config.pokezero_player)
    raise ValueError('uncorroborated original terminal remains unknown')


def recipe_config(document):
    """The `config` a recipe records for one resolved ControlledFoulPlayConfig document (its JSON fields): an unset fp_first_arm
    is left out, so recipes and namespaces of panels declared before the field stay byte-identical. _recipe builds the recipe's
    config here and v5_endpoint._checked_result its expected config, so the two always agree."""
    resolved=dict(document)
    if resolved.get('fp_first_arm') is None:
        resolved.pop('fp_first_arm', None)  # Preserve previously declared panel namespaces.
    return resolved


# Single-source declared operation (a set source or mechanics revision from the caller's contract or the archive) is
# refused on this route, by name, until part 3 of declared set sources binds it; undeclared operation is unchanged. The
# DepthN live actor's factory is outside this module and is not refused here.
DECLARED_REFUSED='v5 Foul Play route: declared operation (a set source or mechanics revision) is refused until part 3 of declared set sources'


def _refuse_declared(contract):
    if getattr(contract,'set_source',None) is not None or getattr(contract,'mechanics_revision',None) is not None:
        raise ValueError(DECLARED_REFUSED)


def _foulplay_component_sha256(config, protocol):
    if protocol is None:
        return None
    from .v5_evaluation import _require_foulplay_source
    from . import v5_run
    # Verify and hash the same snapshot of the three FP protocol fields.
    keys = ('foulplay_source', 'foulplay_commit', 'foulplay_python')
    component = json.loads(v5_run._json({key: protocol[key] for key in keys}))
    if str(config.resolved_foulplay_python) != component['foulplay_python']['path']:
        raise ValueError('FoulPlay interpreter differs from the pinned component')
    _require_foulplay_source(component, (config.foulplay_root,))
    return v5_run._sha(component)


def _recipe(config,factory,*,foulplay_protocol=None):
    from . import foulplay_bridge as old
    from .live_protocol_bridge import require_actor_factory
    from .live_protocol_runtime import _require_source,_checkpoint_sha
    if type(config) is not old.ControlledFoulPlayConfig:raise ValueError('original explicit FP configuration required')
    mixture = {}
    contract = getattr(factory, 'contract', None)
    from gpu_engine.mixture_actor import ARCHIVE_SCHEMA as MIXTURE_ARCHIVE_SCHEMA, LAW_SCHEMA
    from gpu_engine.mixture_live_protocol import is_mixture_factory, _provenance
    issued = is_mixture_factory(factory)
    raw_meta = getattr(factory, 'metadata', None)
    try:
        meta_doc = json.loads(raw_meta) if type(raw_meta) is str else None
    except ValueError:
        meta_doc = None
    is_mix_meta = type(meta_doc) is dict and meta_doc.get('schema') in (MIXTURE_ARCHIVE_SCHEMA, LAW_SCHEMA)
    if issued != (getattr(contract, 'mixture_training', None) is not None) or (is_mix_meta and not issued):
        raise ValueError('mixture factory issuance and contract disagree')
    if issued:
        mixture = _provenance(factory, config.showdown_root)
        mixture['foulplay_component_sha256'] = _foulplay_component_sha256(config, foulplay_protocol)
    else:
        _refuse_declared(contract)
        if foulplay_protocol is not None:
            raise ValueError('FoulPlay component pin requires a mixture factory')
    require_actor_factory(config,factory,actor_version='v5')
    old._validate_external_paths(config);_require_source(config,factory.contract)
    if _checkpoint_sha(config.checkpoint)!=factory.contract.checkpoint_sha256:
        raise ValueError('original explicit v5 checkpoint path differs from archived source')
    resolved=recipe_config(json.loads(json.dumps(asdict(config),default=_json_default,allow_nan=False)))
    # V2 self_moves: an on factory (an archive declaring it) records it; off recipes are byte-identical.
    declared=dict(self_moves=True) if getattr(factory.contract,'self_moves',False) else {}
    # The set-posterior law: a law factory records its version (off recipes are byte-identical); the namespace binds it.
    if getattr(factory.contract,'set_posterior_law',None) is not None:declared['set_posterior_law']=factory.contract.set_posterior_law
    # A declared set source: recorded with its lineage digest (undeclared recipes are byte-identical); the namespace binds it.
    from .set_source import write_declaration as write_set_source
    write_set_source(declared,getattr(factory.contract,'set_source',None))
    from .mechanics_revision import write_declaration as write_mechanics   # likewise a declared mechanics revision
    write_mechanics(declared,getattr(factory.contract,'mechanics_revision',None))
    return dict(schema=SCHEMA,actor_version='v5',config=resolved,actor_namespace=factory.contract.namespace,**declared,**mixture,
        archive_sha256=json.loads(factory.metadata)['weights_archive_sha256'],
        checkpoint_sha256=factory.contract.checkpoint_sha256,
        category_vocabulary_sha256=factory.config.category_vocabulary_sha256,
        label_vocabulary_sha256=factory.config.label_vocabulary.sha256,
        deterministic=factory.deterministic,inference_precision=factory.compute_dtype,
        learner_seconds=factory.learner_seconds)


async def load_and_run(config,archive,*,catalog,contract,expected_archive_sha256,
        expected_checkpoint_sha256,expected_category_vocabulary_sha256,expected_label_vocabulary_sha256,
        deterministic=True,compute_dtype='float32',enable_v5=False,**run_options):
    """Actual explicit archive load -> owning actor -> original FP game body."""
    if enable_v5 is not True:raise ValueError('explicit v5 FP enablement required')
    _refuse_declared(contract)   # the caller's side; a declared archive refuses in load_factory (expected: none)
    from .live_protocol_actor import require_contract_simulator_revision
    if config is not None:
        require_contract_simulator_revision(contract,showdown_root=config.showdown_root,
            context='v5_foulplay.load_and_run')
    import jax
    from gpu_engine.v5_live_protocol import load_factory   # V2 self_moves: it serves the archive as declared
    # Own matched main-thread setup, restoring it when this explicit call ends.
    with jax.default_matmul_precision('highest'),jax.enable_x64(False):
        factory=load_factory(archive,catalog=catalog,contract=contract,
            expected_archive_sha256=expected_archive_sha256,expected_checkpoint_sha256=expected_checkpoint_sha256,
            expected_category_vocabulary_sha256=expected_category_vocabulary_sha256,
            expected_label_vocabulary_sha256=expected_label_vocabulary_sha256,deterministic=deterministic,
            compute_dtype=compute_dtype,enable_v5=True)
        return await run_panel(config,factory,enable_v5=True,**run_options)


async def load_and_run_mixture(config, archive, *, expected_archive_sha256, expected_checkpoint_sha256,
                               conditioning_token='unknown', world=None, deterministic=True,
                               ruleset=None, set_source_root=None, vocabulary_root=None, vocabulary=None,
                               compute_dtype='float32', foulplay_protocol=None, **run_options):
    """Run on the panel checkout. Pass the evaluation protocol to verify its pinned FP component.

    Set owning_allow_maybe_trapped_switches on the panel for guarded switch retries.
    """
    import jax
    from gpu_engine.mixture_live_protocol import load_mixture_factory
    from .v5_contract import _binding
    _binding(expected_archive_sha256)
    _binding(expected_checkpoint_sha256)
    with jax.default_matmul_precision('highest'), jax.enable_x64(False):
        target = dict(ruleset=ruleset, set_source_root=set_source_root, vocabulary_root=vocabulary_root,
                      vocabulary=vocabulary)
        factory = load_mixture_factory(archive, showdown_root=config.showdown_root, world=world,
            **{key: value for key, value in target.items() if value is not None},
            conditioning_token=conditioning_token, expected_archive_sha256=expected_archive_sha256,
            expected_checkpoint_sha256=expected_checkpoint_sha256, deterministic=deterministic,
            compute_dtype=compute_dtype, allow_maybe_trapped_switches=config.owning_allow_maybe_trapped_switches)
        return await run_panel(config, factory, enable_v5=True, foulplay_protocol=foulplay_protocol, **run_options)


async def run_panel(config,factory,*,previous=None,expected_previous_sha256=None,progress_callback=None,
        trajectory_callback=None,progress_path=None,enable_v5=False,game_offsets=None,packed_starts=None,
        packed_birth_callback=None,oracle_callback=None,foulplay_protocol=None):
    """One original finite declared panel; exceptions remain unknown cells.

    The original low-level runner receives explicit offsets of the ORIGINAL
    config bank. Thus seed, FP seed and owning stream ordinal do not change on
    failure/resume. The old checkpoint loader is never called. Timeout stops
    further attempts until a fresh owned worker resumes not-attempted cells.
    """
    if enable_v5 is not True:raise ValueError('explicit v5 FP enablement required')
    from . import foulplay_bridge as old
    from .observation import ObservationFeatureMasks
    from .showdown import V4_REPLAY_OBSERVATION_SPEC
    check_fp_first_transport(config, factory, oracle_callback)
    recipe = (_recipe(config, factory) if foulplay_protocol is None
              else _recipe(config, factory, foulplay_protocol=foulplay_protocol))
    if game_offsets is not None:
        if (type(game_offsets) is not tuple or not game_offsets
                or tuple(sorted(set(game_offsets)))!=game_offsets
                or any(type(i) is not int or not 0<=i<config.games for i in game_offsets)):
            raise ValueError('ordered original panel offsets required')
        recipe['game_offsets']=list(game_offsets)
    offsets=tuple(range(config.games)) if game_offsets is None else game_offsets
    if packed_birth_callback is not None and (packed_starts is None or len(offsets) != 1):
        raise ValueError('packed birth callback requires a single declared packed-start cell')
    if packed_starts is not None:
        if set(packed_starts) != set(offsets):
            raise ValueError('one immutable packed start per original offset required')
        recipe['packed_starts'] = [[i, _sha(asdict(packed_starts[i]))] for i in offsets]
    namespace=_sha(recipe)
    fp=(old._per_seed_foulplay_random_seed_schedule(config,count=config.games) if game_offsets is None
        else old._per_seed_foulplay_random_seed_schedule_for_offsets(config,offsets=offsets))
    rows=[dict(offset=i,seed=config.seed_start+i,fp_seed=seed,status='NOT_ATTEMPTED',score=None,
        duration_seconds=None,reason=None,source_result_sha256=None,source_game=None,invocation_id=None)
        for i,seed in zip(offsets,fp)]
    invocation=uuid.uuid4().hex
    started=time.time()
    if previous is not None:
        if (type(previous) is not dict or _sha(previous)!=expected_previous_sha256
                or previous.get('schema')!=SCHEMA or previous.get('namespace')!=namespace
                or type(previous.get('rows')) is not list or len(previous['rows'])!=len(rows)):
            raise ValueError('same original finite v5 panel declaration required')
        ended=False
        for expected,actual in zip(rows,previous['rows']):
            if any(actual.get(k)!=expected[k] for k in ('offset','seed','fp_seed')):raise ValueError('original panel cell order differs')
            status=actual.get('status')
            if status not in ('NOT_ATTEMPTED','RUNNING','COMPLETE','CAPPED','REFUSED','FAILED') or ended and status!='NOT_ATTEMPTED':
                raise ValueError('original attempted prefix required, no skipped cells')
            ended|=status=='NOT_ATTEMPTED';expected.update(actual)
            game=actual.get('source_game')
            if game is not None and (_sha(game)!=actual.get('source_result_sha256') or game.get('seed')!=expected['seed']):
                raise ValueError('saved actual original panel game changed')
            if status=='COMPLETE' and (game is None or actual.get('score')!=_score(config,game) or game['capped']):
                raise ValueError('saved complete score differs from literal original terminal')
            if status!='COMPLETE' and actual.get('score') is not None:raise ValueError('unknown panel outcome cannot carry a score')
            if status=='RUNNING':expected.update(status='FAILED',score=None,reason='interrupted-original-root-not-replayed')
        started=previous['started_unix']
    masks=factory.contract.encoder_masks();masks['opponent_tendency_stats_block']=masks.pop('stats_block')
    masks=ObservationFeatureMasks(**masks)
    path=None if progress_path is None else Path(progress_path)
    if path is not None and path.exists() and (previous is None or _sha(json.loads(path.read_bytes()))!=expected_previous_sha256):
        raise ValueError('owned progress path must be fresh or match original resume artifact')
    def report():
        completed=[row['score'] for row in rows if row['status']=='COMPLETE']
        unknown=len(rows)-len(completed);total=sum(completed)
        return dict(schema=SCHEMA,namespace=namespace,recipe=recipe,started_unix=started,invocation_id=invocation,
            rows=[dict(row) for row in rows],counts={s:sum(row['status']==s for row in rows)
                for s in ('NOT_ATTEMPTED','RUNNING','COMPLETE','CAPPED','REFUSED','FAILED')},
            completed_only_score=total/len(completed) if completed else None,
            score_bounds=[total/len(rows),(total+unknown)/len(rows)],unknown_cells=unknown,
            full_B4_qualified=False,physics_qualified=False,strength_qualified=False)
    def publish():
        value=report()
        if path is not None:
            path.parent.mkdir(parents=True,exist_ok=True)
            temporary=path.with_name('.'+path.name+'.'+invocation+'.pending')
            with temporary.open('x') as stream:
                json.dump(value,stream,sort_keys=True,allow_nan=False);stream.flush();os.fsync(stream.fileno())
            temporary.replace(path)
        if progress_callback is not None:progress_callback(value)
    publish()
    for row in rows:
        if row['status']!='NOT_ATTEMPTED':continue
        from .owning_worker_runtime import compilation_snapshot
        row.update(status='RUNNING',invocation_id=invocation,
            worker_compilation=dict(before=compilation_snapshot(factory)))
        publish();clock=time.monotonic()
        try:
            result=await old._run_controlled_foulplay_games(config,policy=_TransportOnly(),
                policy_id='v5-raw-'+recipe['archive_sha256'][:12],vocab=factory.catalog.vocabulary,
                dex=factory.catalog.dex,observation_spec=V4_REPLAY_OBSERVATION_SPEC,feature_masks=masks,
                checkpoint_sha256=factory.contract.checkpoint_sha256,trajectory_callback=trajectory_callback,
                owning_actor_factory=factory,actor_runtime=factory,actor_version='v5',game_offsets=(row['offset'],),
                **(dict(packed_starts={row['offset']: packed_starts[row['offset']]}) if packed_starts is not None else {}),
                **(dict(packed_birth_callback=packed_birth_callback) if packed_birth_callback is not None else {}),
                **(dict(oracle_callback=oracle_callback) if oracle_callback is not None else {}))
            if (len(result.games)!=1 or result.games[0].seed!=row['seed']
                    or result.foulplay_random_seed_schedule!=(row['fp_seed'],)):
                raise ValueError('actual original FP game cell/seed differs')
            game=result.games[0];source=game.to_dict()
            row.update(source_result_sha256=_sha(source),source_game=source)
            if game.capped:row.update(status='CAPPED',score=None,reason='original-round-cap')
            else:row.update(status='COMPLETE',score=_score(config,source))
        except Exception as error:
            row.update(status='REFUSED' if isinstance(error,ValueError) else 'FAILED',score=None,
                reason=type(error).__name__+': '+str(error)[:1024])
            if isinstance(error,TimeoutError):
                row['worker_compilation']['after']=compilation_snapshot(factory)
                row['duration_seconds']=time.monotonic()-clock;publish();break
        row['worker_compilation']['after']=compilation_snapshot(factory)
        row['duration_seconds']=time.monotonic()-clock;publish()
    return report()


def check_fp_first_transport(config, factory, callback):
    """Bind the controlled arm, actual search backend and private transport before play."""
    from .foulplay_oracle import ARM_MODES

    arm = getattr(config, "fp_first_arm", None)
    backend = getattr(factory, "backend", None)
    client = getattr(backend, "client", None)
    if arm is None:
        if callback is not None or getattr(client, "oracle_mode", None) is not None:
            raise ValueError("FP oracle transport requires an explicit controlled arm")
        return
    from .depthn_live_actor import Client, check_oracle_echo

    check_oracle_echo({}, {"cell": getattr(backend, "cell", None)})
    if arm == "R":
        if client is not None or callback is not None:
            raise ValueError("raw FP-first arm requires a raw factory without a search client")
        return
    # Any served rung, depth and reply model (an explicit per-request mode); DN2W32 keeps its r5b retry policy.
    if (arm not in ARM_MODES or type(client) is not Client or client.oracle_mode != ARM_MODES[arm]
            or client.search_depth is None or client.reply_model is None
            or client.rung == "DN2W32" and not client.retry_on_timeout):
        raise ValueError("FP-first arm requires its matching search client: an explicit search depth and reply model "
                         "(DN2W32 with the r5b retry policy)")
    expected = client.oracle_scope if ARM_MODES[arm] is not None else None
    if callback != expected:
        raise ValueError("FP oracle callback must match the controlled factory's own client")


def _stop_panel_owned_group(process,group,grace,*,group_exists,signal_group,sleep):
    """Same bounded TERM/KILL/group-check/reap pattern as v5_run03d."""
    def alive():return group_exists(group)
    def send(value):
        try:signal_group(group,value)
        except ProcessLookupError:pass
    if alive():send(signal.SIGTERM)
    end=time.monotonic()+grace
    while alive() and time.monotonic()<end:sleep(min(.1,max(0.,end-time.monotonic())))
    if alive():
        send(signal.SIGKILL);end=time.monotonic()+grace
        while alive() and time.monotonic()<end:sleep(min(.1,max(0.,end-time.monotonic())))
    if alive():raise RuntimeError('owned worker process group remains after bounded cleanup')
    try:process.wait(timeout=grace)
    except subprocess.TimeoutExpired:
        process.kill()
        try:process.wait(timeout=grace)
        except subprocess.TimeoutExpired as error:
            raise RuntimeError('owned worker leader remains after bounded cleanup') from error


def supervise_panel(command,*,progress_path,initial_window_seconds,longest_multiplier=5.,
        backstop_seconds=30*24*3600.,poll_seconds=1.,grace_seconds=10.,popen=subprocess.Popen,
        group_exists=None,signal_group=None,sleep=time.sleep):
    """Hard bound a NEW owned worker/group, including blocked device threads.

    Direct async callers retain late-result rejection but cannot preempt JAX.
    Run that caller inside this supervisor for actual stall/backstop enforcement.
    Only the newly created session/process group may receive cleanup signals.
    Historical started_unix remains provenance; the distant backstop bounds
    THIS invocation, including an explicitly authorized resumed invocation.
    """
    values=(initial_window_seconds,longest_multiplier,backstop_seconds,poll_seconds,grace_seconds)
    if (os.name!='posix' or any(type(x) not in (int,float) or not 0<x<float('inf') for x in values)
            or longest_multiplier<3 or backstop_seconds<10*initial_window_seconds):
        raise ValueError('finite positive owned-group watchdog and distant backstop required')
    signal_group=os.killpg if signal_group is None else signal_group
    if group_exists is None:
        def group_exists(group):
            try:os.killpg(group,0);return True
            except ProcessLookupError:return False
    path=Path(progress_path)
    baseline_invocation=json.loads(path.read_bytes()).get('invocation_id') if path.is_file() else None
    process=popen(command,start_new_session=True);group=process.pid
    if type(group) is not int or group<=0 or group==os.getpgrp():raise ValueError('new isolated owned worker group required')
    started=last=time.monotonic();completed=0;longest=0.;reason=None
    failure=None;namespace=None
    try:
        while process.poll() is None:
            if path.is_file():
                current=json.loads(path.read_bytes())
                if current['schema']!=SCHEMA or namespace is not None and current['namespace']!=namespace:
                    raise ValueError('original finite panel progress namespace changed')
                namespace=current['namespace'];done=[row for row in current['rows'] if row['status']=='COMPLETE']
                if len(done)<completed:raise ValueError('completed panel progress regressed')
                if len(done)>completed:
                    completed=len(done);last=time.monotonic();longest=max(longest,max(row['duration_seconds'] for row in done))
                current_id=current.get('invocation_id')
                if (current_id is not None and current_id!=baseline_invocation and any(
                        row.get('invocation_id')==current_id and row['status']=='FAILED'
                        and str(row.get('reason','')).startswith('TimeoutError:') for row in current['rows'])):
                    reason='LEARNER_TIMEOUT'
            now=time.monotonic()
            if now-started>backstop_seconds:reason='DISTANT_BACKSTOP'
            elif reason is None and now-last>max(initial_window_seconds,longest_multiplier*longest):reason='NO_COMPLETED_GAME_WITHIN_ADAPTIVE_WINDOW'
            if reason:break
            sleep(poll_seconds)
    except BaseException as error:failure=error
    finally:
        _stop_panel_owned_group(process,group,grace_seconds,
            group_exists=group_exists,signal_group=signal_group,sleep=sleep)
    if failure is not None:raise failure
    return dict(exit_code=process.returncode,owned_pid=process.pid,owned_group=group,
        cleanup_confirmed=not group_exists(group),stop_reason=reason)
