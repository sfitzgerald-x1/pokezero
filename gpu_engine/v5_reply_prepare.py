"""Pinned source ingestion through the frozen views, then one record publisher.

No labels are reconstructed here. Human rows use human_rows; archive rows go
through the archive reader and complete replay. Excluded sources produce only
an accounting record, never a verification ledger promoted to fitting evidence.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import io
import json
import os
from pathlib import Path
import re
import subprocess

import numpy as np

from . import v5_reply_contract as c, v5_reply_data as data, v5_reply_views as views


@dataclass(frozen=True)
class SourceSession:
    """The complete source archive independently pinned and verified by the launcher.

    No hand-maintained module allowlist: changing any file changes this identity.
    The launcher executes the archive's extraction; callers supply its path and
    selected digest explicitly. Each source rechecks the archive and resources.
    """
    archive: Path
    sha256: str

    @c.entrance
    def __post_init__(self):
        object.__setattr__(self, 'archive', Path(self.archive))
        self.verify()

    @c.entrance
    def verify(self):
        c.pinned_bytes(self.archive, limit=c.MAX_ARRAY_BYTES, expected=self.sha256)
        return self.sha256


# The archive replay simulator: the bridge script and every local module it imports.
BRIDGE_MODULES = c.BRIDGE_MODULES
_LOCAL_IMPORT = re.compile(r"""from\s+["']\./([^"']+)["']""")
_TREE = ("const p=require(process.argv[1]);"
         "console.log(JSON.stringify(Object.assign(p.compiledTree(process.argv[2]),{node:process.version})));")
# A simulator rejection of a recorded choice during exact replay: the archive did
# not record the choice that was finally played (census 003). Only this message.
SIMULATOR_REJECTION = frozenset({"[Unavailable choice] Can't switch: The active Pok\u00e9mon is trapped"})
SIMULATOR_REJECTION_CAUSE = 'archive_simulator_rejected_recorded_choice'


@dataclass(frozen=True)
class ReplayEnvironment:
    """The replay simulator: bridge files, Showdown tree and node, bound to the PROCESS that replays.

    Paths must be absolute and are held as real paths, so no symlink is followed later and
    no PATH lookup happens; the node real path is enforced by ``make_env`` and launched as
    is. Environments come only from ``make_env``, whose spawn hook records the identity
    computed from the exact paths each bridge process is started with. The identity joins
    the reconstruction resources, so it is in the declaration and every execution record
    and is rechecked per source like the tables.

    Limits (recorded, not enforced): the local-import check covers the bridge's ``./``
    imports only and is not a general JavaScript dependency verifier; the compiled tree
    digest measures regular ``.js``/``.json`` files under ``dist`` only; node is bound by
    its real path and version, not by a hash of its binary.
    """
    bridge: Path
    showdown_root: Path
    node: Path

    @c.entrance
    def __post_init__(self):
        for name in ('bridge', 'showdown_root', 'node'):
            value = getattr(self, name)
            c.require(isinstance(value, (str, Path)) and str(value) and Path(value).is_absolute(),
                      'absolute replay environment paths required')
            object.__setattr__(self, name, Path(os.path.realpath(value)))
        c.require(self.bridge.name == BRIDGE_MODULES[0], 'replay bridge entry script required')

    @c.entrance
    def identity(self):
        files = {}
        for name in BRIDGE_MODULES:
            c.require((self.bridge.parent/name).is_file(), 'replay bridge module missing')
            blob = c.read_bytes(self.bridge.parent/name, limit=1 << 24)
            files[name] = hashlib.sha256(blob).hexdigest()
            imported = set(_LOCAL_IMPORT.findall(blob.decode('utf-8')))
            c.require(imported <= set(BRIDGE_MODULES), 'replay bridge imports an unbound local module')
        tree = json.loads(subprocess.run([str(self.node), '-e', _TREE, str(Path(__file__).with_name('gender_policy.cjs')),
            str(self.showdown_root/'dist')], check=True, capture_output=True, text=True, timeout=300).stdout)
        c.require(set(tree) == {'sha256', 'files', 'node'} and re.fullmatch('[0-9a-f]{64}', tree['sha256']) is not None
                  and type(tree['files']) is int and tree['files'] > 0, 'compiled Showdown tree identity required')
        return c.replay_environment(dict(bridge=files, showdown_compiled_tree_sha256=tree['sha256'],
                                         showdown_compiled_files=tree['files'], node_version=tree['node']))

    @c.entrance
    def make_env(self, config, **observation_options):
        """The only replay environment preparation accepts: real paths, and a spawn hook that records
        the identity of the exact bridge, tree and node every bridge process is started with."""
        from . import v5_fp_archive_views as replay
        c.require(type(config) is dict and type(config.get('showdown_root')) is str and type(config.get('node_binary')) is str
                  and Path(config['node_binary']).is_absolute()
                  and Path(os.path.realpath(config['showdown_root'])) == self.showdown_root
                  and Path(os.path.realpath(config['node_binary'])) == self.node,
                  'archive replay configuration names another simulator or a relative node')
        env = replay.make_env(dict(config, showdown_root=str(self.showdown_root), node_binary=str(self.node),
                                   bridge=str(self.bridge)), **observation_options)
        spawn = env._start_bridge

        def recorded_spawn():
            # Computed from exactly what the spawn uses (no PATH lookup: the node is an absolute real path).
            config = env.config
            measured = ReplayEnvironment(config.resolved_bridge_path(), config.resolved_showdown_root(), config.node_binary)
            c.require((measured.bridge, measured.showdown_root, measured.node, config.node_binary)
                      == (self.bridge, self.showdown_root, self.node, str(self.node)), 'replay launch paths differ from the binding')
            identity = measured.identity()
            object.__setattr__(env, '_v5_replay_spawn', None)
            spawn()
            c.require(Path(os.path.realpath(config.resolved_bridge_path())) == self.bridge
                      and Path(os.path.realpath(config.resolved_showdown_root())) == self.showdown_root,
                      'replay launch paths changed while starting')
            object.__setattr__(env, '_v5_replay_spawn', dict(identity=identity, process=env._process))
        env._start_bridge = recorded_spawn
        env._v5_replay_environment = self
        return env

    @c.entrance
    def require_env(self, env, expected):
        """Bind the live bridge process: spawn it now if none runs, then require its spawn-time
        identity to equal the declared one. Returns the bound process for the after-replay check."""
        c.require(getattr(env, '_v5_replay_environment', None) is self,
                  'replay environment was not created by its binding')
        process = env._process
        if process is None or process.poll() is not None:
            env.close(); env._validate_runtime(); env._start_bridge()
            process = env._process
        return self.require_process(env, expected, process)

    @c.entrance
    def require_process(self, env, expected, process):
        """The process that ran (or is running) the replay is the one recorded at its spawn."""
        record = getattr(env, '_v5_replay_spawn', None)
        c.require(record is not None and process is not None and record['process'] is process
                  and env._process is process and record['identity'] == c.replay_environment(expected),
                  'running replay process differs from its binding')
        return process


@c.entrance
def declare(document):
    """Declare a NEW prepared inventory. One containing archive games that will be replayed
    (fitting roles) must bind its replay environment now, not on its first replay.
    Previously pinned stores remain readable under their own pins through ``data``."""
    raw = c.canonical(document); sha = hashlib.sha256(raw).hexdigest()
    dataset = data.Dataset(raw, sha, document.get('binding') if type(document) is dict else None)
    declared = dataset._declared
    replayed = any(g['origin'] == 'fp' and g['role'] in ('train', 'validation') for g in declared['games'])
    c.require(declared['purpose'] != 'prepared' or not replayed or 'replay_environment' in declared['binding']['resources'],
              'a new inventory with replayed archive games must declare its replay environment')
    return dataset


def simulator_rejection(error):
    from pokezero.local_showdown import LocalShowdownError
    return type(error) is LocalShowdownError and str(error) in SIMULATOR_REJECTION


def _resource_value(value):
    """Canonical sets are unordered; tuple/list variant order remains significant.

    Frozen dataclasses and read-only mappings (the encoder's frozen dex copy) are
    reduced to the same plain values as the reconstruction tables' mutable ones.
    """
    from collections.abc import Mapping
    from dataclasses import fields, is_dataclass
    if is_dataclass(value) and not isinstance(value, type):
        return {f.name: _resource_value(getattr(value, f.name)) for f in fields(value)}
    if isinstance(value, Mapping):
        c.require(all(type(k) is str for k in value), 'unsupported reconstruction resource key')
        return {k: _resource_value(value[k]) for k in sorted(value)}
    if isinstance(value, (set, frozenset)):
        return sorted((_resource_value(v) for v in value), key=c.canonical)
    if isinstance(value, (list, tuple)): return [_resource_value(v) for v in value]
    c.require(value is None or type(value) in (str, bool, int, float), 'unsupported reconstruction resource value')
    return value


@c.entrance
def resource_identity(tables, factory, replay=None):
    """Hash the actual reconstruction objects, including dex trapping callbacks, and the replay simulator."""
    source = tables.source.metadata.source_hash
    import re
    c.require(type(source) is str and re.fullmatch('[0-9a-f]{16}', source) is not None,
              'native pinned reconstruction source hash required')
    c.require(factory.catalog.source.source_hash == source, 'encoder and reconstruction source differ')
    # The encoder factory receives its dex as a separate argument and compiles its
    # own frozen copy; it must be the very dex the reconstruction tables verified.
    dex = c.sha(_resource_value(tables.dex))
    c.require(c.sha(_resource_value(factory.catalog.dex)) == dex, 'encoder and reconstruction dex differ')
    encoder = np.asarray(factory.catalog.binding, dtype=np.uint32)
    adapter = np.asarray(factory.tail.tables.binding, dtype=np.uint32)
    c.require(encoder.shape == (8,) and adapter.shape == (8,), 'compiled encoder and adapter bindings required')
    return dict(source_sha256=c.sha({'pinned_source_hash': source}), dex_sha256=dex,
        encoder_binding=encoder.astype('>u4').tobytes().hex(), adapter_binding=adapter.astype('>u4').tobytes().hex(),
        reconstruction_sha256=c.sha(_resource_value(dict(gen=tables.gen, gender=tables.gender,
            universes={k: asdict(v) for k, v in tables.universes.items()},
            move_metadata=tables.source.move_metadata, species_metadata=tables.source.species_metadata))),
        **({} if replay is None else dict(replay_environment=_replay(replay).identity())))


def _replay(replay):
    c.require(type(replay) is ReplayEnvironment, 'verified replay environment required')
    return replay


@dataclass(frozen=True, init=False)
class PreparedSource:
    """Immutable execution output; only prepare_source constructs this capability."""
    arrays_raw: bytes
    _context: bytes

    def __init__(self, *args, **kwargs):
        raise c.DatasetError('prepared sources require source reconstruction and calculator execution')

    @property
    def context(self): return c.document(self._context)


def _seal(arrays, *, dataset, ordinal, census, status, execution):
    buffer = io.BytesIO(); np.savez_compressed(buffer, **arrays)
    result = object.__new__(PreparedSource)
    object.__setattr__(result, 'arrays_raw', buffer.getvalue())
    object.__setattr__(result, '_context', c.canonical(dict(dataset_sha256=dataset.sha256,
        ordinal=ordinal, census=census, status=status, execution=execution)))
    return result


@c.entrance
def view_binding(factory, *, tables, session, calculator=None, preparation=None, replay=None):
    from pokezero.posterior_law_flag import run_declaration
    config = factory.config; actor = factory.contract
    prior = np.asarray(factory.tail.tables.law_prior)
    c.require(type(session) is SourceSession, 'verified worker source session required')
    result = dict(schema=views.SCHEMA, view='b', source_archive_sha256=session.verify(),
        resources=resource_identity(tables, factory, replay),
        checkpoint_sha256=actor.checkpoint_sha256,
        category_vocabulary_sha256=config.category_vocabulary_sha256,
        category_vocab_size=config.category_vocab_size,
        label_vocabulary_sha256=config.label_vocabulary.sha256,
        self_moves=actor.self_moves, set_posterior_law=actor.set_posterior_law,
        law_sha256=run_declaration(actor.set_posterior_law)[1],
        law_prior_sha256=hashlib.sha256(c.canonical([prior.dtype.str, list(prior.shape)]) + prior.tobytes()).hexdigest(),
        law_evidence='protocol-root-peer', gender_blind=True, bench_order='reconstructed-request',
        calculator=calculator, preparation=preparation, fitting_population=c.FITTING_POPULATION,
        censors=list(views.CENSORS))
    return c.binding(result, expected=result)


@c.entrance
def prepare_source(directory, *, dataset, ordinal, source_raw, factory, tables=None,
                   session, calculator=None, env=None, environment=None):
    """Commit one entire source or counted refusal; operational failures propagate.

    ``source_raw`` is the independently pinned input row, not a path to reopen.
    The declaration separately pins replay content and metadata bytes, so changing
    a rating, source index or seed cannot silently preserve a source's identity.
    """
    declared = dataset._declared; c.integer(ordinal, high=len(declared['games'])-1)
    game = declared['games'][ordinal]; binding = declared['binding']
    c.require(type(source_raw) is bytes and hashlib.sha256(source_raw).hexdigest() == game['input_sha256'],
              'consumed source metadata differs from declaration')
    source = c.document(source_raw, max_string=16*1024*1024)
    c.require(declared['purpose'] == 'prepared', 'preparation requires a prepared dataset declaration')
    observed = view_binding(factory, tables=tables, session=session,
                            calculator=binding['calculator'], preparation=binding['preparation'], replay=environment)
    c.binding(observed, expected=binding)
    if binding['preparation'] is None:
        c.require(calculator is None, 'unexpected calculator')
    else:
        from .v5_reply_calculator import Calculator
        c.require(type(calculator) is Calculator and calculator.target == binding['preparation'],
                  'explicit matching calculator required')
    if game['origin'] == 'human':
        c.require(source['id'] == game['native_id'] and source['index'] == game['source_index']
            and type(source['log']) is str
            and hashlib.sha256(source['log'].encode()).hexdigest() == game['source_sha256']
            and c.human_content(source['log']) == game['canonical_sha256'],
            'human replay content or identity differs')
    else:
        c.require(source['game_id'] == game['native_id'] and source['cluster_index'] == game['source_index']
            and source['split'] == game['role'] and [source['battle_seed'], source['fp_seed']] == game['seed']
            and source['journal_file_sha256'] == game['source_sha256']
            and source.get('trajectory_sha256') == game['trajectory_sha256'], 'archive content, trajectory or seed differs')
    status = 'accepted'
    if game['role'] in ('excluded', 'retired', 'unused'):
        rows = []
        ledger = dict(decision_attempted=0, decision_encoded=0, decision_discarded=0,
                      decision_count_known=False, **{'censor:role_not_materialized': 0})
        status = 'excluded'
    else:
        try:
            if game['origin'] == 'human':
                rows = views.human_rows(tables, factory, source, imputations=game['imputations'])
            else:
                from . import fp_journal_archive as archive, v5_fp_archive_views as replay
                c.require(env is not None and game['imputations'] == 1, 'archive environment and one exact reconstruction required')
                try:
                    bundle = archive.load_replay_bundle(source)
                except archive.ArchiveError as error:
                    if error.code == 'io_error':
                        raise OSError('archive source is operationally unavailable') from error
                    attempted = c.integer(source['decision_count'], high=100000)
                    refusal = views.ViewError('archive_' + error.code)
                    views.reject_game(refusal, {}, attempted=attempted, count_known=True)
                    raise refusal from error
                c.eligible_representation(bundle)
                c.require(c.trajectory(bundle) == game['trajectory_sha256'], 'consumed archive trajectory differs')
                c.require('replay_environment' in binding['resources'], 'archive replay requires a bound replay environment')
                expected = binding['resources']['replay_environment']
                process = _replay(environment).require_env(env, expected)
                try:
                    rows = replay.replay_bundle(env, bundle, factory)
                except Exception as error:
                    environment.require_process(env, expected, process)   # no restart onto another simulator
                    if not simulator_rejection(error): raise
                    refusal = views.ViewError(SIMULATOR_REJECTION_CAUSE)
                    views.reject_game(refusal, {}, attempted=len(bundle['opponent_moves']), count_known=True)
                    raise refusal from error
                environment.require_process(env, expected, process)
            ledger = rows.admission
        except views.ViewError as error:
            c.require(type(error.admission) is dict, 'refused view lacks admission accounting')
            rows, ledger, status = [], error.admission, 'refused'
    arrays, keep = data.columns(rows, dataset=dataset, ordinal=ordinal)
    inputs_sha256 = data.array_digest(arrays)
    if binding['calculator'] is not None:
        if len(arrays['label']):
            from .v5_reply_calculator import PreparedFeatures
            computed = calculator(arrays)
            c.require(type(computed) is PreparedFeatures and computed.receipt['target'] == binding['preparation']
                and computed.receipt['inputs_sha256'] == inputs_sha256, 'calculator execution identity differs')
            arrays = computed.arrays()
            c.require(data.array_digest(arrays) == computed.receipt['outputs_sha256'], 'calculator output identity differs')
        else:
            arrays.update({k: np.empty((0,)+shape, dtype) for k, (shape, dtype) in c.row_layout(binding).items()
                           if k.startswith('v5_calc.')})
    _, partial = c.rows(arrays, dataset=declared, source_ordinals=[ordinal], role=game['role'])
    stats = dict(attempted=ledger['decision_attempted'], encoded=len(rows),
        discarded=ledger['decision_discarded'], filtered=len(rows)-int(keep.sum()),
        fitting=len(arrays['label']), full=int((~partial).sum()), partial=int(partial.sum()),
        count_known=ledger['decision_count_known'],
        causes={k[7:]: v for k, v in ledger.items() if k.startswith('censor:') and not k.endswith((':p1', ':p2'))})
    # Recheck resources after reconstruction as well as before it. Resource caches
    # are external mutable objects; their declared names alone are not identities.
    c.binding(view_binding(factory, tables=tables, session=session,
        calculator=binding['calculator'], preparation=binding['preparation'], replay=environment), expected=binding)
    execution = dict(schema='pokezero.reply.prepared-source.v1',
        source_archive_sha256=binding['source_archive_sha256'], resources_sha256=c.sha(binding['resources']),
        target=binding['preparation'], inputs_sha256=inputs_sha256, outputs_sha256=data.array_digest(arrays))
    prepared = _seal(arrays, dataset=dataset, ordinal=ordinal, census=stats, status=status, execution=execution)
    return data.save_prepared(directory, prepared, dataset=dataset)
