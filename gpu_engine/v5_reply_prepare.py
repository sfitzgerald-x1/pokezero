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
import sys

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
# Simulator dependencies outside dist, chosen mechanically: the package directories of every file outside
# dist that Node opens or loads while a seeded and an unseeded Gen 3 random battle run on the bound runtime
# (measured: exactly these two; neither declares dependencies, which identity() requires), plus the root
# package.json. Anything else is absent from the replay snapshot, so loading it fails loudly.
REPLAY_DEPENDENCY_PACKAGES = ('sql-template-strings', 'ts-chacha20')
# The env's Python side reads the Gen 3 random-battle set source from the simulator root it is configured with
# (LocalShowdownEnv.__init__ -> load_gen3_randbat_source_cached -> Gen3RandbatSource.from_showdown_root), whose
# provenance hash covers these raw files, the generator, and every engine file randbat._audit_source_paths
# selects (sim/, data/mods/gen3/, data/{abilities,items,moves}.ts and their dist builds). The replay env is
# configured with the snapshot root, so every such file outside the measured tree is copied and bound as a
# third set, chosen by that same function.
REPLAY_SET_SOURCE_FILES = ('data/random-battles/gen3/sets.json', 'data/random-battles/gen3/teams.ts')
_SET_SOURCE_GENERATOR = 'dist/data/random-battles/gen3/teams.js'
# Launch-time check, run by the bound node on the snapshot without the bridge files: every file Node opens or
# loads while a seeded and an unseeded Gen 3 random battle run, and the global module folders it would search.
_LOADED = r"""
const fs = require('fs'), path = require('path'), Module = require('module');
const root = process.argv[1], opened = new Set();
for (const name of ['readFileSync', 'openSync', 'readdirSync', 'statSync', 'existsSync', 'realpathSync', 'lstatSync', 'accessSync']) {
  const orig = fs[name];
  fs[name] = function (p, ...rest) { if (typeof p === 'string' || p instanceof URL) opened.add(String(p)); return orig.call(this, p, ...rest); };
}
const { BattleStream, getPlayerStreams } = require(path.join(root, 'dist', 'sim', 'index.js'));
require(path.join(root, 'dist', 'sim', 'state.js'));
async function play(seed) {
  const s = getPlayerStreams(new BattleStream({ keepAlive: false }));
  const start = { formatid: 'gen3randombattle' }, p1 = { name: 'p1' }, p2 = { name: 'p2' };
  if (seed) { start.seed = seed; p1.seed = '5,6,7,8'; p2.seed = '9,10,11,12'; }
  let turns = 0;
  const done = (async () => { for await (const chunk of s.omniscient) { if (/\|turn\|/.test(chunk)) turns++; if (/\|(win|tie)\b/.test(chunk)) return; } })();
  for (const who of ['p1', 'p2']) (async () => { for await (const chunk of s[who]) {
    if (chunk.startsWith('|request|') && !JSON.parse(chunk.slice(9)).wait) s[who].write('default'); } })();
  await s.omniscient.write('>start ' + JSON.stringify(start) + '\n>player p1 ' + JSON.stringify(p1) + '\n>player p2 ' + JSON.stringify(p2));
  await Promise.race([done, new Promise(r => setTimeout(r, 60000))]);
  if (!turns) throw new Error('no battle turns');
  return turns;
}
(async () => {
  const turns = [await play('1,2,3,4'), await play(null)];
  console.log(JSON.stringify({ turns, files: [...new Set([...Object.keys(require.cache), ...opened])],
    global_paths: Module.globalPaths, node_path: process.env.NODE_PATH || null }));
  process.exit(0);
})().catch(e => { console.error(e && e.stack || String(e)); process.exit(3); });
"""
LOAD_REPORTS = {}         # launch key -> what the load check observed (for receipts)
_LOADED_CHECKED = set()   # launches whose snapshot passed the load check in this process (the snapshot is re-verified every launch)
# A simulator rejection of a recorded choice during exact replay: the archive did
# not record the choice that was finally played (census 003). Only this message.
SIMULATOR_REJECTION = frozenset({"[Unavailable choice] Can't switch: The active Pok\u00e9mon is trapped"})
SIMULATOR_REJECTION_CAUSE = 'archive_simulator_rejected_recorded_choice'
# Historically pinned inventories that contain archive games and predate the replay binding. They stay
# readable under their own pins (reading is not gated); none of them can be prepared again here.
HISTORICAL_UNBOUND_ARCHIVE_INVENTORIES = {
    'a4c9a36078118cdda82db2036b7a977b4f55188a3e2f97bdfcf122350675ac6a':
        'full declaration (003-live): 58,099 eligible Foul Play games, B-prime binding without replay_environment',
}


def _tree_files(dist):
    """Exactly gender_policy.compiledTree's file set: regular .js/.json files (symlinks are not
    followed or counted), sorted by path."""
    files = []
    def visit(directory):
        for entry in os.scandir(directory):
            if entry.is_dir(follow_symlinks=False): visit(entry.path)
            elif entry.is_file(follow_symlinks=False) and re.search(r'\.(js|json)$', entry.name): files.append(entry.path)
    visit(dist)
    return sorted(files)


def _tree_digest(dist, blobs=None):
    """gender_policy.compiledTree's digest, computed in Python (cross-checked against Node at launch)."""
    result = hashlib.sha256(); count = 0
    for path in _tree_files(dist):
        blob = blobs[path] if blobs is not None else Path(path).read_bytes()
        result.update(os.path.relpath(path, dist).replace(os.sep, '/').encode() + b'\0')
        result.update(hashlib.sha256(blob).digest()); count += 1
    return result.hexdigest(), count


def _dependency_files(root):
    """The bound simulator files outside dist: the root package.json and every file of each dependency package.
    A symlink anywhere in them, or a package that declares a dependency outside the set, refuses."""
    root = Path(root); files = [str(root/'package.json')]
    c.require((root/'package.json').is_file() and not (root/'package.json').is_symlink(), 'simulator package.json required')
    for package in REPLAY_DEPENDENCY_PACKAGES:
        base = root/'node_modules'/package
        c.require(base.is_dir() and not base.is_symlink(), 'replay dependency package missing')
        meta = json.loads((base/'package.json').read_bytes())
        c.require(set(meta.get('dependencies') or {}) <= set(REPLAY_DEPENDENCY_PACKAGES), 'replay dependency outside the bound set')
        for directory, dirs, names in os.walk(base):
            for name in dirs + names:
                path = os.path.join(directory, name)
                c.require(not os.path.islink(path), 'symlink in a replay dependency')
                if name in names: files.append(path)
    return sorted(files)


def _set_source_files(root):
    """Every file the set source's provenance hash reads that is not already in the measured tree."""
    from pokezero import randbat
    root = Path(root); tree = set(_tree_files(root/'dist'))
    primary = [root/rel for rel in REPLAY_SET_SOURCE_FILES]
    for path in primary: c.require(path.is_file(), 'replay set source file missing')
    files = sorted({str(p) for p in randbat._audit_source_paths(root, primary + [root/_SET_SOURCE_GENERATOR])} - tree)
    for path in files:
        rel = Path(os.path.relpath(path, root))
        c.require(not rel.parts[0] == '..' and not any(os.path.islink(root.joinpath(*rel.parts[:i + 1]))
                                                        for i in range(len(rel.parts))), 'symlink in the replay set source')
    return files


def _files_digest(root, files, blobs=None):
    result = hashlib.sha256()
    for path in files:
        blob = blobs[path] if blobs is not None else Path(path).read_bytes()
        result.update(os.path.relpath(path, root).replace(os.sep, '/').encode() + b'\0')
        result.update(hashlib.sha256(blob).digest())
    return result.hexdigest(), len(files)


def _dependency_digest(root, blobs=None):
    result = hashlib.sha256(); count = 0
    for path in _dependency_files(root):
        blob = blobs[path] if blobs is not None else Path(path).read_bytes()
        result.update(os.path.relpath(path, root).replace(os.sep, '/').encode() + b'\0')
        result.update(hashlib.sha256(blob).digest()); count += 1
    return result.hexdigest(), count


@dataclass(frozen=True)
class ReplayLaunch:
    """Frozen launch configuration: the private, read-only copy the bridge process runs from.
    The Popen arguments are built from this value only, never from the env's mutable config."""
    node: str
    bridge: str
    showdown_root: str
    identity: dict

    @property
    def argv(self):
        return [self.node, self.bridge, '--showdown-root', self.showdown_root]


_LAUNCHES = __import__('weakref').WeakKeyDictionary()   # env -> (binding, ReplayLaunch), set only by make_env
_PROCESSES = __import__('weakref').WeakKeyDictionary()  # env -> (ReplayLaunch, process), set only at launch


@dataclass(frozen=True)
class ReplayEnvironment:
    """The replay simulator: bridge files, Showdown tree and node, bound to the PROCESS that replays.

    ``bridge`` and ``showdown_root`` name the staging SOURCE only. ``make_env`` copies the six
    bridge files, the measured compiled tree and the bound dependency set (the root package.json
    and the ``REPLAY_DEPENDENCY_PACKAGES`` directories) once into a private, content-addressed,
    read-only directory (per pod: the process temporary directory, or
    ``POKEZERO_REPLAY_PRIVATE_ROOT``). That snapshot is the WHOLE simulator root the process runs
    from: nothing is linked, it holds exactly the bound files, no module folder may sit above it,
    and a load check shows the bound node reads nothing else for a seeded and an unseeded Gen 3
    battle. The env's Python side (Gen 3 set source, dex) is configured with the snapshot root too; its
    set-source files are a third bound set, and its loaded set source must equal the bound reconstruction
    source. Node launches on the snapshot from a frozen launch value; the env's own
    configuration is never re-read for the launch. Every launch and every after-replay check
    re-verify the snapshot and that the running process was launched on it. Paths are absolute real paths; there is no PATH lookup and a bare or
    relative node refuses. The identity joins the reconstruction resources, so it is in the
    declaration and every execution record and is rechecked per source like the tables.

    Limits (recorded, not enforced): the local-import check covers the bridge's ``./``
    imports only and is not a general JavaScript dependency verifier; a module that only a
    later replay (not the load check's two battles) would load is absent from the snapshot and
    fails that replay loudly rather than being bound; node is bound by its real path and
    version, not by a hash of its binary; a same-user process that deliberately re-permits and
    edits the private copy between two verifications is outside the threat model.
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
        """The full bound identity: the measured files plus the materialised set universe and dex digests."""
        files_identity = self.files_identity()
        return c.replay_environment(dict(files_identity, **_materialized(self, files_identity)))

    @c.entrance
    def files_identity(self):
        """The measured files only (bridge, tree, dependency set, set-source files, node version)."""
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
        dependencies, count = _dependency_digest(self.showdown_root)
        set_source, set_count = _files_digest(self.showdown_root, _set_source_files(self.showdown_root))
        return dict(bridge=files, showdown_compiled_tree_sha256=tree['sha256'],
                    showdown_compiled_files=tree['files'], dependency_set_sha256=dependencies,
                    dependency_files=count, python_set_source_sha256=set_source,
                    python_set_source_files=set_count, node_version=tree['node'])

    def _private_copy(self):
        """Copy the bridge, the measured tree and the bound dependency set once into a content-addressed,
        read-only directory: the WHOLE simulator root the replay process runs from; nothing is linked."""
        import shutil, stat, tempfile
        base = Path(os.environ.get('POKEZERO_REPLAY_PRIVATE_ROOT') or tempfile.gettempdir())/f'pokezero-v5-replay-{os.getuid()}'
        base.mkdir(mode=0o700, parents=True, exist_ok=True)
        info = base.lstat()
        c.require(stat.S_ISDIR(info.st_mode) and info.st_uid == os.getuid() and not info.st_mode & 0o077,
                  'private replay directory must be owned by this user and closed to others')
        for name in BRIDGE_MODULES: c.require((self.bridge.parent/name).is_file(), 'replay bridge module missing')
        c.require((self.showdown_root/'dist').is_dir(), 'compiled Showdown tree identity required')
        blobs = {name: c.read_bytes(self.bridge.parent/name, limit=1 << 24) for name in BRIDGE_MODULES}
        dist = self.showdown_root/'dist'
        tree_blobs = {path: Path(path).read_bytes() for path in _tree_files(dist)}
        dependency_blobs = {path: Path(path).read_bytes() for path in _dependency_files(self.showdown_root)}
        set_blobs = {path: Path(path).read_bytes() for path in _set_source_files(self.showdown_root)}
        tree_sha, count = _tree_digest(dist, tree_blobs)
        dependencies, dependency_count = _dependency_digest(self.showdown_root, dependency_blobs)
        set_source, set_count = _files_digest(self.showdown_root, sorted(set_blobs), set_blobs)
        bridge = {name: hashlib.sha256(blob).hexdigest() for name, blob in blobs.items()}
        expected = dict(bridge=bridge, tree=tree_sha, files=count, dependencies=dependencies, dependency_files=dependency_count,
                        set_source=set_source, set_source_files=set_count)
        final = base/c.sha(expected)
        if not final.exists():
            staging = Path(tempfile.mkdtemp(dir=base))
            (staging/'bridge').mkdir(); (staging/'showdown'/'dist').mkdir(parents=True)
            for name, blob in blobs.items(): (staging/'bridge'/name).write_bytes(blob)
            for source, blob in list(tree_blobs.items()) + list(dependency_blobs.items()) + list(set_blobs.items()):
                rel = os.path.relpath(source, self.showdown_root)
                target = staging/'showdown'/rel
                target.parent.mkdir(parents=True, exist_ok=True); target.write_bytes(blob)
            for root, dirs, names in os.walk(staging, topdown=False):
                for name in names: os.chmod(os.path.join(root, name), 0o444)
                for name in dirs: os.chmod(os.path.join(root, name), 0o555)
            os.chmod(staging, 0o555)
            try:
                os.rename(staging, final)
            except OSError:
                for root, dirs, names in os.walk(staging): os.chmod(root, 0o755)
                shutil.rmtree(staging)
        return final, expected

    @c.entrance
    def launch(self):
        """The frozen launch value: a verified private snapshot, its identity (Node cross-checked), and a
        load check showing Node reads nothing outside the bound files and has no other module folder."""
        root, expected = self._private_copy()
        root = Path(os.path.realpath(root))
        launch = ReplayLaunch(node=str(self.node), bridge=str(root/'bridge'/BRIDGE_MODULES[0]),
                              showdown_root=str(root/'showdown'), identity=None)
        c.require(_verify_copy(launch) == expected, 'private replay copy differs from its source')
        identity = ReplayEnvironment(launch.bridge, launch.showdown_root, self.node).files_identity()
        c.require(_copy_expectation(identity) == expected, 'node and python tree measurements differ')
        launch = ReplayLaunch(node=launch.node, bridge=launch.bridge, showdown_root=launch.showdown_root, identity=identity)
        _check_loaded(launch)
        return launch

    @c.entrance
    def make_env(self, config, **observation_options):
        """The only replay environment preparation accepts. The env's simulator launch is owned
        here: a private verified copy and a frozen launch value, not the env's configuration."""
        from . import v5_fp_archive_views as replay
        c.require(set(observation_options) <= {'category_vocab', 'read_timeout_seconds'},
                  'archive replay accepts no other observation option (roots and sources come from the binding)')
        c.require(type(config) is dict and type(config.get('showdown_root')) is str and type(config.get('node_binary')) is str
                  and Path(config['node_binary']).is_absolute()
                  and Path(os.path.realpath(config['showdown_root'])) == self.showdown_root
                  and Path(os.path.realpath(config['node_binary'])) == self.node,
                  'archive replay configuration names another simulator or a relative node')
        launch = self.launch()
        # The env's own Python-side reads (set source, dex) come from the bound snapshot, not staging.
        env = replay.make_env(dict(config, showdown_root=launch.showdown_root, node_binary=str(self.node),
                                   bridge=launch.bridge), **observation_options)
        env._start_bridge = lambda: _launch_process(env, launch)
        _LAUNCHES[env] = (self, launch)
        return env

    @c.entrance
    def require_env(self, env, expected):
        """Bind the live bridge process: launch it now (from the private copy) if none runs, then
        require it to be the process launched on this binding's verified copy."""
        entry = _LAUNCHES.get(env)
        c.require(entry is not None and entry[0] is self, 'replay environment was not created by its binding')
        c.require(entry[1].identity == _files_part(expected), 'private replay copy differs from its binding')
        process = env._process
        if process is None or process.poll() is not None:
            env.close(); env._start_bridge()
            process = env._process
        return self.require_process(env, expected, process)

    @c.entrance
    def require_process(self, env, expected, process):
        """The process that ran (or is running) the replay was launched on the private copy,
        which still verifies."""
        entry = _LAUNCHES.get(env); record = _PROCESSES.get(env)
        c.require(entry is not None and entry[0] is self and record is not None and record[0] is entry[1]
                  and process is not None and record[1] is process and env._process is process
                  and list(getattr(process, 'args', None) or ()) == entry[1].argv
                  and entry[1].identity == _files_part(expected),
                  'running replay process differs from its binding')
        c.require(_verify_copy(entry[1]) == _copy_expectation(entry[1].identity), 'private replay copy changed')
        c.require(process.poll() is None, 'replay bridge process is not running')
        _probe(env)
        return process


MATERIALIZED_KEYS = ('set_universe_sha256', 'dex_sha256')


def _files_part(expected):
    """The file part of a bound replay identity (the materialised digests are checked by the child's records)."""
    return {k: v for k, v in c.replay_environment(expected).items() if k not in MATERIALIZED_KEYS}


def _copy_expectation(identity):
    return dict(bridge=identity['bridge'], tree=identity['showdown_compiled_tree_sha256'], files=identity['showdown_compiled_files'],
                dependencies=identity['dependency_set_sha256'], dependency_files=identity['dependency_files'],
                set_source=identity['python_set_source_sha256'], set_source_files=identity['python_set_source_files'])


def _bound_files(launch):
    """Every file the snapshot may contain: the six bridge files, the measured tree and the dependency set."""
    root = Path(launch.showdown_root)
    return ({str(Path(launch.bridge).parent/name) for name in BRIDGE_MODULES} | set(_tree_files(root/'dist'))
            | set(_dependency_files(root)) | set(_set_source_files(root)))


def _verify_copy(launch):
    """The snapshot holds exactly the bound files (no extra file, no symlink) and they still verify."""
    snapshot = Path(launch.bridge).parent.parent; listed = set()
    for directory, dirs, names in os.walk(snapshot):
        for name in dirs + names:
            path = os.path.join(directory, name)
            c.require(not os.path.islink(path), 'symlink in the private replay snapshot')
            if name in names: listed.add(path)
    c.require(listed == _bound_files(launch), 'private replay snapshot holds unbound files')
    bridge = Path(launch.bridge).parent
    files = {name: hashlib.sha256(c.read_bytes(bridge/name, limit=1 << 24)).hexdigest() for name in BRIDGE_MODULES}
    tree, count = _tree_digest(Path(launch.showdown_root)/'dist')
    dependencies, dependency_count = _dependency_digest(launch.showdown_root)
    set_source, set_count = _files_digest(launch.showdown_root, _set_source_files(launch.showdown_root))
    return dict(bridge=files, tree=tree, files=count, dependencies=dependencies, dependency_files=dependency_count,
                set_source=set_source, set_source_files=set_count)


LOAD_CHECK_TIMEOUT_SECONDS = 300


def _check_loaded(launch):
    """Fail closed on anything outside the snapshot: no module folder above it or in Node's global folders,
    and every file the bound node opens or loads for a seeded and an unseeded Gen 3 battle (run on the
    snapshot, without the bridge files) is a bound snapshot file."""
    key = (launch.node, launch.showdown_root, c.sha(launch.identity))
    if key in _LOADED_CHECKED: return
    snapshot = Path(launch.bridge).parent.parent
    for parent in [snapshot, *snapshot.parents]:
        c.require(not os.path.lexists(parent/'node_modules'), 'a module folder above the replay snapshot')
    out = subprocess.run([launch.node, '-e', _LOADED, launch.showdown_root], capture_output=True, text=True,
                         timeout=LOAD_CHECK_TIMEOUT_SECONDS, cwd=str(snapshot), env=_bridge_environment(launch))
    c.require(out.returncode == 0, 'replay snapshot load check failed: ' + out.stderr[-400:])
    report = json.loads(out.stdout)
    c.require(report['node_path'] is None, 'NODE_PATH set for the replay')
    for folder in report['global_paths']:
        c.require(not os.path.lexists(folder), 'a global module folder exists for the replay node')
    bound = _bound_files(launch); root = os.path.realpath(launch.showdown_root); absent = []
    for path in report['files']:
        real = os.path.realpath(os.path.join(str(snapshot), path))
        inside = real == root or real.startswith(root + os.sep)
        if real in bound or inside and os.path.isdir(real): continue
        c.require(inside and not os.path.lexists(real), 'replay node loaded a file outside the bound snapshot: ' + path[-200:])
        absent.append(os.path.relpath(real, root))   # probed inside the root but absent from the snapshot: never read
    c.require(min(report['turns']) > 0, 'replay snapshot load check played no turns')
    LOAD_REPORTS[key] = dict(turns=report['turns'], files=len(report['files']), absent_probes=sorted(set(absent)),
                             outside_dist=sorted({os.path.relpath(os.path.realpath(os.path.join(str(snapshot), p)), root)
                                                  for p in report['files'] if os.path.realpath(os.path.join(str(snapshot), p)) in bound
                                                  and not os.path.realpath(os.path.join(str(snapshot), p)).startswith(os.path.join(root, 'dist') + os.sep)}))
    _LOADED_CHECKED.add(key)


def _bridge_environment(launch):
    return {'PATH': os.environ.get('PATH', ''), 'POKEZERO_SHOWDOWN_ROOT': launch.showdown_root}


def _launch_process(env, launch):
    """Launch the bridge from the frozen launch value only, after re-verifying the private copy."""
    c.require(_verify_copy(launch) == _copy_expectation(launch.identity), 'private replay copy changed')
    _PROCESSES.pop(env, None)
    _spawn_bridge(env, launch)
    c.require(list(getattr(env._process, 'args', None) or ()) == launch.argv, 'launched arguments differ from the binding')
    _probe(env)
    _PROCESSES[env] = (launch, env._process)


PROBE_TIMEOUT_SECONDS = 60.0


def _probe(env):
    """Functional check of the implementation actually loaded: the reviewed bridge knows the guarded
    trapped-switch command and rejects an unknown battle; a pre-guard bridge answers 'Unsupported
    command type'. It runs only with no battle in progress (at launch and after a replay); events
    read while waiting for the answer belong to no live battle and are discarded."""
    import time
    token = 'v5-replay-probe-' + os.urandom(8).hex()
    env._send_command(dict(type='attempt_maybe_trapped_switches', battleId=token, submissionId=0,
                           choices={'p1': 'switch 2'}))
    deadline = time.monotonic() + PROBE_TIMEOUT_SECONDS; message = None
    while message is None and time.monotonic() < deadline:
        event = env._read_event(timeout=max(0.0, deadline - time.monotonic()))
        if event is not None and event.get('type') == 'error' and event.get('errorOrigin') == 'command':
            message = event.get('message')
    c.require(message == f'No running battle for battleId {token}.',
              'replay bridge process failed the guarded-command probe')


def _spawn_bridge(env, launch):
    """LocalShowdownEnv._start_bridge with every argument from the frozen launch value."""
    import queue, threading
    from pokezero import local_showdown as ls
    env._process = subprocess.Popen(launch.argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        text=True, bufsize=1, env=_bridge_environment(launch))
    c.require(env._process.stdout is not None, 'bridge stdout was not created')
    env._stdout_queue = queue.Queue()
    env._stdout_thread = threading.Thread(target=ls._drain_stdout, args=(env._process.stdout, env._stdout_queue), daemon=True)
    env._stdout_thread.start()
    env._stderr_thread = threading.Thread(target=ls._drain_stderr, args=(env._process.stderr, env._stderr_lines), daemon=True)
    env._stderr_thread.start()


# ---------------------------------------------------------------- B6: the isolated replay child
_CHILD_STATE = {}          # set only inside the replay child (v5_reply_replay_child)
_MATERIALIZED_CACHE = {}   # parent: files identity -> materialised digests measured by a fresh child
BATCH_GAMES = 256
CHILD_SETUP_SECONDS = 1800
CHILD_SECONDS_PER_GAME = 600
CHILD_ENVIRONMENT_KEYS = ('CUDA_VISIBLE_DEVICES', 'HOME', 'JAX_PLATFORMS', 'LANG', 'MKL_NUM_THREADS',
                          'OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'PATH')
CHILD_ENTRY = Path(__file__).with_name('v5_reply_replay_child.py')


@dataclass(frozen=True)
class ReplayStaging:
    """The one staging location the archive entrance accepts: copy sources only, each checked by content."""
    bridge: Path
    showdown_root: Path
    node: Path
    checkpoint: Path
    vocabulary: Path

    @c.entrance
    def __post_init__(self):
        for name in ('bridge', 'showdown_root', 'node', 'checkpoint', 'vocabulary'):
            value = getattr(self, name)
            c.require(isinstance(value, (str, Path)) and Path(value).is_absolute(), 'absolute staging paths required')
            object.__setattr__(self, name, Path(os.path.realpath(value)))

    def environment(self):
        return ReplayEnvironment(self.bridge, self.showdown_root, self.node)


def _file_sha256(path):
    result = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''): result.update(block)
    return result.hexdigest()


def child_environment(home, node):
    """The child's complete environment: an explicit allow-list, nothing inherited."""
    value = dict(CUDA_VISIBLE_DEVICES='', HOME=str(home), JAX_PLATFORMS='cpu', LANG='C.UTF-8', MKL_NUM_THREADS='1',
                 OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', PATH=f'{Path(node).parent}:/usr/bin:/bin')
    c.require(tuple(sorted(value)) == CHILD_ENVIRONMENT_KEYS, 'child environment allow-list differs')
    return value


class ChildCrash(RuntimeError):
    """The child exited without a well-formed END record (retried once with a fresh child)."""


def _run_child(environment, *, mode, spec, timeout):
    """Start one fresh child (fixed argv, cwd in the snapshot, allow-listed environment, fresh HOME) and
    return (START, END, out directory). A timeout or a non-crash failure is operational."""
    import tempfile
    snapshot, _ = environment._private_copy()
    work = Path(tempfile.mkdtemp(prefix='v5-replay-child-')); _own(work)
    home = work/'home'; home.mkdir(); out = work/'out'; out.mkdir()
    python = os.path.abspath(sys.executable)
    full = dict(spec, mode=mode, out=str(out), cwd=os.path.realpath(snapshot), python=python,
                python_realpath=os.path.realpath(python), environment=child_environment(home, environment.node),
                bridge=str(environment.bridge), showdown_root=str(environment.showdown_root), node=str(environment.node),
                source_root=str(Path(__file__).resolve().parent.parent))
    try:
        (work/'spec.json').write_bytes(c.canonical(full))
        argv = [python, '-I', str(CHILD_ENTRY), str(work/'spec.json')]
        try:
            done = subprocess.run(argv, cwd=full['cwd'], env=full['environment'], capture_output=True, text=True, timeout=timeout)
        except subprocess.TimeoutExpired as error:
            raise RuntimeError('replay child timed out') from error
        if (out/'ERROR.json').exists():   # the child failed and said why: operational, never retried
            failure = c.document(c.read_bytes(out/'ERROR.json', limit=1 << 16))
            raise RuntimeError(f"replay child failed: {failure.get('type')}: {failure.get('message')}")
        try:
            start = c.document(c.read_bytes(out/'START.json', limit=c.MAX_INVENTORY), max_bytes=c.MAX_INVENTORY)
            end = c.document(c.read_bytes(out/'END.json', limit=c.MAX_INVENTORY), max_bytes=c.MAX_INVENTORY)
        except (OSError, c.DatasetError) as error:
            raise ChildCrash(f'replay child ended without well-formed START/END (exit {done.returncode}): '
                             + (done.stderr or '')[-600:]) from error
        c.require(done.returncode == 0, 'replay child failed after writing its records')
        _require_child_record(start, full); _require_child_record(end, full)
        c.require({k: v for k, v in start.items() if k not in ('games', 'seconds', 'results')}
                  == {k: v for k, v in end.items() if k not in ('games', 'seconds', 'results')},
                  'replay child START and END records differ')
    except BaseException:
        _remove_work(out)
        raise
    return start, end, out


SCRATCH_PREFIXES = ('v5-replay-child-', 'v5-replay-dataset-')
SCRATCH_GRACE_SECONDS = 600


def _own(scratch):
    (Path(scratch)/'owner.pid').write_text(str(os.getpid()))


def _clear_stale_scratch():
    """Cleanup after a batch is best-effort: an abruptly killed parent leaves its scratch behind. At its start the
    entrance removes scratch whose owning process is gone (or, with no owner record, older than the grace period);
    scratch of a live owner, such as a concurrent worker on the same pod, is never touched."""
    import shutil, tempfile, time
    removed = []
    for path in Path(tempfile.gettempdir()).iterdir():
        if not path.name.startswith(SCRATCH_PREFIXES) or path.is_symlink() or not path.is_dir(): continue
        try:
            owner = int((path/'owner.pid').read_text())
        except (OSError, ValueError):
            owner = None
        if owner is not None:
            try: os.kill(owner, 0); continue   # alive (or not ours to signal): keep
            except ProcessLookupError: pass
            except PermissionError: continue
        elif time.time() - path.stat().st_mtime < SCRATCH_GRACE_SECONDS:
            continue
        shutil.rmtree(path, ignore_errors=True); removed.append(path.name)
    return removed


def _remove_work(out):
    """Remove a child's whole temporary directory (spec, fresh HOME, uncompressed per-game arrays)."""
    import shutil
    work = Path(out).parent
    c.require(work.name.startswith('v5-replay-child-'), 'not a replay child work directory')
    shutil.rmtree(work, ignore_errors=True)


def _require_child_record(record, spec):
    c.require(type(record) is dict and record.get('python') == spec['python']
              and record.get('python_realpath') == spec['python_realpath']
              and record.get('python_version') == sys.version and record.get('node') == spec['node']
              and record.get('environment') == list(CHILD_ENVIRONMENT_KEYS), 'replay child interpreter, node or environment differs')


def _materialized(environment, files_identity):
    """The materialised set universe and dex digests, measured by a fresh child from the bound files; never
    taken from whatever this process loaded. Inside the child they come from what the child itself loaded."""
    if 'materialized' in _CHILD_STATE: return dict(_CHILD_STATE['materialized'])
    c.require(not _CHILD_STATE.get('active'), 'the replay child never starts another child')
    key = (c.sha(files_identity), str(environment.bridge), str(environment.showdown_root), str(environment.node))
    if key not in _MATERIALIZED_CACHE:
        start, _, out = _run_child(environment, mode='measure', spec=dict(source_archive=None, source_archive_sha256=None),
                                   timeout=CHILD_SETUP_SECONDS)
        _remove_work(out)
        measured = start['replay_environment']
        c.require({k: v for k, v in measured.items() if k not in MATERIALIZED_KEYS} == files_identity,
                  'replay files changed while measuring the materialised set universe and dex')
        _MATERIALIZED_CACHE[key] = dict(set_universe_sha256=measured['set_universe_sha256'], dex_sha256=measured['dex_sha256'])
    return dict(_MATERIALIZED_CACHE[key])


def _archive_content(source, game):
    c.require(source['game_id'] == game['native_id'] and source['cluster_index'] == game['source_index']
        and source['split'] == game['role'] and [source['battle_seed'], source['fp_seed']] == game['seed']
        and source['journal_file_sha256'] == game['source_sha256']
        and source.get('trajectory_sha256') == game['trajectory_sha256'], 'archive content, trajectory or seed differs')


@c.entrance
def prepare_archive_batch(directory, *, dataset, ordinals, source_raws, staging, session, **refused):
    """The only entrance for archive sources. It accepts the declaration, the source rows and ONE staging location
    (copy sources only); no env, observation option or root. Already-committed ordinals are re-verified from disk
    (recover_manifest) and skipped; the rest replay in fresh children of at most BATCH_GAMES games. A batch commits
    only after its START and END records equal the binding; then each game is committed through save_prepared.
    A crash (no well-formed END) is retried once with a fresh child; anything else stops the run.

    Archive rows are sealed and published ONLY here, from this call's verified child results (_seal). The views'
    replay_bundle and verify_replay_bundle remain diagnostic primitives: called in any other process they return
    rows, but those rows cannot be sealed, saved as prepared or published. Each Foul Play record carries the
    child's request annotation (data.FP_ANNOTATION_CODES), sealed in its execution record; `inconsistent` rows
    (Struggle beside another usable move) are counted per game in `outcomes`, never refused. Each child's
    temporary directory (fresh HOME, spec, uncompressed arrays) and the staged declaration are removed once
    the batch is consumed, committed or refused. That cleanup is best-effort on abrupt parent death; each call
    first clears scratch whose owning process is gone (_clear_stale_scratch).

    Each game's result (ordinal, game identity, row ids, arrays and annotation) is bound by one digest in the
    child's END record; the parent recomputes it from what it received, checks the annotation's meaning against
    the rows (data.check_fp_annotation) and the child's inconsistent count, and seals only that digest."""
    c.require(not refused, 'archive preparation accepts no environment, option or root: ' + ', '.join(sorted(refused)))
    _clear_stale_scratch()
    c.require(type(staging) is ReplayStaging and type(session) is SourceSession, 'staging location and source session required')
    declared = dataset._declared; binding = declared['binding']
    c.require(declared['purpose'] == 'prepared', 'preparation requires a prepared dataset declaration')
    c.require(binding['calculator'] is None and binding['preparation'] is None, 'archive preparation is calculator-off')
    if 'replay_environment' not in binding['resources']:
        c.require(dataset.sha256 not in HISTORICAL_UNBOUND_ARCHIVE_INVENTORIES,
                  'historically pinned unbound archive inventory is readable, not re-preparable')
        c.require(False, 'an inventory containing archive games requires a declaration that binds its replay environment (declare)')
    c.require(binding['source_archive_sha256'] == session.verify(), 'worker source archive differs from the binding')
    c.require(type(ordinals) is list and type(source_raws) is list and len(ordinals) == len(source_raws)
              and len(set(ordinals)) == len(ordinals), 'distinct ordinals with their source rows required')
    games = []
    for ordinal, raw in zip(ordinals, source_raws):
        game = declared['games'][c.integer(ordinal, high=len(declared['games'])-1)]
        c.require(game['origin'] == 'fp' and game['imputations'] == 1, 'archive games with one exact reconstruction only')
        c.require(type(raw) is bytes and hashlib.sha256(raw).hexdigest() == game['input_sha256'],
                  'consumed source metadata differs from declaration')
        _archive_content(c.document(raw, max_string=16*1024*1024), game)
        games.append((ordinal, game, raw))
    committed = {r['ordinal'] for r in data.recover_manifest(directory, dataset=dataset)}   # re-verified from disk
    records = []; token = object(); _VERIFIED_RESULTS[token] = {}
    try:
        return _archive_batches(directory, dataset=dataset, games=games, committed=committed, records=records,
                                staging=staging, session=session, token=token)
    finally:
        _VERIFIED_RESULTS.pop(token, None)


def _archive_batches(directory, *, dataset, games, committed, records, staging, session, token):
    declared = dataset._declared; binding = declared['binding']; verified = _VERIFIED_RESULTS[token]
    for ordinal, game, raw in games:
        if ordinal in committed or game['role'] not in ('excluded', 'retired', 'unused'): continue
        arrays, keep = data.columns([], dataset=dataset, ordinal=ordinal)
        ledger = dict(decision_attempted=0, decision_encoded=0, decision_discarded=0,
                      decision_count_known=False, **{'censor:role_not_materialized': 0})
        verified[ordinal] = result_digest(ordinal, game['game_id'], arrays, annotation_columns([]))   # entrance's own record
        records.append(_commit(directory, dataset=dataset, ordinal=ordinal, arrays=arrays, keep=keep, ledger=ledger,
                               status='excluded', encoded=0, inputs_sha256=data.array_digest(arrays), verified=token,
                               annotation=_annotation(annotation_columns([]), arrays)))
    pending = [(o, g, r) for o, g, r in games if o not in committed and g['role'] not in ('excluded', 'retired', 'unused')]
    outcomes = []; starts = []
    environment = staging.environment()
    raw_path = None
    try:
        _replay_batches(directory, dataset=dataset, pending=pending, records=records, staging=staging, session=session,
                        environment=environment, token=token, verified=verified, binding=binding, outcomes=outcomes,
                        starts=starts, state=(state := dict(retries=0, raw_path=None)))
    finally:
        if state['raw_path'] is not None:
            import shutil
            shutil.rmtree(state['raw_path'].parent, ignore_errors=True)
    return dict(records=records, retries=state['retries'], skipped=sorted(committed & {o for o, _, _ in games}),
                outcomes=outcomes, start_records=starts)


def _replay_batches(directory, *, dataset, pending, records, staging, session, environment, token, verified, binding,
                    outcomes, starts, state):
    for first in range(0, len(pending), BATCH_GAMES):
        batch = pending[first:first + BATCH_GAMES]
        spec = dict(source_archive=str(session.archive), source_archive_sha256=session.sha256,
                    dataset_sha256=dataset.sha256, binding=dataset.expected_binding, checkpoint=str(staging.checkpoint),
                    vocabulary=str(staging.vocabulary), games=[dict(ordinal=o, source_raw=r.decode()) for o, _, r in batch])
        if state['raw_path'] is None:
            import tempfile
            scratch = Path(tempfile.mkdtemp(prefix='v5-replay-dataset-')); _own(scratch)
            state['raw_path'] = scratch/'dataset.json'
            state['raw_path'].write_bytes(dataset.raw)
        spec['dataset'] = str(state['raw_path'])
        timeout = CHILD_SETUP_SECONDS + CHILD_SECONDS_PER_GAME * len(batch)
        try:
            start, end, out = _run_child(environment, mode='batch', spec=spec, timeout=timeout)
        except ChildCrash:
            state['retries'] += 1
            start, end, out = _run_child(environment, mode='batch', spec=spec, timeout=timeout)
        try:
            _consume_batch(directory, dataset=dataset, batch=batch, records=records, start=start, end=end, out=out,
                           token=token, verified=verified, binding=binding, outcomes=outcomes, starts=starts)
        finally:
            _remove_work(out)   # the batch is consumed (committed or refused): its uncompressed arrays go


def _consume_batch(directory, *, dataset, batch, records, start, end, out, token, verified, binding, outcomes, starts):
    if True:
        c.require(start['binding'] == binding and start['replay_environment'] == binding['resources']['replay_environment']
                  and start['source_archive_sha256'] == binding['source_archive_sha256'],
                  'replay child loaded something other than the binding')
        c.require(end.get('games') == [o for o, _, _ in batch], 'replay child END record names other games')
        bound = end.get('results')
        c.require(type(bound) is list and [r.get('ordinal') for r in bound] == [o for o, _, _ in batch],
                  'replay child END record does not bind its game results')
        results = []
        for ordinal, game, raw in batch:   # every result verified before ANY game of the batch is committed
            result = c.document(c.read_bytes(out/'games'/f'{ordinal:08d}.json', limit=c.MAX_DOCUMENT))
            blob = c.read_bytes(out/'games'/f'{ordinal:08d}.npz', limit=c.MAX_ARRAY_BYTES)
            c.require(result['ordinal'] == ordinal and result['status'] in ('accepted', 'refused')
                      and hashlib.sha256(blob).hexdigest() == result['npz_sha256'], 'replay child game result differs')
            c.integer(result.get('guarded_commands'), high=100000); c.integer(result.get('inconsistent'), high=c.MAX_ROWS)
            c.require(result['status'] == 'accepted' and result['refusal'] is None
                      or result['status'] == 'refused' and type(result['refusal']) is dict
                      and result['refusal'].get('type') in ('archive_reader', 'simulator_rejection', 'view'),
                      'untyped replay child outcome')
            arrays = data.read_arrays(blob); keep = arrays.pop('__keep__')
            columns = result.get('annotation')
            c.require(next(r['result_sha256'] for r in bound if r['ordinal'] == ordinal)
                      == result_digest(ordinal, game['game_id'], arrays, columns),
                      "replay child result differs from the digest its END record binds")
            data.check_fp_annotation(_annotation(columns, arrays), arrays)
            c.require(result['inconsistent'] == columns['availability'].count('i'),
                      "replay child inconsistent count differs from its annotation")
            results.append((ordinal, result, arrays, keep))
        starts.append(c.sha(start))
        outcomes += [dict(ordinal=o, status=r['status'], refusal=r['refusal'], guarded_commands=r['guarded_commands'],
                          inconsistent=r['inconsistent']) for o, r, _, _ in results]
        for ordinal, result, arrays, keep in results:   # exactly what the verified child returned and its END bound
            verified[ordinal] = result_digest(ordinal, dataset._declared['games'][ordinal]['game_id'], arrays,
                                              result['annotation'])
        for ordinal, result, arrays, keep in results:
            records.append(_commit(directory, dataset=dataset, ordinal=ordinal, arrays=arrays, keep=keep,
                                   ledger=result['ledger'], status=result['status'], encoded=result['encoded'],
                                   inputs_sha256=data.array_digest(arrays), verified=token,
                                   annotation=_annotation(result['annotation'], arrays)))


def replay_archive_game(environment, *, source, game, factory, vocab, expected, set_source):
    """One archive game's exact replay, run only inside the replay child. Returns (rows, ledger, status, refusal,
    guarded_commands): refusal is a typed record, and the exact trapped-switch rejection is classified only here.
    guarded_commands is MEASURED: every guarded trapped-switch command this game's replay sent to the bridge
    (the launch and after-replay probes, with their dummy battle ids, are outside the count)."""
    from . import fp_journal_archive as archive, v5_fp_archive_views as replay
    c.require(_in_replay_child(), 'archive replay for preparation runs only inside the replay child the entrance started')
    refusal = None; guarded = []; requests = []
    try:
        try:
            bundle = archive.load_replay_bundle(source)
        except archive.ArchiveError as error:
            if error.code == 'io_error': raise OSError('archive source is operationally unavailable') from error
            refusal = dict(type='archive_reader', code=error.code)
            counted = views.ViewError('archive_' + error.code)
            views.reject_game(counted, {}, attempted=c.integer(source['decision_count'], high=100000), count_known=True)
            raise counted from error
        c.eligible_representation(bundle)
        c.require(c.trajectory(bundle) == game['trajectory_sha256'], 'consumed archive trajectory differs')
        env = environment.make_env(dict(bundle['base_config']), category_vocab=vocab, read_timeout_seconds=120)
        try:
            process = environment.require_env(env, expected)
            c.require(_env_set_source_object(env) is set_source, "the env's set source is not the measured one")
            def counting(payload, _send=env._send_command):
                if type(payload) is dict and payload.get('type') == GUARDED_COMMAND: guarded.append(payload.get('submissionId'))
                return _send(payload)
            env._send_command = counting
            try:
                rows = replay.replay_bundle(env, bundle, _CapturingFactory(factory, requests))
            except Exception as error:
                del env._send_command
                environment.require_process(env, expected, process)   # no restart onto another simulator
                if not simulator_rejection(error): raise
                refusal = dict(type='simulator_rejection', cause=SIMULATOR_REJECTION_CAUSE)
                counted = views.ViewError(SIMULATOR_REJECTION_CAUSE)
                views.reject_game(counted, {}, attempted=len(bundle['opponent_moves']), count_known=True)
                raise counted from error
            del env._send_command
            environment.require_process(env, expected, process)
            c.require(_env_set_source_object(env) is set_source, "the env's set source is not the measured one")
        finally:
            env.close()
        c.require(len(requests) == len(rows), 'one consumed request per encoded Foul Play decision row required')
        codes = [request_annotation(request, row['label']) for request, row in zip(requests, rows)]
        return rows, rows.admission, 'accepted', None, len(guarded), codes
    except views.ViewError as error:
        c.require(type(error.admission) is dict, 'refused view lacks admission accounting')
        return [], error.admission, 'refused', refusal or dict(type='view', cause=str(error.cause)), len(guarded), []


class _CapturingFactory:
    """The factory as replay_bundle sees it, recording (a copy of) each request the replay passes to the encoder for a
    Foul Play decision row, in row order. Observations and rows are untouched."""
    def __init__(self, factory, requests): self._factory, self._requests = factory, requests

    def session(self, seat, identity):
        session = self._factory.session(seat, identity); encode = session.encode; requests = self._requests
        def capturing(lines, request):
            requests.append(json.loads(json.dumps(request)))
            return encode(lines, request)
        session.encode = capturing
        return session

    def __getattr__(self, name): return getattr(self._factory, name)


def request_annotation(request, action):
    """One Foul Play decision row's annotation codes (data.FP_ANNOTATION_CODES order), from its request only:
    availability (o ordinary, s Struggle-only, i Struggle beside another usable move: counted, never a refusal;
    a forced switch is ordinary), chosen_kind (w switch, s Struggle lane, m move), the disabled and zero-PP move
    lanes as 4-bit hex masks, whether any lane omits pp, and the active side's trapped and maybeTrapped flags."""
    c.require(type(request) is dict and type(action) is int and 0 <= action < 9, 'typed request and action required')
    active = request.get('active') or []
    side = {} if any(request.get('forceSwitch') or ()) or not active else active[0]
    moves = list(side.get('moves') or ())[:4]
    usable = [m.get('id') for m in moves if not m.get('disabled')]
    availability = 's' if usable == ['struggle'] else 'i' if 'struggle' in usable else 'o'
    chosen = 'w' if action >= 4 else 's' if action < len(moves) and moves[action].get('id') == 'struggle' else 'm'
    disabled = sum(1 << i for i, m in enumerate(moves) if m.get('disabled'))
    pp_zero = sum(1 << i for i, m in enumerate(moves) if 'pp' in m and m['pp'] == 0)
    omitted = any('pp' not in m for m in moves)
    return (availability + chosen + format(disabled, 'x') + format(pp_zero, 'x') + str(int(omitted))
            + str(int(bool(side.get('trapped')))) + str(int(bool(side.get('maybeTrapped')))))


def annotation_columns(codes):
    """Per-row codes -> the closed annotation's columns (one character per row each)."""
    return {name: ''.join(code[i] for code in codes) for i, name in enumerate(data.FP_ANNOTATION_CODES)}


def _in_replay_child():
    """This process is the isolated child: started as `python -I <CHILD_ENTRY> <spec>` and marked active by it.
    (A parent may still call the views' replay_bundle / verify_replay_bundle as diagnostic primitives; their rows
    cannot be sealed: see _seal.)"""
    return (_CHILD_STATE.get('active') is True and bool(sys.flags.isolated) and len(sys.argv) == 2
            and os.path.realpath(sys.argv[0]) == os.path.realpath(CHILD_ENTRY))


GUARDED_COMMAND = 'attempt_maybe_trapped_switches'


def _env_set_source_object(env):
    return getattr(env, '_belief_set_source', None)


def _annotation(columns, arrays):
    """The sealed annotation: the child's columns joined to the committed rows by their stable row ids."""
    c.require(type(columns) is dict and set(columns) == set(data.FP_ANNOTATION_CODES), 'Foul Play request annotation required')
    return dict(schema=data.FP_ANNOTATION_SCHEMA,
                row_ids_sha256=hashlib.sha256(np.ascontiguousarray(arrays['row_id']).tobytes()).hexdigest(), **columns)


def _commit(directory, *, dataset, ordinal, arrays, keep, ledger, status, encoded, inputs_sha256, verified=None,
            annotation=None):
    """Seal and commit one source from its (verified) arrays and admission ledger. A Foul Play record of a
    replay-bound inventory carries its request annotation in the execution record (data.fp_annotated)."""
    declared = dataset._declared; game = declared['games'][ordinal]; binding = declared['binding']
    _, partial = c.rows(arrays, dataset=declared, source_ordinals=[ordinal], role=game['role'])
    stats = dict(attempted=ledger['decision_attempted'], encoded=encoded,
        discarded=ledger['decision_discarded'], filtered=encoded-int(keep.sum()),
        fitting=len(arrays['label']), full=int((~partial).sum()), partial=int(partial.sum()),
        count_known=ledger['decision_count_known'],
        causes={k[7:]: v for k, v in ledger.items() if k.startswith('censor:') and not k.endswith((':p1', ':p2'))})
    execution = dict(schema='pokezero.reply.prepared-source.v1',
        source_archive_sha256=binding['source_archive_sha256'], resources_sha256=c.sha(binding['resources']),
        target=binding['preparation'], inputs_sha256=inputs_sha256, outputs_sha256=data.array_digest(arrays))
    if data.fp_annotated(declared, game):
        execution['annotations'] = annotation
    else:
        c.require(annotation is None, 'only Foul Play records of a replay-bound inventory carry the request annotation')
    prepared = _seal(arrays, dataset=dataset, ordinal=ordinal, census=stats, status=status, execution=execution,
                     verified=verified)
    return data.save_prepared(directory, prepared, dataset=dataset)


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


# token -> {ordinal: result digest} for one prepare_archive_batch call: the digest of exactly what its verified child
# returned for that game (ordinal, game identity, row ids, arrays and annotation; see result_digest), or of the
# entrance's own empty accounting record, and only while that call runs.
_VERIFIED_RESULTS = {}
RESULT_SCHEMA = 'pokezero.reply.fp-child-result.v1'


def result_digest(ordinal, game_id, arrays, columns):
    """One game's child result: bound by the child in its END record, recomputed by the parent from what it received,
    and required again at sealing. `columns` are the annotation's code columns (None only for an unbound record)."""
    return c.sha(dict(schema=RESULT_SCHEMA, ordinal=ordinal, game_id=game_id,
                      row_ids_sha256=hashlib.sha256(np.ascontiguousarray(arrays['row_id']).tobytes()).hexdigest(),
                      arrays_sha256=data.array_digest(arrays), annotation=columns))


def _columns(execution):
    annotation = execution.get('annotations') if type(execution) is dict else None
    return None if annotation is None else {k: annotation[k] for k in data.FP_ANNOTATION_CODES}


def _seal(arrays, *, dataset, ordinal, census, status, execution, verified=None):
    """The only constructor of PreparedSource. Archive (Foul Play) arrays are sealed only when the running
    prepare_archive_batch verified exactly these arrays from its own child: rows from replay_bundle or
    verify_replay_bundle in any other process (diagnostic primitives) cannot be sealed, saved or published."""
    game = dataset._declared['games'][ordinal]
    if game['origin'] != 'human':
        c.require(verified is not None and _VERIFIED_RESULTS.get(verified, {}).get(ordinal)
                  == result_digest(ordinal, game['game_id'], arrays, _columns(execution)),
                  "archive rows are sealed only from the entrance's verified child result")
        if data.fp_annotated(dataset._declared, game):
            data.check_fp_annotation(execution['annotations'], arrays)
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
    # Archive sources are prepared only through prepare_archive_batch (an isolated child); ``environment`` is
    # accepted here only for the per-source binding identity, and no caller env is accepted at all.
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
    # Before any counted archive error: an inventory containing archive games prepares nothing (human
    # sources included, so it can never publish a complete manifest) unless it binds the replay environment.
    if 'replay_environment' not in binding['resources'] and any(g['origin'] == 'fp' for g in declared['games']):
        c.require(dataset.sha256 not in HISTORICAL_UNBOUND_ARCHIVE_INVENTORIES,
                  'historically pinned unbound archive inventory is readable, not re-preparable')
        c.require(False, 'an inventory containing archive games requires a declaration that binds its replay environment (declare)')
    c.require(env is None and game['origin'] == 'human', 'archive sources are prepared only through prepare_archive_batch')
    if game['origin'] == 'human':
        c.require(source['id'] == game['native_id'] and source['index'] == game['source_index']
            and type(source['log']) is str
            and hashlib.sha256(source['log'].encode()).hexdigest() == game['source_sha256']
            and c.human_content(source['log']) == game['canonical_sha256'],
            'human replay content or identity differs')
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
    # Recheck resources after reconstruction as well as before it. Resource caches
    # are external mutable objects; their declared names alone are not identities.
    c.binding(view_binding(factory, tables=tables, session=session,
        calculator=binding['calculator'], preparation=binding['preparation'], replay=environment), expected=binding)
    return _commit(directory, dataset=dataset, ordinal=ordinal, arrays=arrays, keep=keep, ledger=ledger,
                   status=status, encoded=len(rows), inputs_sha256=inputs_sha256)
