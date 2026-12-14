"""Runtime identity of a reader, from the LIVE process (standard library only).

- `imported_modules()`: every module the process has actually imported (sys.modules) that has a file origin, with its
  origin and the sha256 of that file's bytes. Origins are relative: 'repo:<path under the source tree>',
  'stdlib:<path>', 'site:<path under site-packages>', else 'other:<file name>', so no host path is recorded.
- `callable_origins(named)`: for each named callable (module, dotted qualname), its module, defining file (relative
  as above), first line and the sha256 of its source text.
- `identity(callables)`: both, plus `modules_sha256` (json_digest of the module list) and `callables_sha256`.

A reader records `identity(...)` at the end of a run (after every import its streams made), so the record is the
import record of a real run, not a list of modules expected to matter.
"""
import hashlib
import importlib
import inspect
import os
import sys
import sysconfig

from .a2_digest import json_digest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# P: the production Python owner encoder's callables (pokezero.live_protocol_actor.PythonBackend over
# pokezero.local_showdown.LocalShowdownEnv, the incremental pokezero.showdown parser and pokezero.belief).
P_CALLABLES = (
    ('gpu_engine.a2_python_view', 'PythonOwner'),
    ('pokezero.live_protocol_actor', 'PythonBackend.__init__'),
    ('pokezero.live_protocol_actor', 'PythonBackend.ingest'),
    ('pokezero.live_protocol_actor', 'PythonBackend.encode'),
    ('pokezero.live_protocol_actor', 'PythonBackend._packet'),
    ('pokezero.local_showdown', 'LocalShowdownEnv.__init__'),
    ('pokezero.local_showdown', 'LocalShowdownEnv._apply_event'),
    ('pokezero.local_showdown', 'LocalShowdownEnv._sync_incremental_state'),
    ('pokezero.local_showdown', 'LocalShowdownEnv.observe'),
    ('pokezero.showdown', '_ReplayParser'),
    ('pokezero.belief', 'PublicBattleBeliefEngine'),
    ('pokezero.dex', 'load_showdown_dex_cached'),
)


def _prefixes():
    out = [('repo', REPO_ROOT)]
    paths = sysconfig.get_paths()
    for key, label in (('purelib', 'site'), ('platlib', 'site'), ('stdlib', 'stdlib'), ('platstdlib', 'stdlib')):
        if paths.get(key):
            out.append((label, os.path.abspath(paths[key])))
    # longest prefix first, so site-packages inside a venv under the stdlib prefix is matched as site
    return sorted(set(out), key=lambda item: -len(item[1]))


def relative_origin(path, prefixes=None):
    path = os.path.abspath(path)
    for label, prefix in prefixes or _prefixes():
        if path == prefix or path.startswith(prefix + os.sep):
            return f'{label}:{os.path.relpath(path, prefix)}'
    return f'other:{os.path.basename(path)}'


def _file_sha(path, cache):
    if path not in cache:
        try:
            with open(path, 'rb') as stream:
                cache[path] = hashlib.sha256(stream.read()).hexdigest()
        except OSError:
            cache[path] = None
    return cache[path]


def imported_modules():
    """[{module, origin, sha256}] for every imported module with a file, sorted by module name."""
    prefixes, cache, out = _prefixes(), {}, []
    for name, module in sorted(list(sys.modules.items()), key=lambda kv: kv[0]):
        path = getattr(module, '__file__', None)
        if not path or not isinstance(path, str):
            continue
        out.append(dict(module=name, origin=relative_origin(path, prefixes), sha256=_file_sha(path, cache)))
    return out


def _resolve(module, qualname):
    obj = importlib.import_module(module)
    for part in qualname.split('.'):
        obj = getattr(obj, part)
    return obj


def callable_origins(named):
    """{module:qualname: {module, file, line, source_sha256} | {error}} for (module, qualname) pairs."""
    prefixes, out = _prefixes(), {}
    for module, qualname in named:
        key = f'{module}:{qualname}'
        try:
            obj = inspect.unwrap(_resolve(module, qualname))
            source, line = inspect.getsourcelines(obj)
            out[key] = dict(module=getattr(obj, '__module__', module),
                            file=relative_origin(inspect.getsourcefile(obj), prefixes), line=line,
                            source_sha256=hashlib.sha256(''.join(source).encode()).hexdigest())
        except Exception as error:
            out[key] = dict(error=f'{type(error).__name__}: {error}'[:300])
    return out


def identity(callables=P_CALLABLES):
    modules = imported_modules()
    origins = callable_origins(callables)
    return dict(schema='pokezero.a2.runtime_identity.v1', python=sys.version.split()[0], modules=modules,
                modules_sha256=json_digest(modules), module_count=len(modules), callables=origins,
                callables_sha256=json_digest(origins))
