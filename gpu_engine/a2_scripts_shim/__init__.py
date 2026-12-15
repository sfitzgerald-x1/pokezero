"""DEVELOPMENT-ONLY: the gate bridge's scripts in launcher pods, whose source archive carries only
src/gpu_engine/schemas/tests (gpu_engine/fidelity_bridge.mjs imports ../scripts/battle_bridge.mjs and its siblings).

The launch owner's staging pattern:
  * the tracked scripts/battle_bridge*.mjs are staged, hashed, under a staging folder on the job's shared volume;
  * restore(src, staged) copies them into the pod's source tree before anything spawns the bridge, checking every
    sha256 against MANIFEST.json (the tracked files' digests; tests keep it equal to scripts/);
  * check(src) is the start-up check: every module fidelity_bridge.mjs imports (transitively, relative imports) must
    exist in the tree and match its registered digest, else REFUSE_BRIDGE_MODULES.
Both return records for the job's receipt."""
import hashlib
import json
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent
_IMPORT = re.compile(r"""(?:from\s+|import\s*\(\s*|import\s+)['"](\.{1,2}/[^'"]+\.mjs)['"]""")


def manifest():
    return json.loads((HERE / 'MANIFEST.json').read_text())


def bridge_modules(src):
    """Every module gpu_engine/fidelity_bridge.mjs reaches through relative imports (paths relative to src)."""
    src = Path(src).resolve()
    seen, todo = [], [src / 'gpu_engine' / 'fidelity_bridge.mjs']
    while todo:
        path = todo.pop()
        if path in seen:
            continue
        seen.append(path)
        if not path.exists():
            continue
        for rel in _IMPORT.findall(path.read_text(errors='replace')):
            todo.append((path.parent / rel).resolve())
    return [p.relative_to(src).as_posix() for p in seen[1:]]


def check(src):
    """Start-up check: refuses unless every module the bridge imports exists and matches its registered digest."""
    src = Path(src)
    reg = manifest()
    modules = bridge_modules(src)
    problems, files = [], {}
    if not modules:
        problems.append('gpu_engine/fidelity_bridge.mjs imports no module (or is missing)')
    for rel in modules:
        name = Path(rel).name
        path = src / rel
        if not rel.startswith('scripts/') or name not in reg:
            problems.append(f'{rel} is imported but not registered')
            continue
        if not path.exists():
            problems.append(f'{rel} is missing')
            continue
        sha = hashlib.sha256(path.read_bytes()).hexdigest()
        files[rel] = sha
        if sha != reg[name]:
            problems.append(f'{rel} differs from its registered digest')
    if problems:
        raise SystemExit('REFUSE_BRIDGE_MODULES: ' + '; '.join(problems))
    return dict(modules=modules, sha256=files)


def restore(src, staged):
    """Copy the staged scripts into src/scripts/ (sha-checked against the registered digests); a file already present
    must match. Returns the receipt record."""
    src, staged = Path(src), Path(staged)
    reg = manifest()
    record = dict(staged=str(staged), development_only=True, files={})
    for name, sha in sorted(reg.items()):
        dest = src / 'scripts' / name
        if dest.exists():
            if hashlib.sha256(dest.read_bytes()).hexdigest() != sha:
                raise SystemExit(f'REFUSE_BRIDGE_MODULES: {dest} exists and differs from the registered digest')
            record['files'][name] = dict(sha256=sha, action='present')
            continue
        source = staged / name
        if not source.exists():
            raise SystemExit(f'REFUSE_BRIDGE_MODULES: {name} is not staged under {staged}')
        data = source.read_bytes()
        if hashlib.sha256(data).hexdigest() != sha:
            raise SystemExit(f'REFUSE_BRIDGE_MODULES: the staged {name} differs from the registered digest')
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)
        if hashlib.sha256(dest.read_bytes()).hexdigest() != sha:
            raise SystemExit(f'REFUSE_BRIDGE_MODULES: {dest} differs after the copy')
        record['files'][name] = dict(sha256=sha, action='restored')
    return record


def prepare(src, staged=None):
    """The entry's call: restore from the staging folder when given, then the start-up check."""
    out = dict(restore=None if staged is None else restore(src, staged))
    out['check'] = check(src)
    return out


def take_staged(argv):
    """The staging folder of a job's entry: a `--staged-scripts=PATH` argument (removed from argv) or the
    A2_STAGED_SCRIPTS environment variable. The value lives only in the untracked launcher configuration."""
    import os
    rest = []
    for arg in argv:
        if arg.startswith('--staged-scripts='):
            os.environ['A2_STAGED_SCRIPTS'] = arg.split('=', 1)[1]
        else:
            rest.append(arg)
    argv[:] = rest
    return os.environ.get('A2_STAGED_SCRIPTS')
