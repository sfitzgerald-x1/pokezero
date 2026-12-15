"""DEVELOPMENT-ONLY SHIM for launcher pods whose source archive leaves out scripts/ (the gate's bridge imports
../scripts/battle_bridge*.mjs). restore(src) copies byte copies of the tracked scripts/battle_bridge*.mjs into
src/scripts/ after checking every file's sha256 against MANIFEST.json (the tracked files' digests, kept equal by
tests/test_gpu_engine_observation_parity_gate.py::ScriptsShimTests). It refuses to overwrite a differing file and does
nothing when the tree already carries them. Returns the record written into the job's receipt."""
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def restore(src):
    src = Path(src)
    manifest = json.loads((HERE / 'MANIFEST.json').read_text())
    target = src / 'scripts'
    record = dict(shim='gpu_engine/a2_scripts_shim', development_only=True, files={})
    present = all((target / name).exists() for name in manifest)
    for name, sha in sorted(manifest.items()):
        copy = (HERE / name).read_bytes()
        if hashlib.sha256(copy).hexdigest() != sha:
            raise SystemExit(f'REFUSE_SCRIPTS_SHIM: the shim copy of {name} differs from its manifest digest')
        dest = target / name
        if dest.exists():
            if hashlib.sha256(dest.read_bytes()).hexdigest() != sha:
                raise SystemExit(f'REFUSE_SCRIPTS_SHIM: {dest} exists and differs from the tracked file')
            record['files'][name] = dict(sha256=sha, action='present')
            continue
        target.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(copy)
        record['files'][name] = dict(sha256=sha, action='restored')
    record['restored'] = not present
    return record
