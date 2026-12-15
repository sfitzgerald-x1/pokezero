"""Write the source guard's declared identity file (gpu_engine/a2_source_guard_identity.json) from a checkout.

The file declares the integrated readers, the checker modules and every frozen input by sha256. The qualifying run
refuses unless the modules it actually loads and the inputs it reads equal this declaration, and unless the file's own
sha256 equals the separately registered value it is given (--identity-sha256). A change to any declared file needs
a regenerated identity and a new registration.

    python scripts/a2_source_guard_identity.py [--root .] [--out gpu_engine/a2_source_guard_identity.json]
"""
import argparse
import hashlib
import json
from pathlib import Path

READERS = {
    'pokezero.own_moves': 'src/pokezero/own_moves.py',
    'gpu_engine.private_self_moves': 'gpu_engine/private_self_moves.py',
    'gpu_engine.public_wire': 'gpu_engine/public_wire.py',
    'pokezero.recorded_encoder_runner': 'src/pokezero/recorded_encoder_runner.py',
    'pokezero.belief': 'src/pokezero/belief.py',
}
CHECKER = {
    'gpu_engine.a2_source_census': 'gpu_engine/a2_source_census.py',
    'gpu_engine.a2_source_guard': 'gpu_engine/a2_source_guard.py',
    'gpu_engine.a2_source_guard_branches': 'gpu_engine/a2_source_guard_branches.py',
    'gpu_engine.a2_source_guard_run': 'gpu_engine/a2_source_guard_run.py',
    'gpu_engine.a2_source_guard_scripts': 'gpu_engine/a2_source_guard_scripts.py',
    'gpu_engine.a2_source_guard_sim': 'gpu_engine/a2_source_guard_sim.py',
    'gpu_engine.a2_source_guard_expected': 'gpu_engine/a2_source_guard_expected.py',
    'gpu_engine.a2_source_guard_diagnostic': 'gpu_engine/a2_source_guard_diagnostic.py',
}
INPUTS = (
    'gpu_engine/a2_source_guard_allowlist.json',
    'gpu_engine/a2_source_guard_impossible.json',
    'gpu_engine/a2_source_guard_registration.json',
    'gpu_engine/a2_source_guard_witnesses.json',
    'gpu_engine/a2_source_guard_branch_spec.json',
    'gpu_engine/a2_source_guard_mutation_roster.json',
    'tests/test_gpu_engine_a2_source_guard_mutations.py',
    'tests/fixtures/a2_guard_negative_readers/census_subset.json',
    'tests/fixtures/a2_guard_negative_readers/own_moves_c2950dbbb.py',
    'tests/fixtures/a2_guard_negative_readers/belief_c2950dbbb.py',
    'tests/fixtures/a2_guard_negative_readers/readers.py',
)


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build(root: Path) -> dict:
    missing = [p for p in list(READERS.values()) + list(CHECKER.values()) + list(INPUTS) if not (root / p).is_file()]
    if missing:
        raise SystemExit(f'missing declared files: {missing}')
    return {'schema': 'pokezero.a2.source_guard_identity.v1',
            'readers': {name: sha(root / rel) for name, rel in READERS.items()},
            'checker': {name: sha(root / rel) for name, rel in CHECKER.items()},
            'inputs': {rel: sha(root / rel) for rel in INPUTS}}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', default='.')
    parser.add_argument('--out', default='gpu_engine/a2_source_guard_identity.json')
    args = parser.parse_args()
    root = Path(args.root)
    text = json.dumps(build(root), indent=1, sort_keys=True) + '\n'
    out = root / args.out
    out.write_text(text)
    print(out, hashlib.sha256(text.encode()).hexdigest())


if __name__ == '__main__':
    main()
