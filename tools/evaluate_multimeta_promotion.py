"""Evaluate a JSON panel and pinned receipts. Manifest keys are panel, receipts
(list of {path, sha256}) and direct (one {path, sha256}). Paths are relative
to the manifest. See multimeta_promotion for the panel fields.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src' / 'pokezero'))
from multimeta_promotion import evaluate


def unique_fields(pairs):
    record = {}
    for name, value in pairs:
        if name in record:
            raise ValueError(f'duplicate JSON field {name!r}')
        record[name] = value
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manifest', type=Path)
    parser.add_argument('--synthetic-test', action='store_true',
                        help='allow reduced volumes and draws, never issue PROMOTE')
    parser.add_argument('--samples', type=int, default=100_000)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    document = json.loads(args.manifest.read_bytes(), object_pairs_hook=unique_fields)

    def read(pin):
        blob = (args.manifest.parent / pin['path']).read_bytes()
        if hashlib.sha256(blob).hexdigest() != pin['sha256']:
            raise ValueError('receipt SHA256 differs')
        return json.loads(blob, object_pairs_hook=unique_fields)

    report = evaluate(document['panel'], map(read, document['receipts']), read(document['direct']),
                      seed=args.seed, samples=args.samples, confirm=not args.synthetic_test)
    result = json.dumps(report, sort_keys=True, allow_nan=False, indent=2)
    if args.out:
        with args.out.open('x') as stream:
            print(result, file=stream)
    else:
        print(result)


if __name__ == '__main__':
    main()
