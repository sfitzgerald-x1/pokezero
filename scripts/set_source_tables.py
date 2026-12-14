"""Write a declared set source's derived files, or print the identities that author its lineage record.

    python scripts/set_source_tables.py write NAME --set-source-root DEC --mechanics-root PIN --out-dir DIR
    python scripts/set_source_tables.py identities PIN_NAME --set-source-root DEC --mechanics-root PIN

``write`` loads the declared pin through ``set_source.load`` (every table rebuilt and compared with the registered
lineage, refused by name otherwise) and writes, each refusing an existing file:

- ``k1-tables.json``: the K1 class tables the v5 calculator reads (``--v5-calc-k1``), from the pin's source, prior and
  weights with the mechanics dex;
- ``category-vocabulary.json``: the runtime document of the lineage's category vocabulary
  (``set_source.vocabulary_document``).

``identities`` builds the same tables from a registered search-table pin WITHOUT comparing them and prints the
identities a new ``SetSourceLineage`` records. Authoring a lineage needs a clean, built checkout of the pin's commit
(``npm ci && node build``) and the mechanics checkout; it is done once, before any checkpoint trains on the lineage.
Both checkouts are explicit arguments: nothing here reads a default root.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path


def _write(path: Path, value) -> str:
    import hashlib
    data = (json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False) + '\n').encode()
    with open(path, 'xb') as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
    return hashlib.sha256(data).hexdigest()


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('command', choices=('write', 'identities'))
    parser.add_argument('name')
    parser.add_argument('--set-source-root', required=True)
    parser.add_argument('--mechanics-root', required=True)
    parser.add_argument('--out-dir')
    args = parser.parse_args(argv)
    from pokezero import set_source
    if args.command == 'identities':
        if args.out_dir is not None:
            parser.error('identities prints only; --out-dir belongs to write')
        identities, _ = set_source.measure(args.name, set_source_root=args.set_source_root,
                                           mechanics_root=args.mechanics_root, k1_tables=True)
        print(json.dumps(identities, indent=1, sort_keys=True))
        return 0
    if args.out_dir is None:
        parser.error('write needs --out-dir')
    out = Path(args.out_dir)
    if not out.is_dir():
        parser.error(f'--out-dir must be an existing folder: {out}')
    tables = set_source.checked_tables(set_source.load(args.name, set_source_root=args.set_source_root,
                                                       mechanics_root=args.mechanics_root, k1_tables=True))
    written = {
        'k1-tables.json': _write(out / 'k1-tables.json', dict(tables.k1_tables)),
        'category-vocabulary.json': _write(out / 'category-vocabulary.json', set_source.vocabulary_document(tables)),
    }
    print(json.dumps(dict(set_source=tables.name, lineage=tables.lineage.lineage, files=written), indent=1, sort_keys=True))
    return 0


if __name__ == '__main__':
    sys.exit(main())
