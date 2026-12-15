"""Extract and verify the historical belief.py excerpt fixture
(``tests/fixtures/a2_guard_negative_readers/belief_c2950dbbb.py``) from ``c2950dbbb:src/pokezero/belief.py``.

The fixture is NOT a whole-file copy of ``belief.py``; it is ten documented 1-based inclusive line ranges
copied verbatim after a minimal docstring and import scaffold. This script reads the historical file on
stdin (e.g. ``git show c2950dbbb:src/pokezero/belief.py``), verifies its git blob sha1, extracts the ten
ranges verbatim, and compares the reconstructed file byte for byte against the committed fixture.

    git show c2950dbbb:src/pokezero/belief.py | python scripts/a2_source_guard_belief_excerpt.py --check
    git show c2950dbbb:src/pokezero/belief.py | python scripts/a2_source_guard_belief_excerpt.py --out PATH

Standard library only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Sequence

FIXTURE = Path(__file__).resolve().parent.parent / 'tests' / 'fixtures' / 'a2_guard_negative_readers' / 'belief_c2950dbbb.py'
SOURCE_COMMIT = 'c2950dbbb'
SOURCE_PATH = 'src/pokezero/belief.py'
SOURCE_BLOB_SHA1 = '1fd7075ec292d267068631dd4dc37086cf59057a'

# 1-based inclusive line ranges documented in belief_c2950dbbb.py's header.
RANGES: tuple[tuple[int, int], ...] = (
    (19, 20),
    (23, 35),
    (43, 46),
    (47, 47),
    (50, 59),
    (62, 74),
    (2405, 2407),
    (2702, 2717),
    (2780, 2790),
    (2945, 2946),
)

SCAFFOLD = (
    '"""The names pokezero/own_moves.py imported from pokezero/belief.py at c2950dbbb, copied VERBATIM from that commit\'s\n'
    'belief.py (git blob 1fd7075ec292d267068631dd4dc37086cf59057a), so the historical negative reader runs with the dependencies it had.\n'
    '\n'
    'Line ranges copied (1-based, inclusive): 19-20, 23-35, 43-46, 47-47, 50-59, 62-74, 2405-2407, 2702-2717, 2780-2790, 2945-2946.\n'
    'Nothing here is edited; only the imports these definitions need are added above them.\n'
    '"""\n'
    'from __future__ import annotations\n'
    '\n'
    'import re\n'
    'from typing import Any, NamedTuple, Optional\n'
    '\n'
    '\n'
    '\n'
)


def git_blob_sha1(data: bytes) -> str:
    return hashlib.sha1(f'blob {len(data)}\0'.encode() + data).hexdigest()


def extract_ranges(source_text: str, ranges: Sequence[tuple[int, int]] = RANGES) -> list[str]:
    lines = source_text.splitlines()
    chunks = []
    for start, end in ranges:
        if start < 1 or end < start or end > len(lines):
            raise ValueError(f'range {start}-{end} out of bounds for {len(lines)} lines')
        chunks.append('\n'.join(lines[start - 1:end]))
    return chunks


def render(source_text: str) -> str:
    return SCAFFOLD + '\n\n\n'.join(extract_ranges(source_text)) + '\n'


def check(source_bytes: bytes, fixture_path: Path = FIXTURE) -> dict:
    blob_sha1 = git_blob_sha1(source_bytes)
    blob_matches = blob_sha1 == SOURCE_BLOB_SHA1
    source_text = source_bytes.decode('utf-8')
    chunks = extract_ranges(source_text)
    reconstructed = SCAFFOLD + '\n\n\n'.join(chunks) + '\n'
    committed = fixture_path.read_text(encoding='utf-8')
    same = committed == reconstructed
    ranges_present = all(chunk in committed for chunk in chunks)
    return {
        'content': 'identical' if same else 'DIFFERS',
        'ranges_verbatim': ranges_present,
        'source_blob_sha1': blob_sha1,
        'expected_blob_sha1': SOURCE_BLOB_SHA1,
        'blob_matches': blob_matches,
        'ranges': [f'{a}-{b}' for a, b in RANGES],
        'fixture_sha256': hashlib.sha256(committed.encode('utf-8')).hexdigest(),
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--source', default=None, help='read historical belief.py from PATH instead of stdin')
    parser.add_argument('--fixture', default=str(FIXTURE), help='fixture path to compare against with --check')
    parser.add_argument('--out', default=None, help='write reconstructed excerpt to PATH')
    parser.add_argument('--check', action='store_true', help='compare reconstructed excerpt with the fixture byte for byte')
    args = parser.parse_args(argv)
    source_bytes = Path(args.source).read_bytes() if args.source else sys.stdin.buffer.read()
    if args.out and not args.check:
        Path(args.out).write_text(render(source_bytes.decode('utf-8')), encoding='utf-8')
        return 0
    report = check(source_bytes, Path(args.fixture))
    print(json.dumps(report, sort_keys=True))
    return 0 if (report['content'] == 'identical' and report['blob_matches']) else 1


if __name__ == '__main__':
    sys.exit(main())
