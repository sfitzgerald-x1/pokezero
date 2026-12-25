"""One format's team pool as ordered segment files, of which a run holds one at a time.

A global 200M-game run constructs 400M teams per format, a packed run 400M in total. Its runtime document names a *segment manifest* per format instead of one
pool. The manifest maps team rows, the addresses a plan's games already carry, to files:

- segments cover one contiguous row range, and row -> generator seed is linear inside each. No seed, file or digest is used
  twice, so no two rows of a format hold the same draw;
- every segment has the same static metadata (vocabulary, moves, simulator build, generator) as the small *anchor* pool. The
  run's device tables are built from the anchor, so they, and everything bound to them, are the same for the whole run;
- a batch's rows alone decide its segment. A resumed run therefore opens the same file without any saved cursor.

The manifest's digest is part of the plan's ``pool_sha256`` (``mixture_runtime.segment_binding``) and binds every file. A
file is hashed when it is written, when a plan is built, and each time a run loads it. Importing this module loads no JAX.
"""
from __future__ import annotations

from bisect import bisect_right
from collections import Counter
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from .v2_material_contract import artifact, digest, encode, gender_semantics

SCHEMA = 'pokezero.pool_segments.v1'
ANCHOR_ONLY = 'pokezero.pool_anchor_only.v1'
KEYS = ('schema', 'set_source', 'set_generator_sha256', 'compiled_tree_sha256', 'static_metadata_sha256',
        'gender_semantics_sha256', 'anchor', 'segments')
SEGMENT_KEYS = ('row_start', 'team_rows', 'seed_start', 'pool', 'pool_bytes', 'gender_policy')
ANCHOR_TEAMS = 64
# What source_provenance.load_constructor_pool keeps of one team, and the most a rank may hold over all its formats.
RESIDENT_BYTES_PER_TEAM = 384
RESIDENT_LIMIT_BYTES = 8 * 2**30


class PoolSegmentError(ValueError):
    """Every refusal of this module's own checks."""


def _exact(value: Any, keys: tuple, what: str) -> None:
    if type(value) is not dict or set(value) != set(keys):
        found = set(value) if type(value) is dict else set()
        raise PoolSegmentError(f'{what} has exactly its own keys (missing {sorted(set(keys) - found)}, unexpected '
                               f'{sorted(found - set(keys))})')


def _hex(value: Any) -> bool:
    return type(value) is str and len(value) == 64 and all(c in '0123456789abcdef' for c in value)


# ------------------------------------------------------------------------------------------------------ the manifest

def check_manifest(manifest: Any, *, context: str) -> dict:
    """The manifest's structure and its no-overlap rules. Reads no file."""
    from pokezero import set_source as sources
    _exact(manifest, KEYS, f'{context}: a segment manifest')
    if manifest['schema'] not in (SCHEMA, ANCHOR_ONLY):
        raise PoolSegmentError(f'{context}: the segment manifest schema is {SCHEMA!r}')
    expected = sources.set_generator_sha256(sources.set_generator(manifest['set_source']))
    if manifest['set_generator_sha256'] != expected:
        raise PoolSegmentError(f"{context}: the segments were not drawn by the generator of '{manifest['set_source']}'")
    if manifest['schema'] == ANCHOR_ONLY:
        if (manifest['segments'] != [] or manifest['gender_semantics_sha256'] is not None
                or not _hex(manifest['compiled_tree_sha256']) or not _hex(manifest['static_metadata_sha256'])):
            raise PoolSegmentError(f'{context}: an anchor-only manifest has no playable segments or gender policy')
        artifact(manifest['anchor'])
        return manifest
    if not all(_hex(manifest[key]) for key in ('compiled_tree_sha256', 'static_metadata_sha256', 'gender_semantics_sha256')):
        raise PoolSegmentError(f'{context}: the segment manifest needs its three digests')
    segments = manifest['segments']
    if type(segments) is not list or not segments:
        raise PoolSegmentError(f'{context}: a segment manifest needs at least one segment')
    row, seeds, files = None, [], [artifact(manifest['anchor'])]
    for segment in segments:
        _exact(segment, SEGMENT_KEYS, f'{context}: a segment')
        numbers = [segment[key] for key in ('row_start', 'team_rows', 'seed_start', 'pool_bytes')]
        if any(type(number) is not int or number < 0 for number in numbers) or not segment['team_rows']:
            raise PoolSegmentError(f'{context}: segment rows, seeds and bytes are nonnegative ints')
        if row is not None and segment['row_start'] != row:
            raise PoolSegmentError(f"{context}: the segments leave a gap or overlap at row {segment['row_start']} (expected {row})")
        row = segment['row_start'] + segment['team_rows']
        seeds.append((segment['seed_start'], segment['seed_start'] + segment['team_rows']))
        files += [artifact(segment['pool']), artifact(segment['gender_policy'])]
    seeds.sort()
    if seeds[-1][1] > 2**32 or any(left[1] > right[0] for left, right in zip(seeds, seeds[1:])):
        raise PoolSegmentError(f'{context}: two segments draw the same team seeds, or a seed is outside 32 bits')
    # The anchor is never played, and a segment no larger than it has its very bytes.
    for key, named in (('path', files), ('sha256', files[1:])):
        if len({ref[key] for ref in named}) != len(named):
            raise PoolSegmentError(f'{context}: one file is named twice in the segment manifest')
    return manifest


def segment_at(manifest: dict, start: int, stop: int, *, context: str) -> int:
    """The segment holding team rows [start, stop). A batch never spans two."""
    segments = manifest['segments']
    index = bisect_right(segments, start, key=lambda segment: segment['row_start']) - 1
    if index < 0 or start >= segments[index]['row_start'] + segments[index]['team_rows']:
        raise PoolSegmentError(f'{context}: no segment holds team row {start}')
    if not start < stop <= segments[index]['row_start'] + segments[index]['team_rows']:
        raise PoolSegmentError(f'{context}: team rows [{start}, {stop}) cross the end of segment {index}')
    return index


def require_rows(manifest: dict, iterations: Any, *, context: str) -> None:
    """Every batch of a compact plan lies inside one segment."""
    for batches in iterations:
        for batch in batches:
            segment_at(manifest, batch.games.team_start, batch.games.team_start + 2 * len(batch.games), context=context)


def require_packed(manifest, offsets, index, *, context):
    """Exact zero-based coverage, with each active constructor batch inside one file."""
    segments = manifest['segments']
    needed = offsets[-1][index]
    if not segments and needed == 0:
        return
    if not segments or segments[0]['row_start'] != 0 or segments[-1]['row_start'] + segments[-1]['team_rows'] != needed:
        raise PoolSegmentError(f'{context}: packed pool must cover exactly [0, {needed})')
    start = 0
    for row in offsets:
        stop = row[index]
        if stop > start:
            segment_at(manifest, start, stop, context=context)
        start = stop


def require_memory(manifests: Any, *, context: str) -> int:
    """The bytes a rank holds at most: the largest segment of every format, all resident at once."""
    held = RESIDENT_BYTES_PER_TEAM * sum(
        max((segment['team_rows'] for segment in manifest['segments']), default=0) for manifest in manifests)
    if held > RESIDENT_LIMIT_BYTES:
        raise PoolSegmentError(f'{context}: the formats\' segments need {held / 2**30:.1f} GiB per rank, above the '
                               f'{RESIDENT_LIMIT_BYTES / 2**30:.0f} GiB limit; use smaller segments')
    return held


def seeds_of_rows(manifest: dict, start: int, stop: int) -> list[tuple[int, int]]:
    """The generator seed ranges behind team rows [start, stop)."""
    ranges = []
    for segment in manifest['segments']:
        low, high = max(start, segment['row_start']), min(stop, segment['row_start'] + segment['team_rows'])
        if low < high:
            shift = segment['seed_start'] - segment['row_start']
            ranges.append((low + shift, high + shift))
    return ranges


def training_seeds(manifest, addressing, first, last):
    """Packed manifests contain exactly the played rows, regardless of global team_start."""
    if addressing == 'packed':
        return [(s['seed_start'], s['seed_start'] + s['team_rows']) for s in manifest['segments']]
    return seeds_of_rows(manifest, first, last)


def check_presence(manifest: dict, *, context: str) -> None:
    """Every file is there at its recorded size. Contents are hashed when a segment is loaded."""
    for segment in manifest['segments']:
        path = Path(segment['pool']['path'])
        if not path.is_file() or path.stat().st_size != segment['pool_bytes']:
            raise PoolSegmentError(f"{context}: the segment at row {segment['row_start']} is missing or has another size")
        if not Path(segment['gender_policy']['path']).is_file():
            raise PoolSegmentError(f"{context}: the segment at row {segment['row_start']} has no gender policy")


# --------------------------------------------------------------------------------------------------------- one file

def static_sha256(header: dict) -> str:
    from .v2_pool_assembly import static_metadata
    return digest(encode(static_metadata(header)))


def _check_header(header: dict, manifest: dict, *, context: str) -> None:
    from pokezero import set_source as sources
    from .mechanics_guard import require_pool_engine_mechanics
    sources.check_bank_generator(header, manifest['set_source'], context=context)
    require_pool_engine_mechanics(header, context=context)
    if (header.get('compiled_tree') or {}).get('sha256') != manifest['compiled_tree_sha256']:
        raise PoolSegmentError(f'{context}: the pool was written by another simulator build')
    if static_sha256(header) != manifest['static_metadata_sha256']:
        raise PoolSegmentError(f'{context}: the static pool metadata is not the manifest\'s')


def _check_span(header: dict, segment: dict, teams: int, *, context: str) -> None:
    if (teams, header.get('completed_teams'), header.get('seed_start')) != (
            segment['team_rows'], segment['team_rows'], segment['seed_start']):
        raise PoolSegmentError(f'{context}: the pool holds other teams than its segment states')


def _policy(segment: dict, manifest: dict, *, context: str) -> dict:
    data = Path(segment['gender_policy']['path']).read_bytes()
    if digest(data) != segment['gender_policy']['sha256']:
        raise PoolSegmentError(f'{context}: the gender policy digest differs')
    policy = json.loads(data)
    if digest(encode(gender_semantics(policy, segment['pool']['sha256']))) != manifest['gender_semantics_sha256']:
        raise PoolSegmentError(f'{context}: the segment changes the gender assignment policy')
    return policy


def verify_files(manifest: dict, *, context: str) -> None:
    """Hash every file and read its header and seed ledger, never a whole pool. For the manifest writer and the plan
    builder; a 400M-team format is a long sequential read."""
    import numpy as np
    from .v2_pool_assembly import file_sha, pool_metadata
    if file_sha(manifest['anchor']['path']) != manifest['anchor']['sha256']:
        raise PoolSegmentError(f'{context}: the anchor pool digest differs')
    _check_header(pool_metadata(manifest['anchor']['path']), manifest, context=f'{context} anchor')
    for index, segment in enumerate(manifest['segments']):
        name, path = f'{context} segment {index}', segment['pool']['path']
        if Path(path).stat().st_size != segment['pool_bytes'] or file_sha(path) != segment['pool']['sha256']:
            raise PoolSegmentError(f'{name}: the pool digest or size differs')
        with np.load(path, allow_pickle=False) as archive:
            header, seeds = json.loads(archive['metadata_utf8'].tobytes()), archive['seeds']
        _check_header(header, manifest, context=name)
        _check_span(header, segment, len(seeds), context=name)
        if not np.array_equal(seeds, np.arange(segment['seed_start'], segment['seed_start'] + len(seeds), dtype=np.uint32)):
            raise PoolSegmentError(f'{name}: the seed ledger is not its contiguous range')
        _policy(segment, manifest, context=name)


def distinct_members(arrays: Any, *, chunk: int = 1 << 18) -> dict:
    """The pool's distinct members, one per team, in the fields the ported-list check reads. Its rules read a member's own
    fields (moves as a set) and which ids the pool holds, so they refuse this mapping exactly when they refuse the pool.
    The check expands arrays into Python objects, which ten million whole teams would not fit."""
    import numpy as np

    def distinct(member, moves):
        order = np.lexsort((moves, member))
        member, moves = member[order], moves[order]
        first = np.ones(len(member), bool)
        first[1:] = (member[1:] != member[:-1]) | (moves[1:] != moves[:-1])
        return member[first], moves[first]

    def packed(columns):   # [(values, bits)] -> one uint64 per member
        word = np.zeros(columns[0][0].shape, np.uint64)
        for values, bits in columns:
            if values.size and (values.min() < 0 or int(values.max()) >> bits):
                raise PoolSegmentError('a pool id is outside its packed range')
            word = (word << np.uint64(bits)) | values.astype(np.uint64)
        return word.reshape(-1)
    parts = []
    for start in range(0, len(arrays['species']), chunk):
        piece = {name: np.asarray(arrays[name][start:start + chunk]) for name in ('species', 'types', 'moves', 'item', 'ability')}
        moves = np.sort(piece['moves'], axis=-1)
        parts.append(distinct(packed([(piece['species'], 16), (piece['types'][..., 0], 8), (piece['types'][..., 1], 8),
                                      (piece['item'], 16), (piece['ability'], 16)]),
                              packed([(moves[..., slot], 16) for slot in range(4)])))
    if not parts:
        raise PoolSegmentError('an empty pool has no members')
    member, moves = distinct(*(np.concatenate(part) for part in zip(*parts)))

    def field(word, shift, bits):
        return ((word >> np.uint64(shift)) & np.uint64(2**bits - 1)).astype(np.int64)[:, None]
    return dict(species=field(member, 48, 16), item=field(member, 16, 16), ability=field(member, 0, 16),
                types=np.stack([field(member, 40, 8), field(member, 32, 8)], axis=-1),
                moves=np.stack([field(moves, shift, 16) for shift in (48, 32, 16, 0)], axis=-1))


def load(prepared: Any, manifest: dict, index: int, *, context: str) -> tuple[Any, dict]:
    """(constructor pool, gender policy) of one segment, admitted beside the ``Prepared`` built from the anchor pool.

    ``mechanics_guard.require_prepared_pool`` binds a Prepared to one pool. A segment is another pool with the same static
    metadata, so what that guard protects is checked here: an admitted Prepared, the manifest's exact bytes, the same static
    metadata as the Prepared's, and only ported members."""
    from . import source_provenance
    from .mechanics_guard import require_admitted_prepared, require_ported_pool
    context, segment = f'{context} segment {index}', manifest['segments'][index]
    require_admitted_prepared(prepared, context=context)
    if (prepared.pool_sha256 != manifest['anchor']['sha256']
            or static_sha256(json.loads(prepared.metadata_json)) != manifest['static_metadata_sha256']):
        raise PoolSegmentError(f'{context}: the device tables were built from another anchor pool')
    pool = source_provenance.load_constructor_pool(segment['pool']['path'])
    if source_provenance._pool(pool)['pool_sha256'] != segment['pool']['sha256']:
        raise PoolSegmentError(f'{context}: the pool digest differs')
    header = pool.metadata()
    _check_header(header, manifest, context=context)
    _check_span(header, segment, len(pool.arrays['species']), context=context)
    require_ported_pool(distinct_members(pool.arrays), header, context=context)
    return pool, _policy(segment, manifest, context=context)


# ---------------------------------------------------------------------------------------------------------- writing

def write_anchor(source: Any, out: Any, *, teams: int = ANCHOR_TEAMS) -> dict:
    """The first ``teams`` teams of a pool, as a pool of its own. No game is played from it."""
    import numpy as np
    from .v2_pool_assembly import POOL_FIELDS, file_sha, static_metadata, summarize_moves
    out = Path(out)
    with np.load(source, allow_pickle=False) as archive:
        header = json.loads(archive['metadata_utf8'].tobytes())
        arrays = {name: archive[name][:teams] for name in POOL_FIELDS}
    rows, static = len(arrays['species']), static_metadata(header)
    values, counts = np.unique(arrays['moves'][arrays['moves'] != 0], return_counts=True)
    names = header['vocabulary']['moves']
    moves = Counter({names[int(value)]: int(count) for value, count in zip(values, counts)})
    merged = dict(static, seed_start=header['seed_start'], team_count=rows, completed_teams=rows,
                  **summarize_moves(static, moves, rows))
    arrays['metadata_utf8'] = np.frombuffer(json.dumps(merged, sort_keys=True).encode(), dtype=np.uint8)
    with TemporaryDirectory(dir=out.parent) as scratch:
        temporary = Path(scratch) / 'anchor.npz'
        np.savez_compressed(temporary, **arrays)
        sha = file_sha(temporary)
        os.link(temporary, out)   # refuses an existing file
    return dict(path=str(out), sha256=sha)


def write_segment(shards: list, pool_out: Any, policy_out: Any, *, showdown: dict) -> dict:
    """One segment from its ordered shards (dicts: path, sha256, row_start, seeds), with its gender policy."""
    from .v2_pool_assembly import assemble_span, generate_gender_policy, pool_metadata
    row, seed = shards[0]['row_start'], shards[0]['seeds'][0]
    for shard in shards:   # contiguous in rows and in seeds: a segment is one linear map
        start, stop = shard['seeds']
        if (shard['row_start'], start) != (row, seed) or stop <= start:
            raise PoolSegmentError(f'the shard at row {shard["row_start"]} does not continue its segment')
        row, seed = row + stop - start, stop
    first = shards[0]
    pool = assemble_span(shards, first['row_start'], row - first['row_start'], pool_metadata(first['path']), Path(pool_out))
    policy = generate_gender_policy(pool, showdown, Path(policy_out))
    return dict(row_start=first['row_start'], team_rows=pool['team_rows'], seed_start=first['seeds'][0],
                pool=dict(path=pool['path'], sha256=pool['sha256']), pool_bytes=pool['bytes'], gender_policy=policy)


def write_manifest(out: Any, *, set_source: str, anchor: dict, segments: list) -> dict:
    """Write the manifest of finished segments, once every file has been read back. Returns its path and sha256."""
    from pokezero import set_source as sources
    from .v2_pool_assembly import pool_metadata
    out, header = Path(out), pool_metadata(anchor['path'])
    gender_sha = None
    if segments:
        policy = json.loads(Path(segments[0]['gender_policy']['path']).read_bytes())
        gender_sha = digest(encode(gender_semantics(policy, segments[0]['pool']['sha256'])))
    manifest = check_manifest(dict(
        schema=SCHEMA if segments else ANCHOR_ONLY, set_source=set_source,
        set_generator_sha256=sources.set_generator_sha256(sources.set_generator(set_source)),
        compiled_tree_sha256=header['compiled_tree']['sha256'], static_metadata_sha256=static_sha256(header),
        gender_semantics_sha256=gender_sha,
        anchor=anchor, segments=segments), context='segment manifest')
    verify_files(manifest, context='segment manifest')
    data = encode(manifest)
    with out.open('xb') as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
    return dict(path=str(out), sha256=digest(data))
