#!/usr/bin/env python3
"""Draw one format's teams from its monthly snapshot, as the segment files a cross-meta run loads one at a time.

    python tools/build_pool_segments.py JOB.json shard INDEX      # 0 .. segments * shards_per_segment - 1, in any order
    python tools/build_pool_segments.py JOB.json segment INDEX    # 0 .. segments - 1, once its shards are finished
    python tools/build_pool_segments.py JOB.json manifest         # once every segment is finished

The job names a registered set source, its checkout, the runtime document's ``showdown`` record (the engine's mechanics
checkout and Node), the first team row and seed, and the sizes. Everything else follows from it, so shards can run as an
array job and a failed one can be run again. No output is ever overwritten: remove a failed step's file before repeating it.

``manifest`` prints the ``pool_segments`` record for the plan recipe. A job of one segment also gives an ordinary pool with
its gender policy (``segment-00000.npz`` and ``.gender.json``) for a run short enough to hold it. The shard files are not
used after their segment is written. ``docs/set_source.md`` ("Cross-meta plans") has an example.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[1]
for _path in (str(REPO), str(REPO / 'src')):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from gpu_engine import pool_segments  # noqa: E402

SCHEMA = 'pokezero.pool_segments_job.v1'
KEYS = ('schema', 'set_source', 'snapshot_root', 'showdown', 'row_start', 'seed_start', 'segments', 'segment_teams',
        'shards_per_segment', 'out')


def check_job(job) -> dict:
    from pokezero import rulesets
    pool_segments._exact(job, KEYS, 'the job')
    if job['schema'] != SCHEMA:
        raise ValueError(f'the job schema is {SCHEMA!r}')
    sizes = job['segment_teams']
    numbers = {key: job[key] for key in ('row_start', 'seed_start', 'segments', 'shards_per_segment')}
    # An unused packed format still needs its own checked preparation anchor.
    if sizes == [] and type(job['segments']) is int and job['segments'] == 0:
        del numbers['segments']
    if type(sizes) is not list:
        numbers['segment_teams'] = sizes
    if any(type(value) is not int or value < (key not in ('row_start', 'seed_start')) for key, value in numbers.items()):
        raise ValueError(f'the job counts are positive ints, and its starts nonnegative ones: {numbers}')
    if type(sizes) is list:
        if job['row_start'] != 0 or len(sizes) != job['segments'] or any(
                type(n) is not int or n % 2 or n < job['shards_per_segment'] for n in sizes):
            raise ValueError('packed sizes require zero start and one even team count per segment with nonempty shards')
        total = sum(sizes) if sizes else pool_segments.ANCHOR_TEAMS
    else:
        if sizes % job['shards_per_segment']:
            raise ValueError('segment_teams is a multiple of shards_per_segment')
        total = job['segments'] * sizes
    if job['seed_start'] + total > 2**32:
        raise ValueError('the job runs past the 32-bit team seeds')
    if any(type(job[key]) is not str or not Path(job[key]).is_absolute() for key in ('snapshot_root', 'out')):
        raise ValueError('snapshot_root and out are absolute paths')
    world = rulesets.of(job['set_source'], job['showdown']['commit'])
    if world.simulator_compiled_tree_sha256 != job['showdown']['compiled_tree_sha256']:
        raise ValueError(f"the simulator tree is not that of rule set '{world.name}'")
    return job


def shard_of(job, index) -> dict:
    """Shard ``index``: its file, first row and seed range."""
    if not 0 <= index < job['segments'] * job['shards_per_segment']:
        raise ValueError(f'the job has no shard {index}')
    sizes, each = job['segment_teams'], job['shards_per_segment']
    segment, shard = divmod(index, each)
    if type(sizes) is list:
        size, offset = sizes[segment], sum(sizes[:segment])
    else:
        size, offset = sizes, segment * sizes
    begin = shard * size // each
    teams = (shard + 1) * size // each - begin
    offset += begin
    start = job['seed_start'] + offset
    return dict(path=str(Path(job['out']) / f'shard-{index:05d}.npz'), row_start=job['row_start'] + offset,
                seeds=[start, start + teams])


def _write(path, document) -> None:
    with Path(path).open('x') as stream:
        json.dump(document, stream, sort_keys=True)


def _finished(path, what) -> dict:
    if not path.is_file():
        raise ValueError(f'{what} is not finished')
    return json.loads(path.read_bytes())


def draw_shard(job, index) -> dict:
    from gpu_engine.team_pool import generate_snapshot
    shard = shard_of(job, index)
    result = generate_snapshot(Path(shard['path']), set_source=job['set_source'], snapshot_root=job['snapshot_root'],
                               showdown=job['showdown'], teams=shard['seeds'][1] - shard['seeds'][0], seed_start=shard['seeds'][0])
    record = dict(shard, sha256=result['sha256'])
    _write(Path(shard['path']).with_suffix('.json'), record)
    return record


def join_segment(job, index) -> dict:
    if not 0 <= index < job['segments']:
        raise ValueError(f'the job has no segment {index}')
    each, out = job['shards_per_segment'], Path(job['out'])
    shards = []
    for number in range(index * each, (index + 1) * each):
        planned = shard_of(job, number)
        record = _finished(Path(planned['path']).with_suffix('.json'), f'shard {number}')
        if {key: record.get(key) for key in planned} != planned:
            raise ValueError(f'shard {number} was drawn for another job')
        shards.append(record)
    segment = pool_segments.write_segment(shards, out / f'segment-{index:05d}.npz', out / f'segment-{index:05d}.gender.json',
                                          showdown=job['showdown'])
    _write(out / f'segment-{index:05d}.json', segment)
    return segment


def join_manifest(job) -> dict:
    out = Path(job['out'])
    segments = [_finished(out / f'segment-{index:05d}.json', f'segment {index}') for index in range(job['segments'])]
    path = out / 'anchor.npz'
    if segments:
        anchor = pool_segments.write_anchor(segments[0]['pool']['path'], path)
    else:
        from gpu_engine.team_pool import generate_snapshot
        result = generate_snapshot(path, set_source=job['set_source'], snapshot_root=job['snapshot_root'],
                                   showdown=job['showdown'], teams=pool_segments.ANCHOR_TEAMS, seed_start=job['seed_start'])
        anchor = dict(path=str(path), sha256=result['sha256'])
    return pool_segments.write_manifest(out / 'manifest.json', set_source=job['set_source'], anchor=anchor, segments=segments)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('job', type=Path)
    parser.add_argument('step', choices=('shard', 'segment', 'manifest'))
    parser.add_argument('index', type=int, nargs='?')
    args = parser.parse_args(argv)
    if (args.index is None) != (args.step == 'manifest'):
        parser.error('shard and segment take an index; manifest takes none')
    try:
        job = check_job(json.loads(args.job.read_bytes()))
        Path(job['out']).mkdir(parents=True, exist_ok=True)
        if args.step == 'manifest':
            result = join_manifest(job)
        else:
            result = (draw_shard if args.step == 'shard' else join_segment)(job, args.index)
    except (ValueError, KeyError, TypeError, OSError) as error:
        print(f'REFUSED: {type(error).__name__}: {error}', file=sys.stderr)
        return 2
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == '__main__':
    sys.exit(main())
