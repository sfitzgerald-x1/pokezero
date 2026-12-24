"""Exact weighted stream routing and format-local team addresses. Standard library only."""
from bisect import bisect_right
from functools import lru_cache
from hashlib import sha256
from itertools import accumulate

SMOKE_ROUNDS = (2, 3, 4, 5)


def check_launch(smoke, requested):
    if type(smoke) is not bool or smoke is not requested:
        raise ValueError('--smoke must match the declared smoke run')


@lru_cache(maxsize=64)
def boundaries(weights):
    return tuple(accumulate(weights))


def draw(seed, ends, stream):
    # Canonical JSON [integer,"format",integer] without json.dumps per stream.
    digest = sha256(f'[{seed},"format",{stream}]'.encode()).digest()
    return bisect_right(ends, int.from_bytes(digest[:8], 'big') * ends[-1] >> 64), digest


def indices(seed, weights, start, count):
    if type(seed) is not int or not 0 <= seed < 2**63:
        raise ValueError('mixture sampling seed must be a nonnegative 63-bit int')
    if type(start) is not int or not 0 < start < start + count <= 2**31:
        raise ValueError('invalid campaign stream range')
    ends = boundaries(weights)
    for stream in range(start, start + count):
        yield draw(seed, ends, stream)[0]


@lru_cache(maxsize=1)
def prefixes(seed, weights, ranges):
    """Team offsets before each (stream start, game count) range, plus the exclusive totals.

    One pass over streams, storing only one vector per range. Ranges can be rounds
    for job sizing or constructor batches for random access during collection.
    """
    rows = [0] * len(weights)
    offsets = [tuple(rows)]
    for start, count in ranges:
        for index in indices(seed, weights, start, count):
            rows[index] += 2
        offsets.append(tuple(rows))
    return tuple(offsets)


@lru_cache(maxsize=16)
def lanes(seed, weights, start, count):
    """Share one round of full-batch routes across all backends on this rank."""
    groups = [[] for _ in weights]
    for lane, index in enumerate(indices(seed, weights, start, count)):
        groups[index].append(lane)
    return tuple(tuple(group) for group in groups)
