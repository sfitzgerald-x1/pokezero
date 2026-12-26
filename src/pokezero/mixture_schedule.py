"""Exact weighted stream routing and format-local team addresses. Standard library only."""
from bisect import bisect_right
from functools import lru_cache
from hashlib import sha256
from itertools import accumulate, repeat
from math import gcd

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


@lru_cache(maxsize=8)
def _cycle(weights):
    """Smooth weighted round robin. Ties go to the earlier declared format.

    Divide out common factors so equal weights always need just one pass.
    After sum(weights) steps every deficit returns to zero.
    """
    if not weights or any(type(w) is not int or w <= 0 for w in weights):
        raise ValueError('block weights must be positive integers')
    divisor = gcd(*weights)
    weights = tuple(w // divisor for w in weights)
    total = sum(weights)
    deficits = [0] * len(weights)
    order = bytearray()
    for _ in range(total):
        for i, weight in enumerate(weights):
            deficits[i] += weight
        winner = max(range(len(weights)), key=deficits.__getitem__)
        deficits[winner] -= total
        order.append(winner)
    return bytes(order)


@lru_cache(maxsize=8)
def _target_cycle(weights):
    """Balance target vs all replay first, then distribute replay slots among sources."""
    divisor = gcd(*weights)
    target, *rest = (w // divisor for w in weights)
    outer = _cycle((target, sum(rest)))
    replay = _cycle(tuple(rest))
    slots = iter(replay * (sum(rest) // len(replay)))
    return bytes(1 + next(slots) if outer[i % len(outer)] else 0 for i in range(target + sum(rest)))


def block_index(weights, stream, block_games, target_first=False):
    if type(block_games) is not int or block_games <= 0:
        raise ValueError('block_games must be a positive integer')
    cycle = _target_cycle(weights) if target_first else _cycle(weights)
    return cycle[(stream // block_games) % len(cycle)]


def _check_range(seed, start, count):
    if type(seed) is not int or not 0 <= seed < 2**63:
        raise ValueError('mixture sampling seed must be a nonnegative 63-bit int')
    if type(start) is not int or not 0 < start < start + count <= 2**31:
        raise ValueError('invalid campaign stream range')


def _block_runs(weights, start, count, block_games, target_first):
    """Clip absolute blocks at either end of a constructor batch or round."""
    stop = start + count
    while start < stop:
        index = block_index(weights, start, block_games, target_first)
        size = min(stop - start, block_games - start % block_games)
        yield index, size
        start += size


def indices(seed, weights, start, count, block_games=None, target_first=False):
    _check_range(seed, start, count)
    if block_games is not None:
        for index, size in _block_runs(weights, start, count, block_games, target_first):
            yield from repeat(index, size)
        return
    ends = boundaries(weights)
    for stream in range(start, start + count):
        yield draw(seed, ends, stream)[0]


@lru_cache(maxsize=1)
def prefixes(seed, weights, ranges, block_games=None, target_first=False):
    """Team offsets before each (stream start, game count) range, plus the exclusive totals.

    One pass over streams, storing only one vector per range. Ranges can be rounds
    for job sizing or constructor batches for random access during collection.
    """
    rows = [0] * len(weights)
    offsets = [tuple(rows)]
    for start, count in ranges:
        if block_games is None:
            for index in indices(seed, weights, start, count):
                rows[index] += 2
        else:
            _check_range(seed, start, count)
            for index, size in _block_runs(weights, start, count, block_games, target_first):
                rows[index] += 2 * size
        offsets.append(tuple(rows))
    return tuple(offsets)


@lru_cache(maxsize=16)
def lanes(seed, weights, start, count, block_games=None, target_first=False):
    """Share one round of full-batch routes across all backends on this rank."""
    groups = [[] for _ in weights]
    for lane, index in enumerate(indices(seed, weights, start, count, block_games, target_first)):
        groups[index].append(lane)
    return tuple(tuple(group) for group in groups)
