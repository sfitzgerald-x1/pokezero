"""Paired promotion from complete mixture evaluation receipts.

The registered panel supplies latest (ruleset), own (ruleset -> format id),
unknown (four rulesets), excluded (one of those four), candidate and parent
(archive digests), opponents (two archive digests or "max_damage" for one),
and optional incumbent (archive digest). Direct is a separate latest receipt.
Score differences and cap increases are percentage points. Direct scores
and absolute rates are percentages. Lower bounds use the empirical inverse CDF.
"""
from collections import Counter
from fractions import Fraction
import math
import random
import re
from statistics import mean


def game_score(seat, capped, winner):
    return 0 if capped else .5 if winner == 2 else int(winner == seat)


def _digest(value):
    if type(value) is not str or not re.fullmatch('[0-9a-f]{64}', value):
        raise ValueError('expected an archive or panel SHA256')
    return value


def _games(receipt):
    if (receipt['schema'] != 'pokezero.mixture_evaluation_receipt.v1'
            or receipt['bank_checked_against_training_seeds'] is not True or receipt['bank_unchecked_reasons'] != []
            or any(section.get(key, 0) for section in (receipt, receipt['result'])
                   for key in ('missing', 'refused', 'missing_games', 'refused_games'))):
        raise ValueError('unchecked bank or missing/refused games')
    n, limit = receipt['clusters'], receipt['max_requests']
    if (type(n) is not int or n <= 0 or type(limit) is not int or limit <= 0
            or len(receipt['games']) != 2*n or receipt['result']['games'] != 2*n):
        raise ValueError('incomplete evaluation panel')
    games = {}
    for seed, seat, requests, cap, winner in receipt['games']:
        if (type(seed) is not int or not 0 <= seed < 2**32 or type(seat) is not int or seat not in (0, 1)
                or (seed, seat) in games or type(requests) is not int or not 1 <= requests <= limit
                or type(cap) is not bool or (cap and (requests != limit or winner is not None))
                or (not cap and (type(winner) is not int or winner not in (0, 1, 2)))):
            raise ValueError('duplicate or invalid terminal game')
        games[seed, seat] = (int(2 * game_score(seat, cap, winner)), int(cap))
    if len({seed for seed, _ in games}) != n:
        raise ValueError('missing mirrored seat')
    return games


def _bootstrap(values, samples, rng):
    """Resampling the histogram of integer cluster totals is exactly multinomial."""
    counts = Counter(values)
    n = len(values)
    bins = sorted(counts)
    if len(bins) == 1:
        return [bins[0] * n] * samples
    if not hasattr(rng, 'binomialvariate'):  # Python before 3.12
        return [sum(rng.choices(values, k=n)) for _ in range(samples)]
    draws = []
    for _ in range(samples):
        remaining = population = n
        total = 0
        for value in bins[:-1]:
            count = rng.binomialvariate(remaining, counts[value] / population)
            total += value * count
            remaining -= count
            population -= counts[value]
        draws.append(total + bins[-1] * remaining)
    return draws


def _summary(strata, divisor, tail=20):
    # Common integer scale keeps strict gates exact even for unequal panel sizes.
    scale = math.lcm(*(n for n, _, _ in strata))
    factors = [scale // n for n, _, _ in strata]
    unit = Fraction(100, divisor * scale * len(strata))
    point = sum(f * total for f, (_, total, _) in zip(factors, strata)) * unit
    draws = sorted(sum(f * x for f, x in zip(factors, row))
                   for row in zip(*(draw for _, _, draw in strata)))
    lower = draws[(len(draws) - 1) // tail] * unit
    return dict(seeds=sum(n for n, _, _ in strata), estimate=float(point), lower=float(lower),
                confidence=1 - 1 / tail), point, lower


def _rates(games):
    return dict(games=len(games), score=50 * mean(x for x, _ in games.values()),
                cap_rate=100 * mean(cap for _, cap in games.values()))


def evaluate(panel, receipts, direct, *, samples=100_000, seed=0):
    if type(samples) is not int or samples <= 0 or type(seed) is not int:
        raise ValueError('positive bootstrap count and integer seed required')
    rng = random.Random(seed)
    latest, own, unknown = panel['latest'], panel['own'], panel['unknown']
    candidate, parent = map(_digest, (panel['candidate'], panel['parent']))
    incumbent = parent if panel.get('incumbent') is None else _digest(panel['incumbent'])
    opponents = panel['opponents']
    tokens = {**own, **dict.fromkeys(unknown, 'unknown'), latest: 'live/latest'}
    if (type(own) is not dict or type(unknown) is not list or type(opponents) is not list
            or any(type(w) is not str or not w for w in tokens)
            or len(own) != 9 or len(unknown) != 4 or len(tokens) != 14 or panel['excluded'] not in unknown
            or len(set(own.values())) != 9 or any(type(t) is not str or not t or t in ('unknown', 'live/latest') for t in own.values())
            or len(opponents) != 2 or len(set(opponents)) != 2 or candidate in (parent, incumbent)):
        raise ValueError('expected latest, nine own, four UNKNOWN including excluded, and two opponents')
    for opponent in opponents:
        if opponent != 'max_damage':
            _digest(opponent)
    rows, panels, identities = {}, {}, {}

    def check(receipt, duel=False):
        world = receipt['ruleset']
        actor, rival = receipt['candidate'], receipt['opponent']
        who = _digest(actor['archive_sha256'])
        other = rival if rival == 'max_damage' else _digest(rival['archive_sha256'])
        if world not in tokens or actor['conditioning_id'] != tokens[world]:
            raise ValueError('unexpected world or conditioning token')
        if duel:
            if (world, who, other) != (latest, candidate, incumbent) or rival['conditioning_id'] != tokens[latest]:
                raise ValueError('wrong direct duel')
        elif who not in (candidate, parent) or other not in opponents:
            raise ValueError('unregistered actor or opponent')
        for side in (actor, rival):
            if side == 'max_damage':
                continue
            identity = {k: v for k, v in side.items() if k != 'conditioning_id'}
            if (type(side.get('trained_from')) is not list
                    or identities.setdefault(side['archive_sha256'], identity) != identity):
                raise ValueError('missing lineage or inconsistent archive identity')
            if 'wise_ft' in side:
                provenance = side['wise_ft']
                base, child = provenance['parent'], provenance['child']
                if (provenance['kind'] != 'wise_ft_blend' or type(provenance['alpha']) is not float
                        or not 0 < provenance['alpha'] < 1 or side['trained_from'] != [base['identity']]
                        or child['declaration_sha256'] != side['declaration_sha256']
                        or child['checkpoint_sha256'] != side['checkpoint_sha256']
                        or _digest(child['archive_sha256']) == _digest(base['archive_sha256'])
                        or (side['archive_sha256'] == candidate and base['archive_sha256'] != parent)):
                    raise ValueError('inconsistent WiSE-FT lineage')
        key = (world, who, other)
        binding = (_digest(receipt['bank_sha256']), _digest(receipt['ruleset_sha256']),
                   receipt['first_cluster'], receipt['max_requests'])
        if not duel and panels.setdefault(world, binding) != binding:
            raise ValueError('bank, ruleset or request limit differs')
        if duel and binding[1] != panels[world][1]:
            raise ValueError('direct ruleset differs')
        return key, _games(receipt)

    for receipt in receipts:
        key, games = check(receipt)
        if key in rows:
            raise ValueError('duplicate panel')
        rows[key] = games, receipt['opponent']
    failures, worlds, strata, caps = [], {}, {}, {}

    def gate(name, passed):
        if not passed:
            failures.append(name)

    for world in sorted(tokens):
        breakdown = {}
        delta = Counter()
        cap = 0
        keys = None
        for other in opponents:
            if any((world, who, other) not in rows for who in (candidate, parent)):
                raise ValueError('missing paired evaluation')
            a, rival = rows[world, candidate, other]
            b, reference = rows[world, parent, other]
            if rival != reference or a.keys() != b.keys() or (keys is not None and keys != a.keys()):
                raise ValueError('mismatched seed, seat or opponent keys')
            keys = a.keys()
            for k in keys:
                delta[k[0]] += a[k][0] - b[k][0]
                cap += a[k][1] - b[k][1]
            breakdown[other] = dict(candidate=_rates(a), parent=_rates(b))
        values = [delta[k] for k in sorted(delta)]
        strata[world] = len(values), sum(values), _bootstrap(values, samples, rng)
        caps[world] = Fraction(100 * cap, 4 * len(values))
        info, _, lower = _summary([strata[world]], 8, 20 if world == latest else 260)
        rates = {role: mean(item[role]['cap_rate'] for item in breakdown.values())
                 for role in ('candidate', 'parent')}
        worlds[world] = dict(info, opponents=breakdown, cap_rates=rates, cap_increase=float(caps[world]))
        gate(world + '.score', lower > (Fraction(1, 4) if world == latest else -3))
        gate(world + '.caps', caps[world] < (Fraction(3, 10) if world == latest else Fraction(3, 4)))

    macros = {}
    for name, group, threshold in [('own', own, -65), ('unknown', unknown, -90)]:
        macros[name], _, lower = _summary([strata[w] for w in group], 8)
        gate(name, lower > Fraction(threshold, 100))
    history = sorted(set(tokens) - {latest})
    increase = mean(caps[w] for w in history)
    historical_rates = {role: mean(worlds[w]['cap_rates'][role] for w in history)
                        for role in ('candidate', 'parent')}
    gate('historical.caps', increase < Fraction(3, 10))
    _, games = check(direct, True)
    values = [games[k, 0][0] + games[k, 1][0] for k, seat in sorted(games) if seat == 0]
    duel, point, lower = _summary([(len(values), sum(values), _bootstrap(values, samples, rng))], 4)
    gate('direct.score', point >= Fraction(5025, 100))
    gate('direct.lower', lower > Fraction(495, 10))
    return dict(decision='REJECT' if failures else 'PROMOTE', failed_gates=failures, samples=samples, seed=seed,
                panel=panel, worlds=worlds, macros=macros, historical_cap_increase=float(increase),
                historical_cap_rates=historical_rates,
                worst_world=min(history, key=lambda w: worlds[w]['estimate']), direct=dict(duel, **_rates(games)))
