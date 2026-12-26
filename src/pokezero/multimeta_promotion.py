"""Paired promotion from complete mixture evaluation receipts.

The registered panel supplies latest (ruleset), own (ruleset -> format id),
unknown (four rulesets), excluded (one of those four), candidate and parent
(archive digests), opponents (two archive digests, with "max_damage" allowed only in diagnostics),
and optional incumbent (archive digest). Direct is a separate latest receipt.
Score differences and cap increases are percentage points. Direct scores
and absolute rates are percentages. Lower bounds use the empirical inverse CDF.
Confirmation is the default. confirm=False is for reduced tests only and can
return SYNTHETIC_PASS or REJECT. Each report cell names both its ruleset and token.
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
            or any(type(section.get(key, 0)) is not int or section.get(key, 0) != 0 for section in (receipt, receipt['result'])
                   for key in ('missing', 'refused', 'missing_games', 'refused_games'))):
        raise ValueError('unchecked bank or missing/refused games')
    n, limit = receipt['clusters'], receipt['max_requests']
    if (type(n) is not int or n <= 0 or type(limit) is not int or limit <= 0
            or type(receipt['result']['games']) is not int or len(receipt['games']) != 2*n or receipt['result']['games'] != 2*n):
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
    if not hasattr(rng, 'binomialvariate') or len(bins) * 8 > n:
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


INFERENCE = 'public_raw_greedy_float32'
LIVE = 'live/latest'
UNKNOWN = 'unknown'
REPLAY = {'gen3rb-2026-03', 'gen3rb-2026-08', 'gen3rb-2026-12'}


def _joint_bootstrap(columns, samples, rng):
    """Stratify seeds by which cells use them, including partially overlapping banks.

    Each resampled observation is a whole vector of paired cluster totals. Pack
    shifted totals into integer lanes wide enough that summing cannot carry into
    the next cell. A histogram then samples the joint distribution exactly.
    """
    membership = {}
    for cell, column in columns.items():
        for seed in column:
            membership.setdefault(seed, []).append(cell)
    groups = {}
    for seed, cells in membership.items():
        groups.setdefault(tuple(cells), []).append(seed)
    draws = {cell: [0] * samples for cell in columns}
    for cells, seeds in groups.items():
        n = len(seeds)
        # Each panel delta is in [-8, 8], and the duel total is in [0, 4].
        bits = (16 * n).bit_length()
        mask = (1 << bits) - 1
        vectors = [sum((columns[cell][seed] + 8) << (bits * i) for i, cell in enumerate(cells))
                   for seed in sorted(seeds)]
        totals = _bootstrap(vectors, samples, rng)
        for i, cell in enumerate(cells):
            shift = bits * i
            dest = draws[cell]
            for j, total in enumerate(totals):
                dest[j] += ((total >> shift) & mask) - 8 * n
    return {cell: (len(column), sum(column.values()), draws[cell]) for cell, column in columns.items()}


def _ancestor(item):
    if (type(item) is not dict or set(item) - {'pool_addressing'} !=
            {'run_id', 'pool_sha256', 'team_rows', 'declaration_identity'}):
        raise ValueError('invalid ancestor')
    for key in ('pool_sha256', 'declaration_identity'):
        _digest(item.get(key))
    rows = item.get('team_rows')
    if (type(item.get('run_id')) is not str or not item['run_id']
            or type(rows) is not list or len(rows) != 2 or any(type(x) is not int for x in rows)
            or not 0 <= rows[0] < rows[1] or item.get('pool_addressing', 'packed') != 'packed'):
        raise ValueError('invalid ancestor identity')


def _identity(side):
    for key in ('archive_sha256', 'checkpoint_sha256', 'declaration_sha256', 'runtime_sha256',
                'set_source_mixture_sha256', 'pool_sha256'):
        _digest(side.get(key))
    formats = side.get('trained_formats')
    lineage = side.get('trained_from')
    if (any(type(side.get(k)) is not str or not side[k] for k in ('run_id', 'plan_arm'))
            or 'conditioning_id' not in side
            or (side['conditioning_id'] is not None and
                (type(side['conditioning_id']) is not str or not side['conditioning_id']))
            or type(formats) is not list or not formats or any(type(t) is not str or not t for t in formats)
            or len(set(formats)) != len(formats) or type(lineage) is not list
            or (len(formats) == 1 and not lineage)):
        raise ValueError('incomplete actor identity or lineage')
    for item in lineage:
        _ancestor(item)
    if 'wise_ft' in side:
        provenance = side['wise_ft']
        base, child = provenance['parent'], provenance['child']
        for source in (base, child):
            _ancestor(source['identity'])
            for k in ('archive_sha256', 'checkpoint_sha256', 'declaration_sha256', 'runtime_sha256'):
                _digest(source.get(k))
        if (provenance['kind'] != 'wise_ft_blend' or type(provenance['alpha']) is not float
                or not 0 < provenance['alpha'] < 1 or lineage != [base['identity']]
                or any(child[k] != side[k] for k in ('declaration_sha256', 'runtime_sha256', 'plan_arm', 'checkpoint_sha256'))
                or any(child['identity'][k] != side[k] for k in ('run_id', 'pool_sha256'))
                or child.get('parent_checkpoint_sha256') != base['checkpoint_sha256']
                or side.get('archive_parent_checkpoint_sha256') != base['checkpoint_sha256']
                or child['archive_sha256'] == base['archive_sha256']):
            raise ValueError('inconsistent WiSE-FT lineage')


def evaluate(panel, receipts, direct, *, samples=100_000, seed=0, confirm=True):
    if type(samples) is not int or samples <= 0 or type(seed) is not int or type(confirm) is not bool:
        raise ValueError('positive bootstrap count, integer seed and boolean confirm required')
    if confirm and samples != 100_000:
        raise ValueError('confirmation requires 100000 bootstrap draws')
    latest, own, unknown = panel['latest'], panel['own'], panel['unknown']
    candidate, parent = map(_digest, (panel['candidate'], panel['parent']))
    incumbent = parent if panel.get('incumbent') is None else _digest(panel['incumbent'])
    opponents = panel['opponents']
    if (type(own) is not dict or type(unknown) is not list or type(opponents) is not list
            or any(type(w) is not str or not w for w in [*own, *unknown, latest])
            or len(own) != 9 or len(unknown) != 4 or len(set(unknown)) != 4
            or set(unknown) - own.keys() != {panel['excluded']} or latest in own or latest in unknown
            or (confirm and set(unknown) & own.keys() != REPLAY)
            or any(type(t) is not str or not t or t in (UNKNOWN, LIVE) for t in own.values())
            or len(set(own.values())) != 9 or len(opponents) != 2 or any(type(o) is not str for o in opponents)
            or len(set(opponents)) != 2
            or candidate in (parent, incumbent)):
        raise ValueError('expected nine own, three replay UNKNOWN, one excluded UNKNOWN, latest and two opponents')
    for opponent in opponents:
        if confirm and opponent == 'max_damage':
            raise ValueError('confirmation requires two registered actor opponents, excluding max_damage')
        if opponent != 'max_damage':
            _digest(opponent)
    latest_cell = (latest, LIVE)
    groups = dict(own=list(own.items()), unknown=[(w, UNKNOWN) for w in unknown])
    history = sorted(groups['own'] + groups['unknown'])
    cells = [*history, latest_cell]
    rows, panels, identities, rules, banks = {}, {}, {}, {}, {}
    evaluator = None

    def check(receipt, duel=False):
        nonlocal evaluator
        world = receipt['ruleset']
        actor, rival = receipt['candidate'], receipt['opponent']
        cell = (world, actor.get('conditioning_id'))
        if cell not in cells:
            raise ValueError('unexpected world or conditioning token')
        if receipt['max_requests'] != direct['max_requests']:
            raise ValueError('request cap differs between receipts')
        if confirm:
            if receipt['clusters'] != (8000 if cell == latest_cell else 4000):
                raise ValueError('wrong confirmation cluster count')
            if receipt['max_requests'] != 250 or receipt.get('inference') != INFERENCE:
                raise ValueError('wrong confirmation request cap or inference contract')
            commit = receipt.get('source_commit')
            if type(commit) is not str or not re.fullmatch('[0-9a-f]{40}', commit):
                raise ValueError('missing evaluator source commit')
            _digest(receipt.get('registration_sha256'))
            binding = (commit, receipt.get('code_fingerprint'))
            if evaluator is not None and binding != evaluator:
                raise ValueError('evaluator source differs')
            evaluator = binding
        for side in (actor, rival):
            if not confirm and side == 'max_damage':
                continue
            if type(side) is not dict:
                raise ValueError('expected a registered actor identity')
            _identity(side)
            identity = {k: v for k, v in side.items() if k != 'conditioning_id'}
            if identities.setdefault(side['archive_sha256'], identity) != identity:
                raise ValueError('inconsistent archive identity')
        who = actor['archive_sha256']
        other = rival if rival == 'max_damage' else rival['archive_sha256']
        if duel:
            if (cell, who, other) != (latest_cell, candidate, incumbent) or rival['conditioning_id'] != LIVE:
                raise ValueError('wrong direct duel')
        elif who not in (candidate, parent) or other not in opponents:
            raise ValueError('unregistered actor or opponent')
        rule = _digest(receipt['ruleset_sha256'])
        if rules.setdefault(world, rule) != rule:
            raise ValueError('ruleset differs across cells')
        start = receipt['first_cluster']
        if type(start) is not int or start < 0:
            raise ValueError('invalid bank slice')
        bank = (_digest(receipt['bank_sha256']), start, receipt['clusters'])
        if not duel and panels.setdefault(cell, bank) != bank:
            raise ValueError('bank differs')
        games = _games(receipt)
        seeds = frozenset(k for k, seat in games if seat == 0)
        if banks.setdefault(bank, seeds) != seeds:
            raise ValueError('mismatched seeds for bank slice')
        return (cell, who, other), games

    for receipt in receipts:
        key, games = check(receipt)
        if key in rows:
            raise ValueError('duplicate panel')
        rows[key] = games, receipt['opponent']
    _, games = check(direct, True)
    if confirm:
        if len({identities[o]['checkpoint_sha256'] for o in opponents if o in identities}) != 2:
            raise ValueError('confirmation requires distinct opponent checkpoints')
        trunk = identities.get(parent)
        child = identities[candidate]
        if (not trunk or trunk['trained_from'] or len(child['trained_from']) != 1
                or child['trained_from'][0] != trunk.get('ancestor_identity')
                or any(child['trained_from'][0][k] != trunk[k] for k in ('run_id', 'pool_sha256'))):
            raise ValueError('candidate lineage differs from parent comparator')
        # Earlier raw receipts could derive the cut solely from a replaceable launch.
        if child.get('archive_parent_checkpoint_sha256') != trunk['checkpoint_sha256']:
            raise ValueError('archive parent checkpoint differs from comparator or is missing')
        if 'wise_ft' not in child and child.get('parent_checkpoint_sha256') != trunk['checkpoint_sha256']:
            raise ValueError('candidate parent checkpoint differs from comparator')
    if 'wise_ft' in identities[candidate]:
        base = identities[candidate]['wise_ft']['parent']
        if (base['archive_sha256'] != parent or parent not in identities or identities[parent]['trained_from']
                or any(base[k] != identities[parent][k] for k in
                       ('checkpoint_sha256', 'declaration_sha256', 'runtime_sha256', 'plan_arm'))
                or any(base['identity'][k] != identities[parent][k] for k in ('run_id', 'pool_sha256'))):
            raise ValueError('WiSE-FT parent differs from comparator')
    failures, reports, columns, caps = [], {}, {}, {}

    def gate(name, passed):
        if not passed:
            failures.append(name)

    for cell in cells:
        breakdown = {}
        delta = Counter()
        cap = 0
        keys = None
        for other in opponents:
            if any((cell, who, other) not in rows for who in (candidate, parent)):
                raise ValueError('missing paired evaluation')
            a, rival = rows[cell, candidate, other]
            b, reference = rows[cell, parent, other]
            if rival != reference or a.keys() != b.keys() or (keys is not None and keys != a.keys()):
                raise ValueError('mismatched seed, seat or opponent keys')
            keys = a.keys()
            for k in keys:
                delta[k[0]] += a[k][0] - b[k][0]
                cap += a[k][1] - b[k][1]
            breakdown[other] = dict(candidate=_rates(a), parent=_rates(b))
        columns[cell] = delta
        caps[cell] = Fraction(100 * cap, 4 * len(delta))
        rates = {role: mean(item[role]['cap_rate'] for item in breakdown.values())
                 for role in ('candidate', 'parent')}
        reports[cell] = dict(ruleset=cell[0], conditioning_id=cell[1], opponents=breakdown,
                             cap_rates=rates, cap_increase=float(caps[cell]))

    columns['direct'] = {k: games[k, 0][0] + games[k, 1][0] for k, seat in games if seat == 0}
    strata = _joint_bootstrap(columns, samples, random.Random(seed))
    for cell in cells:
        live = cell == latest_cell
        info, _, lower = _summary([strata[cell]], 8, 20 if live else 260)
        reports[cell].update(info)
        name = '/'.join(cell)
        gate(name + '.score', lower > (Fraction(1, 4) if live else -3))
        gate(name + '.caps', caps[cell] < (Fraction(3, 10) if live else Fraction(3, 4)))

    macros = {}
    for name, threshold in [('own', -65), ('unknown', -90)]:
        macros[name], _, lower = _summary([strata[w] for w in groups[name]], 8)
        gate(name, lower > Fraction(threshold, 100))
    increase = mean(caps[w] for w in history)
    historical_rates = {role: mean(reports[w]['cap_rates'][role] for w in history)
                        for role in ('candidate', 'parent')}
    gate('historical.caps', increase < Fraction(3, 10))
    duel, point, lower = _summary([strata['direct']], 4)
    gate('direct.score', point >= Fraction(5025, 100))
    gate('direct.lower', lower > Fraction(495, 10))
    worst = min(history, key=lambda w: reports[w]['estimate'])
    decision = 'PROMOTE' if confirm else 'SYNTHETIC_PASS'
    return dict(decision='REJECT' if failures else decision, failed_gates=failures, samples=samples, seed=seed,
                panel=panel, cells=list(reports.values()), macros=macros, historical_cap_increase=float(increase),
                historical_cap_rates=historical_rates, worst_cell=dict(ruleset=worst[0], conditioning_id=worst[1]),
                direct=dict(duel, **_rates(games)))
