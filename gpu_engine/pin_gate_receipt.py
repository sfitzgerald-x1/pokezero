"""Shared closed schema for the random-play pin-move gate receipt (pokezero.pin_gate_receipt.v1).

Imported by both the producer (gpu_engine/pin_gate.py) and the declared-differences check
(scripts/check_declared_differences.py) so both share one definition. Pure stdlib only.
"""
from __future__ import annotations

import hashlib
import json
import math
import re

SCHEMA = 'pokezero.pin_gate_receipt.v1'
MIN_TRIGGERS = 20

CAUSE_IDS = (
    'pressure_sleep_talk',
    'white_herb_intimidate',
    'encore_slower_after_moved',
    'simultaneous_weather_switch_in',
    'forecast_vs_air_lock_double_faint',
    'spikes_ko_simultaneous_replacement',
    'knock_off_then_trick',
    'equal_speed_switch_in',
    'grudge_recoil_ko',
)
CAUSE_ID_SET = frozenset(CAUSE_IDS)

RECEIPT_KEYS = frozenset((
    'schema', 'source_commit', 'source_sha256', 'showdown_commit', 'pool_sha256',
    'format_id', 'protocol_completed', 'truncated', 'roster', 'pairs_expected',
    'pairs_completed', 'matched', 'mismatches', 'status_counts', 'causes',
    'equal_speed_order_counts', 'first_divergences',
))
ROSTER_KEYS = frozenset(('first_game', 'games', 'constructor_range'))
CAUSE_KEYS = frozenset(('random_triggers', 'directed_triggers', 'mismatches', 'checked'))
ORDER_COUNT_KEYS = frozenset(('p1_first', 'p2_first'))
FIRST_DIVERGENCE_KEYS = frozenset(('pair', 'step', 'field'))

REFUSED_STATUSES = frozenset(('HARNESS_ERROR', 'NO_REFERENCE_REQUEST', 'GPU_INVALID_ACTION'))

_STATUS_RE = re.compile(r'^[A-Z][A-Z0-9_]*$')
_MATCHED_TURN_RE = re.compile(r'^MATCHED_THROUGH_TURN[1-9][0-9]*$')
_HEX_RE = re.compile(r'^[0-9a-f]+$')
_WILDCARDS = ('*', '?')


class Refused(ValueError):
    """Input, declared list, or report is malformed, incomplete, truncated, or unadmitted."""


def exact_int(value):
    return type(value) is int


def exact_nonneg_int(value):
    return type(value) is int and value >= 0


def exact_pos_int(value):
    return type(value) is int and value > 0


def exact_bool(value):
    return type(value) is bool


def exact_hex(value, lengths=(64,)):
    return isinstance(value, str) and len(value) in lengths and bool(_HEX_RE.fullmatch(value))


def nonempty_str(value, *, stripped=False, no_wildcards=False):
    if not isinstance(value, str) or not value.strip():
        return False
    if stripped and value != value.strip():
        return False
    if no_wildcards and any(ch in value for ch in _WILDCARDS):
        return False
    return True


def check_exact_keys(mapping, expected, loc):
    if not isinstance(mapping, dict):
        raise Refused(f'{loc}: must be a JSON object')
    actual = set(mapping)
    if actual != expected:
        missing = sorted(expected - actual)
        extra = sorted(actual - expected)
        parts = []
        if missing:
            parts.append('missing keys: ' + ', '.join(missing))
        if extra:
            parts.append('unexpected keys: ' + ', '.join(extra))
        raise Refused(f'{loc}: ' + '; '.join(parts))


def reject_nonfinite_tree(value, loc='input'):
    if type(value) is float:
        if not math.isfinite(value):
            raise Refused(f'{loc}: non-finite float {value!r} is not admitted')
        return
    if isinstance(value, dict):
        for k, v in value.items():
            reject_nonfinite_tree(v, f'{loc}.{k}')
    elif isinstance(value, (list, tuple)):
        for idx, item in enumerate(value):
            reject_nonfinite_tree(item, f'{loc}[{idx}]')


def is_matched_status(status):
    return isinstance(status, str) and (status == 'MATCHED_TERMINAL' or bool(_MATCHED_TURN_RE.fullmatch(status)))


def combine_source_hashes(file_hashes):
    """Return a single 64-hex SHA-256 digest over a non-empty {relpath: sha256} map."""
    if not isinstance(file_hashes, dict) or not file_hashes:
        raise Refused('file_hashes must be a non-empty mapping of path -> 64-hex sha256')
    for path, digest in file_hashes.items():
        if not nonempty_str(path, stripped=True) or not exact_hex(digest, (64,)):
            raise Refused(f'invalid source hash entry ({path!r}: {digest!r})')
    payload = json.dumps(file_hashes, sort_keys=True, separators=(',', ':')).encode('utf-8')
    return hashlib.sha256(payload).hexdigest()


def validate_registered_range(registered_range, loc='registered_range'):
    if (not isinstance(registered_range, (list, tuple)) or len(registered_range) != 2
            or not exact_nonneg_int(registered_range[0]) or not exact_nonneg_int(registered_range[1])):
        raise Refused(f'{loc}: must be a 2-element [lo, hi] pair of non-negative integers')
    lo, hi = registered_range
    if not (0 <= lo < hi <= 2**32):
        raise Refused(f'{loc}: must satisfy 0 <= lo < hi <= 2^32, got [{lo}, {hi})')
    return lo, hi


def validate_receipt(data, *, expected_pairs, registered_range, source='random-play receipt'):
    """Validate a closed pokezero.pin_gate_receipt.v1 receipt and return observed divergences."""
    reject_nonfinite_tree(data, source)
    if not exact_pos_int(expected_pairs):
        raise Refused(f'{source}: expected_pairs must be a positive integer')
    reg_lo, reg_hi = validate_registered_range(registered_range, f'{source}: registered_range')
    check_exact_keys(data, RECEIPT_KEYS, source)
    if data['schema'] != SCHEMA:
        raise Refused(f'{source}: schema must be {SCHEMA!r}, got {data["schema"]!r}')
    for key, lengths in (('source_commit', (40, 64)), ('source_sha256', (64,)),
                         ('showdown_commit', (40, 64)), ('pool_sha256', (64,))):
        if not exact_hex(data[key], lengths):
            raise Refused(f'{source}: {key} must be a canonical lowercase hex digest')
    if not nonempty_str(data['format_id'], stripped=True):
        raise Refused(f'{source}: format_id must be a non-empty stripped string')
    if not exact_bool(data['protocol_completed']) or not data['protocol_completed']:
        raise Refused(f'{source}: protocol_completed must be exact true')
    if not exact_bool(data['truncated']) or data['truncated']:
        raise Refused(f'{source}: truncated must be exact false')

    roster = data['roster']
    check_exact_keys(roster, ROSTER_KEYS, f'{source}: roster')
    first_game, games = roster['first_game'], roster['games']
    if not exact_nonneg_int(first_game) or not exact_pos_int(games):
        raise Refused(f'{source}: roster.first_game must be >= 0 and roster.games must be > 0')
    if games != expected_pairs:
        raise Refused(f'{source}: roster.games={games} != expected_pairs={expected_pairs}')
    cr = roster['constructor_range']
    if not isinstance(cr, list):
        raise Refused(f'{source}: roster.constructor_range must be a 2-element list')
    lo, hi = validate_registered_range(cr, f'{source}: roster.constructor_range')
    if (lo, hi) != (reg_lo, reg_hi):
        raise Refused(f'{source}: roster.constructor_range=[{lo}, {hi}) != registered_range=[{reg_lo}, {reg_hi})')
    if 2 * (first_game + games) > hi - lo:
        raise Refused(f'{source}: roster teams 2*({first_game}+{games}) exceed range size {hi - lo}')

    pairs_expected, pairs_completed = data['pairs_expected'], data['pairs_completed']
    if not exact_pos_int(pairs_expected) or pairs_expected != expected_pairs:
        raise Refused(f'{source}: pairs_expected={pairs_expected!r} != expected_pairs={expected_pairs}')
    if not exact_pos_int(pairs_completed) or pairs_completed != pairs_expected:
        raise Refused(f'{source}: pairs_completed={pairs_completed!r} != pairs_expected={pairs_expected}')
    matched, mismatches = data['matched'], data['mismatches']
    if not exact_nonneg_int(matched) or not exact_nonneg_int(mismatches):
        raise Refused(f'{source}: matched and mismatches must be non-negative integers')
    if matched + mismatches != pairs_completed:
        raise Refused(f'{source}: matched ({matched}) + mismatches ({mismatches}) != pairs_completed ({pairs_completed})')

    sc = data['status_counts']
    if not isinstance(sc, dict) or not sc:
        raise Refused(f'{source}: status_counts must be a non-empty object')
    sc_total = sc_matched = sc_nonmatched = 0
    for status, count in sc.items():
        if not isinstance(status, str) or not _STATUS_RE.fullmatch(status):
            raise Refused(f'{source}: status_counts has malformed status {status!r}')
        if not exact_nonneg_int(count):
            raise Refused(f'{source}: status_counts[{status!r}] must be a non-negative integer')
        if status in REFUSED_STATUSES and count > 0:
            raise Refused(f'{source}: status_counts records refused status {status!r}')
        sc_total += count
        if is_matched_status(status):
            sc_matched += count
        else:
            sc_nonmatched += count
    if sc_total != pairs_completed or sc_matched != matched or sc_nonmatched != mismatches:
        raise Refused(f'{source}: status_counts disagrees with pairs_completed/matched/mismatches')

    causes = data['causes']
    check_exact_keys(causes, CAUSE_ID_SET, f'{source}: causes')
    cause_mismatches_total = 0
    for cid in CAUSE_IDS:
        loc = f'{source}: causes.{cid}'
        entry = causes[cid]
        check_exact_keys(entry, CAUSE_KEYS, loc)
        rt, dt, mm, chk = entry['random_triggers'], entry['directed_triggers'], entry['mismatches'], entry['checked']
        if not (exact_nonneg_int(rt) and exact_nonneg_int(dt) and exact_nonneg_int(mm)):
            raise Refused(f'{loc}: trigger and mismatch counts must be non-negative integers')
        if not exact_bool(chk) or chk is not ((rt + dt) >= MIN_TRIGGERS):
            raise Refused(f'{loc}: checked={chk!r} disagrees with total triggers {rt + dt} (min {MIN_TRIGGERS})')
        cause_mismatches_total += mm
    if cause_mismatches_total > mismatches:
        raise Refused(f'{source}: sum(causes.*.mismatches)={cause_mismatches_total} exceeds mismatches={mismatches}')

    oc = data['equal_speed_order_counts']
    check_exact_keys(oc, ORDER_COUNT_KEYS, f'{source}: equal_speed_order_counts')
    if not exact_nonneg_int(oc['p1_first']) or not exact_nonneg_int(oc['p2_first']):
        raise Refused(f'{source}: equal_speed_order_counts values must be non-negative integers')
    eq = causes['equal_speed_switch_in']
    if oc['p1_first'] + oc['p2_first'] != eq['random_triggers'] + eq['directed_triggers']:
        raise Refused(f'{source}: equal_speed_order_counts sum disagrees with equal_speed_switch_in total triggers')

    entries = data['first_divergences']
    if not isinstance(entries, list):
        raise Refused(f'{source}: first_divergences must be a list')
    observed = []
    seen_pair_field = set()
    pair_step = {}
    for index, item in enumerate(entries):
        loc = f'{source}: first_divergences[{index}]'
        check_exact_keys(item, FIRST_DIVERGENCE_KEYS, loc)
        pair, step, field = item['pair'], item['step'], item['field']
        if not exact_nonneg_int(pair) or not (first_game <= pair < first_game + games):
            raise Refused(f'{loc}: pair {pair!r} is outside roster [{first_game}, {first_game + games})')
        if not exact_nonneg_int(step):
            raise Refused(f'{loc}: step must be a non-negative integer')
        if not nonempty_str(field, stripped=True, no_wildcards=True):
            raise Refused(f'{loc}: field must be a non-empty exact field string')
        if (pair, field) in seen_pair_field:
            raise Refused(f'{loc}: duplicate first_divergence for pair={pair}, field={field!r}')
        seen_pair_field.add((pair, field))
        if pair in pair_step and pair_step[pair] != step:
            raise Refused(f'{loc}: pair {pair} has conflicting first-divergence steps ({pair_step[pair]} vs {step})')
        pair_step[pair] = step
        observed.append(((pair, step, field), dict(pair=pair, step=step, field=field)))

    if len(pair_step) != mismatches:
        raise Refused(f'{source}: distinct diverging pairs ({len(pair_step)}) != mismatches ({mismatches})')
    return observed


def make_receipt(
    *,
    source_commit,
    source_sha256,
    showdown_commit,
    pool_sha256,
    format_id,
    first_game,
    games,
    constructor_range,
    status_counts,
    causes,
    equal_speed_order_counts,
    first_divergences,
):
    """Build and validate a closed pokezero.pin_gate_receipt.v1 receipt."""
    sc = dict(status_counts)
    matched = sum(v for k, v in sc.items() if exact_nonneg_int(v) and is_matched_status(k))
    mismatches = sum(v for k, v in sc.items() if exact_nonneg_int(v) and not is_matched_status(k))
    norm_causes = {}
    check_exact_keys(causes, CAUSE_ID_SET, 'causes')
    for cid in CAUSE_IDS:
        c = causes[cid]
        if not isinstance(c, dict) or set(c) not in (CAUSE_KEYS, CAUSE_KEYS - {'checked'}):
            check_exact_keys(c, CAUSE_KEYS, f'causes.{cid}')
        rt, dt, mm = c['random_triggers'], c['directed_triggers'], c['mismatches']
        chk = c['checked'] if 'checked' in c else (exact_nonneg_int(rt) and exact_nonneg_int(dt) and (rt + dt) >= MIN_TRIGGERS)
        norm_causes[cid] = dict(random_triggers=rt, directed_triggers=dt, mismatches=mm, checked=chk)
    cr = list(constructor_range)
    receipt = dict(
        schema=SCHEMA,
        source_commit=source_commit,
        source_sha256=source_sha256,
        showdown_commit=showdown_commit,
        pool_sha256=pool_sha256,
        format_id=format_id,
        protocol_completed=True,
        truncated=False,
        roster=dict(first_game=first_game, games=games, constructor_range=cr),
        pairs_expected=games,
        pairs_completed=games,
        matched=matched,
        mismatches=mismatches,
        status_counts=sc,
        causes=norm_causes,
        equal_speed_order_counts=dict(equal_speed_order_counts),
        first_divergences=[dict(item) for item in first_divergences],
    )
    validate_receipt(receipt, expected_pairs=games, registered_range=cr)
    return receipt
