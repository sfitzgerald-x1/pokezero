#!/usr/bin/env python3
"""Check comparison tool outputs against a committed named list of declared differences.

Standalone fail-closed policy check: reads outputs produced by unmodified, compare-only
tools and fails (exit 1) on any observed difference not explicitly named in the committed
declared-differences file, or on any unused required declaration. No policy is placed
inside any comparison tool. The script refuses (exit 2) whenever it cannot prove it saw
everything: it never infers "no differences" from an incomplete, truncated, contradictory,
or unfamiliar input.

Modes and mandatory legs (``--mode``):
- ``full`` (default): all four legs are mandatory, exactly one report per leg, duplicates
  rejected before matching:
  1. ``--table-gate-leaves``: leg 1 differing-leaf report (``pokezero.table-gate.report``
     from ``gpu_engine/table_gate_rule.py`` / ``table_gate_tables.py``).
  2. ``--table-gate-encoding``: leg 2 encoding comparison report (``pokezero.table_gate.v1``
     from ``gpu_engine/table_gate.py``).
  3. ``--engine-tables``: uncapped engine-tables leaf comparison report
     (``pokezero.engine-tables.comparison.v1`` wrapping
     ``gpu_engine/constructor_worlds.py:tables_differences``).
  4. ``--random-play``: random-play receipt (``pokezero.gpu_fidelity_trace.v1`` from
     ``gpu_engine/fidelity.py`` or compact ``pokezero.random_play_receipt.v1``), paired
     with mandatory ``--expected-pairs N``.
- ``tables-only``: ``table_gate_leaves``, ``table_gate_channels``, ``engine_tables`` (no
  ``--random-play`` or ``--expected-pairs``).
- ``random-play-only``: ``random_play`` with mandatory ``--expected-pairs N`` (no table
  legs).

Encoding declarations (``table_gate_channels``):
The named unit for leg 2 is the CHANNEL, because the producer caps located examples per
channel (``gpu_engine/table_gate.py:766-782``) and cannot give exhaustive field coverage,
and the ``structure`` channel combines six outputs (``token_type_ids``, ``attention_mask``,
``legal_action_mask``, ``switch_targets``, ``move_targets``, ``error``;
``gpu_engine/table_gate.py:44-47``). Plainly: a declared channel authorises a change to
any output in that channel. Field-level naming is not promised for leg 2; every channel's
outputs are listed in the receipt.

Unused declarations:
An unused declaration fails by default (exit 1). An entry may be marked optional only per
entry (``"optional": true`` with a non-empty ``"optional_reason"``); the receipt lists
every optional entry and whether it was observed.

Exit codes:
- 0: all required legs admitted and verified complete, every observed difference named,
  and every required declaration observed.
- 1: at least one unnamed difference or unused required declaration.
- 2: refused or failed for any reason (missing/extra/duplicate leg, malformed declared
  list, unknown field, contradictory/truncated/incomplete report, non-finite number
  including overflowing floats such as ``1e999``, wrong boolean type such as ``1``,
  missing file, bad arguments, existing ``--json`` output, any exception).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sys

DECLARED_SCHEMA = 'pokezero.declared-differences.v1'
RESULT_SCHEMA = 'pokezero.declared-differences-check.v1'
TABLE_GATE_REPORT_SCHEMA = 'pokezero.table-gate.report'
TABLE_GATE_ENCODING_SCHEMA = 'pokezero.table_gate.v1'
ENGINE_TABLES_SCHEMA = 'pokezero.engine-tables.comparison.v1'
FIDELITY_TRACE_SCHEMA = 'pokezero.gpu_fidelity_trace.v1'
COMPACT_RANDOM_PLAY_SCHEMA = 'pokezero.random_play_receipt.v1'

ENCODING_CHANNEL_POLICY = 'a declared channel authorises a change to any output in that channel'
ENCODING_CHANNEL_OUTPUTS = {
    'categorical_ids': ('categorical_ids',),
    'numeric_features': ('numeric_features',),
    'structure': ('token_type_ids', 'attention_mask', 'legal_action_mask',
                  'switch_targets', 'move_targets', 'error'),
    'calc_features': (
        "['cell_mine']", "['cell_theirs']", "['field']",
        "['index']['action_move']", "['index']['action_ok']",
        "['index']['has_opp_active']", "['index']['has_own_active']",
        "['index']['opp_active']", "['index']['own_active']",
        "['index']['switch_ok']", "['index']['switch_own']",
        "['mine']", "['mon']", "['mon_present']", "['move_desc']",
        "['pair']", "['pair_present']", "['theirs']",
    ),
    'policy_logits': ('policy_logits',),
    'value': ('value',),
    'value_logits': ('value_logits',),
}

SECTIONS = ('table_gate_leaves', 'table_gate_channels', 'engine_tables', 'random_play')
SECTION_SET = frozenset(SECTIONS)

MODES = {
    'full': ('table_gate_leaves', 'table_gate_channels', 'engine_tables', 'random_play'),
    'tables-only': ('table_gate_leaves', 'table_gate_channels', 'engine_tables'),
    'random-play-only': ('random_play',),
}

DECLARED_KEYS = frozenset(('schema', 'change', 'declared'))

TABLE_GATE_FAMILIES = frozenset(('observation', 'calculator', 'binding'))
TABLE_GATE_LEAVES_KEYS = frozenset((
    'schema', 'profile', 'manifest_version', 'commits', 'trees', 'folder_trees', 'submodules',
    'simulator', 'leaves', 'bytes', 'differing_leaves', 'identical', 'families', 'k1',
    'differing', 'examples', 'differences', 'measured', 'shapes',
))
_FAMILY_KEYS = frozenset(('leaves', 'bytes', 'differing_leaves', 'differing_bytes'))
_K1_KEYS = frozenset(('leaves', 'rows', 'bytes', 'differing_leaves', 'differing_bytes'))
_DIFFERING_LEAF_KEYS = frozenset(('family', 'path', 'kinds', 'differing_bytes', 'base_shape', 'head_shape'))
_EXAMPLE_LEAF_KEYS = frozenset(('family', 'path', 'kinds', 'differing_bytes', 'entry', 'base', 'head'))
_SIDES = frozenset(('base', 'head'))

TABLE_GATE_ENCODING_KEYS = frozenset((
    'schema', 'profile', 'states', 'bytes_compared', 'differing_bytes',
    'channels', 'differences', 'census',
))
_ENCODING_CHANNEL_KEYS = frozenset(('bytes', 'differing_bytes', 'differing_states'))
_ENCODING_DIFF_KEYS = frozenset(('channel', 'field', 'state', 'game', 'step', 'seat', 'position', 'a', 'b'))
TABLE_GATE_PROFILE_CHANNELS = {
    'encoder-only': frozenset(('categorical_ids', 'numeric_features', 'structure')),
    'complete': frozenset(('categorical_ids', 'numeric_features', 'structure', 'calc_features',
                           'policy_logits', 'value', 'value_logits')),
}
ALL_TABLE_GATE_CHANNELS = TABLE_GATE_PROFILE_CHANNELS['complete']

ENGINE_TABLES_KEYS = frozenset((
    'schema', 'entries_base', 'entries_head', 'base_digest', 'head_digest',
    'equal', 'uncapped', 'truncated', 'limit', 'differences',
))
_ENGINE_DIFF_OBJ_KEYS = frozenset(('path', 'kind', 'detail'))
_ENGINE_INCOMPLETE_KINDS = frozenset(('structure_break', 'present_on_one_side_only'))

FIDELITY_TRACE_KEYS = frozenset((
    'schema', 'source_commit', 'source_sha256', 'pool_sha256', 'roster', 'format', 'format_id',
    'chance_tape_schema', 'ordinary_turn_cap', 'request_cap', 'action_law', 'chance', 'scope',
    'jax', 'backend', 'protocol_completed', 'status_counts', 'rows', 'matched',
    'remaining_or_nonmatched', 'upper_nonmatch_fraction', 'gate',
))
_FIDELITY_ROW_REQUIRED_KEYS = frozenset(('game_id', 'team_ids', 'steps', 'status', 'first_divergence', 'gpu_ordinary_turns'))
_FIDELITY_ROW_OPTIONAL_KEYS = frozenset(('initial_chance_audit', 'pre_boundary', 'post_boundary', 'native_log_tail', 'error', 'close_error'))
_FIDELITY_ROW_ALLOWED_KEYS = _FIDELITY_ROW_REQUIRED_KEYS | _FIDELITY_ROW_OPTIONAL_KEYS

COMPACT_RANDOM_PLAY_KEYS = frozenset((
    'schema', 'protocol_completed', 'truncated', 'games', 'matched', 'mismatches',
    'status_counts', 'first_divergences',
))
_COMPACT_ENTRY_FD_KEYS = frozenset(('game_id', 'status', 'first_divergence'))
_COMPACT_ENTRY_FIELD_KEYS = frozenset(('game_id', 'status', 'field'))
_FD_ITEM_FULL_KEYS = frozenset(('field', 'showdown', 'gpu'))
_FD_ITEM_SHORT_KEYS = frozenset(('field',))

MATCHED_STATUSES = frozenset(('MATCHED_TERMINAL', 'MATCHED_THROUGH_TURN20', 'MATCHED'))
REFUSED_STATUSES = frozenset(('HARNESS_ERROR',))
FIELD_REQUIRED_STATUSES = frozenset(('STATE_MISMATCH', 'LEGAL_ACTION_MISMATCH',
                                     'INITIAL_CONTRACT_MISMATCH', 'TERMINAL_MISMATCH'))

_STATUS_RE = re.compile(r'^[A-Z][A-Z0-9_]*$')
_HEX_RE = re.compile(r'^[0-9a-f]+$')
_WILDCARDS = ('*', '?')


class Refused(ValueError):
    """Input, declared list, or report is malformed, incomplete, truncated, or unadmitted."""


# ------------------------------------------------------------------------------------------------ JSON / primitive guards

def _exact_int(value):
    return type(value) is int


def _exact_nonneg_int(value):
    return type(value) is int and value >= 0


def _exact_pos_int(value):
    return type(value) is int and value > 0


def _exact_bool(value):
    return type(value) is bool


def _exact_hex(value, lengths=(64,)):
    return isinstance(value, str) and len(value) in lengths and bool(_HEX_RE.fullmatch(value))


def _nonempty_str(value, *, stripped=False, no_wildcards=False):
    if not isinstance(value, str) or not value.strip():
        return False
    if stripped and value != value.strip():
        return False
    if no_wildcards and any(ch in value for ch in _WILDCARDS):
        return False
    return True


def _check_exact_keys(mapping, expected, loc):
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


def _reject_duplicate_keys(pairs):
    out = {}
    for key, value in pairs:
        if key in out:
            raise Refused(f'duplicate JSON key {key!r}')
        out[key] = value
    return out


def _reject_nonfinite(token):
    raise Refused(f'non-finite JSON constant {token!r} is not admitted')


def _parse_finite_float(token):
    value = float(token)
    if not math.isfinite(value):
        raise Refused(f'non-finite JSON float {token!r} is not admitted')
    return value


def _reject_nonfinite_tree(value, loc='input'):
    """Refuse any NaN, Infinity, or -Infinity anywhere inside an in-memory JSON-like tree."""
    if type(value) is float:
        if not math.isfinite(value):
            raise Refused(f'{loc}: non-finite float {value!r} is not admitted')
        return
    if isinstance(value, dict):
        for k, v in value.items():
            _reject_nonfinite_tree(v, f'{loc}.{k}')
    elif isinstance(value, (list, tuple)):
        for idx, item in enumerate(value):
            _reject_nonfinite_tree(item, f'{loc}[{idx}]')


def parse_json_text(text, what='JSON'):
    """Parse a strict JSON object from text: rejects duplicate keys and any non-finite float (incl. 1e999)."""
    try:
        data = json.loads(
            text,
            object_pairs_hook=_reject_duplicate_keys,
            parse_constant=_reject_nonfinite,
            parse_float=_parse_finite_float,
        )
    except Refused:
        raise
    except (json.JSONDecodeError, ValueError) as error:
        raise Refused(f'malformed JSON in {what}: {error}') from error
    if not isinstance(data, dict):
        raise Refused(f'{what} must contain a JSON object')
    return data


def load_json_file(path, what):
    """Read and parse a JSON object from ``path``, returning (data, sha256_hex)."""
    p = Path(path)
    if not p.is_file():
        raise Refused(f'{what} file not found: {p}')
    try:
        raw = p.read_bytes()
    except OSError as error:
        raise Refused(f'cannot read {what} file {p}: {error}') from error
    digest = hashlib.sha256(raw).hexdigest()
    try:
        text = raw.decode('utf-8')
    except UnicodeDecodeError as error:
        raise Refused(f'non-UTF-8 bytes in {what} file {p}: {error}') from error
    data = parse_json_text(text, f'{what} file {p}')
    return data, digest


# ------------------------------------------------------------------------------------------------ declared list

def _extract_optional(entry, base_keys, loc):
    """Validate optional/optional_reason keys alongside exact ``base_keys``; return (optional_bool, optional_reason_or_None)."""
    keys = set(entry)
    if keys == base_keys:
        return False, None
    if keys == base_keys | {'optional'}:
        opt = entry['optional']
        if not _exact_bool(opt):
            raise Refused(f'{loc}: optional must be a boolean')
        if opt:
            raise Refused(f'{loc}: optional=true requires a non-empty optional_reason')
        return False, None
    if keys == base_keys | {'optional', 'optional_reason'}:
        opt = entry['optional']
        reason = entry['optional_reason']
        if not _exact_bool(opt):
            raise Refused(f'{loc}: optional must be a boolean')
        if not opt:
            raise Refused(f'{loc}: optional_reason is only permitted when optional is true')
        if not _nonempty_str(reason):
            raise Refused(f'{loc}: optional_reason must be a non-empty string')
        return True, reason
    _check_exact_keys(entry, base_keys, loc)
    return False, None  # unreachable


def validate_declared(data, source='declared list'):
    """Validate a committed declared-differences object; return normalized structure or raise Refused."""
    _reject_nonfinite_tree(data, source)
    if not isinstance(data, dict):
        raise Refused(f'{source}: must be a JSON object')
    _check_exact_keys(data, DECLARED_KEYS, source)
    if data['schema'] != DECLARED_SCHEMA:
        raise Refused(f'{source}: schema must be {DECLARED_SCHEMA!r}, got {data["schema"]!r}')
    if not _nonempty_str(data['change']):
        raise Refused(f'{source}: change must be a non-empty string')
    declared = data['declared']
    if not isinstance(declared, dict):
        raise Refused(f'{source}: declared must be a JSON object')
    unknown = sorted(set(declared) - SECTION_SET)
    if unknown:
        raise Refused(f'{source}: unknown declared section(s): ' + ', '.join(unknown))

    normalized = {section: {} for section in SECTIONS}

    for section, items in declared.items():
        if not isinstance(items, list):
            raise Refused(f'{source}: declared.{section} must be a list')
        for index, entry in enumerate(items):
            loc = f'{source}: declared.{section}[{index}]'
            if not isinstance(entry, dict):
                raise Refused(f'{loc} must be a JSON object')
            if section == 'table_gate_leaves':
                opt, opt_reason = _extract_optional(entry, {'family', 'path', 'reason'}, loc)
                family, path, reason = entry['family'], entry['path'], entry['reason']
                if not isinstance(family, str) or family not in TABLE_GATE_FAMILIES:
                    raise Refused(f'{loc}: family must be one of {sorted(TABLE_GATE_FAMILIES)}, got {family!r}')
                if not _nonempty_str(path, stripped=True, no_wildcards=True):
                    raise Refused(f'{loc}: path must be a non-empty exact leaf path without wildcards')
                if not _nonempty_str(reason):
                    raise Refused(f'{loc}: reason must be a non-empty string')
                key = (family, path)
                record = dict(family=family, path=path, reason=reason, optional=opt)
            elif section == 'table_gate_channels':
                opt, opt_reason = _extract_optional(entry, {'channel', 'reason'}, loc)
                channel, reason = entry['channel'], entry['reason']
                if not isinstance(channel, str) or channel not in ALL_TABLE_GATE_CHANNELS:
                    raise Refused(f'{loc}: channel must be one of {sorted(ALL_TABLE_GATE_CHANNELS)}, got {channel!r}')
                if not _nonempty_str(reason):
                    raise Refused(f'{loc}: reason must be a non-empty string')
                key = (channel,)
                record = dict(channel=channel, reason=reason, optional=opt)
            elif section == 'engine_tables':
                opt, opt_reason = _extract_optional(entry, {'path', 'reason'}, loc)
                path, reason = entry['path'], entry['reason']
                if not _nonempty_str(path, stripped=True, no_wildcards=True) or ': ' in path:
                    raise Refused(f'{loc}: path must be a non-empty exact table leaf path without wildcards or ": "')
                if not _nonempty_str(reason):
                    raise Refused(f'{loc}: reason must be a non-empty string')
                key = (path,)
                record = dict(path=path, reason=reason, optional=opt)
            elif section == 'random_play':
                opt, opt_reason = _extract_optional(entry, {'game_id', 'status', 'field', 'reason'}, loc)
                game_id, status, field, reason = entry['game_id'], entry['status'], entry['field'], entry['reason']
                if not _exact_nonneg_int(game_id):
                    raise Refused(f'{loc}: game_id must be a non-negative integer')
                if not isinstance(status, str) or not _STATUS_RE.fullmatch(status):
                    raise Refused(f'{loc}: status must be an uppercase status identifier, got {status!r}')
                if status in MATCHED_STATUSES:
                    raise Refused(f'{loc}: matched status {status!r} cannot be declared as a difference')
                if status in REFUSED_STATUSES:
                    raise Refused(f'{loc}: refused status {status!r} cannot be declared away')
                if field is None:
                    if status in FIELD_REQUIRED_STATUSES:
                        raise Refused(f'{loc}: status {status!r} requires a non-null field')
                elif not _nonempty_str(field, stripped=True, no_wildcards=True):
                    raise Refused(f'{loc}: field must be null or a non-empty exact field name without wildcards')
                if not _nonempty_str(reason):
                    raise Refused(f'{loc}: reason must be a non-empty string')
                key = (game_id, status, field)
                record = dict(game_id=game_id, status=status, field=field, reason=reason, optional=opt)
            else:
                raise Refused(f'{loc}: unsupported section {section!r}')

            if opt:
                record['optional_reason'] = opt_reason
            if key in normalized[section]:
                raise Refused(f'{loc}: duplicate declaration for {key!r}')
            normalized[section][key] = record

    return dict(schema=data['schema'], change=data['change'], declared=normalized)


# ------------------------------------------------------------------------------------------------ leg 1: table gate leaves

def _check_side_ids(value, loc, *, nested=False):
    if not isinstance(value, dict):
        raise Refused(f'{loc}: must be an object')
    _check_exact_keys(value, _SIDES, loc)
    for side in ('base', 'head'):
        v = value[side]
        if nested:
            if not isinstance(v, dict) or not all(_nonempty_str(k) and _exact_hex(i, (40, 64)) for k, i in v.items()):
                raise Refused(f'{loc}.{side}: must map non-empty names to canonical hex ids')
        elif not _exact_hex(v, (40, 64)):
            raise Refused(f'{loc}.{side}: must be a canonical 40- or 64-hex id')


def parse_table_gate_leaves(data, source='table-gate leaves report'):
    """Validate a closed leg-1 table gate report (pokezero.table-gate.report) and extract observed differing leaves."""
    _reject_nonfinite_tree(data, source)
    if not isinstance(data, dict):
        raise Refused(f'{source}: must be a JSON object')
    _check_exact_keys(data, TABLE_GATE_LEAVES_KEYS, source)
    if data['schema'] != TABLE_GATE_REPORT_SCHEMA:
        raise Refused(f'{source}: expected schema={TABLE_GATE_REPORT_SCHEMA!r}, got {data["schema"]!r}')
    if data['profile'] != 'tables':
        raise Refused(f'{source}: expected profile="tables", got {data["profile"]!r}')
    if not _exact_pos_int(data['manifest_version']):
        raise Refused(f'{source}: manifest_version must be a positive integer')

    _check_side_ids(data['commits'], f'{source}: commits')
    _check_side_ids(data['trees'], f'{source}: trees')
    _check_side_ids(data['folder_trees'], f'{source}: folder_trees', nested=True)
    _check_side_ids(data['submodules'], f'{source}: submodules', nested=True)
    sim = data['simulator']
    if not isinstance(sim, dict):
        raise Refused(f'{source}: simulator must be an object')
    _check_exact_keys(sim, {'commit'}, f'{source}: simulator')
    if not _exact_hex(sim['commit'], (40, 64)):
        raise Refused(f'{source}: simulator.commit must be a canonical hex id')

    for key in ('leaves', 'bytes'):
        if not _exact_pos_int(data[key]):
            raise Refused(f'{source}: {key} must be a positive integer')
    if not _exact_nonneg_int(data['differing_leaves']):
        raise Refused(f'{source}: differing_leaves must be a non-negative integer')
    if not _exact_bool(data['identical']):
        raise Refused(f'{source}: identical must be a boolean')
    if data['identical'] is not (data['differing_leaves'] == 0):
        raise Refused(f'{source}: identical={data["identical"]!r} disagrees with differing_leaves={data["differing_leaves"]}')
    if not _exact_nonneg_int(data['examples']):
        raise Refused(f'{source}: examples must be a non-negative integer')

    # measured and shapes (exact closed families, positive leaf byte counts and shapes)
    measured = data['measured']
    shapes = data['shapes']
    if not isinstance(measured, dict) or not isinstance(shapes, dict):
        raise Refused(f'{source}: measured and shapes must be objects')
    _check_exact_keys(measured, TABLE_GATE_FAMILIES, f'{source}: measured')
    _check_exact_keys(shapes, TABLE_GATE_FAMILIES, f'{source}: shapes')
    measured_leaves_total = measured_bytes_total = 0
    for family in TABLE_GATE_FAMILIES:
        mf, sf = measured[family], shapes[family]
        if not isinstance(mf, dict) or not isinstance(sf, dict) or not mf:
            raise Refused(f'{source}: measured.{family} and shapes.{family} must be non-empty objects')
        if set(mf) != set(sf):
            raise Refused(f'{source}: measured.{family} and shapes.{family} leaf sets disagree')
        for leaf_path, bcount in mf.items():
            if not _nonempty_str(leaf_path, stripped=True):
                raise Refused(f'{source}: measured.{family} contains invalid leaf path {leaf_path!r}')
            if not _exact_pos_int(bcount):
                raise Refused(f'{source}: measured.{family}[{leaf_path!r}] must be a positive integer')
            sh = sf[leaf_path]
            if not isinstance(sh, list) or not all(_exact_pos_int(n) for n in sh):
                raise Refused(f'{source}: shapes.{family}[{leaf_path!r}] must be a list of positive integers')
            measured_leaves_total += 1
            measured_bytes_total += bcount

    families = data['families']
    if not isinstance(families, dict):
        raise Refused(f'{source}: families must be an object')
    _check_exact_keys(families, TABLE_GATE_FAMILIES, f'{source}: families')
    fam_leaves = fam_bytes = fam_diff_leaves = 0
    for family in TABLE_GATE_FAMILIES:
        entry = families[family]
        if not isinstance(entry, dict):
            raise Refused(f'{source}: families.{family} must be an object')
        _check_exact_keys(entry, _FAMILY_KEYS, f'{source}: families.{family}')
        for k in _FAMILY_KEYS:
            if not _exact_nonneg_int(entry[k]):
                raise Refused(f'{source}: families.{family}.{k} must be a non-negative integer')
        if entry['leaves'] != len(measured[family]) or entry['bytes'] != sum(measured[family].values()):
            raise Refused(f'{source}: families.{family} totals disagree with measured.{family}')
        if entry['differing_leaves'] > entry['leaves'] or entry['differing_bytes'] > entry['bytes']:
            raise Refused(f'{source}: families.{family} differing count exceeds total')
        if (entry['differing_leaves'] == 0) != (entry['differing_bytes'] == 0):
            raise Refused(f'{source}: families.{family} differing_leaves and differing_bytes disagree on zero')
        fam_leaves += entry['leaves']
        fam_bytes += entry['bytes']
        fam_diff_leaves += entry['differing_leaves']
    if (fam_leaves != data['leaves'] or fam_bytes != data['bytes']
            or fam_diff_leaves != data['differing_leaves']
            or measured_leaves_total != data['leaves'] or measured_bytes_total != data['bytes']):
        raise Refused(f'{source}: family/measured totals disagree with top-level totals')

    k1 = data['k1']
    if not isinstance(k1, dict):
        raise Refused(f'{source}: k1 must be an object')
    _check_exact_keys(k1, _K1_KEYS, f'{source}: k1')
    for k in _K1_KEYS:
        if not _exact_nonneg_int(k1[k]):
            raise Refused(f'{source}: k1.{k} must be a non-negative integer')
    if k1['differing_leaves'] > data['differing_leaves'] or k1['differing_bytes'] > data['bytes']:
        raise Refused(f'{source}: k1 differing counts exceed totals')
    if (k1['differing_leaves'] == 0) != (k1['differing_bytes'] == 0):
        raise Refused(f'{source}: k1 differing_leaves and differing_bytes disagree on zero')

    differing = data['differing']
    if not isinstance(differing, list):
        raise Refused(f'{source}: differing must be a list')
    if len(differing) != data['differing_leaves']:
        raise Refused(f'{source}: len(differing)={len(differing)} != differing_leaves={data["differing_leaves"]}')

    observed = []
    seen = set()
    by_family_leaves = {f: 0 for f in TABLE_GATE_FAMILIES}
    by_family_bytes = {f: 0 for f in TABLE_GATE_FAMILIES}
    for index, item in enumerate(differing):
        loc = f'{source}: differing[{index}]'
        if not isinstance(item, dict):
            raise Refused(f'{loc} must be an object')
        _check_exact_keys(item, _DIFFERING_LEAF_KEYS, loc)
        family, path, kinds, diff_bytes = item['family'], item['path'], item['kinds'], item['differing_bytes']
        if not isinstance(family, str) or family not in TABLE_GATE_FAMILIES:
            raise Refused(f'{loc}: invalid family {family!r}')
        if not _nonempty_str(path, stripped=True) or path not in measured[family]:
            raise Refused(f'{loc}: leaf {family}:{path!r} is not in measured')
        if not isinstance(kinds, list) or not kinds or not all(_nonempty_str(k) for k in kinds):
            raise Refused(f'{loc}: kinds must be a non-empty list of strings')
        if not _exact_pos_int(diff_bytes) or diff_bytes > measured[family][path]:
            raise Refused(f'{loc}: differing_bytes must be in 1..measured[{family}:{path}]')
        for sk in ('base_shape', 'head_shape'):
            sv = item[sk]
            if not isinstance(sv, list) or not all(_exact_pos_int(n) for n in sv):
                raise Refused(f'{loc}: {sk} must be a list of positive integers')
        key = (family, path)
        if key in seen:
            raise Refused(f'{loc}: duplicate differing leaf {family}:{path}')
        seen.add(key)
        by_family_leaves[family] += 1
        by_family_bytes[family] += diff_bytes
        observed.append((key, dict(family=family, path=path, kinds=list(kinds), differing_bytes=diff_bytes)))

    for family in TABLE_GATE_FAMILIES:
        if by_family_leaves[family] != families[family]['differing_leaves']:
            raise Refused(f'{source}: differing list count for {family} disagrees with families.{family}.differing_leaves')
        if by_family_bytes[family] != families[family]['differing_bytes']:
            raise Refused(f'{source}: differing bytes for {family} disagree with families.{family}.differing_bytes')

    ex_list = data['differences']
    if not isinstance(ex_list, list):
        raise Refused(f'{source}: differences must be a list')
    if len(ex_list) != min(data['examples'], len(differing)):
        raise Refused(f'{source}: len(differences)={len(ex_list)} != min(examples, differing_leaves)')
    for idx, ex in enumerate(ex_list):
        loc = f'{source}: differences[{idx}]'
        if not isinstance(ex, dict):
            raise Refused(f'{loc} must be an object')
        _check_exact_keys(ex, _EXAMPLE_LEAF_KEYS, loc)
        if (ex['family'], ex['path']) != (differing[idx]['family'], differing[idx]['path']):
            raise Refused(f'{loc} disagrees with differing[{idx}]')
        if not _exact_pos_int(ex['differing_bytes']) or ex['differing_bytes'] != differing[idx]['differing_bytes']:
            raise Refused(f'{loc}.differing_bytes disagrees with differing[{idx}]')
        if ex['kinds'] != differing[idx]['kinds']:
            raise Refused(f'{loc}.kinds disagrees with differing[{idx}]')
        if ex['entry'] is not None and (not isinstance(ex['entry'], list) or not all(_exact_nonneg_int(i) for i in ex['entry'])):
            raise Refused(f'{loc}.entry must be null or a list of non-negative integers')
        if not _nonempty_str(ex['base']) or not _nonempty_str(ex['head']):
            raise Refused(f'{loc}: base and head descriptors must be non-empty strings')

    return observed


# ------------------------------------------------------------------------------------------------ leg 2: table gate encoding

def parse_table_gate_encoding(data, source='table-gate encoding report'):
    """Validate a closed leg-2 table gate encoding report (pokezero.table_gate.v1) and extract differing channels."""
    _reject_nonfinite_tree(data, source)
    if not isinstance(data, dict):
        raise Refused(f'{source}: must be a JSON object')
    _check_exact_keys(data, TABLE_GATE_ENCODING_KEYS, source)
    if data['schema'] != TABLE_GATE_ENCODING_SCHEMA:
        raise Refused(f'{source}: expected schema={TABLE_GATE_ENCODING_SCHEMA!r}, got {data["schema"]!r}')
    profile = data['profile']
    if not isinstance(profile, str) or profile not in TABLE_GATE_PROFILE_CHANNELS:
        raise Refused(f'{source}: unknown table_gate profile {profile!r}')
    if not _exact_pos_int(data['states']):
        raise Refused(f'{source}: states must be a positive integer')
    if not _exact_pos_int(data['bytes_compared']):
        raise Refused(f'{source}: bytes_compared must be a positive integer')
    if not _exact_nonneg_int(data['differing_bytes']):
        raise Refused(f'{source}: differing_bytes must be a non-negative integer')
    census = data['census']
    if not isinstance(census, dict):
        raise Refused(f'{source}: census must be an object')
    _check_exact_keys(census, {'a', 'b'}, f'{source}: census')
    if not isinstance(census['a'], dict) or not isinstance(census['b'], dict):
        raise Refused(f'{source}: census.a and census.b must be objects')

    channels = data['channels']
    expected_channels = TABLE_GATE_PROFILE_CHANNELS[profile]
    if not isinstance(channels, dict):
        raise Refused(f'{source}: channels must be an object')
    _check_exact_keys(channels, expected_channels, f'{source}: channels')

    differences = data['differences']
    if not isinstance(differences, list):
        raise Refused(f'{source}: differences must be a list')

    total_bytes = total_diff = 0
    differing_channels = set()
    observed = []
    for name in sorted(channels):
        entry = channels[name]
        loc = f'{source}: channels.{name}'
        if not isinstance(entry, dict):
            raise Refused(f'{loc} must be an object')
        _check_exact_keys(entry, _ENCODING_CHANNEL_KEYS, loc)
        if not _exact_pos_int(entry['bytes']):
            raise Refused(f'{loc}.bytes must be a positive integer')
        if not _exact_nonneg_int(entry['differing_bytes']):
            raise Refused(f'{loc}.differing_bytes must be a non-negative integer')
        if not _exact_nonneg_int(entry['differing_states']):
            raise Refused(f'{loc}.differing_states must be a non-negative integer')
        if entry['differing_bytes'] > entry['bytes'] or entry['differing_states'] > data['states']:
            raise Refused(f'{loc}: differing counts exceed compared totals')
        if (entry['differing_bytes'] > 0) != (entry['differing_states'] > 0):
            raise Refused(f'{loc}: differing_bytes and differing_states disagree on zero')
        total_bytes += entry['bytes']
        total_diff += entry['differing_bytes']
        if entry['differing_bytes'] > 0:
            differing_channels.add(name)
            observed.append(((name,), dict(channel=name, differing_bytes=entry['differing_bytes'],
                                           differing_states=entry['differing_states'],
                                           outputs=list(ENCODING_CHANNEL_OUTPUTS[name]))))
    if total_bytes != data['bytes_compared'] or total_diff != data['differing_bytes']:
        raise Refused(f'{source}: channel byte sums disagree with top-level totals')

    example_channels = set()
    for index, item in enumerate(differences):
        loc = f'{source}: differences[{index}]'
        if not isinstance(item, dict):
            raise Refused(f'{loc} must be an object')
        _check_exact_keys(item, _ENCODING_DIFF_KEYS, loc)
        ch, field = item['channel'], item['field']
        if not isinstance(ch, str) or ch not in differing_channels:
            raise Refused(f'{loc}: channel {ch!r} is not a differing channel')
        if not isinstance(field, str) or field not in ENCODING_CHANNEL_OUTPUTS[ch]:
            raise Refused(f'{loc}: field {field!r} is not an output of channel {ch!r}')
        if not _exact_nonneg_int(item['state']) or item['state'] >= data['states']:
            raise Refused(f'{loc}: state out of range')
        if not _exact_nonneg_int(item['game']) or not _exact_nonneg_int(item['step']):
            raise Refused(f'{loc}: game and step must be non-negative integers')
        if not _exact_int(item['seat']) or item['seat'] not in (0, 1):
            raise Refused(f'{loc}: seat must be 0 or 1')
        pos = item['position']
        if not isinstance(pos, list) or not all(_exact_nonneg_int(v) for v in pos):
            raise Refused(f'{loc}: position must be a list of non-negative integers')
        example_channels.add(ch)
    if differing_channels != example_channels:
        missing = sorted(differing_channels - example_channels)
        raise Refused(f'{source}: differing channel(s) have no located examples: ' + ', '.join(missing))
    return observed


# ------------------------------------------------------------------------------------------------ leg 3: engine tables

def _parse_engine_table_diff_item(item, loc):
    if isinstance(item, str):
        if ': ' not in item:
            raise Refused(f'{loc}: expected "<path>: <detail>", got {item!r}')
        path, detail = item.split(': ', 1)
        if not _nonempty_str(path, stripped=True) or not _nonempty_str(detail):
            raise Refused(f'{loc}: empty path or detail in {item!r}')
        if detail.startswith('structure differs ('):
            raise Refused(f'{loc}: structure break stops tables_differences early; later leaves were not compared')
        if detail.startswith('present on one side only'):
            raise Refused(f'{loc}: present-on-one-side-only reports only the first extra leaf (constructor_worlds.py:1586-1589)')
        return path, dict(path=path, detail=detail)
    if isinstance(item, dict):
        _check_exact_keys(item, _ENGINE_DIFF_OBJ_KEYS, loc)
        path, kind, detail = item['path'], item['kind'], item['detail']
        if not _nonempty_str(path, stripped=True):
            raise Refused(f'{loc}: path must be a non-empty string')
        if not _nonempty_str(kind):
            raise Refused(f'{loc}: kind must be a non-empty string')
        if kind in _ENGINE_INCOMPLETE_KINDS:
            raise Refused(f'{loc}: incomplete comparison kind {kind!r} leaves later entries uncompared')
        if not _nonempty_str(detail):
            raise Refused(f'{loc}: detail must be a non-empty string')
        return path, dict(path=path, kind=kind, detail=detail)
    raise Refused(f'{loc}: difference entry must be a string or closed object')


def parse_engine_tables(data, source='engine-tables comparison'):
    """Validate a closed, uncapped engine-tables leaf comparison (pokezero.engine-tables.comparison.v1)."""
    _reject_nonfinite_tree(data, source)
    if not isinstance(data, dict):
        raise Refused(f'{source}: must be a JSON object')
    _check_exact_keys(data, ENGINE_TABLES_KEYS, source)
    if data['schema'] != ENGINE_TABLES_SCHEMA:
        raise Refused(f'{source}: expected schema={ENGINE_TABLES_SCHEMA!r}, got {data["schema"]!r}')
    entries_base, entries_head = data['entries_base'], data['entries_head']
    if not _exact_pos_int(entries_base) or not _exact_pos_int(entries_head):
        raise Refused(f'{source}: entries_base and entries_head must be positive integers')
    if entries_base != entries_head:
        raise Refused(f'{source}: unequal table lengths ({entries_base} vs {entries_head})')
    base_digest, head_digest = data['base_digest'], data['head_digest']
    if not _exact_hex(base_digest, (64,)) or not _exact_hex(head_digest, (64,)):
        raise Refused(f'{source}: base_digest and head_digest must be 64-hex sha256 strings')
    equal = data['equal']
    uncapped = data['uncapped']
    truncated = data['truncated']
    if not _exact_bool(equal) or not _exact_bool(uncapped) or not _exact_bool(truncated):
        raise Refused(f'{source}: equal, uncapped, and truncated must be exact booleans')
    if not uncapped:
        raise Refused(f'{source}: uncapped must be true (constructor_worlds.tables_differences caps at 20 by default)')
    if truncated:
        raise Refused(f'{source}: comparison is truncated; unnamed differences may remain')
    diffs = data['differences']
    if not isinstance(diffs, list):
        raise Refused(f'{source}: differences must be a list')
    limit = data['limit']
    if limit is not None:
        if not _exact_pos_int(limit):
            raise Refused(f'{source}: limit must be null (uncapped) or a positive integer exceeding entries')
        if limit <= entries_base or len(diffs) >= limit:
            raise Refused(f'{source}: limit ({limit}) does not prove uncapped coverage over {entries_base} entries')
    if equal is not (len(diffs) == 0):
        raise Refused(f'{source}: equal={equal!r} disagrees with len(differences)={len(diffs)}')
    if (base_digest == head_digest) is not equal:
        raise Refused(f'{source}: base_digest/head_digest equality ({base_digest == head_digest}) disagrees with equal={equal!r}')

    observed = []
    seen = set()
    for index, item in enumerate(diffs):
        path, record = _parse_engine_table_diff_item(item, f'{source}: differences[{index}]')
        if path in seen:
            raise Refused(f'{source}: duplicate differing engine-table path {path!r}')
        seen.add(path)
        observed.append(((path,), record))
    return observed


# ------------------------------------------------------------------------------------------------ leg 4: random play

def _extract_row_divergences(game_id, status, first_div, loc, *, allow_short_fd=False):
    if not isinstance(status, str) or not _STATUS_RE.fullmatch(status):
        raise Refused(f'{loc}: malformed status {status!r}')
    if status in REFUSED_STATUSES:
        raise Refused(f'{loc}: refused status {status!r} (game {game_id})')
    if status in MATCHED_STATUSES:
        if first_div is not None:
            raise Refused(f'{loc}: matched row (game {game_id}, {status}) has non-null first_divergence')
        return []
    if first_div is None:
        if status in FIELD_REQUIRED_STATUSES:
            raise Refused(f'{loc}: status {status!r} (game {game_id}) has null first_divergence')
        return [((game_id, status, None), dict(game_id=game_id, status=status, field=None))]
    if not isinstance(first_div, list) or not first_div:
        raise Refused(f'{loc}: first_divergence for game {game_id} ({status}) must be null or a non-empty list')
    out = []
    seen_fields = set()
    for idx, entry in enumerate(first_div):
        iloc = f'{loc}: first_divergence[{idx}]'
        if not isinstance(entry, dict):
            raise Refused(f'{iloc} must be an object')
        keys = set(entry)
        if keys != _FD_ITEM_FULL_KEYS and not (allow_short_fd and keys == _FD_ITEM_SHORT_KEYS):
            _check_exact_keys(entry, _FD_ITEM_FULL_KEYS, iloc)
        field = entry['field']
        if not _nonempty_str(field, stripped=True):
            raise Refused(f'{iloc}.field must be a non-empty string')
        if field in seen_fields:
            raise Refused(f'{loc}: duplicate field {field!r} in game {game_id} first_divergence')
        seen_fields.add(field)
        record = dict(game_id=game_id, status=status, field=field)
        if 'showdown' in entry:
            record['showdown'] = entry['showdown']
        if 'gpu' in entry:
            record['gpu'] = entry['gpu']
        out.append(((game_id, status, field), record))
    return out


def _validate_status_counts(sc, expected_pairs, source):
    if not isinstance(sc, dict) or not sc:
        raise Refused(f'{source}: status_counts must be a non-empty object')
    total = 0
    matched_sum = 0
    nonmatched_counts = {}
    for status, count in sc.items():
        if not isinstance(status, str) or not _STATUS_RE.fullmatch(status):
            raise Refused(f'{source}: status_counts has malformed status key {status!r}')
        if not _exact_nonneg_int(count):
            raise Refused(f'{source}: status_counts[{status!r}] must be a non-negative integer')
        if status in REFUSED_STATUSES and count > 0:
            raise Refused(f'{source}: status_counts records refused status {status!r}')
        total += count
        if status in MATCHED_STATUSES:
            matched_sum += count
        elif count > 0:
            nonmatched_counts[status] = count
    if total != expected_pairs:
        raise Refused(f'{source}: sum(status_counts)={total} != expected_pairs={expected_pairs}')
    return matched_sum, nonmatched_counts


def parse_random_play(data, expected_pairs, source='random-play receipt'):
    """Validate a closed random-play receipt against ``expected_pairs`` and extract first divergences."""
    _reject_nonfinite_tree(data, source)
    if not _exact_pos_int(expected_pairs):
        raise Refused(f'{source}: expected_pairs must be a positive integer')
    if not isinstance(data, dict):
        raise Refused(f'{source}: must be a JSON object')
    schema = data.get('schema')
    if schema == FIDELITY_TRACE_SCHEMA:
        return _parse_fidelity_trace(data, expected_pairs, source)
    if schema == COMPACT_RANDOM_PLAY_SCHEMA:
        return _parse_compact_random_play(data, expected_pairs, source)
    raise Refused(
        f'{source}: schema must be {FIDELITY_TRACE_SCHEMA!r} or {COMPACT_RANDOM_PLAY_SCHEMA!r}, got {schema!r}'
    )


def _parse_fidelity_trace(data, expected_pairs, source):
    _check_exact_keys(data, FIDELITY_TRACE_KEYS, source)
    if not _exact_bool(data['protocol_completed']) or not data['protocol_completed']:
        raise Refused(f'{source}: protocol_completed must be exact true')
    if not _exact_nonneg_int(data['matched']) or not _exact_nonneg_int(data['remaining_or_nonmatched']):
        raise Refused(f'{source}: matched and remaining_or_nonmatched must be non-negative integers')
    if data['matched'] + data['remaining_or_nonmatched'] != expected_pairs:
        raise Refused(
            f'{source}: matched ({data["matched"]}) + remaining_or_nonmatched '
            f'({data["remaining_or_nonmatched"]}) != expected_pairs ({expected_pairs})'
        )
    frac = data['upper_nonmatch_fraction']
    if type(frac) not in (int, float) or type(frac) is bool or not math.isfinite(float(frac)):
        raise Refused(f'{source}: upper_nonmatch_fraction must be a finite number')
    expected_frac = data['remaining_or_nonmatched'] / expected_pairs
    if abs(float(frac) - expected_frac) > 1e-12:
        raise Refused(f'{source}: upper_nonmatch_fraction={frac!r} disagrees with {expected_frac!r}')
    roster = data['roster']
    if isinstance(roster, dict) and 'games' in roster:
        if not _exact_pos_int(roster['games']) or roster['games'] != expected_pairs:
            raise Refused(f'{source}: roster.games={roster["games"]!r} != expected_pairs={expected_pairs}')

    sc_matched, _ = _validate_status_counts(data['status_counts'], expected_pairs, source)
    if sc_matched != data['matched']:
        raise Refused(f'{source}: status_counts matched sum ({sc_matched}) != matched ({data["matched"]})')

    rows = data['rows']
    if not isinstance(rows, list) or len(rows) != expected_pairs:
        raise Refused(f'{source}: len(rows)={len(rows) if isinstance(rows, list) else type(rows).__name__} != expected_pairs={expected_pairs}')

    seen_games = set()
    row_counts = {}
    row_matched = 0
    observed = []
    for index, row in enumerate(rows):
        loc = f'{source}: rows[{index}]'
        if not isinstance(row, dict):
            raise Refused(f'{loc} must be an object')
        keys = set(row)
        missing = sorted(_FIDELITY_ROW_REQUIRED_KEYS - keys)
        extra = sorted(keys - _FIDELITY_ROW_ALLOWED_KEYS)
        if missing or extra:
            parts = []
            if missing:
                parts.append('missing keys: ' + ', '.join(missing))
            if extra:
                parts.append('unexpected keys: ' + ', '.join(extra))
            raise Refused(f'{loc}: ' + '; '.join(parts))
        game_id, status = row['game_id'], row['status']
        if not _exact_nonneg_int(game_id):
            raise Refused(f'{loc}: game_id must be a non-negative integer')
        if game_id in seen_games:
            raise Refused(f'{loc}: duplicate game_id {game_id}')
        seen_games.add(game_id)
        if not isinstance(status, str) or not _STATUS_RE.fullmatch(status):
            raise Refused(f'{loc}: malformed status {status!r}')
        row_counts[status] = row_counts.get(status, 0) + 1
        if status in MATCHED_STATUSES:
            row_matched += 1
        observed.extend(_extract_row_divergences(game_id, status, row['first_divergence'], loc, allow_short_fd=False))

    nonzero_sc = {k: v for k, v in data['status_counts'].items() if v > 0}
    if nonzero_sc != row_counts:
        raise Refused(f'{source}: status_counts disagrees with rows')
    if row_matched != data['matched']:
        raise Refused(f'{source}: matched disagrees with rows')
    return observed


def _parse_compact_random_play(data, expected_pairs, source):
    _check_exact_keys(data, COMPACT_RANDOM_PLAY_KEYS, source)
    if not _exact_bool(data['protocol_completed']) or not data['protocol_completed']:
        raise Refused(f'{source}: protocol_completed must be exact true')
    if not _exact_bool(data['truncated']) or data['truncated']:
        raise Refused(f'{source}: truncated must be exact false')
    games, matched, mismatches = data['games'], data['matched'], data['mismatches']
    if not _exact_pos_int(games) or games != expected_pairs:
        raise Refused(f'{source}: games={games!r} != expected_pairs={expected_pairs}')
    if not _exact_nonneg_int(matched) or not _exact_nonneg_int(mismatches):
        raise Refused(f'{source}: matched and mismatches must be non-negative integers')
    if matched + mismatches != expected_pairs:
        raise Refused(f'{source}: matched ({matched}) + mismatches ({mismatches}) != expected_pairs ({expected_pairs})')

    sc_matched, sc_nonmatched = _validate_status_counts(data['status_counts'], expected_pairs, source)
    if sc_matched != matched or sum(sc_nonmatched.values()) != mismatches:
        raise Refused(f'{source}: status_counts disagrees with matched/mismatches')

    entries = data['first_divergences']
    if not isinstance(entries, list) or len(entries) != mismatches:
        raise Refused(f'{source}: len(first_divergences) != mismatches ({mismatches})')

    observed = []
    seen_games = set()
    entry_status_counts = {}
    for index, entry in enumerate(entries):
        loc = f'{source}: first_divergences[{index}]'
        if not isinstance(entry, dict):
            raise Refused(f'{loc} must be an object')
        keys = set(entry)
        if keys == _COMPACT_ENTRY_FD_KEYS:
            fd = entry['first_divergence']
        elif keys == _COMPACT_ENTRY_FIELD_KEYS:
            field = entry['field']
            if field is None:
                fd = None
            elif _nonempty_str(field, stripped=True):
                fd = [dict(field=field)]
            else:
                raise Refused(f'{loc}: field must be null or a non-empty string')
        else:
            raise Refused(
                f'{loc}: entry must hold exact keys {sorted(_COMPACT_ENTRY_FD_KEYS)} '
                f'or {sorted(_COMPACT_ENTRY_FIELD_KEYS)} (never both field and first_divergence)'
            )
        game_id, status = entry['game_id'], entry['status']
        if not _exact_nonneg_int(game_id):
            raise Refused(f'{loc}: game_id must be a non-negative integer')
        if game_id in seen_games:
            raise Refused(f'{loc}: duplicate game_id {game_id}')
        seen_games.add(game_id)
        if status in MATCHED_STATUSES:
            raise Refused(f'{loc}: matched status {status!r} cannot appear in first_divergences')
        entry_status_counts[status] = entry_status_counts.get(status, 0) + 1
        observed.extend(_extract_row_divergences(game_id, status, fd, loc, allow_short_fd=True))

    if entry_status_counts != sc_nonmatched:
        raise Refused(f'{source}: first_divergences per-status counts disagree with status_counts')
    return observed


# ------------------------------------------------------------------------------------------------ check engine

def check(declared_data, reports, *, mode='full', expected_pairs=None,
          declared_path=None, declared_sha256=None):
    """Compare mandatory comparison outputs for ``mode`` against a validated declared-differences list.

    ``reports`` is a sequence of ``(leg, label, data, sha256_or_none)`` tuples.
    Exactly one report for every leg in ``MODES[mode]`` is required; missing, extra, or
    duplicate legs are refused before any parsing or matching.

    Returns ``(exit_code, result_dict)``: 0 on pass, 1 on any unnamed difference or any
    unused required declaration. Raises ``Refused`` on any refusal condition.
    """
    if not isinstance(mode, str) or mode not in MODES:
        raise Refused(f'unknown mode {mode!r}; expected one of {sorted(MODES)}')
    required_legs = MODES[mode]
    needs_random_play = 'random_play' in required_legs
    if needs_random_play:
        if not _exact_pos_int(expected_pairs):
            raise Refused(f'mode {mode!r} requires a positive integer expected_pairs')
    elif expected_pairs is not None:
        raise Refused(f'mode {mode!r} takes no expected_pairs')

    if not isinstance(reports, (list, tuple)):
        raise Refused('reports must be a sequence of (leg, label, data, sha256) tuples')

    # Admission of legs BEFORE matching: reject unknown, duplicate, extra, or missing legs.
    by_leg = {}
    for index, item in enumerate(reports):
        if not isinstance(item, tuple) or len(item) != 4:
            raise Refused(f'reports[{index}] must be a (leg, label, data, sha256) 4-tuple')
        leg, label, data, digest = item
        if not isinstance(leg, str) or leg not in SECTION_SET:
            raise Refused(f'reports[{index}]: unknown leg {leg!r}')
        if leg in by_leg:
            raise Refused(f'duplicate report for leg {leg!r}')
        if leg not in required_legs:
            raise Refused(f'leg {leg!r} is not part of mode {mode!r}')
        by_leg[leg] = (label, data, digest)

    missing_legs = [leg for leg in required_legs if leg not in by_leg]
    if missing_legs:
        raise Refused(f'mode {mode!r} missing required leg(s): ' + ', '.join(missing_legs))

    parsed_declared = validate_declared(declared_data, source=str(declared_path or 'declared list'))
    declared_map = parsed_declared['declared']
    used_keys = {section: set() for section in SECTIONS}
    input_summaries = []
    matched = []
    unnamed = []

    for leg in required_legs:
        label, data, digest = by_leg[leg]
        if leg == 'table_gate_leaves':
            observed = parse_table_gate_leaves(data, source=label)
        elif leg == 'table_gate_channels':
            observed = parse_table_gate_encoding(data, source=label)
        elif leg == 'engine_tables':
            observed = parse_engine_tables(data, source=label)
        elif leg == 'random_play':
            observed = parse_random_play(data, expected_pairs, source=label)
        else:
            raise Refused(f'unsupported leg {leg!r}')

        input_summaries.append(dict(leg=leg, source=label, sha256=digest, observed_count=len(observed)))
        for key, record in observed:
            if key in declared_map[leg]:
                used_keys[leg].add(key)
                matched.append(dict(leg=leg, source=label, observed=record, declared=declared_map[leg][key]))
            else:
                unnamed.append(dict(leg=leg, source=label, observed=record))

    unused_required = []
    optional_declarations = []
    for section in SECTIONS:
        for key, record in declared_map[section].items():
            was_observed = key in used_keys[section]
            if record['optional']:
                optional_declarations.append(dict(section=section, declared=record, observed=was_observed))
            elif not was_observed:
                unused_required.append(dict(section=section, declared=record))

    passed = (len(unnamed) == 0) and (len(unused_required) == 0)
    opt_observed = sum(1 for item in optional_declarations if item['observed'])
    result = dict(
        schema=RESULT_SCHEMA,
        passed=passed,
        mode=mode,
        required_legs=list(required_legs),
        expected_random_play_pairs=expected_pairs,
        encoding_channel_policy=ENCODING_CHANNEL_POLICY,
        encoding_channel_outputs={k: list(v) for k, v in ENCODING_CHANNEL_OUTPUTS.items()},
        change=parsed_declared['change'],
        declared_path=None if declared_path is None else str(declared_path),
        declared_sha256=declared_sha256,
        inputs=input_summaries,
        counts=dict(
            inputs=len(input_summaries),
            observed=len(matched) + len(unnamed),
            matched=len(matched),
            unnamed=len(unnamed),
            unused_required=len(unused_required),
            optional_total=len(optional_declarations),
            optional_observed=opt_observed,
            optional_unobserved=len(optional_declarations) - opt_observed,
        ),
        matched=matched,
        unnamed=unnamed,
        unused_declarations=unused_required,
        optional_declarations=optional_declarations,
    )
    return (0 if passed else 1), result


def format_text(result):
    c = result['counts']
    verdict = 'PASS' if result['passed'] else 'FAIL'
    lines = [
        f"{verdict} (mode={result['mode']}): {c['observed']} observed difference(s) across {c['inputs']} leg(s); "
        f"{c['matched']} named, {c['unnamed']} unnamed, {c['unused_required']} unused required declaration(s), "
        f"{c['optional_observed']}/{c['optional_total']} optional declaration(s) observed.",
        f"  encoding policy: {result['encoding_channel_policy']}",
    ]
    if result['expected_random_play_pairs'] is not None:
        lines.append(f"  expected random-play pairs: {result['expected_random_play_pairs']}")
    for item in result['unnamed']:
        lines.append(f"  UNNAMED [{item['leg']}] ({item['source']}): {json.dumps(item['observed'], sort_keys=True)}")
    for item in result['unused_declarations']:
        lines.append(f"  UNUSED_REQUIRED [{item['section']}]: {json.dumps(item['declared'], sort_keys=True)}")
    for item in result['matched']:
        lines.append(
            f"  named [{item['leg']}] ({item['source']}): {json.dumps(item['observed'], sort_keys=True)} "
            f"— {item['declared']['reason']}"
        )
    for item in result['optional_declarations']:
        state = 'observed' if item['observed'] else 'not observed'
        lines.append(f"  optional ({state}) [{item['section']}]: {json.dumps(item['declared'], sort_keys=True)}")
    return '\n'.join(lines)


def write_exclusive(path, text):
    """Create ``path`` exclusively (O_CREAT|O_EXCL), flush and fsync; remove on failure."""
    p = Path(path)
    try:
        fd = os.open(p, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    except FileExistsError as error:
        raise Refused(f'{p}: exists; report is created exclusively and never replaced') from error
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as stream:
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
    except BaseException:
        p.unlink(missing_ok=True)
        raise


def _parse_positive_int_arg(raw):
    if not re.fullmatch(r'[1-9][0-9]*', raw):
        raise Refused(f'expected positive integer, got {raw!r}')
    return int(raw)


def _make_parser():
    class Parser(argparse.ArgumentParser):
        def error(self, message):
            raise Refused(f'{self.prog}: {message}')

    parser = Parser(
        prog='python scripts/check_declared_differences.py',
        add_help=False,
        description='Check mandatory comparison leg outputs against a committed named list of declared differences. '
                    'Exit 0 pass, 1 unnamed difference or unused required declaration, 2 refused or error.',
    )
    parser.add_argument('--declared', required=True, help='path to committed declared-differences JSON')
    parser.add_argument('--mode', default='full', choices=sorted(MODES),
                        help='named gate mode selecting mandatory legs (default: full)')
    parser.add_argument('--table-gate-leaves', action='append', default=[],
                        help='leg 1 table-gate differing-leaf JSON report (pokezero.table-gate.report)')
    parser.add_argument('--table-gate-encoding', action='append', default=[],
                        help='leg 2 table-gate encoding JSON report (pokezero.table_gate.v1)')
    parser.add_argument('--engine-tables', action='append', default=[],
                        help='leg 3 uncapped engine-tables leaf comparison JSON (pokezero.engine-tables.comparison.v1)')
    parser.add_argument('--random-play', action='append', default=[],
                        help='leg 4 random-play receipt JSON')
    parser.add_argument('--expected-pairs', type=_parse_positive_int_arg, default=None,
                        help='expected number of random-play game pairs (mandatory whenever random_play leg is active)')
    parser.add_argument('--json', dest='json_out',
                        help='write structured receipt JSON here exclusively (refused if exists)')
    return parser


def _main(argv):
    args = _make_parser().parse_args(argv)
    out = Path(args.json_out) if args.json_out else None
    if out is not None and (out.exists() or out.is_symlink()):
        raise Refused(f'{out}: exists; report is created exclusively and never replaced')

    # Reject duplicate legs on CLI before loading files or matching.
    raw_legs = [
        ('table_gate_leaves', args.table_gate_leaves, 'table-gate leaves report'),
        ('table_gate_channels', args.table_gate_encoding, 'table-gate encoding report'),
        ('engine_tables', args.engine_tables, 'engine-tables comparison'),
        ('random_play', args.random_play, 'random-play receipt'),
    ]
    required = MODES[args.mode]
    for leg, paths, _ in raw_legs:
        if len(paths) > 1:
            raise Refused(f'duplicate CLI argument for leg {leg!r}')
        if paths and leg not in required:
            raise Refused(f'leg {leg!r} is not admitted in mode {args.mode!r}')
        if not paths and leg in required:
            raise Refused(f'mode {args.mode!r} requires leg {leg!r}')

    declared_data, declared_sha = load_json_file(args.declared, 'declared-differences')
    reports = []
    for leg, paths, what in raw_legs:
        for p in paths:
            data, digest = load_json_file(p, what)
            reports.append((leg, p, data, digest))

    code, result = check(
        declared_data,
        reports,
        mode=args.mode,
        expected_pairs=args.expected_pairs,
        declared_path=args.declared,
        declared_sha256=declared_sha,
    )
    text = json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + '\n'
    print(format_text(result))
    sys.stdout.flush()
    if out is not None:
        write_exclusive(out, text)
    return code


def main(argv=None):
    """CLI entry point: 0 pass, 1 fail, 2 refused/error. Never raises."""
    try:
        return _main(sys.argv[1:] if argv is None else list(argv))
    except BaseException as error:  # noqa: BLE001 - every refusal/failure is exit 2
        try:
            print(f'refused: {type(error).__name__}: {error}', file=sys.stderr)
        except BaseException:  # noqa: BLE001
            pass
        return 2


if __name__ == '__main__':
    sys.exit(main())
