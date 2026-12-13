#!/usr/bin/env python3
"""Check comparison tool outputs against a committed named list of declared differences.

Standalone policy check: reads comparison outputs produced by unmodified, compare-only
tools and fails (exit 1) on any observed difference not explicitly named in the committed
declared-differences file. No policy is placed inside any comparison tool.

Supported comparison inputs:
- ``--table-gate``: the table gate's differing-leaf report (leg 1: ``pokezero.table-gate.report``
  / ``profile='tables'`` from ``gpu_engine/table_gate_rule.py`` and ``table_gate_tables.py``)
  or encoding comparison report (leg 2: ``pokezero.table_gate.v1`` from ``gpu_engine/table_gate.py``).
- ``--engine-tables``: an engine-tables leaf comparison report wrapping
  ``gpu_engine/constructor_worlds.py:tables_differences`` (``pokezero.engine-tables.comparison.v1``
  or ``gpu_engine/v2e_phase_profile.py:pricer_tables``).
- ``--random-play``: a random-play receipt's first-divergence list
  (``gpu_engine/fidelity.py`` ``pokezero.gpu_fidelity_trace.v1`` ``rows`` or a compact
  ``first_divergences`` receipt).

Exit codes:
- 0: every observed difference across all admitted inputs is named in the declared list.
- 1: at least one unnamed difference was observed (or an unused declaration with ``--strict-unused``).
- 2: refused or failed for any reason (malformed declared list, malformed/inconsistent/truncated
  comparison output, missing file, bad arguments, existing ``--json`` output, any exception).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import sys

DECLARED_SCHEMA = 'pokezero.declared-differences.v1'
RESULT_SCHEMA = 'pokezero.declared-differences-check.v1'
TABLE_GATE_REPORT_SCHEMA = 'pokezero.table-gate.report'
TABLE_GATE_ENCODING_SCHEMA = 'pokezero.table_gate.v1'
ENGINE_TABLES_SCHEMA = 'pokezero.engine-tables.comparison.v1'

DECLARED_KEYS = frozenset(('schema', 'change', 'declared'))
SECTIONS = ('table_gate_leaves', 'table_gate_channels', 'engine_tables', 'random_play')
SECTION_SET = frozenset(SECTIONS)

TABLE_GATE_FAMILIES = frozenset(('observation', 'calculator', 'binding'))
TABLE_GATE_CHANNELS = {
    'encoder-only': frozenset(('categorical_ids', 'numeric_features', 'structure')),
    'complete': frozenset(('categorical_ids', 'numeric_features', 'structure', 'calc_features',
                           'policy_logits', 'value', 'value_logits')),
}
ALL_TABLE_GATE_CHANNELS = TABLE_GATE_CHANNELS['complete']

MATCHED_STATUSES = frozenset(('MATCHED_TERMINAL', 'MATCHED_THROUGH_TURN20', 'MATCHED'))
REFUSED_STATUSES = frozenset(('HARNESS_ERROR',))
FIELD_REQUIRED_STATUSES = frozenset(('STATE_MISMATCH', 'LEGAL_ACTION_MISMATCH',
                                     'INITIAL_CONTRACT_MISMATCH', 'TERMINAL_MISMATCH'))
_STATUS_RE = re.compile(r'^[A-Z][A-Z0-9_]*$')
_WILDCARDS = ('*', '?')
_PRICER_TABLES_SLICE_LIMIT = 20


class Refused(ValueError):
    """Input, declared list, or report is malformed, inconsistent, truncated, or unadmitted."""


# ------------------------------------------------------------------------------------------------ JSON / primitive guards

def _exact_int(value):
    return isinstance(value, int) and not isinstance(value, bool)


def _exact_nonneg_int(value):
    return _exact_int(value) and value >= 0


def _exact_pos_int(value):
    return _exact_int(value) and value > 0


def _exact_bool(value):
    return isinstance(value, bool)


def _nonempty_str(value, *, stripped=False, no_wildcards=False):
    if not isinstance(value, str) or not value.strip():
        return False
    if stripped and value != value.strip():
        return False
    if no_wildcards and any(ch in value for ch in _WILDCARDS):
        return False
    return True


def _reject_duplicate_keys(pairs):
    out = {}
    for key, value in pairs:
        if key in out:
            raise Refused(f'duplicate JSON key {key!r}')
        out[key] = value
    return out


def _reject_nonfinite(token):
    raise Refused(f'non-finite JSON constant {token!r} is not admitted')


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
        data = json.loads(text, object_pairs_hook=_reject_duplicate_keys, parse_constant=_reject_nonfinite)
    except Refused:
        raise
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as error:
        raise Refused(f'malformed JSON in {what} file {p}: {error}') from error
    if not isinstance(data, dict):
        raise Refused(f'{what} file {p} must contain a JSON object')
    return data, digest


# ------------------------------------------------------------------------------------------------ declared list

def validate_declared(data, source='declared list'):
    """Validate a committed declared-differences object; return normalized structure or raise Refused."""
    if not isinstance(data, dict):
        raise Refused(f'{source}: must be a JSON object')
    if set(data) != DECLARED_KEYS:
        missing = sorted(DECLARED_KEYS - set(data))
        extra = sorted(set(data) - DECLARED_KEYS)
        parts = []
        if missing:
            parts.append('missing keys: ' + ', '.join(missing))
        if extra:
            parts.append('unexpected keys: ' + ', '.join(extra))
        raise Refused(f'{source}: ' + '; '.join(parts))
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
                _check_exact_keys(entry, {'family', 'path', 'reason'}, loc)
                family, path, reason = entry['family'], entry['path'], entry['reason']
                if not isinstance(family, str) or family not in TABLE_GATE_FAMILIES:
                    raise Refused(f'{loc}: family must be one of {sorted(TABLE_GATE_FAMILIES)}, got {family!r}')
                if not _nonempty_str(path, stripped=True, no_wildcards=True):
                    raise Refused(f'{loc}: path must be a non-empty exact leaf path without wildcards')
                if not _nonempty_str(reason):
                    raise Refused(f'{loc}: reason must be a non-empty string')
                key = (family, path)
                record = dict(family=family, path=path, reason=reason)
            elif section == 'table_gate_channels':
                _check_exact_keys(entry, {'channel', 'reason'}, loc)
                channel, reason = entry['channel'], entry['reason']
                if not isinstance(channel, str) or channel not in ALL_TABLE_GATE_CHANNELS:
                    raise Refused(f'{loc}: channel must be one of {sorted(ALL_TABLE_GATE_CHANNELS)}, got {channel!r}')
                if not _nonempty_str(reason):
                    raise Refused(f'{loc}: reason must be a non-empty string')
                key = (channel,)
                record = dict(channel=channel, reason=reason)
            elif section == 'engine_tables':
                _check_exact_keys(entry, {'path', 'reason'}, loc)
                path, reason = entry['path'], entry['reason']
                if not _nonempty_str(path, stripped=True, no_wildcards=True) or ': ' in path:
                    raise Refused(f'{loc}: path must be a non-empty exact table leaf path without wildcards or ": "')
                if not _nonempty_str(reason):
                    raise Refused(f'{loc}: reason must be a non-empty string')
                key = (path,)
                record = dict(path=path, reason=reason)
            elif section == 'random_play':
                _check_exact_keys(entry, {'game_id', 'status', 'field', 'reason'}, loc)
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
                record = dict(game_id=game_id, status=status, field=field, reason=reason)
            else:
                raise Refused(f'{loc}: unsupported section {section!r}')

            if key in normalized[section]:
                raise Refused(f'{loc}: duplicate declaration for {key!r}')
            normalized[section][key] = record

    return dict(schema=data['schema'], change=data['change'], declared=normalized)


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


# ------------------------------------------------------------------------------------------------ input parsers

def parse_table_gate(data, source='table-gate report'):
    """Extract observed differences from a table gate report (leg 1 leaves or leg 2 encoding)."""
    if not isinstance(data, dict):
        raise Refused(f'{source}: must be a JSON object')
    schema = data.get('schema')
    profile = data.get('profile')
    if schema == TABLE_GATE_REPORT_SCHEMA or (schema is None and profile == 'tables'):
        return 'table_gate_leaves', _parse_table_gate_leaves(data, source)
    if schema == TABLE_GATE_ENCODING_SCHEMA:
        return 'table_gate_channels', _parse_table_gate_encoding(data, source)
    raise Refused(f'{source}: unrecognized table gate report (schema={schema!r}, profile={profile!r})')


def _parse_table_gate_leaves(data, source):
    if data.get('profile') != 'tables':
        raise Refused(f'{source}: expected profile="tables", got {data.get("profile")!r}')
    for key in ('leaves', 'bytes'):
        if not _exact_pos_int(data.get(key)):
            raise Refused(f'{source}: {key} must be a positive integer')
    if not _exact_nonneg_int(data.get('differing_leaves')):
        raise Refused(f'{source}: differing_leaves must be a non-negative integer')
    if not _exact_bool(data.get('identical')):
        raise Refused(f'{source}: identical must be a boolean')
    if data['identical'] is not (data['differing_leaves'] == 0):
        raise Refused(f'{source}: identical={data["identical"]!r} disagrees with differing_leaves={data["differing_leaves"]}')
    differing = data.get('differing')
    if not isinstance(differing, list):
        raise Refused(f'{source}: differing must be a list')
    if len(differing) != data['differing_leaves']:
        raise Refused(f'{source}: len(differing)={len(differing)} != differing_leaves={data["differing_leaves"]}')

    families = data.get('families')
    if not isinstance(families, dict) or set(families) != TABLE_GATE_FAMILIES:
        raise Refused(f'{source}: families must hold exact keys {sorted(TABLE_GATE_FAMILIES)}')
    fam_leaves = fam_bytes = fam_diff_leaves = 0
    for family, entry in families.items():
        if not isinstance(entry, dict):
            raise Refused(f'{source}: families.{family} must be an object')
        for k in ('leaves', 'bytes', 'differing_leaves', 'differing_bytes'):
            if not _exact_nonneg_int(entry.get(k)):
                raise Refused(f'{source}: families.{family}.{k} must be a non-negative integer')
        if entry['differing_leaves'] > entry['leaves'] or entry['differing_bytes'] > entry['bytes']:
            raise Refused(f'{source}: families.{family} differing count exceeds total')
        if (entry['differing_leaves'] == 0) != (entry['differing_bytes'] == 0):
            raise Refused(f'{source}: families.{family} differing_leaves and differing_bytes disagree on zero')
        fam_leaves += entry['leaves']
        fam_bytes += entry['bytes']
        fam_diff_leaves += entry['differing_leaves']
    if fam_leaves != data['leaves'] or fam_bytes != data['bytes'] or fam_diff_leaves != data['differing_leaves']:
        raise Refused(f'{source}: family totals disagree with top-level totals')

    observed = []
    seen = set()
    by_family_leaves = {f: 0 for f in TABLE_GATE_FAMILIES}
    by_family_bytes = {f: 0 for f in TABLE_GATE_FAMILIES}
    for index, item in enumerate(differing):
        loc = f'{source}: differing[{index}]'
        if not isinstance(item, dict):
            raise Refused(f'{loc} must be an object')
        family = item.get('family')
        path = item.get('path')
        kinds = item.get('kinds')
        diff_bytes = item.get('differing_bytes')
        if not isinstance(family, str) or family not in TABLE_GATE_FAMILIES:
            raise Refused(f'{loc}: invalid family {family!r}')
        if not _nonempty_str(path, stripped=True):
            raise Refused(f'{loc}: path must be a non-empty string')
        if not isinstance(kinds, list) or not kinds or not all(_nonempty_str(k) for k in kinds):
            raise Refused(f'{loc}: kinds must be a non-empty list of strings')
        if not _exact_pos_int(diff_bytes):
            raise Refused(f'{loc}: differing_bytes must be a positive integer')
        for sk in ('base_shape', 'head_shape'):
            if sk in item:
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
    if 'k1' in data:
        k1 = data['k1']
        if not isinstance(k1, dict):
            raise Refused(f'{source}: k1 must be an object')
        for k in ('leaves', 'rows', 'bytes', 'differing_leaves', 'differing_bytes'):
            if not _exact_nonneg_int(k1.get(k)):
                raise Refused(f'{source}: k1.{k} must be a non-negative integer')
        if k1['differing_leaves'] > data['differing_leaves']:
            raise Refused(f'{source}: k1.differing_leaves exceeds total differing_leaves')
    if 'differences' in data:
        ex_list = data['differences']
        if not isinstance(ex_list, list):
            raise Refused(f'{source}: differences must be a list')
        if 'examples' in data:
            ex_cap = data['examples']
            if not _exact_nonneg_int(ex_cap):
                raise Refused(f'{source}: examples must be a non-negative integer')
            if len(ex_list) != min(ex_cap, len(differing)):
                raise Refused(f'{source}: len(differences)={len(ex_list)} != min(examples, differing_leaves)')
        for idx, ex in enumerate(ex_list):
            if not isinstance(ex, dict) or idx >= len(differing):
                raise Refused(f'{source}: differences[{idx}] malformed or exceeds differing')
            if (ex.get('family'), ex.get('path')) != (differing[idx]['family'], differing[idx]['path']):
                raise Refused(f'{source}: differences[{idx}] disagrees with differing[{idx}]')
            if not _exact_pos_int(ex.get('differing_bytes')) or ex['differing_bytes'] != differing[idx]['differing_bytes']:
                raise Refused(f'{source}: differences[{idx}].differing_bytes disagrees with differing[{idx}]')
    return observed


def _parse_table_gate_encoding(data, source):
    profile = data.get('profile')
    if profile not in TABLE_GATE_CHANNELS:
        raise Refused(f'{source}: unknown table_gate profile {profile!r}')
    if not _exact_pos_int(data.get('states')):
        raise Refused(f'{source}: states must be a positive integer')
    if not _exact_pos_int(data.get('bytes_compared')):
        raise Refused(f'{source}: bytes_compared must be a positive integer')
    if not _exact_nonneg_int(data.get('differing_bytes')):
        raise Refused(f'{source}: differing_bytes must be a non-negative integer')
    channels = data.get('channels')
    expected_channels = TABLE_GATE_CHANNELS[profile]
    if not isinstance(channels, dict) or set(channels) != expected_channels:
        raise Refused(f'{source}: channels must hold exact keys {sorted(expected_channels)} for profile {profile!r}')
    differences = data.get('differences')
    if not isinstance(differences, list):
        raise Refused(f'{source}: differences must be a list')

    total_bytes = total_diff = 0
    differing_channels = set()
    observed = []
    for name in sorted(channels):
        entry = channels[name]
        if not isinstance(entry, dict):
            raise Refused(f'{source}: channels.{name} must be an object')
        if not _exact_pos_int(entry.get('bytes')):
            raise Refused(f'{source}: channels.{name}.bytes must be a positive integer')
        if not _exact_nonneg_int(entry.get('differing_bytes')):
            raise Refused(f'{source}: channels.{name}.differing_bytes must be a non-negative integer')
        if not _exact_nonneg_int(entry.get('differing_states')):
            raise Refused(f'{source}: channels.{name}.differing_states must be a non-negative integer')
        if entry['differing_bytes'] > entry['bytes'] or entry['differing_states'] > data['states']:
            raise Refused(f'{source}: channels.{name} differing counts exceed compared totals')
        if (entry['differing_bytes'] > 0) != (entry['differing_states'] > 0):
            raise Refused(f'{source}: channels.{name} differing_bytes and differing_states disagree on zero')
        total_bytes += entry['bytes']
        total_diff += entry['differing_bytes']
        if entry['differing_bytes'] > 0:
            differing_channels.add(name)
            observed.append(((name,), dict(channel=name, differing_bytes=entry['differing_bytes'],
                                           differing_states=entry['differing_states'])))
    if total_bytes != data['bytes_compared'] or total_diff != data['differing_bytes']:
        raise Refused(f'{source}: channel byte sums disagree with top-level totals')

    example_channels = set()
    for index, item in enumerate(differences):
        loc = f'{source}: differences[{index}]'
        if not isinstance(item, dict):
            raise Refused(f'{loc} must be an object')
        ch = item.get('channel')
        field = item.get('field')
        if not isinstance(ch, str) or ch not in differing_channels:
            raise Refused(f'{loc}: channel {ch!r} is not a differing channel')
        if not _nonempty_str(field, stripped=True):
            raise Refused(f'{loc}: field must be a non-empty string')
        example_channels.add(ch)
    if differing_channels != example_channels:
        missing = sorted(differing_channels - example_channels)
        raise Refused(f'{source}: differing channel(s) have no located examples: ' + ', '.join(missing))
    return observed


def _parse_engine_table_diff_item(item, loc):
    if isinstance(item, str):
        if ': ' not in item:
            raise Refused(f'{loc}: expected "<path>: <detail>", got {item!r}')
        path, detail = item.split(': ', 1)
        if not _nonempty_str(path, stripped=True) or not _nonempty_str(detail):
            raise Refused(f'{loc}: empty path or detail in {item!r}')
        if detail.startswith('structure differs ('):
            raise Refused(f'{loc}: structure break stops tables_differences early; later leaves were not compared')
        return path, dict(path=path, detail=detail)
    if isinstance(item, dict):
        if item.get('truncated') is True:
            raise Refused(f'{loc}: entry is marked truncated')
        path = item.get('path')
        kind = item.get('kind')
        if not _nonempty_str(path, stripped=True):
            raise Refused(f'{loc}: path must be a non-empty string')
        if not _nonempty_str(kind):
            raise Refused(f'{loc}: kind must be a non-empty string')
        if kind == 'structure_break':
            raise Refused(f'{loc}: structure_break stops comparison early; later leaves were not compared')
        detail = item.get('detail')
        if detail is not None and not _nonempty_str(detail):
            raise Refused(f'{loc}: detail must be a non-empty string when present')
        record = dict(path=path, kind=kind)
        if detail is not None:
            record['detail'] = detail
        return path, record
    raise Refused(f'{loc}: difference entry must be a string or object')


def parse_engine_tables(data, source='engine-tables comparison'):
    """Extract observed differences from an engine-tables leaf comparison report."""
    if not isinstance(data, dict):
        raise Refused(f'{source}: must be a JSON object')
    if 'live_differences' in data and 'live_equal' in data:
        # v2e_phase_profile.pricer_tables form
        entries = data.get('entries')
        if not _exact_pos_int(entries):
            raise Refused(f'{source}: entries must be a positive integer')
        equal = data.get('live_equal')
        if not _exact_bool(equal):
            raise Refused(f'{source}: live_equal must be a boolean')
        diffs = data.get('live_differences')
        if not isinstance(diffs, list):
            raise Refused(f'{source}: live_differences must be a list')
        if equal is not (len(diffs) == 0):
            raise Refused(f'{source}: live_equal={equal!r} disagrees with len(live_differences)={len(diffs)}')
        if len(diffs) >= _PRICER_TABLES_SLICE_LIMIT:
            raise Refused(f'{source}: live_differences has {len(diffs)} entries (pricer_tables truncates at {_PRICER_TABLES_SLICE_LIMIT})')
    else:
        schema = data.get('schema')
        if schema is not None and schema != ENGINE_TABLES_SCHEMA:
            raise Refused(f'{source}: unexpected schema {schema!r}, expected {ENGINE_TABLES_SCHEMA!r}')
        entries = data.get('entries')
        if not _exact_pos_int(entries):
            raise Refused(f'{source}: entries must be a positive integer')
        equal = data.get('equal')
        if not _exact_bool(equal):
            raise Refused(f'{source}: equal must be a boolean')
        if 'truncated' in data:
            if not _exact_bool(data['truncated']):
                raise Refused(f'{source}: truncated must be a boolean')
            if data['truncated']:
                raise Refused(f'{source}: comparison is truncated; unnamed differences may remain')
        diffs = data.get('differences')
        if not isinstance(diffs, list):
            raise Refused(f'{source}: differences must be a list')
        if equal is not (len(diffs) == 0):
            raise Refused(f'{source}: equal={equal!r} disagrees with len(differences)={len(diffs)}')
        if 'limit' in data and data['limit'] is not None:
            if not _exact_pos_int(data['limit']):
                raise Refused(f'{source}: limit must be a positive integer or null')
            if len(diffs) >= data['limit']:
                raise Refused(f'{source}: differences reached limit ({data["limit"]}); comparison may be truncated')

    observed = []
    seen = set()
    for index, item in enumerate(diffs):
        path, record = _parse_engine_table_diff_item(item, f'{source}: differences[{index}]')
        if path in seen:
            raise Refused(f'{source}: duplicate differing engine-table path {path!r}')
        seen.add(path)
        observed.append(((path,), record))
    return 'engine_tables', observed


def _extract_row_divergences(game_id, status, first_div, loc):
    if status in REFUSED_STATUSES:
        raise Refused(f'{loc}: refused status {status!r} (game {game_id})')
    if not isinstance(status, str) or not _STATUS_RE.fullmatch(status):
        raise Refused(f'{loc}: malformed status {status!r}')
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
        if not isinstance(entry, dict):
            raise Refused(f'{loc}: first_divergence[{idx}] must be an object')
        field = entry.get('field')
        if not _nonempty_str(field, stripped=True):
            raise Refused(f'{loc}: first_divergence[{idx}].field must be a non-empty string')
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


def parse_random_play(data, source='random-play receipt'):
    """Extract observed first-divergences from a random-play receipt."""
    if not isinstance(data, dict):
        raise Refused(f'{source}: must be a JSON object')
    if 'protocol_completed' in data:
        if not _exact_bool(data['protocol_completed']):
            raise Refused(f'{source}: protocol_completed must be a boolean')
        if not data['protocol_completed']:
            raise Refused(f'{source}: protocol_completed is false')
    if 'truncated' in data:
        if not _exact_bool(data['truncated']):
            raise Refused(f'{source}: truncated must be a boolean')
        if data['truncated']:
            raise Refused(f'{source}: receipt is truncated')

    has_rows = 'rows' in data
    has_first = 'first_divergences' in data
    if not has_rows and not has_first:
        raise Refused(f'{source}: must carry "rows" (fidelity trace) or "first_divergences" (compact receipt)')

    rows_observed = None
    if has_rows:
        rows = data['rows']
        if not isinstance(rows, list) or not rows:
            raise Refused(f'{source}: rows must be a non-empty list')
        seen_games = set()
        counts = {}
        matched = 0
        rows_observed = []
        for index, row in enumerate(rows):
            loc = f'{source}: rows[{index}]'
            if not isinstance(row, dict):
                raise Refused(f'{loc} must be an object')
            game_id = row.get('game_id')
            status = row.get('status')
            if not _exact_nonneg_int(game_id):
                raise Refused(f'{loc}: game_id must be a non-negative integer')
            if game_id in seen_games:
                raise Refused(f'{loc}: duplicate game_id {game_id}')
            seen_games.add(game_id)
            if not isinstance(status, str) or not _STATUS_RE.fullmatch(status):
                raise Refused(f'{loc}: malformed status {status!r}')
            counts[status] = counts.get(status, 0) + 1
            if status in MATCHED_STATUSES:
                matched += 1
            rows_observed.extend(_extract_row_divergences(game_id, status, row.get('first_divergence'), loc))

        if 'status_counts' in data:
            sc = data['status_counts']
            if not isinstance(sc, dict) or not all(isinstance(k, str) and _exact_nonneg_int(v) for k, v in sc.items()):
                raise Refused(f'{source}: status_counts must map status names to non-negative integers')
            nonzero = {k: v for k, v in sc.items() if v > 0}
            if nonzero != counts:
                raise Refused(f'{source}: status_counts disagrees with rows')
        if 'matched' in data:
            if not _exact_nonneg_int(data['matched']) or data['matched'] != matched:
                raise Refused(f'{source}: matched disagrees with rows')
        if 'remaining_or_nonmatched' in data:
            if not _exact_nonneg_int(data['remaining_or_nonmatched']) or data['remaining_or_nonmatched'] != len(rows) - matched:
                raise Refused(f'{source}: remaining_or_nonmatched disagrees with rows')
        if 'games' in data:
            if not _exact_pos_int(data['games']) or data['games'] != len(rows):
                raise Refused(f'{source}: games disagrees with len(rows)')
        if 'mismatches' in data:
            if not _exact_nonneg_int(data['mismatches']) or data['mismatches'] != len(rows) - matched:
                raise Refused(f'{source}: mismatches disagrees with rows')

    first_observed = None
    if has_first:
        games = data.get('games')
        matched = data.get('matched')
        mismatches = data.get('mismatches')
        if not _exact_pos_int(games):
            raise Refused(f'{source}: games must be a positive integer')
        if not _exact_nonneg_int(matched) or not _exact_nonneg_int(mismatches):
            raise Refused(f'{source}: matched and mismatches must be non-negative integers')
        if matched + mismatches != games:
            raise Refused(f'{source}: matched ({matched}) + mismatches ({mismatches}) != games ({games})')
        entries = data['first_divergences']
        if not isinstance(entries, list):
            raise Refused(f'{source}: first_divergences must be a list')
        if len(entries) != mismatches:
            raise Refused(f'{source}: len(first_divergences)={len(entries)} != mismatches={mismatches}')
        first_observed = []
        seen_games = set()
        for index, entry in enumerate(entries):
            loc = f'{source}: first_divergences[{index}]'
            if not isinstance(entry, dict):
                raise Refused(f'{loc} must be an object')
            game_id = entry.get('game_id')
            status = entry.get('status')
            if not _exact_nonneg_int(game_id):
                raise Refused(f'{loc}: game_id must be a non-negative integer')
            if game_id in seen_games:
                raise Refused(f'{loc}: duplicate game_id {game_id}')
            seen_games.add(game_id)
            if status in MATCHED_STATUSES:
                raise Refused(f'{loc}: matched status {status!r} cannot appear in first_divergences')
            if 'first_divergence' in entry:
                first_observed.extend(_extract_row_divergences(game_id, status, entry['first_divergence'], loc))
            elif 'field' in entry:
                field = entry['field']
                fd = None if field is None else [dict(field=field)]
                first_observed.extend(_extract_row_divergences(game_id, status, fd, loc))
            else:
                raise Refused(f'{loc}: entry must carry "first_divergence" or "field"')

    if rows_observed is not None and first_observed is not None:
        if [k for k, _ in rows_observed] != [k for k, _ in first_observed]:
            raise Refused(f'{source}: rows and first_divergences disagree')
        return 'random_play', rows_observed
    return 'random_play', rows_observed if rows_observed is not None else first_observed


# ------------------------------------------------------------------------------------------------ check engine

def check(declared_data, *, table_gate_reports=(), engine_tables_reports=(), random_play_reports=(),
          strict_unused=False, declared_path=None, declared_sha256=None):
    """Compare validated comparison outputs against a validated declared-differences list.

    Each report tuple is ``(label, data, sha256_or_none)``. Returns ``(exit_code, result_dict)``.
    Raises ``Refused`` on any malformed input or declaration.
    """
    if not _exact_bool(strict_unused):
        raise Refused('strict_unused must be a boolean')
    parsed_declared = validate_declared(declared_data, source=str(declared_path or 'declared list'))
    total_inputs = len(table_gate_reports) + len(engine_tables_reports) + len(random_play_reports)
    if total_inputs == 0:
        raise Refused('at least one comparison input (--table-gate, --engine-tables, or --random-play) is required')

    declared_map = parsed_declared['declared']
    used_keys = {section: set() for section in SECTIONS}
    input_summaries = []
    matched = []
    unnamed = []

    def process(section, observed, label, digest):
        input_summaries.append(dict(section=section, source=label, sha256=digest, observed_count=len(observed)))
        for key, record in observed:
            if key in declared_map[section]:
                used_keys[section].add(key)
                matched.append(dict(section=section, source=label, observed=record,
                                    declared=declared_map[section][key]))
            else:
                unnamed.append(dict(section=section, source=label, observed=record))

    for label, data, digest in table_gate_reports:
        section, observed = parse_table_gate(data, source=label)
        process(section, observed, label, digest)
    for label, data, digest in engine_tables_reports:
        section, observed = parse_engine_tables(data, source=label)
        process(section, observed, label, digest)
    for label, data, digest in random_play_reports:
        section, observed = parse_random_play(data, source=label)
        process(section, observed, label, digest)

    unused = []
    for section in SECTIONS:
        for key, record in declared_map[section].items():
            if key not in used_keys[section]:
                unused.append(dict(section=section, declared=record))

    passed = (len(unnamed) == 0) and (not strict_unused or len(unused) == 0)
    result = dict(
        schema=RESULT_SCHEMA,
        passed=passed,
        strict_unused=strict_unused,
        change=parsed_declared['change'],
        declared_path=None if declared_path is None else str(declared_path),
        declared_sha256=declared_sha256,
        inputs=input_summaries,
        counts=dict(
            inputs=len(input_summaries),
            observed=len(matched) + len(unnamed),
            matched=len(matched),
            unnamed=len(unnamed),
            unused_declarations=len(unused),
        ),
        matched=matched,
        unnamed=unnamed,
        unused_declarations=unused,
    )
    return (0 if passed else 1), result


def format_text(result):
    c = result['counts']
    verdict = 'PASS' if result['passed'] else 'FAIL'
    lines = [
        f"{verdict}: {c['observed']} observed difference(s) across {c['inputs']} input(s); "
        f"{c['matched']} named, {c['unnamed']} unnamed, {c['unused_declarations']} unused declaration(s)."
    ]
    for item in result['unnamed']:
        lines.append(f"  UNNAMED [{item['section']}] ({item['source']}): {json.dumps(item['observed'], sort_keys=True)}")
    for item in result['matched']:
        lines.append(
            f"  named [{item['section']}] ({item['source']}): {json.dumps(item['observed'], sort_keys=True)} "
            f"— {item['declared']['reason']}"
        )
    for item in result['unused_declarations']:
        lines.append(f"  unused [{item['section']}]: {json.dumps(item['declared'], sort_keys=True)}")
    return '\n'.join(lines)


def write_exclusive(path, text):
    """Create ``path`` exclusively, flush and fsync; remove on failure."""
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


def _make_parser():
    class Parser(argparse.ArgumentParser):
        def error(self, message):
            raise Refused(f'{self.prog}: {message}')

    parser = Parser(
        prog='python scripts/check_declared_differences.py',
        add_help=False,
        description='Check comparison outputs against a committed named list of declared differences. '
                    'Exit 0 pass, 1 unnamed difference, 2 refused or error.',
    )
    parser.add_argument('--declared', required=True, help='path to committed declared-differences JSON')
    parser.add_argument('--table-gate', action='append', default=[], help='table gate JSON report (leg 1 or leg 2)')
    parser.add_argument('--engine-tables', action='append', default=[], help='engine-tables leaf comparison JSON')
    parser.add_argument('--random-play', action='append', default=[], help='random-play receipt JSON')
    parser.add_argument('--strict-unused', action='store_true', help='fail (exit 1) if any declared entry was not observed')
    parser.add_argument('--json', dest='json_out', help='write structured result JSON here exclusively (refused if exists)')
    return parser


def _main(argv):
    args = _make_parser().parse_args(argv)
    out = Path(args.json_out) if args.json_out else None
    if out is not None and (out.exists() or out.is_symlink()):
        raise Refused(f'{out}: exists; report is created exclusively and never replaced')

    declared_data, declared_sha = load_json_file(args.declared, 'declared-differences')
    tg = [(p, *load_json_file(p, 'table-gate report')) for p in args.table_gate]
    et = [(p, *load_json_file(p, 'engine-tables comparison')) for p in args.engine_tables]
    rp = [(p, *load_json_file(p, 'random-play receipt')) for p in args.random_play]

    code, result = check(
        declared_data,
        table_gate_reports=tg,
        engine_tables_reports=et,
        random_play_reports=rp,
        strict_unused=bool(args.strict_unused),
        declared_path=args.declared,
        declared_sha256=declared_sha,
    )
    text = json.dumps(result, indent=2, sort_keys=True) + '\n'
    print(format_text(result))
    sys.stdout.flush()
    if out is not None:
        write_exclusive(out, text)
    return code


def main(argv=None):
    """CLI entry point: 0 pass, 1 fail (unnamed difference), 2 refused/error. Never raises."""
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
