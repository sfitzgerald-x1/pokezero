#!/usr/bin/env python3
"""Check all four mandatory comparison leg outputs against a committed named list of declared differences.

Standalone fail-closed policy check: reads outputs produced by unmodified, compare-only
tools and fails (exit 1) on any observed difference not explicitly named in the committed
declared-differences file, or on any unused required declaration. No policy is placed
inside any comparison tool. The script refuses (exit 2) whenever it cannot prove it saw
everything: there is ONE mode (all four legs mandatory, no reduced modes), ONE encoding
profile (``complete``), ONE engine-table difference form (native strings), and ONE
random-play receipt schema (closed ``pokezero.pin_gate_receipt.v1``).

Mandatory legs (exactly one report per leg; repeated or missing arguments refuse):
1. ``--table-gate-leaves``: leg 1 differing-leaf report (``pokezero.table-gate.report``).
2. ``--table-gate-encoding``: leg 2 ``complete`` encoding report (``pokezero.table_gate.v1``).
3. ``--engine-tables``: uncapped engine-tables leaf comparison (``pokezero.engine-tables.comparison.v1``).
4. ``--random-play``: closed pin-gate receipt (``pokezero.pin_gate_receipt.v1``), paired with
   mandatory ``--expected-pairs N`` and ``--registered-range LO HI``.

Exit codes:
- 0: all four legs admitted and verified complete, every observed difference named,
  and every required declaration observed.
- 1: at least one unnamed difference or unused required declaration.
- 2: refused or failed for any reason.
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

try:
    from gpu_engine import pin_gate_receipt as PGR
except ModuleNotFoundError:
    _ROOT = str(Path(__file__).resolve().parents[1])
    if _ROOT not in sys.path:
        sys.path.insert(0, _ROOT)
    from gpu_engine import pin_gate_receipt as PGR

Refused = PGR.Refused

DECLARED_SCHEMA = 'pokezero.declared-differences.v1'
RESULT_SCHEMA = 'pokezero.declared-differences-check.v1'
TABLE_GATE_REPORT_SCHEMA = 'pokezero.table-gate.report'
TABLE_GATE_ENCODING_SCHEMA = 'pokezero.table_gate.v1'
ENGINE_TABLES_SCHEMA = 'pokezero.engine-tables.comparison.v1'
PIN_GATE_RECEIPT_SCHEMA = PGR.SCHEMA

ENCODING_PROFILE = 'complete'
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
ENCODING_CHANNELS = frozenset(ENCODING_CHANNEL_OUTPUTS)

SECTIONS = ('table_gate_leaves', 'table_gate_channels', 'engine_tables', 'random_play')
SECTION_SET = frozenset(SECTIONS)

DECLARED_KEYS = frozenset(('schema', 'change', 'declared'))

TABLE_GATE_FAMILIES = frozenset(('observation', 'calculator', 'binding'))
K1_OBSERVATION = ('.belief.law_valid', '.belief.law_logp', '.belief.law_p1', '.belief.law_count')
K1_CALCULATOR_PREFIX = 'k.'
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
_CENSUS_SIDE_KEYS = frozenset(('belief_tokens_known', 'reason_2', 'conflict'))
_ENCODING_CHANNEL_KEYS = frozenset(('bytes', 'differing_bytes', 'differing_states'))
_ENCODING_DIFF_KEYS = frozenset(('channel', 'field', 'state', 'game', 'step', 'seat', 'position', 'a', 'b'))

ENGINE_TABLES_KEYS = frozenset((
    'schema', 'entries_base', 'entries_head', 'base_digest', 'head_digest',
    'equal', 'uncapped', 'truncated', 'limit', 'differences',
))


# ------------------------------------------------------------------------------------------------ JSON / primitive guards

_exact_int = PGR.exact_int
_exact_nonneg_int = PGR.exact_nonneg_int
_exact_pos_int = PGR.exact_pos_int
_exact_bool = PGR.exact_bool
_exact_hex = PGR.exact_hex
_nonempty_str = PGR.nonempty_str
_check_exact_keys = PGR.check_exact_keys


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


def parse_json_text(text, what='JSON'):
    """Parse a strict JSON object: rejects duplicate keys and any non-finite float (incl. 1e999)."""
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
    return parse_json_text(text, f'{what} file {p}'), digest


# ------------------------------------------------------------------------------------------------ declared list

def _extract_optional(entry, base_keys, loc):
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
        opt, reason = entry['optional'], entry['optional_reason']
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
    PGR.reject_nonfinite_tree(data, source)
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
                key, record = (family, path), dict(family=family, path=path, reason=reason, optional=opt)
            elif section == 'table_gate_channels':
                opt, opt_reason = _extract_optional(entry, {'channel', 'reason'}, loc)
                channel, reason = entry['channel'], entry['reason']
                if not isinstance(channel, str) or channel not in ENCODING_CHANNELS:
                    raise Refused(f'{loc}: channel must be one of {sorted(ENCODING_CHANNELS)}, got {channel!r}')
                if not _nonempty_str(reason):
                    raise Refused(f'{loc}: reason must be a non-empty string')
                key, record = (channel,), dict(channel=channel, reason=reason, optional=opt)
            elif section == 'engine_tables':
                opt, opt_reason = _extract_optional(entry, {'path', 'reason'}, loc)
                path, reason = entry['path'], entry['reason']
                if not _nonempty_str(path, stripped=True, no_wildcards=True) or ': ' in path:
                    raise Refused(f'{loc}: path must be a non-empty exact table leaf path without wildcards or ": "')
                if not _nonempty_str(reason):
                    raise Refused(f'{loc}: reason must be a non-empty string')
                key, record = (path,), dict(path=path, reason=reason, optional=opt)
            elif section == 'random_play':
                opt, opt_reason = _extract_optional(entry, {'pair', 'step', 'field', 'reason'}, loc)
                pair, step, field, reason = entry['pair'], entry['step'], entry['field'], entry['reason']
                if not _exact_nonneg_int(pair) or not _exact_nonneg_int(step):
                    raise Refused(f'{loc}: pair and step must be non-negative integers')
                if not _nonempty_str(field, stripped=True, no_wildcards=True):
                    raise Refused(f'{loc}: field must be a non-empty exact field name without wildcards')
                if not _nonempty_str(reason):
                    raise Refused(f'{loc}: reason must be a non-empty string')
                key, record = (pair, step, field), dict(pair=pair, step=step, field=field, reason=reason, optional=opt)
            else:
                raise Refused(f'{loc}: unsupported section {section!r}')

            if opt:
                record['optional_reason'] = opt_reason
            if key in normalized[section]:
                raise Refused(f'{loc}: duplicate declaration for {key!r}')
            normalized[section][key] = record

    return dict(schema=data['schema'], change=data['change'], declared=normalized)


# ------------------------------------------------------------------------------------------------ leg 1: table gate leaves

def _is_k1(family, path):
    return (family == 'observation' and path in K1_OBSERVATION) or (
        family == 'calculator' and path.startswith(K1_CALCULATOR_PREFIX)
    )


def _check_side_ids(value, loc, *, nested=False):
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
    PGR.reject_nonfinite_tree(data, source)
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
    _check_exact_keys(sim, {'commit'}, f'{source}: simulator')
    if not _exact_hex(sim['commit'], (40, 64)):
        raise Refused(f'{source}: simulator.commit must be a canonical hex id')

    for key in ('leaves', 'bytes'):
        if not _exact_pos_int(data[key]):
            raise Refused(f'{source}: {key} must be a positive integer')
    if not _exact_nonneg_int(data['differing_leaves']) or not _exact_nonneg_int(data['examples']):
        raise Refused(f'{source}: differing_leaves and examples must be non-negative integers')
    if not _exact_bool(data['identical']) or data['identical'] is not (data['differing_leaves'] == 0):
        raise Refused(f'{source}: identical={data["identical"]!r} disagrees with differing_leaves={data["differing_leaves"]}')

    measured, shapes = data['measured'], data['shapes']
    _check_exact_keys(measured, TABLE_GATE_FAMILIES, f'{source}: measured')
    _check_exact_keys(shapes, TABLE_GATE_FAMILIES, f'{source}: shapes')
    measured_leaves_total = measured_bytes_total = 0
    for family in TABLE_GATE_FAMILIES:
        mf, sf = measured[family], shapes[family]
        if not isinstance(mf, dict) or not isinstance(sf, dict) or not mf or set(mf) != set(sf):
            raise Refused(f'{source}: measured.{family} and shapes.{family} must be matching non-empty objects')
        for leaf_path, bcount in mf.items():
            if not _nonempty_str(leaf_path, stripped=True) or not _exact_pos_int(bcount):
                raise Refused(f'{source}: measured.{family}[{leaf_path!r}] must map a leaf path to positive bytes')
            sh = sf[leaf_path]
            if not isinstance(sh, list) or not all(_exact_pos_int(n) for n in sh):
                raise Refused(f'{source}: shapes.{family}[{leaf_path!r}] must be a list of positive integers')
            if bcount % math.prod(sh) != 0:
                raise Refused(f'{source}: measured.{family}[{leaf_path!r}]={bcount} is not a multiple of shape size {math.prod(sh)}')
            measured_leaves_total += 1
            measured_bytes_total += bcount

    families = data['families']
    _check_exact_keys(families, TABLE_GATE_FAMILIES, f'{source}: families')
    fam_leaves = fam_bytes = fam_diff_leaves = 0
    for family in TABLE_GATE_FAMILIES:
        entry = families[family]
        _check_exact_keys(entry, _FAMILY_KEYS, f'{source}: families.{family}')
        if not all(_exact_nonneg_int(entry[k]) for k in _FAMILY_KEYS):
            raise Refused(f'{source}: families.{family} counts must be non-negative integers')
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

    differing = data['differing']
    if not isinstance(differing, list) or len(differing) != data['differing_leaves']:
        raise Refused(f'{source}: differing must be a list of length differing_leaves ({data["differing_leaves"]})')

    observed = []
    seen = set()
    by_family_leaves = {f: 0 for f in TABLE_GATE_FAMILIES}
    by_family_bytes = {f: 0 for f in TABLE_GATE_FAMILIES}
    for index, item in enumerate(differing):
        loc = f'{source}: differing[{index}]'
        _check_exact_keys(item, _DIFFERING_LEAF_KEYS, loc)
        family, path, kinds, diff_bytes = item['family'], item['path'], item['kinds'], item['differing_bytes']
        if not isinstance(family, str) or family not in TABLE_GATE_FAMILIES or path not in measured[family]:
            raise Refused(f'{loc}: leaf {family}:{path!r} is not in measured')
        if kinds != ['bytes']:
            raise Refused(f'{loc}: kinds must be ["bytes"], got {kinds!r}')
        if not _exact_pos_int(diff_bytes) or diff_bytes > measured[family][path]:
            raise Refused(f'{loc}: differing_bytes must be in 1..measured[{family}:{path}]')
        expected_shape = shapes[family][path]
        for sk in ('base_shape', 'head_shape'):
            sv = item[sk]
            if not isinstance(sv, list) or not all(_exact_pos_int(n) for n in sv) or sv != expected_shape:
                raise Refused(f'{loc}: {sk}={sv!r} disagrees with measured shape {expected_shape!r}')
        key = (family, path)
        if key in seen:
            raise Refused(f'{loc}: duplicate differing leaf {family}:{path}')
        seen.add(key)
        by_family_leaves[family] += 1
        by_family_bytes[family] += diff_bytes
        observed.append((key, dict(family=family, path=path, kinds=list(kinds), differing_bytes=diff_bytes)))

    for family in TABLE_GATE_FAMILIES:
        if (by_family_leaves[family] != families[family]['differing_leaves']
                or by_family_bytes[family] != families[family]['differing_bytes']):
            raise Refused(f'{source}: differing counts for {family} disagree with families.{family}')

    # Reconcile K1 counts exactly against the K1 leaves in the report (matching table_gate_rule.check_report).
    k1 = data['k1']
    _check_exact_keys(k1, _K1_KEYS, f'{source}: k1')
    if not all(_exact_nonneg_int(k1[k]) for k in _K1_KEYS):
        raise Refused(f'{source}: k1 counts must be non-negative integers')
    if k1['rows'] < 2:
        raise Refused(f'{source}: k1.rows must be >= 2')
    if not all(p in measured['observation'] for p in K1_OBSERVATION):
        raise Refused(f'{source}: observation family is missing required K1 leaves')
    if not all(shapes['observation'][p] and shapes['observation'][p][0] == k1['rows'] for p in K1_OBSERVATION):
        raise Refused(f'{source}: K1 observation leaf shapes disagree with k1.rows={k1["rows"]}')
    if not any(p.startswith(K1_CALCULATOR_PREFIX) and shapes['calculator'][p]
               and shapes['calculator'][p][0] == k1['rows'] for p in measured['calculator']):
        raise Refused(f'{source}: no calculator K1 leaf on the {k1["rows"]}-row species axis')
    k1_leaves = [(f, p) for f in TABLE_GATE_FAMILIES for p in measured[f] if _is_k1(f, p)]
    k1_want = dict(
        leaves=len(k1_leaves),
        bytes=sum(measured[f][p] for f, p in k1_leaves),
        differing_leaves=sum(1 for d in differing if _is_k1(d['family'], d['path'])),
        differing_bytes=sum(d['differing_bytes'] for d in differing if _is_k1(d['family'], d['path'])),
    )
    for k, want in k1_want.items():
        if k1[k] != want:
            raise Refused(f'{source}: k1.{k}={k1[k]} disagrees with report K1 leaves ({want})')

    ex_list = data['differences']
    if not isinstance(ex_list, list) or len(ex_list) != min(data['examples'], len(differing)):
        raise Refused(f'{source}: len(differences) != min(examples, differing_leaves)')
    for idx, ex in enumerate(ex_list):
        loc = f'{source}: differences[{idx}]'
        _check_exact_keys(ex, _EXAMPLE_LEAF_KEYS, loc)
        ref = differing[idx]
        if ((ex['family'], ex['path'], ex['kinds']) != (ref['family'], ref['path'], ref['kinds'])
                or not _exact_pos_int(ex['differing_bytes']) or ex['differing_bytes'] != ref['differing_bytes']):
            raise Refused(f'{loc} disagrees with differing[{idx}]')
        shape = shapes[ex['family']][ex['path']]
        at = ex['entry']
        inside = (at is None) if not shape else (
            isinstance(at, list) and len(at) == len(shape)
            and all(_exact_nonneg_int(i) and i < n for i, n in zip(at, shape))
        )
        if not inside:
            raise Refused(f'{loc}.entry={at!r} is outside measured shape {shape!r}')
        shape_suffix = str(shape)
        if (not _nonempty_str(ex['base']) or ex['base'] != ex['head']
                or not ex['base'].endswith(shape_suffix) or len(ex['base']) <= len(shape_suffix)):
            raise Refused(f'{loc}: base/head descriptors must match dtype{shape_suffix}')

    return observed


# ------------------------------------------------------------------------------------------------ leg 2: table gate encoding

def parse_table_gate_encoding(data, source='table-gate encoding report'):
    """Validate a closed leg-2 complete encoding report (pokezero.table_gate.v1) and extract differing channels."""
    PGR.reject_nonfinite_tree(data, source)
    _check_exact_keys(data, TABLE_GATE_ENCODING_KEYS, source)
    if data['schema'] != TABLE_GATE_ENCODING_SCHEMA:
        raise Refused(f'{source}: expected schema={TABLE_GATE_ENCODING_SCHEMA!r}, got {data["schema"]!r}')
    if data['profile'] != ENCODING_PROFILE:
        raise Refused(f'{source}: only profile={ENCODING_PROFILE!r} is admitted, got {data["profile"]!r}')
    if not _exact_pos_int(data['states']) or not _exact_pos_int(data['bytes_compared']):
        raise Refused(f'{source}: states and bytes_compared must be positive integers')
    if not _exact_nonneg_int(data['differing_bytes']):
        raise Refused(f'{source}: differing_bytes must be a non-negative integer')

    census = data['census']
    _check_exact_keys(census, {'a', 'b'}, f'{source}: census')
    for side in ('a', 'b'):
        cs = census[side]
        _check_exact_keys(cs, _CENSUS_SIDE_KEYS, f'{source}: census.{side}')
        if not all(_exact_nonneg_int(cs[k]) for k in _CENSUS_SIDE_KEYS):
            raise Refused(f'{source}: census.{side} counts must be non-negative integers')
        if cs['reason_2'] > cs['belief_tokens_known'] or cs['conflict'] > cs['belief_tokens_known']:
            raise Refused(f'{source}: census.{side} subset count exceeds belief_tokens_known')

    channels = data['channels']
    _check_exact_keys(channels, ENCODING_CHANNELS, f'{source}: channels')
    differences = data['differences']
    if not isinstance(differences, list):
        raise Refused(f'{source}: differences must be a list')

    total_bytes = total_diff = 0
    differing_channels = set()
    observed = []
    for name in sorted(channels):
        entry = channels[name]
        loc = f'{source}: channels.{name}'
        _check_exact_keys(entry, _ENCODING_CHANNEL_KEYS, loc)
        if (not _exact_pos_int(entry['bytes'])
                or not _exact_nonneg_int(entry['differing_bytes'])
                or not _exact_nonneg_int(entry['differing_states'])):
            raise Refused(f'{loc}: invalid byte/state counts')
        if entry['differing_bytes'] > entry['bytes'] or entry['differing_states'] > data['states']:
            raise Refused(f'{loc}: differing counts exceed compared totals')
        if (entry['differing_bytes'] > 0) != (entry['differing_states'] > 0):
            raise Refused(f'{loc}: differing_bytes and differing_states disagree on zero')
        total_bytes += entry['bytes']
        total_diff += entry['differing_bytes']
        if entry['differing_bytes'] > 0:
            differing_channels.add(name)
            observed.append(((name,), dict(
                channel=name,
                differing_bytes=entry['differing_bytes'],
                differing_states=entry['differing_states'],
                outputs=list(ENCODING_CHANNEL_OUTPUTS[name]),
            )))
    if total_bytes != data['bytes_compared'] or total_diff != data['differing_bytes']:
        raise Refused(f'{source}: channel byte sums disagree with top-level totals')

    example_channels = set()
    for index, item in enumerate(differences):
        loc = f'{source}: differences[{index}]'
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
        if type(item['a']) not in (int, float, bool) or type(item['b']) not in (int, float, bool) or item['a'] == item['b']:
            raise Refused(f'{loc}: a and b must be unequal scalar values')
        example_channels.add(ch)
    if differing_channels != example_channels:
        missing = sorted(differing_channels - example_channels)
        raise Refused(f'{source}: differing channel(s) have no located examples: ' + ', '.join(missing))
    return observed


# ------------------------------------------------------------------------------------------------ leg 3: engine tables

def _parse_engine_table_diff_item(item, loc):
    if not isinstance(item, str):
        raise Refused(f'{loc}: difference entry must be a native "<path>: <detail>" string')
    if ': ' not in item:
        raise Refused(f'{loc}: expected "<path>: <detail>", got {item!r}')
    path, detail = item.split(': ', 1)
    if not _nonempty_str(path, stripped=True) or not _nonempty_str(detail, stripped=True):
        raise Refused(f'{loc}: empty or unstripped path/detail in {item!r}')
    if detail.startswith('structure differs'):
        raise Refused(f'{loc}: structure break stops tables_differences early; later leaves were not compared')
    if detail.startswith('present on one side only'):
        raise Refused(f'{loc}: present-on-one-side-only reports only the first extra leaf')
    return path, dict(path=path, detail=detail)


def parse_engine_tables(data, source='engine-tables comparison'):
    """Validate a closed, uncapped engine-tables leaf comparison (pokezero.engine-tables.comparison.v1)."""
    PGR.reject_nonfinite_tree(data, source)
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
    equal, uncapped, truncated = data['equal'], data['uncapped'], data['truncated']
    if not (_exact_bool(equal) and _exact_bool(uncapped) and _exact_bool(truncated)):
        raise Refused(f'{source}: equal, uncapped, and truncated must be exact booleans')
    if not uncapped:
        raise Refused(f'{source}: uncapped must be true (constructor_worlds.tables_differences caps at 20 by default)')
    if truncated:
        raise Refused(f'{source}: comparison is truncated; unnamed differences may remain')
    diffs = data['differences']
    if not isinstance(diffs, list):
        raise Refused(f'{source}: differences must be a list')
    if len(diffs) > entries_base:
        raise Refused(f'{source}: len(differences)={len(diffs)} exceeds entries_base={entries_base}')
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

def parse_random_play(data, expected_pairs, registered_range, source='random-play receipt'):
    """Validate the closed compact random-play receipt (pokezero.pin_gate_receipt.v1)."""
    observed = PGR.validate_receipt(data, expected_pairs=expected_pairs, registered_range=registered_range, source=source)
    cause_mm = sum(c['mismatches'] for c in data['causes'].values())
    if cause_mm > data['mismatches']:
        raise Refused(f'{source}: sum(causes.*.mismatches)={cause_mm} exceeds mismatches={data["mismatches"]}')
    return observed


# ------------------------------------------------------------------------------------------------ check engine

def check(declared_data, reports, *, expected_pairs, registered_range,
          declared_path=None, declared_sha256=None):
    """Compare all four mandatory comparison legs against a validated declared-differences list.

    ``reports`` is a sequence of 4 ``(leg, label, data, sha256_or_none)`` tuples covering
    all four legs in ``SECTIONS``. Missing, extra, or duplicate legs refuse before matching.
    Returns ``(exit_code, result_dict)``: 0 on pass, 1 on unnamed difference or unused
    required declaration. Raises ``Refused`` on any refusal condition.
    """
    if not _exact_pos_int(expected_pairs):
        raise Refused('expected_pairs must be a positive integer')
    reg_lo, reg_hi = PGR.validate_registered_range(registered_range, 'registered_range')
    if not isinstance(reports, (list, tuple)):
        raise Refused('reports must be a sequence of (leg, label, data, sha256) tuples')

    by_leg = {}
    for index, item in enumerate(reports):
        if not isinstance(item, tuple) or len(item) != 4:
            raise Refused(f'reports[{index}] must be a (leg, label, data, sha256) 4-tuple')
        leg, label, data, digest = item
        if not isinstance(leg, str) or leg not in SECTION_SET:
            raise Refused(f'reports[{index}]: unknown leg {leg!r}')
        if leg in by_leg:
            raise Refused(f'duplicate report for leg {leg!r}')
        by_leg[leg] = (label, data, digest)

    missing_legs = [leg for leg in SECTIONS if leg not in by_leg]
    if missing_legs:
        raise Refused('missing required leg(s): ' + ', '.join(missing_legs))

    parsed_declared = validate_declared(declared_data, source=str(declared_path or 'declared list'))
    declared_map = parsed_declared['declared']
    used_keys = {section: set() for section in SECTIONS}
    input_summaries = []
    matched = []
    unnamed = []
    encoding_meta = None
    rp_meta = None

    for leg in SECTIONS:
        label, data, digest = by_leg[leg]
        if leg == 'table_gate_leaves':
            observed = parse_table_gate_leaves(data, source=label)
        elif leg == 'table_gate_channels':
            observed = parse_table_gate_encoding(data, source=label)
            encoding_meta = dict(profile=data['profile'], channels_compared=sorted(data['channels']))
        elif leg == 'engine_tables':
            observed = parse_engine_tables(data, source=label)
        elif leg == 'random_play':
            observed = parse_random_play(data, expected_pairs, (reg_lo, reg_hi), source=label)
            rp_meta = dict(
                roster=dict(data['roster']),
                causes={k: dict(v) for k, v in data['causes'].items()},
                equal_speed_order_counts=dict(data['equal_speed_order_counts']),
            )
        else:
            raise Refused(f'unsupported leg {leg!r}')

        summary = dict(leg=leg, source=label, sha256=digest, observed_count=len(observed))
        if leg == 'table_gate_channels':
            summary.update(encoding_meta)
        input_summaries.append(summary)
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
        required_legs=list(SECTIONS),
        expected_random_play_pairs=expected_pairs,
        registered_range=[reg_lo, reg_hi],
        encoding_profile=encoding_meta['profile'],
        encoding_channels_compared=encoding_meta['channels_compared'],
        encoding_channel_policy=ENCODING_CHANNEL_POLICY,
        encoding_channel_outputs={k: list(v) for k, v in ENCODING_CHANNEL_OUTPUTS.items()},
        random_play_roster=rp_meta['roster'],
        random_play_causes=rp_meta['causes'],
        random_play_equal_speed_order_counts=rp_meta['equal_speed_order_counts'],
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
        f"{verdict}: {c['observed']} observed difference(s) across {c['inputs']} leg(s); "
        f"{c['matched']} named, {c['unnamed']} unnamed, {c['unused_required']} unused required declaration(s), "
        f"{c['optional_observed']}/{c['optional_total']} optional declaration(s) observed.",
        f"  encoding profile: {result['encoding_profile']} ({', '.join(result['encoding_channels_compared'])})",
        f"  encoding policy: {result['encoding_channel_policy']}",
        f"  random play: {result['expected_random_play_pairs']} pairs, registered range {result['registered_range']}",
    ]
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


def _parse_nonneg_int_arg(raw):
    if not re.fullmatch(r'0|[1-9][0-9]*', raw):
        raise Refused(f'expected non-negative integer, got {raw!r}')
    return int(raw)


class _StoreOnce(argparse.Action):
    """Refuse any repeated CLI argument."""

    def __call__(self, parser, namespace, values, option_string=None):
        if getattr(namespace, self.dest, None) is not None:
            raise Refused(f'repeated CLI argument {option_string}')
        setattr(namespace, self.dest, values)


def _make_parser():
    class Parser(argparse.ArgumentParser):
        def error(self, message):
            raise Refused(f'{self.prog}: {message}')

    parser = Parser(
        prog='python scripts/check_declared_differences.py',
        add_help=False,
        allow_abbrev=False,
        description='Check all four mandatory comparison leg outputs against a committed named list of declared differences. '
                    'Exit 0 pass, 1 unnamed difference or unused required declaration, 2 refused or error.',
    )
    parser.add_argument('--declared', action=_StoreOnce, required=True,
                        help='path to committed declared-differences JSON')
    parser.add_argument('--table-gate-leaves', action=_StoreOnce, required=True,
                        help='leg 1 table-gate differing-leaf JSON report (pokezero.table-gate.report)')
    parser.add_argument('--table-gate-encoding', action=_StoreOnce, required=True,
                        help='leg 2 complete table-gate encoding JSON report (pokezero.table_gate.v1)')
    parser.add_argument('--engine-tables', action=_StoreOnce, required=True,
                        help='leg 3 uncapped engine-tables leaf comparison JSON (pokezero.engine-tables.comparison.v1)')
    parser.add_argument('--random-play', action=_StoreOnce, required=True,
                        help='leg 4 closed pin-gate random-play receipt JSON (pokezero.pin_gate_receipt.v1)')
    parser.add_argument('--expected-pairs', action=_StoreOnce, required=True, type=_parse_positive_int_arg,
                        help='expected number of random-play game pairs')
    parser.add_argument('--registered-range', action=_StoreOnce, required=True, nargs=2, metavar=('LO', 'HI'),
                        type=_parse_nonneg_int_arg,
                        help='registered half-open constructor seed range [LO, HI)')
    parser.add_argument('--json', action=_StoreOnce, dest='json_out',
                        help='write structured receipt JSON here exclusively (refused if exists)')
    return parser


def _main(argv):
    args = _make_parser().parse_args(argv)
    out = Path(args.json_out) if args.json_out else None
    if out is not None and (out.exists() or out.is_symlink()):
        raise Refused(f'{out}: exists; report is created exclusively and never replaced')

    declared_data, declared_sha = load_json_file(args.declared, 'declared-differences')
    raw_legs = (
        ('table_gate_leaves', args.table_gate_leaves, 'table-gate leaves report'),
        ('table_gate_channels', args.table_gate_encoding, 'table-gate encoding report'),
        ('engine_tables', args.engine_tables, 'engine-tables comparison'),
        ('random_play', args.random_play, 'random-play receipt'),
    )
    reports = []
    for leg, path, what in raw_legs:
        data, digest = load_json_file(path, what)
        reports.append((leg, path, data, digest))

    code, result = check(
        declared_data,
        reports,
        expected_pairs=args.expected_pairs,
        registered_range=tuple(args.registered_range),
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
