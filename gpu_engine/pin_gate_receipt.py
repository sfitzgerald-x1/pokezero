"""Closed receipt schema and verdict evaluator for the random-play pin-move gate.

Pure stdlib only (no jax/numpy/pokezero imports). Enforces self-contained verdict rules:
unreachable-cause declarations backed by a sha256-verified census, and separate named mismatch
lists for random play and directed scenarios with unobserved-entry enforcement.
"""
from __future__ import annotations

from collections import namedtuple
import hashlib
import json
import math
from pathlib import Path
import re
from types import MappingProxyType

SCHEMA = 'pokezero.pin_gate_receipt.v1'
UNREACHABLE_SCHEMA = 'pokezero.pin_gate_unreachable.v1'
DECLARED_MISMATCHES_SCHEMA = 'pokezero.pin_gate_declared_mismatches.v1'
MIN_TRIGGERS = 20
REGISTERED_CONSTRUCTOR_RANGE = (3508000000, 3508020000)


class _ImmutableRecordMeta(type):
    def __call__(cls, *args, **kwargs):
        return cls.__new__(cls, *args, **kwargs)


class Refused(ValueError):
    """Receipt, unreachable declaration, or declared-mismatches file is malformed or unadmitted."""


def exact_int(value):
    return type(value) is int


def exact_nonneg_int(value):
    return type(value) is int and value >= 0


def exact_pos_int(value):
    return type(value) is int and value > 0


def exact_bool(value):
    return type(value) is bool


def exact_str(value):
    return type(value) is str


def exact_hex(value, lengths=(64,)):
    return type(value) is str and any(len(value) == n for n in lengths) and bool(_HEX_RE.fullmatch(value))


def nonempty_str(value, *, stripped=False, no_wildcards=False):
    if type(value) is not str or not value.strip():
        return False
    if stripped and value != value.strip():
        return False
    if no_wildcards and any(ch in value for ch in _WILDCARDS):
        return False
    return True


def _checked_record(value, cls, field_types, loc):
    """Enforce the 4-step immutable record validator checklist before any field access:
    1. exact type (subclasses refused);
    2. exact tuple length BEFORE indexing/attribute access;
    3. exact primitive type of every field (UserString / str subclass / bool-as-int refused);
    4. caller then performs value checks.
    """
    if type(value) is not cls:
        raise Refused(f'{loc}: expected exact {cls.__name__}, got {type(value).__name__}')
    if len(value) != len(cls._fields):
        raise Refused(f'{loc}: expected {len(cls._fields)} fields, got {len(value)}')
    for name, expected_type, item in zip(cls._fields, field_types, value):
        if type(item) is not expected_type:
            raise Refused(f'{loc}.{name}: expected exact {expected_type.__name__}, got {type(item).__name__}')
    return value


def _validate_any_record(value, loc='record'):
    for cls in _RECORD_TYPES:
        if type(value) is cls:
            return cls._validator(value, loc)
    raise Refused(f'{loc}: expected a registered record type, got {type(value).__name__}')


def record_digest(record) -> str:
    """Deterministic 64-hex SHA-256 covering every element of a validated immutable record (or tuple of records)."""
    if type(record) is tuple:
        validated = tuple(_validate_any_record(item, f'record[{i}]') for i, item in enumerate(record))
    else:
        validated = _validate_any_record(record, 'record')

    def _encode(v):
        if type(v) is tuple or any(type(v) is cls for cls in _RECORD_TYPES):
            return [_encode(x) for x in v]
        if any(type(v) is t for t in (str, int, bool)):
            return v
        raise Refused(f'record_digest: unsupported element type {type(v).__name__}')

    payload = json.dumps(_encode(validated), separators=(',', ':'), ensure_ascii=True).encode('utf-8')
    return hashlib.sha256(payload).hexdigest()


def _immutable_record(name: str, fields: tuple[str, ...]):
    base = namedtuple(name, fields)

    class Record(base, metaclass=_ImmutableRecordMeta):
        __slots__ = ()
        _validator = None

        def __new__(cls, *args, **kwargs):
            inst = base.__new__(cls, *args, **kwargs)
            validator = cls._validator
            if validator is not None:
                return validator(inst)
            return inst

        def __init__(self, *args, **kwargs):
            raise TypeError(f'{name} is immutable and cannot be re-initialised')

        def _validate_self(self, loc):
            validator = type(self)._validator
            if validator is not None:
                return validator(self, loc)
            return self

        def _replace(self, **kw):
            self._validate_self(f'{name}._replace(self)')
            unknown = set(kw) - set(self._fields)
            if unknown:
                raise Refused(f'{name}._replace: unknown fields {sorted(unknown)}')
            rebuilt = super()._replace(**kw)
            validator = type(self)._validator
            if validator is not None:
                return validator(rebuilt)
            return rebuilt

        def _asdict(self):
            self._validate_self(f'{name}._asdict(self)')
            return super()._asdict()

        def __eq__(self, other):
            self._validate_self(f'{name}.__eq__(self)')
            if type(other) is not type(self):
                return False
            other._validate_self(f'{name}.__eq__(other)')
            return tuple.__eq__(self, other)

        def __ne__(self, other):
            return not self.__eq__(other)

        def __hash__(self):
            self._validate_self(f'{name}.__hash__(self)')
            return tuple.__hash__(self)

    Record.__name__ = name
    Record.__qualname__ = name
    Record.__module__ = __name__
    return Record


CauseSpec = _immutable_record('CauseSpec', ('id', 'label'))
UnreachableCause = _immutable_record('UnreachableCause', ('cause', 'reason', 'census_path', 'census_sha256'))
DeclaredRandomMismatch = _immutable_record(
    'DeclaredRandomMismatch', ('pair', 'step', 'field', 'reason', 'optional', 'optional_reason')
)
DeclaredDirectedMismatch = _immutable_record(
    'DeclaredDirectedMismatch', ('scenario', 'step', 'field', 'reason', 'optional', 'optional_reason')
)
DeclaredMismatches = _immutable_record(
    'DeclaredMismatches', ('schema', 'random_mismatches', 'directed_mismatches')
)
_RECORD_TYPES = (
    CauseSpec,
    UnreachableCause,
    DeclaredRandomMismatch,
    DeclaredDirectedMismatch,
    DeclaredMismatches,
)

# Fixed, enumerated list of the April -> December (24c80eef) class (i) mechanics causes.
# Covers all 14 documented entries (phazing raw-reset-Speed tie is counted as a sub-count
# of equal_speed_switch_in, not as a separate cause that can mismatch).
CAUSES = (
    CauseSpec('pressure_sleep_talk', 'Pressure extra PP from calling move (Sleep Talk)'),
    CauseSpec('white_herb_intimidate', 'White Herb cures Intimidate drop during switch-in'),
    CauseSpec('encore_slower_after_moved', 'Encore drops +1 duration when no move is queued for target'),
    CauseSpec('simultaneous_weather_switch_in', 'Turn > 0 simultaneous weather setters (last surviving setter wins)'),
    CauseSpec('forecast_vs_air_lock_double_faint', 'Forecast vs Air Lock / Cloud Nine on double faint into weather'),
    CauseSpec('spikes_ko_simultaneous_replacement', 'Spikes KO during simultaneous replacement'),
    CauseSpec('faster_entrant_ability_on_replacement', 'Faster entrant Intimidate or Trace targets Spikes-KO replacement'),
    CauseSpec('knock_off_then_trick', 'Knock Off then Trick (and switch-in item strip)'),
    CauseSpec('equal_speed_switch_in', 'Equal-Speed tied-sort timing and count (with phazing raw-Speed sub-count)'),
    CauseSpec('grudge_recoil_ko', 'Grudge on zero source HP at Faint'),
    CauseSpec('sleep_skipped_time_switch_out', 'Gen 3 sleep skippedTime refund on switch-out'),
    CauseSpec('pursuit_destiny_bond_win_check', 'Pursuit + Destiny Bond KO of Pursuer last Pokemon: bench enters before win check'),
    CauseSpec('truant_two_state', 'Truant two-state volatile check diverging from truantTurn'),
    CauseSpec('attract_survives_entry_hazard_ko', 'Infatuation survives an entrant Spikes KO inside switchIn (switch, Pursuit or drag): no Update'),
    CauseSpec('attract_hazard_ko_source_returns', 'Infatuation kept after an entrant Spikes KO, then its source returns as the replacement'),
)
CAUSE_IDS = tuple(spec.id for spec in CAUSES)
CAUSE_LABELS = MappingProxyType({spec.id: spec.label for spec in CAUSES})
CAUSE_ID_SET = frozenset(CAUSE_IDS)

RECEIPT_KEYS = frozenset((
    'schema', 'source_commit', 'source_sha256', 'showdown_commit', 'pool_sha256',
    'format_id', 'protocol_completed', 'truncated', 'roster', 'pairs_expected',
    'pairs_completed', 'matched', 'mismatches', 'status_counts', 'causes',
    'equal_speed_order_counts', 'unreachable_causes', 'additional_directed_checks',
    'first_divergences', 'directed_first_divergences', 'verdict',
))
ADDITIONAL_CHECK_KEYS = frozenset(('scenarios', 'cases', 'triggers', 'mismatches'))
ROSTER_KEYS = frozenset(('first_game', 'games', 'constructor_range'))
CAUSE_KEYS = frozenset(('random_triggers', 'directed_triggers', 'mismatches', 'checked'))
ORDER_COUNT_KEYS = frozenset(('p1_first', 'p2_first', 'phazing_drag_ties'))
UNREACHABLE_FILE_KEYS = frozenset(('schema', 'causes'))
UNREACHABLE_ENTRY_KEYS = frozenset(('cause', 'reason', 'census_path', 'census_sha256'))
FIRST_DIVERGENCE_KEYS = frozenset(('pair', 'step', 'field'))
DIRECTED_DIVERGENCE_KEYS = frozenset(('scenario', 'step', 'field'))
VERDICT_KEYS = frozenset(('passed', 'failures'))

DECLARED_FILE_KEYS = frozenset(('schema', 'random_mismatches', 'directed_mismatches'))
DECLARED_RANDOM_KEYS = frozenset(('pair', 'step', 'field', 'reason', 'optional', 'optional_reason'))
DECLARED_DIRECTED_KEYS = frozenset(('scenario', 'step', 'field', 'reason', 'optional', 'optional_reason'))

SCHEMA_REGISTRY = MappingProxyType({
    'receipt': SCHEMA,
    'unreachable': UNREACHABLE_SCHEMA,
    'declared_mismatches': DECLARED_MISMATCHES_SCHEMA,
})
KEY_SET_REGISTRY = MappingProxyType({
    'receipt': RECEIPT_KEYS,
    'roster': ROSTER_KEYS,
    'cause': CAUSE_KEYS,
    'order_counts': ORDER_COUNT_KEYS,
    'unreachable_file': UNREACHABLE_FILE_KEYS,
    'unreachable_entry': UNREACHABLE_ENTRY_KEYS,
    'first_divergence': FIRST_DIVERGENCE_KEYS,
    'directed_divergence': DIRECTED_DIVERGENCE_KEYS,
    'additional_check': ADDITIONAL_CHECK_KEYS,
    'verdict': VERDICT_KEYS,
    'declared_file': DECLARED_FILE_KEYS,
    'declared_random': DECLARED_RANDOM_KEYS,
    'declared_directed': DECLARED_DIRECTED_KEYS,
})

REFUSED_STATUSES = frozenset(('HARNESS_ERROR', 'NO_REFERENCE_REQUEST', 'GPU_INVALID_ACTION'))

_STATUS_RE = re.compile(r'^[A-Z][A-Z0-9_]*$')
_MATCHED_TURN_RE = re.compile(r'^MATCHED_THROUGH_TURN[1-9][0-9]*$')
_HEX_RE = re.compile(r'^[0-9a-f]+$')
_WILDCARDS = ('*', '?')


def validate_cause_spec(value, loc='CauseSpec'):
    _checked_record(value, CauseSpec, (str, str), loc)
    if not nonempty_str(value.id, stripped=True, no_wildcards=True):
        raise Refused(f'{loc}.id: must be a non-empty stripped string')
    if not nonempty_str(value.label, stripped=True):
        raise Refused(f'{loc}.label: must be a non-empty stripped string')
    return value


def validate_unreachable_cause(value, loc='UnreachableCause', *, repo_root: Path | None = None):
    _checked_record(value, UnreachableCause, (str, str, str, str), loc)
    if value.cause not in CAUSE_ID_SET:
        raise Refused(f'{loc}.cause: unknown cause {value.cause!r}')
    if not nonempty_str(value.reason, stripped=True):
        raise Refused(f'{loc}.reason: must be a non-empty stripped string')
    if not nonempty_str(value.census_path, stripped=True):
        raise Refused(f'{loc}.census_path: must be a non-empty stripped string')
    if not exact_hex(value.census_sha256, (64,)):
        raise Refused(f'{loc}.census_sha256: must be 64-char lowercase hex')
    if repo_root is not None:
        cpath = Path(value.census_path)
        if not cpath.is_absolute():
            cpath = Path(repo_root) / cpath
        if not cpath.is_file():
            raise Refused(f'{loc}: census file not found at {cpath}')
        actual_sha = file_sha256(cpath)
        if actual_sha != value.census_sha256:
            raise Refused(f'{loc}: census sha256 {actual_sha} != declared {value.census_sha256}')
        census_doc = json.loads(cpath.read_text(encoding='utf-8'))
        if census_doc.get('conclusion') != 'NO_SET_CARRIES_GRUDGE' or census_doc.get('grudge_sets') != 0:
            raise Refused(f'{loc}: census {cpath} does not prove zero sets for {value.cause!r}')
    return value


def validate_declared_random_mismatch(value, loc='DeclaredRandomMismatch'):
    _checked_record(value, DeclaredRandomMismatch, (int, int, str, str, bool, str), loc)
    if value.pair < 0 or value.step < 0:
        raise Refused(f'{loc}: pair and step must be non-negative integers')
    if not nonempty_str(value.field, stripped=True, no_wildcards=True):
        raise Refused(f'{loc}.field: must be an exact non-empty string with no wildcards')
    if not nonempty_str(value.reason, stripped=True):
        raise Refused(f'{loc}.reason: must be a non-empty stripped string')
    if value.optional:
        if not nonempty_str(value.optional_reason, stripped=True):
            raise Refused(f'{loc}.optional_reason: optional=true requires non-empty optional_reason')
    elif value.optional_reason != '':
        raise Refused(f'{loc}.optional_reason: optional=false requires empty optional_reason')
    return value


def validate_declared_directed_mismatch(value, loc='DeclaredDirectedMismatch'):
    _checked_record(value, DeclaredDirectedMismatch, (str, int, str, str, bool, str), loc)
    if not nonempty_str(value.scenario, stripped=True, no_wildcards=True):
        raise Refused(f'{loc}.scenario: must be an exact non-empty string with no wildcards')
    if value.step < 0:
        raise Refused(f'{loc}.step: must be a non-negative integer')
    if not nonempty_str(value.field, stripped=True, no_wildcards=True):
        raise Refused(f'{loc}.field: must be an exact non-empty string with no wildcards')
    if not nonempty_str(value.reason, stripped=True):
        raise Refused(f'{loc}.reason: must be a non-empty stripped string')
    if value.optional:
        if not nonempty_str(value.optional_reason, stripped=True):
            raise Refused(f'{loc}.optional_reason: optional=true requires non-empty optional_reason')
    elif value.optional_reason != '':
        raise Refused(f'{loc}.optional_reason: optional=false requires empty optional_reason')
    return value


def validate_declared_mismatches(value, loc='DeclaredMismatches'):
    _checked_record(value, DeclaredMismatches, (str, tuple, tuple), loc)
    if value.schema != DECLARED_MISMATCHES_SCHEMA:
        raise Refused(f'{loc}.schema: must be {DECLARED_MISMATCHES_SCHEMA!r}')
    seen_rand = set()
    for idx, item in enumerate(value.random_mismatches):
        validate_declared_random_mismatch(item, f'{loc}.random_mismatches[{idx}]')
        key = (item.pair, item.step, item.field)
        if key in seen_rand:
            raise Refused(f'{loc}.random_mismatches[{idx}]: duplicate entry {key!r}')
        seen_rand.add(key)
    seen_dir = set()
    for idx, item in enumerate(value.directed_mismatches):
        validate_declared_directed_mismatch(item, f'{loc}.directed_mismatches[{idx}]')
        key = (item.scenario, item.step, item.field)
        if key in seen_dir:
            raise Refused(f'{loc}.directed_mismatches[{idx}]: duplicate entry {key!r}')
        seen_dir.add(key)
    return value


def validate_cause_registry(causes, loc='CAUSES'):
    if type(causes) is not tuple:
        raise Refused(f'{loc}: must be exact tuple, got {type(causes).__name__}')
    seen = set()
    for idx, item in enumerate(causes):
        validate_cause_spec(item, f'{loc}[{idx}]')
        if item.id in seen:
            raise Refused(f'{loc}[{idx}]: duplicate cause id {item.id!r}')
        seen.add(item.id)
    return causes


CauseSpec._validator = staticmethod(validate_cause_spec)
UnreachableCause._validator = staticmethod(validate_unreachable_cause)
DeclaredRandomMismatch._validator = staticmethod(validate_declared_random_mismatch)
DeclaredDirectedMismatch._validator = staticmethod(validate_declared_directed_mismatch)
DeclaredMismatches._validator = staticmethod(validate_declared_mismatches)
validate_cause_registry(CAUSES)


def check_exact_keys(mapping, expected, loc):
    if type(mapping) is not dict:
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
    if type(value) is dict:
        for k, v in value.items():
            reject_nonfinite_tree(v, f'{loc}.{k}')
    elif any(type(value) is t for t in (list, tuple)):
        for idx, item in enumerate(value):
            reject_nonfinite_tree(item, f'{loc}[{idx}]')


def is_matched_status(status):
    return type(status) is str and (status == 'MATCHED_TERMINAL' or bool(_MATCHED_TURN_RE.fullmatch(status)))


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def combine_source_hashes(file_hashes):
    """Return a single 64-hex SHA-256 digest over a non-empty {relpath: sha256} map."""
    if type(file_hashes) is not dict or not file_hashes:
        raise Refused('file_hashes must be a non-empty mapping of path -> 64-hex sha256')
    for path, digest in file_hashes.items():
        if not nonempty_str(path, stripped=True) or not exact_hex(digest, (64,)):
            raise Refused(f'invalid source hash entry ({path!r}: {digest!r})')
    payload = json.dumps(file_hashes, sort_keys=True, separators=(',', ':')).encode('utf-8')
    return hashlib.sha256(payload).hexdigest()


def validate_registered_range(registered_range, loc='registered_range'):
    if (not any(type(registered_range) is t for t in (list, tuple)) or len(registered_range) != 2
            or not exact_nonneg_int(registered_range[0]) or not exact_nonneg_int(registered_range[1])):
        raise Refused(f'{loc}: must be a 2-element [lo, hi] pair of non-negative integers')
    lo, hi = registered_range
    if not (0 <= lo < hi <= 2**32):
        raise Refused(f'{loc}: must satisfy 0 <= lo < hi <= 2^32, got [{lo}, {hi})')
    return lo, hi


def _validate_unreachable_entries(entries, loc, *, repo_root: Path | None = None) -> tuple:
    if not any(type(entries) is t for t in (list, tuple)):
        raise Refused(f'{loc}: must be a list or tuple')
    seen = set()
    validated = []
    for idx, raw_item in enumerate(entries):
        iloc = f'{loc}[{idx}]'
        if type(raw_item) is UnreachableCause:
            rec = validate_unreachable_cause(raw_item, iloc, repo_root=repo_root)
        elif type(raw_item) is dict:
            check_exact_keys(raw_item, UNREACHABLE_ENTRY_KEYS, iloc)
            rec = validate_unreachable_cause(
                UnreachableCause(
                    cause=raw_item['cause'],
                    reason=raw_item['reason'],
                    census_path=raw_item['census_path'],
                    census_sha256=raw_item['census_sha256'],
                ),
                iloc,
                repo_root=repo_root,
            )
        else:
            raise Refused(f'{iloc}: expected UnreachableCause or dict, got {type(raw_item).__name__}')
        if rec.cause in seen:
            raise Refused(f'{iloc}: duplicate unreachable cause {rec.cause!r}')
        seen.add(rec.cause)
        validated.append(rec)
    return tuple(validated)


def load_unreachable_declarations(path: Path, *, repo_root: Path | None = None) -> tuple:
    """Load and strictly validate a committed unreachable-causes file into immutable records."""
    data = json.loads(Path(path).read_text(encoding='utf-8'))
    reject_nonfinite_tree(data, str(path))
    check_exact_keys(data, UNREACHABLE_FILE_KEYS, str(path))
    if data['schema'] != UNREACHABLE_SCHEMA:
        raise Refused(f'{path}: schema must be {UNREACHABLE_SCHEMA!r}')
    return _validate_unreachable_entries(data['causes'], f'{path}: causes', repo_root=repo_root)


def load_declared_mismatches(path: Path):
    """Load and strictly validate a committed named-mismatches file into immutable records."""
    data = json.loads(Path(path).read_text(encoding='utf-8'))
    reject_nonfinite_tree(data, str(path))
    check_exact_keys(data, DECLARED_FILE_KEYS, str(path))
    if data['schema'] != DECLARED_MISMATCHES_SCHEMA:
        raise Refused(f'{path}: schema must be {DECLARED_MISMATCHES_SCHEMA!r}')

    if type(data['random_mismatches']) is not list or type(data['directed_mismatches']) is not list:
        raise Refused(f'{path}: random_mismatches and directed_mismatches must be lists')

    seen_rand = set()
    random_list = []
    for idx, item in enumerate(data['random_mismatches']):
        iloc = f'{path}: random_mismatches[{idx}]'
        check_exact_keys(item, DECLARED_RANDOM_KEYS, iloc)
        if not exact_nonneg_int(item['pair']) or not exact_nonneg_int(item['step']):
            raise Refused(f'{iloc}: pair and step must be non-negative integers')
        if not nonempty_str(item['field'], stripped=True, no_wildcards=True):
            raise Refused(f'{iloc}: field must be an exact non-empty string with no wildcards')
        if not nonempty_str(item['reason'], stripped=True):
            raise Refused(f'{iloc}: reason must be a non-empty stripped string')
        if not exact_bool(item['optional']):
            raise Refused(f'{iloc}: optional must be bool')
        if item['optional']:
            if not nonempty_str(item['optional_reason'], stripped=True):
                raise Refused(f'{iloc}: optional=true requires non-empty optional_reason')
        elif item['optional_reason'] != '':
            raise Refused(f'{iloc}: optional=false requires empty optional_reason')
        key = (item['pair'], item['step'], item['field'])
        if key in seen_rand:
            raise Refused(f'{iloc}: duplicate random mismatch entry {key!r}')
        seen_rand.add(key)
        random_list.append(DeclaredRandomMismatch(
            pair=item['pair'],
            step=item['step'],
            field=item['field'],
            reason=item['reason'],
            optional=item['optional'],
            optional_reason=item['optional_reason'],
        ))

    seen_dir = set()
    directed_list = []
    for idx, item in enumerate(data['directed_mismatches']):
        iloc = f'{path}: directed_mismatches[{idx}]'
        check_exact_keys(item, DECLARED_DIRECTED_KEYS, iloc)
        if not nonempty_str(item['scenario'], stripped=True, no_wildcards=True):
            raise Refused(f'{iloc}: scenario must be an exact non-empty string with no wildcards')
        if not exact_nonneg_int(item['step']):
            raise Refused(f'{iloc}: step must be a non-negative integer')
        if not nonempty_str(item['field'], stripped=True, no_wildcards=True):
            raise Refused(f'{iloc}: field must be an exact non-empty string with no wildcards')
        if not nonempty_str(item['reason'], stripped=True):
            raise Refused(f'{iloc}: reason must be a non-empty stripped string')
        if not exact_bool(item['optional']):
            raise Refused(f'{iloc}: optional must be bool')
        if item['optional']:
            if not nonempty_str(item['optional_reason'], stripped=True):
                raise Refused(f'{iloc}: optional=true requires non-empty optional_reason')
        elif item['optional_reason'] != '':
            raise Refused(f'{iloc}: optional=false requires empty optional_reason')
        key = (item['scenario'], item['step'], item['field'])
        if key in seen_dir:
            raise Refused(f'{iloc}: duplicate directed mismatch entry {key!r}')
        seen_dir.add(key)
        directed_list.append(DeclaredDirectedMismatch(
            scenario=item['scenario'],
            step=item['step'],
            field=item['field'],
            reason=item['reason'],
            optional=item['optional'],
            optional_reason=item['optional_reason'],
        ))

    return DeclaredMismatches(
        schema=DECLARED_MISMATCHES_SCHEMA,
        random_mismatches=tuple(random_list),
        directed_mismatches=tuple(directed_list),
    )


def validate_receipt(
    data,
    *,
    expected_pairs,
    registered_range=REGISTERED_CONSTRUCTOR_RANGE,
    source='random-play receipt',
    repo_root: Path | None = None,
):
    """Validate a closed pokezero.pin_gate_receipt.v1 receipt and return (random_obs, directed_obs)."""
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
    if type(cr) is not list:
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
    if type(sc) is not dict or not sc:
        raise Refused(f'{source}: status_counts must be a non-empty object')
    sc_total = sc_matched = sc_nonmatched = 0
    for status, count in sc.items():
        if type(status) is not str or not _STATUS_RE.fullmatch(status):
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
    for cid in CAUSE_IDS:
        loc = f'{source}: causes.{cid}'
        entry = causes[cid]
        check_exact_keys(entry, CAUSE_KEYS, loc)
        rt, dt, mm, chk = entry['random_triggers'], entry['directed_triggers'], entry['mismatches'], entry['checked']
        if not (exact_nonneg_int(rt) and exact_nonneg_int(dt) and exact_nonneg_int(mm)):
            raise Refused(f'{loc}: trigger and mismatch counts must be non-negative integers')
        if not exact_bool(chk) or chk is not ((rt + dt) >= MIN_TRIGGERS):
            raise Refused(f'{loc}: checked={chk!r} disagrees with total triggers {rt + dt} (min {MIN_TRIGGERS})')

    oc = data['equal_speed_order_counts']
    check_exact_keys(oc, ORDER_COUNT_KEYS, f'{source}: equal_speed_order_counts')
    if (not exact_nonneg_int(oc['p1_first'])
            or not exact_nonneg_int(oc['p2_first'])
            or not exact_nonneg_int(oc['phazing_drag_ties'])):
        raise Refused(f'{source}: equal_speed_order_counts values must be non-negative integers')
    eq = causes['equal_speed_switch_in']
    eq_total = eq['random_triggers'] + eq['directed_triggers']
    if oc['p1_first'] + oc['p2_first'] != eq_total:
        raise Refused(f'{source}: equal_speed_order_counts sum disagrees with equal_speed_switch_in total triggers')
    if oc['phazing_drag_ties'] > eq_total:
        raise Refused(f'{source}: phazing_drag_ties ({oc["phazing_drag_ties"]}) exceeds equal_speed_switch_in total ({eq_total})')

    _validate_unreachable_entries(data['unreachable_causes'], f'{source}: unreachable_causes', repo_root=repo_root)

    add_checks = data['additional_directed_checks']
    if type(add_checks) is not dict:
        raise Refused(f'{source}: additional_directed_checks must be a JSON object')
    for gname, gval in add_checks.items():
        if not nonempty_str(gname, stripped=True):
            raise Refused(f'{source}: additional_directed_checks has invalid group key {gname!r}')
        gloc = f'{source}: additional_directed_checks.{gname}'
        check_exact_keys(gval, ADDITIONAL_CHECK_KEYS, gloc)
        for k in ADDITIONAL_CHECK_KEYS:
            if not exact_nonneg_int(gval[k]):
                raise Refused(f'{gloc}.{k}: must be a non-negative integer')

    entries = data['first_divergences']
    if type(entries) is not list:
        raise Refused(f'{source}: first_divergences must be a list')
    random_obs = []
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
        random_obs.append((pair, step, field))
    if len(pair_step) != mismatches:
        raise Refused(f'{source}: distinct diverging pairs ({len(pair_step)}) != mismatches ({mismatches})')

    d_entries = data['directed_first_divergences']
    if type(d_entries) is not list:
        raise Refused(f'{source}: directed_first_divergences must be a list')
    directed_obs = []
    seen_dir = set()
    for index, item in enumerate(d_entries):
        loc = f'{source}: directed_first_divergences[{index}]'
        check_exact_keys(item, DIRECTED_DIVERGENCE_KEYS, loc)
        scenario, step, field = item['scenario'], item['step'], item['field']
        if not nonempty_str(scenario, stripped=True, no_wildcards=True):
            raise Refused(f'{loc}: scenario must be a non-empty exact string')
        if not exact_nonneg_int(step):
            raise Refused(f'{loc}: step must be a non-negative integer')
        if not nonempty_str(field, stripped=True, no_wildcards=True):
            raise Refused(f'{loc}: field must be a non-empty exact field string')
        key = (scenario, step, field)
        if key in seen_dir:
            raise Refused(f'{loc}: duplicate directed_first_divergence {key!r}')
        seen_dir.add(key)
        directed_obs.append(key)

    verdict = data['verdict']
    check_exact_keys(verdict, VERDICT_KEYS, f'{source}: verdict')
    if not exact_bool(verdict['passed']):
        raise Refused(f'{source}: verdict.passed must be bool')
    if type(verdict['failures']) is not list or not all(nonempty_str(x, stripped=True) for x in verdict['failures']):
        raise Refused(f'{source}: verdict.failures must be a list of non-empty strings')
    if verdict['passed'] and verdict['failures']:
        raise Refused(f'{source}: verdict.passed=true cannot have non-empty failures')
    if not verdict['passed'] and not verdict['failures']:
        raise Refused(f'{source}: verdict.passed=false must list failure reasons')

    return random_obs, directed_obs


def evaluate_verdict(
    receipt,
    *,
    expected_pairs,
    registered_range=REGISTERED_CONSTRUCTOR_RANGE,
    unreachable_declarations=(),
    declared_mismatches=None,
    repo_root: Path | None = None,
) -> dict:
    """Evaluate the closed acceptance-gate verdict rules on a validated receipt."""
    random_obs, directed_obs = validate_receipt(
        receipt,
        expected_pairs=expected_pairs,
        registered_range=registered_range,
        repo_root=repo_root,
    )
    failures: list[str] = []

    validated_unreach = _validate_unreachable_entries(
        unreachable_declarations, 'unreachable_declarations', repo_root=repo_root
    )
    unreachable_by_cause = {u.cause: u for u in validated_unreach}
    receipt_unreach = {u['cause']: u for u in receipt['unreachable_causes']}
    if set(unreachable_by_cause) != set(receipt_unreach):
        failures.append(
            f'unreachable_causes mismatch: receipt={sorted(receipt_unreach)} vs declared={sorted(unreachable_by_cause)}'
        )

    causes = receipt['causes']
    for cid in CAUSE_IDS:
        c = causes[cid]
        total_tr = c['random_triggers'] + c['directed_triggers']
        if cid in unreachable_by_cause:
            if c['random_triggers'] > 0:
                failures.append(
                    f'unreachable cause {cid!r} observed in random play ({c["random_triggers"]} triggers): '
                    'declaration refuted'
                )
        else:
            if total_tr < MIN_TRIGGERS:
                failures.append(
                    f'cause {cid!r} has only {total_tr} total triggers (minimum {MIN_TRIGGERS} required)'
                )

    if declared_mismatches is None:
        dm_rec = DeclaredMismatches(DECLARED_MISMATCHES_SCHEMA, (), ())
    elif type(declared_mismatches) is DeclaredMismatches:
        dm_rec = validate_declared_mismatches(declared_mismatches, 'declared_mismatches')
    elif type(declared_mismatches) is dict:
        check_exact_keys(declared_mismatches, DECLARED_FILE_KEYS, 'declared_mismatches')
        raw_rand = declared_mismatches['random_mismatches']
        raw_dir = declared_mismatches['directed_mismatches']
        if not any(type(raw_rand) is t for t in (list, tuple)) or not any(type(raw_dir) is t for t in (list, tuple)):
            raise Refused('declared_mismatches: random_mismatches and directed_mismatches must be lists or tuples')
        rand_recs = []
        for idx, e in enumerate(raw_rand):
            eloc = f'declared_mismatches.random_mismatches[{idx}]'
            if type(e) is DeclaredRandomMismatch:
                rand_recs.append(validate_declared_random_mismatch(e, eloc))
            elif type(e) is dict:
                check_exact_keys(e, DECLARED_RANDOM_KEYS, eloc)
                rand_recs.append(validate_declared_random_mismatch(
                    DeclaredRandomMismatch(e['pair'], e['step'], e['field'], e['reason'], e['optional'], e['optional_reason']),
                    eloc,
                ))
            else:
                raise Refused(f'{eloc}: expected DeclaredRandomMismatch or dict, got {type(e).__name__}')
        dir_recs = []
        for idx, e in enumerate(raw_dir):
            eloc = f'declared_mismatches.directed_mismatches[{idx}]'
            if type(e) is DeclaredDirectedMismatch:
                dir_recs.append(validate_declared_directed_mismatch(e, eloc))
            elif type(e) is dict:
                check_exact_keys(e, DECLARED_DIRECTED_KEYS, eloc)
                dir_recs.append(validate_declared_directed_mismatch(
                    DeclaredDirectedMismatch(e['scenario'], e['step'], e['field'], e['reason'], e['optional'], e['optional_reason']),
                    eloc,
                ))
            else:
                raise Refused(f'{eloc}: expected DeclaredDirectedMismatch or dict, got {type(e).__name__}')
        dm_rec = validate_declared_mismatches(
            DeclaredMismatches(
                schema=declared_mismatches['schema'],
                random_mismatches=tuple(rand_recs),
                directed_mismatches=tuple(dir_recs),
            ),
            'declared_mismatches',
        )
    else:
        raise Refused(f'declared_mismatches: expected DeclaredMismatches or dict, got {type(declared_mismatches).__name__}')

    rand_declared = {(e.pair, e.step, e.field): e for e in dm_rec.random_mismatches}
    dir_declared = {(e.scenario, e.step, e.field): e for e in dm_rec.directed_mismatches}

    rand_obs_set = set(random_obs)
    dir_obs_set = set(directed_obs)

    for key in sorted(rand_obs_set - set(rand_declared)):
        failures.append(f'unnamed random-play mismatch: pair={key[0]} step={key[1]} field={key[2]}')
    for key, entry in sorted(rand_declared.items()):
        if key not in rand_obs_set and not entry.optional:
            failures.append(f'unobserved named random-play mismatch: pair={key[0]} step={key[1]} field={key[2]}')

    for key in sorted(dir_obs_set - set(dir_declared)):
        failures.append(f'unnamed directed mismatch: scenario={key[0]} step={key[1]} field={key[2]}')
    for key, entry in sorted(dir_declared.items()):
        if key not in dir_obs_set and not entry.optional:
            failures.append(f'unobserved named directed mismatch: scenario={key[0]} step={key[1]} field={key[2]}')

    # Guard: a cause or additional-check mismatch count without corresponding observed divergences is refused.
    cause_mm_sum = sum(causes[cid]['mismatches'] for cid in CAUSE_IDS)
    if cause_mm_sum > 0 and not rand_obs_set and not dir_obs_set:
        failures.append(f'causes report {cause_mm_sum} mismatches but no random or directed divergences were recorded')
    add_mm_sum = sum(g['mismatches'] for g in receipt['additional_directed_checks'].values())
    if add_mm_sum > 0 and not dir_obs_set:
        failures.append(
            f'additional_directed_checks report {add_mm_sum} mismatches but no directed divergences were recorded'
        )

    return dict(passed=(len(failures) == 0), failures=failures)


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
    directed_first_divergences=(),
    unreachable_causes=(),
    additional_directed_checks=None,
    declared_mismatches=None,
    registered_range=None,
    repo_root: Path | None = None,
):
    """Build, evaluate verdict, and strictly validate a closed pokezero.pin_gate_receipt.v1 receipt."""
    sc = dict(status_counts)
    matched = sum(v for k, v in sc.items() if exact_nonneg_int(v) and is_matched_status(k))
    mismatches = sum(v for k, v in sc.items() if exact_nonneg_int(v) and not is_matched_status(k))
    norm_causes = {}
    check_exact_keys(causes, CAUSE_ID_SET, 'causes')
    for cid in CAUSE_IDS:
        c = causes[cid]
        if type(c) is not dict or set(c) not in (CAUSE_KEYS, CAUSE_KEYS - {'checked'}):
            check_exact_keys(c, CAUSE_KEYS, f'causes.{cid}')
        rt, dt, mm = c['random_triggers'], c['directed_triggers'], c['mismatches']
        chk = c['checked'] if 'checked' in c else (exact_nonneg_int(rt) and exact_nonneg_int(dt) and (rt + dt) >= MIN_TRIGGERS)
        norm_causes[cid] = dict(random_triggers=rt, directed_triggers=dt, mismatches=mm, checked=chk)
    cr = list(constructor_range)
    reg = list(cr if registered_range is None else registered_range)
    validated_unreach = _validate_unreachable_entries(unreachable_causes, 'unreachable_causes', repo_root=repo_root)
    unreach_list = [u._asdict() for u in validated_unreach]
    if type(equal_speed_order_counts) is not dict:
        raise Refused(f'equal_speed_order_counts: expected dict, got {type(equal_speed_order_counts).__name__}')
    check_exact_keys(equal_speed_order_counts, ORDER_COUNT_KEYS, 'equal_speed_order_counts')
    norm_order_counts = dict(equal_speed_order_counts)

    # Preliminary receipt with placeholder verdict to validate structure, then compute true verdict.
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
        equal_speed_order_counts=norm_order_counts,
        unreachable_causes=unreach_list,
        additional_directed_checks={
            str(k): dict(v) for k, v in (additional_directed_checks or {}).items()
        },
        first_divergences=[dict(item) for item in first_divergences],
        directed_first_divergences=[dict(item) for item in directed_first_divergences],
        verdict=dict(passed=True, failures=[]),
    )
    verdict = evaluate_verdict(
        receipt,
        expected_pairs=games,
        registered_range=reg,
        unreachable_declarations=unreach_list,
        declared_mismatches=declared_mismatches,
        repo_root=repo_root,
    )
    receipt['verdict'] = verdict
    validate_receipt(receipt, expected_pairs=games, registered_range=reg, repo_root=repo_root)
    return receipt
