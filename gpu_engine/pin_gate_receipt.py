"""Closed receipt schema and NON-QUALIFYING form check for the random-play pin-move gate.

Pure stdlib only (no jax/numpy/pokezero imports). This module issues no verdict. The receipt holds
aggregate counts (trigger totals, mismatch totals, equal-Speed order counts) and divergence records,
but no per-pair rows and no observed directed firings, so nothing read from it can qualify the gate:
a qualifying result needs per-pair rows and observed directed firings, which this reader does not
verify. What it does is a form check. make_receipt derives the form check's findings from the
evidence, and nonqualifying_form_check re-derives them and refuses a receipt whose stored form check
differs. Both always report qualifying=false with a fixed reason. A cause is
exempt from the trigger minimum only through a row of the pinned unreachable table, looked up by
the cause's name and backed by a sha256-pinned census whose own conclusion is checked. Every
mismatch count must be accounted for by observed divergence records, and every record must be
named individually (random play per pair, directed scenarios per case and seed).
"""
from __future__ import annotations

from collections import namedtuple
import hashlib
import json
import math
from pathlib import Path
import re
from types import MappingProxyType

SCHEMA = 'pokezero.pin_gate_receipt.v3'
# The previous schema stored an aggregate verdict with a `passed` field; such a receipt is refused on read.
_AGGREGATE_VERDICT_SCHEMA = 'pokezero.pin_gate_receipt.v2'
NONQUALIFYING_REASON = (
    'form check only: a qualifying result needs per-pair rows and observed directed firings, '
    'which this reader does not verify'
)
UNREACHABLE_SCHEMA = 'pokezero.pin_gate_unreachable.v1'
DECLARED_MISMATCHES_SCHEMA = 'pokezero.pin_gate_declared_mismatches.v2'
SEED_LENGTH = 4
_REPO_ROOT = Path(__file__).resolve().parents[1]
MIN_TRIGGERS = 20
REGISTERED_FIRST_GAME = 0
REGISTERED_GAMES = 40000
REGISTERED_CONSTRUCTOR_RANGE = (3508020000, 3508220000)
REGISTERED_ROSTER_SCHEMA = 'pokezero.acceptance_registered_roster.v1'
REGISTERED_ROSTER_SHA256 = '484d29c69a35a8b9e1d8d360d49a532171f82dffd803ed3bda0c907541facf14'
REGISTERED_ADDRESSES_SHA256 = 'ac5f05a720cdc0e30b6a7b5e7e92b54b40f360ca66e0381e82e878f060e70bc2'
REGISTERED_LAYOUT = MappingProxyType({
    'shards': 10,
    'per_shard': 4000,
    'chunk': 125,
    'chunks_per_shard': 32,
})
REGISTERED_ADDRESS_LAW = MappingProxyType({
    'team_ids': '[2p, 2p+1]',
    'constructor_seeds': '[BAND_LO + 2p, BAND_LO + 2p + 1]',
    'simulator_seed': '670000000 + p',
    'action_rng': "'gpu-fidelity-actions-v1:{p}'",
    'engine_key': '[719, p]',
})
REGISTERED_BRIDGE = MappingProxyType({
    'rule': 'p % 10 == 3',
    'pairs': 4000,
    'addresses_sha256': 'dddf936596c285d19c2c59204126c4f297e5dc0efdfb7cfaaf7aacb5f3cac142',
})


_RECORD_TYPES = set()
_RECORD_VALIDATORS = {}
_FACTORY_TOKEN = object()


class _ImmutableRecordMeta(type):
    """Metaclass of the registered immutable records.

    Only the record factory can create a class with it (it holds the factory token), so a registered
    record type has no subclasses: a class statement, type(), and this metaclass called directly are
    all refused, and type.__new__ called directly is refused by the record's __init_subclass__.
    A record class is frozen: its validator is registered exactly once, by assigning `_validator`
    a staticmethod, and no other class attribute can be set or deleted.
    """

    def __new__(mcls, name, bases, namespace, *, _token=None):
        if _token is not _FACTORY_TOKEN:
            raise TypeError(f'{name}: a registered record type cannot be subclassed or re-created')
        return super().__new__(mcls, name, bases, namespace)

    def __init__(cls, name, bases, namespace, *, _token=None):
        super().__init__(name, bases, namespace)

    def __call__(cls, *args, **kwargs):
        if type(cls) is not _ImmutableRecordMeta or _registered_type(cls) is None:
            raise TypeError('not a registered record type')
        return cls.__new__(cls, *args, **kwargs)

    def __setattr__(cls, attr, value):
        if (attr == '_validator' and type(cls) is _ImmutableRecordMeta and _registered_type(cls) is cls
                and _validated_type(cls) is None and type(value) is staticmethod and callable(value.__func__)):
            _RECORD_VALIDATORS[cls] = value.__func__
            type.__setattr__(cls, attr, value)
            return
        raise TypeError(f'{cls.__name__}: the attributes of a registered record type are fixed')

    def __delattr__(cls, attr):
        raise TypeError(f'{cls.__name__}: the attributes of a registered record type are fixed')


def _registered_type(kind):
    """The registered record class that IS kind (by identity), or None.

    Never a membership test: set, dict and tuple membership compare classes with ==, and a foreign class whose
    metaclass overrides equality (and hashing) would then be taken for a registered record type."""
    for cls in tuple(_RECORD_TYPES):
        if kind is cls:
            return cls
    return None


def _validated_type(kind):
    """The registered record class that IS kind (by identity) and has its validator, or None."""
    for cls in tuple(_RECORD_VALIDATORS):
        if kind is cls:
            return cls
    return None


class Refused(ValueError):
    """Receipt, unreachable declaration, or declared-mismatches file is malformed or unadmitted."""


class VerdictUnavailable(Refused):
    """A caller asked this module for a gate verdict, or handed it a receipt that stores one.

    The receipt carries aggregates, not per-pair rows or observed directed firings, so this module can
    only run a non-qualifying form check (nonqualifying_form_check); it never issues a verdict."""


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


def exact_seed(value, container=list):
    """A directed scenario's Showdown seed: exactly SEED_LENGTH exact non-negative integers."""
    return (type(value) is container and len(value) == SEED_LENGTH
            and all(type(x) is int and x >= 0 for x in value))


def directed_key(scenario, case, seed, step, field):
    """The identity of one directed observation, and of the waiver that names it: one case of one scenario at
    one seed, never a key shared across cases or seeds."""
    return (scenario, case, tuple(seed), step, field)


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


def _registered(cls, value, loc):
    """Check that `value` is exactly the registered record type `cls`, then run that type's validator.

    `cls` is always the defining record class, named by the caller, never type(value), so a foreign
    or forged receiver cannot pick the check that is applied to it.
    """
    if type(value) is not cls:
        raise Refused(f'{loc}: expected exact {cls.__name__}, got {type(value).__name__}')
    registered = _validated_type(cls)
    validator = None if registered is None else _RECORD_VALIDATORS[registered]
    if validator is None:
        raise Refused(f'{loc}: {cls.__name__} has no registered validator')
    validator(value, loc)
    return value


def _tagged(value):
    """Type-tagged encoding of a validated record: each element paired with its exact type.

    Equality and hashing use this, so True never stands for 1, a str subclass never stands for str,
    and a plain tuple never stands for a record.
    """
    kind = type(value)
    if kind is tuple or _validated_type(kind) is not None:
        return (kind, tuple(_tagged(item) for item in tuple.__iter__(value)))
    if kind is str or kind is int or kind is bool:
        return (kind, value)
    raise Refused(f'record element: unsupported type {kind.__name__}')


def _rebuild_record(cls, values):
    """Reconstructor for copy, deepcopy and unpickling: rebuilds and re-validates."""
    if type(cls) is not _ImmutableRecordMeta or _validated_type(cls) is None:
        raise Refused('rebuild: not a registered record type')
    return _registered(cls, tuple.__new__(cls, values), f'{cls.__name__} (copy or unpickle)')


def record_digest(record) -> str:
    """Deterministic 64-hex SHA-256 covering every element of an immutable record (or tuple of records).

    Every registered record met is re-validated first; any other tuple subclass is refused. Element types are
    matched by identity only (never by membership, which compares classes with ==), so a mutable value whose
    class merely compares equal to a primitive or record type is refused rather than digested.
    """
    def _encode(v):
        kind = type(v)
        registered = _validated_type(kind)
        if registered is not None:
            _registered(registered, v, 'record_digest')
            return [_encode(x) for x in tuple.__iter__(v)]
        if kind is tuple:
            return [_encode(x) for x in tuple.__iter__(v)]
        if kind is str or kind is int or kind is bool:
            return v
        raise Refused(f'record_digest: unsupported element type {kind.__name__}')
    payload = json.dumps(_encode(record), separators=(',', ':'), ensure_ascii=True).encode('utf-8')
    return hashlib.sha256(payload).hexdigest()


def _immutable_record(name: str, fields: tuple[str, ...]):
    """Build a registered immutable record type.

    The constructor builds a value without checking it; so does tuple.__new__(Record, ...), which no
    class can prevent. Such a value is refused at every reader: each validator re-checks exact type,
    length and field types, and every method below re-validates its receiver against the defining
    class (never type(self)) before acting. Methods that would derive an instance (_replace,
    __replace__, _make, copy, deepcopy, pickle) re-validate the result. Equality holds only between
    validated records of the same type with identical type-tagged elements; ordering and element
    membership, which would compare with plain tuple semantics, are refused.
    """
    base = namedtuple(name, fields)
    record_cls = None

    def _refuse(what):
        def refused(*args, **kwargs):
            raise TypeError(f'{name}.{what} is not supported on a registered record')
        refused.__name__ = what
        return refused

    def __init__(self, *args, **kwargs):
        raise TypeError(f'{name} is immutable and cannot be re-initialised')

    def __init_subclass__(cls, **kwargs):
        raise TypeError(f'{name}: a registered record type cannot be subclassed')

    def __eq__(self, other):
        _registered(record_cls, self, f'{name}.__eq__')
        if type(other) is not record_cls:
            return False
        _registered(record_cls, other, f'{name}.__eq__ operand')
        return _tagged(self) == _tagged(other)

    def __ne__(self, other):
        return not __eq__(self, other)

    def __hash__(self):
        _registered(record_cls, self, f'{name}.__hash__')
        return hash(_tagged(self))

    def _replace(self, **kw):
        _registered(record_cls, self, f'{name}._replace')
        unknown = set(kw) - set(record_cls._fields)
        if unknown:
            raise Refused(f'{name}._replace: unknown fields {sorted(unknown)}')
        values = tuple(kw[field] if field in kw else item
                       for field, item in zip(record_cls._fields, tuple.__iter__(self)))
        return _registered(record_cls, tuple.__new__(record_cls, values), f'{name}._replace')

    def _make(cls, iterable):
        if cls is not record_cls:
            raise Refused(f'{name}._make: expected exact {name}')
        return _registered(record_cls, tuple.__new__(record_cls, iterable), f'{name}._make')

    def _asdict(self):
        _registered(record_cls, self, f'{name}._asdict')
        return dict(zip(record_cls._fields, tuple.__iter__(self)))

    def __reduce__(self):
        _registered(record_cls, self, f'{name}.__reduce__')
        return (_rebuild_record, (record_cls, tuple(tuple.__iter__(self))))

    def __reduce_ex__(self, protocol):
        return __reduce__(self)

    namespace = dict(
        __module__=__name__,
        __qualname__=name,
        __doc__=f'Registered immutable record {name}({", ".join(fields)}).',
        __slots__=(),
        _validator=None,
        __init__=__init__,
        __init_subclass__=classmethod(__init_subclass__),
        __eq__=__eq__,
        __ne__=__ne__,
        __hash__=__hash__,
        _replace=_replace,
        __replace__=_replace,
        _make=classmethod(_make),
        _asdict=_asdict,
        __reduce__=__reduce__,
        __reduce_ex__=__reduce_ex__,
        __lt__=_refuse('__lt__'),
        __le__=_refuse('__le__'),
        __gt__=_refuse('__gt__'),
        __ge__=_refuse('__ge__'),
        __contains__=_refuse('__contains__'),
        count=_refuse('count'),
        index=_refuse('index'),
        __getnewargs__=_refuse('__getnewargs__'),
        __class_getitem__=classmethod(_refuse('__class_getitem__')),
    )
    record_cls = _ImmutableRecordMeta(name, (base,), namespace, _token=_FACTORY_TOKEN)
    _RECORD_TYPES.add(record_cls)
    return record_cls


CauseSpec = _immutable_record('CauseSpec', ('id', 'label'))
UnreachableCause = _immutable_record('UnreachableCause', ('cause', 'reason', 'census_path', 'census_sha256'))
DeclaredRandomMismatch = _immutable_record(
    'DeclaredRandomMismatch', ('pair', 'step', 'field', 'reason', 'optional', 'optional_reason')
)
DeclaredDirectedMismatch = _immutable_record(
    'DeclaredDirectedMismatch',
    ('scenario', 'case', 'seed', 'step', 'field', 'reason', 'optional', 'optional_reason'),
)
DeclaredMismatches = _immutable_record(
    'DeclaredMismatches', ('schema', 'random_mismatches', 'directed_mismatches')
)
PinnedUnreachable = _immutable_record(
    'PinnedUnreachable',
    ('cause', 'reason', 'census_path', 'census_sha256', 'showdown_commit', 'census_predicate'),
)
# The result of the non-qualifying form check: `qualifying` is always exact False and `reason` is always
# NONQUALIFYING_REASON; `findings` lists what the form check found wrong in the receipt's evidence.
FormCheck = _immutable_record(
    'FormCheck',
    ('qualifying', 'reason', 'findings', 'waived_random_observations', 'random_waiver_keys',
     'waived_directed_observations', 'directed_waiver_keys'),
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
    'schema', 'source_commit', 'source_commit_verified', 'source_sha256', 'showdown_commit', 'pool_sha256',
    'format_id', 'protocol_completed', 'truncated', 'roster', 'pairs_expected',
    'pairs_completed', 'matched', 'mismatches', 'status_counts', 'causes',
    'equal_speed_order_counts', 'unreachable_causes', 'additional_directed_checks',
    'first_divergences', 'directed_first_divergences', 'form_check',
))
ADDITIONAL_CHECK_KEYS = frozenset(('scenarios', 'cases', 'triggers', 'mismatches'))
ROSTER_KEYS = frozenset(('first_game', 'games', 'constructor_range'))
CAUSE_KEYS = frozenset(('random_triggers', 'directed_triggers', 'mismatches', 'checked'))
ORDER_COUNT_KEYS = frozenset(('p1_first', 'p2_first', 'phazing_drag_ties'))
UNREACHABLE_FILE_KEYS = frozenset(('schema', 'causes'))
UNREACHABLE_ENTRY_KEYS = frozenset(('cause', 'reason', 'census_path', 'census_sha256'))
FIRST_DIVERGENCE_KEYS = frozenset(('pair', 'step', 'field', 'cause'))
DIRECTED_DIVERGENCE_KEYS = frozenset(('scenario', 'case', 'seed', 'check', 'step', 'field'))
FORM_CHECK_KEYS = frozenset((
    'qualifying', 'reason', 'findings',
    'waived_random_observations', 'random_waiver_keys',
    'waived_directed_observations', 'directed_waiver_keys',
))

DECLARED_FILE_KEYS = frozenset(('schema', 'random_mismatches', 'directed_mismatches'))
DECLARED_RANDOM_KEYS = frozenset(('pair', 'step', 'field', 'reason', 'optional', 'optional_reason'))
DECLARED_DIRECTED_KEYS = frozenset(
    ('scenario', 'case', 'seed', 'step', 'field', 'reason', 'optional', 'optional_reason')
)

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
    'form_check': FORM_CHECK_KEYS,
    'declared_file': DECLARED_FILE_KEYS,
    'declared_random': DECLARED_RANDOM_KEYS,
    'declared_directed': DECLARED_DIRECTED_KEYS,
})

REFUSED_STATUSES = frozenset(('HARNESS_ERROR', 'NO_REFERENCE_REQUEST', 'GPU_INVALID_ACTION'))
ALLOWED_RANDOM_NONMATCHED_STATUSES = frozenset((
    'STATE_MISMATCH',
    'LEGAL_ACTION_MISMATCH',
    'TERMINAL_MISMATCH',
    'INITIAL_CONTRACT_MISMATCH',
    'UNRESOLVED_INITIAL_CHANCE',
    'UNRESOLVED_CHANCE_ROLE',
    'REQUEST_CAP',
))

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


def validate_unreachable_cause(value, loc='UnreachableCause'):
    """Shape and value checks of one declaration. Whether the declaration is admitted is decided only by
    check_unreachable_declaration against the pinned table."""
    _checked_record(value, UnreachableCause, (str, str, str, str), loc)
    if value.cause not in CAUSE_ID_SET:
        raise Refused(f'{loc}.cause: unknown cause {value.cause!r}')
    if not nonempty_str(value.reason, stripped=True):
        raise Refused(f'{loc}.reason: must be a non-empty stripped string')
    if not nonempty_str(value.census_path, stripped=True):
        raise Refused(f'{loc}.census_path: must be a non-empty stripped string')
    if not exact_hex(value.census_sha256, (64,)):
        raise Refused(f'{loc}.census_sha256: must be 64-char lowercase hex')
    return value


def validate_pinned_unreachable(value, loc='PinnedUnreachable'):
    _checked_record(value, PinnedUnreachable, (str, str, str, str, str, str), loc)
    if value.cause not in CAUSE_ID_SET:
        raise Refused(f'{loc}.cause: unknown cause {value.cause!r}')
    for name in ('reason', 'census_path', 'census_predicate'):
        if not nonempty_str(getattr(value, name), stripped=True):
            raise Refused(f'{loc}.{name}: must be a non-empty stripped string')
    if not exact_hex(value.census_sha256, (64,)):
        raise Refused(f'{loc}.census_sha256: must be 64-char lowercase hex')
    if not exact_hex(value.showdown_commit, (40,)):
        raise Refused(f'{loc}.showdown_commit: must be a 40-char lowercase hex commit')
    return value


def _require(condition, loc, message):
    if not condition:
        raise Refused(f'{loc}: {message}')


def _grudge_census_proves_unreachable(doc, pinned, loc):
    """The Grudge census's own conclusion, read with exact keys and exact primitive types (bool is not int, 0.0
    is not 0): the census was taken at the pinned Showdown revision and found no set carrying Grudge."""
    check_exact_keys(doc, GRUDGE_CENSUS_KEYS, loc)
    _require(type(doc['schema']) is str and doc['schema'] == GRUDGE_CENSUS_SCHEMA, loc, 'schema is not the Grudge census schema')
    _require(type(doc['showdown_commit']) is str and doc['showdown_commit'] == pinned.showdown_commit, loc,
             'census was not taken at the pinned Showdown revision')
    _require(type(doc['conclusion']) is str and doc['conclusion'] == 'NO_SET_CARRIES_GRUDGE', loc,
             'census conclusion is not NO_SET_CARRIES_GRUDGE')
    for key in ('grudge_sets', 'grudge_mentions_in_teams_js', 'grudge_mentions_in_teams_ts'):
        _require(type(doc[key]) is int and doc[key] == 0, loc, f'{key} must be exact integer 0')
    _require(type(doc['grudge_hits']) is list and doc['grudge_hits'] == [], loc, 'grudge_hits must be an empty list')
    for key in ('species_count', 'roles_count', 'movepool_slots_count', 'unique_moves_count'):
        _require(exact_pos_int(doc[key]), loc, f'{key} must be a positive integer')
    moves = doc['unique_moves']
    _require(type(moves) is list and all(type(m) is str for m in moves) and len(moves) == doc['unique_moves_count'],
             loc, 'unique_moves must be a list of strings matching unique_moves_count')
    _require('grudge' not in moves, loc, 'unique_moves contains grudge')
    files = doc['generator_files']
    check_exact_keys(files, GRUDGE_GENERATOR_FILE_KEYS, f'{loc}.generator_files')
    for name in sorted(GRUDGE_GENERATOR_FILE_KEYS):
        entry = files[name]
        check_exact_keys(entry, GENERATOR_FILE_ENTRY_KEYS, f'{loc}.generator_files.{name}')
        _require(nonempty_str(entry['path'], stripped=True) and exact_hex(entry['sha256'], (64,)), loc,
                 f'generator_files.{name} must hold a path and a 64-hex sha256')
    variants = doc['variant_port_check']
    check_exact_keys(variants, GRUDGE_VARIANT_KEYS, f'{loc}.variant_port_check')
    _require(type(variants['checked']) is bool and variants['checked'] is True, loc, 'variant_port_check.checked must be true')
    _require(type(variants['grudge_variants']) is int and variants['grudge_variants'] == 0, loc,
             'variant_port_check.grudge_variants must be exact integer 0')
    _require(type(variants['grudge_variant_hits']) is list and variants['grudge_variant_hits'] == [], loc,
             'variant_port_check.grudge_variant_hits must be an empty list')
    _require(exact_pos_int(variants['total_variants']), loc, 'variant_port_check.total_variants must be a positive integer')
    _require(type(variants['species_count']) is int and variants['species_count'] == doc['species_count'], loc,
             'variant_port_check.species_count disagrees with species_count')
    _require(nonempty_str(variants['pin'], stripped=True) and nonempty_str(variants['source_hash'], stripped=True), loc,
             'variant_port_check.pin and source_hash must be non-empty strings')


SHOWDOWN_REVISION = '24c80eefdadc02bbcac1d3a3e69c9f89dad244f7'
GRUDGE_CENSUS_SCHEMA = 'pokezero.grudge_census.v1'
GRUDGE_CENSUS_KEYS = frozenset((
    'schema', 'showdown_commit', 'conclusion', 'grudge_sets', 'grudge_hits', 'grudge_mentions_in_teams_js',
    'grudge_mentions_in_teams_ts', 'species_count', 'roles_count', 'movepool_slots_count', 'unique_moves',
    'unique_moves_count', 'generator_files', 'variant_port_check',
))
GRUDGE_GENERATOR_FILE_KEYS = frozenset(('sets_json', 'teams_js', 'teams_ts'))
GENERATOR_FILE_ENTRY_KEYS = frozenset(('path', 'sha256'))
GRUDGE_VARIANT_KEYS = frozenset((
    'checked', 'grudge_variant_hits', 'grudge_variants', 'pin', 'source_hash', 'species_count', 'total_variants',
))

# Census conclusion predicates, by name. A pinned row names the predicate for its own cause.
CENSUS_PREDICATES = MappingProxyType({
    'grudge_census_v1': _grudge_census_proves_unreachable,
})

# The pinned unreachable table: the only causes that may be exempt from the trigger minimum, each bound to its census
# (path and sha256 of the census bytes), the Showdown revision the census was taken at, and the census predicate for
# that cause. A declaration is admitted only when it names a cause in this table and equals its row in every field.
PINNED_UNREACHABLE = MappingProxyType({
    'grudge_recoil_ko': PinnedUnreachable(
        cause='grudge_recoil_ko',
        reason=(
            'No Gen 3 random-battle set in December Showdown (24c80eef) carries Grudge across all 220 species, '
            '396 roles, 2,022 movepool slots, and 1,586 enumerated variants; teams.ts and dist/teams.js contain '
            'zero references to Grudge.'
        ),
        census_path='gpu_engine/pin_gate_scenarios/grudge_census_24c80eef.json',
        census_sha256='b4aad96345e47d86a232db36445b3b16c20cfa10d5e75a6c60c28e72010ae78c',
        showdown_commit=SHOWDOWN_REVISION,
        census_predicate='grudge_census_v1',
    ),
})


def _load_json_document(path: Path, loc):
    def _no_constant(name):
        raise Refused(f'{loc}: non-finite constant {name} is not admitted')
    try:
        data = json.loads(Path(path).read_text(encoding='utf-8'), parse_constant=_no_constant)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise Refused(f'{loc}: cannot read JSON document: {error}') from error
    reject_nonfinite_tree(data, loc)
    return data


def census_proves_unreachable(cause, document, loc='census'):
    """Apply the pinned row's census predicate for ``cause`` to an already-parsed census document."""
    pinned = PINNED_UNREACHABLE.get(cause) if type(cause) is str else None
    if pinned is None:
        raise Refused(f'{loc}: no pinned unreachable row for cause {cause!r}')
    validate_pinned_unreachable(pinned, f'{loc}: pinned row')
    CENSUS_PREDICATES[pinned.census_predicate](document, pinned, loc)
    return pinned


def check_unreachable_declaration(value, loc='UnreachableCause', *, showdown_commit=None):
    """Admit one unreachable declaration only through the pinned table, looked up by the cause's name: the
    declaration must equal the pinned row in every field, the census bytes at the pinned path must hash to the
    pinned sha256, the census's own conclusion for that cause must hold, and (when given) the receipt's Showdown
    revision must be the pinned one. Returns the pinned row."""
    validate_unreachable_cause(value, loc)
    pinned = PINNED_UNREACHABLE.get(value.cause)
    if pinned is None:
        raise Refused(f'{loc}: cause {value.cause!r} has no row in the pinned unreachable table')
    validate_pinned_unreachable(pinned, f'{loc}: pinned row')
    declared = (value.cause, value.reason, value.census_path, value.census_sha256)
    if declared != (pinned.cause, pinned.reason, pinned.census_path, pinned.census_sha256):
        raise Refused(f'{loc}: declaration for {value.cause!r} differs from its pinned row')
    census = _REPO_ROOT / pinned.census_path
    if not census.is_file():
        raise Refused(f'{loc}: pinned census for {pinned.cause!r} is missing')
    if file_sha256(census) != pinned.census_sha256:
        raise Refused(f'{loc}: census bytes for {pinned.cause!r} do not match the pinned sha256')
    CENSUS_PREDICATES[pinned.census_predicate](_load_json_document(census, f'{loc}: census'), pinned, f'{loc}: census')
    if showdown_commit is not None and showdown_commit != pinned.showdown_commit:
        raise Refused(f'{loc}: {pinned.cause!r} is pinned unreachable only at Showdown {pinned.showdown_commit}')
    return pinned


def validate_form_check(value, loc='FormCheck'):
    _checked_record(value, FormCheck, (bool, str, tuple, int, int, int, int), loc)
    if value.qualifying is not False:
        raise Refused(f'{loc}.qualifying: a form check is never qualifying')
    if value.reason != NONQUALIFYING_REASON:
        raise Refused(f'{loc}.reason: must be the fixed non-qualifying reason')
    if not all(type(item) is str and nonempty_str(item) for item in value.findings):
        raise Refused(f'{loc}.findings: must be a tuple of non-empty strings')
    for name in ('waived_random_observations', 'random_waiver_keys', 'waived_directed_observations',
                 'directed_waiver_keys'):
        if getattr(value, name) < 0:
            raise Refused(f'{loc}.{name}: must be a non-negative integer')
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
    _checked_record(value, DeclaredDirectedMismatch, (str, str, tuple, int, str, str, bool, str), loc)
    if not nonempty_str(value.scenario, stripped=True, no_wildcards=True):
        raise Refused(f'{loc}.scenario: must be an exact non-empty string with no wildcards')
    if not nonempty_str(value.case, stripped=True, no_wildcards=True):
        raise Refused(f'{loc}.case: must be an exact non-empty string with no wildcards')
    if not exact_seed(value.seed, tuple):
        raise Refused(f'{loc}.seed: must be {SEED_LENGTH} non-negative integers')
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
        key = directed_key(item.scenario, item.case, item.seed, item.step, item.field)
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
PinnedUnreachable._validator = staticmethod(validate_pinned_unreachable)
FormCheck._validator = staticmethod(validate_form_check)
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


def _validate_unreachable_entries(entries, loc, *, showdown_commit=None) -> tuple:
    """Admit a list of unreachable declarations through the pinned table; returns the pinned rows."""
    if type(entries) is not list and type(entries) is not tuple:
        raise Refused(f'{loc}: must be a list or tuple')
    seen = set()
    pinned_rows = []
    for idx, raw_item in enumerate(entries):
        iloc = f'{loc}[{idx}]'
        if type(raw_item) is UnreachableCause:
            rec = raw_item
        elif type(raw_item) is dict:
            check_exact_keys(raw_item, UNREACHABLE_ENTRY_KEYS, iloc)
            rec = UnreachableCause(
                cause=raw_item['cause'],
                reason=raw_item['reason'],
                census_path=raw_item['census_path'],
                census_sha256=raw_item['census_sha256'],
            )
        else:
            raise Refused(f'{iloc}: expected UnreachableCause or dict, got {type(raw_item).__name__}')
        pinned = check_unreachable_declaration(rec, iloc, showdown_commit=showdown_commit)
        if pinned.cause in seen:
            raise Refused(f'{iloc}: duplicate unreachable cause {pinned.cause!r}')
        seen.add(pinned.cause)
        pinned_rows.append(pinned)
    return tuple(pinned_rows)


def load_unreachable_declarations(path: Path) -> tuple:
    """Load a committed unreachable-causes file; every entry must equal its row in the pinned table."""
    data = _load_json_document(path, str(path))
    check_exact_keys(data, UNREACHABLE_FILE_KEYS, str(path))
    if data['schema'] != UNREACHABLE_SCHEMA:
        raise Refused(f'{path}: schema must be {UNREACHABLE_SCHEMA!r}')
    _validate_unreachable_entries(data['causes'], f'{path}: causes')
    return tuple(UnreachableCause(c['cause'], c['reason'], c['census_path'], c['census_sha256']) for c in data['causes'])


def _check_optional(item, iloc):
    if not exact_bool(item['optional']):
        raise Refused(f'{iloc}: optional must be bool')
    if not exact_str(item['optional_reason']):
        raise Refused(f'{iloc}: optional_reason must be a string')


def declared_mismatches_from_json(data, loc='declared_mismatches'):
    """Strictly convert a JSON named-mismatches document into immutable records (exact keys and primitive types)."""
    check_exact_keys(data, DECLARED_FILE_KEYS, loc)
    if type(data['schema']) is not str or data['schema'] != DECLARED_MISMATCHES_SCHEMA:
        raise Refused(f'{loc}: schema must be {DECLARED_MISMATCHES_SCHEMA!r}')
    if type(data['random_mismatches']) is not list or type(data['directed_mismatches']) is not list:
        raise Refused(f'{loc}: random_mismatches and directed_mismatches must be lists')
    random_list = []
    for idx, item in enumerate(data['random_mismatches']):
        iloc = f'{loc}: random_mismatches[{idx}]'
        check_exact_keys(item, DECLARED_RANDOM_KEYS, iloc)
        if not exact_nonneg_int(item['pair']) or not exact_nonneg_int(item['step']):
            raise Refused(f'{iloc}: pair and step must be non-negative integers')
        _check_optional(item, iloc)
        random_list.append(validate_declared_random_mismatch(DeclaredRandomMismatch(
            item['pair'], item['step'], item['field'], item['reason'], item['optional'], item['optional_reason'],
        ), iloc))
    directed_list = []
    for idx, item in enumerate(data['directed_mismatches']):
        iloc = f'{loc}: directed_mismatches[{idx}]'
        check_exact_keys(item, DECLARED_DIRECTED_KEYS, iloc)
        if not exact_seed(item['seed'], list):
            raise Refused(f'{iloc}: seed must be a list of {SEED_LENGTH} non-negative integers')
        if not exact_nonneg_int(item['step']):
            raise Refused(f'{iloc}: step must be a non-negative integer')
        _check_optional(item, iloc)
        directed_list.append(validate_declared_directed_mismatch(DeclaredDirectedMismatch(
            item['scenario'], item['case'], tuple(item['seed']), item['step'], item['field'], item['reason'],
            item['optional'], item['optional_reason'],
        ), iloc))
    return validate_declared_mismatches(DeclaredMismatches(
        schema=DECLARED_MISMATCHES_SCHEMA,
        random_mismatches=tuple(random_list),
        directed_mismatches=tuple(directed_list),
    ), loc)


def load_declared_mismatches(path: Path):
    """Load and strictly validate a committed named-mismatches file into immutable records."""
    return declared_mismatches_from_json(_load_json_document(path, str(path)), str(path))


def _declared_record(declared_mismatches):
    if declared_mismatches is None:
        return DeclaredMismatches(DECLARED_MISMATCHES_SCHEMA, (), ())
    if type(declared_mismatches) is DeclaredMismatches:
        return validate_declared_mismatches(declared_mismatches, 'declared_mismatches')
    if type(declared_mismatches) is dict:
        return declared_mismatches_from_json(declared_mismatches, 'declared_mismatches')
    raise Refused(f'declared_mismatches: expected DeclaredMismatches or dict, got {type(declared_mismatches).__name__}')


def _validate_evidence(data, *, expected_pairs, registered_range, source):
    """Validate everything in a receipt except its stored form check; return the evidence the form check is derived
    from."""
    reject_nonfinite_tree(data, source)
    if type(data) is dict and (data.get('schema') == _AGGREGATE_VERDICT_SCHEMA or 'verdict' in data):
        raise VerdictUnavailable(f'{source}: a receipt that stores an aggregate verdict ({_AGGREGATE_VERDICT_SCHEMA}) '
                                 f'is not admitted; {NONQUALIFYING_REASON}')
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
    if not exact_bool(data['source_commit_verified']):
        raise Refused(f'{source}: source_commit_verified must be exact bool')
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
        if not (is_matched_status(status) or status in ALLOWED_RANDOM_NONMATCHED_STATUSES or status in REFUSED_STATUSES):
            raise Refused(f'{source}: status_counts has unknown status {status!r}')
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

    unreachable = _validate_unreachable_entries(
        data['unreachable_causes'], f'{source}: unreachable_causes', showdown_commit=data['showdown_commit'],
    )

    add_checks = data['additional_directed_checks']
    if type(add_checks) is not dict:
        raise Refused(f'{source}: additional_directed_checks must be a JSON object')
    for gname, gval in add_checks.items():
        if not nonempty_str(gname, stripped=True, no_wildcards=True) or gname in CAUSE_ID_SET:
            raise Refused(f'{source}: additional_directed_checks has invalid group key {gname!r}')
        gloc = f'{source}: additional_directed_checks.{gname}'
        check_exact_keys(gval, ADDITIONAL_CHECK_KEYS, gloc)
        for k in sorted(ADDITIONAL_CHECK_KEYS):
            if not exact_nonneg_int(gval[k]):
                raise Refused(f'{gloc}.{k}: must be a non-negative integer')

    entries = data['first_divergences']
    if type(entries) is not list:
        raise Refused(f'{source}: first_divergences must be a list')
    random_obs = []
    seen_pair_field = set()
    pair_identity = {}
    for index, item in enumerate(entries):
        loc = f'{source}: first_divergences[{index}]'
        check_exact_keys(item, FIRST_DIVERGENCE_KEYS, loc)
        pair, step, field, cause = item['pair'], item['step'], item['field'], item['cause']
        if not exact_nonneg_int(pair) or not (first_game <= pair < first_game + games):
            raise Refused(f'{loc}: pair {pair!r} is outside roster [{first_game}, {first_game + games})')
        if not exact_nonneg_int(step):
            raise Refused(f'{loc}: step must be a non-negative integer')
        if not nonempty_str(field, stripped=True, no_wildcards=True):
            raise Refused(f'{loc}: field must be a non-empty exact field string')
        if cause is not None and not (type(cause) is str and cause in CAUSE_ID_SET):
            raise Refused(f'{loc}: cause must be null or one of the registered causes')
        if (pair, field) in seen_pair_field:
            raise Refused(f'{loc}: duplicate first_divergence for pair={pair}, field={field!r}')
        seen_pair_field.add((pair, field))
        if pair in pair_identity and pair_identity[pair] != (step, cause):
            raise Refused(f'{loc}: pair {pair} has conflicting first-divergence step or cause')
        pair_identity[pair] = (step, cause)
        random_obs.append((pair, step, field, cause))
    if len(pair_identity) != mismatches:
        raise Refused(f'{source}: distinct diverging pairs ({len(pair_identity)}) != mismatches ({mismatches})')

    d_entries = data['directed_first_divergences']
    if type(d_entries) is not list:
        raise Refused(f'{source}: directed_first_divergences must be a list')
    directed_obs = []
    seen_dir = set()
    case_identity = {}
    for index, item in enumerate(d_entries):
        loc = f'{source}: directed_first_divergences[{index}]'
        check_exact_keys(item, DIRECTED_DIVERGENCE_KEYS, loc)
        scenario, case, seed = item['scenario'], item['case'], item['seed']
        check, step, field = item['check'], item['step'], item['field']
        if not nonempty_str(scenario, stripped=True, no_wildcards=True):
            raise Refused(f'{loc}: scenario must be a non-empty exact string')
        if not nonempty_str(case, stripped=True, no_wildcards=True):
            raise Refused(f'{loc}: case must be a non-empty exact string')
        if not exact_seed(seed, list):
            raise Refused(f'{loc}: seed must be a list of {SEED_LENGTH} non-negative integers')
        if not (type(check) is str and (check in CAUSE_ID_SET or check in add_checks)):
            raise Refused(f'{loc}: check must name a registered cause or an additional directed check group')
        if not exact_nonneg_int(step):
            raise Refused(f'{loc}: step must be a non-negative integer')
        if not nonempty_str(field, stripped=True, no_wildcards=True):
            raise Refused(f'{loc}: field must be a non-empty exact field string')
        identity = (scenario, case, tuple(seed), step, field)
        if identity in seen_dir:
            raise Refused(f'{loc}: duplicate directed observation {identity!r}')
        seen_dir.add(identity)
        unit = (scenario, case, tuple(seed))
        if unit in case_identity and case_identity[unit] != (step, check):
            raise Refused(f'{loc}: case {unit!r} has conflicting first-divergence step or check')
        case_identity[unit] = (step, check)
        directed_obs.append((scenario, case, tuple(seed), check, step, field))

    return dict(
        random_obs=random_obs,
        directed_obs=directed_obs,
        unreachable=unreachable,
        causes=causes,
        additional_checks=add_checks,
        pair_causes={pair: cause for pair, (_, cause) in pair_identity.items()},
        case_checks={unit: check for unit, (_, check) in case_identity.items()},
    )


def _derive_form_check(evidence, *, unreachable_declarations, declared_mismatches):
    failures: list[str] = []

    receipt_unreachable = {row.cause: row for row in evidence['unreachable']}
    caller_unreachable = {row.cause: row for row in _validate_unreachable_entries(
        unreachable_declarations, 'unreachable_declarations')}
    if set(caller_unreachable) != set(receipt_unreachable):
        failures.append(
            f'unreachable_causes mismatch: receipt={sorted(receipt_unreachable)} vs declared={sorted(caller_unreachable)}'
        )

    causes = evidence['causes']
    for cid in CAUSE_IDS:
        c = causes[cid]
        total_tr = c['random_triggers'] + c['directed_triggers']
        if cid in receipt_unreachable and cid in caller_unreachable:
            if c['random_triggers'] > 0:
                failures.append(
                    f'unreachable cause {cid!r} observed in random play ({c["random_triggers"]} triggers): '
                    'declaration refuted'
                )
        elif total_tr < MIN_TRIGGERS:
            failures.append(f'cause {cid!r} has only {total_tr} total triggers (minimum {MIN_TRIGGERS} required)')

    # Every mismatch count is accounted for by observed divergence records: one diverging pair or one diverging
    # directed case (scenario, case, seed) per counted mismatch, attributed to the same cause or check group.
    observed = {}
    for cause in evidence['pair_causes'].values():
        if cause is not None:
            observed[cause] = observed.get(cause, 0) + 1
    for check in evidence['case_checks'].values():
        observed[check] = observed.get(check, 0) + 1
    add_checks = evidence['additional_checks']
    accounting = [(f'cause {cid!r}', causes[cid]['mismatches'], observed.get(cid, 0)) for cid in CAUSE_IDS]
    accounting += [(f'directed check {g!r}', add_checks[g]['mismatches'], observed.get(g, 0)) for g in sorted(add_checks)]
    random_obs, directed_obs = evidence['random_obs'], evidence['directed_obs']
    for label, reported, seen in accounting:
        if reported != seen:
            failures.append(f'{label} reports {reported} mismatches but {seen} observed divergence records account for them')

    dm_rec = _declared_record(declared_mismatches)
    rand_declared = {(e.pair, e.step, e.field): e for e in dm_rec.random_mismatches}
    dir_declared = {directed_key(e.scenario, e.case, e.seed, e.step, e.field): e for e in dm_rec.directed_mismatches}

    waived_random = 0
    rand_seen = set()
    for pair, step, field, _cause in random_obs:
        key = (pair, step, field)
        rand_seen.add(key)
        if key in rand_declared:
            waived_random += 1
        else:
            failures.append(f'unnamed random-play mismatch: pair={pair} step={step} field={field}')
    for key, entry in sorted(rand_declared.items()):
        if key not in rand_seen and not entry.optional:
            failures.append(f'unobserved named random-play mismatch: pair={key[0]} step={key[1]} field={key[2]}')

    waived_directed = 0
    dir_seen = set()
    for scenario, case, seed, _check, step, field in directed_obs:
        key = directed_key(scenario, case, seed, step, field)
        dir_seen.add(key)
        if key in dir_declared:
            waived_directed += 1
        else:
            failures.append(
                f'unnamed directed mismatch: scenario={scenario} case={case} seed={list(seed)} step={step} field={field}'
            )
    for key, entry in sorted(dir_declared.items()):
        if key not in dir_seen and not entry.optional:
            failures.append(
                f'unobserved named directed mismatch: scenario={entry.scenario} case={entry.case} '
                f'seed={list(entry.seed)} step={entry.step} field={entry.field}'
            )

    return _registered(FormCheck, FormCheck(
        qualifying=False,
        reason=NONQUALIFYING_REASON,
        findings=tuple(failures),
        waived_random_observations=waived_random,
        random_waiver_keys=len(rand_declared),
        waived_directed_observations=waived_directed,
        directed_waiver_keys=len(dir_declared),
    ), 'form check')


def _form_check_from_evidence(receipt, *, expected_pairs, registered_range, unreachable_declarations,
                              declared_mismatches, source):
    evidence = _validate_evidence(receipt, expected_pairs=expected_pairs, registered_range=registered_range, source=source)
    return _derive_form_check(
        evidence, unreachable_declarations=unreachable_declarations, declared_mismatches=declared_mismatches,
    )


def _form_check_json(record):
    """The JSON form of a validated FormCheck record, as a receipt stores it."""
    _registered(FormCheck, record, 'form check')
    return dict(
        qualifying=False,
        reason=record.reason,
        findings=list(record.findings),
        waived_random_observations=record.waived_random_observations,
        random_waiver_keys=record.random_waiver_keys,
        waived_directed_observations=record.waived_directed_observations,
        directed_waiver_keys=record.directed_waiver_keys,
    )


def _check_stored_form_check(stored, source):
    if type(stored) is dict and 'passed' in stored:
        raise VerdictUnavailable(f'{source}: form_check stores a passed field; {NONQUALIFYING_REASON}')
    check_exact_keys(stored, FORM_CHECK_KEYS, f'{source}: form_check')
    if not exact_bool(stored['qualifying']) or stored['qualifying'] is not False:
        raise Refused(f'{source}: form_check.qualifying must be exact false')
    if not exact_str(stored['reason']) or stored['reason'] != NONQUALIFYING_REASON:
        raise Refused(f'{source}: form_check.reason must be the fixed non-qualifying reason')
    if type(stored['findings']) is not list or not all(nonempty_str(x) for x in stored['findings']):
        raise Refused(f'{source}: form_check.findings must be a list of non-empty strings')
    for key in ('waived_random_observations', 'random_waiver_keys', 'waived_directed_observations', 'directed_waiver_keys'):
        if not exact_nonneg_int(stored[key]):
            raise Refused(f'{source}: form_check.{key} must be a non-negative integer')


def nonqualifying_form_check(
    data,
    *,
    expected_pairs,
    registered_range=REGISTERED_CONSTRUCTOR_RANGE,
    unreachable_declarations=(),
    declared_mismatches=None,
    source='random-play receipt',
):
    """NON-QUALIFYING form check of a closed pokezero.pin_gate_receipt.v3 receipt. Returns a FormCheck record.

    It checks exact keys and primitive types, the pinned unreachable table and its census, count reconciliation,
    and the divergence records, re-derives the form check's findings from that evidence, and refuses a receipt whose
    stored form check differs in any field. It issues no verdict: a qualifying result needs per-pair rows and
    observed directed firings, which this reader does not verify. The record it returns always has
    qualifying=False, whatever its findings."""
    record = _form_check_from_evidence(
        data,
        expected_pairs=expected_pairs,
        registered_range=registered_range,
        unreachable_declarations=unreachable_declarations,
        declared_mismatches=declared_mismatches,
        source=source,
    )
    derived = _form_check_json(record)
    stored = data['form_check']
    _check_stored_form_check(stored, source)
    if stored != derived:
        raise Refused(f'{source}: stored form check differs from the form check derived from its evidence')
    return record


def validate_receipt(*args, **kwargs):
    """Compatibility name: it used to return an aggregate verdict and now refuses with VerdictUnavailable.

    The receipt holds aggregates, which cannot qualify the gate; use nonqualifying_form_check for the form check."""
    raise VerdictUnavailable(f'validate_receipt no longer issues a verdict ({NONQUALIFYING_REASON}); '
                             'call nonqualifying_form_check for the non-qualifying form check')


def make_receipt(
    *,
    source_commit,
    source_sha256,
    source_commit_verified=False,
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
):
    """Build a closed pokezero.pin_gate_receipt.v3 receipt. Its form check (always non-qualifying) is derived here
    from the evidence; no caller supplies it. The finished receipt is form-checked as any reader would.

    source_commit_verified is True only when the writer read source_commit from a git checkout; otherwise
    source_commit is a claim, not verified, and the run's identity is source_sha256 (the source-file hashes)."""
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
    reg = list(REGISTERED_CONSTRUCTOR_RANGE if registered_range is None else registered_range)
    if type(unreachable_causes) not in (list, tuple):
        raise Refused(f'unreachable_causes: expected a list or tuple, got {type(unreachable_causes).__name__}')
    unreach_list = []
    for idx, u in enumerate(unreachable_causes):
        if type(u) is UnreachableCause:
            unreach_list.append(u._asdict())
        elif type(u) is dict:
            unreach_list.append(dict(u))
        else:
            raise Refused(f'unreachable_causes[{idx}]: expected UnreachableCause or dict, got {type(u).__name__}')
    if type(equal_speed_order_counts) is not dict:
        raise Refused(f'equal_speed_order_counts: expected dict, got {type(equal_speed_order_counts).__name__}')
    check_exact_keys(equal_speed_order_counts, ORDER_COUNT_KEYS, 'equal_speed_order_counts')

    receipt = dict(
        schema=SCHEMA,
        source_commit=source_commit,
        source_commit_verified=source_commit_verified,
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
        unreachable_causes=unreach_list,
        additional_directed_checks={
            str(k): dict(v) for k, v in (additional_directed_checks or {}).items()
        },
        first_divergences=[dict(item) for item in first_divergences],
        directed_first_divergences=[dict(item) for item in directed_first_divergences],
        form_check=None,
    )
    receipt['form_check'] = _form_check_json(_form_check_from_evidence(
        receipt,
        expected_pairs=games,
        registered_range=reg,
        unreachable_declarations=unreach_list,
        declared_mismatches=declared_mismatches,
        source='random-play receipt',
    ))
    nonqualifying_form_check(
        receipt,
        expected_pairs=games,
        registered_range=reg,
        unreachable_declarations=unreach_list,
        declared_mismatches=declared_mismatches,
    )
    return receipt
