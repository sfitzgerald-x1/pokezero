"""The battle rules a replay applies: one immutable record per simulator revision.

Two simulator revisions are described here. Every rule that differs between them is one field of a
record. A field is classed in one of three ways:

* ``replayed``: a tracker outside the engine step replays it (belief ledgers, encoders, constructors,
  world builders, device hooks).
* ``engine-only``: only the engine step implements it.
* ``unreachable``: the admitted format cannot reach it.

A tracker reads a rule only from a record that the registry hands it. It never compares revisions
itself, and it never keeps its own copy of a rule. There are two bindings, and the caller does not
choose between them:

* ``world_rules(contract)``: the rules of the world a wire stream was written in. They are read once
  from the authenticated contract that admitted the stream.
* ``engine_rules()``: the rules of the engine's own battle, taken from the engine's mechanics
  revision.

A device or compiled consumer receives a form generated from these records
(``gpu_engine.replay_rules_device``), never a hand-written constant.

This module imports only the standard library.
"""
from __future__ import annotations

import hashlib
import json
from types import MappingProxyType
from typing import Any


CHAMPION_REVISION = 'f76228a1354b5d0f307ca2d16101294ad3a2308b'
SUCCESSOR_REVISION = '24c80eefdadc02bbcac1d3a3e69c9f89dad244f7'
DESCRIBED_REVISIONS = (CHAMPION_REVISION, SUCCESSOR_REVISION)

# The revision of the engine's own mechanics. Device consumers that mirror the engine's battle bind to it.
ENGINE_REVISION = SUCCESSOR_REVISION
# The world revisions a wire tracker may be admitted for. Their order does not matter.
ADMITTED_WORLD_REVISIONS = (CHAMPION_REVISION, SUCCESSOR_REVISION)

REPLAYED, ENGINE_ONLY, UNREACHABLE = 'replayed', 'engine-only', 'unreachable'
_SCOPES = (REPLAYED, ENGINE_ONLY, UNREACHABLE)


class ReplayRuleError(ValueError):
    """An unregistered revision, an unadmitted world, or a malformed or forged rule record."""


class _Source:
    """One statement about a simulator file: the text occurs there or it does not (whitespace-normalised)."""

    __slots__ = ('path', 'text', 'present')

    def __init__(self, path: str, text: str, present: bool):
        object.__setattr__(self, 'path', path)
        object.__setattr__(self, 'text', text)
        object.__setattr__(self, 'present', present)

    def __setattr__(self, name, value):
        raise AttributeError('a source statement is immutable')

    def __delattr__(self, name):
        raise AttributeError('a source statement is immutable')


def _src(path, text, present=True):
    return _Source(path, text, present)


class Markers:
    """How the enrolment search finds a rule's readers, as normalised forms.

    names: the rule's names, matched case-insensitively with a space, underscore or hyphen (or nothing)
    between words. leaves: state leaves and public state fields the rule touches, matched as exact
    identifiers. events: public wire strings, matched literally. patterns: extra regular expressions.
    exclude: regular expressions for over-broad senses of a name; a hit inside one does not count.
    """

    __slots__ = ('names', 'leaves', 'events', 'patterns', 'exclude')

    def __init__(self, *, names=(), leaves=(), events=(), patterns=(), exclude=()):
        for key, value in dict(names=names, leaves=leaves, events=events, patterns=patterns, exclude=exclude).items():
            if type(value) is not tuple or any(type(v) is not str or not v for v in value):
                raise ImportError(f'markers.{key} must be a tuple of non-empty str')
            object.__setattr__(self, key, value)

    def __setattr__(self, name, value):
        raise AttributeError('markers are immutable')

    def __delattr__(self, name):
        raise AttributeError('markers are immutable')


class FieldSpec:
    """One rule that differs between the described revisions.

    values maps each described revision to the value its simulator applies. sources maps each
    revision to statements about that revision's simulator source which establish the value. They
    are checked against real checkouts by an independent witness, never against our own code.
    markers (a Markers) are how the enrolment search finds the rule's readers.

    Every attribute is immutable all the way down: the value and source maps are read-only mappings,
    their values str or tuples, and nothing can be set or deleted.
    """

    __slots__ = ('name', 'scope', 'choices', 'values', 'sources', 'markers', 'summary')

    def __init__(self, name, scope, choices, values, sources, markers, summary):
        frozen = dict(name=name, scope=scope, choices=tuple(choices),
                      values=MappingProxyType(dict(values)),
                      sources=MappingProxyType({revision: tuple(statements) for revision, statements in sources.items()}),
                      markers=markers, summary=summary)
        for key, value in frozen.items():
            object.__setattr__(self, key, value)

    def __setattr__(self, name, value):
        raise AttributeError('a field specification is immutable')

    def __delattr__(self, name):
        raise AttributeError('a field specification is immutable')


A, S = CHAMPION_REVISION, SUCCESSOR_REVISION
_G3S, _G3A, _G3C = 'data/mods/gen3/scripts.ts', 'data/mods/gen3/abilities.ts', 'data/mods/gen3/conditions.ts'
_G4M, _G4I = 'data/mods/gen4/moves.ts', 'data/mods/gen4/items.ts'
_BA, _BT, _MV = 'sim/battle-actions.ts', 'sim/battle.ts', 'data/moves.ts'

FIELDS: tuple[FieldSpec, ...] = (
    FieldSpec(
        'pressure_extra_pp', REPLAYED, ('charged_to_called_move', 'charged_to_pp_bearing_caller'),
        {A: 'charged_to_called_move', S: 'charged_to_pp_bearing_caller'},
        {A: (_src(_G3S, 'pokemon.deductPP(move, extraPP);'),
             _src(_G3S, 'callerMoveForPressure', False)),
         S: (_src(_G3S, 'pokemon.deductPP(callerMoveForPressure || move, extraPP);'),)},
        Markers(names=('pressure', 'sleep talk', 'caller move for pressure', 'pressure targets', 'extra pp'), leaves=('sleep_talk_draws',), events=('ability: Pressure', '[from] Sleep Talk'), exclude=(r'back[\s_-]?pressure', r'(?:board|time|saturation|admission|league|counterplay|status)[\s_-]?pressure', r'pressured')),
        "Pressure's extra PP for a move called by another move (Sleep Talk is the case the "
        "admitted format reaches) is deducted from the immediate PP-bearing caller."),
    FieldSpec(
        'white_herb_entry_drop', ENGINE_ONLY, ('restored_after_entry', 'restored_during_entry'),
        {A: 'restored_after_entry', S: 'restored_during_entry'},
        {A: (_src(_G4I, 'onAnySwitchInPriority: undefined', False),),
         S: (_src(_G4I, 'onAnySwitchInPriority: undefined, // no inherit'),)},
        Markers(names=('white herb',), events=('item: White Herb',)),
        'White Herb restores a stat drop taken during entry before the next attack.'),
    FieldSpec(
        'encore_without_queued_move', REPLAYED, ('extra_turn', 'no_extra_turn'),
        {A: 'extra_turn', S: 'no_extra_turn'},
        {A: (_src(_MV, 'if (!this.queue.willMove(target)) { this.effectState.duration!++;'),
             _src(_G4M, 'const moveSlot = target.lastMove ? target.getMoveData(target.lastMove.id) : null;', False)),
         S: (_src(_G4M, 'const moveSlot = target.lastMove ? target.getMoveData(target.lastMove.id) : null;'),)},
        Markers(names=('encore',), leaves=('encore_move', 'encore_counter'), events=('move: Encore',)),
        "Whether Encore's duration gains one turn when the target has no move queued."),
    FieldSpec(
        'simultaneous_weather', ENGINE_ONLY, ('sorted_switch_in', 'last_surviving_setter'),
        {A: 'sorted_switch_in', S: 'last_surviving_setter'},
        {A: (_src(_BA, 'Gen 3 Weather-related abilities activate before other Pokemon switch in', False),),
         S: (_src(_BA, '// Gen 3 Weather-related abilities activate before other Pokemon switch in'),)},
        Markers(names=('weather setter', 'weather order', 'drizzle', 'drought', 'sand stream'), leaves=('weather', 'weather_counter'), events=('|-weather|',)),
        'On a turn after the first, the last surviving weather setter to execute sets the weather.'),
    FieldSpec(
        'forecast_with_suppressor', REPLAYED, ('reformed_on_switch_in', 'reformed_after_entry_hazard'),
        {A: 'reformed_on_switch_in', S: 'reformed_after_entry_hazard'},
        {A: (_src(_G3A, 'onAfterEntryHazard(pokemon) {', False),),
         S: (_src(_G3A, 'onAfterEntryHazard(pokemon) {'),)},
        Markers(names=('forecast', 'castform', 'air lock', 'cloud nine'), events=('-formechange',)),
        "Castform's Forecast takes its forme on entry, before a suppressor entering second."),
    FieldSpec(
        'spikes_ko_replacement', REPLAYED, ('other_entry_skipped', 'replacement_queued_behind_entry'),
        {A: 'other_entry_skipped', S: 'replacement_queued_behind_entry'},
        {A: (_src(_G3S, 'queuedSwitchOuts', False),),
         S: (_src(_G3S, 'const queuedSwitchOuts = this.queue.getSwitches().map(action => action.pokemon);'),)},
        Markers(names=('spikes', 'queued replacement', 'suspended replacement', 'queued switch outs', 'get switches', 'hazard ko'), leaves=('entry_pending', 'replacement_count'), events=('[from] Spikes',)),
        'An entry-hazard knock-out during a simultaneous replacement no longer skips the other '
        "entrant's entry; replacements can be requested while other switches are queued."),
    FieldSpec(
        'entry_ability_after_hazard_ko', REPLAYED, ('targets_doomed_entrant', 'targets_replacement'),
        {A: 'targets_doomed_entrant', S: 'targets_replacement'},
        {A: (_src(_BA, 'return !!pokemon.hp;', False),),
         S: (_src(_BA, 'return !!pokemon.hp;'),)},
        Markers(names=('intimidate', 'ability: trace'), events=('ability: Intimidate', 'ability: Trace'), patterns=(r"""['\"]trace['\"]""",)),
        "A faster entrant's Intimidate or Trace targets the replacement of a foe entrant that the "
        'entry hazard knocked out.'),
    FieldSpec(
        'knocked_off_item', REPLAYED, ('never_received', 'stripped_on_switch_in'),
        {A: 'never_received', S: 'stripped_on_switch_in'},
        {A: (_src(_BA, 'if (pokemon.itemKnockedOff && pokemon.item) {', False),
             _src('sim/pokemon.ts', 'if (this.battle.gen <= 4 && (this.itemKnockedOff || source.itemKnockedOff)) return false;')),
         S: (_src(_BA, 'if (pokemon.itemKnockedOff && pokemon.item) {'),)},
        Markers(names=('knock off', 'knocked off', 'item knocked', 'trick', 'thief', 'covet'), leaves=('item_knocked', 'removed'), events=('-enditem', '[from] move: Knock Off', '[from] move: Trick'), exclude=(r'trick[\s_-]?room', r'trick(?:y|s|ier)\b')),
        'A Pokemon whose item Knock Off removed can receive an item (Trick, Thief, Covet) and loses '
        'it on its next switch-in.'),
    FieldSpec(
        'tied_switch_in_sorts', ENGINE_ONLY, ('per_switcher_update', 'grouped_run_switch'),
        {A: 'per_switcher_update', S: 'grouped_run_switch'},
        {A: (_src(_BT, "if (this.gen < 5) this.eachEvent('Update');"),),
         S: (_src(_BT, "if (this.gen < 5) this.eachEvent('Update');", False),)},
        Markers(names=('speed sort', 'tie coin', 'entry ties', 'initial tie', 'tied sort'), leaves=('tie_coin',)),
        'The timing and count of equal-Speed tied sorts at switch-in (both revisions consume tie draws).'),
    FieldSpec(
        'phazing_switch_in', ENGINE_ONLY, ('phazed_via_queued_run_switch', 'phazed_at_once_on_retained_speed'),
        {A: 'phazed_via_queued_run_switch', S: 'phazed_at_once_on_retained_speed'},
        {A: (_src(_BA, 'if (isDrag && this.battle.gen >= 5) {'),),
         S: (_src(_BA, 'if (isDrag && this.battle.gen >= 5) {', False),)},
        Markers(names=('phaz', 'whirlwind', 'roar', 'drag'), leaves=('phazing_draws',), events=('|drag|',), exclude=(r'dragon', r'drag(?:ging)?[\s_-]?(?:and|&)[\s_-]?drop')),
        "A drag runs its switch-in at once and can sort a previously active tied entrant on its "
        'retained Speed.'),
    FieldSpec(
        'sleep_skipped_time_refund', REPLAYED, ('refund_at_switch_in', 'refund_at_switch_out'),
        {A: 'refund_at_switch_in', S: 'refund_at_switch_out'},
        {A: (_src(_G3C, 'onSwitchIn(target) { this.effectState.time += this.effectState.skippedTime;'),),
         S: (_src(_G3C, 'onSwitchOut(target) { this.effectState.time += this.effectState.skippedTime;'),)},
        Markers(names=('skipped time', 'sleep refund', 'sleep skipped'), leaves=('sleep_skipped',)),
        "Gen 3 sleep's skipped-turn refund is applied on departure, not on re-entry."),
    FieldSpec(
        'pursuit_faint_order', ENGINE_ONLY, ('win_check_first', 'bench_entry_first'),
        {A: 'win_check_first', S: 'bench_entry_first'},
        {A: (_src(_BA, 'resolveFaints({ checkWin: this.battle.gen >= 5 })', False),),
         S: (_src(_BA, 'if (pokemon.pursuitActivated) this.battle.resolveFaints({ checkWin: this.battle.gen >= 5 });'),)},
        Markers(names=('pursuit', 'destiny bond'), events=('move: Pursuit',)),
        "When an intercepted switch ends with the Pursuer's side out, the bench Pokemon enters before "
        'the win check.'),
    FieldSpec(
        'truant_state', REPLAYED, ('clock_only', 'clock_and_volatile'),
        {A: 'clock_only', S: 'clock_and_volatile'},
        {A: (_src(_G3A, "pokemon.addVolatile('truant');", False),),
         S: (_src(_G3A, "pokemon.addVolatile('truant');"),)},
        Markers(names=('truant', 'loaf'), leaves=('truant_loaf',)),
        "Truant's clock persists across a switch-out while its volatile does not; Baton Pass copies "
        'the volatile.'),
    FieldSpec(
        'grudge_source', UNREACHABLE, ('unless_source_fainted', 'unless_source_hp_zero'),
        {A: 'unless_source_fainted', S: 'unless_source_hp_zero'},
        {A: (_src(_MV, 'if (!source || source.fainted || !effect) return;'),),
         S: (_src(_MV, 'if (!source?.hp || !effect) return;'),)},
        Markers(names=('grudge',), events=('move: Grudge',)),
        'Grudge does not trigger when its source has zero HP at the faint (not only by recoil).'),
    FieldSpec(
        'hazard_ko_source_cleanup', REPLAYED, ('post_switch_update', 'next_update'),
        {A: 'post_switch_update', S: 'next_update'},
        {A: (_src(_BT, "if (this.gen < 5) this.eachEvent('Update');"),),
         S: (_src(_BT, "if (this.gen < 5) this.eachEvent('Update');", False),)},
        Markers(names=('attract', 'infatuat', 'cute charm'), events=('move: Attract',), exclude=(r'attractive', r'attractor')),
        "A volatile removed when its source leaves survives an entrant's entry-hazard knock-out "
        'until the next update, and stays if its source has returned by then.'),
)
del A, S

FIELD_NAMES: tuple[str, ...] = tuple(spec.name for spec in FIELDS)
SPECS = MappingProxyType({spec.name: spec for spec in FIELDS})


def _check_specs():
    if len(set(FIELD_NAMES)) != len(FIELD_NAMES) or 'revision' in FIELD_NAMES:
        raise ImportError('replay rule field names must be unique')
    for spec in FIELDS:
        if (type(spec.name) is not str or spec.scope not in _SCOPES or type(spec.choices) is not tuple
                or len(spec.choices) < 2 or any(type(c) is not str for c in spec.choices)
                or len(set(spec.choices)) != len(spec.choices)):
            raise ImportError(f'replay rule field {spec.name!r} is malformed')
        if type(spec.values) is not MappingProxyType or tuple(spec.values) != DESCRIBED_REVISIONS:
            raise ImportError(f'replay rule field {spec.name!r} must give one value per described revision, in order')
        for revision, value in spec.values.items():
            if type(value) is not str or value not in spec.choices:
                raise ImportError(f'replay rule field {spec.name!r}: {value!r} is not one of its choices')
        if type(spec.sources) is not MappingProxyType or tuple(spec.sources) != DESCRIBED_REVISIONS or not all(
                type(s) is tuple and s and all(type(x) is _Source for x in s) for s in spec.sources.values()):
            raise ImportError(f'replay rule field {spec.name!r} must cite source for every described revision')
        if type(spec.markers) is not Markers or not (spec.markers.names or spec.markers.leaves or spec.markers.events):
            raise ImportError(f'replay rule field {spec.name!r} must declare its enrolment markers')


_check_specs()


# ---- the sealed record -------------------------------------------------------------------------------

_TOKEN = object()


class _SealedRecordType(type):
    """The type of ReplayRules. It cannot be subclassed, called, or re-created, and its attributes are fixed."""

    def __new__(mcls, name, bases, namespace, *, _token=None):
        if _token is not _TOKEN:
            raise TypeError('the replay rule record type cannot be subclassed or re-created')
        return super().__new__(mcls, name, bases, namespace)

    def __init__(cls, name, bases, namespace, *, _token=None):
        super().__init__(name, bases, namespace)

    def __call__(cls, *args, **kwargs):
        raise TypeError('replay rule records are built only by the registry; use world_rules or engine_rules')

    def __setattr__(cls, name, value):
        raise TypeError('the attributes of the replay rule record type are fixed')

    def __delattr__(cls, name):
        raise TypeError('the attributes of the replay rule record type are fixed')


def _refused(what):
    def refused(*args, **kwargs):
        raise TypeError(f'ReplayRules.{what} is not supported')
    refused.__name__ = what
    return refused


def _rules_namespace():
    def __init_subclass__(cls, **kwargs):
        raise TypeError('the replay rule record type cannot be subclassed')

    def __eq__(self, other):
        validated(self)
        if type(other) is not ReplayRules:
            return False
        return validated(other) is self

    def __ne__(self, other):
        return not __eq__(self, other)

    def __hash__(self):
        return hash((ReplayRules, validated(self).digest))

    def __repr__(self):
        return f'ReplayRules({validated(self).revision[:8]})'

    def __reduce__(self):
        return (_record_by_revision, (validated(self).revision,))

    def __copy__(self):
        return validated(self)

    def __deepcopy__(self, memo):
        return validated(self)

    namespace = dict(
        __module__=__name__, __qualname__='ReplayRules', __slots__=(),
        __doc__='The rules one simulator revision applies. Read fields by name; never construct one.',
        __init_subclass__=classmethod(__init_subclass__), __eq__=__eq__, __ne__=__ne__, __hash__=__hash__,
        __repr__=__repr__, __reduce__=__reduce__, __reduce_ex__=lambda self, protocol: __reduce__(self),
        __copy__=__copy__, __deepcopy__=__deepcopy__, __bool__=lambda self: validated(self) is self,
        __lt__=_refused('__lt__'), __le__=_refused('__le__'), __gt__=_refused('__gt__'), __ge__=_refused('__ge__'),
        __add__=_refused('__add__'), __mul__=_refused('__mul__'), __rmul__=_refused('__rmul__'),
        __contains__=_refused('__contains__'), __iter__=_refused('__iter__'), __len__=_refused('__len__'),
        __getitem__=_refused('__getitem__'), count=_refused('count'), index=_refused('index'),
        __getnewargs__=_refused('__getnewargs__'),
    )
    # Element 0 is the revision, element 1 the digest; fields follow in FIELD_NAMES order.
    namespace['revision'] = property(lambda self: tuple.__getitem__(validated(self), 0))
    namespace['digest'] = property(lambda self: tuple.__getitem__(validated(self), 1))
    for index, name in enumerate(FIELD_NAMES, start=2):
        namespace[name] = property(lambda self, i=index: tuple.__getitem__(validated(self), i),
                                   doc=SPECS[name].summary)
    return namespace


ReplayRules = _SealedRecordType('ReplayRules', (tuple,), _rules_namespace(), _token=_TOKEN)


def _payload(revision: str) -> dict[str, Any]:
    return dict(schema='pokezero.replay_rules.v1', revision=revision,
                fields={name: SPECS[name].values[revision] for name in FIELD_NAMES})


def _spec_fingerprint():
    """sha256 over every attribute of every field specification, its sources and markers included."""
    def source(x):
        return [x.path, x.text, x.present]
    rows = []
    for spec in FIELDS:
        m = spec.markers
        rows.append([spec.name, spec.scope, list(spec.choices), [[r, v] for r, v in spec.values.items()],
                     [[r, [source(x) for x in xs]] for r, xs in spec.sources.items()],
                     [list(m.names), list(m.leaves), list(m.events), list(m.patterns), list(m.exclude)], spec.summary])
    return hashlib.sha256(json.dumps(rows, separators=(',', ':')).encode()).hexdigest()


def _verify(rules):
    """The record still agrees with its specification: every field and the digest, recomputed now."""
    revision = tuple.__getitem__(rules, 0)
    try:
        unchanged = _spec_fingerprint() == _SPEC_FINGERPRINT
    except Exception:
        unchanged = False
    if not unchanged:
        raise ReplayRuleError('the replay rule specification table changed after import')
    if (type(FIELDS) is not tuple or type(SPECS) is not MappingProxyType or tuple(SPECS) != FIELD_NAMES
            or any(SPECS[name] is not spec for name, spec in zip(FIELD_NAMES, FIELDS))):
        raise ReplayRuleError('the replay rule specification table changed')
    for index, spec in enumerate(FIELDS, start=2):
        values = spec.values
        if type(spec) is not FieldSpec or type(values) is not MappingProxyType or tuple(values) != DESCRIBED_REVISIONS:
            raise ReplayRuleError(f'the specification of {spec.name!r} changed')
        if values[revision] != tuple.__getitem__(rules, index) or type(values[revision]) is not str:
            raise ReplayRuleError(f'the specification of {spec.name!r} no longer matches its record')
    if _digest(revision) != tuple.__getitem__(rules, 1):
        raise ReplayRuleError('the replay rule specification no longer matches the record digest')
    return rules


def payload(rules) -> dict[str, Any]:
    """The canonical description of a record: what its digest covers, verified against the record."""
    rules = _verify(validated(rules))
    return _payload(tuple.__getitem__(rules, 0))


def _digest(revision: str) -> str:
    text = json.dumps(_payload(revision), sort_keys=True, separators=(',', ':'), ensure_ascii=True)
    return hashlib.sha256(text.encode('ascii')).hexdigest()


def _build(revision):
    values = (revision, _digest(revision)) + tuple(SPECS[name].values[revision] for name in FIELD_NAMES)
    return tuple.__new__(ReplayRules, values)


_RECORDS = MappingProxyType({revision: _build(revision) for revision in DESCRIBED_REVISIONS})


def validated(rules):
    """The record itself if it is exactly one of the registry's own records; otherwise refuse.

    Identity, not equality: a tuple, a subclass, a copy built with tuple.__new__, or a record whose
    revision is a str subclass is refused before any field is read.
    """
    if type(rules) is not ReplayRules:
        raise ReplayRuleError(f'replay rule record required, got {type(rules).__name__}')
    if tuple.__len__(rules) != 2 + len(FIELD_NAMES):
        raise ReplayRuleError('malformed replay rule record')
    revision = tuple.__getitem__(rules, 0)
    if type(revision) is not str or _RECORDS.get(revision) is not rules:
        raise ReplayRuleError('replay rule record is not the registry\'s own')
    return rules


def _exact_revision(revision) -> str:
    if type(revision) is not str or revision not in _RECORDS:
        raise ReplayRuleError(f'unregistered simulator revision {revision!r}; described: {DESCRIBED_REVISIONS}')
    return revision


def _record_by_revision(revision):
    """Rebuild path for pickling and copying: the interned record for an exact registered revision."""
    return _verify(_RECORDS[_exact_revision(revision)])


def described_rules(revision) -> 'ReplayRules':
    """The record that describes a revision, for specifications, witnesses and evidence.

    Not a binding: a tracker that replays a world uses world_rules, a device consumer engine_rules.
    """
    return _record_by_revision(revision)


def world_rules(contract) -> 'ReplayRules':
    """The rules of the world a wire stream was written in, read once from its authenticated contract.

    contract must be exactly the actor contract that admitted the stream. Its showdown_revision must
    be an exact str naming an admitted world.
    """
    from .live_protocol_actor import ActorContract
    if type(contract) is not ActorContract:
        raise ReplayRuleError('world rules are read only from an authenticated actor contract')
    revision = contract.showdown_revision
    if type(revision) is not str or revision not in ADMITTED_WORLD_REVISIONS:
        raise ReplayRuleError(f'world revision {revision!r} is not admitted; admitted: {ADMITTED_WORLD_REVISIONS}')
    return _verify(_RECORDS[revision])


def engine_rules() -> 'ReplayRules':
    """The rules of the engine's own battle. Takes no argument: the engine's revision is not a caller's choice."""
    return _verify(_RECORDS[ENGINE_REVISION])


def _check_bindings():
    if type(ENGINE_REVISION) is not str or ENGINE_REVISION not in _RECORDS:
        raise ImportError('the engine revision must be a described revision')
    if (type(ADMITTED_WORLD_REVISIONS) is not tuple or not ADMITTED_WORLD_REVISIONS
            or any(type(r) is not str or r not in _RECORDS for r in ADMITTED_WORLD_REVISIONS)
            or len(set(ADMITTED_WORLD_REVISIONS)) != len(ADMITTED_WORLD_REVISIONS)):
        raise ImportError('every admitted world revision must be a described revision')
    for revision, record in _RECORDS.items():
        if validated(record).digest != _digest(revision):
            raise ImportError('replay rule record digest mismatch')


_check_bindings()
_SPEC_FINGERPRINT = _spec_fingerprint()
