"""Hand-written state for the v6 contract's STATE blocks: a reference projector (NumPy). Every block stays DECLARED_ONLY.
Only v6 modules read it (the device projector, the assembler and the admission gate); no v5 path imports this module.

**Public entry points.** ``project(facts, active, batch=...)`` projects into the canonical catalogue's STATE blocks;
``project_declaration(declaration, facts, active, batch=...)`` takes a v6 ``V6Declaration`` instead (for example a copy
with filled divisors). Both return ``({block key: float32 (B, 29, width)} for each projectable block, bad [B] bool)``.
Everything else (columns, tokens, divisors, open flags) is derived INSIDE the call from the declaration, after the
contract revalidates it, cached privately by the declaration's identity digest, and never returned. ``projectable`` and
``open_facts`` report block keys and fact names; ``not_projectable_yet`` reports every declared block that no component
writes (the input of the admission gate, ``ADMISSION_CONDITION``); ``quotient_table`` returns a fresh read-only copy of
the table.

**Derivation.** The contract owns each STATE block's columns, order, tokens, divisors and shape; this module adds the NAME
of the engine fact each column reads (``FACTS``). Each scope (``SCOPES``) has three separate parts: its token placement
(the tokens it writes), its input shape per row (one value for one token, or one per token) and its mask rule (the slice
of the active mask that gates its writes, or none); every part is an exact int, checked by identity, and the registry
must hold exactly its five scopes, each with its own token set and mask. The union of a
block's scope tokens must EQUAL the descriptor's declared tokens, and writes go to each column's tokens. Divisors must be
whole numbers 1..64. A block with an open field (today the divisors of three blocks) is not projectable, and a fact of it
is refused. Derived indices and divisors are exact ``int``.

**Facts are integer counts**: turns remaining, a layer or chain count, a 0/1 flag. A fact is an int32 array (any other
dtype is refused as a type error): ``[B]`` for a field or tendency scope (observer-relative ``self_``/``opp_`` names),
``[B, 12]`` in token order for a Pokemon scope (own Pokemon, then opponent Pokemon; written only where ``active``
``[B, 12]`` bool is true), ``[B, 4]`` for the own move tokens. A count below 0 or above the divisor marks its row bad and
is written clipped into [0, divisor]. A fact that is not given leaves its column at zero; keys outside ``FACTS`` are
ignored.

**The quotient table.** The value written for count v with divisor d is the float32 nearest the exact rational v/d, ties
to even (no tie occurs: v/d is either exact in float32 or has a non-terminating binary expansion). The canonical data is
an immutable bytes constant built once from integers; each projector builds its own array from those bytes, with an
explicit dtype and shape, at the point of use, so reference and device (gpu_engine.v6_state_projector) are bitwise equal
with no division at run time.

**Boundary.** Revalidation happens when a projector is called from Python (or traced under ``jax.jit``), not on each
call of a compiled executable. Surgery on this module's private state (``object.__setattr__``, or rebinding module
attributes such as ``FACTS``, ``SCOPES``, ``WRITTEN_ELSEWHERE``, ``PENDING_FACTS`` or the private cache) is outside the
guarantee.

**Written elsewhere**: ``WRITTEN_ELSEWHERE`` names the component that writes each block that is not a STATE block. An
entry counts only for a closed block, so ``not_projectable_yet()`` of the V0 catalogue is its four blocks with an open
field, and it is empty for the live catalogue (``pokezero.v6_catalogue``), which fills them. A fact named in
``PENDING_FACTS`` (today ``opponent_disabled_move``) is refused whenever its block is declared, because these projectors
never write it; other unknown keys are ignored.

**Projectable**: all six V0 STATE blocks, and the live catalogue's Substitute evidence block. The divisors of ``state.delayed.v1``, ``state.restrict.v1`` and
``state.locked.v1`` were read at Showdown 24c80eef (see their rules). A declaration with an open STATE block still
refuses that block's facts. ``python -m pokezero.v6_state_projector --durations SHOWDOWN_ROOT`` is an INSPECTION aid
for such a reading, not a source of values: see docs/v6_contract.md.
"""
from __future__ import annotations

import json
import sys
from types import MappingProxyType
from typing import NamedTuple

import numpy as np

from . import v6_contract as v6

FIELD, TENDENCY, MON, MOVE, OPPONENT_MON = 'field', 'tendency', 'mon', 'move', 'opponent_mon'
ACTIVE_WIDTH = 12   # the active mask is [B, 12] bool: own Pokemon, then opponent Pokemon, in token order


class _ScopeFields(NamedTuple):
    tokens: tuple        # token placement: the observation tokens its values are written to, in order
    input_shape: tuple   # input shape per batch row: () is one value written to the single token; (n,) one per token
    mask: tuple | None   # masking: the (start, stop) slice of the active mask [B, 12] that gates the writes, or None


class Scope(_ScopeFields):
    """Where a fact of a scope is written and how it is read, as three separate parts. A private record of this module,
    never handed to older generic code, so a tuple is safe here; equality and hashing still check their operands first,
    so (False,) can never stand for (0,). The receiver is checked before anything else: one that is not an intact,
    exact Scope (an unbound call with another value, a subclass instance) is refused, never answered; an intact Scope
    is unequal to any other type of operand, and an operand that is a Scope is checked before it is compared. Its
    representation checks the record before formatting it, in the same way."""
    __slots__ = ()

    def __eq__(self, other):
        _checked_scope_record(self, 'compared')
        if type(other) is not Scope:
            return False
        _checked_scope_record(other, 'compared')
        return tuple.__eq__(self, other)

    def __ne__(self, other):
        return not Scope.__eq__(self, other)

    def __hash__(self):
        _checked_scope_record(self, 'hashed')
        return tuple.__hash__(self)

    def __repr__(self):
        _checked_scope_record(self, 'represented')
        return _ScopeFields.__repr__(self)


SCOPES = MappingProxyType({
    FIELD: Scope((v6.FIELD_TOKEN,), (), None),
    TENDENCY: Scope((v6.TENDENCY_TOKEN,), (), None),
    MON: Scope(v6.OWN_POKEMON_TOKENS + v6.OPPONENT_POKEMON_TOKENS, (ACTIVE_WIDTH,), (0, ACTIVE_WIDTH)),
    MOVE: Scope(v6.MOVE_TOKENS, (len(v6.MOVE_TOKENS),), None),
    OPPONENT_MON: Scope(v6.OPPONENT_POKEMON_TOKENS, (len(v6.OPPONENT_POKEMON_TOKENS),), (6, ACTIVE_WIDTH)),
})
# What each scope means, independently of SCOPES: the set of tokens it writes (in any order) and the active-mask slice
# that gates it. The registry must hold exactly these scopes, each with exactly this meaning.
_SCOPE_MEANING = {FIELD: (frozenset((v6.FIELD_TOKEN,)), None), TENDENCY: (frozenset((v6.TENDENCY_TOKEN,)), None),
                  MON: (frozenset(v6.OWN_POKEMON_TOKENS + v6.OPPONENT_POKEMON_TOKENS), (0, ACTIVE_WIDTH)),
                  MOVE: (frozenset(v6.MOVE_TOKENS), None),
                  OPPONENT_MON: (frozenset(v6.OPPONENT_POKEMON_TOKENS), (6, ACTIVE_WIDTH))}


EXACT_INT_REFUSAL = 'derived tokens and divisors are exact ints'


def _checked_scope_record(scope, name):
    """A scope record's own consistency, checked in order: an exact ``Scope`` of three fields; exact tuple parts; every
    token, input-shape entry and mask bound an exact ``int`` (by identity: a bool or an int subclass that compares equal
    is refused); unique token positions in 0..28; a scalar input () only for a single token, otherwise (n,) for n
    tokens; a mask that is None or an active-mask slice exactly as wide as the input."""
    if type(scope) is not Scope or tuple.__len__(scope) != 3:
        raise ValueError('a scope is an exact Scope of three fields: ' + name)
    tokens, shape, mask = tuple.__getitem__(scope, 0), tuple.__getitem__(scope, 1), tuple.__getitem__(scope, 2)
    if type(tokens) is not tuple or type(shape) is not tuple or not (mask is None or type(mask) is tuple):
        raise ValueError('scope parts are exact tuples: ' + name)
    if any(type(n) is not int for n in tokens + shape + (() if mask is None else mask)):
        raise ValueError(f'{EXACT_INT_REFUSAL}: the scope {name}')
    if not tokens or len(set(tokens)) != len(tokens) or not all(0 <= t < v6.V6_TOKENS for t in tokens):
        raise ValueError('scope tokens are unique positions in 0..28: ' + name)
    if not (shape == () and len(tokens) == 1 or shape == (len(tokens),)):
        raise ValueError('a scope reads one value per row for exactly one token, or one per token: ' + name)
    if mask is not None and (len(mask) != 2 or not 0 <= mask[0] < mask[1] <= ACTIVE_WIDTH
                             or shape != (mask[1] - mask[0],)):
        raise ValueError('a scope mask is a slice of the active mask as wide as its input: ' + name)
    return scope


def _checked_scope(name, scope):
    """A registry entry: a consistent record (``_checked_scope_record``) whose token set and mask are exactly the
    scope's meaning (``_SCOPE_MEANING``), so one scope can never stand in for another."""
    tokens, _, mask = _checked_scope_record(scope, name)
    if (frozenset(tokens), mask) != _SCOPE_MEANING[name]:
        raise ValueError('a scope writes exactly its own tokens with its own mask: ' + name)
    return scope


def _checked_scopes():
    """The scope registry, checked whole before any derivation: an exact mapping proxy holding exactly the scopes
    this module defines (none missing, none extra, every name an exact str), each a checked scope with its own
    meaning, so a mistake in a scope that no declared block uses yet is caught too."""
    if type(SCOPES) is not MappingProxyType:
        raise ValueError('SCOPES is an exact mapping proxy')
    names = list(SCOPES)
    if any(type(name) is not str for name in names) or set(names) != set(_SCOPE_MEANING):
        missing = sorted(set(_SCOPE_MEANING) - set(n for n in names if type(n) is str))
        extra = sorted(repr(n) for n in names if n not in _SCOPE_MEANING)
        raise ValueError(f'the scope registry must hold exactly {sorted(_SCOPE_MEANING)}: missing {missing}, '
                         f'extra {extra}')
    for name in names:
        _checked_scope(name, SCOPES[name])
    return SCOPES


# Block key -> ((contract column, fact name, scope), ...) in the contract's column order. A new block appends an entry.
FACTS = MappingProxyType({
    'state.hail.v1': (('hail_set_this_game_by_opponent', 'opp_set_hail', TENDENCY),),
    'state.side_timers.v1': (('own_reflect_turns', 'self_reflect_turns', FIELD),
                             ('own_light_screen_turns', 'self_light_screen_turns', FIELD),
                             ('own_safeguard_turns', 'self_safeguard_turns', FIELD),
                             ('own_mist_turns', 'self_mist_turns', FIELD),
                             ('opponent_reflect_turns', 'opp_reflect_turns', FIELD),
                             ('opponent_light_screen_turns', 'opp_light_screen_turns', FIELD),
                             ('opponent_safeguard_turns', 'opp_safeguard_turns', FIELD),
                             ('opponent_mist_turns', 'opp_mist_turns', FIELD)),
    'state.delayed.v1': (('own_side_turns_until_delayed_attack', 'self_delayed_attack_turns', FIELD),
                         ('opponent_side_turns_until_delayed_attack', 'opp_delayed_attack_turns', FIELD)),
    'state.restrict.v1': (('taunt_turns', 'taunt_turns', MON), ('disable_turns', 'disable_turns', MON),
                          ('own_move_disabled', 'move_disabled', MOVE)),
    'state.locked.v1': (('locked_move_turns', 'locked_move_turns', MON), ('chain_count', 'chain_count', MON)),
    'state.stockpile.v1': (('stockpile_count', 'stockpile_count', MON),),
    'state.substitute_evidence.v1': (('substitute_hp_upper', 'substitute_hp_upper', MON),   # the live catalogue's block
                                     ('substitute_hp_lower', 'substitute_hp_lower', MON)),
})
STATE_BLOCKS = tuple(FACTS)
# Declared blocks written by a component other than these projectors -> that component. Explicit, never inferred. A test
# resolves every name. An entry counts only for a CLOSED block: a block with an open field is written by nothing.
WRITTEN_ELSEWHERE = MappingProxyType({
    'rows.universe.v1': 'pokezero.v6_rows.row_index',
    'rows.unknown.v1': 'pokezero.v6_rows.unknown_row_map',
    'labels.appended.v1': 'pokezero.v6_labels.opponent_targets',
    'property.v1': 'pokezero.v6_property.property_table',
    'slot.v1': 'pokezero.v6_slot.slot_weights',
    'rows.charge.v1': 'pokezero.v6_rows.row_index',
    'bag.overflow.v1': 'pokezero.v6_bags.overflow_rows',
    'bag.disabled_move.v1': 'pokezero.v6_bags.disabled_rows',
})
# Fact names of declared blocks these projectors do not write. A projector handed one refuses it, so it is never dropped
# silently: PENDING_REFUSAL while no component writes the block, ELSEWHERE_REFUSAL when another component does.
PENDING_FACTS = MappingProxyType({'bag.disabled_move.v1': ('opponent_disabled_move',)})
PENDING_REFUSAL = 'declared but not projectable yet'
ELSEWHERE_REFUSAL = 'written by another component, not by the STATE projectors'
# Activation condition D (docs/v6_contract.md): the admission gate's input is not_projectable_yet(declaration).
ADMISSION_CONDITION = ('no v6 declaration may be admitted for training or serving while '
                       'v6_state_projector.not_projectable_yet(declaration) is non-empty')
MAX_DIVISOR = 64
OPEN_REFUSAL = 'a fact of a block whose divisors are still open cannot be projected'
INTEGER_REFUSAL = 'a state fact is an int32 count'


def _nearest_float32(v, d):
    """The float32 nearest v/d (0 <= v <= d <= 64), ties to even, from integers only."""
    if v == 0:
        return 0.0
    k = 23
    while (v << k) < (d << 23):   # scale so that the quotient has 24 significant bits: 2**23 <= q < 2**24
        k += 1
    q, r = divmod(v << k, d)
    if 2 * r > d or (2 * r == d and q & 1):
        q += 1
    return q * 2.0 ** -k   # exact: q <= 2**24 and k <= 30


def _quotient_bytes():
    table = np.zeros((MAX_DIVISOR + 1, MAX_DIVISOR + 1), np.float32)
    for d in range(1, MAX_DIVISOR + 1):
        for v in range(d + 1):
            table[d, v] = _nearest_float32(v, d)
    return table.astype('<f4').tobytes()


_QUOTIENTS = _quotient_bytes()   # the canonical table: immutable bytes, little-endian float32, shape (65, 65)
TABLE_SHAPE = (MAX_DIVISOR + 1, MAX_DIVISOR + 1)


def table_view():
    """A fresh read-only float32 (65, 65) array over the canonical bytes, built with an explicit dtype and shape. The
    projectors call this at the point of use; nothing they index is shared with a caller."""
    return np.frombuffer(_QUOTIENTS, dtype='<f4').reshape(TABLE_SHAPE)


def quotient_table():
    """A fresh read-only copy of the quotient table, for inspection."""
    return table_view()


class _Column(NamedTuple):
    index: int
    fact: str
    scope: str
    tokens: tuple
    input_shape: tuple
    mask: tuple | None
    divisor: int | None


class _Block(NamedTuple):
    key: str
    width: int
    open: bool
    columns: tuple


def _derive_block(descriptor):
    name = descriptor.v6_key
    facts = FACTS.get(name)
    if facts is None:
        raise ValueError('no fact names for the STATE block ' + name)
    if descriptor.v6_columns is None or tuple(column for column, _, _ in facts) != descriptor.v6_columns:
        raise ValueError('the fact names do not match the declared columns of ' + name)
    if descriptor.v6_shape != (v6.V6_TOKENS, len(facts)):
        raise ValueError('a STATE block is (29, columns): ' + name)
    unknown = sorted({scope for _, _, scope in facts} - set(SCOPES))
    if unknown:
        raise ValueError(f'{name} reads facts of scopes the registry does not hold: {unknown}')
    scopes = {scope: SCOPES[scope] for _, _, scope in facts}   # the registry was checked whole by _plan just before
    union = sorted({token for scope in scopes.values() for token in scope.tokens})
    if tuple(union) != descriptor.v6_tokens:
        raise ValueError(f'the fact scopes write tokens {union} but {name} declares {list(descriptor.v6_tokens)}')
    is_open = descriptor.v6_is_open
    if is_open:
        divisors = (None,) * len(facts)
    else:
        if any(d != int(d) or not 1 <= d <= MAX_DIVISOR for d in descriptor.v6_divisors):
            raise ValueError(f'projector divisors are whole numbers 1..{MAX_DIVISOR}: ' + name)
        divisors = tuple(int(d) for d in descriptor.v6_divisors)
    columns = []
    for index, ((_, fact, scope), divisor) in enumerate(zip(facts, divisors)):
        tokens, input_shape, mask = scopes[scope]
        if not (divisor is None or type(divisor) is int):
            raise ValueError(f'{EXACT_INT_REFUSAL}: ' + name)
        columns.append(_Column(index, fact, scope, tokens, input_shape, mask, divisor))
    return _Block(name, len(facts), bool(is_open), tuple(columns))


_CATALOGUE = v6.V6Declaration(v6.V0_CATALOGUE)
_PLANS = {}   # private: declaration digest -> derived blocks


def _plan(declaration):
    """The derived STATE blocks of a declaration, after the contract revalidates it; cached by its identity digest."""
    if type(declaration) is not v6.V6Declaration:
        raise ValueError('a V6Declaration is required')
    v6.v6_contract_descriptor(declaration)   # revalidates the declaration (a named identity boundary of the contract)
    digest = declaration.v6_digest
    plan = _PLANS.get(digest)
    if plan is None:
        _checked_scopes()
        plan = tuple(_derive_block(block) for block in declaration.v6_blocks if block.v6_kind == 'STATE')
        _PLANS[digest] = plan
    return plan


def projectable(declaration=None):
    """The keys of the declaration's projectable STATE blocks (the catalogue's by default), in order."""
    return tuple(b.key for b in _plan(_CATALOGUE if declaration is None else declaration) if not b.open)


def open_facts(declaration=None):
    """The fact names of the declaration's open STATE blocks (the catalogue's by default)."""
    return frozenset(c.fact for b in _plan(_CATALOGUE if declaration is None else declaration) if b.open
                     for c in b.columns)


def _checked_table(table, what, *, names):
    """A registry table: an exact mapping proxy from exact non-empty block keys to an exact non-empty str (``names``
    false: the component that writes the block) or to a non-empty exact tuple of exact non-empty str (``names`` true:
    fact names; a bare string is refused, so it is never read character by character)."""
    if type(table) is not MappingProxyType:
        raise ValueError(what + ' is an exact mapping proxy')
    for key, value in table.items():
        if type(key) is not str or not key:
            raise ValueError(what + ' maps exact non-empty block keys')
        if names:
            if type(value) is not tuple or not value or any(type(v) is not str or not v for v in value):
                raise ValueError(what + ' maps block keys to a non-empty tuple of exact non-empty strings')
        elif type(value) is not str or not value:
            raise ValueError(what + ' maps block keys to an exact non-empty string')
    return table


def not_projectable_yet(declaration=None):
    """Every block of the declaration (the catalogue's by default) that no component writes, in declaration order:
    its blocks, minus ``projectable(declaration)``, minus the CLOSED blocks ``WRITTEN_ELSEWHERE`` names. Computed, never
    listed by hand; the input of the admission gate (``ADMISSION_CONDITION``)."""
    declaration = _CATALOGUE if declaration is None else declaration
    projected = set(projectable(declaration))   # revalidates the declaration
    elsewhere = _checked_table(WRITTEN_ELSEWHERE, 'WRITTEN_ELSEWHERE', names=False)
    return tuple(b.v6_key for b in declaration.v6_blocks
                 if b.v6_key not in projected and (b.v6_is_open or b.v6_key not in elsewhere))


def refuse_pending(declaration, facts):
    """Refuse any fact of a declared block these projectors do not write: one no component writes yet, and one another
    component writes (it goes to that component, not here)."""
    pending = _checked_table(PENDING_FACTS, 'PENDING_FACTS', names=True)
    unwritten = set(not_projectable_yet(declaration))
    declared = set(declaration.v6_keys)
    for refusal, keys in ((PENDING_REFUSAL, declared & unwritten), (ELSEWHERE_REFUSAL, declared - unwritten)):
        given = sorted({fact for key in keys for fact in pending.get(key, ())} & set(facts))
        if given:
            raise ValueError(refusal + ': ' + ', '.join(given))


def check_batch(batch):
    if type(batch) is not int or batch <= 0:
        raise ValueError('a positive batch size is required')
    return batch


def refuse_open(plan, facts):
    given = sorted({c.fact for b in plan if b.open for c in b.columns} & set(facts))
    if given:
        raise ValueError(OPEN_REFUSAL + ': ' + ', '.join(given))


def require_int32(value, fact):
    dtype = getattr(value, 'dtype', None)
    if dtype is None or np.dtype(dtype) != np.int32:
        raise TypeError(f'{INTEGER_REFUSAL}: {fact} has dtype {dtype}')


def fact_shape(column, batch):
    return (batch,) + column.input_shape


def active_slice(active, column, batch, xp):
    """The part of the active mask [B, 12] bool that gates a column's writes (``xp`` is NumPy or jax.numpy)."""
    if active is None:
        raise ValueError('an active mask [B, 12] is required with a mon fact')
    mask = xp.asarray(active)
    if mask.shape != (batch, ACTIVE_WIDTH) or mask.dtype != xp.bool_:
        raise ValueError('active mask [B, 12] bool required')
    start, stop = column.mask
    return mask[:, start:stop]


def project(facts, active=None, *, batch):
    """Reference projector over the canonical catalogue."""
    return project_declaration(_CATALOGUE, facts, active, batch=batch)


def project_declaration(declaration, facts, active=None, *, batch):
    """Reference projector over a v6 declaration's STATE blocks."""
    plan = _plan(declaration)
    check_batch(batch)
    facts = {} if facts is None else facts
    refuse_open(plan, facts)
    refuse_pending(declaration, facts)
    table = table_view()
    bad = np.zeros(batch, bool)
    blocks = {}
    for block in plan:
        if block.open:
            continue
        out = np.zeros((batch, v6.V6_TOKENS, block.width), np.float32)
        for column in block.columns:
            if column.fact not in facts:
                continue
            value = facts[column.fact]
            require_int32(value, column.fact)
            value = np.asarray(value)
            if value.shape != fact_shape(column, batch):
                raise ValueError('state fact shape: ' + column.fact)
            row_bad = (value < 0) | (value > column.divisor)
            clean = table[column.divisor, np.clip(value, 0, column.divisor)]
            if column.mask is not None:
                mask = active_slice(active, column, batch, np)
                row_bad = row_bad & mask
                clean = np.where(mask, clean, np.float32(0))
            if column.input_shape == ():
                clean = clean[:, None]
            else:
                row_bad = np.any(row_bad, axis=-1)
            bad |= row_bad
            out[:, list(column.tokens), column.index] = clean
        blocks[block.key] = out
    return blocks, bad


_DURATION_SCRIPT = r'''
const {Dex} = require(process.argv[1] + '/dist/sim');
const g = Dex.forGen(3);
const WORDS = /\b(duration|trueDuration|counter|layers|time|stage|random)\b/;
const handlers = (prefix, effect, into) => {
  if (!effect) return;
  for (const key of Object.keys(effect).sort()) {
    if (typeof effect[key] === 'function') into[prefix + key] = String(effect[key]);
  }
};
const out = {};
for (const id of JSON.parse(process.argv[2])) {
  const move = g.moves.get(id);
  const isMove = !!(move && move.exists);
  const condition = (isMove && move.condition) ? move.condition : g.conditions.get(id);
  const hasCondition = !!(condition && condition.exists !== false && (isMove ? !!move.condition : true));
  const all = {};
  if (isMove) {
    handlers('move.', move, all);
    if (move.self) handlers('move.self.', move.self, all);
    if (move.condition) handlers('move.condition.', move.condition, all);
  }
  if (!isMove && hasCondition) handlers('condition.', condition, all);
  out[id] = {move: isMove, condition: hasCondition,
             static_duration: hasCondition ? (condition.duration ?? null) : null,
             handlers: all,
             duration_handlers: Object.keys(all).filter(name => /duration/i.test(name) || WORDS.test(all[name]))};
}
const clay = g.items.get('lightclay');
out._lightclay = {gen: clay.gen, isNonstandard: clay.isNonstandard || null};
console.log(JSON.stringify(out));
'''
DURATION_IDS = ('reflect', 'lightscreen', 'safeguard', 'mist', 'stockpile', 'futuresight', 'doomdesire', 'futuremove',
                'taunt', 'disable', 'lockedmove', 'thrash', 'outrage', 'petaldance', 'uproar', 'rollout', 'furycutter',
                'bide')
DURATION_NOT_COVERED = (
    'Handlers of other effects that change these counters (items, abilities, other moves, side and field conditions '
    'other than the listed ids) and the battle engine itself (sim/battle.ts, sim/battle-actions.ts, residual order and '
    'the request/observation phase) are not printed. A person reads them at the chosen pin.')


def simulator_durations(showdown_root):
    """INSPECTION aid for filling the open divisors: for each listed Gen 3 move or condition, its static ``duration``
    and the source of EVERY function handler on the move, ``move.self``, the move's condition, or the condition
    (``duration_handlers`` names the duration callbacks and every handler that mentions a duration, counter, layers,
    time, stage or randomness). It does not compute a maximum and changes nothing; ``DURATION_NOT_COVERED`` says what
    it does not print."""
    from .node_json import run_node_json
    out = run_node_json(_DURATION_SCRIPT, str(showdown_root), json.dumps(DURATION_IDS),
                        what='Gen 3 condition durations and handlers')
    out['_not_covered'] = DURATION_NOT_COVERED
    return out


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 2 or argv[0] != '--durations':
        print('usage: python -m pokezero.v6_state_projector --durations SHOWDOWN_ROOT', file=sys.stderr)
        return 2
    print(json.dumps(simulator_durations(argv[1]), indent=1, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
