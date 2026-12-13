"""Hand-written state for the v6 contract's STATE blocks: a projection specification and a reference projector (NumPy).
Nothing reads it: every block stays DECLARED_ONLY, and no encoder, collector, model or actor imports this module.

**The specification.** The v6 contract (pokezero.v6_contract) declares six STATE blocks; their columns, order, tokens,
divisors and shapes are the contract's. This module adds one thing per column: the NAME of the engine fact the column
reads (``FACTS``). ``projection_spec(declaration)`` is the one constructor of a ``ProjectionSpec``, the only thing either
projector accepts. It validates every STATE block of the declaration and carries, per block:

- the descriptor's columns in order, each with its fact name and scope;
- the complete token assignment: each scope writes a fixed token list (``SCOPE_TOKENS``), and the union of the block's
  scope tokens must EQUAL the descriptor's declared tokens (partial, missing or extra tokens are refused); every write
  goes to the column's carried tokens;
- each column's divisor, a whole number 1..64, and the shared quotient table;
- whether the block is open (a field still to be filled; today the divisors of three blocks). A fact of an open block is
  refused by the specification itself.

A specification is immutable and sealed: its constructor is private, and at every projection it is re-derived from its
declaration and must be equal, so a hand-built or altered one is refused.

**Facts are integer counts.** Every STATE column holds a count: turns remaining, a layer or chain count, a 0/1 flag. A
fact is an int32 array (any other dtype is refused as a type error): ``[B]`` for a field or tendency scope (observer-
relative ``self_``/``opp_`` names), ``[B, 12]`` in token order for a Pokemon scope (own Pokemon, then opponent Pokemon;
written only where ``active`` ``[B, 12]`` bool is true), ``[B, 4]`` for the own move tokens. A count below 0 or above the
divisor marks its row bad and is written clipped into [0, divisor]. A fact that is not given leaves its column at zero;
keys outside ``FACTS`` are ignored (so the v4 device fact dictionaries produce nothing here).

**The quotient table.** The value written for count v with divisor d is ``QUOTIENT_TABLE[d, v]``: the float32 nearest the
exact rational v/d, ties to even (no tie occurs: v/d is either exact in float32, when d's odd part divides v, or has a
non-terminating binary expansion). It is built once from integers, is read-only, and both the reference and the device
projector (gpu_engine.v6_state_projector) index it, so they are bitwise equal by construction, with no division at run
time.

**Projectable today**: ``state.hail.v1``, ``state.side_timers.v1`` and ``state.stockpile.v1``. ``state.delayed.v1``,
``state.restrict.v1`` and ``state.locked.v1`` await their divisors, which must be read from the simulator at the pin
the owner chooses. ``python -m pokezero.v6_state_projector --durations SHOWDOWN_ROOT`` is an INSPECTION aid for that
reading, not a source of values: see docs/v6_contract.md.
"""
from __future__ import annotations

import json
import sys
from types import MappingProxyType
from typing import NamedTuple

import numpy as np

from . import v6_contract as v6

FIELD, TENDENCY, MON, MOVE = 'field', 'tendency', 'mon', 'move'
SCOPE_TOKENS = MappingProxyType({FIELD: (v6.FIELD_TOKEN,), TENDENCY: (v6.TENDENCY_TOKEN,),
                                 MON: v6.OWN_POKEMON_TOKENS + v6.OPPONENT_POKEMON_TOKENS, MOVE: v6.MOVE_TOKENS})
_ROW_SCOPES = (FIELD, TENDENCY)   # one value per row, written to the scope's single token
_SIDES = (('own', 'self'), ('opponent', 'opp'))
# Block key -> ((contract column, fact name, scope), ...) in the contract's column order.
FACTS = MappingProxyType({
    'state.hail.v1': (('hail_set_this_game_by_opponent', 'opp_set_hail', TENDENCY),),
    'state.side_timers.v1': tuple((f'{side}_{name}_turns', f'{prefix}_{name}_turns', FIELD)
                                  for side, prefix in _SIDES
                                  for name in ('reflect', 'light_screen', 'safeguard', 'mist')),
    'state.delayed.v1': (('own_side_turns_until_delayed_attack', 'self_delayed_attack_turns', FIELD),
                         ('opponent_side_turns_until_delayed_attack', 'opp_delayed_attack_turns', FIELD)),
    'state.restrict.v1': (('taunt_turns', 'taunt_turns', MON), ('disable_turns', 'disable_turns', MON),
                          ('own_move_disabled', 'move_disabled', MOVE)),
    'state.locked.v1': (('locked_move_turns', 'locked_move_turns', MON), ('chain_count', 'chain_count', MON)),
    'state.stockpile.v1': (('stockpile_count', 'stockpile_count', MON),),
})
STATE_BLOCKS = tuple(FACTS)
MAX_DIVISOR = 64
OPEN_REFUSAL = 'a fact of a block whose divisors are still open cannot be projected'
INTEGER_REFUSAL = 'a state fact is an int32 count'
SPEC_REFUSAL = 'a projection specification built by projection_spec is required'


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


def _quotient_table():
    table = np.zeros((MAX_DIVISOR + 1, MAX_DIVISOR + 1), np.float32)
    for d in range(1, MAX_DIVISOR + 1):
        for v in range(d + 1):
            table[d, v] = _nearest_float32(v, d)
    # Read-only, over an immutable buffer: it cannot be made writable again.
    return np.frombuffer(table.tobytes(), np.float32).reshape(table.shape)


QUOTIENT_TABLE = _quotient_table()


class Column(NamedTuple):
    index: int              # column index inside the block
    fact: str               # the named engine fact
    scope: str              # field, tendency, mon or move
    tokens: tuple           # the tokens this column writes, in fact order
    divisor: int | None     # whole number 1..64; None while the block's divisors are open


class Block(NamedTuple):
    key: str
    width: int
    open: bool
    columns: tuple


def _block(descriptor):
    key = descriptor.v6_key
    facts = FACTS.get(key)
    if facts is None:
        raise ValueError('no fact names for the STATE block ' + key)
    if descriptor.v6_columns is None or tuple(column for column, _, _ in facts) != descriptor.v6_columns:
        raise ValueError('the fact names do not match the declared columns of ' + key)
    if descriptor.v6_shape != (v6.V6_TOKENS, len(facts)):
        raise ValueError('a STATE block is (29, columns): ' + key)
    union = sorted({token for _, _, scope in facts for token in SCOPE_TOKENS[scope]})
    if tuple(union) != descriptor.v6_tokens:
        raise ValueError(f'the fact scopes write tokens {union} but {key} declares {list(descriptor.v6_tokens)}')
    is_open = descriptor.v6_is_open
    if is_open:
        divisors = (None,) * len(facts)
    else:
        if any(d != int(d) or not 1 <= d <= MAX_DIVISOR for d in descriptor.v6_divisors):
            raise ValueError(f'projector divisors are whole numbers 1..{MAX_DIVISOR}: ' + key)
        divisors = tuple(int(d) for d in descriptor.v6_divisors)
    columns = tuple(Column(i, fact, scope, tuple(SCOPE_TOKENS[scope]), divisor)
                    for i, ((_, fact, scope), divisor) in enumerate(zip(facts, divisors)))
    return Block(key, len(facts), is_open, columns)


def _blocks(declaration):
    if type(declaration) is not v6.V6Declaration:
        raise ValueError('a V6Declaration is required')
    v6.v6_contract_descriptor(declaration)   # revalidates the declaration (a named identity boundary of the contract)
    return tuple(_block(block) for block in declaration.v6_blocks if block.v6_kind == 'STATE')


_SEAL = object()


class ProjectionSpec:
    """The validated projection of a declaration's STATE blocks. Build it with ``projection_spec``."""
    __slots__ = ('declaration', 'blocks', 'quotient_table', '_seal')

    def __init__(self, declaration, blocks, *, seal=None):
        if seal is not _SEAL:
            raise ValueError(SPEC_REFUSAL)
        for name, value in (('declaration', declaration), ('blocks', blocks), ('quotient_table', QUOTIENT_TABLE),
                            ('_seal', seal)):
            object.__setattr__(self, name, value)

    def __setattr__(self, name, value):
        raise AttributeError('a projection specification is immutable')

    def __delattr__(self, name):
        raise AttributeError('a projection specification is immutable')

    def __reduce__(self):
        raise TypeError('a projection specification is rebuilt from its declaration, not copied')

    @property
    def open_facts(self):
        return frozenset(column.fact for block in self.blocks if block.open for column in block.columns)

    @property
    def projectable(self):
        return tuple(block.key for block in self.blocks if not block.open)


def projection_spec(declaration=None):
    """The projection specification of a declaration's STATE blocks (the V0 catalogue by default)."""
    declaration = v6.V6Declaration(v6.V0_CATALOGUE) if declaration is None else declaration
    return ProjectionSpec(declaration, _blocks(declaration), seal=_SEAL)


def checked_spec(spec):
    """``spec`` if it is a specification ``projection_spec`` built and still equal to its re-derivation; refused
    otherwise. Both projectors call this first."""
    try:
        sealed = type(spec) is ProjectionSpec and object.__getattribute__(spec, '_seal') is _SEAL
        current = sealed and object.__getattribute__(spec, 'quotient_table') is QUOTIENT_TABLE
        current = current and object.__getattribute__(spec, 'blocks') == _blocks(spec.declaration)
    except (AttributeError, ValueError):
        current = False
    if not current:
        raise ValueError(SPEC_REFUSAL)
    return spec


def check_batch(batch):
    if type(batch) is not int or batch <= 0:
        raise ValueError('a positive batch size is required')
    return batch


def refuse_open(spec, facts):
    given = sorted(set(facts) & spec.open_facts)
    if given:
        raise ValueError(OPEN_REFUSAL + ': ' + ', '.join(given))


def require_int32(value, fact):
    dtype = getattr(value, 'dtype', None)
    if dtype is None or np.dtype(dtype) != np.int32:
        raise TypeError(f'{INTEGER_REFUSAL}: {fact} has dtype {dtype}')


def fact_shape(column, batch):
    return (batch,) if column.scope in _ROW_SCOPES else (batch, len(column.tokens))


def project(spec, facts, active=None, *, batch):
    """Reference projector: ``({block key: float32 (B, 29, width)} for each projectable block, bad [B] bool)``."""
    spec = checked_spec(spec)
    check_batch(batch)
    facts = {} if facts is None else facts
    refuse_open(spec, facts)
    bad = np.zeros(batch, bool)
    blocks = {}
    for block in spec.blocks:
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
            clean = spec.quotient_table[column.divisor, np.clip(value, 0, column.divisor)]
            if column.scope == MON:
                if active is None:
                    raise ValueError('an active mask [B, 12] is required with a mon fact')
                mask = np.asarray(active)
                if mask.shape != (batch, len(column.tokens)) or mask.dtype != np.bool_:
                    raise ValueError('active mask [B, 12] bool required')
                row_bad = row_bad & mask
                clean = np.where(mask, clean, np.float32(0))
            if column.scope in _ROW_SCOPES:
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
