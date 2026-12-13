"""Hand-written state for the v6 contract's STATE blocks: a fact table and a reference projector (NumPy). Nothing reads
it: every block stays DECLARED_ONLY, and no encoder, collector, model or actor imports this module.

**What it does.** The v6 contract (pokezero.v6_contract) declares six STATE blocks. Their columns, order, tokens,
divisors and shapes are the contract's; this module does not redefine them. It adds one thing per column: the NAME of the
engine fact the column reads (``FACTS``). A projector takes a batch of named facts and writes, per block, a float32 tensor
``(B, 29, columns)``, as the contract's v6 observation carries it, plus a bad-row mask:

- a fact that is not given leaves its column at zero; with no facts at all every block is all zero;
- a value that is not finite, is negative, or exceeds the column's divisor marks its row bad (the value written is
  clipped into [0, 1], as the v4 device projector does);
- keys outside V6's fact names are ignored, as the v4 device projector ignores keys outside its own table, so the v4
  fact dictionaries can be passed unchanged and produce nothing here.

Fact scopes: ``field`` facts are per row ``[B]`` (observer-relative ``self_``/``opp_`` names) and write the field token
(or, for the tendency block, token 22); ``mon`` facts are ``[B, 12]`` in token order (own Pokemon then opponent Pokemon,
tokens 1-12) and are written only where ``active`` (``[B, 12]`` bool) is true; ``move`` facts are ``[B, 4]`` for the own
move tokens 13-16.

**Projectable today.** A block with an open field cannot be projected (its divisors are not fixed). Three of the six
STATE blocks are closed and projectable: ``state.hail.v1``, ``state.side_timers.v1`` and ``state.stockpile.v1``. The
other three (``state.delayed.v1``, ``state.restrict.v1``, ``state.locked.v1``) await their divisors, which are maximum
durations read from the simulator at the pin the owner chooses; ``python -m pokezero.v6_state_projector --durations
SHOWDOWN_ROOT`` prints what a checkout says. Giving a fact of an open block is refused.

The device projector (gpu_engine.v6_state_projector) uses the same table and must equal this one bitwise. Both write
the float32 nearest the exact quotient value / divisor; divisors are whole numbers 1..64.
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
SCOPE_SHAPES = MappingProxyType({FIELD: (), TENDENCY: (), MON: (12,), MOVE: (4,)})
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
OPEN_REFUSAL = 'a fact of a block whose divisors are still open cannot be projected'


class Column(NamedTuple):
    index: int        # column index inside the block
    fact: str         # the named engine fact
    scope: str        # field, tendency, mon or move
    divisor: float    # the contract's divisor


class BlockTable(NamedTuple):
    key: str
    width: int
    columns: tuple


def block_table(descriptor):
    """The fact table of one STATE block, from its contract descriptor. Refused for a block with an open field, a
    non-STATE block, or a descriptor whose columns or tokens are not the ones the fact names were written for."""
    if type(descriptor) is not v6.V6BlockDescriptor or descriptor.v6_kind != 'STATE':
        raise ValueError('a STATE block descriptor is required')
    if descriptor.v6_is_open:
        raise ValueError('a block with an open field has no fact table: ' + descriptor.v6_key)
    facts = FACTS.get(descriptor.v6_key)
    if facts is None or tuple(column for column, _, _ in facts) != descriptor.v6_columns:
        raise ValueError('the fact names do not match the declared columns of ' + descriptor.v6_key)
    allowed = set(descriptor.v6_tokens)
    if any(not set(SCOPE_TOKENS[scope]) & allowed for _, _, scope in facts):
        raise ValueError('a fact scope writes no declared token of ' + descriptor.v6_key)
    if descriptor.v6_shape != (v6.V6_TOKENS, len(facts)):
        raise ValueError('a STATE block is (29, columns): ' + descriptor.v6_key)
    if any(divisor != int(divisor) or not 1 <= divisor <= 64 for divisor in descriptor.v6_divisors):
        raise ValueError('projector divisors are whole numbers 1..64: ' + descriptor.v6_key)
    columns = tuple(Column(i, fact, scope, divisor)
                    for i, ((_, fact, scope), divisor) in enumerate(zip(facts, descriptor.v6_divisors)))
    return BlockTable(descriptor.v6_key, len(facts), columns)


def catalogue_tables(declaration=None):
    """The fact tables of every closed STATE block of a declaration (the V0 catalogue by default), in declaration order,
    and the fact names of its open STATE blocks."""
    declaration = v6.V6Declaration(v6.V0_CATALOGUE) if declaration is None else declaration
    if type(declaration) is not v6.V6Declaration:
        raise ValueError('a V6Declaration is required')
    tables, open_facts = [], set()
    for block in declaration.v6_blocks:
        if block.v6_kind != 'STATE':
            continue
        if block.v6_is_open:
            open_facts |= {fact for _, fact, _ in FACTS.get(block.v6_key, ())}
        else:
            tables.append(block_table(block))
    return tuple(tables), frozenset(open_facts)


def fact_names(tables):
    return frozenset(column.fact for table in tables for column in table.columns)


def project(facts, *, batch, tables=None, open_facts=None, active=None):
    """Reference projector. ``facts``: a mapping of fact name -> array; ``batch``: rows; ``active``: ``[B, 12]`` bool,
    required when a mon fact is given. Returns ``({block key: float32 (B, 29, width)}, bad [B] bool)``."""
    if tables is None:
        tables, default_open = catalogue_tables()
        open_facts = default_open if open_facts is None else open_facts
    open_facts = frozenset() if open_facts is None else open_facts
    if type(batch) is not int or batch <= 0:
        raise ValueError('a positive batch size is required')
    facts = {} if facts is None else facts
    given_open = sorted(set(facts) & set(open_facts))
    if given_open:
        raise ValueError(OPEN_REFUSAL + ': ' + ', '.join(given_open))
    bad = np.zeros(batch, bool)
    blocks = {}
    for table in tables:
        out = np.zeros((batch, v6.V6_TOKENS, table.width), np.float32)
        for column in table.columns:
            if column.fact not in facts:
                continue
            value = np.asarray(facts[column.fact]).astype(np.float32)
            if value.shape != (batch,) + SCOPE_SHAPES[column.scope]:
                raise ValueError('state fact shape: ' + column.fact)
            divisor = np.float32(column.divisor)
            row_bad = ~np.isfinite(value) | (value < 0) | (value > divisor)
            # The float32 nearest the exact quotient (a float64 quotient of a float32 by a small whole number is never
            # a float32 tie, so rounding it once more is exact); the device computes the same with the encoder's
            # exact quotient (gpu_engine.encoder_numeric.normalized), since XLA's own division is not correctly rounded.
            quotient = (np.nan_to_num(value, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float64)
                        / np.float64(column.divisor)).astype(np.float32)
            clean = np.clip(quotient, np.float32(0), np.float32(1)).astype(np.float32)
            if column.scope in (FIELD, TENDENCY):
                bad |= row_bad
                out[:, SCOPE_TOKENS[column.scope][0], column.index] = clean
            elif column.scope == MON:
                if active is None:
                    raise ValueError('an active mask [B, 12] is required with a mon fact')
                mask = np.asarray(active)
                if mask.shape != (batch, 12) or mask.dtype != np.bool_:
                    raise ValueError('active mask [B, 12] bool required')
                bad |= np.any(row_bad & mask, axis=-1)
                out[:, 1:13, column.index] = np.where(mask, clean, np.float32(0))
            else:
                bad |= np.any(row_bad, axis=-1)
                out[:, 13:17, column.index] = clean
        blocks[table.key] = out
    return blocks, bad


_DURATION_SCRIPT = r'''
const {Dex} = require(process.argv[1] + '/dist/sim');
const g = Dex.forGen(3);
const text = f => (typeof f === 'function') ? String(f) : null;
const out = {};
for (const id of JSON.parse(process.argv[2])) {
  const move = g.moves.get(id);
  const condition = (move && move.exists && move.condition) ? move.condition : g.conditions.get(id);
  out[id] = {exists: !!(condition && (condition.exists !== false)), duration: condition ? (condition.duration ?? null) : null,
             durationCallback: condition ? text(condition.durationCallback) : null,
             onStart: condition ? text(condition.onStart) : null, onRestart: condition ? text(condition.onRestart) : null};
}
const clay = g.items.get('lightclay');
out._lightclay = {gen: clay.gen, isNonstandard: clay.isNonstandard || null};
console.log(JSON.stringify(out));
'''
DURATION_IDS = ('reflect', 'lightscreen', 'safeguard', 'mist', 'stockpile', 'futuresight', 'doomdesire', 'futuremove',
                'taunt', 'disable', 'lockedmove', 'thrash', 'outrage', 'petaldance', 'uproar', 'rollout', 'furycutter',
                'bide')


def simulator_durations(showdown_root):
    """What the Gen 3 simulator at ``showdown_root`` declares for each duration a STATE block divides by: the fixed
    duration, and the source of any duration callback, start or restart handler (where a random or extended duration
    lives). A tool for filling the open divisors at the chosen pin; it changes nothing."""
    from .node_json import run_node_json
    return run_node_json(_DURATION_SCRIPT, str(showdown_root), json.dumps(DURATION_IDS),
                         what='Gen 3 condition durations')


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 2 or argv[0] != '--durations':
        print('usage: python -m pokezero.v6_state_projector --durations SHOWDOWN_ROOT', file=sys.stderr)
        return 2
    print(json.dumps(simulator_durations(argv[1]), indent=1, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
