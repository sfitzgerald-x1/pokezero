"""The live v6 catalogue: the V0 catalogue with every open field filled, plus the approved Substitute evidence block.

``v6_contract.V0_CATALOGUE`` stays exactly as it was declared, with its digest: it is the record of what V0 declared.
``LIVE_CATALOGUE`` is what a run declares its blocks from. It is derived here, block by block and in V0's order, so every
block V0 had already closed is the same descriptor, and every carrier column keeps its position except ``slot.v1``,
whose carrier it alone uses. One block is appended last: ``state.substitute_evidence.v1``.

Filling a field records a decision (a new digest); it admits nothing. Every descriptor is still ``DECLARED_ONLY``; the
admission of a declaration is ``pokezero.v6_admission``. The decisions recorded here:

- ``labels.appended.v1``: the class list is every canonical ``move:`` id of the frozen extension group 1 (the moves the
  plain label vocabulary cannot name), in its committed sorted order, the three typed Hidden Power ids it holds included;
- ``property.v1``: ``v6_property.COLUMNS``;
- ``slot.v1``: rank 64; buckets in v5's own belief-column order;
- ``rows.charge.v1``: the seven two-turn moves other than Solar Beam (extension group 3).
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from . import v6_contract as v6
from .v6_property import COLUMNS as PROPERTY_COLUMNS

GROUP1_PATH = Path(__file__).resolve().parent / 'data' / 'vocab_extension_group1.json'
V4_KEY = '01'   # the latch configuration the extension groups after group 1 are declared for
_MOVE = re.compile(r'move:([a-z0-9]+)')

CHARGE_MOVES = ('bounce', 'dig', 'dive', 'fly', 'razorwind', 'skullbash', 'skyattack')
SLOT_RANK = 64
SLOT_BUCKETS = (2, 6, 16)       # ability, item, move buckets, in the order of v5's 24 belief name columns
SUBSTITUTE_PARTS = 64           # Substitute HP is written in 64ths of its creator's starting Substitute HP


def appended_label_moves():
    """The canonical move ids of extension group 1, in committed order (display spellings, which hold a space, a hyphen
    or another character, are not canonical ids)."""
    strings = json.loads(GROUP1_PATH.read_text(encoding='ascii'))[V4_KEY]
    matches = (_MOVE.fullmatch(string) for string in strings)
    return tuple(match.group(1) for match in matches if match is not None)


LABEL_MOVES = appended_label_moves()

_FILLS = {
    'rows.universe.v1': lambda b: b._replace(v6_rules=b.v6_rules + (
        'group 3: the charge-turn volatile rows (rows.charge.v1), at extension offsets 891-897 on the v4 configuration',)),
    'labels.appended.v1': lambda b: b._replace(v6_columns=LABEL_MOVES, v6_open=(), v6_rules=b.v6_rules + (
        'one class per canonical move id of extension group 1, in its committed order; a typed Hidden Power id listed '
        'there is its own class, as the committed list has it',)),
    'property.v1': lambda b: b._replace(v6_columns=PROPERTY_COLUMNS, v6_open=()),
    'slot.v1': lambda b: b._replace(v6_rank=SLOT_RANK, v6_open=(), v6_rules=(
        'buckets follow the 24 belief name columns of the opponent Pokemon token: 2 ability, 6 item, 16 move',
        'a bucket holds the summed lane weight of the variants that name its ability, item or move: '
        'probability_now from the posterior lanes, probability_before_any_reveal from the prior lanes; an empty bucket '
        'or an unknown species holds 0',
        'the off-list factor is not applied',
        'token term: per channel, the probability-weighted sum of the buckets\' name embeddings through one rank-64 map')),
    'rows.charge.v1': lambda b: b._replace(v6_columns=CHARGE_MOVES, v6_open=(), v6_rules=b.v6_rules + (
        'the row of move m is volatile:m, in extension group 3 at offsets 891-897 on the v4 configuration, in column '
        'order',)),
}

SUBSTITUTE_EVIDENCE = v6.V6BlockDescriptor(
    v6_name='state.substitute_evidence', v6_version=1, v6_kind='STATE', v6_carrier='v6_state', v6_entry='TOKEN_TERM',
    v6_tokens=v6.OWN_POKEMON_TOKENS + v6.OPPONENT_POKEMON_TOKENS, v6_shape=(v6.V6_TOKENS, 2),
    v6_columns=('substitute_hp_upper', 'substitute_hp_lower'), v6_divisors=(float(SUBSTITUTE_PARTS),) * 2, v6_rank=0,
    v6_rules=('bounds on the HP left in the active Pokemon\'s Substitute, in 64ths of its creator\'s starting Substitute '
              'HP floor(max_hp/4); the upper bound rounds up and the lower bound rounds down; 0 and 0: no Substitute',
              'upper: max(1, start - sum of proven minimum damage) over the feasible creator classes; the minimum of a '
              'public damage event is exact for the fixed-damage moves, floor(level/2) for Psywave, 1 for another hit '
              'proven to do damage and 0 otherwise',
              'lower: max(1, start - sum of proven maximum damage); 1 HP once any event has no proven maximum',
              'one update per public damage event the Substitute survives, each strike of a multi-hit move separately; '
              'cleared when it breaks or its holder leaves or faints; Baton Pass keeps the evidence and its creator; a '
              'new Substitute starts afresh',
              'counted from public information only, never from a private roll or the remaining HP'),
    v6_engine_facts=('public Substitute start, damage, break and Baton Pass events with the move that hit',),
    v6_status='DECLARED_ONLY', v6_initial_weight=v6.INITIAL_WEIGHT, v6_open=())

LIVE_CATALOGUE = tuple(_FILLS[b.v6_key](b) if b.v6_key in _FILLS else b for b in v6.V0_CATALOGUE) + (SUBSTITUTE_EVIDENCE,)


def live_block(key):
    """A live catalogue descriptor by key."""
    for block in LIVE_CATALOGUE:
        if block.v6_key == key:
            return block
    raise ValueError('not in the live v6 catalogue: ' + repr(key))


def live_declaration(*keys):
    """A declaration of these live blocks, in the order given; every block, in catalogue order, when none is named."""
    return v6.V6Declaration(tuple(live_block(key) for key in keys) if keys else LIVE_CATALOGUE)


def catalogue_sha256():
    """The digest of the whole live catalogue over the current v5 base, computed here and now."""
    return live_declaration().v6_digest
