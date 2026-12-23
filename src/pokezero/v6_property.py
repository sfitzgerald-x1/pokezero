"""The table of ``property.v1``: one row of fixed numbers per vocabulary row that names a move, an ability or an item.

Move numbers come from the committed Gen 3 move census (``data/gen3_move_mechanics.json``). There is no committed numeric
census of abilities or items, so their rows hold only the flag that says which kind of name they are; they carry no
mechanics. An unknown row (``#unknown``) names nothing and stays zero, as does every other row.

The token term is the sum of a token's name-column rows times one matrix; it is built by the v6 models. Every value is a
quotient with a fixed divisor, so the table is a pure function of the vocabulary's strings and the census file.
"""
from __future__ import annotations

import hashlib
import json
from functools import lru_cache
from pathlib import Path

import numpy as np

CENSUS_PATH = Path(__file__).resolve().parent / 'data' / 'gen3_move_mechanics.json'
TYPES = ('Normal', 'Fire', 'Water', 'Electric', 'Grass', 'Ice', 'Fighting', 'Poison', 'Ground', 'Flying', 'Psychic',
         'Bug', 'Rock', 'Ghost', 'Dragon', 'Dark', 'Steel')
NUMBERS = ('move_base_power', 'move_accuracy', 'move_never_misses', 'move_pp', 'move_priority', 'move_high_critical',
           'move_contact', 'move_sound', 'move_charge', 'move_recharge', 'move_drains', 'move_recoil', 'move_multihit',
           'move_selfdestruct', 'move_secondary_chance', 'move_status_category')
COLUMNS = ('is_move', 'is_ability', 'is_item') + NUMBERS + tuple('move_type_' + name.lower() for name in TYPES)
# The name families whose suffix names one move, ability or item, and the flag column of each.
FAMILIES = {'move:': 0, 'belief:possible_move:': 0, 'ability:': 1, 'belief:possible_ability:': 1,
            'belief:possible_item:': 2}
UNKNOWN_MARKER = '#unknown'
NOT_A_MOVE = frozenset(('recharge',))   # the forced recharge turn: a request option, with no census entry


@lru_cache(maxsize=1)
def _census():
    moves = json.loads(CENSUS_PATH.read_text(encoding='utf-8'))['moves']
    return {name: entry['census'] for name, entry in moves.items()}


def _identifier(value):
    return ''.join(character for character in value.lower() if character.isalnum())


def _present(census, *names):
    """1.0 when the census holds any of these keys, or a key inside one of them, with a value that is not empty."""
    for key, value in census.items():
        if any(key == name or key.startswith((name + '[', name + '.')) for name in names) and value not in (None, False, 0):
            return 1.0
    return 0.0


def move_numbers(move):
    """The ``NUMBERS`` and type columns of one canonical move id, as Python floats; an unknown id is refused."""
    census = _census().get(move)
    if census is None:
        raise ValueError('no census entry for the move ' + repr(move))
    accuracy = census.get('accuracy')
    values = [float(census.get('basePower') or 0) / 250.0,
              1.0 if accuracy is True else float(accuracy or 0) / 100.0,
              1.0 if accuracy is True else 0.0,
              float(census.get('pp') or 0) / 40.0,
              float(census.get('priority') or 0) / 6.0,
              1.0 if (census.get('critRatio') or 1) > 1 else 0.0,
              _present(census, 'flags.contact'), _present(census, 'flags.sound'), _present(census, 'flags.charge'),
              _present(census, 'flags.recharge'), _present(census, 'drain'), _present(census, 'recoil'),
              _present(census, 'multihit'), _present(census, 'selfdestruct'),
              float(census.get('secondary.chance') or 0) / 100.0,
              1.0 if census.get('category') == 'Status' else 0.0]
    kind = census.get('type')
    return values + [1.0 if kind == name else 0.0 for name in TYPES]


def property_table(vocabulary):
    """float32 ``[vocabulary.size, len(COLUMNS)]``, read from the vocabulary's public ordered strings: base string i is
    row i + 1 and extension string k is row ``base_size + k``."""
    table = np.zeros((vocabulary.size, len(COLUMNS)), np.float32)
    named = [(row, string) for row, string in enumerate(vocabulary.tokens, 1)]
    named += [(vocabulary.base_size + k, string) for k, string in enumerate(vocabulary.extension)]
    for row, string in named:
        cut = string.rfind(':') + 1
        flag, name = FAMILIES.get(string[:cut]), string[cut:]
        if flag is None or name == UNKNOWN_MARKER:
            continue
        table[row, flag] = 1.0
        if flag == 0 and _identifier(name) not in NOT_A_MOVE:
            table[row, 3:] = move_numbers(_identifier(name))
    return table


def table_sha256(table):
    """The identity of a property table: its columns, shape and little-endian float32 bytes."""
    if type(table) is not np.ndarray or table.dtype != np.float32 or table.ndim != 2 or table.shape[1] != len(COLUMNS):
        raise ValueError('a property table is float32 [rows, property columns]')
    header = json.dumps([list(COLUMNS), list(table.shape)], separators=(',', ':')).encode('ascii')
    return hashlib.sha256(header + np.ascontiguousarray(table, '<f4').tobytes()).hexdigest()
