"""The label classes of ``labels.appended.v1``: every plain opponent-action class at its plain index, then one MOVE class
per move id of the block, in the block's column order. A training label only; no play-time code reads it."""
from __future__ import annotations

import numpy as np

from .v5_contract import LabelVocabulary

NO_CLASS = 'an opponent action without a class is refused'


def class_order(vocabulary, moves):
    """The class names in order: the plain vocabulary's, then ``MOVE:<id>`` for each appended move."""
    if type(vocabulary) is not LabelVocabulary or type(moves) is not tuple:
        raise ValueError('a plain label vocabulary and a tuple of appended move ids are required')
    if any(type(move) is not str or not move.isascii() or not move.isalnum() or move != move.lower() for move in moves):
        raise ValueError('an appended move class is a canonical move id')
    repeated = sorted(set(moves) & set(vocabulary.moves))
    if repeated or len(set(moves)) != len(moves):
        raise ValueError(f'an appended move class repeats a class: {repeated}')
    return vocabulary.opponent_classes + tuple('MOVE:' + move for move in moves)


def opponent_targets(classes, actions):
    """int64 ``[rows]`` class indices of the opponent's actions (``'MOVE:<id>'``, ``'SWITCH:<species>'``, or None for a
    row without a label, which is -1). An action outside the class list is refused."""
    index = {name: position for position, name in enumerate(classes)}
    unknown = sorted({action for action in actions if action is not None and action not in index})
    if unknown:
        raise ValueError(f'{NO_CLASS}: {unknown[:5]}')
    return np.array([-1 if action is None else index[action] for action in actions], np.int64)
