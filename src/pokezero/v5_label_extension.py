"""Label identity for extra opponent-move classes: a record to inspect, not a vocabulary or model configuration.

``AppendedMoveLabels`` records which MOVE classes would be appended to a plain ``LabelVocabulary``: the plain
vocabulary's identity (as a value), its classes in order, the extra move ids in order, and the resulting class order,
in which every plain class keeps its index and the extra moves follow ALL the switch classes. It has its own identity.

It is deliberately not a ``LabelVocabulary`` or ``V5ModelConfig`` and shares none of their attribute names (every
public name starts with ``appended_``), so it cannot stand in for either: nothing that trains, collects, rolls out,
saves, exports, loads, searches or evaluates reads these names. Two pure functions answer questions about it:
``appended_label_index`` (the index a class would have) and ``appended_head_shapes`` (the opponent-move head shapes it
would imply for a plain model configuration).

An extra move is a label class and nothing more. It does not say that any set source lists the move or that the
engine implements it.
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass

from .v5_contract import LabelVocabulary
from .v5_model import V5ModelConfig


APPENDED_LABELS_SCHEMA = 'pokezero.v5.appended_move_labels.v1'
_ID = re.compile('[a-z0-9]+')
_DIGEST = re.compile('[0-9a-f]{64}')


def _ids(values, what):
    if isinstance(values, str):
        raise ValueError(what + ' are a sequence of move ids, not one string')
    values = tuple(values)
    for value in values:
        if type(value) is not str or _ID.fullmatch(value) is None:
            raise ValueError(what + ' must be canonical ids (lowercase letters and digits)')
    if len(set(values)) != len(values):
        raise ValueError(what + ' must be unique')
    return values


@dataclass(frozen=True)
class AppendedMoveLabels:
    """Extra MOVE classes appended after every class of one plain label vocabulary. Build with ``append_move_labels``."""
    appended_base_vocabulary_sha256: str
    appended_base_classes: tuple[str, ...]
    appended_move_ids: tuple[str, ...]

    def __post_init__(self):
        if type(self.appended_base_vocabulary_sha256) is not str or not _DIGEST.fullmatch(self.appended_base_vocabulary_sha256):
            raise ValueError('the plain vocabulary identity is a SHA256 hex digest')
        if isinstance(self.appended_base_classes, str):
            raise ValueError('plain classes are a sequence')
        base = tuple(self.appended_base_classes)
        kinds = [name.split(':', 1)[0] if type(name) is str else None for name in base]
        moves = tuple(name[5:] for name, kind in zip(base, kinds) if kind == 'MOVE')
        switches = tuple(name[7:] for name, kind in zip(base, kinds) if kind == 'SWITCH')
        if (not moves or not switches or len(moves) + len(switches) != len(base)
                or kinds != ['MOVE'] * len(moves) + ['SWITCH'] * len(switches)):
            raise ValueError('plain classes are its MOVE classes followed by its SWITCH classes')
        _ids(moves, 'plain moves')
        _ids(switches, 'plain switch species')
        extra = _ids(self.appended_move_ids, 'extra moves')
        if not extra:
            raise ValueError('at least one extra move is required')
        if set(extra) & set(moves):
            raise ValueError('extra moves must not repeat a plain move')
        object.__setattr__(self, 'appended_base_classes', base)
        object.__setattr__(self, 'appended_move_ids', extra)

    @property
    def appended_class_order(self):
        """Every plain class at its plain index, then the extra MOVE classes in order."""
        return self.appended_base_classes + tuple('MOVE:' + name for name in self.appended_move_ids)

    @property
    def appended_identity_sha256(self):
        """Identity of this record: the plain identity, the plain classes and the extra moves, in order."""
        payload = dict(schema=APPENDED_LABELS_SCHEMA, base_vocabulary_sha256=self.appended_base_vocabulary_sha256,
                       base_classes=list(self.appended_base_classes), appended_moves=list(self.appended_move_ids))
        return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def append_move_labels(vocabulary, move_ids):
    """The record of ``move_ids`` appended to the plain ``vocabulary`` (exactly a ``LabelVocabulary``)."""
    if type(vocabulary) is not LabelVocabulary:
        raise ValueError('a plain LabelVocabulary is required')
    return AppendedMoveLabels(appended_base_vocabulary_sha256=vocabulary.sha256,
                              appended_base_classes=vocabulary.opponent_classes,
                              appended_move_ids=_ids(move_ids, 'extra moves'))


def appended_label_index(labels, label):
    """The index ``label`` (for example ``'MOVE:psybeam'`` or ``'SWITCH:blissey'``) would have in the class order."""
    if type(labels) is not AppendedMoveLabels or type(label) is not str:
        raise ValueError('an AppendedMoveLabels record and a class name are required')
    try:
        return labels.appended_class_order.index(label)
    except ValueError as error:
        raise ValueError('class not in the appended class order: ' + label) from error


def appended_head_shapes(labels, plain_config):
    """The opponent-move head shapes the record would imply for ``plain_config``, a plain ``V5ModelConfig`` over the
    vocabulary the record was built from. Empty for arm A, which has no auxiliary heads. Nothing is built."""
    if type(labels) is not AppendedMoveLabels or type(plain_config) is not V5ModelConfig:
        raise ValueError('an AppendedMoveLabels record and a plain V5ModelConfig are required')
    if plain_config.label_vocabulary.sha256 != labels.appended_base_vocabulary_sha256:
        raise ValueError('the configuration is not over the vocabulary these labels extend')
    if not plain_config.treatment:
        return {}
    count = len(labels.appended_class_order)
    return {'opponent_semantic_head.weight': (count, plain_config.width), 'opponent_semantic_head.bias': (count,)}
