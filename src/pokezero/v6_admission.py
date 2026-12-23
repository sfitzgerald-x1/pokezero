"""The W5 admission gate: the one place a v6 declaration is admitted for training, evaluation or serving.

``admit(declaration, purpose=..., expected_declaration_sha256=..., expected_catalogue_sha256=...)`` refuses, in this order:

1. anything but an exact ``V6Declaration`` over the current v5 base, or an unknown purpose;
2. a declaration, or a live catalogue, whose digest is not the one the CALLER states (never one read from an artifact);
3. a block that is not the live catalogue's own descriptor, or whose companion blocks are not declared with it;
4. a declaration with a block no component writes (``v6_state_projector.ADMISSION_CONDITION``);
5. a block that needs an engine fact nothing in this repository produces.

Condition 5 is separate from condition 4. A block can have a complete writer and still have no source for what it
writes: its columns would be zero in every state, and a zero that means "absent" is a false statement to the model.
``PRODUCERS`` names, for every fact, the code that produces it, or says why nothing does. A caller cannot assert a fact.

The result is an ``Admission``, built only here. Every v6 entry point takes one and calls ``require`` on it, which runs
the whole gate again, so an admission does not outlive a change of what it admitted.
"""
from __future__ import annotations

import re
from types import MappingProxyType
from typing import NamedTuple

from . import v6_catalogue as catalogue
from . import v6_contract as v6
from . import v6_state_projector as projector

PURPOSES = ('training', 'evaluation', 'serving')
PURPOSE_REFUSAL = 'a v6 declaration is admitted for training, evaluation or serving'
DIGEST_REFUSAL = 'the v6 declaration is not the one the caller expects'
CATALOGUE_REFUSAL = 'the live v6 catalogue is not the one the caller expects'
BLOCK_REFUSAL = 'a run declares the live catalogue\'s own block descriptors'
COMPANION_REFUSAL = 'a v6 block is declared together with the blocks it depends on'
FACTS_REFUSAL = 'a v6 block needs an engine fact nothing produces'
ADMISSION_REFUSAL = 'an admission is built only by v6_admission.admit'


class Producer(NamedTuple):
    source: str | None   # 'module:attribute.path' of the code that produces the fact, or None
    missing: str         # why nothing produces it; '' when a source is named


def _made(source):
    return Producer(source, '')


def _missing(reason):
    return Producer(None, reason)


# Block key -> ((fact, producer), ...): what the block needs beyond its writer. A test resolves every named source and
# checks that the keys are exactly the live catalogue's.
PRODUCERS = MappingProxyType({
    'rows.universe.v1': (('extended vocabulary rows', _made('pokezero.v6_rows:row_index')),),
    'rows.unknown.v1': (('unknown row of each name family', _made('pokezero.v6_rows:unknown_row_map')),),
    'labels.appended.v1': (('move id of the opponent action', _made('pokezero.v6_labels:opponent_targets')),),
    'property.v1': (('move census', _made('pokezero.v6_property:move_numbers')),),
    'slot.v1': (('posterior lane weights', _made('gpu_engine.v5_observation:Observation.posterior_weights')),
                ('prior lane weights', _made('gpu_engine.v5_observation:Observation.prior_weights')),
                ('variant names of each lane', _made('gpu_engine.public_belief:compile_source'))),
    'state.hail.v1': (('Hail set by the opponent', _missing('no tracker records which side set Hail')),),
    'state.side_timers.v1': tuple(
        (name, _made('gpu_engine.state:BattleState.' + field)) for name, field in (
            ('Reflect turns', 'reflect_counter'), ('Light Screen turns', 'light_screen_counter'),
            ('Safeguard turns', 'safeguard_counter'), ('Mist turns', 'mist_counter'))),
    'state.delayed.v1': (('pending Future Sight or Doom Desire', _missing('the engine state has no delayed-attack counter')),),
    'state.restrict.v1': (('Taunt turns', _missing('the engine state has no Taunt counter')),
                          ('Disable turns', _missing('the engine state has no Disable counter')),
                          ('own disabled move', _missing('the engine state has no disabled move'))),
    'state.locked.v1': (('lock and chain counters', _missing('the public trackers count no lock or chain')),),
    'state.stockpile.v1': (('Stockpile layers', _missing('the engine state has no Stockpile count')),),
    'rows.charge.v1': (('charge state of the seven other two-turn moves',
                        _missing('the engine\'s charge state covers Solar Beam only')),),
    'bag.overflow.v1': (('public volatile flags',
                         _made('gpu_engine.engine_device_trackers:Trackers.public_volatiles')),
                        ('an observation admitted with more than six volatiles',
                         _missing('no v6-aware device feature encoder tells more than six volatiles from other feature '
                                  'errors'))),
    'bag.disabled_move.v1': (('public Disable events in the rollout',
                              _missing('the engine emits no Disable start or end; v6_bags.fold reads protocol lines only')),),
    'state.substitute_evidence.v1': (('public Substitute damage events in the rollout',
                                      _missing('no tracker hands the per-strike Substitute damage events to v6_substitute')),),
})
# Block key -> blocks that must be declared with it: the rows a block's ids or offsets are defined over.
COMPANIONS = MappingProxyType({
    'rows.universe.v1': ('rows.unknown.v1',),
    'rows.unknown.v1': ('rows.universe.v1',),
    'rows.charge.v1': ('rows.universe.v1',),
    'labels.appended.v1': ('rows.universe.v1',),
})


def missing_facts(declaration):
    """``((block key, fact, reason), ...)`` for every fact a declared block needs and nothing produces."""
    found = []
    for key in declaration.v6_keys:
        if key not in PRODUCERS:
            found.append((key, 'every fact', 'the block has no producer entry'))
            continue
        found += [(key, fact, producer.missing or 'no source is named')
                  for fact, producer in PRODUCERS[key] if producer.source is None]
    return tuple(found)


def _stated(value, what):
    if type(value) is not str or re.fullmatch('[0-9a-f]{64}', value) is None:
        raise ValueError(f'{what}: a stated SHA-256 is 64 lowercase hex characters')
    return value


def _check(declaration, purpose, expected_declaration_sha256, expected_catalogue_sha256):
    if type(declaration) is not v6.V6Declaration:
        raise ValueError('a V6Declaration is required')
    v6.v6_contract_descriptor(declaration)   # revalidated, over the current v5 base
    if type(purpose) is not str or purpose not in PURPOSES:
        raise ValueError(f'{PURPOSE_REFUSAL}: {purpose!r}')
    stated = _stated(expected_declaration_sha256, DIGEST_REFUSAL)
    if declaration.v6_digest != stated:
        raise ValueError(f'{DIGEST_REFUSAL}: expected {stated}, given {declaration.v6_digest}')
    stated, actual = _stated(expected_catalogue_sha256, CATALOGUE_REFUSAL), catalogue.catalogue_sha256()
    if actual != stated:
        raise ValueError(f'{CATALOGUE_REFUSAL}: expected {stated}, current {actual}')
    live = {block.v6_key: block for block in catalogue.LIVE_CATALOGUE}
    block_names = declaration.v6_keys
    for block_name, block in zip(block_names, declaration.v6_blocks):
        if block_name not in live or block != live[block_name]:
            raise ValueError(f'{BLOCK_REFUSAL}: {block_name}')
        absent = [other for other in COMPANIONS.get(block_name, ()) if other not in block_names]
        if absent:
            raise ValueError(f'{COMPANION_REFUSAL}: {block_name} needs {absent}')
    unwritten = projector.not_projectable_yet(declaration)
    if unwritten:
        raise ValueError(f'{projector.ADMISSION_CONDITION}: {list(unwritten)}')
    missing = missing_facts(declaration)
    if missing:
        raise ValueError(f'{FACTS_REFUSAL}: ' + '; '.join(f'{key}: {fact} ({reason})' for key, fact, reason in missing))


_BUILT_BY_ADMIT = object()


class Admission:
    """An admitted declaration, for one purpose. Immutable; built only by ``admit``."""
    __slots__ = ('_declaration', '_purpose', '_declaration_sha256', '_catalogue_sha256')

    def __init__(self, token=None, *values):
        if token is not _BUILT_BY_ADMIT or len(values) != len(Admission.__slots__):
            raise TypeError(ADMISSION_REFUSAL)
        for name, value in zip(Admission.__slots__, values):
            object.__setattr__(self, name, value)

    def __setattr__(self, name, value):
        raise AttributeError('an admission is immutable')

    def __delattr__(self, name):
        raise AttributeError('an admission is immutable')

    def __reduce__(self):
        raise TypeError(ADMISSION_REFUSAL)

    @property
    def declaration(self):
        return self._declaration

    @property
    def purpose(self):
        return self._purpose

    @property
    def declaration_sha256(self):
        return self._declaration_sha256

    @property
    def catalogue_sha256(self):
        return self._catalogue_sha256


def admit(declaration, *, purpose, expected_declaration_sha256, expected_catalogue_sha256):
    """The ``Admission`` of a declaration for one purpose, or a refusal that names the first condition it fails."""
    _check(declaration, purpose, expected_declaration_sha256, expected_catalogue_sha256)
    return Admission(_BUILT_BY_ADMIT, declaration, purpose, expected_declaration_sha256, expected_catalogue_sha256)


def require(admission, *purposes):
    """The admitted declaration, after running the whole gate again; refused for another purpose than those named."""
    if type(admission) is not Admission:
        raise TypeError(f'{ADMISSION_REFUSAL}: got {type(admission).__name__}')
    if not purposes or admission.purpose not in purposes:
        raise ValueError(f'{PURPOSE_REFUSAL}: admitted for {admission.purpose}, needed for {list(purposes)}')
    _check(admission.declaration, admission.purpose, admission.declaration_sha256, admission.catalogue_sha256)
    return admission.declaration
