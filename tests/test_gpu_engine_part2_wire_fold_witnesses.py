"""Data-only wire-fold witness for entry_ability_after_hazard_ko on gpu_engine/public_context.py.

Demonstrates through ``@wire_fold_witness`` that ``gpu_engine.public_context.compile_context``
carries the switch-evidence tables decided upstream by
``gpu_engine.public_switch_evidence.compile_switch_evidence`` across both described
revisions without holding any rule of its own.

Also verifies the ``rules=`` signature addition on ``public_switch_evidence``:
``rules=described_rules(rev)`` and ``simulator_revision=rev`` produce bitwise-identical
tables at both described revisions, and passing both (matching or inconsistent), neither,
or an unauthenticated record refuses.
"""
from __future__ import annotations

from dataclasses import fields, is_dataclass, replace
from types import MappingProxyType, SimpleNamespace
import unittest

import numpy as np

from gpu_engine import (
    public_abilities,
    public_belief,
    public_belief_lifecycle,
    public_belief_refresh,
    public_field,
    public_items,
    public_moves,
    public_sleep,
    public_switch_evidence,
    public_team,
    public_tendency,
)
from pokezero import replay_rules as rr
from pokezero.category_vocab import CategoryVocabulary
from pokezero.dex import MoveInfo, ShowdownDex, SpeciesInfo, normalize_id
from pokezero.randbat import (
    Gen3RandbatSource,
    Gen3RandbatSpeciesUniverse,
    Gen3RandbatVariant,
    RandbatSourceMetadata,
)
from tests import replay_rule_witness as witness


def _unfreeze(value):
    """Replace MappingProxyType with plain dicts so copy.deepcopy succeeds in wire_fold_witness."""
    if isinstance(value, MappingProxyType):
        return {k: _unfreeze(v) for k, v in value.items()}
    if isinstance(value, dict):
        return {k: _unfreeze(v) for k, v in value.items()}
    if isinstance(value, tuple) and hasattr(value, '_fields'):
        return type(value)(*(_unfreeze(getattr(value, f)) for f in value._fields))
    if isinstance(value, tuple):
        return tuple(_unfreeze(v) for v in value)
    if isinstance(value, list):
        return [_unfreeze(v) for v in value]
    if is_dataclass(value) and not isinstance(value, type):
        return replace(value, **{f.name: _unfreeze(getattr(value, f.name)) for f in fields(value)})
    return value


def _build_fixture() -> dict:
    """Minimal synthetic 2-species catalog where Snorlax carries Intimidate and Pressure."""
    snorlax_variants = (
        Gen3RandbatVariant('snorlax-0', 'authored', 'Snorlax', 'authored', 80, ('tackle',), 'Intimidate', 'Leftovers'),
        Gen3RandbatVariant('snorlax-1', 'authored', 'Snorlax', 'authored', 80, ('tackle',), 'Pressure', 'Leftovers'),
    )
    absol_variants = (
        Gen3RandbatVariant('absol-0', 'authored', 'Absol', 'authored', 80, ('tackle',), 'Pressure', 'Leftovers'),
    )
    raw = Gen3RandbatSource(
        RandbatSourceMetadata('gen3randombattle', 3, None, None, None, 'switch-evidence-wire-fold'),
        {
            'snorlax': Gen3RandbatSpeciesUniverse('Snorlax', 80, snorlax_variants),
            'absol': Gen3RandbatSpeciesUniverse('Absol', 80, absol_variants),
        },
    )
    source = public_belief.compile_source(raw)
    moves_dex = {
        'tackle': MoveInfo('tackle', 'Tackle', 'Normal', 'Physical', 'Physical', 35, 95, 0,
                           False, False, False, None, {}, 'normal', False, pp=56),
    }
    base_stats = {'hp': 100, 'atk': 100, 'def': 100, 'spa': 100, 'spd': 100, 'spe': 100}
    species_dex = {
        'snorlax': SpeciesInfo('snorlax', 'Snorlax', ('Normal',), base_stats),
        'absol': SpeciesInfo('absol', 'Absol', ('Dark',), base_stats),
    }
    dex = ShowdownDex(moves_dex, species_dex, {})

    ability_names = (
        'Natural Cure', 'Early Bird', 'Shed Skin', 'Trace', 'Pressure', 'Truant',
        'Levitate', 'Arena Trap', 'Shadow Tag', 'Magnet Pull', 'Shield Dust',
    )
    labels = {'field', 'stats', 'pokemon:self', 'pokemon:opponent', 'item:leftovers', 'belief:possible_item:leftovers'}
    labels |= {'weather:' + w for w in ('raindance', 'sunnyday', 'sandstorm', 'hail')}
    labels |= {'status:' + s for s in ('none', 'slp', 'par', 'brn', 'frz', 'psn', 'tox', 'fnt')}
    labels |= {'type:' + t for t in (
        'Normal', 'Fighting', 'Flying', 'Poison', 'Ground', 'Rock', 'Bug', 'Ghost', 'Steel',
        'Fire', 'Water', 'Grass', 'Electric', 'Psychic', 'Ice', 'Dragon', 'Dark', '???',
    )}
    labels |= {'species:snorlax', 'species:absol', 'move:tackle', 'belief:possible_move:tackle'}
    for a in (*ability_names, 'Intimidate', 'Clear Body', 'Hyper Cutter', 'White Smoke'):
        aid = normalize_id(a)
        labels |= {'ability:' + aid, 'belief:possible_ability:' + aid}
    vocab = CategoryVocabulary(tuple(sorted(labels)))

    moves = public_moves.compile_moves(source, dex, vocab, simulator_revision=rr.ENGINE_REVISION)
    abilities = public_abilities.compile_abilities(source, vocab, ability_names=ability_names)
    items = public_items.compile_items(source, vocab)
    species = public_team.compile_species(source, dex, vocab, abilities)
    field = public_field.compile_field(vocab)
    sleep = public_sleep.compile_sleep(species, vocab, simulator_revision=rr.ENGINE_REVISION)
    tendency = public_tendency.compile_tendency(species, moves, vocab)
    refresh = public_belief_refresh.compile_refresh(source, moves)
    lifecycle = public_belief_lifecycle.compile_lifecycle(species, abilities, moves, sleep)
    return dict(
        source=_unfreeze(source),
        species=_unfreeze(species),
        abilities=_unfreeze(abilities),
        moves=_unfreeze(moves),
        snorlax_id=source.species_id('Snorlax'),
        context_kwargs=_unfreeze(dict(
            items=items,
            field_catalog=field,
            sleep_tables=sleep,
            tendency_tables=tendency.device,
            refresh_tables=refresh,
            lifecycle_tables=lifecycle,
        )),
    )


_FIXTURE = _build_fixture()
_SNORLAX_ID = int(_FIXTURE['snorlax_id'])


def view_public_context_switch_evidence(context_tables) -> dict:
    """Observe the Intimidate-non-trigger 'other' mask carried into ContextTables.switches."""
    other_row = np.asarray(context_tables.switches.other)[_SNORLAX_ID]
    return {
        'snorlax_other_mask_nonzero': bool(other_row.any()),
    }


witness.register_view(
    'gpu_engine/public_context.py',
    'view_public_context_switch_evidence',
    view_public_context_switch_evidence,
)


class SwitchEvidenceRulesSignatureTests(unittest.TestCase):
    """Equivalence and refusal checks for the rules= signature addition on public_switch_evidence."""

    def test_rules_record_and_simulator_revision_are_bitwise_identical_at_both_revisions(self):
        source, species, abilities = _FIXTURE['source'], _FIXTURE['species'], _FIXTURE['abilities']
        for rev in rr.DESCRIBED_REVISIONS:
            record = rr.described_rules(rev)
            with self.subTest(revision=rev[:8]):
                self.assertEqual(
                    public_switch_evidence.queues_without_trigger(rev),
                    public_switch_evidence.queues_without_trigger(rules=record),
                )
                by_rev = public_switch_evidence.compile_switch_evidence(
                    source, species, abilities, simulator_revision=rev
                )
                by_rules = public_switch_evidence.compile_switch_evidence(
                    source, species, abilities, rules=record
                )
                self.assertEqual(by_rev._fields, by_rules._fields)
                for field_name in by_rev._fields:
                    np.testing.assert_array_equal(
                        np.asarray(getattr(by_rev, field_name)),
                        np.asarray(getattr(by_rules, field_name)),
                        err_msg=f'{rev[:8]} field {field_name}',
                    )

    def test_passing_both_neither_or_unauthenticated_rules_refuses(self):
        source, species, abilities = _FIXTURE['source'], _FIXTURE['species'], _FIXTURE['abilities']
        apr, dec = rr.CHAMPION_REVISION, rr.SUCCESSOR_REVISION
        for rev, record in ((apr, rr.described_rules(apr)), (apr, rr.described_rules(dec)),
                            (dec, rr.described_rules(apr)), (dec, rr.described_rules(dec))):
            with self.subTest(both=(rev[:8], record.revision[:8])):
                with self.assertRaises(ValueError):
                    public_switch_evidence.queues_without_trigger(rev, rules=record)
                with self.assertRaises(ValueError):
                    public_switch_evidence.compile_switch_evidence(
                        source, species, abilities, simulator_revision=rev, rules=record
                    )
        with self.assertRaises(ValueError):
            public_switch_evidence.queues_without_trigger()
        with self.assertRaises(ValueError):
            public_switch_evidence.compile_switch_evidence(source, species, abilities)
        forged = SimpleNamespace(
            revision=apr,
            entry_ability_after_hazard_ko=rr.described_rules(apr).entry_ability_after_hazard_ko,
        )
        with self.assertRaises(rr.ReplayRuleError):
            public_switch_evidence.queues_without_trigger(rules=forged)
        with self.assertRaises(rr.ReplayRuleError):
            public_switch_evidence.compile_switch_evidence(source, species, abilities, rules=forged)


class SwitchEvidenceContextWireFoldTests(unittest.TestCase):
    """Data-only @wire_fold_witness binding public_context.compile_context to public_switch_evidence."""

    @witness.wire_fold_witness(
        'gpu_engine/public_context.py',
        callable='gpu_engine.public_context.compile_context',
        upstream='gpu_engine/public_switch_evidence.py',
        upstream_callable='gpu_engine.public_switch_evidence.compile_switch_evidence',
        field='entry_ability_after_hazard_ko',
        decision='switch_tables',
        view='view_public_context_switch_evidence',
        rules_kwarg='rules',
        upstream_args=(_FIXTURE['source'], _FIXTURE['species'], _FIXTURE['abilities']),
        args=(_FIXTURE['source'], _FIXTURE['abilities'], _FIXTURE['moves']),
        kwargs=_FIXTURE['context_kwargs'],
        expected={
            rr.CHAMPION_REVISION: {'snorlax_other_mask_nonzero': True},
            rr.SUCCESSOR_REVISION: {'snorlax_other_mask_nonzero': False},
        },
    )
    def test_public_context_folds_switch_evidence_rules(self):
        pass


if __name__ == '__main__':
    unittest.main()
