"""Experimental physical-world level derivation, not a playable search recipe.

Source identities and priors stay pinned. Damage posteriors and full calculator
classes are NOT level-aware here: enabling this leaves a mixed-level search.
"""
from dataclasses import replace
import re
import numpy as np

from pokezero.determinization import _base_stats_for_species, _fixture_from_variant_payload, canonical_move_id
from pokezero.dex import normalize_id
from pokezero.engine_world import unpack_team
from pokezero.showdown_fixture import pack_pokemon


WARNING = ('NOT SUFFICIENT FOR PLAY: physical worlds only; damage posteriors and full '
           'calculator classes remain pinned/mixed-level. Do not use for screens or ladder.')


def check_mode(enabled):
    if type(enabled) is not bool:
        raise ValueError('experimental_public_level_worlds must be a bool')
    return enabled


def _level_array(values):
    values = np.asarray(values)
    if values.shape != (1, 6) or values.dtype.kind not in 'iu':
        raise ValueError('public opponent levels need an integral non-boolean slot axis')
    return values


def checked_levels(rows, values, *, owner, source, lines, payload):
    """Require one consistent level per public encounter in all three root views.

    Transform/form changes are deliberately unsupported by this physical-only
    experiment. The default route does not call this stricter admission check.
    """
    values = _level_array(values)
    if type(owner) is not int or owner not in (0, 1):
        raise ValueError('public opponent level needs an owning seat')
    foe = f'p{2-owner}'
    def key(name):
        universe = source.universe_for(name)
        if universe is None:
            raise ValueError('public opponent level species unavailable')
        return normalize_id(universe.species)
    def details(text):
        if type(text) is not str or not text.strip():
            raise ValueError('public opponent level details unavailable')
        parts = [x.strip() for x in text.split(',')]
        tags = [x for x in parts[1:] if x.startswith('L')]
        if len(tags) > 1 or tags and not re.fullmatch(r'L[1-9][0-9]{0,2}', tags[0]):
            raise ValueError('public opponent level details malformed')
        level = int(tags[0][1:]) if tags else 100
        if not 1 <= level <= 100:
            raise ValueError('public opponent level outside 1..100')
        return key(parts[0]), level
    history = {}; identities = {}
    for line in lines:
        p = line.split('|')
        kind = p[1] if len(p) > 1 else ''
        if kind == '-transform' or (kind in ('detailschange', '-formechange') and len(p) > 2 and p[2].startswith(foe)):
            raise ValueError('experimental public levels do not support transform or forme history')
        if kind not in ('switch', 'drag', 'replace') or len(p) < 5 or not p[2].startswith(foe):
            continue
        species, level = details(p[3])
        identity = p[2].split(':', 1)[-1].strip()
        if (species in history and history[species] != level) or (identity in identities and identities[identity] != species):
            raise ValueError('inconsistent public opponent level history')
        history[species] = level; identities[identity] = species
    materialized = {}
    for mon in payload['sides'][foe]['pokemon']:
        species, level = details(mon.get('details'))
        if species != key(mon['species']) or species in materialized:
            raise ValueError('ambiguous public opponent level payload')
        materialized[species] = level
    observed = {key(universe.species): int(values[0, slot]) for slot, universe, _, _, _ in rows}
    if len(observed) != len(rows) or observed != history or observed != materialized:
        raise ValueError('public opponent level readout/payload/history disagree')
    return values


def physical_start(start, *, owner, source, rows, levels):
    """Derive live numbers AFTER validating the original draw's source support.

    Only revealed opponent slots are eligible. Preserve every packed field other
    than level/EVs/IVs, including the original move order and happiness. Neither
    the start, the source, the public readout nor the own private team is mutated.
    """
    if type(owner) is not int or owner not in (0, 1):
        raise ValueError('public opponent level needs an owning seat')
    levels = _level_array(levels)
    targets = {}
    for slot, universe, eligible, _, _ in rows:
        level = int(levels[0, slot])
        if not 1 <= level <= 100:
            raise ValueError('public opponent level outside 1..100')
        key = normalize_id(universe.species)
        if key in targets:
            raise ValueError('duplicate public opponent level identity')
        targets[key] = (slot, level, universe, {i for i, _ in eligible})
    foe = f'p{2-owner}'
    entries = start.player_teams[foe].split(']')
    members = unpack_team(start.player_teams[foe])
    joined = set(); changes = []
    for index, mon in enumerate(members):
        universe = source.universe_for(mon.species)
        key = normalize_id(universe.species) if universe is not None else None
        if key not in targets:
            continue
        if key in joined:
            raise ValueError('ambiguous sampled public opponent level identity')
        joined.add(key)
        slot, level, universe, eligible = targets[key]
        moves = sorted(canonical_move_id(m) for m in mon.moves)
        original = {i for i, v in enumerate(universe.variants)
                    if v.level == mon.level and sorted(canonical_move_id(m) for m in v.moves) == moves
                    and normalize_id(v.ability or '') == normalize_id(mon.ability or '')
                    and normalize_id(v.item or '') == normalize_id(mon.item or '')}
        if not original:
            raise ValueError('public opponent level requires the original source variant')
        # The law may fall back beyond empty hard support. This experiment must
        # not use that to repair a contradictory public move, ability or item.
        if not original & eligible:
            raise ValueError('public opponent level draw contradicts public source facts')
        if level == mon.level:
            continue
        if _base_stats_for_species(source, mon.species) is None:
            raise ValueError('public opponent level base stats unavailable')
        derived = _fixture_from_variant_payload(dict(moves=tuple(mon.moves), ability=mon.ability,
            item=mon.item, level=level), fallback_species=mon.species, set_source=source, gender=mon.gender)
        if derived is None:
            raise ValueError('public opponent level spread unavailable')
        packed = entries[index].split('|'); numeric = pack_pokemon(derived).split('|')
        for field in (6, 8, 10):
            packed[field] = numeric[field]
        entries[index] = '|'.join(packed)
        changes.append(dict(slot=slot, source_level=mon.level, public_level=level))
    if joined != targets.keys():
        raise ValueError('sampled world missing public opponent level identity')
    if not changes:
        return start, ()
    teams = dict(start.player_teams); teams[foe] = ']'.join(entries)
    return replace(start, player_teams=teams), tuple(changes)
