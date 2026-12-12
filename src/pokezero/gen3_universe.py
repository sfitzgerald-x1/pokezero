"""The closed Gen 3 universe: every move, Hidden Power type, ability, held item and species of Gen 3.

The random-battle generator uses about a third of Gen 3 (its moves, abilities and 13 items). This module lists all of
it, read from Showdown's Gen 3 dex (``Dex.forGen(3)``) at a built checkout, so a vocabulary or a team generator can be
built over the whole game rather than over one generator's ``sets.json``.

Gen 3 is closed, so every count is a constant (:data:`GEN3_UNIVERSE_COUNTS`). The loader refuses a checkout whose dex
gives different counts instead of silently returning a different universe.

Nothing imports this module by default; it changes no existing vocabulary, table or identity.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from threading import Lock
from types import MappingProxyType
from typing import Any, Mapping

# One entry per Gen 3 move number (1-354); Hidden Power counts once here and its 16 typed forms are listed separately.
GEN3_MOVE_COUNT = 354
GEN3_HIDDEN_POWER_TYPE_COUNT = 16
GEN3_ABILITY_COUNT = 76
GEN3_UNIVERSE_COUNTS = MappingProxyType(dict(
    moves=GEN3_MOVE_COUNT,
    hidden_power_types=GEN3_HIDDEN_POWER_TYPE_COUNT,
    abilities=GEN3_ABILITY_COUNT,
    # Standard Gen 3 held items (berries, Poke Balls, evolution items, fossils, ...).
    items=106,
    # Items with an in-battle effect: a set battle event handler other than the take-item guard (which only Mail has).
    # The 20 berries that only make Pokeblocks (onEat: false) have none.
    battle_items=60,
    # Species and formes, including Castform's three battle-only weather formes.
    species=392,
    # Species and formes a team can start with (battle-only formes excluded).
    team_species=389,
))

# Handlers that do not make an item do anything in battle.
_NON_BATTLE_HANDLERS = frozenset({'onTakeItem'})

_SCRIPT = r"""
const root = process.argv[1];
const {Moves} = require(root + '/dist/data/moves.js');
const {Dex} = require(root + '/dist/sim');
const gen3 = Dex.forGen(3);
// Item objects carry every handler key, mostly undefined, and berries without a battle effect say `onEat: false`;
// count only the keys that are set (Quick Claw's Gen 3 effect is a bare priority value, not a function).
const handlers = obj => Object.keys(obj).filter(k => /^on[A-Z]/.test(k) && obj[k] !== undefined && obj[k] !== false).sort();
const out = {moves: [], abilities: [], items: [], species: []};
// Iterate the base move keys and resolve each through gen3: .all() collapses Hidden Power's typed forms onto one id.
for (const key of Object.keys(Moves).sort()) {
  const m = gen3.moves.get(key);
  if (!m || !m.exists) continue;
  out.moves.push({key, name: m.name, num: m.num, gen: m.gen, nonstandard: m.isNonstandard || null});
}
for (const a of gen3.abilities.all()) {
  out.abilities.push({id: a.id, name: a.name, num: a.num, gen: a.gen, exists: !!a.exists, nonstandard: a.isNonstandard || null});
}
for (const i of gen3.items.all()) {
  out.items.push({id: i.id, name: i.name, num: i.num, gen: i.gen, exists: !!i.exists, nonstandard: i.isNonstandard || null,
    handlers: handlers(i)});
}
for (const s of gen3.species.all()) {
  out.species.push({id: s.id, name: s.name, num: s.num, gen: s.gen, exists: !!s.exists,
    nonstandard: s.isNonstandard || null, battleOnly: s.battleOnly || null});
}
console.log(JSON.stringify(out));
"""


class Gen3UniverseError(ValueError):
    """The dex does not give the closed Gen 3 universe (a different checkout, or a filter that drifted)."""


@dataclass(frozen=True)
class Gen3Universe:
    """Sorted Showdown ids, and display names for every id."""

    moves: tuple[str, ...]
    hidden_power_types: tuple[str, ...]
    abilities: tuple[str, ...]
    items: tuple[str, ...]
    battle_items: tuple[str, ...]
    species: tuple[str, ...]
    team_species: tuple[str, ...]
    names: Mapping[str, str]

    def counts(self) -> dict[str, int]:
        return {name: len(getattr(self, name)) for name in GEN3_UNIVERSE_COUNTS}


def gen3_universe_from_payload(payload: Mapping[str, Any], *, check_counts: bool = True) -> Gen3Universe:
    """The universe from the dex payload ``_SCRIPT`` prints. Pure; no Showdown checkout needed."""
    names: dict[str, str] = {}
    moves, hidden_power = set(), set()
    for row in payload['moves']:
        key = str(row['key'])
        if row['nonstandard'] or not 1 <= int(row['num']) <= GEN3_MOVE_COUNT or int(row['gen']) > 3:
            continue
        if key.startswith('hiddenpower') and key != 'hiddenpower':
            hidden_power.add(key)
        else:
            moves.add(key)
        names[key] = str(row['name'])

    def standard(row, low=1):
        return row.get('exists', True) and not row['nonstandard'] and int(row['num']) >= low and 1 <= int(row['gen']) <= 3

    abilities = {str(r['id']) for r in payload['abilities'] if standard(r)}
    names.update({str(r['id']): str(r['name']) for r in payload['abilities'] if standard(r)})
    item_rows = [r for r in payload['items'] if standard(r, low=0)]
    items = {str(r['id']) for r in item_rows}
    battle_items = {str(r['id']) for r in item_rows if set(r['handlers']) - _NON_BATTLE_HANDLERS}
    names.update({str(r['id']): str(r['name']) for r in item_rows})
    species_rows = [r for r in payload['species'] if standard(r)]
    species = {str(r['id']) for r in species_rows}
    team_species = {str(r['id']) for r in species_rows if not r.get('battleOnly')}
    names.update({str(r['id']): str(r['name']) for r in species_rows})
    universe = Gen3Universe(
        moves=tuple(sorted(moves)), hidden_power_types=tuple(sorted(hidden_power)), abilities=tuple(sorted(abilities)),
        items=tuple(sorted(items)), battle_items=tuple(sorted(battle_items)), species=tuple(sorted(species)),
        team_species=tuple(sorted(team_species)), names=MappingProxyType(dict(sorted(names.items()))))
    if check_counts and universe.counts() != dict(GEN3_UNIVERSE_COUNTS):
        raise Gen3UniverseError(f'Gen 3 universe counts {universe.counts()} differ from the closed counts '
                                f'{dict(GEN3_UNIVERSE_COUNTS)}')
    return universe


_CACHE: dict[Path, Gen3Universe] = {}
_CACHE_LOCK = Lock()


def load_gen3_universe(showdown_root: Path | str) -> Gen3Universe:
    """The closed Gen 3 universe from a built Showdown checkout (cached per root). Refuses other counts."""
    root = Path(showdown_root).expanduser().resolve()
    with _CACHE_LOCK:
        cached = _CACHE.get(root)
    if cached is not None:
        return cached
    if not (root / 'dist' / 'sim' / 'index.js').exists() or not (root / 'dist' / 'data' / 'moves.js').exists():
        raise FileNotFoundError(f'built Showdown dist/ is missing under {root}')
    from .node_json import run_node_json
    universe = gen3_universe_from_payload(run_node_json(_SCRIPT, str(root), what=f'Gen 3 universe from {root}'))
    with _CACHE_LOCK:
        return _CACHE.setdefault(root, universe)
