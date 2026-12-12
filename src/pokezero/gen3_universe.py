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
    # Items with an in-battle effect (GEN3_BATTLE_ITEM_RULE): 106 standard items - 20 berries that only make Pokeblocks
    # - 25 Poke Balls, evolution items and fossils = 61.
    battle_items=61,
    # Species and formes, including Castform's three battle-only weather formes.
    species=392,
    # Species and formes a team can start with (battle-only formes excluded).
    team_species=389,
))

# What counts as a battle item. An item affects a Gen 3 battle when the dex gives it at least one event-handler
# FUNCTION (including onTakeItem: Mail's makes Trick fail against it, though Thief and Covet still steal it), or when
# its Gen 3 effect is implemented in the Gen 3 battle scripts instead of a handler. Numeric companion keys
# (...Priority, ...Order) and `onEat: false` (the berries that only make Pokeblocks) are not effects.
GEN3_BATTLE_ITEM_RULE = 'an event-handler function in the Gen 3 dex, or an effect in the Gen 3 battle scripts'
# Items whose Gen 3 effect lives in data/mods/gen3/scripts.ts rather than in an item handler. The loader checks that each
# is still referenced there, so a move of the effect upstream is noticed rather than silently dropping the item.
GEN3_SCRIPT_EFFECT_ITEMS = ('quickclaw',)   # getActionSpeed: the Quick Claw roll

_SCRIPT = r"""
const root = process.argv[1];
const {Moves} = require(root + '/dist/data/moves.js');
const {Dex} = require(root + '/dist/sim');
const gen3 = Dex.forGen(3);
// Event-handler functions only: item objects carry every handler key (mostly undefined), numeric ...Priority/...Order
// companions, and `onEat: false` for berries with no battle effect; none of those is an effect.
const handlers = obj => Object.keys(obj).filter(k => /^on[A-Z]/.test(k) && typeof obj[k] === 'function').sort();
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
const fs = require('fs');
const scriptsPath = root + '/dist/data/mods/gen3/scripts.js';
out.gen3_scripts = fs.existsSync(scriptsPath) ? fs.readFileSync(scriptsPath, 'utf8') : '';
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
    scripts = str(payload.get('gen3_scripts', ''))
    for item in GEN3_SCRIPT_EFFECT_ITEMS:
        if item not in items or item not in scripts:
            raise Gen3UniverseError(f'{item} is listed as a Gen 3 script-implemented item, but the Gen 3 battle scripts '
                                    'no longer reference it; re-derive its effect before trusting the item list')
    battle_items = {str(r['id']) for r in item_rows if r['handlers']} | set(GEN3_SCRIPT_EFFECT_ITEMS)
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
