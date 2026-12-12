"""Shared lane map: where each set-list version's sets sit among a species' 64 belief lanes (stage 1, S2).

A *lane* is one of the 64 per-species set slots of the belief encoding. Today a species' lanes are the default version's
rule-port rows in source order. When several set-list versions (``set_versions``) share one encoding, each version's
sets must sit on lanes that mean the same set in every version. This module is that placement, as pure data
(``LaneMap``) plus its builder (``build_lane_map``). Nothing existing imports it; no table is built from it here.

The rules, per species:

- **The anchor keeps its lanes.** The anchor version (the default version, built by the rule port) places its row ``i``
  on lane ``i``, every row in today's order, including rows the anchor gives zero prior weight.
- **A set is described without its level.** Level is public, so it is not part of a lane's set description
  (``lane_key``): species, sorted move ids, ability and item. A set that changed only its level keeps its lane.
- **Shared sets share a lane.** A set of another version whose description is an anchor row's goes on that row's lane
  (the first such row the anchor weights, else the first such row).
- **New sets reuse idle anchor lanes, then append.** A set no anchor row describes goes on the lowest *idle* anchor lane,
  else on the next lane after the last. An anchor lane is idle when the anchor gives its row zero prior weight and no
  version in the map generates the set that row describes (or the row repeats an earlier row's description). New sets
  are placed in version order, then in each version's list order.
- **A lane carries one set.** Every set on a lane, in every version, has that lane's description, except that the anchor's
  own zero-weight row stays on an idle lane that another version reuses. A lane the anchor weights is never reused.
- **At most 64 lanes per species**, and the sets of one version sit on distinct lanes.

The map depends on the whole list of versions it is built from: a version added later can generate a set whose anchor
lane an earlier map reused, so a map is rebuilt, not extended, when a version is added.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import re
from types import MappingProxyType
from typing import Any, Mapping, Sequence

MAX_LANES = 64
_ID = re.compile('[a-z0-9]+')


class LaneMapError(ValueError):
    """Every refusal of this module."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise LaneMapError(message)


def _id(value: Any) -> str:
    return re.sub('[^a-z0-9]', '', str(value).lower())


def lane_key(species: str, moves, ability: str, item: str) -> str:
    """A lane's set description: species, the sorted move ids, ability and item. Level is not part of it; move order and
    cosmetic formes are not either; Hidden Power stays typed (as in ``set_versions.set_key``)."""
    return json.dumps([_id(species), sorted(_id(m) for m in moves), _id(ability), _id(item)], separators=(',', ':'))


def _set_lane_key(listed: Any) -> str:
    return lane_key(listed.species, listed.moves, listed.ability, listed.item)


# --------------------------------------------------------------------------------------------------------- the data

@dataclass(frozen=True)
class SpeciesLanes:
    """One species' lanes. ``keys[lane]`` is the set description the lane carries: for an anchor lane that is not reused,
    the anchor row's; for a reused or appended lane, the other version's set. ``lanes[v][j]`` is the lane of version
    ``v``'s ``j``-th listed set (versions in map order, the anchor first). ``reused`` lists the idle anchor lanes that
    carry another version's set."""
    keys: tuple[str, ...]
    lanes: tuple[tuple[int, ...], ...]
    reused: tuple[int, ...]

    def __post_init__(self):
        keys, lanes, reused = self.keys, self.lanes, self.reused
        _require(type(keys) is tuple and all(type(k) is str for k in keys), 'lane keys are a tuple of strings')
        _require(0 < len(keys) <= MAX_LANES, f'a species uses 1..{MAX_LANES} lanes, not {len(keys)}')
        _require(type(lanes) is tuple and lanes and all(type(row) is tuple for row in lanes)
                 and all(type(x) is int and 0 <= x < len(keys) for row in lanes for x in row),
                 'every listed set has a lane inside the species\' lanes')
        for row in lanes:
            _require(len(set(row)) == len(row), 'two sets of one version on one lane')
        _require(lanes[0] == tuple(range(len(lanes[0]))), 'the anchor version\'s lanes are not its rows in order')
        _require(type(reused) is tuple and reused == tuple(sorted(set(reused)))
                 and all(type(x) is int and 0 <= x < len(lanes[0]) for x in reused),
                 'reused lanes are anchor lanes, ascending')

    @property
    def width(self) -> int:
        """Lanes this species uses."""
        return len(self.keys)

    def identity(self) -> dict[str, Any]:
        return dict(keys=list(self.keys), lanes=[list(row) for row in self.lanes], reused=list(self.reused))


@dataclass(frozen=True)
class LaneMap:
    """The shared lane map: version names (the anchor first) and, per species, its ``SpeciesLanes``."""
    versions: tuple[str, ...]
    species: Mapping[str, SpeciesLanes]

    def __post_init__(self):
        _require(type(self.versions) is tuple and self.versions and all(type(v) is str for v in self.versions)
                 and len(set(self.versions)) == len(self.versions), 'a lane map names distinct versions')
        _require(isinstance(self.species, Mapping) and self.species
                 and all(type(s) is SpeciesLanes and len(s.lanes) == len(self.versions) for s in self.species.values()),
                 'every species has one lane row per version')

    def _version(self, version: str) -> int:
        _require(version in self.versions, f'version {version!r} is not in the lane map')
        return self.versions.index(version)

    def lanes(self, version: str, species: str) -> tuple[int, ...]:
        """The lanes of a version's listed sets of a species, in the version's list order."""
        _require(species in self.species, f'species {species!r} is not in the lane map')
        return self.species[species].lanes[self._version(version)]

    def lane(self, version: str, species: str, index: int) -> int:
        """The lane of a version's ``index``-th listed set of a species."""
        lanes = self.lanes(version, species)
        _require(type(index) is int and 0 <= index < len(lanes), f'{species} has no listed set {index!r} in {version}')
        return lanes[index]

    def listed(self, version: str, species: str) -> tuple[int | None, ...]:
        """Per lane of a species: the index of the version's listed set on it, or None."""
        lanes = self.lanes(version, species)
        out: list[int | None] = [None] * self.species[species].width
        for index, lane in enumerate(lanes):
            out[lane] = index
        return tuple(out)

    def widths(self) -> dict[str, int]:
        return {name: lanes.width for name, lanes in self.species.items()}

    def identity(self) -> dict[str, Any]:
        return dict(versions=list(self.versions), species={k: v.identity() for k, v in self.species.items()})

    @property
    def sha256(self) -> str:
        return hashlib.sha256(json.dumps(self.identity(), sort_keys=True, separators=(',', ':')).encode()).hexdigest()


# --------------------------------------------------------------------------------------------------------- the builder

def _name(set_list: Any) -> str:
    name = getattr(getattr(set_list, 'version', None), 'name', None)
    _require(type(name) is str and _ID.fullmatch(name) is not None, 'a set list names its version')
    return name


def _species_lanes(species: str, anchor: Any, others: Sequence[Any], names: Sequence[str]) -> SpeciesLanes:
    rows = tuple(anchor.sets.get(species, ()))
    prior = tuple(anchor.prior.get(species, ())) if rows else ()
    _require(len(prior) == len(rows), f'{names[0]}: {species} has one prior weight per listed set')
    anchor_keys = [_set_lane_key(s) for s in rows]
    weighted = [p > 0 for p in prior]
    canonical: dict[str, int] = {}
    for i, key in enumerate(anchor_keys):      # the first row the anchor weights, else the first row
        if weighted[i] and key not in canonical:
            canonical[key] = i
    for i, key in enumerate(anchor_keys):
        canonical.setdefault(key, i)
    other_keys = []
    for name, other in zip(names[1:], others):
        keys = [_set_lane_key(s) for s in other.sets.get(species, ())]
        _require(len(set(keys)) == len(keys), f'{name}: two listed sets of {species} differ only in level')
        other_keys.append(keys)
    generated = {key for keys in other_keys for key in keys}
    held = {i for i in range(len(rows)) if weighted[i]} | {canonical[k] for k in generated if k in canonical}
    idle = [i for i in range(len(rows)) if not weighted[i] and i not in held]
    keys = list(anchor_keys)
    place = dict(canonical)
    reused = []
    for row in other_keys:
        for key in row:
            if key in place:
                continue
            if idle:
                lane = idle.pop(0)
                keys[lane] = key
                reused.append(lane)
            else:
                lane = len(keys)
                keys.append(key)
            place[key] = lane
    lanes = (tuple(range(len(rows))),) + tuple(tuple(place[k] for k in row) for row in other_keys)
    result = SpeciesLanes(tuple(keys), lanes, tuple(sorted(reused)))
    _verify(species, result, anchor_keys, weighted, other_keys, names)
    return result


def _verify(species: str, lanes: SpeciesLanes, anchor_keys, weighted, other_keys, names) -> None:
    """Every set sits on a lane carrying its own description, and no lane the anchor weights carries another set."""
    reused = set(lanes.reused)
    for i, key in enumerate(anchor_keys):
        if weighted[i]:
            _require(lanes.keys[i] == key and i not in reused, f'{species}: lane {i}, which {names[0]} weights, carries another set')
        else:
            _require(lanes.keys[i] == key or i in reused, f'{species}: lane {i} carries two different sets')
    for name, keys, row in zip(names[1:], other_keys, lanes.lanes[1:]):
        for key, lane in zip(keys, row):
            _require(lanes.keys[lane] == key, f'{species}: lane {lane} carries two different sets ({name})')


def build_lane_map(anchor: Any, *others: Any) -> LaneMap:
    """The shared lane map of an anchor set list (``set_versions.SetList`` of the default version, built by the rule
    port) and other versions' set lists, in that order. Reads each list's version name, its listed sets and, for the
    anchor, its prior (a zero prior marks a row the anchor never generates). Every set another version lists counts as
    generated by it."""
    _require(getattr(getattr(anchor, 'version', None), 'origin', None) == 'port',
             'the anchor is the default version built by the rule port')
    names = [_name(anchor)] + [_name(other) for other in others]
    _require(len(set(names)) == len(names), 'a version appears once in a lane map')
    species = list(anchor.sets)
    for other in others:
        species += [name for name in other.sets if name not in species]
    built = {}
    for name in species:
        try:
            built[name] = _species_lanes(name, anchor, others, names)
        except LaneMapError as error:
            raise LaneMapError(f'{name}: {error}') from None
    return LaneMap(tuple(names), MappingProxyType(built))
