# Shared lane map

`src/pokezero/set_lanes.py` places each set-list version's sets (`set_versions`) on a species' belief lanes, so that a
lane means the same set in every version. It is pure data (`LaneMap`, `SpeciesLanes`) plus one builder
(`build_lane_map`). Nothing existing imports it, and no table is built from it yet: the default encoder, belief,
calculator, search and training paths do not read it.

## Rules, per species

- **The default version keeps its lanes.** Its row `i` (the rule port's rows, in today's order) is on lane `i`. This
  covers every row, including rows the default version gives zero prior weight.
- **Level is not part of a lane's set.** A lane's set is described by species, sorted move ids, ability and item
  (`lane_key`). A set that changed only its level keeps its lane.
- **Shared sets share a lane.** Another version's set that a default row describes goes on that row's lane. That is the
  first such row the default version weights, or else the first such row.
- **New sets reuse idle default lanes, then append.** A default lane is idle when two things hold. The default version
  gives its row zero weight. And either no version in the map lists the set that row describes, or the row repeats an
  earlier row's set. New sets go on idle lanes lowest first, then on new lanes after the last. Sets are taken in version
  order, then in each version's list order.
- A lane the default version weights is never reused. The sets of one version sit on distinct lanes. A species uses at
  most 64 lanes.

On a reused lane, the default version's table keeps its own zero-weight row and another version's table holds the new
set.

## Use

```python
from pokezero import set_versions as V, set_lanes as L

default = V.build_set_list(registry, 1, showdown_root=ROOT)
december = V.build_set_list(registry, 2, enumeration=FILE, contexts=COUNTS)
lanes = L.build_lane_map(default, december)
lanes.lanes('24c80eef', 'girafarig')   # the lane of each listed set, in the version's list order
lanes.listed('24c80eef', 'girafarig')  # per lane, the index of the listed set on it, or None
```

The builder reads the version names, the listed sets and the default version's prior. It refuses:

- an anchor that is not the port-built default version;
- a version named twice;
- a prior whose length is not the anchor's row count;
- a version listing two sets of a species that differ only in level;
- a species that would need more than 64 lanes.

It also checks its result: every set must sit on a lane that carries its own set, and no weighted default lane may carry
another set.

A map depends on every version it was built from. A version added later can list a set whose default lane an earlier map
reused. So rebuild the map when you add a version; do not extend it.

## Not here

Per-version device tables, the version field on team rows and per-version identity checks are later steps.
