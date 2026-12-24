"""Finite semantic-input accounting for the full-state fidelity panel.

This module proves cardinality and mass for a DECLARED observation partition.
It cannot prove that the declaration includes every use in a transition kernel.
That source/domain obligation belongs to the prospectively reviewed panel.
In particular, a passing sampled trace is not an inactivity certificate.

Each physical input coordinate occurs once. Multiple consumers of a reused
draw refine one partition; they are never multiplied as independent events.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
import itertools
import math
from typing import Callable, Hashable, Iterator, Mapping


DRAW_BOUNDS = (2, 100, 100, 100, 16, 16, 100, 4, 8, 2, 2, 2)
# transition.EFFECT_BOUNDS (fidelity patch R, design 2.1), restated without importing JAX: ChanceInputs.effect[s][c].
EFFECT_BOUNDS = (16, 16, 4, 2, 2)
# random_power.RANDOM_POWER_BOUND (X10), restated without importing JAX: ChanceInputs.random_power[s] in [0, 30300).
# 30300 = lcm(100, 10, 101, 3); Psywave's only observation is v mod 101 (formula_moves.PSYWAVE_SPAN), which divides it,
# so Observation("modulo", 101) partitions the axis into exactly 101 cells of mass 300/30300 = 1/101 each.
RANDOM_POWER_BOUND = 30300
PSYWAVE_MODULUS = 101
# Gen 3 batch W13's residual_ties stream (WIRE-RULINGS X12; g01_multi_hit.md 3.2), bound at the wave-1 integration:
# transition.RESIDUAL_TIES_COLUMNS / RESIDUAL_TIES_BOUND (ChanceInputs.residual_ties [B,8] in {0,1}, salt 3872983),
# restated without importing JAX. The column assignment is FROZEN (VERDICT-WAVE-PLAN-V3; never renumbered): 0 Ingrain,
# 1 Nightmare, 2 Curse, 3 Uproar, 4 Taunt, 5 Disable (3-5 reserved for their registered consumers), 6 the delayed
# order-11 pair, 7 spare. All eight are saved and replayed; a planner branches only on a REACHABLE column.
RESIDUAL_TIES_COLUMNS = 8
RESIDUAL_TIES_BOUND = 2
# Gen 3 batch W05 (multi-hit), registered at the wave-2 refit on K (VERDICT-W05-DESIGN Q2; V05): multihit.MULTIHIT_BOUNDS
# (ChanceInputs.multihit [B,2,20] int32, salt 2645751, ChanceInputs position 10), restated without importing JAX. The
# column assignment per seat is FROZEN (multihit.py:123-173): 0 the hit count (bound 8 over HIT_SAMPLE, masses 3/8, 3/8,
# 1/8, 1/8 for 2-5 hits); 1-6 the independent critical/damage rolls of hits 3-5; 7-8 Beat Up's sixth hit alone (W17, like
# 1-6; dormant for every other move); 9-10 later Triple Kick accuracy; 11 Twineedle's second secondary; 12-15 the contact rolls of hits 2-5; 16-19 the
# Effect Spore sleep durations of hits 2-5. All forty are saved and replayed; a planner branches only on a REACHABLE
# column and declares every other one inactive with a domain reason (a dormant column included).
MULTIHIT_BOUNDS = (8,) + (16,) * 8 + (100,) * 3 + (60,) * 4 + (4,) * 4
MULTIHIT_WIDTH = len(MULTIHIT_BOUNDS)   # 20 = multihit.MULTIHIT_WIDTH
# Gen 3 batch W08 (Future Sight / Doom Desire), registered at the wave-3 integration: transition.DELAYED_ACCURACY_BOUND
# (ChanceInputs.delayed_accuracy [B,2] int32, salt 3741657, ChanceInputs position 11), restated without importing JAX.
# Indexed by the LANDING TARGET's side: the order-11 impact's accuracy roll. No planner branches on it yet: a root that
# can land a delayed attack is refused whole (DELAYED_IMPACT_UNPLANNED), so every plan declares it inactive by domain.
DELAYED_ACCURACY_BOUND = 100
# Gen 3 batch W06 (WIRE-RULINGS M03.R8 P4; wave 5): transition.LOCK_FATIGUE_BOUND (ChanceInputs.lock_fatigue [B,2] int32,
# salt 4358898, ChanceInputs position 12), restated without importing JAX: one draw per holder side, its lockedmove fatigue
# confusion lasting 2 + v.
LOCK_FATIGUE_BOUND = 4
# Gen 3 batch W19 (wave 6; WIRE-RULINGS "W19: I2"; g01_multi_hit.md 3.3 row item_pick): transition.ITEM_PICK_BOUND
# (ChanceInputs.item_pick [B,2] in [0, 60), salt 4123105, ChanceInputs position 13), restated without importing JAX. Its
# only W19 observation is the flavour-berry confusion duration 2 + v % 4 (Observation("modulo", 4): 4 equal cells of mass
# 1/4, since 4 divides 60), read iff the Start runs. W20 later adds Starf's eligible[v % n] reader on the same coordinate.
ITEM_PICK_BOUND = 60
ITEM_PICK_CONFUSION_MODULUS = 4
# Gen 3 batch W21 (WIRE-RULINGS I4.R3/R5, P8, P9), restated without importing JAX. held_extra.QUICK_CLAW_BOUND: one
# battle-wide roll per turn, lucky at 0. held_extra.HELD_EXTRA_BOUNDS, columns per seat FROZEN: 0-5 King's Rock hits 1-6;
# 6-11 the target's Focus Band hits 1-6; 12 a delayed impact (W08); 13 the seat's confusion self-hit; 14 its crash (W17).
QUICK_CLAW_BOUND = 5
HELD_EXTRA_BOUNDS = (100,) * 6 + (10,) * 9
HELD_EXTRA_WIDTH = len(HELD_EXTRA_BOUNDS)   # 15 = held_extra.HELD_EXTRA_WIDTH
# Gen 3 batch W18 (G8 binding text): critical.CRIT_THIRD_HITS / CRIT_THIRD_BOUND (ChanceInputs.crit_third [B,2,6] in
# {0,1,2}, salt 3605551), restated without importing JAX. Coordinate crit_third.{s}.{h} is side s, hit h (1..6), the
# actor's column h-1; it is read only at crit ratio 4, where the crit is crit_third.{s}.{h} == 0 (1 of 3 cells).
CRIT_THIRD_HITS = 6
CRIT_THIRD_BOUND = 3
# Gen 3 batch W26 (WIRE-RULINGS M13.R2, R8, X17; P7b): copy_moves.CONVERSION_TYPE_BOUND restated without importing JAX.
# ChanceInputs.conversion_type [B,2] in [0, 12252240), salt 4472135; 12252240 = lcm(1..17), so Observation("modulo", n) is
# exact for every candidate count n <= 17 (Conversion n <= 4, Conversion 2 n <= 17). Its cells are ResidueDomains (below).
CONVERSION_TYPE_BOUND = 12252240
# Gen 3 batch W27 (WIRE-RULINGS M15.R6 / G9): transition.BOUNCE_ACCURACY_BOUND restated without importing JAX.
# ChanceInputs.bounce_accuracy [B,2] in [0, 100), salt 4582575, indexed by the Magic Coat holder.
BOUNCE_ACCURACY_BOUND = 100
# Names follow ChanceInputs, without importing JAX or mutating a native flag. The effect stream is appended last
# (§6), so every earlier coordinate keeps its position.
COORDINATES = tuple(
    [(f"draws.{side}.{column}", bound)
     for side in range(2) for column, bound in enumerate(DRAW_BOUNDS)]
    + [(f"{field}.{side}", bound)
       for field, bound in (("phazing", 60), ("secondary", 100),
                            ("sleep_talk", 60), ("entry_ties", 2))
       for side in range(2)]
    + [("initial_tie", 2)]
    + [(f"effect.{side}.{column}", bound)
       for side in range(2) for column, bound in enumerate(EFFECT_BOUNDS[:4])]
    + [(f"effect.{side}.4", 2) for side in range(2)]
    + [(f"shed_skin.{side}",100) for side in range(2)]
    # Gen 3 batch W03b (WIRE-RULINGS X10; g01_multi_hit.md 3.3): ChanceInputs.random_power, appended last so every
    # earlier coordinate keeps its position. Restated without importing JAX: random_power.RANDOM_POWER_BOUND.
    + [(f"random_power.{side}", RANDOM_POWER_BOUND) for side in range(2)]
    # Gen 3 wave-1 integration (W13 binding): ChanceInputs.residual_ties, appended after random_power.* so every earlier
    # coordinate keeps its position. One coordinate per frozen COLUMN (the stream is per step, not per side).
    + [(f"residual_ties.{column}", RESIDUAL_TIES_BOUND) for column in range(RESIDUAL_TIES_COLUMNS)]
    # Gen 3 batch W05 (wave-2 refit, VERDICT-W05-DESIGN Q2): ChanceInputs.multihit, appended after residual_ties.* so
    # every earlier coordinate keeps its position. Seat-major, column-minor: multihit.0.0 .. multihit.0.19, then
    # multihit.1.0 .. multihit.1.19, each with its frozen MULTIHIT_BOUNDS column bound.
    + [(f"multihit.{side}.{column}", bound) for side in range(2) for column, bound in enumerate(MULTIHIT_BOUNDS)]
    # Gen 3 batch W08 (wave-3 integration): ChanceInputs.delayed_accuracy, appended after multihit.* so every earlier
    # coordinate keeps its position.
    + [(f"delayed_accuracy.{side}", DELAYED_ACCURACY_BOUND) for side in range(2)]
    # Gen 3 batch W06 (wave 5): ChanceInputs.lock_fatigue, appended after delayed_accuracy.* so every earlier coordinate
    # keeps its position. One coordinate per holder side.
    + [(f"lock_fatigue.{side}", LOCK_FATIGUE_BOUND) for side in range(2)]
    # Gen 3 batch W19 (wave 6): ChanceInputs.item_pick, appended after lock_fatigue.* so every earlier coordinate keeps its
    # position. One coordinate per side (the residual holder's side indexes it).
    + [(f"item_pick.{side}", ITEM_PICK_BOUND) for side in range(2)]
    # Gen 3 batch W21: ChanceInputs.quick_claw then ChanceInputs.held_extra, appended after item_pick.* so every earlier
    # coordinate keeps its position. held_extra is seat-major, column-minor.
    + [("quick_claw", QUICK_CLAW_BOUND)]
    + [(f"held_extra.{side}.{column}", bound) for side in range(2) for column, bound in enumerate(HELD_EXTRA_BOUNDS)]
    # Gen 3 batch W18 (G8; wave-9 integration): ChanceInputs.crit_third, appended after held_extra.* so every earlier
    # coordinate keeps its position. One coordinate per side and 1-based hit index.
    + [(f"crit_third.{side}.{hit}", CRIT_THIRD_BOUND) for side in range(2) for hit in range(1, CRIT_THIRD_HITS + 1)]
    # Gen 3 batch W26 (P7b): ChanceInputs.conversion_type, appended after crit_third.* so every earlier coordinate keeps its
    # position. One coordinate per side (the actor's column).
    + [(f"conversion_type.{side}", CONVERSION_TYPE_BOUND) for side in range(2)]
    # Gen 3 batch W27 (G9): ChanceInputs.bounce_accuracy, appended after conversion_type.* so every earlier coordinate keeps its
    # position. One coordinate per REFLECTING HOLDER side.
    + [(f"bounce_accuracy.{holder}", BOUNCE_ACCURACY_BOUND) for holder in range(2)]
)
EFFECT_COORDINATES = tuple(name for name, _ in COORDINATES if name.startswith("effect."))
RANDOM_POWER_COORDINATES = tuple(name for name, _ in COORDINATES if name.startswith("random_power."))
RESIDUAL_TIES_COORDINATES = tuple(name for name, _ in COORDINATES if name.startswith("residual_ties."))
MULTIHIT_COORDINATES = tuple(name for name, _ in COORDINATES if name.startswith("multihit."))
DELAYED_ACCURACY_COORDINATES = tuple(name for name, _ in COORDINATES if name.startswith("delayed_accuracy."))
LOCK_FATIGUE_COORDINATES = tuple(name for name, _ in COORDINATES if name.startswith("lock_fatigue."))
ITEM_PICK_COORDINATES = tuple(name for name, _ in COORDINATES if name.startswith("item_pick."))
HELD_EXTRA_COORDINATES = tuple(name for name, _ in COORDINATES if name.startswith("held_extra."))
CRIT_THIRD_COORDINATES = tuple(name for name, _ in COORDINATES if name.startswith("crit_third."))
CONVERSION_TYPE_COORDINATES = tuple(name for name, _ in COORDINATES if name.startswith("conversion_type."))
BOUNCE_ACCURACY_COORDINATES = tuple(name for name, _ in COORDINATES if name.startswith("bounce_accuracy."))


def chance_fields(values: Mapping[str, int]) -> dict:
    """One case's ChanceInputs fields, as nested ints, from its coordinate values.

    Every enumerated caller builds its ChanceInputs here, so `effect` is always passed explicitly: a case that
    lacks a declared coordinate (an effect key included) refuses, and nothing falls back to effect=None, which
    would sample the stream from the state's keys (one draw per world, not the enumerated law). The same holds for
    `random_power` (W03b): it is always passed, never left None. And for `residual_ties` (W13, bound at the wave-1
    integration): all eight columns are always passed, never left None (None samples the stream from the keys).
    And for `multihit` (W05, registered at the wave-2 refit): both seats' twenty columns are always passed, [2][20],
    never left None, dormant columns included.
    And for `delayed_accuracy` (W08, registered at the wave-3 integration): both landing sides are always passed.
    And for `lock_fatigue` (W06, registered at wave 5): both holder sides are always passed.
    And for `item_pick` (W19, registered at wave 6): both sides are always passed.
    And for `quick_claw` (one value) and `held_extra` ([2][15]) (W21): always passed, never left None.
    And for `conversion_type` (W26): both sides are always passed.
    And for `bounce_accuracy` (W27): both holder columns are always passed.
    `caller_pick` and `metronome` (Gen 3 batch W25, M12.R7) are NOT coordinates: every planner refuses a party that knows
    Metronome, Assist, Mirror Move or Nature Power before it plans (future_state.DYNAMIC_INVENTORY, whole root), so no
    planned step reads either stream. They are passed as the constant 0, which keeps a suspended successor's saved copies
    independent of the state's keys. Registering them as coordinates is required before that refusal is narrowed.
    """
    missing = [name for name, _ in COORDINATES if name not in values]
    if missing:
        raise ValueError("CASE_COORDINATE_MISSING: " + ",".join(missing))
    return dict(
        draws=[[values[f"draws.{s}.{c}"] for c in range(len(DRAW_BOUNDS))] for s in range(2)],
        **{field: [values[f"{field}.{s}"] for s in range(2)]
           for field in ("phazing", "secondary", "sleep_talk", "entry_ties")},
        initial_tie=values["initial_tie"],
        shed_skin=[values[f"shed_skin.{s}"] for s in range(2)],
        random_power=[values[f"random_power.{s}"] for s in range(2)],
        residual_ties=[values[name] for name in RESIDUAL_TIES_COORDINATES],
        multihit=[[values[f"multihit.{s}.{c}"] for c in range(MULTIHIT_WIDTH)] for s in range(2)],
        delayed_accuracy=[values[name] for name in DELAYED_ACCURACY_COORDINATES],
        lock_fatigue=[values[name] for name in LOCK_FATIGUE_COORDINATES],
        item_pick=[values[name] for name in ITEM_PICK_COORDINATES],
        quick_claw=values["quick_claw"],
        held_extra=[[values[f"held_extra.{s}.{c}"] for c in range(HELD_EXTRA_WIDTH)] for s in range(2)],
        # Gen 3 batch W18: all twelve crit_third coordinates are always passed, never left None.
        crit_third=[[values[f"crit_third.{s}.{h}"] for h in range(1, CRIT_THIRD_HITS + 1)] for s in range(2)],
        conversion_type=[values[name] for name in CONVERSION_TYPE_COORDINATES],
        bounce_accuracy=[values[f"bounce_accuracy.{h}"] for h in range(2)],
        caller_pick=[0, 0], metronome=[0, 0],
        effect=[[values[f"effect.{s}.{c}"] for c in range(len(EFFECT_BOUNDS))] for s in range(2)])


def _positive_integer(value, name):
    if type(value) is not int or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return value


@dataclass(frozen=True)
class Observation:
    """A primitive value or predicate actually consumed by a source rule."""
    kind: str
    argument: int | Fraction = 0

    def __post_init__(self):
        if self.kind not in {"identity", "less_than", "modulo"}:
            raise ValueError("unrecognized observation")
        if self.kind == "modulo":
            _positive_integer(self.argument, "modulus")
        elif self.kind == "less_than":
            if type(self.argument) not in {int, Fraction}:
                raise ValueError("threshold must be an exact integer or Fraction")
        elif self.argument != 0:
            raise ValueError("identity takes no argument")

    def value(self, draw: int):
        if self.kind == "identity":
            return draw
        if self.kind == "less_than":
            return draw < self.argument
        return draw % self.argument


@dataclass(frozen=True)
class ResidueDomain:
    """The exact set {v in [0, bound) : v % modulus in residues}, without listing it.

    Gen 3 batch W26: conversion_type has 12252240 primitive values per side, and every axis is partitioned on every plan
    even when inactive. A residue class of a modulus that divides the bound is the same set as the listed tuple, so
    masses and equality stay exact. Iteration, membership, length and indexing agree with that ascending tuple."""
    bound: int
    modulus: int
    residues: tuple[int, ...]

    def __post_init__(self):
        _positive_integer(self.bound, "bound")
        _positive_integer(self.modulus, "modulus")
        if self.bound % self.modulus:
            raise ValueError("a residue domain's modulus must divide its bound")
        if (type(self.residues) is not tuple or not self.residues or any(type(r) is not int for r in self.residues)
                or tuple(sorted(set(self.residues))) != self.residues
                or not 0 <= self.residues[0] <= self.residues[-1] < self.modulus):
            raise ValueError("residues must be a nonempty ascending tuple inside the modulus")

    def __len__(self):
        return self.bound // self.modulus * len(self.residues)

    def __contains__(self, value):
        return type(value) is int and 0 <= value < self.bound and value % self.modulus in self.residues

    def __getitem__(self, index):
        if type(index) is not int or not 0 <= index < len(self):
            raise IndexError("residue domain index")
        period, residue = divmod(index, len(self.residues))
        return period * self.modulus + self.residues[residue]

    def __iter__(self):
        return (start + r for start in range(0, self.bound, self.modulus) for r in self.residues)


# Bounds above this are partitioned by residue class when only modulo observations read them. Every bound older than W26
# (the largest is RANDOM_POWER_BOUND, 30300) is below it and keeps its listed tuple.
LISTED_BOUND_LIMIT = 65536


@dataclass(frozen=True)
class Cell:
    representative: int
    members: tuple[int, ...] | ResidueDomain
    mass: Fraction


def partition(bound: int, observations: tuple[Observation, ...]) -> tuple[Cell, ...]:
    """Exhaust all primitive values, grouping only equal declared observations."""
    _positive_integer(bound, "bound")
    if not isinstance(observations, tuple) or any(not isinstance(o, Observation) for o in observations):
        raise ValueError("observations must be an immutable tuple of Observation")
    if bound > LISTED_BOUND_LIMIT and all(o.kind == "modulo" for o in observations):
        # Every observation is a function of v % period, and the period divides the bound: one period decides the cells.
        period = math.lcm(*(o.argument for o in observations))
        if bound % period == 0 and period <= LISTED_BOUND_LIMIT:
            return tuple(Cell(cell.representative, ResidueDomain(bound, period, cell.members), cell.mass)
                         for cell in partition(period, observations))
    groups = defaultdict(list)
    for value in range(bound):
        groups[tuple(observer.value(value) for observer in observations)].append(value)
    return tuple(Cell(values[0], tuple(values), Fraction(len(values), bound))
                 for values in groups.values())


@dataclass(frozen=True)
class Axis:
    coordinate: str
    observations: tuple[Observation, ...]
    source_uses: tuple[str, ...] = ()
    inactive_reason: str | None = None

    def __post_init__(self):
        if self.coordinate not in dict(COORDINATES):
            raise ValueError(f"unknown coordinate: {self.coordinate}")
        if self.inactive_reason is not None and type(self.inactive_reason) is not str:
            raise ValueError("inactive reason must be an immutable string or None")
        if self.observations:
            if not self.source_uses or self.inactive_reason is not None:
                raise ValueError("active coordinates require source uses, not inactivity")
        elif not self.inactive_reason or self.source_uses:
            raise ValueError("inactive coordinates require an explicit domain reason")
        if not isinstance(self.source_uses, tuple) or any(not isinstance(s, str) or not s.strip() for s in self.source_uses):
            raise ValueError("source uses must be nonempty text references")
        partition(dict(COORDINATES)[self.coordinate], self.observations)


class CardinalityRefusal(ValueError):
    def __init__(self, required: int, cap: int):
        self.required, self.cap = required, cap
        super().__init__(f"REFUSED_CARDINALITY_CAP: required={required}, cap={cap}; no cases emitted")


@dataclass(frozen=True)
class Case:
    values: tuple[tuple[str, int], ...]
    mass: Fraction


@dataclass(frozen=True)
class Plan:
    axes: tuple[Axis, ...]

    def __post_init__(self):
        expected = [name for name, _ in COORDINATES]
        if not isinstance(self.axes, tuple) or any(not isinstance(a, Axis) for a in self.axes):
            raise ValueError("immutable complete coordinate plan required")
        if [axis.coordinate for axis in self.axes] != expected:
            raise ValueError("all physical coordinates required once in canonical order")

    @lru_cache(maxsize=128)
    def cells(self):
        # Plans and all partition members are immutable. Reuse this pure
        # expansion when validating every output of the same large law.
        return tuple(partition(bound, axis.observations)
                     for axis, (_, bound) in zip(self.axes, COORDINATES, strict=True))

    @property
    def cardinality(self):
        return math.prod(len(cells) for cells in self.cells())

    def bounded_cases(self, cap: int) -> Iterator[Case]:
        """Admission happens before returning an iterator, not after a prefix."""
        _positive_integer(cap, "case cap")
        cells = self.cells()
        count = math.prod(map(len, cells))
        if count > cap:
            raise CardinalityRefusal(count, cap)
        names = tuple(name for name, _ in COORDINATES)
        return (Case(tuple(zip(names, (cell.representative for cell in row), strict=True)),
                     math.prod((cell.mass for cell in row), start=Fraction(1)))
                for row in itertools.product(*cells))


def pushforward(plan: Plan, execute: Callable[[Case], Hashable], *, cap: int):
    """Complete declared law only; any execution/canonicalization refusal raises.

    A failed case is not dropped, rerolled, or renormalized. Batch execution can
    consume bounded_cases directly and apply the same mass accounting.
    """
    result = defaultdict(Fraction)
    mass = Fraction()
    for case in plan.bounded_cases(cap):
        result[execute(case)] += case.mass
        mass += case.mass
    if mass != 1:
        raise ValueError("incomplete input law")
    return dict(result)


def compare_laws(exact: Mapping[Hashable, Fraction], native: Mapping[Hashable, float], *, mass_tolerance: float):
    """Compare full canonical supports without normalizing native f32 mass."""
    if not exact or any(type(v) is not Fraction or v <= 0 for v in exact.values()) or sum(exact.values()) != 1:
        raise ValueError("positive exact rational unit-mass law required")
    if type(mass_tolerance) is not float or not math.isfinite(mass_tolerance) or mass_tolerance < 0:
        raise ValueError("explicit finite nonnegative mass tolerance required")
    if not native or any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v <= 0 for v in native.values()):
        raise ValueError("positive finite native masses required; remove zero branches explicitly")
    native_mass = math.fsum(native.values())
    if abs(native_mass - 1) > mass_tolerance:
        raise ValueError(f"native mass is not within declared tolerance: {native_mass}")
    support = set(exact) | set(native)
    differences = [abs(float(exact.get(key, Fraction())) - native.get(key, 0.0)) for key in support]
    return dict(exact_only=frozenset(set(exact) - set(native)),
                native_only=frozenset(set(native) - set(exact)),
                max_probability_difference=max(differences, default=0.0),
                half_l1=math.fsum(differences) / 2,
                native_mass=native_mass, native_mass_residual=native_mass - 1)
