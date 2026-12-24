"""Whole-slot semantic chance laws for explicitly bound suspended roots.

Native cases are evaluated and cached after source/action/cap admission and
before JAX execution. This is native evaluation, not validation-only preflight.
The caller must freeze its prospective inputs first and attest both extensions.
This adapter selects no action and changes no collector or historical panel.
"""
from dataclasses import asdict, dataclass, replace
from fractions import Fraction
import hashlib
import json
from pathlib import Path

from . import conditioned_future as conditioned
from . import future_state as mapping
from .fidelity_panel import WholeSlotUnknown, table_snapshot
from .finite_law import Axis, Case, COORDINATES, Observation, Plan


# Gen 3 wave 7 (W10) + W17 + W24 + W26 + W27 + W25: restrictions, party_order, special_damage, item_transfer, copy_moves, reflect_steal, caller_wire, callers enrolled in sorted places (equal to the planners' module lists).
KERNEL_MODULES = tuple("absorption action_history baton berries caller_wire callers combat copy_moves critical damage_moves effects encore entry focus_punch forecast formula_moves future_attack gated_moves held_extra infatuation item_transfer items linked_traps locked_moves markers mechanics multihit ohko party_order phazing power_markers pressure pursuit random_power reflect_steal request_law residual_order residual_volatiles restrictions secondary self_destruct side_conditions sleep_talk solar_beam special_damage state stockpile sustain transform transition two_turn variable_moves weather".split())
# One whole-file sha256 per kernel module, in KERNEL_MODULES order (it replaced a single KERNEL_SHA256 over them).
KERNEL_PINS = {
    'absorption.py': '2d684602eb9aa69bc470b215c188533b0e1c4d8495dd5b71ca2508dc38f20623',
    'action_history.py': 'a47bdb2712f7eadaed12d91ede70be2ebe9f1c1ae3f70fe56495437997212407',
    'baton.py': 'e30d896cfda2ff3e6668579d8c35356a22a61050ea0beff6933e19e52b16cb11',
    'berries.py': 'cd6b5d5e4b45ec054051c9d18a5aa45176df9939181c6776149e0c8702410dc4',
    'caller_wire.py': '58444cb07a823a3454c1ea13a40296fe3b685f55d33444a113913a47f756d6a6',
    'callers.py': '0162ef83755b57c4565649a287d3d227ce876ce3c7f68b6c82b73ef296360334',
    'combat.py': 'f687af3b5699e160542eaf7b32bb6fc61d67ff877e77891db150da1e224365b0',
    'copy_moves.py': '5cef75c072f4abe2287d2ca8b36ef1e1a96d9cc41a0824a4d641860641f04c6d',
    'critical.py': '22ff5f703ed351a040c4f9f87adb6657440bdc9c045436fbd786659e074f9831',
    'damage_moves.py': '1c86c187a8fc5b5c2749e5b1e01c1676415889c6d1cb9c7f50c644b54e299101',
    'effects.py': 'e1f6e4ec1498e45d1561c4ff1fbe7853007a74ad83de6f17068daaf2ddba3d44',
    'encore.py': '3d5364dc1536a7a87ada62b9607ec184a61e6f97675df767fdd714f46af71af5',
    'entry.py': 'f10bd24fc0b6d9b571d8b7e3bf72ce29cbaf08ea1e15800bbb362b29256f9378',
    'focus_punch.py': '881bd17a84dc22576aa618256ada2b0f67bee29224dbb50508925b55e119585f',
    'forecast.py': '3c08324c4012ab60b8aa33f1a3d217c820783c4b85e0e0f5b0bdc2feade97bcf',
    'formula_moves.py': '6c2ba8c96e753ad6670cccaa0b3d38ff7d8ca2ec18433a417cf09b73aa778cd3',
    'future_attack.py': '5ccebec4282e0ecaec0b9430ad68e80332dc2feb6650784a2d36ae9b6727b6e6',
    'gated_moves.py': 'c9bf50387857a5b39901243ce85de0dbe0423462b36565e17dc9e6a8301d5c4b',
    'held_extra.py': '1028cca00293f22cc6f5cb318fa39329c6bd33a58925505728a810b58ee9dc82',
    'infatuation.py': '98d3617552048c93004c2cefc635cabd466bd6b424a003f29f07597fdbe1c3a2',
    'item_transfer.py': 'a790ad746f7cf2b172c17f305d47e7858908f2d945d84b6d9f87900a090982c9',
    'items.py': 'c58a0221080c0eef2cdf634dd31af86c780b2f260580549ec047a9fa4e1313d1',
    'linked_traps.py': '743c01ee69509162e7829ae555b85f069f1c20ec9bd19cec0779d066894bade4',
    'locked_moves.py': '2a89dc8fb4949d19fc8de7dfb00c5a9c14783da6731d405061b25f4fd5d79285',
    'markers.py': '9d41fbeb6fd78b2291773370fbe466cf77acd3634741e2478ad71216d62e5b3d',
    'mechanics.py': '0487c16b182c02853c7ad220cd8414bd98d95a6b693820bbf824629fefe1c7e7',
    'multihit.py': 'c40d2afe349be0490c5472da63e5b5d293c1b3bf78100d34a552c5871b2b490c',
    'ohko.py': '32b3231a10d2103be0a5c357cec0299933091bf01d03eb0404d8ce7beb6d36aa',
    'party_order.py': '7d927e1451f33a76685e737a9c78126af97cbb80b49c214c1daea03c3d9b8e28',
    'phazing.py': '0a457caedfca6c60272d251da18f619558f4e6a141eb31306020d4d7beaae792',
    'power_markers.py': 'f77d1e9916f3d5f2a6a6396f4f7327e5c1130e351550fd282018610ac25e32c8',
    'pressure.py': '73eefb16678fedf1885a4e11cbc8954d15706592742caa6b0b673fb4d63d698c',
    'pursuit.py': '4c1797bdac4635b88c640a474bedf34d92b7b2b46ad7f53cae54f1d6029160f5',
    'random_power.py': '19de7a7ae880a2e0a937a415aa166d96fb672d2f26af4d78e4ad292c4db46a6f',
    'reflect_steal.py': 'a77902262f46b614b79c6c237626872686bbcf3f4eac854080a47c158d4f61f7',
    'request_law.py': '8acf28d930a70919282730766efed27305bc3e227c403ef3952c590960cb8a20',
    'residual_order.py': '9626de85cfcba4ed55043a4907d71d1d74cd8cb509b6f645a41f8cb3987f27ca',
    'residual_volatiles.py': '84b6e38592e08a7ffa9fd6f07433ec8d735555f1be2a26cc3f37ad4274dea46b',
    'restrictions.py': 'ede16d14575cc4054b1bcca3d2300602e78e384af849ee2dded3853854872e32',
    'secondary.py': '6f5901c850a547dbadcf6e1f301a28afd18c937b9045c778a187c1cd2a1a420e',
    'self_destruct.py': 'b3c9df0ea093eca7c0960b4c4ffd4277e289a0ded6f32f914466c0752fa9b739',
    'side_conditions.py': '607a10bdb10c1d92e7354d4df9239b7dbfc103adb741e0a18f248742a65aebfc',
    'sleep_talk.py': '968a78ddde87158b13f68dfcacc2158f07336d82c1be472d2283421e8583c154',
    'solar_beam.py': '5463e103392e24df7cc560003740b7e425aba766a0d1bba90ff4428606849155',
    'special_damage.py': 'dea5cbd72a435d9b115f20957f87731438ae6b4393bad35a1c84282dabf57bd0',
    'state.py': '1049eb6fc6edb10490c1bdd5f307cb8025c06305e0755fee4aea0f00cd0c1dee',
    'stockpile.py': '19a1a0c6b28df3591b19272ca9e82b907a93028d586d8fb5aff8efa7c20e713c',
    'sustain.py': '0b575a55f091312679058e0ab990116b1f2348f163654ae777e293c1e7b51b24',
    'transform.py': 'e0f6319372ddcb533d5d5cdc3724461d171b940dd54d3fc16dec855eba90f3f3',
    'transition.py': '1dd4b77e7cb2be13cc8c01a765b682e54d2e95c91bc4473a5574c45500a24679',
    'two_turn.py': 'ff85923a1efa74c18c1d3b7befd0171378d751e88eb34e0a773def30f24d7819',
    'variable_moves.py': '0d3655aac5b547782457be46ebfee0b8b66ece3a360d05d4ec34cebbf801ea6d',
    'weather.py': '3c861027e16d27917fa47fa5cf5d6dc0c68d3a74af282108dfb94369d4db57e5',
}
MAPPING_PINS = {
    'conditioned_future.py': '7b853aafc621f309728b3665ae0629e8adeec018ca0f356f4e305f956e44a76e',
    'fidelity_panel.py': 'ec399ca76feadbc9cf67188c5d1b21dde614abaffb1001c20385a818fbb0944c',
    'finite_law.py': 'f4a6384f506155313f5d6e611eb1404ee9f1de3193d6368ed2aec138c311efb7',
    'future_state.py': '23ef361c1da103375ed832ae40b24332da97d7fc3ab186007de0f6c624492e72',
}


def _source_certificate():
    root = Path(mapping.__file__).parent
    if Path(conditioned.__file__).parent != root:
        raise ValueError("CONSUMER_SOURCE_ROOT_MISMATCH")
    if tuple(KERNEL_PINS) != tuple(name+".py" for name in KERNEL_MODULES):
        raise ValueError("CONSUMER_DOMAIN_DRIFT: KERNEL_MODULES")
    data = {name: (root/(name+".py")).read_bytes() for name in KERNEL_MODULES}
    for name in KERNEL_MODULES:
        if hashlib.sha256(data[name]).hexdigest() != KERNEL_PINS[name+".py"]:
            raise ValueError("CONSUMER_DOMAIN_DRIFT: " + name + ".py")
    rows = []
    for name, expected in MAPPING_PINS.items():
        actual = hashlib.sha256((root/name).read_bytes()).hexdigest()
        if actual != expected:
            raise ValueError("CONSUMER_MAPPING_DRIFT: " + name)
        rows.append((name, actual))
    rows.extend((name+".py", hashlib.sha256(data[name]).hexdigest())
        for name in KERNEL_MODULES)
    rows.append(("conditional_law.py", hashlib.sha256(Path(__file__).read_bytes()).hexdigest()))
    return tuple(rows)


def _law():
    axes = []
    for name, _ in COORDINATES:
        if name.startswith("entry_ties."):
            axes.append(Axis(name, (Observation("identity"),),
                ("transition.step_with_chance: resumed switch installation/runSwitch ordering",)))
        elif name.startswith("effect."):
            # §6: the resumed step reads the saved block, never this fresh coordinate (transition.py:583-585,
            # effect_draws=jnp.where(resuming,state.effect_draws,..)). The block is bound with the root's raw input
            # and joins every suspended successor's key (conditioned_future.SAVED_BLOCK).
            axes.append(Axis(name, (), inactive_reason="A legal live pending-residual request replays its saved "
                "effect block (state.effect_draws), overriding this fresh coordinate"))
        elif name.startswith("random_power."):
            # Gen 3 batch W03b amendment: the resumed step reads state.random_power_draws (transition.py,
            # where(resuming, state.random_power_draws, ..)); the copy joins every suspended key (SAVED_RANDOM_POWER).
            axes.append(Axis(name, (), inactive_reason="A legal live pending-residual request replays its saved "
                "random_power copy (state.random_power_draws), overriding this fresh coordinate"))
        elif name.startswith("residual_ties."):
            # Gen 3 wave-1 integration (W13 binding): the resumed step reads state.residual_tie_draws (transition.py,
            # where(resuming, state.residual_tie_draws, ..)), all eight columns; the copy joins every suspended key
            # (conditioned_future.SAVED_RESIDUAL_TIES).
            axes.append(Axis(name, (), inactive_reason="A legal live pending-residual request replays its saved "
                "residual_ties copy (state.residual_tie_draws), overriding this fresh coordinate"))
        elif name.startswith("multihit."):
            # Gen 3 wave 2 (W05 on K; VERDICT-W05-DESIGN Q2/Q3): the resumed step reads state.multihit_draws
            # (transition.py, where(resuming, state.multihit_draws, ..)), all forty values; the copy joins every suspended
            # key (conditioned_future.SAVED_MULTIHIT, the required keyword-only `saved_multihit` of _complete_key).
            axes.append(Axis(name, (), inactive_reason="A legal live pending-residual request replays its saved "
                "multihit copy (state.multihit_draws), overriding this fresh coordinate"))
        elif name.startswith("delayed_accuracy."):
            # Gen 3 wave 3 (W08): the resumed step reads state.delayed_accuracy_draws (transition.py, where(resuming,
            # state.delayed_accuracy_draws, ..)); the copy joins every suspended key
            # (conditioned_future.SAVED_DELAYED_ACCURACY).
            axes.append(Axis(name, (), inactive_reason="A legal live pending-residual request replays its saved "
                "delayed_accuracy copy (state.delayed_accuracy_draws), overriding this fresh coordinate"))
        elif name.startswith("lock_fatigue."):
            # Gen 3 batch W06 (M03.R8 P4): the resumed step reads state.lock_fatigue_draws (transition.py, where(resuming,
            # state.lock_fatigue_draws, ..)), the ORIGINAL draw kept through repeated suspension; the copy joins every
            # suspended key (conditioned_future.SAVED_LOCK_FATIGUE).
            axes.append(Axis(name, (), inactive_reason="A legal live pending-residual request replays its saved "
                "lock_fatigue copy (state.lock_fatigue_draws), overriding this fresh coordinate"))
        elif name.startswith("item_pick."):
            # Gen 3 batch W19 (wave 6): the resumed step reads state.item_pick_draws (transition.py,
            # where(resuming, state.item_pick_draws, ..)); the copy joins every suspended key (SAVED_ITEM_PICK).
            axes.append(Axis(name, (), inactive_reason="A legal live pending-residual request replays its saved "
                "item_pick copy (state.item_pick_draws), overriding this fresh coordinate"))
        elif name == "quick_claw" or name.startswith("held_extra."):
            # Gen 3 batch W21 (WIRE-RULINGS P8, P9): the resumed step keeps state.quick_claw_draw
            # (held_extra.turn_quick_claw_draw, ordinary_turn False) and replays state.held_extra_draws; both join every
            # suspended key (conditioned_future.SAVED_QUICK_CLAW / SAVED_HELD_EXTRA).
            axes.append(Axis(name, (), inactive_reason="A legal live pending-residual request keeps its saved "
                "quick_claw_draw and held_extra_draws, overriding this fresh coordinate"))
        elif name.startswith("crit_third."):
            # Gen 3 batch W18 (G8 binding text): the resumed step reads state.crit_third_draws (transition.py,
            # where(resuming, state.crit_third_draws, ..)), both rows and all six hit columns; the copy joins every
            # suspended key (conditioned_future.SAVED_CRIT_THIRD). A queued ratio-4 actor refuses below.
            axes.append(Axis(name, (), inactive_reason="A legal live pending-residual request replays its saved "
                "crit_third copy (state.crit_third_draws), overriding this fresh coordinate"))
        elif name.startswith("conversion_type."):
            # Gen 3 batch W26 (P7b): the resumed step reads state.conversion_type_draws (transition.py,
            # where(resuming, state.conversion_type_draws, ..)); the copy joins every suspended key
            # (conditioned_future.SAVED_CONVERSION_TYPE).
            axes.append(Axis(name, (), inactive_reason="A legal live pending-residual request replays its saved "
                "conversion_type copy (state.conversion_type_draws), overriding this fresh coordinate"))
        elif name.startswith("bounce_accuracy."):
            # Gen 3 batch W27 (M15.R6 / G9): the resumed step reads state.bounce_accuracy_draws (transition.py,
            # where(resuming, state.bounce_accuracy_draws, ..)); the copy joins every suspended key
            # (conditioned_future.SAVED_BOUNCE_ACCURACY). A queued reader is refused by name in plan_for_suspension.
            axes.append(Axis(name, (), inactive_reason="A legal live pending-residual request replays its saved "
                "bounce_accuracy copy (state.bounce_accuracy_draws), overriding this fresh coordinate"))
        else:
            reason = ("No unresolved initial entry; initial_tie is not consumed" if name == "initial_tie"
                else "A legal live pending-residual request uses its saved capsule, overriding this fresh coordinate")
            axes.append(Axis(name, (), inactive_reason=reason))
    return Plan(tuple(axes))


@dataclass(frozen=True)
class ConditionalActions:
    replacement: int | tuple
    replacing: int | tuple
    raw_actions: tuple
    raw_jax: tuple
    raw_native: str


@dataclass(frozen=True)
class NativeCase:
    case: Case
    branches: tuple


def _json_default(value):
    if type(value) is Fraction:
        return {"$fraction": [value.numerator, value.denominator]}
    raise TypeError("unbound conditional-plan value: " + type(value).__name__)


def _digest(plan):
    payload = asdict(plan)
    payload.pop("integrity_sha256")
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":"),
        allow_nan=False, default=_json_default).encode()).hexdigest()


@dataclass(frozen=True)
class ConditionalConsumerPlan:
    law: Plan
    native_input: conditioned.SuspendedNativeInput
    native_actions: ConditionalActions
    source_certificate: tuple
    table_certificate: tuple
    metadata: dict
    cap: int
    native_cases: tuple[NativeCase, ...]
    integrity_sha256: str = ""

    @property
    def cardinality(self):
        return self.law.cardinality

    @property
    def axes(self):
        return self.law.axes

    def _verify(self):
        if self.integrity_sha256 != _digest(self):
            raise WholeSlotUnknown("CONDITIONAL_PLAN_BINDING_CHANGED", "Frozen root/action/table/provenance/case cache changed")
        conditioned._check_binding(self.native_input)
        expected = tuple(self.law.bounded_cases(self.cap))
        if len(expected) != 4 or tuple(row.case for row in self.native_cases) != expected:
            raise WholeSlotUnknown("INCOMPLETE_CONDITIONAL_NATIVE_CASES", "All four native cases must be retained in canonical order")
        if sum((row.case.mass for row in self.native_cases), Fraction()) != 1:
            raise WholeSlotUnknown("INVALID_NATIVE_OUTER_MASS", "No native outer-case normalization is allowed")

    def bounded_cases(self):
        self._verify()
        return self.law.bounded_cases(self.cap)

    def canonical_successor(self, state, index):
        return conditioned.canonical_resumed_jax(state, index, self.metadata, native_input=self.native_input)

    def native_results(self):
        self._verify()
        return tuple((float(row.case.mass)*probability, future)
            for row in self.native_cases for probability, future in row.branches)

    def native_evidence(self):
        """Retain each case and its native carry even when outcome keys merge."""
        self._verify()
        return tuple(asdict(row) for row in self.native_cases)


def _psywave_flags(table):
    """formula_moves.psywave as a host list of bools; () for a table (or host dictionary) without it."""
    group = table.get("formula_moves") if isinstance(table, dict) else getattr(table, "formula_moves", None)
    if group is None:
        return ()
    psywave = group.get("psywave") if isinstance(group, dict) else getattr(group, "psywave", None)
    if psywave is None:
        return ()
    return tuple(bool(value) for value in (psywave.tolist() if hasattr(psywave, "tolist") else psywave))


def _random_power_flags(table):
    """Gen 3 batches W03b and W15: per move, whether it reads the random_power stream in the step: Psywave
    (formula_moves.psywave) or Magnitude, Present and Tri Attack (MoveTable.random_power, random_power.RandomPowerTable
    fields magnitude / present / tri_attack). () for a table (or host dictionary) with neither family."""
    rows = [_psywave_flags(table)]
    group = table.get("random_power") if isinstance(table, dict) else getattr(table, "random_power", None)
    if group is not None:
        for field in ("magnitude", "present", "tri_attack"):
            values = group.get(field) if isinstance(group, dict) else getattr(group, field, None)
            if values is not None:
                rows.append(tuple(bool(value) for value in (values.tolist() if hasattr(values, "tolist") else values)))
    width = max(len(row) for row in rows)
    return tuple(any(index < len(row) and row[index] for row in rows) for index in range(width))


def _saved_random_power_reachable(table, data):
    """Gen 3 batch W03b, extended by W15: whether any party move on either side reads the random_power stream (Psywave,
    Magnitude, Present or Tri Attack; _random_power_flags). Kept as the broad predicate the W03b tests name; the refusal
    (SAVED_RANDOM_POWER_QUEUED_MOVE) is decided by _queued_random_power_reachable (below)."""
    flags = _random_power_flags(table)
    return any(0 <= move < len(flags) and flags[move]
               for side in data["moves"] for party in side for move in party)


def _queued_random_power_reachable(table, data):
    """Gen 3 batch W03b amendment, extended by W15: whether the resumed step can EXECUTE a reader of the saved
    random_power_draws copy (transition.py: random_power_draws = where(resuming, state.random_power_draws, fresh)): Psywave,
    Magnitude, Present or Tri Attack (_random_power_flags). The W15 clearance renamed it from W03b's Psywave-only name,
    with its callers and tests, and kept no compatibility alias. The refusal it decides is
    SAVED_RANDOM_POWER_QUEUED_MOVE (W15 amendment; W03b's SAVED_RANDOM_POWER_QUEUED_PSYWAVE, renamed with no alias because
    no committed evidence schema or reader names the old code).

    In a resumed suspended turn the only actor is the queued one (queued_actor 0/1; -1 means a replacement chain with no
    move). Its executed move is its active's charge move, the queued slot, an Encore lock or a Sleep Talk callable: every
    one is a move of that active (Transform writes the copied moves in place). So the conservative predicate is: a live
    queued actor whose ACTIVE knows any of the four. Party members elsewhere and the replacing side cannot execute a move
    here. conditioned_future binds the saved copy into every suspended key (SAVED_RANDOM_POWER), which makes all other roots
    exact. A queued reader stays refused: the native resume wire (CAPSULE_FIELDS) cannot carry the saved value, so the
    native successor would draw its own roll instead of the one the JAX step replays. A queued Tri Attack is refused even
    though it reads the copy only after its 20% secondary passes (conservative: refusing a root never under-declares)."""
    actor = data["queued_actor"]
    if actor not in (0, 1):
        return False
    flags = _random_power_flags(table)
    active = data["active"][actor]
    return any(0 <= move < len(flags) and flags[move] for move in data["moves"][actor][active])


# Gen 3 batch W13 (WIRE-RULINGS X12, M09b; W13 condition 3), bound at the wave-1 integration (VERDICT-CLEARANCE section 1,
# "Integration brief section 4"): the saved residual_ties copy. A resumed step replays state.residual_tie_draws verbatim
# (transition.py: residual_tie_draws = where(resuming, state.residual_tie_draws, fresh)), and the order-10 Ingrain /
# Nightmare / Curse pairs read its columns 0-2. conditioned_future now binds the copy into every suspended key
# (SAVED_RESIDUAL_TIES, the required keyword-only `saved_residual_ties` of _complete_key) and validates it, so
# SAVED_RESIDUAL_TIES_UNBOUND is RETIRED: a suspended root whose party merely knows a member plans.
# The version-1 native resume wire (CAPSULE_FIELDS, unchanged) still cannot carry the copy, so a whole-root refusal is KEPT
# where the native successor would need it: both actives of the resumed residual may hold NIGHTMARE, or both may hold
# CURSED (the pair's order can decide which side faints first). The Ingrain pair (column 0) is state-inert and needs no
# refusal. Restated without importing JAX (residual_volatiles: ROOTED 1<<3, NIGHTMARE 1<<18, CURSED 1<<19).
SAVED_RESIDUAL_TIES_NATIVE_ORDER = "SAVED_RESIDUAL_TIES_NATIVE_ORDER_UNSUPPORTED"
SAVED_RESIDUAL_TIES_ORDER_KINDS = (("nightmare", 1 << 18), ("curse", 1 << 19))
SAVED_RESIDUAL_TIES_GHOST_ABILITIES = frozenset(("colorchange", "trace"))
# Gen 3 batch W26: Conversion / Conversion 2 can make the queued actor Ghost-type in the resumed step.
SAVED_RESIDUAL_TIES_GHOST_MOVES = frozenset(("transform", "conversion", "conversion2"))
# Gen 3 batch W26 (P7b): the saved conversion_type copy. A resumed step replays state.conversion_type_draws (transition.py:
# where(resuming, state.conversion_type_draws, fresh)); conditioned_future binds it into every suspended key
# (SAVED_CONVERSION_TYPE, the required keyword-only `saved_conversion_type` of _complete_key). The version-1 native resume
# wire cannot carry it, so a queued actor whose active knows Conversion or Conversion 2 refuses by this name (the same
# conservative active-moves predicate as SAVED_RANDOM_POWER_QUEUED_MOVE).
SAVED_CONVERSION_TYPE_QUEUED_MOVE = "SAVED_CONVERSION_TYPE_QUEUED_MOVE"
CONVERSION_TYPE_MOVES = frozenset(("conversion", "conversion2"))


def _queued_conversion_type_reachable(metadata, data):
    """Gen 3 batch W26: whether the resumed step's only actor (queued_actor 0/1) has Conversion or Conversion 2 among its
    active's moves (a Sleep Talk callable and an Encore lock included, conservatively)."""
    actor = data["queued_actor"]
    if actor not in (0, 1):
        return False
    names = metadata["vocabulary"]["moves"]
    active = data["active"][actor]
    return any(0 <= move < len(names) and names[move] in CONVERSION_TYPE_MOVES for move in data["moves"][actor][active])


def _saved_residual_ties_native_order(metadata, data):
    """Gen 3 wave-1 integration: the order-deciding kinds ('nightmare', 'curse') whose saved residual_ties column the
    resumed step can read with BOTH actives holding the volatile. A side may hold a kind if any of its party members
    holds the bit (the replacing entrant of a Baton Pass inherits CURSED; a stale benched bit only over-refuses), or if
    the OPPOSING side is the queued actor and its active knows the move (Nightmare; Curse only while a Ghost-type user
    is possible: a Ghost-type active, a Color Change or Trace ability, or Transform among its moves). In a resumed turn
    the queued actor is the only move user (_queued_random_power_reachable's argument), so no other placement exists."""
    names = metadata["vocabulary"]["moves"]
    types = metadata["vocabulary"]["types"]
    abilities = metadata["vocabulary"].get("abilities", ())
    ghost = types.index("ghost") if "ghost" in types else -1
    actor = data["queued_actor"]
    known = set()
    ghostly = False
    if actor in (0, 1):
        active = data["active"][actor]
        known = {names[move] for move in data["moves"][actor][active] if 0 <= move < len(names)}
        ghostly = ((ghost >= 0 and ghost in tuple(data["types"][actor][active]))
                   or (0 <= data["ability"][actor][active] < len(abilities)
                       and abilities[data["ability"][actor][active]] in SAVED_RESIDUAL_TIES_GHOST_ABILITIES)
                   or bool(known & SAVED_RESIDUAL_TIES_GHOST_MOVES))
    found = []
    for kind, bit in SAVED_RESIDUAL_TIES_ORDER_KINDS:
        placed = kind in known and (kind != "curse" or ghostly)
        if all(any(int(data["volatile"][s][p]) & bit for p in range(6)) or (placed and actor == 1 - s)
               for s in range(2)):
            found.append(kind)
    return tuple(found)


def _multihit_flags(table):
    """Gen 3 batch W05: per move, whether the step's W05 hit loop runs it (transition.py `_w05_move`: multihit.hits != 0,
    or multihit.contact_per_hit, i.e. the members and Double Kick; Gen 3 batch W17: or special_damage.beat_up), as a host
    tuple of bools; () for a table (or host dictionary) without the multihit group."""
    group = table.get("multihit") if isinstance(table, dict) else getattr(table, "multihit", None)
    if group is None:
        return ()
    get = (lambda name: group.get(name)) if isinstance(group, dict) else (lambda name: getattr(group, name, None))
    hits, contact = get("hits"), get("contact_per_hit")
    if hits is None:
        return ()
    hits = hits.tolist() if hasattr(hits, "tolist") else list(hits)
    contact = [False] * len(hits) if contact is None else (contact.tolist() if hasattr(contact, "tolist") else list(contact))
    special = table.get("special_damage") if isinstance(table, dict) else getattr(table, "special_damage", None)
    beat_up = None if special is None else (special.get("beat_up") if isinstance(special, dict)
                                            else getattr(special, "beat_up", None))
    beat_up = [False] * len(hits) if beat_up is None else (beat_up.tolist() if hasattr(beat_up, "tolist") else list(beat_up))
    return tuple(bool(h != 0 or c or b) for h, c, b in zip(hits, contact, beat_up, strict=True))


def _queued_multihit_reachable(table, data):
    """Gen 3 batch W05 (condition 7): whether the resumed step can EXECUTE a W05 hit-loop move, the only reader of the
    saved multihit_draws copy (transition.py: multihit_draws = where(resuming, state.multihit_draws, fresh)). Same
    conservative predicate as _queued_random_power_reachable: a live queued actor (0/1) whose ACTIVE knows such a move (its
    charge move, queued slot, Encore lock and Sleep Talk callables are all moves of that active). Gen 3 wave 2
    (VERDICT-W05-DESIGN Q2/Q3): conditioned_future binds the saved copy into every suspended key (SAVED_MULTIHIT, the
    required keyword-only `saved_multihit` of _complete_key), which makes every other suspended root exact; but the
    version-1 native resume wire (CAPSULE_FIELDS, unchanged) still cannot supply it, so the native successor of such a
    root would draw its own hits instead of the ones the JAX step replays: refused by name (SAVED_MULTIHIT_QUEUED_MEMBER),
    never planned on a fresh draw."""
    actor = data["queued_actor"]
    if actor not in (0, 1):
        return False
    flags = _multihit_flags(table)
    active = data["active"][actor]
    return any(0 <= move < len(flags) and flags[move] for move in data["moves"][actor][active])


# Gen 3 batch W08 (M07): the resumed step replays the saved delayed_accuracy_draws copy at the order-11 impact and reads
# the order-11 pair's tie (residual_ties column 6, saved residual_tie_draws). conditioned_future binds both copies into
# every suspended key (wave 3), but the version-1 native resume wire (CAPSULE_FIELDS, unchanged) carries neither, so the
# native successor cannot be conditioned on them: such roots are refused by name. "UNBOUND" is the native wire's side.
DELAYED_IMPACT_MOVES = ("futuresight", "doomdesire")
SAVED_DELAYED_ACCURACY_REFUSAL = "SAVED_DELAYED_ACCURACY_UNBOUND"


def _resumed_delayed_impact_reachable(data, metadata):
    """W08's named predicate for a suspended root: either side's future_counter is positive (the resumed residual ticks
    it, and an impact due there reads the saved delayed_accuracy_draws copy), or the queued actor's ACTIVE knows Future
    Sight / Doom Desire (the resumed step can set a slot; as _queued_random_power_reachable, only that active can act)."""
    if any(int(counter) > 0 for counter in data.get("future_counter", (0, 0))):
        return True
    actor = data["queued_actor"]
    if actor not in (0, 1):
        return False
    names = metadata["vocabulary"]["moves"]
    ids = {i for i, name in enumerate(names) if name in DELAYED_IMPACT_MOVES}
    active = data["active"][actor]
    return any(int(move) in ids for move in data["moves"][actor][active])


# Gen 3 batch W06 (M03.R8 P4; the SAVED_MULTIHIT_QUEUED_MEMBER pattern): the saved lock_fatigue copy. A resumed step
# replays state.lock_fatigue_draws (the original draw, kept through every repeated suspension), and the residual tail reads
# it where a holder's lockedmove ends with trueDuration <= 1 and starts confusion for 2 + v. conditioned_future binds the
# copy into every suspended key (SAVED_LOCK_FATIGUE, the required keyword-only `saved_lock_fatigue` of _complete_key), but
# the version-1 native resume wire (CAPSULE_FIELDS, unchanged) cannot carry it. So a resumed root where some party member
# already holds a lockedmove that can end at the resumed residual with trueDuration <= 1 refuses the whole root by this
# name. A lock the queued actor starts in the resumed step lasts past that residual (duration 2), so it needs none.
# Restated without importing JAX: locked_moves.SLOT_LOCKEDMOVE 0.
SAVED_LOCK_FATIGUE_QUEUED_MEMBER = "SAVED_LOCK_FATIGUE_QUEUED_MEMBER"
SAVED_LOCK_FATIGUE_SLOT = 0


def _saved_lock_fatigue_reachable(data):
    """Gen 3 batch W06: the sides whose saved lock_fatigue column the resumed residual can read: a party member (an active,
    a Baton recipient's source included; a benched holder only over-refuses) whose lockedmove slot is held with counter <=
    1 and trueDuration (locked_aux) <= 1. Read by name; a historical state without the leaves has no lock and reads
    nothing."""
    if "locked_move" not in data:
        return ()
    slot = SAVED_LOCK_FATIGUE_SLOT
    return tuple(s for s in range(2) if any(
        data["locked_move"][s][p][slot] and data["locked_counter"][s][p][slot] <= 1
        and data["locked_aux"][s][p][slot] <= 1 for p in range(6)))


# Gen 3 batch W19 (wave 6; WIRE-RULINGS "W19: I2" condition 6): the saved item_pick copy. A resumed step replays
# state.item_pick_draws (transition.py: where(resuming, state.item_pick_draws, fresh)) and its residual 10/4 may start a
# flavour-berry confusion reading 2 + v % 4. conditioned_future binds the copy into every suspended key (SAVED_ITEM_PICK,
# the required keyword-only `saved_item_pick` of _complete_key). The version-1 native resume wire (CAPSULE_FIELDS,
# unchanged) cannot carry it and the native engine has no I2 berry, so a resumed root in which any party member of either
# side holds a flavour berry REFUSES the replay by this name (over-refusing: HP, nature and confusion are not checked). No
# silent native zero.
SAVED_ITEM_PICK_NATIVE = "SAVED_ITEM_PICK_NATIVE_UNSUPPORTED"


def _saved_item_pick_reachable(table, data):
    """Gen 3 batch W19 + W20 (I3): whether any party member of either side holds a flavour berry (items.i2_flavour > 0)
    or a Starf Berry (held_extra.starf). Gen 3 batch W24 (reviewer ruling, nature gate): or an active position's
    last_item names one (Recycle can restore it; over-refusing: whether Recycle is reachable is not checked)."""
    items = getattr(table, "items", None)
    flavour = getattr(items, "i2_flavour", None)
    held_extra_t = getattr(table, "held_extra", None)
    starf = getattr(held_extra_t, "starf", None)
    if flavour is None and starf is None:
        return False
    flavour_list = [int(v) for v in (flavour.tolist() if hasattr(flavour, "tolist") else flavour)] if flavour is not None else []
    starf_list = [bool(v) for v in (starf.tolist() if hasattr(starf, "tolist") else starf)] if starf is not None else []
    if not any(flavour_list) and not any(starf_list):
        return False
    # W24 (review fix 5): the leaf is indexed directly; a root without it fails loudly instead of reading as empty.
    held = [item for party in data["item"] for item in party] + list(data["last_item"])
    return any((0 <= item < len(flavour_list) and flavour_list[item] > 0)
               or (0 <= item < len(starf_list) and starf_list[item]) for item in held)


# Gen 3 batch W10 (M08, X20) and W11 (M09a): replay or refuse by name. The resumed residual's Taunt pair reads saved
# residual_ties column 4, which REPLAYS from state.residual_tie_draws like columns 0-2 (bound into every suspended key by
# SAVED_RESIDUAL_TIES) and is state-inert, so it needs no refusal. A queued actor that may EXECUTE an M08 or M09a member in
# the resumed step is refused by name: Disable / Spite read the saved draws[s][7], and every member writes state the
# version-1 native resume wire and future_state's mapping cannot carry: a taunt / disable leaf or bits 20-22
# (future_state.RESTRICTION_UNREPRESENTED), or bit 10, 12 or 13 with the lock_on leaves. Conservative like
# _queued_random_power_reachable: the active's own moves are checked, not the move actually queued.
SAVED_RESTRICTION_QUEUED_MOVE = "SAVED_RESTRICTION_QUEUED_MOVE"
SAVED_RESTRICTION_MOVES = frozenset(("taunt", "torment", "disable", "imprison", "spite", "grudge"))
SAVED_MARKER_QUEUED_MOVE = "SAVED_MARKER_QUEUED_MOVE"
SAVED_MARKER_MOVES = frozenset(("lockon", "mindreader", "foresight", "odorsleuth", "minimize"))


def _queued_named_moves(metadata, data, members):
    """Gen 3 wave 7: the `members` the live queued actor's active knows, sorted (empty when none, or no queued actor)."""
    actor = data["queued_actor"]
    if actor not in (0, 1):
        return ()
    names = metadata["vocabulary"]["moves"]
    active = data["active"][actor]
    return tuple(sorted({names[move] for move in data["moves"][actor][active] if 0 <= move < len(names)} & members))


def _queued_restriction_reachable(metadata, data):
    """Gen 3 batch W10: the M08 members the live queued actor's active knows."""
    return _queued_named_moves(metadata, data, SAVED_RESTRICTION_MOVES)


def _queued_marker_reachable(metadata, data):
    """Gen 3 batch W11: the M09a members the live queued actor's active knows."""
    return _queued_named_moves(metadata, data, SAVED_MARKER_MOVES)


# Gen 3 batch W21 (WIRE-RULINGS P8, P9, X20): the resumed step reads the saved quick_claw_draw (runSwitch and residual order)
# and held_extra_draws (King's Rock and Focus Band of the queued move). The version-1 native resume wire (CAPSULE_FIELDS,
# unchanged) carries neither, so a root that could read one is refused by name, never planned on a fresh native draw.
SAVED_QUICK_CLAW_NATIVE_ORDER = "SAVED_QUICK_CLAW_NATIVE_ORDER_UNSUPPORTED"
SAVED_HELD_EXTRA_QUEUED_MOVE = "SAVED_HELD_EXTRA_QUEUED_MOVE"


def _held_item_in_party(table, data, *fields):
    """Whether any Pokemon of either party holds an item flagged by one of the table's held_extra `fields` (conservative:
    the whole parties, because a replacement may bring any of them in). False for a table without the group."""
    group = table.get("held_extra") if isinstance(table, dict) else getattr(table, "held_extra", None)
    if group is None:
        return False
    rows = []
    for field in fields:
        values = group.get(field) if isinstance(group, dict) else getattr(group, field)
        rows.append(tuple(bool(v) for v in (values.tolist() if hasattr(values, "tolist") else values)))
    return any(0 <= item < len(row) and row[item] for row in rows for side in data["item"] for item in side)


# Gen 3 batch W18 (G8 binding text: "conditional-law replay must use the saved draw or refuse unsupported replay"). The
# resumed JAX step replays state.crit_third_draws, and conditioned_future binds the copy into every suspended key. The
# version-1 native resume wire (CAPSULE_FIELDS, unchanged) cannot carry it, so a queued actor that can reach crit ratio 4
# (the faster-Baton / slower-Focus-Energy counterexample) refuses the whole root by this name. Restated without JAX.
SAVED_CRIT_THIRD_QUEUED_RATIO_FOUR = "SAVED_CRIT_THIRD_QUEUED_RATIO_FOUR"
_FOCUS_ENERGY_BIT = 512   # state.FOCUS_ENERGY


def _critical_columns(table):
    """The kernel critical table's ratio columns as host lists (the actual supplied table: a MoveTable or its host dict);
    None without a critical table. A column the table lacks is None (the kernel's critical.ratio omits it too)."""
    group = table.get("critical") if isinstance(table, dict) else getattr(table, "critical", None)
    if group is None:
        return None
    read = group.get if isinstance(group, dict) else (lambda name: getattr(group, name, None))
    host = lambda value: None if value is None else [bool(v) for v in (value.tolist() if hasattr(value, "tolist") else value)]
    return {name: host(read(name)) for name in ("high", "stick", "farfetchd", "scope_lens", "lucky_punch", "chansey")}


def _queued_crit_ratio_four(table, data):
    """Gen 3 batch W18: whether the resumed step's only actor (the queued one) can hit at crit ratio 4 with any move its
    active knows (its executed move is one of them: the queued slot, a charge move, an Encore lock or a Sleep Talk
    callable). Item, species (transformed species while transformed) and the FOCUS_ENERGY bit are the active's current
    ones: nothing else acts before it in a resumed turn. Mirrors critical.ratio term by term."""
    actor = data["queued_actor"]
    if actor not in (0, 1):
        return False
    cols = _critical_columns(table)
    if cols is None or cols["high"] is None:
        return False
    active = data["active"][actor]
    item = data["item"][actor][active]
    transformed = data.get("transformed", (False, False))[actor]
    species = data["transform_species"][actor] if transformed else data["species"][actor][active]
    bonus = 2 if int(data["volatile"][actor][active]) & _FOCUS_ENERGY_BIT else 0
    if cols["stick"] is not None and cols["farfetchd"] is not None and cols["stick"][item] and cols["farfetchd"][species]:
        bonus += 2
    if cols["scope_lens"] is not None:
        bonus += 1 if cols["scope_lens"][item] else 0
        bonus += 2 if (cols["lucky_punch"][item] and cols["chansey"][species]) else 0
    return any(0 <= move < len(cols["high"]) and min(5, 1 + int(cols["high"][move]) + bonus) == 4
               for move in data["moves"][actor][active])


# Gen 3 batch W27 (WIRE-RULINGS M15.R6 / G9, X12, X13): the saved bounce_accuracy copy. A resumed step replays
# state.bounce_accuracy_draws (transition.py: bounce_accuracy_draws = where(resuming, state.bounce_accuracy_draws, fresh)),
# read only when a Magic Coat holder reflects a numeric-accuracy move. conditioned_future binds the copy into every
# suspended key (SAVED_BOUNCE_ACCURACY, the required keyword-only `saved_bounce_accuracy` of _complete_key). The version-1
# native resume wire (CAPSULE_FIELDS, unchanged) cannot carry it, so a resumed root is refused by this name when the
# queued actor's active knows a reflectable move AND any member of the opposing party holds the MAGIC_COAT bit.
SAVED_BOUNCE_ACCURACY_QUEUED_MOVE = "SAVED_BOUNCE_ACCURACY_QUEUED_MOVE"
SAVED_BOUNCE_ACCURACY_MAGIC_COAT = 1 << 24   # reflect_steal.MAGIC_COAT, restated without importing JAX


def _reflectable_flags(table):
    """Gen 3 batch W27: per move, Gen 3 flags.reflectable (MoveTable.reflect_steal.reflectable); () for a table (or host
    dictionary) without the family."""
    group = table.get("reflect_steal") if isinstance(table, dict) else getattr(table, "reflect_steal", None)
    if group is None:
        return ()
    values = group.get("reflectable") if isinstance(group, dict) else getattr(group, "reflectable", None)
    if values is None:
        return ()
    return tuple(bool(value) for value in (values.tolist() if hasattr(values, "tolist") else values))


def _queued_bounce_accuracy_reachable(table, data):
    """Gen 3 batch W27: whether the resumed step can read the saved bounce_accuracy copy: a live queued actor whose ACTIVE
    knows a reflectable move (the same active-moves argument as _queued_random_power_reachable) and an opposing party
    member holding the MAGIC_COAT bit."""
    actor = data["queued_actor"]
    if actor not in (0, 1):
        return False
    flags = _reflectable_flags(table)
    active = data["active"][actor]
    if not any(0 <= move < len(flags) and flags[move] for move in data["moves"][actor][active]):
        return False
    return any(int(data["volatile"][1 - actor][p]) & SAVED_BOUNCE_ACCURACY_MAGIC_COAT for p in range(6))


def plan_for_suspension(state, index, actions, table, metadata, *, certificate,
                        cap, native_module=None, search_module=None):
    """Bind legality and all four fresh entry-tie cases before JAX executes.

    A batched kernel state and explicit nonnegative sample index are required.
    Saved ordinary/auxiliary draws remain active in the immutable capsule;
    they are not new independent observations and are never marginalized out.
    Unsupported native cases return a whole-slot refusal, not a partial law.
    """
    raw, original = (), ()
    completed = []
    def refuse(code, detail):
        evidence = dict(reason=detail, completed_native_cases=len(completed),
            native_case_evidence=[asdict(row) for row in completed])
        return mapping.Refused((mapping.Gap("conditional_plan", code,
            json.dumps(evidence, sort_keys=True, default=_json_default)),), raw,
            raw_actions=original)
    try:
        if type(cap) is not int or cap <= 0:
            return refuse("INVALID_EXPLICIT_CASE_CAP", "Positive explicit per-slot case cap required")
        if type(index) is not int or index < 0:
            return refuse("INVALID_EXPLICIT_SAMPLE_INDEX", "Batched kernel state and explicit nonnegative sample index required")
        data = mapping._sample(state, index)
        raw, original = mapping._freeze(data), mapping._freeze(actions)
        if _resumed_delayed_impact_reachable(data, metadata):
            return refuse(SAVED_DELAYED_ACCURACY_REFUSAL, "A pending Future Sight / Doom Desire slot or a queued actor "
                "that knows one (W08): the resumed step replays the saved delayed_accuracy_draws copy and the order-11 "
                "tie (residual_ties column 6), which the version-1 native resume wire (CAPSULE_FIELDS) cannot carry")
        law = _law()
        if law.cardinality > cap:
            return refuse("CHANCE_CARDINALITY_CAP", dict(required=law.cardinality, cap=cap))
        sources = _source_certificate()
        if not isinstance(original, tuple) or len(original) != 2 or any(type(a) is not int or not 0 <= a <= 8 for a in original):
            return refuse("INVALID_NINE_ACTION_REQUEST", "Two exact integer action slots required")
        if not data["pending_residual"] or data["done"]:
            return refuse("NO_LIVE_SUSPENSION", "Legal live resumption is required for the saved-draw proof")
        # Gen 3 batch W03b amendment: SAVED_RANDOM_POWER_UNBOUND is retired. The capsule binds the saved copy now
        # (conditioned_future.SAVED_RANDOM_POWER), so a party that merely knows a reader plans; only a queued actor that can
        # execute one in the resumed step is refused. Gen 3 batch W15: the readers are Psywave, Magnitude, Present and Tri
        # Attack; the W15 amendment renames W03b's SAVED_RANDOM_POWER_QUEUED_PSYWAVE to SAVED_RANDOM_POWER_QUEUED_MOVE
        # (VERDICT-W03b section 3) with no compatibility alias: no committed schema, mirror or reader names the old code.
        if _queued_random_power_reachable(table, data):
            return refuse("SAVED_RANDOM_POWER_QUEUED_MOVE", "The queued actor's active knows a move that reads the saved "
                "random_power_draws copy in the resumed step (Psywave, Magnitude, Present or Tri Attack; W03b, W15), which "
                "the version-1 native resume wire (CAPSULE_FIELDS) cannot carry, so the native successor cannot be "
                "conditioned on the same draw. Conservative: the active's own moves (Sleep Talk callables and an Encore "
                "lock among them) are checked, not the move actually queued, and a queued Tri Attack is refused although it "
                "reads the copy only after its 20% secondary passes")
        # Gen 3 wave-1 integration: SAVED_RESIDUAL_TIES_UNBOUND is retired (the suspended key binds the saved copy). Only
        # a resumed residual whose Nightmare or Curse pair the native resume wire would have to order is refused.
        order_kinds = _saved_residual_ties_native_order(metadata, data)
        if order_kinds:
            return refuse(SAVED_RESIDUAL_TIES_NATIVE_ORDER, "Both actives of the resumed residual may hold "
                + " and ".join(order_kinds) + ": that pair's order (the saved residual_tie_draws column 1 or 2) can decide "
                "which side faints first, and the version-1 native resume wire (CAPSULE_FIELDS) cannot carry the saved copy")
        # Gen 3 batch W05 (condition 7), at the wave-2 integration (VERDICT-W05-DESIGN Q2/Q3): the saved multihit_draws copy
        # is replayed by a resumed W05 hit loop. The suspended key binds it (conditioned_future.SAVED_MULTIHIT), but the
        # version-1 native resume wire (CAPSULE_FIELDS, unchanged) still cannot supply it, so a queued actor that can
        # execute a W05 row is refused, after the two refusals above.
        if _queued_multihit_reachable(table, data):
            return refuse("SAVED_MULTIHIT_QUEUED_MEMBER", "The queued actor's active knows a multi-hit move or Double Kick "
                "(W05): the resumed step replays the saved multihit_draws copy (M01.R5). The suspended key binds that copy, "
                "but the version-1 native resume wire (CAPSULE_FIELDS) cannot supply it, so the native successor cannot be "
                "conditioned on the same draws")
        # Gen 3 batch W06: a resumed residual that can read the saved lock_fatigue copy refuses by name.
        fatigue_sides = _saved_lock_fatigue_reachable(data)
        if fatigue_sides:
            return refuse(SAVED_LOCK_FATIGUE_QUEUED_MEMBER, "A party member of side(s) " + repr(list(fatigue_sides))
                + " holds a lockedmove that can end at the resumed residual with trueDuration <= 1, which reads the saved "
                "lock_fatigue_draws copy (confusion 2 + v); the version-1 native resume wire (CAPSULE_FIELDS) cannot carry it")
        # Gen 3 batch W19 (wave 6), after the refusals above.
        if _saved_item_pick_reachable(table, data):
            return refuse(SAVED_ITEM_PICK_NATIVE, "A party member holds a flavour berry: the resumed residual 10/4 may "
                "start its confusion with the saved item_pick_draws copy (W19), which the version-1 native resume wire "
                "(CAPSULE_FIELDS) cannot carry")
        # Gen 3 wave 7: a queued M08 (W10) or M09a (W11) user is refused by name, after the refusals above (Taunt's
        # saved column 4 replays and needs no refusal).
        restriction_moves = _queued_restriction_reachable(metadata, data)
        if restriction_moves:
            return refuse(SAVED_RESTRICTION_QUEUED_MOVE, "The queued actor's active knows " + ", ".join(restriction_moves)
                + " (M08): executing it in the resumed step writes restriction state (taunt / disable leaves or bits 20-22)"
                " and Disable / Spite read the saved draws[s][7]; the version-1 native resume wire (CAPSULE_FIELDS) and "
                "future_state's mapping cannot carry that state, so the native successor cannot be conditioned on it")
        marker_moves = _queued_marker_reachable(metadata, data)
        if marker_moves:
            return refuse(SAVED_MARKER_QUEUED_MOVE, "The queued actor's active knows " + ", ".join(marker_moves)
                + " (M09a): executing it in the resumed step writes marker state (bits 10, 12 or 13, or the lock_on leaves);"
                " the version-1 native resume wire (CAPSULE_FIELDS) and future_state's mapping cannot carry that state, so "
                "the native successor cannot be conditioned on it")
        # Gen 3 batch W21, after the refusals above.
        if _held_item_in_party(table, data, "quick_claw"):
            return refuse(SAVED_QUICK_CLAW_NATIVE_ORDER, "A party holds Quick Claw: the resumed step sorts with the saved "
                "quick_claw_draw, which the version-1 native resume wire (CAPSULE_FIELDS) cannot carry")
        if data["queued_actor"] in (0, 1) and _held_item_in_party(table, data, "kings_rock", "focus_band"):
            return refuse(SAVED_HELD_EXTRA_QUEUED_MOVE, "A queued move remains and a party holds King's Rock or Focus Band: "
                "the resumed step replays the saved held_extra_draws copy, which the version-1 native resume wire "
                "(CAPSULE_FIELDS) cannot carry")
        # Gen 3 batch W18 (G8): the saved crit_third copy is replayed by the JAX step and bound into every suspended key;
        # a queued actor that can crit at ratio 4 would need it on the native side too, which the wire cannot carry.
        # Checked after the refusals above, so an earlier batch's refusal keeps its own name.
        if _queued_crit_ratio_four(table, data):
            return refuse(SAVED_CRIT_THIRD_QUEUED_RATIO_FOUR, "The queued actor can hit at crit ratio 4 (its current item, "
                "species and Focus Energy with a move its active knows), which reads the saved crit_third_draws copy in "
                "the resumed step; the version-1 native resume wire (CAPSULE_FIELDS) cannot carry it")
        if _queued_conversion_type_reachable(metadata, data):
            return refuse(SAVED_CONVERSION_TYPE_QUEUED_MOVE, "The queued actor's active knows Conversion or Conversion 2, "
                "which reads the saved conversion_type_draws copy in the resumed step (W26, P7b); the version-1 native "
                "resume wire (CAPSULE_FIELDS) cannot carry it, so the native successor cannot be conditioned on the same draw")
        # Gen 3 batch W27: after the refusals above, so none of their names changes.
        if _queued_bounce_accuracy_reachable(table, data):
            return refuse(SAVED_BOUNCE_ACCURACY_QUEUED_MOVE, "The queued actor's active knows a reflectable move and the "
                "opposing party holds a Magic Coat bit: the reflected copy's accuracy reads the saved bounce_accuracy_draws "
                "copy in the resumed step (W27), which the version-1 native resume wire (CAPSULE_FIELDS) cannot carry")
        from .transition import action_mask
        # The actual supplied table participates in legality. No native-value
        # equality test is used to hide deterministic table divergences.
        mask = action_mask(state, table)
        legal = mask.tolist() if index is None else mask[index].tolist()
        forced = tuple(bool(f) for f in _seat_requests(data).forced[0])
        if sum(forced) not in (1, 2):
            return refuse("UNSUPPORTED_REPLACEMENT_REQUEST", "One or two requested replacements required")
        replacements = []
        for side, requested in enumerate(forced):
            action = original[side]
            if requested and (action < 4 or not legal[side][action]):
                return refuse("ILLEGAL_REPLACEMENT_REQUEST", repr(original))
            replacements.append([p for p in range(6) if p != data["active"][side]][action-4] if requested else None)
        replacing = forced.index(True) if sum(forced) == 1 else forced
        replacement = replacements[replacing] if sum(forced) == 1 else tuple(replacements)
        native = conditioned.suspended_input_from_jax(state, index, metadata,
            certificate=certificate, module=native_module)
        if isinstance(native, mapping.Refused):
            return native
        bound_actions = ConditionalActions(replacement, replacing, original, raw, native.raw_native)
        frozen_table = mapping._freeze(table_snapshot(table))
        for case in law.bounded_cases(cap):
            values = dict(case.values)
            branches = conditioned.native_successors(native, replacement,
                (values["entry_ties.0"], values["entry_ties.1"]), module=search_module)
            if isinstance(branches, mapping.Refused):
                return refuse("CONDITIONAL_NATIVE_CASE_REFUSED", dict(case=asdict(case), refusal=asdict(branches)))
            completed.append(NativeCase(case, branches))
        plan = ConditionalConsumerPlan(law, native, bound_actions, sources, frozen_table,
            json.loads(json.dumps(metadata)), cap, tuple(completed))
        plan = replace(plan, integrity_sha256=_digest(plan))
        plan._verify()
        return plan
    except OSError as error:
        return refuse("CONSUMER_SOURCE_REFUSED", str(error))
    except (ValueError, TypeError, KeyError, IndexError, AttributeError) as error:
        return refuse("CONDITIONAL_PLAN_REFUSED", str(error))


def _seat_requests(data):
    """gpu_engine.request_law for one sampled host game (lists of the state's fields)."""
    import numpy as np
    from types import SimpleNamespace
    from .request_law import seat_requests
    names = ("hp", "active", "forced_switch", "queued_switch_target")
    return seat_requests(SimpleNamespace(**{n: np.asarray(data[n])[None] for n in names if n in data}), xp=np)
